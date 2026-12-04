"""Rebuild pinned SRT datagram-filter sources without installation or sandbox execution."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

from verify_predicate import check

HERE = Path(__file__).resolve().parent
ALLOWED_CALLS = {"seccomp_init", "seccomp_arch_native", "seccomp_arch_remove", "seccomp_arch_add",
                 "seccomp_release", "seccomp_rule_add", "seccomp_export_bpf"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned(path, expected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or sha(path) != expected:
        raise ValueError("Pinned public source differs: " + str(path))
    return path.read_bytes()


def generate_header(filters):
    sections = []
    for arch, macro in (("x86_64", "__x86_64__"), ("aarch64", "__aarch64__")):
        data = filters[arch]
        rows = ["    " + ", ".join(f"0x{byte:02x}" for byte in data[i:i+8]) + ","
                for i in range(0, len(data), 8)]
        sections.append(("#if" if not sections else "#elif") + " defined(" + macro + ")\n"
            "static const unsigned char unix_block_bpf[] = {\n" + "\n".join(rows) + "\n};\n")
    return "".join(sections) + '#else\n#error "unsupported architecture for unix-block BPF filter"\n#endif\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox-runtime-source", type=Path, required=True,
                        help="Existing pinned upstream checkout with vendor/seccomp-src")
    parser.add_argument("--libseccomp-source", type=Path, required=True,
                        help="Existing libseccomp v2.5.1 checkout with include/seccomp.h.in")
    parser.add_argument("--libseccomp-library", type=Path, required=True)
    parser.add_argument("--cc", type=Path, required=True)
    parser.add_argument("--strip", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh build directory; never an installed runtime")
    args = parser.parse_args()
    if sys.platform != "linux" or not __debug__:
        parser.error("Use Linux Python without -O; the predicate verifier must retain assertions")
    upstream = args.sandbox_runtime_source.resolve(strict=True)
    seccomp = args.libseccomp_source.resolve(strict=True)
    library = args.libseccomp_library.resolve(strict=True)
    cc, strip, patch = (path.resolve(strict=True) for path in (args.cc, args.strip, args.patch))
    output = args.output.resolve()
    if output.is_relative_to(upstream) or output.is_relative_to(seccomp) or output.is_relative_to(HERE):
        parser.error("Build output must be separate from both supplied sources and this adapter directory")
    pins = json.loads((HERE / "source-pins.json").read_text())
    patch_file = HERE / "unix-dgram-candidate.patch"
    pinned(patch_file, pins["patch_sha256"])
    sources = {Path(row["path"]).name: pinned(upstream / row["path"], row["sha256"])
               for row in pins["sandbox_runtime"]["source_files"]}
    header_pins = pins["libseccomp"]["sources"]
    template = pinned(seccomp / "include/seccomp.h.in", header_pins[0]["original_sha256"]).decode()
    for name, value in (("MAJOR", "2"), ("MINOR", "5"), ("MICRO", "1")):
        template = template.replace("@VERSION_" + name + "@", value)
    if hashlib.sha256(template.encode()).hexdigest() != header_pins[0]["generated_sha256"]:
        raise ValueError("Generated libseccomp header differs from the reviewed expansion")
    syscall_header = pinned(seccomp / "include/seccomp-syscalls.h", header_pins[1]["original_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    record = {"status": "building", "kernel_filter_applied": False, "wrapper_executed": False,
              "runtime_installed": False, "runtime_acceptance_claimed": False, "commands": [],
              "compiler_sha256": sha(cc), "libseccomp_library_sha256": sha(library),
              "source_pins_sha256": sha(HERE / "source-pins.json")}

    def run(argv):
        result = subprocess.run(list(map(str, argv)), cwd=output, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=60)
        record["commands"].append({"argv": list(map(str, argv)), "returncode": result.returncode,
                                   "stdout": result.stdout, "stderr": result.stderr})
        if result.returncode:
            raise RuntimeError("Build command failed; see the retained receipt")
        return result.stdout

    try:
        record["compiler_version"] = run([cc, "--version"]).splitlines()[0]
        for folder in ("upstream", "candidate", "headers", "build", "wrappers"):
            (output / folder).mkdir()
        for folder in ("upstream", "candidate"):
            for name, data in sources.items():
                (output / folder / name).write_bytes(data)
        (output / "headers/seccomp.h").write_text(template)
        (output / "headers/seccomp-syscalls.h").write_bytes(syscall_header)
        run([patch, "--batch", "--forward", "--strip=3", "--directory", output / "candidate", "--input", patch_file])
        pinned(output / "candidate/seccomp-unix-block.c", pins["candidate_generator_sha256"])
        if (output / "candidate/apply-seccomp.c").read_bytes() != sources["apply-seccomp.c"]:
            raise ValueError("The original apply-seccomp wrapper must remain unchanged")
        for kind in ("baseline", "candidate"):
            source = output / ("upstream" if kind == "baseline" else "candidate") / "seccomp-unix-block.c"
            text = source.read_text()
            if set(re.findall(r"\b(seccomp_[A-Za-z_]+)\s*\(", text)) != ALLOWED_CALLS or re.search(r"\b(seccomp_load|prctl|syscall)\s*\(", text):
                raise ValueError("Generator may construct/export filters only")
            generator = output / "build" / (kind + "-generator")
            run([cc, "-O2", "-Wall", "-Wextra", "-I", output / "headers", "-o", generator, source, library])
            for arch in ("x86_64", "aarch64"):
                run([generator, output / "build" / (kind + "-" + arch + ".bpf"), arch])
        record["predicate"] = check(output)
        record["recorded_bpf_matches"] = all(sha(output / "build" / name) == expected
            for name, expected in pins["recorded_build"]["bpf_sha256"].items())
        if not record["recorded_bpf_matches"]:
            raise ValueError("Generated BPF differs from the recorded build; no wrapper is accepted")
        wrappers = []
        for kind in ("baseline", "candidate"):
            folder = output / "wrappers" / kind
            folder.mkdir()
            shutil.copyfile(output / "upstream/apply-seccomp.c", folder / "apply-seccomp.c")
            filters = {arch: (output / "build" / (kind + "-" + arch + ".bpf")).read_bytes()
                       for arch in ("x86_64", "aarch64")}
            header = generate_header(filters)
            (folder / "unix-block-bpf.h").write_text(header)
            executable = folder / "apply-seccomp"
            run([cc, "-static", "-O2", "-Wall", "-Wextra", "-I", folder, "-o", executable, folder / "apply-seccomp.c"])
            run([strip, executable])
            data = executable.read_bytes()
            if (data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 62
                    or data.count(filters["x86_64"]) != 1):
                raise ValueError("Expected x86-64 ELF with the recorded filter embedded exactly once")
            wrappers.append({"variant": kind, "bytes": len(data), "sha256": sha(executable),
                             "header_sha256": hashlib.sha256(header.encode()).hexdigest()})
        record["wrappers"] = wrappers
        record["recorded_wrapper_digests_match"] = all(
            actual["sha256"] == expected["binary_sha256"] and actual["header_sha256"] == expected["header_sha256"]
            for actual, expected in zip(wrappers, pins["recorded_build"]["wrappers"]))
        record["status"] = ("built_matching_recorded_binaries_not_runtime_accepted" if record["recorded_wrapper_digests_match"]
                            else "built_different_binaries_unaccepted")
        print(json.dumps({key: record[key] for key in ("status", "runtime_installed", "runtime_acceptance_claimed")}))
        return 0 if record["recorded_wrapper_digests_match"] else 2
    except BaseException as error:
        record.update(status="build_failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        (output / "build-receipt.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
