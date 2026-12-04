"""Build the sandbox runtime from public sources (used by `bench setup`).

    python -m simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.install_runtime srt --target DIR

`srt` installs the pinned @anthropic-ai/sandbox-runtime with `npm ci` (lock file in upstream_srt/), applies
the reviewed patches in their fixed order and adds the two policy modules. The result is the package
directory the profiles name as `srt_entrypoint = DIR/dist/cli.js`; its `dist/` is byte-identical to the
runtime the experiments used. Nothing here starts a sandbox or a model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

UPSTREAM = Path(__file__).resolve().parent / "upstream_srt"
PACKAGE = "node_modules/@anthropic-ai/sandbox-runtime"
SRT_VERSION = "0.0.77"
# Three of the patches edit sandbox-manager.js and two http-proxy.js, so the order is part of the recipe.
PATCHES = ("manager-proxy-only", "model-auth-headers", "deepseek-inference-policy", "never-inject-metadata",
           "tls-parent-proxy", "ipc-namespace", "model-connect-tls")
MODULES = ("model-auth-headers.mjs", "deepseek-inference-policy.mjs")
MARKERS = (("dist/sandbox/sandbox-manager.js", "getModelAuthPolicy: modelAuthHeaders.getPolicy"),
           ("dist/sandbox/sandbox-manager.js", "modelInferenceDecision(request.clone())"),
           ("dist/sandbox/model-auth-headers.mjs", "strict-model-auth-headers-v1"),
           ("dist/sandbox/deepseek-inference-policy.mjs", "strict-deepseek-inference-only-v1"),
           ("dist/sandbox/linux-sandbox-utils.js", "bwrapArgs.push('--unshare-pid', '--unshare-ipc')"),
           ("dist/sandbox/http-proxy.js", "strict-model-connect-tls-v1"))


def run(command, cwd, stdin=None):
    done = subprocess.run(command, cwd=cwd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode:
        raise RuntimeError(" ".join(map(str, command)) + " failed:\n" + done.stdout[-2000:])


def check_srt(package):
    """The markers the launcher itself requires (srt.py), so a build that passes here can be launched."""
    package = Path(package)
    metadata = json.loads((package / "package.json").read_text(encoding="utf-8"))
    if metadata.get("name") != "@anthropic-ai/sandbox-runtime" or metadata.get("version") != SRT_VERSION:
        raise RuntimeError("Not the pinned sandbox-runtime " + SRT_VERSION)
    for relative, marker in MARKERS:
        if marker not in (package / relative).read_text(encoding="utf-8"):
            raise RuntimeError(f"{relative} lacks the patched code ({marker!r})")
    if not (package / "dist/cli.js").is_file() or not (package / "vendor").is_dir():
        raise RuntimeError("The sandbox-runtime package is incomplete")


def refresh_modules(package):
    """Bring the two policy modules of an installed runtime up to this code's; returns the names replaced.
    They are plain files beside the patched package, so a newer policy needs no rebuild."""
    package, replaced = Path(package), []
    for name in MODULES:
        installed = package / "dist/sandbox" / name
        if installed.read_bytes() != (UPSTREAM / name).read_bytes():
            partial = installed.with_name(name + ".partial")
            shutil.copyfile(UPSTREAM / name, partial)
            partial.replace(installed)
            replaced.append(name)
    check_srt(package)
    return replaced


def build_srt(target, *, npm="npm", patch="patch"):
    """Install, patch and check the sandbox runtime in a new directory `target`."""
    target = Path(target).resolve()
    if target.exists():
        raise FileExistsError(f"{target} exists; the runtime is built in a new directory")
    with tempfile.TemporaryDirectory(prefix="srt-build-") as scratch:
        scratch = Path(scratch)
        for name in ("package.json", "package-lock.json"):
            shutil.copyfile(UPSTREAM / name, scratch / name)
        run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund"], scratch)
        package = scratch / PACKAGE
        for name in PATCHES:
            with (UPSTREAM / f"{name}.patch").open("rb") as source:
                run([patch, "-p1", "--no-backup-if-mismatch", "-s"], package, stdin=source)
        for name in MODULES:
            shutil.copyfile(UPSTREAM / name, package / "dist/sandbox" / name)
        check_srt(package)
        # The package's own dependencies go beside it, as Node resolves them from the package directory.
        dependencies = package / "node_modules"
        dependencies.mkdir(exist_ok=True)
        for entry in (scratch / "node_modules").iterdir():
            if entry.name not in ("@anthropic-ai", ".bin", ".package-lock.json"):
                shutil.move(str(entry), dependencies / entry.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(package), target)
    check_srt(target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    srt = commands.add_parser("srt", help="Install and patch the pinned sandbox-runtime")
    srt.add_argument("--target", type=Path, required=True)
    srt.add_argument("--npm", default="npm")
    args = parser.parse_args(argv)
    print(build_srt(args.target, npm=args.npm))
    return 0


if __name__ == "__main__":
    sys.exit(main())


# -- the Unix-datagram seccomp wrapper ------------------------------------------------------------------------
# The stock sandbox-runtime denies every AF_UNIX socket. An agent CLI that starts a sandbox of its own inside
# ours (Codex) needs datagram ones to bring up its loopback interface, so the runtime uses the reviewed filter
# that allows only those. Its two BPF programs are fixed data pinned by digest; here they are embedded in the
# unchanged upstream wrapper source and compiled. upstream_srt/unix_dgram/build.py regenerates them from source.
DGRAM = UPSTREAM / "unix_dgram"
WRAPPER = "vendor/seccomp/x64/apply-seccomp"


def dgram_filters():
    """{arch: bytes} of the pinned Unix-datagram filter programs."""
    pins = json.loads((DGRAM / "source-pins.json").read_text(encoding="utf-8"))["recorded_build"]["bpf_sha256"]
    stored = json.loads((DGRAM / "candidate-bpf.json").read_text(encoding="utf-8"))
    filters = {arch: bytes.fromhex(stored[arch]) for arch in ("x86_64", "aarch64")}
    import hashlib
    for arch, data in filters.items():
        if hashlib.sha256(data).hexdigest() != pins[f"candidate-{arch}.bpf"]:
            raise RuntimeError("The stored Unix-datagram filter differs from its pinned digest: " + arch)
    return filters


def filter_header(filters):
    sections = []
    for arch, macro in (("x86_64", "__x86_64__"), ("aarch64", "__aarch64__")):
        data = filters[arch]
        rows = ["    " + ", ".join(f"0x{byte:02x}" for byte in data[i:i + 8]) + "," for i in range(0, len(data), 8)]
        sections.append(("#if" if not sections else "#elif") + " defined(" + macro + ")\n"
                        "static const unsigned char unix_block_bpf[] = {\n" + "\n".join(rows) + "\n};\n")
    return "".join(sections) + '#else\n#error "unsupported architecture for unix-block BPF filter"\n#endif\n'


def wrapper_source(fetch=None):
    """The unchanged upstream apply-seccomp.c at the pinned commit (Apache-2.0), checked against its digest."""
    import hashlib
    pins = json.loads((DGRAM / "source-pins.json").read_text(encoding="utf-8"))
    row = next(row for row in pins["sandbox_runtime"]["source_files"] if row["path"].endswith("/apply-seccomp.c"))
    if fetch is None:
        import urllib.request
        fetch = lambda url: urllib.request.urlopen(url, timeout=120).read()  # noqa: E731
    data = fetch(row["url"])
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise RuntimeError("The downloaded apply-seccomp.c differs from the pinned source")
    return data


def has_dgram_filter(package):
    wrapper = Path(package) / WRAPPER
    return wrapper.is_file() and wrapper.read_bytes().count(dgram_filters()["x86_64"]) == 1


def build_dgram_wrapper(package, *, cc="cc", fetch=None):
    """Compile the wrapper with the Unix-datagram filter and put it into the runtime package; returns its sha256."""
    import hashlib
    package = Path(package)
    wrapper = package / WRAPPER
    filters = dgram_filters()
    if not has_dgram_filter(package):
        with tempfile.TemporaryDirectory(prefix="seccomp-build-") as scratch:
            scratch = Path(scratch)
            (scratch / "apply-seccomp.c").write_bytes(wrapper_source(fetch))
            (scratch / "unix-block-bpf.h").write_text(filter_header(filters), encoding="utf-8")
            built = scratch / "apply-seccomp"
            command = [cc, "-O2", "-Wall", "-Wextra", "-I", str(scratch), "-o", str(built), str(scratch / "apply-seccomp.c")]
            try:
                run([command[0], "-static", *command[1:]], scratch)   # as the reviewed recipe links it
            except RuntimeError:
                run(command, scratch)                                # no static libc on this machine
            data = built.read_bytes()
            if data[:6] != b"\x7fELF\x02\x01" or data.count(filters["x86_64"]) != 1:
                raise RuntimeError("The built wrapper is not an x86-64 program with the pinned filter embedded once")
            stock = wrapper.with_name("apply-seccomp.stock")
            if not stock.exists():
                shutil.copy2(wrapper, stock)
            partial = wrapper.with_name("apply-seccomp.partial")
            shutil.copyfile(built, partial)
            partial.chmod(0o755)
            partial.replace(wrapper)
    return hashlib.sha256(wrapper.read_bytes()).hexdigest()
