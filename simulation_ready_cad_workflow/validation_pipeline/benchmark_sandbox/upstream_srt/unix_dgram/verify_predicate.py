"""Compare compiled classic BPF decisions without installing a kernel filter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


ALLOW = 0x7fff0000
ERRNO_EPERM = 0x00050001
ARCHES = {"x86_64": (0xc000003e, 41), "aarch64": (0xc00000b7, 198)}


def load(path: Path):
    blob = path.read_bytes()
    if not blob or len(blob) % 8:
        raise ValueError("Invalid classic BPF byte length")
    return list(struct.iter_unpack("<HBBI", blob))


def run(instructions, arch, nr, args=(0, 0, 0, 0, 0, 0)):
    data = struct.pack("<IIQ6Q", nr & 0xffffffff, arch, 0, *args)
    accumulator = 0
    pc = 0
    for _ in range(len(instructions) + 1):
        if not 0 <= pc < len(instructions):
            raise ValueError("BPF program leaves its instruction range")
        opcode, yes, no, value = instructions[pc]
        pc += 1
        if opcode == 0x20:  # BPF_LD | BPF_W | BPF_ABS
            if value > len(data) - 4:
                raise ValueError("BPF load leaves struct seccomp_data")
            accumulator = struct.unpack_from("<I", data, value)[0]
        elif opcode == 0x54:  # BPF_ALU | BPF_AND | BPF_K
            accumulator &= value
        elif opcode == 0x15:  # BPF_JMP | BPF_JEQ | BPF_K
            pc += yes if accumulator == value else no
        elif opcode == 0x25:  # BPF_JMP | BPF_JGT | BPF_K
            pc += yes if accumulator > value else no
        elif opcode == 0x35:  # BPF_JMP | BPF_JGE | BPF_K
            pc += yes if accumulator >= value else no
        elif opcode == 0x45:  # BPF_JMP | BPF_JSET | BPF_K
            pc += yes if accumulator & value else no
        elif opcode == 0x05:  # BPF_JMP | BPF_JA
            pc += value
        elif opcode == 0x06:  # BPF_RET | BPF_K
            return value
        else:
            raise ValueError(f"Unsupported BPF opcode: {opcode:#x}")
    raise ValueError("BPF program did not terminate")


def check(root: Path):
    original = (root / "upstream/seccomp-unix-block.c").read_bytes()
    candidate = (root / "candidate/seccomp-unix-block.c").read_bytes()
    io_start = b"    /* Block io_uring entirely."
    assert original.split(io_start, 1)[1] == candidate.split(io_start, 1)[1]
    assert (root / "upstream/apply-seccomp.c").read_bytes() == (root / "candidate/apply-seccomp.c").read_bytes()
    cases = []
    domains = (0, 1, 2, 10, 16, 0x100000001, 0xffffffff00000001, 0xffffffffffffffff)
    flags = (0, 0x800, 0x80000, 0x80800, 0x10000, 0x100000000, 0xffffffff00000000)
    for architecture, (arch, socket_nr) in ARCHES.items():
        paths = [root / "build" / (prefix + architecture + ".bpf") for prefix in ("baseline-", "candidate-")]
        baseline, patched = (load(path) for path in paths)
        comparisons = 0
        changed = 0
        for domain in domains:
            for low_type in range(16):
                for flag in flags:
                    socket_type = low_type | flag
                    args = (domain, socket_type, 0, 0, 0, 0)
                    old, new = run(baseline, arch, socket_nr, args), run(patched, arch, socket_nr, args)
                    unix = domain & 0xffffffff == 1
                    intended = unix and socket_type & 0xf == 2
                    assert old == (ERRNO_EPERM if unix else ALLOW), (architecture, args, old)
                    assert new == (ALLOW if intended or not unix else ERRNO_EPERM), (architecture, args, new)
                    assert (old != new) == intended
                    changed += old != new
                    comparisons += 1
        for nr in (*range(1024), 0x40000000 + socket_nr, 0xffffffff):
            if nr == socket_nr:
                continue
            for args in ((0, 0, 0, 0, 0, 0), (1, 2, 0, 0, 0, 0)):
                assert run(baseline, arch, nr, args) == run(patched, arch, nr, args), (architecture, nr)
                comparisons += 1
        for nr in (425, 426, 427):
            assert run(patched, arch, nr, (1, 2, 0, 0, 0, 0)) == ERRNO_EPERM
        for other_arch in (0, 0x40000003, *(value[0] for value in ARCHES.values() if value[0] != arch)):
            for nr in (socket_nr, 425, 426, 427):
                assert run(baseline, other_arch, nr) == run(patched, other_arch, nr)
                comparisons += 1
        cases.append({"architecture": architecture, "comparisons": comparisons,
                      "intentional_datagram_differences": changed,
                      "baseline_instructions": len(baseline), "candidate_instructions": len(patched),
                      "files": [{"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                for path in paths]})
    return {"status": "source_and_bpf_candidate_verified", "kernel_filter_applied": False,
            "real_if_nametoindex_tested": False, "private_ipc_isolation_accepted": False,
            "wrapper_identical": True, "io_uring_source_block_identical": True, "architectures": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(json.dumps(check(args.root), indent=2))
