"""Build a tiny gzip/newc initramfs from explicitly named files only.

The caller supplies an already verified static Linux BusyBox binary. This
builder copies it verbatim; it does not certify its provenance or ABI. Device
nodes are archive records only: this module never calls host mknod or mounts.
"""

from __future__ import annotations

import argparse
import gzip
import io
from pathlib import Path, PurePosixPath
import stat
from typing import Mapping


OWN_MARKER = b"GUEST_OWN_READ_MARKER_V1\n"
APPLETS = (
    "sh", "mount", "readlink", "cat", "test", "mkdir", "poweroff",
    "echo", "printf", "sync", "sleep",
)


def _guest_name(value: str) -> str:
    if not isinstance(value, str) or not value.startswith("/") or value.startswith("//"):
        raise ValueError("extra file names must be absolute guest paths")
    if "\x00" in value or "\\" in value or ".." in value.split("/"):
        raise ValueError("extra file names cannot contain NUL, backslash or '..'")
    path = PurePosixPath(value)
    if path == PurePosixPath("/") or str(path) != value:
        raise ValueError("extra file names must be normalized non-root paths")
    return value[1:]


def _entry(stream: io.BytesIO, name: str, mode: int, data: bytes = b"",
           *, inode: int, rdev: tuple[int, int] = (0, 0)) -> None:
    encoded = name.encode("utf-8") + b"\x00"
    values = (
        inode, mode, 0, 0, 2 if stat.S_ISDIR(mode) else 1, 0,
        len(data), 0, 0, rdev[0], rdev[1], len(encoded), 0,
    )
    if any(value < 0 or value > 0xFFFFFFFF for value in values):
        raise ValueError("newc field exceeds its 32-bit range")
    stream.write(b"070701" + b"".join(f"{value:08x}".encode("ascii") for value in values))
    stream.write(encoded)
    stream.write(b"\x00" * (-stream.tell() % 4))
    stream.write(data)
    stream.write(b"\x00" * (-stream.tell() % 4))


def build_initramfs(output: str | Path, busybox_path: str | Path,
                    extra_files: Mapping[str, bytes | Path] | None = None) -> dict:
    """Write a new archive, refusing overwrite or reserved guest-name changes.

    ``extra_files`` maps exact absolute guest paths to bytes or explicit local
    Path objects. Extra files are ordinary mode-0444 inputs. No directory is
    traversed and no symlink target from an archive is evaluated on the host.
    """
    binary_path = Path(busybox_path)
    if not binary_path.is_file():
        raise ValueError("busybox_path must name a regular readable file")
    binary = binary_path.read_bytes()
    if not binary.startswith(b"\x7fELF"):
        raise ValueError("busybox_path must contain a Linux ELF executable")
    init = Path(__file__).with_name("init").read_bytes()
    if not init.startswith(b"#!/bin/sh\n") or b"\r" in init:
        raise ValueError("init must use a /bin/sh shebang and LF line endings")

    # name -> (mode, payload, device major/minor)
    entries = {
        name: (stat.S_IFDIR | 0o755, b"", (0, 0))
        for name in (".", "bin", "dev", "proc", "sys", "tmp", "inputs")
    }
    entries["tmp"] = (stat.S_IFDIR | 0o1777, b"", (0, 0))
    entries.update({
        "bin/busybox": (stat.S_IFREG | 0o755, binary, (0, 0)),
        "init": (stat.S_IFREG | 0o755, init, (0, 0)),
        "inputs/own.txt": (stat.S_IFREG | 0o444, OWN_MARKER, (0, 0)),
        "dev/console": (stat.S_IFCHR | 0o600, b"", (5, 1)),
        "dev/null": (stat.S_IFCHR | 0o666, b"", (1, 3)),
    })
    entries.update({
        "bin/" + applet: (stat.S_IFLNK | 0o777, b"busybox", (0, 0))
        for applet in APPLETS
    })
    for target, source in (extra_files or {}).items():
        name = _guest_name(target)
        if name in entries or name == "TRAILER!!!":
            raise ValueError("extra files cannot replace a reserved or duplicate guest entry")
        ancestors = list(PurePosixPath(name).parents)[:-1]
        for ancestor in reversed(ancestors):
            directory = str(ancestor)
            existing = entries.get(directory)
            if existing is not None and not stat.S_ISDIR(existing[0]):
                raise ValueError("extra file parent must be a guest directory")
            entries.setdefault(directory, (stat.S_IFDIR | 0o755, b"", (0, 0)))
        if not isinstance(source, (bytes, Path)):
            raise TypeError("extra file sources must be bytes or explicit Path objects")
        data = source if isinstance(source, bytes) else source.read_bytes()
        entries[name] = (stat.S_IFREG | 0o444, data, (0, 0))

    stream = io.BytesIO()
    # Each parent directory precedes its children, with stable ordering.
    for inode, name in enumerate(sorted(entries, key=lambda item: (item.count("/"), item)), 1):
        mode, data, rdev = entries[name]
        _entry(stream, name, mode, data, inode=inode, rdev=rdev)
    _entry(stream, "TRAILER!!!", 0, inode=len(entries) + 1)
    stream.write(b"\x00" * (-stream.tell() % 512))
    raw = stream.getvalue()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=target, mtime=0) as zipped:
            zipped.write(raw)
    return {"archive": str(output), "entry_count": len(entries),
            "uncompressed_bytes": len(raw), "compressed_bytes": output.stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--busybox", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import json
    print(json.dumps(build_initramfs(args.output, args.busybox), sort_keys=True))
