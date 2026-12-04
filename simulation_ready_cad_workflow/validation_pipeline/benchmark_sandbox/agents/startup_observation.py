"""Prepared ordinary observation of one owned file and one owned stdin pipe.

No process memory, other-process descriptors or descriptor aliases are accessed.
This supplies ordering observations, never a claim about credential cache contents.
"""
from __future__ import annotations

import ctypes
import os
import struct


def queued_stdin_bytes(writer_fd):
    import fcntl
    import termios
    result = bytearray(4)
    fcntl.ioctl(writer_fd, termios.FIONREAD, result, True)
    return struct.unpack("I", result)[0]


def prepare_stdin_pipe():
    reader, writer = os.pipe2(os.O_CLOEXEC)
    try:
        if os.write(writer, b"\n") != 1 or queued_stdin_bytes(writer) != 1:
            raise RuntimeError("The controller-owned ordinary stdin prefix was not queued")
        return reader, writer
    except BaseException:
        os.close(reader)
        os.close(writer)
        raise


class SingleFileObservation:
    """Observe open/close metadata on the single supplied temporary file only."""
    def __init__(self, path):
        self.open_seen = False
        self.read_close_seen = False
        self.write_close_seen = False
        library = ctypes.CDLL(None, use_errno=True)
        library.inotify_init1.argtypes = [ctypes.c_int]
        library.inotify_init1.restype = ctypes.c_int
        library.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        library.inotify_add_watch.restype = ctypes.c_int
        self.fd = library.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "Single-file observation unavailable")
        self.wd = library.inotify_add_watch(self.fd, os.fsencode(path), 0x20 | 0x10 | 0x08)
        if self.wd < 0:
            error = ctypes.get_errno()
            os.close(self.fd)
            raise OSError(error, "Single-file observation unavailable")

    def update(self):
        while True:
            try:
                data = os.read(self.fd, 4096)
            except BlockingIOError:
                break
            position = 0
            while position + 16 <= len(data):
                wd, mask, _cookie, length = struct.unpack_from("iIII", data, position)
                position += 16 + length
                if wd != self.wd:
                    continue
                self.open_seen |= bool(mask & 0x20)
                self.read_close_seen |= bool(mask & 0x10)
                self.write_close_seen |= bool(mask & 0x08)

    def close(self):
        os.close(self.fd)
