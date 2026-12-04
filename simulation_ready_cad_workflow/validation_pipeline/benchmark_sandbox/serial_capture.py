"""Keep QEMU's nonblocking serial writer off the bounded output pipe."""
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def run_spooled(command, output_path, *, capture_limit_bytes, env=None):
    """Run one owned child, retaining its private canonical stdout on failure.

    The child's regular file has a one-byte overflow sentinel beyond the public
    capture bound. That byte is diagnostic only and is never forwarded. The
    parent keeps monitoring the file while the downstream pipe is full.
    """
    import resource

    if type(capture_limit_bytes) is not int or capture_limit_bytes < 1:
        raise ValueError('A positive serial capture bound is required')
    path = Path(output_path)
    writer = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    reader = None
    child = None
    stdout_fd = None
    previous_blocking = None
    previous_term = None

    def child_limit():
        limit = capture_limit_bytes + 1
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    try:
        reader = os.open(path, os.O_RDONLY)
        sys.stdout.flush()
        stdout_fd = sys.stdout.fileno()
        previous_blocking = os.get_blocking(stdout_fd)
        os.set_blocking(stdout_fd, True)
        previous_term = signal.signal(signal.SIGTERM, interrupted)
        child = subprocess.Popen(command, stdin=None, stdout=writer, stderr=None,
                                 env=env, preexec_fn=child_limit)
        offset = 0
        while True:
            returncode = child.poll()
            size = os.fstat(reader).st_size
            if size > capture_limit_bytes:
                raise ValueError('Canonical serial file exceeds its capture bound')
            if offset < size:
                try:
                    ready = select.select([], [stdout_fd], [], 0.05)[1]
                except InterruptedError:
                    continue
                if not ready:
                    continue
                data = os.pread(reader, min(select.PIPE_BUF, size - offset), offset)
                if not data:
                    raise RuntimeError('Canonical serial file ended before its recorded size')
                pending = memoryview(data)
                while pending:
                    try:
                        written = os.write(stdout_fd, pending)
                    except InterruptedError:
                        continue
                    if written == 0:
                        raise BrokenPipeError('Serial output made no progress')
                    pending = pending[written:]
                offset += len(data)
            elif returncode is not None:
                return returncode
            else:
                time.sleep(0.01)
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if previous_term is not None:
            signal.signal(signal.SIGTERM, previous_term)
        if stdout_fd is not None and previous_blocking is not None:
            os.set_blocking(stdout_fd, previous_blocking)
        if reader is not None:
            os.close(reader)
        os.close(writer)
