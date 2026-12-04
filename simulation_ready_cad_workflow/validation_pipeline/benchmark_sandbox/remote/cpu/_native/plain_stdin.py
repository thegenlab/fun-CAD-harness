"""Nonblocking plain-byte delivery. It never inserts a bootstrap prefix."""
import errno
import os


class PlainStdin:
    def __init__(self, stream, data):
        if not isinstance(data, bytes):
            raise TypeError('Plain stdin data must be bytes')
        self.stream = stream
        self.pending = memoryview(data)
        self.total = len(data)
        self.written = 0
        self.early_closed = False
        os.set_blocking(stream.fileno(), False)

    @property
    def closed(self):
        return self.stream.closed

    def step(self):
        if self.closed:
            return
        if self.pending:
            try:
                count = os.write(self.stream.fileno(), self.pending[:65536])
            except (BlockingIOError, InterruptedError):
                return
            except BrokenPipeError:
                self.early_closed = True
                self.stream.close()
                return
            except OSError as error:
                # CPython also treats Windows EINVAL as a closed stdin reader.
                if os.name != 'nt' or error.errno != errno.EINVAL:
                    raise
                self.early_closed = True
                self.stream.close()
                return
            self.pending = self.pending[count:]
            self.written += count
        if not self.pending:
            self.stream.close()

    def receipt(self):
        return {'total_bytes': self.total, 'written_bytes': self.written,
                'eof_sent': self.closed and not self.pending, 'receiver_closed_early': self.early_closed}
