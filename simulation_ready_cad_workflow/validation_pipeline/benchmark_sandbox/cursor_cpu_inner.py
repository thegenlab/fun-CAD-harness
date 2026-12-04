"""In-sandbox Cursor launcher: one-file login handoff, removed before the prompt is released.

stdin carries the login document (from the trusted controller). The launcher
makes itself non-dumpable, writes the login where the original client expects
it, starts the client with a held stdin, waits until the client has read and
closed the login file and consumed the stdin sentinel, deletes the file, and
only then writes the prompt. The client's stdout (stream-json) is relayed
unchanged to stdout.
"""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import termios
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from startup_observation import SingleFileObservation  # noqa: E402

STARTUP_SECONDS = 180


def queued(descriptor):
    value = bytearray(4)
    fcntl.ioctl(descriptor, termios.FIONREAD, value, True)
    return struct.unpack('I', value)[0]


def write_all(descriptor, data):
    """Relay bytes to a pipe that the sandbox may hand over in non-blocking mode."""
    import select
    view = memoryview(data)
    while view:
        try:
            view = view[os.write(descriptor, view):]
        except BlockingIOError:
            select.select([], [descriptor], [], 1.0)


def gateway_main(config):
    """Local provider mode: no Cursor login; the adapter serves Cursor on loopback."""
    from cursor_gateway_shim import serve
    out = sys.stdout.fileno()
    # The SRT stdout pipe can arrive non-blocking; a burst of stream-json (thinking deltas)
    # then raised BlockingIOError and killed the turn. Relay with blocking writes.
    try:
        os.set_blocking(out, True)
    except OSError:
        pass
    receipt = {'mode': 'gateway', 'gateway_started': False, 'prompt_released': False}
    error, client = None, None
    try:
        server, base_url = serve(config['gateway'])
        receipt['gateway_started'] = True
        argv = [base_url if part == '{gateway}' else part for part in config['argv']]
        environment = dict(os.environ, **config['env'])
        with open(config['stderr'], 'xb') as stderr, open(config['prompt'], 'rb') as prompt:
            client = subprocess.Popen(argv, stdin=prompt, stdout=subprocess.PIPE, stderr=stderr,
                                      env=environment, cwd=config['cwd'], start_new_session=True)
            receipt['prompt_released'] = True
            for line in client.stdout:
                write_all(out, line)
            client.wait()
        server.shutdown()
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        if client is not None and client.poll() is None:
            try:
                os.killpg(client.pid, 15)
                client.wait(timeout=10)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                os.killpg(client.pid, 9)
                client.wait()
    receipt.update(error=error, returncode=None if client is None else client.returncode)
    Path(config['receipt']).write_text(json.dumps(receipt, indent=2))
    return 0 if error is None and client is not None and client.returncode == 0 else 1


def main():
    # Same-uid tools must not read this process's memory (it briefly holds the login).
    ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0
    config = json.loads(Path(sys.argv[1]).read_text())
    if config.get('gateway'):
        return gateway_main(config)
    receipt = {'auth_written': False, 'auth_read_close_observed': False, 'sentinel_consumed': False,
               'auth_removed_before_prompt': False, 'prompt_released': False}
    login = sys.stdin.buffer.read()
    json.loads(login)
    folder = Path(os.environ['XDG_CONFIG_HOME']) / 'cursor'
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    auth = folder / 'auth.json'
    with os.fdopen(os.open(auth, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as stream:
        stream.write(login)
    del login
    receipt['auth_written'] = True
    observer = SingleFileObservation(auth)
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b'\n')
    environment = dict(os.environ, **config['env'])
    with open(config['stderr'], 'xb') as stderr:
        client = subprocess.Popen(config['argv'], stdin=read_fd, stdout=subprocess.PIPE, stderr=stderr,
                                  env=environment, cwd=config['cwd'], start_new_session=True)

        def relay():
            # As in gateway_main: the runtime's stdout pipe can be non-blocking (node made the shared file
            # description so), and a BlockingIOError here ended this thread and left Cursor's output unread
            # for the rest of the turn (seen inside gVisor, where the pipe fills more often).
            out = sys.stdout.fileno()
            for line in client.stdout:
                write_all(out, line)
        reader = threading.Thread(target=relay, daemon=True)
        reader.start()
        error = None
        try:
            started = time.monotonic()
            while not (receipt['auth_read_close_observed'] and receipt['sentinel_consumed']):
                if client.poll() is not None:
                    raise RuntimeError('Cursor exited before its startup completed')
                if time.monotonic() - started > STARTUP_SECONDS:
                    raise TimeoutError('Cursor did not read its login and stdin during startup')
                observer.update()
                if observer.write_close_seen:
                    raise RuntimeError('Cursor rewrote the login file during startup')
                receipt['auth_read_close_observed'] = observer.open_seen and observer.read_close_seen
                receipt['sentinel_consumed'] = queued(read_fd) == 0
                time.sleep(.05)
            os.close(read_fd)
            read_fd = None
            auth.unlink()
            observer.close()
            observer = None
            receipt['auth_removed_before_prompt'] = not auth.exists()
            if not receipt['auth_removed_before_prompt']:
                raise RuntimeError('Login file still present before prompt release')
            prompt = Path(config['prompt']).read_bytes()
            view = memoryview(prompt)
            while view:
                view = view[os.write(write_fd, view):]
            os.close(write_fd)
            write_fd = None
            receipt['prompt_released'] = True
            client.wait()
            reader.join()
            # A token refresh would recreate the file; never leave it for tools.
            receipt['auth_recreated_after_release'] = auth.exists()
            if auth.exists():
                auth.unlink()
        except BaseException as exc:
            error = {'type': type(exc).__name__, 'message': str(exc)}
            if client.poll() is None:
                try:
                    os.killpg(client.pid, 15)
                    client.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(client.pid, 9)
                    client.wait()
                except ProcessLookupError:
                    client.wait()
            if auth.exists():
                auth.unlink()
        finally:
            for descriptor in (read_fd, write_fd):
                if descriptor is not None:
                    os.close(descriptor)
            if observer is not None:
                observer.close()
    receipt.update(error=error, returncode=client.returncode)
    Path(config['receipt']).write_text(json.dumps(receipt, indent=2))
    return 0 if error is None and client.returncode == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
