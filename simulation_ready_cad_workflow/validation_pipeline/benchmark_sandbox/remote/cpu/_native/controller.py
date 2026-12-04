"""Scoped native-worker observation, copied from the accepted CPU controller seam."""
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time

from .plain_stdin import PlainStdin


def invoke(config, phase, account=None, cancel_event=None, report=None):
    if cancel_event is not None and cancel_event.is_set():
        return {'returncode': None, 'rows': [], 'cancelled': True, 'observation_error': None,
                'io_threads_stopped': True, 'owned_worker_stopped': True, 'cleanup_confirmed': True,
                'cleanup_confirmation_pending': False, 'worker_started': False}
    if phase == 'run' and config['controller_timeout_seconds'] is None and config.get('timer_owner') != 'harness':
        raise ValueError('Unbounded worker observation requires trusted Harness timing')
    command = [config['runtime']['python_executable'], '-I', '-B', config['trusted_public'] + '/worker.py',
               phase, config['config_path']]
    process = subprocess.Popen(command, stdin=subprocess.PIPE if account is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    packets = queue.Queue(maxsize=128)
    rows, stderr = [], bytearray()
    cancelled = False
    observation_error = None
    stop_deadline = None
    total = 0
    stop_readers = threading.Event()

    def reader(stream, kind):
        for line in iter(stream.readline, b''):
            while not stop_readers.is_set():
                try:
                    packets.put((kind, line), timeout=.05)
                    break
                except queue.Full:
                    pass
            if stop_readers.is_set():
                break

    readers = [threading.Thread(target=reader, args=(stream, kind), daemon=True)
               for stream, kind in ((process.stdout, 'stdout'), (process.stderr, 'stderr'))]
    for thread in readers:
        thread.start()
    writer = PlainStdin(process.stdin, account) if account is not None else None
    timeout = config['controller_timeout_seconds'] if phase == 'run' else 130
    deadline = None if timeout is None else time.monotonic() + timeout
    bootstrap_deadline = time.monotonic() + config.get('startup_timeout_seconds', 120) + 30 if timeout is None else None

    def request_cancel():
        nonlocal cancelled, stop_deadline
        if not cancelled:
            (Path(config['controller_root']) / 'cancel').touch()
            cancelled = True
            stop_deadline = time.monotonic() + 25
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()

    def accept(kind, line):
        nonlocal total, bootstrap_deadline
        total += len(line)
        if total > 16 * 1024 * 1024:
            raise RuntimeError('Owned worker observation exceeded its output bound')
        if kind == 'stderr':
            stderr.extend(line)
            return
        try:
            value = json.loads(line)
        except ValueError:
            return
        rows.append(value)
        if report is not None and value.get('type') == 'original_event':
            report(value)
        if phase == 'run' and value.get('type') == 'ready' and value.get('pre_model_ready') is True and not cancelled:
            bootstrap_deadline = None
            (Path(config['controller_root']) / 'release').touch()

    try:
        while process.poll() is None or not packets.empty():
            if cancel_event is not None and cancel_event.is_set():
                request_cancel()
            if deadline is not None and time.monotonic() > deadline:
                observation_error = {'type': 'TimeoutError'}
                request_cancel()
            if bootstrap_deadline is not None and time.monotonic() > bootstrap_deadline:
                observation_error = {'type': 'BootstrapTimeoutError'}
                request_cancel()
            if cancelled and time.monotonic() > stop_deadline:
                break
            if writer is not None and not cancelled:
                writer.step()
            try:
                accept(*packets.get(timeout=.05))
            except queue.Empty:
                continue
    except BaseException as error:
        observation_error = {'type': type(error).__name__}
        request_cancel()
    finally:
        if process.poll() is None:
            request_cancel()
            try:
                process.wait(timeout=max(.01, stop_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        pass
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        # Drain the bounded queue while the readers complete, avoiding a full
        # queue preventing normal reader shutdown after the worker exits.
        until = time.monotonic() + 3
        while (any(thread.is_alive() for thread in readers) or not packets.empty()) and time.monotonic() < until:
            try:
                accept(*packets.get(timeout=.05))
            except queue.Empty:
                pass
            except Exception as error:
                observation_error = observation_error or {'type': type(error).__name__}
                break
        stop_readers.set()
        for thread in readers:
            thread.join(timeout=1)
        if not any(thread.is_alive() for thread in readers):
            process.stdout.close()
            process.stderr.close()
    terminal = next((row.get('receipt', {}) for row in reversed(rows) if row.get('type') in ('terminal', 'preflight')), {})
    cleanup = terminal.get('cleanup_confirmed') is True or terminal.get('runtime', {}).get('cleanup_confirmed') is True
    cleanup = cleanup and process.poll() is not None and not any(thread.is_alive() for thread in readers)
    return {'returncode': process.returncode, 'rows': rows, 'stderr': stderr.decode('utf-8', 'replace'),
            'cancelled': cancelled, 'observation_error': observation_error,
            'io_threads_stopped': not any(thread.is_alive() for thread in readers),
            'owned_worker_stopped': process.poll() is not None, 'cleanup_confirmed': cleanup,
            'cleanup_confirmation_pending': not cleanup, 'owned_worker_pid': process.pid, 'worker_started': True}
