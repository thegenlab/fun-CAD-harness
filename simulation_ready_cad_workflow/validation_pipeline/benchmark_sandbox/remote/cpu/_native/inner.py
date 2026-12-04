"""Trusted per-run Codex launcher. Prompt input is independent of login delivery."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time


sys.path.insert(0, str(Path(__file__).resolve().parent))
from plain_stdin import PlainStdin
from runtime_transport import normalize_runtime_proxies


def run_client(argv, prompt, *, environment, work, home, timeout, validation_only,
               clock_domain, cancel_event=None):
    """Drain output while plain stdin progresses under the same bounded cleanup."""
    home = Path(home)
    started = time.monotonic(); deadline = None if timeout is None else started + timeout
    process = None; writer = None; readers = []; selector_queue = queue.Queue(maxsize=32)
    stop_readers = threading.Event(); pending = b''; captured = 0; timed_out = cancelled = False
    error = None; streams_closed = set(); drain_deadline = None; cleanup_timed_out = False
    def pump(stream, name):
        try:
            while not stop_readers.is_set():
                chunk = os.read(stream.fileno(), 65536)
                packet = (name, chunk, time.monotonic(), datetime.now(timezone.utc).isoformat())
                while not stop_readers.is_set():
                    try: selector_queue.put(packet, timeout=.05); break
                    except queue.Full: pass
                if not chunk: break
        except OSError:
            if not stop_readers.is_set():
                try: selector_queue.put((name, b'', time.monotonic(), datetime.now(timezone.utc).isoformat()), timeout=.1)
                except queue.Full: pass
    with (home / 'events.jsonl').open('xb') as events, (home / 'client.stderr.log').open('xb') as errors:
        try:
            process = subprocess.Popen(argv, cwd=work, env=environment, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, close_fds=True, start_new_session=True,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            writer = PlainStdin(process.stdin, prompt)
            readers = [threading.Thread(target=pump, args=(stream, name), daemon=True)
                       for stream, name in ((process.stdout, 'stdout'), (process.stderr, 'stderr'))]
            for reader in readers: reader.start()
            while len(streams_closed) < 2 or process.poll() is None:
                if process.poll() is not None and drain_deadline is None:
                    drain_deadline = time.monotonic() + 2
                if drain_deadline is not None and time.monotonic() >= drain_deadline:
                    cleanup_timed_out = True
                    raise TimeoutError('Client exited but inherited output pipes did not close during finalization')
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True; break
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True; break
                writer.step()
                try: name, chunk, stamp, utc = selector_queue.get(timeout=.01)
                except queue.Empty: continue
                if not chunk:
                    streams_closed.add(name); continue
                captured += len(chunk)
                if captured > 8 * 1024 * 1024:
                    raise RuntimeError('Original client output exceeded the declared bound')
                if name == 'stderr':
                    errors.write(chunk); errors.flush(); continue
                pending += chunk
                while b'\n' in pending:
                    line, pending = pending.split(b'\n', 1)
                    try: value = json.loads(line)
                    except ValueError: value = {'type': 'non_json_stdout', 'text': line.decode('utf-8', 'replace')}
                    record = {'observed_utc': utc, 'observed_monotonic': stamp,
                              'source_clock_domain': clock_domain, 'event': value}
                    events.write((json.dumps(record) + '\n').encode()); events.flush()
            if not timed_out and not cancelled: process.wait(timeout=5)
        except BaseException as failure:
            error = {'type': type(failure).__name__, 'message': str(failure)}
        finally:
            if process is not None:
                if os.name == 'posix':
                    try: os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                elif process.poll() is None: process.terminate()
                if process.poll() is None:
                    try: process.wait(timeout=2)
                    except subprocess.TimeoutExpired: pass
                if os.name == 'posix':
                    try: os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                elif process.poll() is None: process.kill()
                if process.poll() is None: process.wait(timeout=2)
            stop_readers.set()
            if process is not None:
                if process.stdin is not None and not process.stdin.closed: process.stdin.close()
                for reader in readers: reader.join(timeout=2)
                process.stdout.close(); process.stderr.close()
    io_complete = not any(reader.is_alive() for reader in readers)
    result = {'returncode': None if process is None else process.returncode, 'timed_out': timed_out,
              'cancelled': cancelled, 'captured_bytes': captured, 'wall_seconds': time.monotonic()-started,
              'validation_only': validation_only, 'stdin': None if writer is None else writer.receipt(),
              'error': error, 'cleanup_timed_out': cleanup_timed_out, 'io_threads_stopped': io_complete,
              'owned_child_stopped': process is None or process.poll() is not None}
    result['input_delivered'] = writer is not None and writer.written == writer.total and writer.closed
    (home / 'client-result.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    home = Path(os.environ['HOME']); codex_home = home / '.codex'
    codex_home.mkdir(mode=0o700, exist_ok=True)
    (codex_home / 'tmp').mkdir(mode=0o700, exist_ok=True)
    # The outer trusted worker installs exactly one normal file in this fresh
    # HOME. The model never receives the login document as prompt input.
    deadline = time.monotonic() + 120
    while not (home / 'account-delivered.json').is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError('Trusted account delivery did not finish')
        time.sleep(.025)
    if not (codex_home / 'auth.json').is_file():
        raise RuntimeError('The expected per-run normal account file is absent')
    if config.get('model_api') is not None:
        sys.path.insert(0, config['public_code'])
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_api_provider import validate_original_api_key_file
        validate_original_api_key_file((codex_home / 'auth.json').read_bytes())
    (home / 'pre-model-ready.json').write_text(json.dumps({'ready': True, 'utc': datetime.now(timezone.utc).isoformat()}))
    prompt = sys.stdin.buffer.read()
    if not prompt or len(prompt) > 1024 * 1024:
        raise ValueError('Missing or excessive public prompt')
    sys.path.insert(0, config['public_code'])
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_policy import exec_command, sandbox_command
    policy = parse_policy(config['task_policy'], config['pair_root'], reserved_targets=('/proc', '/dev', '/sys'))
    common = {'codex_executable': config['runtime']['codex_executable'], 'client_home': str(home),
              'runtime_read_paths': config['runtime_read_paths']}
    if config['validation_only']:
        command = [config['runtime']['python_executable'], '-I', config['ordinary_command'], config['work']]
        argv = sandbox_command(policy, command, **common)
    else:
        argv = exec_command(policy, model=config['model'], reasoning_effort=config['reasoning_effort'],
                            model_api=config.get('model_api'), **common)
    environment = normalize_runtime_proxies(os.environ); environment['CODEX_HOME'] = str(codex_home)
    if config.get('formal_turn'):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import codex_arguments
        argv = codex_arguments(argv, config['formal_turn'])
    from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_api_provider import api_client_environment
    environment = api_client_environment(environment, config.get('model_api'))
    if config.get('formal_turn'):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.native_visual_hook import configure
        argv = configure(argv, config['formal_turn'], python_executable=config['runtime']['python_executable'],
                         private_home=home, environment=environment)
    cancel = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: cancel.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = run_client(argv, prompt, environment=environment, work=config['work'], home=home,
            timeout=config['authoring_timeout_seconds'], validation_only=config['validation_only'],
            clock_domain=config['source_clock_domain'], cancel_event=cancel)
    finally:
        for sig, handler in previous.items(): signal.signal(sig, handler)
    if config.get('formal_turn'):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.native_visual_hook import audit_summary
        visual = audit_summary(home)
        if visual is not None:
            result['native_visual_guard'] = visual
            (home / 'client-result.json').write_text(json.dumps(result, indent=2))
    if result['timed_out']: return 124
    if result['cancelled']: return 125
    if result['error'] or not result['io_threads_stopped'] or not result['input_delivered']: return 1
    return result['returncode']



if __name__ == '__main__':
    raise SystemExit(main())
