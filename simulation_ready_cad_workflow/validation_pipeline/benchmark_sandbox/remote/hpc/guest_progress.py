"""Read this guest's own root-private CLI log; emit fixed public event kinds only."""
import argparse
import json
from pathlib import Path
import time

PREFIX = 'HPC_PAIR_EVENT='
CODEX_KINDS = {'turn.started', 'item.started', 'item.completed', 'turn.completed', 'turn.failed'}
CURSOR_KINDS = {'assistant', 'tool_call:started', 'tool_call:completed', 'result:success', 'result:error'}


def emit(kind, sequence=0):
    record = {'kind': kind, 'sequence': sequence, 'guest_monotonic': time.monotonic(),
              'guest_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    with open('/dev/console', 'w') as stream:
        stream.write(PREFIX + json.dumps(record, separators=(',', ':')) + '\n')
        stream.flush()


def watch(backend, log, stop, stop_timeout=None):
    position = 0
    pending = b''
    sequence = 0
    stop_deadline = None
    while True:
        if stop_timeout is not None and stop.exists():
            if stop_deadline is None:
                stop_deadline = time.monotonic() + stop_timeout
            elif time.monotonic() >= stop_deadline:
                emit('observation_error', sequence)
                return 1
        data = b''
        if log.is_file():
            with log.open('rb') as stream:
                stream.seek(position)
                data = stream.read(1048576)
                position = stream.tell()
            pending += data
            while b'\n' in pending:
                raw, pending = pending.split(b'\n', 1)
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    emit('observation_error', sequence)
                    return 1
                kind = event.get('type')
                if backend == 'cursor' and kind in {'tool_call', 'result'}:
                    kind += ':' + str(event.get('subtype', ''))
                if kind in (CODEX_KINDS if backend == 'codex' else CURSOR_KINDS):
                    sequence += 1
                    emit(kind, sequence)
            if len(pending) > 1048576:
                emit('observation_error', sequence)
                return 1
        if stop.exists():
            if data:
                continue
            if pending:
                emit('observation_error', sequence)
                return 1
            emit('observer_finished', sequence)
            return 0
        time.sleep(.05)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--emit', choices=['ready', 'prompt_released', 'client_finished'])
    parser.add_argument('--backend', choices=['codex', 'cursor'])
    parser.add_argument('--log', type=Path)
    parser.add_argument('--stop', type=Path)
    parser.add_argument('--stop-timeout', type=int)
    args = parser.parse_args()
    if args.emit:
        emit(args.emit)
    else:
        if not args.backend or not args.log or not args.stop:
            parser.error('A fixed backend, own log and own stop file are required')
        if args.stop_timeout is not None and args.stop_timeout <= 0:
            parser.error('Post-client observer cleanup must have a positive bound')
        raise SystemExit(watch(args.backend, args.log, args.stop, args.stop_timeout))
