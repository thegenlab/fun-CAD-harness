"""Prepare public packages or explicitly run one on its trusted HPC host."""
import argparse
import json
import signal
import threading

from . import prepare_hpc, run_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='Only package operator-selected public input files')
    prepare.add_argument('--spec', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--planned-runtime', help='Public JSON outer_backend/runtime_descriptor frozen into the package')
    run = commands.add_parser('run', help='Explicitly start the prepared original client on the trusted HPC host')
    run.add_argument('--bundle', required=True)
    run.add_argument('--runtime-profile', required=True)
    run.add_argument('--trusted-now', type=float)
    args = parser.parse_args()
    if args.command == 'prepare':
        planned = None
        if args.planned_runtime:
            with open(args.planned_runtime, encoding='utf-8') as stream:
                planned = json.load(stream)
        result = prepare_hpc(args.spec, args.output, planned_runtime=planned)
        print(json.dumps({key: result[key] for key in ('output_directory', 'bundle_digest', 'client', 'guest_paths', 'runtime_started')}, indent=2))
        return 0
    cancel = threading.Event()
    old = {sig: signal.signal(sig, lambda _s, _f: cancel.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = run_prepared(args.bundle, args.runtime_profile, cancel_event=cancel, trusted_now=args.trusted_now)
        print(json.dumps({key: result.get(key) for key in ('passed', 'status', 'author_status', 'cleanup_confirmed', 'public_artifacts_released', 'controller_wall_seconds_including_cleanup')}, indent=2))
        return 0 if result.get('passed') else 1
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
