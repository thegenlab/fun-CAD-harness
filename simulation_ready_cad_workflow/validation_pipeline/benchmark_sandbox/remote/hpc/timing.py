"""Trusted host timing for guest boot only; the Harness owns experiment time."""
import json

from ...execution import StartupGuard, validate_harness_control


def require_harness_control(seconds, control, cancel_event):
    if seconds is None:
        validate_harness_control(control, cancel_event)
    elif control is not None:
        raise ValueError('A Harness-controlled experiment must declare timeout_seconds null')


def guest_startup_guard(client, limits):
    expected = 'ready' if client == 'codex' else 'prompt_released'
    def ready_when(stream, line):
        if stream != 'stdout' or not line.startswith('HPC_PAIR_EVENT='):
            return False
        try:
            event = json.loads(line[len('HPC_PAIR_EVENT='):])
        except ValueError:
            return False
        return (isinstance(event, dict) and event.get('kind') == expected
                and event.get('sequence') == 0 and bool(event.get('guest_boot_id')))
    seconds = sum(limits[name] for name in ('public_boot_preflight_seconds', 'startup_seconds', 'handoff_seconds'))
    return StartupGuard(seconds, ready_when)
