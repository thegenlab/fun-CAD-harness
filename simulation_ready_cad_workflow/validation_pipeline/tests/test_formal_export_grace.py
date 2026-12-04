"""Post-model archive export gets time without extending author work."""
import json
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_guest_transport as transport
from ..benchmark_sandbox import formal_limits, formal_transport
from ..benchmark_sandbox.remote.hpc import formal_generation, runner
from . import test_benchmark_formal_guest as guest_fixtures


class FormalExportGraceTests(unittest.TestCase):
    def observe_stop(self, elapsed_after_stop, delivered=True):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'output'
            output.mkdir()
            reference = root / 'reference'
            reference.mkdir()
            (root / 'prompt.txt').write_text('PUBLIC FIXTURE')
            (root / 'schema.json').write_text('{"type":"object"}')
            account = root / 'synthetic-account.json'
            account.write_text('{"fixture":"synthetic-test-only"}')
            cancel = threading.Event()
            scoped_cancel = threading.Event()
            clock = {'now': 100.0}
            times = iter([100.0, 100.0 + elapsed_after_stop])
            class StopEvent:
                def wait(self, _seconds):
                    try:
                        clock['now'] = next(times)
                        return False
                    except StopIteration:
                        return True
                def set(self):
                    pass
            events = iter([scoped_cancel, StopEvent()])
            class ObserverThread:
                def __init__(self, target, **_kwargs):
                    self.target = target
                def start(self):
                    cancel.set()
                    self.target()
                def join(self, timeout=None):
                    pass
                def is_alive(self):
                    return False
            def prepare(_spec, bundle, **kwargs):
                payload = Path(bundle) / 'payload'
                payload.mkdir(parents=True)
                (payload / 'launch-plan.json').write_text('{"case":"fixture"}')
                self.assertIsNone(json.loads(Path(_spec).read_text())['timeout_seconds'])
                return {}
            profile = {'backend': 'hpc_nsjail_guest', 'normal_account_source': str(account)}
            request = {'client': 'cursor', 'reference_source': str(reference),
                'response_schema_file': str(root / 'schema.json'), 'prompt_file': str(root / 'prompt.txt'),
                'model': 'original-model', 'work_source': str(root)}
            layout = {'root': str(root / 'guest'), 'reference': '/reference'}
            sent_at = []
            def stop(_directory):
                sent_at.append(clock['now'])
                return delivered
            native_receipt = {'cleanup_confirmed': False, 'passed': False}
            with patch.object(formal_transport, 'backend_profile', return_value=profile), \
                 patch.object(formal_transport, 'describe_layout', return_value=layout), \
                 patch.object(transport, 'prepare_hpc', side_effect=prepare), \
                 patch.object(transport, 'threading', types.SimpleNamespace(
                     Event=lambda: next(events), Thread=ObserverThread)), \
                 patch.object(transport.time, 'monotonic', side_effect=lambda: clock['now']), \
                 patch.object(transport, 'send_stop', side_effect=stop), \
                 patch.object(runner, 'run_prepared', return_value=native_receipt) as launch:
                result = transport.run_guest_turn(request, profile, output, cancel, lambda _event: None)
            self.assertEqual(sent_at, [100.0] if delivered else [100.0, 100.0 + elapsed_after_stop])
            self.assertIs(launch.call_args.kwargs['cancel_event'], scoped_cancel)
            self.assertEqual(json.loads((output / 'sources/task.json').read_text())['model'], 'original-model')
            return result['receipt']['formal_stop'], scoped_cancel.is_set()

    def test_stop_is_immediate_but_export_is_not_cancelled_at_sixty_seconds(self):
        state, forced = self.observe_stop(61)
        self.assertTrue(state['stop_sent'])
        self.assertFalse(state['forced_outer_cancel'])
        self.assertFalse(forced)

    def test_host_export_allowance_covers_guest_agent_cleanup_before_capture(self):
        state, forced = self.observe_stop(formal_limits.POST_MODEL_CAPTURE_SECONDS + 60)
        self.assertTrue(state['stop_sent'])
        self.assertFalse(state['forced_outer_cancel'])
        self.assertFalse(forced)

    def test_outer_cleanup_remains_bounded_after_export_allowance(self):
        self.assertEqual(formal_limits.POST_MODEL_CAPTURE_SECONDS, 6797)
        state, forced = self.observe_stop(formal_limits.POST_MODEL_CAPTURE_SECONDS + 121)
        self.assertTrue(state['stop_sent'])
        self.assertTrue(state['forced_outer_cancel'])
        self.assertTrue(forced)

    def test_failed_stop_delivery_keeps_short_model_termination_deadline(self):
        state, forced = self.observe_stop(61, delivered=False)
        self.assertFalse(state['stop_sent'])
        self.assertTrue(state['forced_outer_cancel'])
        self.assertTrue(forced)

    def test_formal_cursor_generated_finalization_uses_shared_bound(self):
        fixture = guest_fixtures.FormalGuestTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        payload = fixture.prepare('cursor')
        source = (payload / 'guest-init').read_text()
        expected = f'/bin/busybox timeout -s TERM -k 3 {formal_limits.POST_MODEL_CAPTURE_SECONDS} /bin/busybox sh /finalize-phase.sh'
        self.assertEqual(source.count(expected), 1)
        self.assertLess(source.index('guardian_exit=$?'), source.index(expected))
        plan = json.loads((payload / 'launch-plan.json').read_text())
        self.assertIsNone(plan['limits']['model_seconds'])
        frozen = (formal_generation.BASE / '_cursor/baseline/guest-init').read_text()
        self.assertNotIn(expected, frozen)
        task = json.loads((fixture.root / 'cursor-author.json').read_text())
        task.update(timeout_seconds=None, newremote_run_root='/runs/standalone-smoke')
        spec = fixture.root / 'smoke.json'
        spec.write_text(json.dumps(task))
        transport.prepare_hpc(spec, fixture.root / 'smoke')
        smoke = (fixture.root / 'smoke/payload/guest-init').read_text()
        self.assertIn('/bin/busybox timeout -s TERM -k 3 60 /bin/busybox sh /finalize-phase.sh', smoke)
        self.assertNotIn(expected, smoke)


if __name__ == '__main__':
    unittest.main()
