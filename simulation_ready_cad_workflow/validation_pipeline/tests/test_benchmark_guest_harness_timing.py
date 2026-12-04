"""Pure guest timing fixtures; run on the selected CPU allocation, not locally."""
import ast
import base64
import json
from pathlib import Path
import tempfile
import threading
import types
import subprocess
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution import HarnessControl
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import prepare_hpc
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.prepare import load_file_module
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.spec import budgets
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.timing import guest_startup_guard, require_harness_control


class GuestHarnessTimingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, client, seconds=None):
        root = self.root / client
        root.mkdir()
        (root / 'input').mkdir()
        (root / 'reference').mkdir()
        (root / 'prompt.txt').write_text('Read the public input and create an ordinary output.')
        (root / 'input/input.txt').write_text('PUBLIC')
        task = {'schema_version': 1, 'client': client, 'prompt_file': 'prompt.txt',
                'input_directory': 'input', 'reference_directory': 'reference',
                'newremote_run_root': str(root / 'fresh-run'),
                'model': None if client == 'cursor' else 'gpt-6-astra', 'timeout_seconds': seconds}
        source = root / 'task.json'
        source.write_text(json.dumps(task))
        result = prepare_hpc(source, root / 'package')
        return root / 'package/payload', result

    def test_null_codex_has_no_model_observer_or_outer_duration(self):
        payload, record = self.prepare('codex')
        guest = (payload / 'guest-init').read_text()
        subprocess.run(['/bin/sh', '-n', str(payload / 'guest-init')], check=True, timeout=5)
        self.assertIn('exec /opt/codex/codex exec', guest)
        self.assertNotIn('timeout -s TERM -k 5 None', guest)
        observer = next(line for line in guest.splitlines() if '--backend codex --log' in line)
        self.assertNotIn('/bin/busybox timeout', observer)
        self.assertIn('--stop-timeout 8', observer)
        self.assertIn('timeout -s TERM -k 5 30 /opt/codex/codex sandbox', guest)
        tree = ast.parse((payload / 'remote_payload.py').read_text())
        policy = next(node.value for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'policy' for target in node.targets))
        value = policy.args[0]
        timeout = next(v for k, v in zip(value.keys, value.values) if isinstance(k, ast.Constant) and k.value == 'timeout_seconds')
        self.assertIsNone(ast.literal_eval(timeout))
        self.assertEqual(record['budgets']['timer_owner'], 'harness')
        self.assertIsNone(record['budgets']['ssh_observation_seconds'])

    def test_null_cursor_validates_bootstrap_and_disables_only_experiment_timer(self):
        payload, _ = self.prepare('cursor')
        checks = load_file_module(payload / 'controller_checks.py', '_harness_cursor_checks')
        plan = json.loads((payload / 'launch-plan.json').read_text())
        contract = json.loads((payload / 'startup-contract.json').read_text())
        checks.validate_public_plan(plan, contract)
        guardian = (payload / 'guest_guardian.py').read_text()
        subprocess.run(['/bin/sh', '-n', str(payload / 'guest-init')], check=True, timeout=5)
        self.assertIn('deadline = None  # Experiment timing belongs to the trusted Harness.', guardian)
        self.assertIn('deadline = started + plan["limits"]["startup_seconds"]', guardian)
        self.assertIn("deadline = time.monotonic() + plan['limits']['handoff_seconds']", guardian)
        self.assertIn('deadline = time.monotonic() + plan["limits"]["cleanup_export_seconds"]', guardian)
        self.assertNotIn('time.monotonic() + plan["limits"]["model_seconds"]', guardian)
        guest = (payload / 'guest-init').read_text()
        self.assertIn('/bin/busybox timeout -s TERM -k 3 60 /bin/busybox sh /finalize-phase.sh', guest)
        tail = guest.split("cat > /finalize-phase.sh <<'FINALIZE_PHASE'\n", 1)[1].split('\nFINALIZE_PHASE\n', 1)[0]
        self.assertIn('/reference/collector.py --cleanup-agent', tail)
        self.assertIn('/reference/private_export.py', tail)
        self.assertIn('/reference/collector.py\n', tail)
        self.assertIn("runtime_profile['adapter_release_manifest']", (payload / 'remote_controller.py').read_text())
        for field, value in [('model_seconds', 60), ('timer_owner', 'task'), ('startup_seconds', None)]:
            invalid = json.loads(json.dumps(plan))
            invalid['limits'][field] = value
            with self.assertRaises(RuntimeError):
                checks.validate_public_plan(invalid, contract)

    def test_null_expiry_is_explicitly_bootstrap_only(self):
        payload, _ = self.prepare('cursor')
        checks = load_file_module(payload / 'controller_checks.py', '_harness_cursor_expiry')
        plan = json.loads((payload / 'launch-plan.json').read_text())
        def account(expiry):
            claim = base64.urlsafe_b64encode(json.dumps({'exp': expiry}).encode()).decode().rstrip('=')
            return json.dumps({'accessToken': 'fixture.' + claim + '.fixture', 'refreshToken': 'synthetic-only'})
        result = checks.minimum_account_expiry(account(1991), {}, plan['limits'], trusted_now=1000)
        self.assertEqual(result['required_remaining_seconds'], 990)
        self.assertEqual(result['validity_scope'], 'bootstrap_only')
        self.assertFalse(result['experiment_duration_covered'])
        self.assertFalse(result['refresh_requested'])
        with self.assertRaises(ValueError):
            checks.minimum_account_expiry(account(1990), {}, plan['limits'], trusted_now=1000)

    def test_explicit_harness_and_identical_event_are_required(self):
        cancel = threading.Event()
        control = HarnessControl(cancel)
        require_harness_control(None, control, cancel)
        for wrong_control, wrong_event in [(None, cancel), (control, None), (control, threading.Event()),
                                            ({'timer_owner': 'harness'}, cancel)]:
            with self.assertRaises(ValueError):
                require_harness_control(None, wrong_control, wrong_event)
        with self.assertRaises(ValueError):
            require_harness_control(60, control, cancel)
        require_harness_control(60, None, None)

    def test_host_entries_reject_null_without_control_before_host_or_account_work(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import runner
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu import cursor_guest
        payload, _ = self.prepare('codex')
        with patch.object(runner, 'load_runtime_profile', return_value={}), \
                patch.object(runner, 'verified_adapter') as adapter, self.assertRaises(ValueError):
            runner.run_prepared(payload.parent, '/unread/trusted-profile', cancel_event=threading.Event())
        adapter.assert_not_called()
        staged = (None, {'task': {'timeout_seconds': None}}, None, None, None, None, None)
        with patch.object(cursor_guest, 'load_runtime_profile', return_value={}), \
                patch.object(cursor_guest, '_verify_bundle', return_value=staged), \
                patch.object(cursor_guest, '_require_host') as host, self.assertRaises(ValueError):
            cursor_guest.run_prepared('/unused/bundle', {}, cancel_event=threading.Event())
        host.assert_not_called()

    def test_finite_hpc_uses_old_exact_adapter_signature_without_new_keywords(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import runner
        payload, _ = self.prepare('codex', 61)
        event = threading.Event()
        calls = []
        def old_adapter(policy, argv, output, *, cancel_event=None):
            calls.append(cancel_event)
            return {'status': 'completed', 'cleanup_confirmed': True}
        def phase(bundle, *, observed_run_nsjail, cancel_event, trusted_desktop_epoch, runtime_profile):
            result = observed_run_nsjail(None, ['synthetic-test'], '/unused/adapter-output')
            return {**result, 'passed': True}
        profile = {'normal_account_source': str(self.root / 'unread-account')}
        with patch.object(runner, 'load_runtime_profile', return_value=profile), \
                patch.object(runner, 'verified_adapter', return_value=(old_adapter, None, None)), \
                patch.object(runner, 'load_file_module', return_value=types.SimpleNamespace(run_prepared=phase)), \
                patch.object(runner.os, 'geteuid', return_value=0):
            result = runner.run_prepared(payload.parent, '/unused/profile', cancel_event=event)
        self.assertTrue(result['passed'])
        self.assertEqual(calls, [event])

    def test_startup_watch_ends_at_trusted_readiness_and_never_becomes_experiment_timer(self):
        for client, kind in [('codex', 'ready'), ('cursor', 'prompt_released')]:
            clock = [1.0]
            with patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution.time.monotonic', side_effect=lambda: clock[0]):
                guard = guest_startup_guard(client, budgets(None))
                guard.start()
                event = 'HPC_PAIR_EVENT=' + json.dumps({'kind': kind, 'sequence': 0, 'guest_boot_id': 'fixture'}) + '\n'
                guard.observe('stderr', event.encode())
                self.assertFalse(guard.ready)
                guard.observe('stdout', event[:-1].encode())
                self.assertFalse(guard.ready)
                guard.observe('stdout', b'\n')
                self.assertTrue(guard.ready)
                clock[0] = 1000000
                self.assertIsNone(guard.status())
                self.assertEqual(guard.snapshot()['scope'], 'startup_only')

    def test_finite_smoke_budget_remains_unchanged(self):
        limits = budgets(71)
        self.assertEqual(limits['outer_wall_seconds'], 611)
        self.assertEqual(limits['ssh_observation_seconds'], 731)
        self.assertNotIn('timer_owner', limits)
        payload, _ = self.prepare('cursor', 71)
        self.assertIn('deadline = time.monotonic() + plan["limits"]["model_seconds"]', (payload / 'guest_guardian.py').read_text())
        self.assertNotIn('bootstrap_only', (payload / 'controller_checks.py').read_text())


if __name__ == '__main__':
    unittest.main()
