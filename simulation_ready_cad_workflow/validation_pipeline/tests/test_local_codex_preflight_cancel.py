"""Replay the saved pre-Popen cancellation without starting WSL or a client."""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_transport, srt
from ..benchmark_sandbox.agents import codex_entry, codex_worker


FIXTURE = Path(__file__).parent / 'fixtures/local_codex_prelaunch_cancel.json'
SAVED_SHA256 = 'b5b2409b1f47105289554358414c7ba73141dbca336bb0ce5804754199a21792'


@dataclass
class PreflightPolicy:
    timeout_seconds: int = 90


class LocalCodexPreflightCancelTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = self.root / 'controller'
        (self.case / 'native-preflight').mkdir(parents=True)
        self.saved = json.loads(FIXTURE.read_bytes())
        self.config = {'controller_root': str(self.case), 'runtime': {
            'distribution': 'not-launched', 'python_executable': '/usr/bin/python3'},
            'preflight_launcher': self.saved['command'][2], 'trusted_public': '/public'}

    def replay(self, result=None, stdout=None):
        if stdout is not None:
            (self.case / 'native-preflight/stdout.log').write_text(stdout)
        output = io.StringIO()
        with patch.object(codex_worker, 'settings', return_value=PreflightPolicy()), \
             patch.object(codex_worker, 'run_srt_options', return_value={}), \
             patch.object(srt, 'run_srt', return_value=result if result is not None else self.saved) as run, \
             patch('sys.stdout', output):
            code = codex_worker.preflight(self.config, self.saved['command'][3])
        run.assert_called_once()
        receipt = json.loads((self.case / 'preflight.json').read_text())
        emitted = json.loads(output.getvalue())
        self.assertEqual(emitted, {'type': 'preflight', 'receipt': receipt})
        return code, receipt

    def test_exact_saved_prelaunch_cancel_preserves_cleanup_without_claiming_launch(self):
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), SAVED_SHA256)
        code, receipt = self.replay()
        self.assertEqual(code, 1)
        self.assertEqual(receipt['runtime'], self.saved)
        self.assertFalse(receipt['passed'])
        self.assertEqual(receipt['status'], 'cancelled')
        self.assertTrue(receipt['cancelled_before_launch'])
        self.assertTrue(receipt['cleanup_confirmed'])
        self.assertEqual(receipt['observed'], {})
        self.assertIsNone(receipt['original_codex_version'])
        for key in ('client_started', 'account_accessed', 'model_started'):
            self.assertIs(receipt[key], False)

    def test_other_missing_stdout_failures_are_not_silenced(self):
        changes = ({'status': 'launch_failed'}, {'status': 'completed'}, {'cleanup_confirmed': False},
                   {'input_released': True}, {'returncode': 0}, {'scratch_cleanup': 'retained'},
                   {'supervisor_pid': 123}, {'supervisor_identity': None}, {'namespace_inits': []},
                   {'launch_barrier_confirmed': False}, {'backend': 'unknown'})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(FileNotFoundError):
                self.replay({**self.saved, **change})
        for key in ('input_released', 'returncode', 'cleanup_confirmed', 'scratch_cleanup'):
            incomplete = dict(self.saved)
            incomplete.pop(key)
            with self.subTest(missing=key), self.assertRaises(FileNotFoundError):
                self.replay(incomplete)

    def test_present_preflight_output_keeps_existing_success_and_error_checks(self):
        output = 'CODEX_PAIR_VERSION=codex-cli 0.154.0\nCODEX_PAIR_ORDINARY_PREFLIGHT={"passed": true}\n'
        code, receipt = self.replay({'status': 'completed', 'returncode': 0, 'cleanup_confirmed': True}, output)
        self.assertEqual(code, 0)
        self.assertTrue(receipt['passed'])
        self.assertNotIn('cancelled_before_launch', receipt)
        with self.assertRaises(json.JSONDecodeError):
            self.replay(stdout='CODEX_PAIR_ORDINARY_PREFLIGHT={\n')

    def test_confirmed_cancel_flows_through_entry_and_formal_receipt_without_account_read(self):
        _, receipt = self.replay()
        job = {'config': self.config, 'run_root': str(self.root / 'host'), 'preflight_only': False,
               'runtime_profile': {'normal_account_source': str(self.root / 'must-not-be-read.json')}}
        before = {'returncode': 1, 'rows': [{'type': 'preflight', 'receipt': receipt}]}
        cancel = threading.Event()
        cancel.set()
        with patch.object(codex_entry, '_invoke', return_value=before) as invoke, \
             patch.object(codex_entry.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, b'{}', b'')) as stage:
            backend = codex_entry._run(job, input_release_event=threading.Event(), cancel_event=cancel,
                                      report=lambda row: None, synthetic=None)
        invoke.assert_called_once()
        stage.assert_called_once()
        self.assertFalse(backend['passed'])
        self.assertTrue(backend['cleanup_confirmed'])
        self.assertFalse(backend['account_accessed'])
        self.assertFalse(backend['model_started'])
        output = self.root / 'formal'
        output.mkdir()
        mapping = {'receipt': backend, 'events': self.root / 'absent-events', 'work': self.root / 'absent-work',
                   'session': self.root / 'absent-session', 'response': self.root / 'absent-response'}
        request = {'client': 'codex', 'role': 'author', 'model': 'gpt-6-astra',
                   'runtime_profile': {'backend': 'local_wsl'}}
        with patch.object(formal_transport, '_local', return_value=mapping):
            formal = formal_transport.run_turn(request, output, cancel)
        self.assertEqual(formal['status'], 'cancelled')
        self.assertFalse(formal['passed'])
        self.assertTrue(formal['cleanup_confirmed'])
        self.assertFalse(formal['client_completed'])
        self.assertFalse(formal['artifacts_released'])
        self.assertIsNone(formal['session_id'])
        self.assertEqual(formal['backend_receipt']['preflight']['runtime'], self.saved)


if __name__ == '__main__':
    unittest.main()
