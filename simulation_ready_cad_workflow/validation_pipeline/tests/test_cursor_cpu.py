import json
from pathlib import Path
import tempfile
import unittest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import cursor_cpu


def call(name, result):
    return {'type': 'tool_call', 'subtype': 'completed', 'tool_call': {name: {'args': {}, 'result': result}}}


class CursorCpuPolicyTests(unittest.TestCase):
    def test_only_completed_web_or_mcp_calls_are_violations(self):
        self.assertIsNone(cursor_cpu.violation(call('webSearchToolCall', {'rejected': {'reason': 'User Rejected'}})))
        self.assertIsNone(cursor_cpu.violation(call('getMcpToolsToolCall', {'success': {'content': '{}'}})))
        self.assertIsNone(cursor_cpu.violation(call('shellToolCall', {'success': {'stdout': ''}})))
        self.assertEqual(cursor_cpu.violation(call('webSearchToolCall', {'success': {}}))['kind'], 'policy_violation')
        self.assertEqual(cursor_cpu.violation(call('webFetchToolCall', {'success': {}}))['tool'], 'webFetchToolCall')
        self.assertEqual(cursor_cpu.violation(call('mcpToolCall', {'success': {}}))['kind'], 'policy_violation')

    def test_guarded_settings_ignore_cursor_startup_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cli-config.json'
            mine = {'approvalMode': 'allowlist', 'permissions': {'allow': ['Shell(*)'], 'deny': []},
                    'autoAcceptWebSearch': False, 'sandbox': {'mode': 'disabled'}}
            path.write_text(json.dumps(mine))
            before = cursor_cpu.guarded_settings(path)
            path.write_text(json.dumps(dict(mine, sandbox={'mode': 'disabled', 'networkAccess': 'x'}, model='m')))
            self.assertEqual(cursor_cpu.guarded_settings(path), before)
            path.write_text(json.dumps(dict(mine, autoAcceptWebSearch=True)))
            self.assertNotEqual(cursor_cpu.guarded_settings(path), before)

    def test_planted_links_are_detected_and_not_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = root / 'state/chats/abc/sid'
            store.mkdir(parents=True)
            (store / 'store.db').write_bytes(b'mine')
            self.assertTrue(cursor_cpu.symlink_free(root / 'state/chats'))
            secret = root / 'peer'
            secret.mkdir()
            (secret / 'store.db').write_bytes(b'peer')
            hidden = root / 'state/chats/abc'
            hidden.chmod(0o100)  # traversable but not listable
            try:
                self.assertFalse(cursor_cpu.symlink_free(root / 'state/chats'))
            finally:
                hidden.chmod(0o700)
            (root / 'state/chats/abc/other').symlink_to(secret)
            self.assertFalse(cursor_cpu.symlink_free(root / 'state/chats'))
            (root / 'state/log').symlink_to(secret / 'store.db')
            self.assertIsNone(cursor_cpu.read_private(root / 'state/log'))
            self.assertEqual(cursor_cpu.read_private(store / 'store.db', 2), b'ne')

    def test_a_sandbox_that_never_started_the_launcher_is_not_reported_as_a_login_handoff(self):
        failed = {'status': 'launch_failed',
                  'error': {'type': 'UpstreamLaunchFailure', 'message': 'Trusted launch barrier was not reached'}}
        error = cursor_cpu.handoff_failure({}, failed, 'bwrap: loopback: Failed RTM_NEWADDR: No child processes\n',
                                           None, False)
        self.assertEqual(error, {'kind': 'sandbox', 'message': 'The sandbox did not start the Cursor launcher: Trusted '
                                 'launch barrier was not reached: bwrap: loopback: Failed RTM_NEWADDR: No child processes'})
        began = cursor_cpu.handoff_failure({'auth_written': True}, {'status': 'completed'}, '', None, False)
        self.assertEqual(began['message'], 'Cursor login handoff was not confirmed removed')
        # A launcher that wrote the login and failed before its receipt: the login left behind is what counts.
        left = cursor_cpu.handoff_failure({}, {'status': 'completed'}, '', None, True)
        self.assertEqual(left['message'], 'Cursor login handoff was not confirmed removed')

    def test_provider_errors_are_classified_for_account_pauses(self):
        success = {'type': 'result', 'subtype': 'success', 'is_error': False}
        self.assertIsNone(cursor_cpu.provider_error([success], 'usage limit'))
        self.assertEqual(cursor_cpu.provider_error([], 'Error: You have hit your usage limit')['kind'], 'quota')
        self.assertEqual(cursor_cpu.provider_error([], 'Error: 401 Unauthorized')['kind'], 'auth')
        self.assertEqual(cursor_cpu.provider_error([], "ActionRequiredError: Review Data Policy You must acknowledge Claude Fable 5's data retention policy")['kind'], 'auth')
        self.assertEqual(cursor_cpu.provider_error([{'type': 'error', 'message': 'boom'}], '')['kind'], 'provider')
        self.assertIsNone(cursor_cpu.provider_error([], ''))


if __name__ == '__main__':
    unittest.main()
