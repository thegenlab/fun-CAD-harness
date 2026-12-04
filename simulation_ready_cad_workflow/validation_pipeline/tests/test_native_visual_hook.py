import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import native_visual_hook as hook
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_transport import normalize_request, _formal_config


class NativeVisualHookTests(unittest.TestCase):
    def event(self, command, **fields):
        return {'hook_event_name': 'PreToolUse', 'tool_name': 'Bash', 'tool_use_id': 'owned-call',
                'tool_input': {'command': command}, 'cwd': str(Path.cwd()), **fields}

    def test_native_denies_visual_and_keeps_ordinary_commands(self):
        with tempfile.TemporaryDirectory() as root:
            audit = Path(root) / 'audit.jsonl'
            self.assertEqual(hook.hook_result(self.event('echo ordinary'), audit), {})
            value = hook.hook_result(self.event('cat preview.png'), audit)
            self.assertEqual(value['hookSpecificOutput']['permissionDecision'], 'deny')
            self.assertEqual([json.loads(row)['decision'] for row in audit.read_text().splitlines()], ['allow', 'deny'])

    def test_native_visual_paths_with_spaces_deny_but_document_text_allows(self):
        import shlex
        with tempfile.TemporaryDirectory() as root:
            audit = Path(root) / 'audit.jsonl'
            for filename in ('preview 1.png', 'rendered views/front.png'):
                source = f'from pathlib import Path; Path({filename!r}).read_bytes()'
                result = hook.hook_result(self.event('python -c ' + shlex.quote(source)), audit)
                self.assertEqual(result['hookSpecificOutput']['permissionDecision'], 'deny')
                self.assertEqual(result['hookSpecificOutput']['permissionDecisionReason'], 'visual_artifact_access')
            source = 'from pathlib import Path; Path("DELIVERY.md").write_text("No preview.png")'
            self.assertEqual(hook.hook_result(self.event('python -c ' + shlex.quote(source)), audit), {})

    def test_bad_event_policy_exception_and_missing_audit_all_deny(self):
        with tempfile.TemporaryDirectory() as root:
            audit = Path(root) / 'audit.jsonl'
            for value in (None, {}, self.event('echo x', tool_input=None)):
                self.assertEqual(hook.hook_result(value, audit)['hookSpecificOutput']['permissionDecision'], 'deny')
            with patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.visual_policy.check_tool', side_effect=RuntimeError):
                self.assertEqual(hook.hook_result(self.event('echo x'), audit)['hookSpecificOutput']['permissionDecision'], 'deny')
            self.assertEqual(hook.hook_result(self.event('echo x'), Path(root) / 'missing/audit')['hookSpecificOutput']['permissionDecision'], 'deny')

    def test_interactive_input_is_not_an_unchecked_followup(self):
        with tempfile.TemporaryDirectory() as root:
            audit = Path(root) / 'audit.jsonl'
            for event in (self.event('bash', tool_name='write_stdin', tool_input={'chars': 'render scene.json\n'}), self.event('echo x', tool_input={'cmd': 'echo x', 'tty': True})):
                self.assertEqual(hook.hook_result(event, audit)['hookSpecificOutput']['permissionDecision'], 'deny')
            for inputs in ({'session_id': 1}, {'session_id': 1, 'chars': ''}):
                self.assertEqual(hook.hook_result(self.event('', tool_name='functions.write_stdin', tool_input=inputs), audit), {})

    def test_proof_must_match_all_native_components_and_outcomes(self):
        capabilities = {'binary_sha256': 'b', 'policy_sha256': 'p', 'hook_sha256': 'h'}
        proof = capabilities | {'native_denial_verified': True, 'ordinary_command_succeeded': True, 'view_image_absent': True}
        hook.verify_proof(proof, capabilities)
        for key in proof:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                hook.verify_proof(proof | {key: None}, capabilities)

    def test_baseline_does_no_probe_or_install(self):
        argv = ['codex', 'exec', '--ignore-user-config', '-']
        with patch.object(hook, 'install', side_effect=AssertionError), patch.object(hook, 'capability', side_effect=AssertionError):
            self.assertIs(hook.configure(argv, {}, python_executable='python', private_home='unused', environment={}), argv)

    def test_author_client_and_images_are_checked(self):
        for row in ({'client': 'cursor'}, {'client': 'codex', 'role': 'reviewer'},
                    {'client': 'codex', 'readonly': True}, {'client': 'codex', 'images': ['preview.png']}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                normalize_request(row | {'author_visual_policy': hook.POLICY})

    def test_missing_proof_fails_before_model_and_resume_flags_are_global(self):
        argv = ['codex', 'exec', '--ignore-user-config', 'resume', 'sid', '-']
        capabilities = {'binary_sha256': 'b', 'policy_sha256': 'p', 'hook_sha256': 'h'}
        proof = capabilities | {'native_denial_verified': True, 'ordinary_command_succeeded': True, 'view_image_absent': True}
        with tempfile.TemporaryDirectory() as root:
            with patch.object(hook, 'install', return_value=(Path(root), ['--strict-config'])), patch.object(hook, 'capability', return_value=capabilities):
                formal = {'author_visual_policy': hook.POLICY, 'session_id': 'sid'}
                with self.assertRaises(RuntimeError):
                    hook.configure(argv, formal, python_executable='python', private_home=root, environment={})
                configured = hook.configure(argv, formal | {'native_visual_capability': proof}, python_executable='python', private_home=root, environment={})
                self.assertEqual(configured, ['codex', 'exec', '--strict-config', 'resume', 'sid', '-'])

    def test_private_config_keeps_code_mode_and_shell_available(self):
        with tempfile.TemporaryDirectory() as root:
            folder, flags = hook.install(root, 'python')
            text = (Path(root) / '.codex/config.toml').read_text()
            self.assertIn('hooks.PreToolUse=', text)
            self.assertIn(str(folder).replace('\\', '\\\\'), text)
            self.assertIn('view_image', flags)
            self.assertNotIn('unified_exec', flags)
            self.assertNotIn('code_mode', flags)
            with self.assertRaises(FileExistsError):
                hook.install(root, 'python')

    def test_checked_audit_distinguishes_no_attempt_and_actual_block(self):
        proof = {'binary_sha256': 'b', 'policy_sha256': 'p', 'hook_sha256': 'h',
                 'native_denial_verified': True, 'ordinary_command_succeeded': True, 'view_image_absent': True}
        value = {'schema_version': 1, 'policy': hook.POLICY, 'scope': 'native_pretool_maintained_interfaces',
                 'capability': proof | {'guard_configured': True}, 'native_hook_calls_observed': 0,
                 'blocked_calls': 0, 'events': [], 'universal_program_analysis_claimed': False}
        self.assertEqual(hook.checked_audit(value, proof)['blocked_calls'], 0)
        blocked = value | {'events': [{'decision': 'deny', 'tool_use_id': 'call-1'}], 'native_hook_calls_observed': 1, 'blocked_calls': 1}
        self.assertEqual(hook.checked_audit(blocked, proof)['blocked_calls'], 1)
        with self.assertRaises(ValueError):
            hook.checked_audit(blocked | {'blocked_calls': 0}, proof)
        with self.assertRaises(ValueError):
            hook.checked_audit(None, proof)
        execution = {'type': 'item.completed', 'item': {'type': 'command_execution', 'id': 'one'}}
        with self.assertRaises(ValueError):
            hook.checked_audit(value, proof, [execution])
        allowed = value | {'events': [{'decision': 'allow', 'tool_use_id': 'native-one', 'tool_name': 'Bash'}], 'native_hook_calls_observed': 1}
        hook.checked_audit(allowed, proof, [execution, execution | {'type': 'item.started'}])


if __name__ == '__main__':
    unittest.main()
