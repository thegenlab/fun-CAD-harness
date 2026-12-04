import json
from pathlib import Path
import tempfile
import unittest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import claude_cpu


class ClaudeCpuTests(unittest.TestCase):
    def test_errors_are_classified_from_the_cli_result_text(self):
        ok = [{'type': 'result', 'subtype': 'success', 'is_error': False, 'result': '{}'}]
        self.assertIsNone(claude_cpu.provider_error(ok, '', 0))
        refusal = [{'type': 'result', 'is_error': True, 'stop_reason': 'refusal', 'result': '',
                    'usage': {'fallback_credit': None, 'server_tool_use': {}}}]
        self.assertEqual(claude_cpu.provider_error(refusal, '', 1)['kind'], 'refusal')
        poor = [{'type': 'result', 'is_error': True, 'result': 'API Error: 403 user quota insufficient, remaining quota: -0.15',
                 'usage': {'fallback_credit': None}}]
        self.assertEqual(claude_cpu.provider_error(poor, '', 1)['kind'], 'quota')
        self.assertEqual(claude_cpu.provider_error([{'type': 'result', 'is_error': True, 'result': 'API Error: 401 invalid api key'}], '', 1)['kind'], 'auth')

    def test_a_client_that_never_started_stops_for_runtime_repair(self):
        error = claude_cpu.provider_error([], '', None)
        self.assertEqual((error['kind'], error['needs_external_action']), ('sandbox', True))

    def test_gateway_timeouts_and_overload_are_transient_not_quota(self):
        # Real API relay failure from a B1 smoke run: the Cloudflare 524 body says "an overloaded origin".
        timeout = ('API Error: 524 {"title":"Error 524: A timeout occurred","status":524,"detail":"The origin web '
                   'server did not return a complete response within the 120-second Proxy Read Timeout window.",'
                   '"what_you_should_do":"**Wait and retry.** If the error persists, the website operator should check '
                   'for long-running processes or an overloaded origin."}. check your inference gateway (relay.example.com).')
        overloaded = 'API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
        for text in (timeout, overloaded):
            error = claude_cpu.provider_error([{'type': 'result', 'is_error': True, 'result': text}], '', 1)
            self.assertEqual(error['kind'], 'provider')
            self.assertNotIn('needs_external_action', error)
        self.assertEqual(claude_cpu.provider_error([{'type': 'result', 'is_error': True, 'result': 'API Error: 429 rate limit'}], '', 1)['kind'], 'quota')

    def test_only_an_inspectable_https_gateway_is_accepted(self):
        profile = {field: None for field in claude_cpu.PROFILE_FIELDS}
        profile.update(schema_version=1, backend='cpu_native_claude', api_credential='ccpool',
                       api_base_url='http://192.0.2.10:3000')
        with self.assertRaises(ValueError):
            claude_cpu.load_profile(profile)

    def test_anthropic_cache_counts_as_input(self):
        from simulation_ready_cad_workflow.validation_pipeline.cold_start.token_watch import normalize_token_usage
        usage = normalize_token_usage({'input_tokens': 12, 'cache_creation_input_tokens': 4000,
                                       'cache_read_input_tokens': 250000, 'output_tokens': 900})
        self.assertEqual((usage['input_tokens'], usage['cached_input_tokens'], usage['total_tokens']), (254012, 250000, 254912))

    def test_settings_and_watchdog_block_web_tools(self):
        self.assertIn('WebSearch', claude_cpu.settings(False)['permissions']['deny'])
        self.assertIn('Edit', claude_cpu.settings(True)['permissions']['deny'])
        use = lambda part: {'type': 'assistant', 'message': {'content': [part]}}
        self.assertEqual(claude_cpu.violation(use({'type': 'tool_use', 'name': 'WebFetch'}))['kind'], 'policy_violation')
        self.assertEqual(claude_cpu.violation(use({'type': 'server_tool_use', 'name': 'web_search'}))['kind'], 'policy_violation')
        self.assertIsNone(claude_cpu.violation(use({'type': 'tool_use', 'name': 'Bash'})))

    def test_session_capture_and_restore_relocate_by_workspace(self):
        sid = '24d3b775-8e77-48da-98e4-c25a6cd36646'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home, old, new = root / 'home', root / 't1/work', root / 't2/work'
            folder = home / 'projects' / claude_cpu.project_slug(old)
            folder.mkdir(parents=True)
            (folder / (sid + '.jsonl')).write_text(json.dumps({'type': 'assistant', 'message': {'model': 'claude-fable-5-1'}}) + '\n')
            state = root / 'state'
            state.mkdir()
            claude_cpu.capture(home, sid, old, state, old)
            binding = claude_cpu.model_binding(state, [], {'reasoning_effort': 'high'})
            self.assertEqual((binding['verified'], binding['model']), (True, 'claude-fable-5-1'))
            home2 = root / 'home2'
            claude_cpu.restore(state, sid, home2, new)
            self.assertTrue((home2 / 'projects' / claude_cpu.project_slug(new) / (sid + '.jsonl')).is_file())
            (home / 'projects/link').symlink_to(root)
            with self.assertRaisesRegex(ValueError, 'link'):
                claude_cpu.capture(home, sid, old, root / 'state2', old)


if __name__ == '__main__':
    unittest.main()
