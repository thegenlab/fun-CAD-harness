import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import kimi_cpu
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import observed_session, session_id

CONFIG = '''default_model = "kimi-code/kimi-for-coding"
[providers."managed:kimi-code"]
type = "kimi"
base_url = "https://api.kimi.com/coding/v1"
[models."kimi-code/k3"]
provider = "managed:kimi-code"
model = "k3"
default_effort = "max"
[services.moonshot_search]
base_url = "https://api.kimi.com/coding/v1/search"
[services.moonshot_search.oauth]
storage = "file"
[services.moonshot_fetch]
base_url = "https://api.kimi.com/coding/v1/fetch"
'''
SID = 'session_d0485ac5-42ac-4aad-970d-17bebb6bca6f'


class KimiCpuTests(unittest.TestCase):
    def test_turn_config_drops_web_services_and_sets_model_and_effort(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'config.toml'
            source.write_text(CONFIG)
            text = kimi_cpu.turn_config(source, 'kimi-code/k3', 'high')
            self.assertNotIn('services.', text)
            self.assertNotIn('/search', text)
            self.assertIn('default_model = "kimi-code/k3"', text)
            self.assertIn('default_effort = "high"', text)
            self.assertNotIn('default_effort = "max"', text)
            with self.assertRaisesRegex(ValueError, 'does not define'):
                kimi_cpu.turn_config(source, 'kimi-code/k9', 'high')

    def test_agent_profiles_never_offer_web_tools(self):
        for readonly in (True, False):
            profile = kimi_cpu.agent_file(readonly)
            self.assertNotIn('WebSearch', profile)
            self.assertNotIn('FetchURL', profile)
        self.assertNotIn('Write', kimi_cpu.agent_file(True))
        self.assertIn('ReadMediaFile', kimi_cpu.agent_file(True))  # reviewers must see evidence images
        self.assertIn('Bash', kimi_cpu.agent_file(False))

    def test_provider_safety_block_is_a_refusal_not_a_login_failure(self):
        # Real B1c BM23 text: tool output (which can mention a log in) precedes the provider's safety block.
        text = ('[FAIL] hold_pawl_stays_down\nSOME CHECKS FAILED\nerror: failed to run prompt: Provider safety policy '
                'blocked the response.\nSee log: /x/kimi-home/logs/kimi-code.log (login session ok)')
        error = kimi_cpu.provider_error([], text, 1)
        self.assertEqual(error['kind'], 'refusal')
        self.assertNotIn('needs_external_action', error)

    def test_a_client_that_never_started_stops_for_runtime_repair(self):
        error = kimi_cpu.provider_error([], 'The explicit controller path has no socat executable', None)
        self.assertEqual(error['kind'], 'sandbox')
        self.assertTrue(error['needs_external_action'])

    def test_author_profile_is_not_named_a_reviewer(self):
        author = kimi_cpu.agent_file(False, 'author')
        self.assertIn('name: cad-author', author)
        self.assertNotIn('reviewer', author)
        self.assertIn('Bash', author)
        # A writable template-fill reviewer keeps its reviewer identity.
        self.assertIn('name: harness-reviewer', kimi_cpu.agent_file(False, 'reviewer'))

    def test_web_tool_requests_are_violations(self):
        call = lambda name: {'role': 'assistant', 'tool_calls': [{'function': {'name': name}}]}
        self.assertEqual(kimi_cpu.violation(call('WebSearch'))['kind'], 'policy_violation')
        self.assertIsNone(kimi_cpu.violation(call('Read')))

    def test_provider_errors(self):
        ok = [{'role': 'assistant', 'content': '{}'}]
        self.assertIsNone(kimi_cpu.provider_error(ok, '', 0))
        self.assertEqual(kimi_cpu.provider_error([], 'error: 429 rate limit exceeded', 1)['kind'], 'quota')
        self.assertEqual(kimi_cpu.provider_error([], 'error: 401 Unauthorized', 1)['kind'], 'auth')
        self.assertEqual(kimi_cpu.provider_error([], 'boom', 1)['kind'], 'provider')

    def test_kimi_session_ids_and_hints(self):
        self.assertEqual(session_id(SID), SID)
        with self.assertRaises(ValueError):
            session_id('session_not-a-uuid')
        events = [{'role': 'meta', 'type': 'session.resume_hint', 'session_id': SID}]
        self.assertEqual(observed_session('kimi', events), SID)

    def test_capture_then_restore_rebinds_the_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_cwd, new_cwd = root / 't1/work', root / 't2/work'
            home = root / 'home1'
            folder = home / 'sessions' / kimi_cpu.workspace_id(old_cwd) / SID
            (folder / 'agents/main').mkdir(parents=True)
            (folder / 'state.json').write_text(json.dumps({'cwd': str(old_cwd), 'id': SID}))
            (folder / 'agents/main/wire.jsonl').write_text(
                json.dumps({'type': 'runtime.set_binding', 'workspaceId': kimi_cpu.workspace_id(old_cwd)}) + '\n'
                + json.dumps({'type': 'llm.request', 'modelAlias': 'kimi-code/k3', 'thinkingEffort': 'high',
                              'maxTokens': 1048576}) + '\n')
            (folder / 'logs').mkdir()
            (home / 'session_index.jsonl').write_text(json.dumps({'sessionId': SID, 'sessionDir': str(folder)}) + '\n')
            state = root / 'state'
            state.mkdir()
            kimi_cpu.capture(home, SID, state, old_cwd)
            self.assertFalse((state / 'kimi/session/logs').exists())
            binding = kimi_cpu.model_binding(state, {})
            self.assertEqual((binding['verified'], binding['model'], binding['reasoning_effort']),
                             (True, 'kimi-code/k3', 'high'))
            home2 = root / 'home2'
            home2.mkdir()
            kimi_cpu.restore(state, SID, home2, new_cwd)
            target = home2 / 'sessions' / kimi_cpu.workspace_id(new_cwd) / SID
            self.assertEqual(json.loads((target / 'state.json').read_text())['cwd'], str(new_cwd))
            first = json.loads((target / 'agents/main/wire.jsonl').read_text().splitlines()[0])
            self.assertEqual(first['workspaceId'], kimi_cpu.workspace_id(new_cwd))
            self.assertEqual(kimi_cpu.workspace_id('/a/b/work'),
                             'wd_work_' + hashlib.sha256(b'/a/b/work').hexdigest()[:12])

    def test_capture_refuses_a_session_outside_the_private_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / 'home'
            (home / 'sessions').mkdir(parents=True)
            outside = root / 'peer/session'
            outside.mkdir(parents=True)
            (home / 'session_index.jsonl').write_text(json.dumps({'sessionId': SID, 'sessionDir': str(outside)}) + '\n')
            with self.assertRaisesRegex(ValueError, 'leaves'):
                kimi_cpu.capture(home, SID, root / 'state', root / 'work')
            (home / 'sessions/link').symlink_to(outside)
            with self.assertRaisesRegex(ValueError, 'link'):
                kimi_cpu.capture(home, SID, root / 'state', root / 'work')


if __name__ == '__main__':
    unittest.main()
