"""Prompt transport regression; no account, VM, model, CAD or physics calls."""
import ast
import json
from pathlib import Path
import tempfile
import unittest

from ..benchmark_sandbox.formal_limits import PROMPT_BYTES
from ..benchmark_sandbox.remote.hpc.prepare import prepare_hpc
from ..benchmark_sandbox.remote.hpc.spec import load_spec


class FormalPromptSizeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ('input', 'reference', 'work'):
            (self.root / name).mkdir()
        self.prompt = self.root / 'prompt.txt'
        self.spec = self.root / 'task.json'
        self.spec.write_text(json.dumps({'schema_version': 1, 'client': 'cursor',
            'prompt_file': str(self.prompt), 'input_directory': str(self.root / 'input'),
            'reference_directory': str(self.root / 'reference'),
            'newremote_run_root': '/trusted/new-prompt-test',
            'model': 'cursor-grok-4.6-xhigh', 'timeout_seconds': None}))
        self.formal = {'work_source': str(self.root / 'work'), 'readonly': False,
            'session_id': None, 'session_state_source': None, 'images': [], 'reasoning_effort': None}

    def prepare(self):
        return prepare_hpc(self.spec, self.root / 'prepared', formal_turn=self.formal,
            planned_runtime={'outer_backend': 'cpu_srt_guest',
                             'runtime_descriptor': {'normal_account_source': '/private/account.json'}})

    def test_real_w05_size_is_preserved_through_formal_bundle(self):
        payload = b'W05 task and follow-up feedback\n' * 6000
        payload = payload[:148944]
        self.assertEqual(148944, len(payload))
        self.prompt.write_bytes(payload)
        result = self.prepare()
        self.assertFalse(result['runtime_started'])
        self.assertEqual(payload, (self.root / 'prepared/payload/PROMPT.txt').read_bytes())
        guardian = ast.parse((self.root / 'prepared/payload/guest_guardian.py').read_text())
        expressions = [node for node in ast.walk(guardian) if isinstance(node, ast.Compare)
                       and ast.unparse(node.left) == 'len(prompt)']
        self.assertEqual(1, len(expressions))
        predicate = compile(ast.Expression(expressions[0]), '<guest-prompt-check>', 'eval')
        self.assertFalse(eval(predicate, {'prompt': payload}))
        self.assertFalse(eval(predicate, {'prompt': b'x' * PROMPT_BYTES}))
        self.assertTrue(eval(predicate, {'prompt': b'x' * (PROMPT_BYTES + 1)}))

    def test_standalone_smoke_still_rejects_more_than_64_kib(self):
        self.prompt.write_bytes(b'x' * 65536)
        self.assertEqual('cursor', load_spec(self.spec)['client'])
        self.prompt.write_bytes(b'x' * 65537)
        with self.assertRaisesRegex(ValueError, '65536'):
            prepare_hpc(self.spec, self.root / 'prepared')
        self.assertFalse((self.root / 'prepared').exists())

    def test_formal_oversize_rejected_before_bundle_creation(self):
        self.prompt.write_bytes(b'x' * (PROMPT_BYTES + 1))
        with self.assertRaisesRegex(ValueError, str(PROMPT_BYTES)):
            self.prepare()
        self.assertFalse((self.root / 'prepared').exists())

    def test_formal_exact_limit_preserves_all_bytes(self):
        self.prompt.write_bytes(b'x' * PROMPT_BYTES)
        self.prepare()
        self.assertEqual(self.prompt.read_bytes(), (self.root / 'prepared/payload/PROMPT.txt').read_bytes())


if __name__ == '__main__':
    unittest.main()
