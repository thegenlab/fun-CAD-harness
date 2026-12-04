import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from ..benchmark_sandbox.formal_cursor_policy import GUARD_SOURCE, build_policy, native_terminal_root


@unittest.skipUnless(os.name == 'posix' and shutil.which('node'), 'Linux Cursor guard requires Node')
class FormalCursorPolicyLoggingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='formal-hook-log-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.file = self.work / 'PUBLIC_FIXTURE.txt'
        self.file.write_text('PUBLIC_FIXTURE_CONTENT')
        self.log = self.root / 'hook-events.jsonl'
        self.policy = build_policy(work=str(self.work), readable=[str(self.work)],
                                   writable=[str(self.work)], private=[], hook_log=str(self.log))
        self.guard = self.root / 'guard.cjs'
        self.guard.write_text(GUARD_SOURCE)

    def invoke(self, target, *, policy=None, tool='Read', extra=None, data_root=None):
        (self.root / 'hook-policy.json').write_text(json.dumps(policy or self.policy))
        request = {'tool_name': tool, 'tool_input': {'file_path': str(target), **(extra or {})},
                   'cwd': str(self.work), 'tool_use_id': 'owned-fixture-call'}
        env = dict(os.environ)
        if data_root is not None:
            env['CURSOR_DATA_DIR'] = str(data_root)
        result = subprocess.run([shutil.which('node'), str(self.guard)], input=json.dumps(request), env=env,
                                text=True, capture_output=True, timeout=10, check=True)
        row = json.loads(self.log.read_text().splitlines()[-1]) if self.log.is_file() else None
        evidence = result.stdout + result.stderr + (self.log.read_text() if self.log.is_file() else '')
        self.assertNotIn(str(self.root), evidence)
        self.assertNotIn('PUBLIC_FIXTURE_CONTENT', evidence)
        return json.loads(result.stdout), row, result.stderr

    def test_missing_grep_denies_and_records_safe_decision_exception(self):
        result, row, stderr = self.invoke(self.work / 'missing.txt', tool='Grep', extra={'pattern': 'public'})
        self.assertEqual(result['permission'], 'deny')
        self.assertFalse(row['admitted'])
        self.assertEqual(row['tool_name'], 'Grep')
        self.assertEqual(row['input_keys'], ['file_path', 'pattern'])
        self.assertEqual(row['input_types'], {'file_path': 'string', 'pattern': 'string'})
        self.assertEqual(row['tool_use_id'], 'owned-fixture-call')
        self.assertEqual(row['decision_error'], {'name': 'Error', 'code': None, 'reason': 'missing_read_target'})
        self.assertEqual(stderr, '')

    def test_missing_own_read_is_admitted_without_creating_file(self):
        target = self.work / 'new-folder' / 'new-file.txt'
        result, row, _ = self.invoke(target)
        self.assertEqual(result['permission'], 'allow')
        self.assertTrue(row['admitted'])
        self.assertIsNone(row['decision_error'])
        self.assertFalse(target.exists())
        self.assertFalse(target.parent.exists())

    def test_missing_read_in_readonly_root_still_denied(self):
        reference = self.root / 'reference'
        reference.mkdir()
        policy = dict(self.policy, read_roots=[str(self.work), str(reference)])
        result, row, _ = self.invoke(reference / 'new.txt', policy=policy)
        self.assertEqual(result['permission'], 'deny')
        self.assertFalse(row['admitted'])

    def test_missing_read_outside_and_under_controls_still_denied(self):
        for target in (self.root / 'peer' / 'new.txt', self.work / '.cursor' / 'new.txt'):
            with self.subTest(target=target.name):
                result, row, _ = self.invoke(target)
                self.assertEqual(result['permission'], 'deny')
                self.assertFalse(row['admitted'])

    def test_missing_read_through_dangling_link_still_denied(self):
        link = self.work / 'link'
        link.symlink_to(self.root / 'not-created.txt')
        result, row, _ = self.invoke(link)
        self.assertEqual(result['permission'], 'deny')
        self.assertEqual(row['decision_error']['code'], 'ENOENT')

    def test_filesystem_exception_records_errno_without_error_message(self):
        result, row, _ = self.invoke(self.file / 'child.txt')
        self.assertEqual(result['permission'], 'deny')
        self.assertEqual(row['decision_error'], {'name': 'Error', 'code': 'ENOTDIR', 'reason': 'unclassified'})

    def test_normal_allow_and_shape_denial_still_log(self):
        result, row, _ = self.invoke(self.file)
        self.assertEqual(result['permission'], 'allow')
        self.assertTrue(row['admitted'])
        self.assertIsNone(row['decision_error'])
        result, row, _ = self.invoke(self.file, tool='Write')
        self.assertEqual(result['permission'], 'deny')
        self.assertFalse(row['admitted'])
        self.assertIsNone(row['decision_error'])

    def test_audit_write_failure_keeps_deny_and_safe_supported_message(self):
        self.log.mkdir()
        result, row, stderr = self.invoke(self.file)
        self.assertEqual(result['permission'], 'deny')
        self.assertIsNone(row)
        self.assertEqual(stderr, '')
        self.assertEqual(result['user_message'], result['agent_message'])
        evidence = json.loads(result['user_message'].removeprefix('FORMAL_FOLDER_TOOL_DENY '))
        self.assertEqual(evidence['formal_hook_log_error'],
                         {'name': 'Error', 'code': 'EISDIR', 'reason': 'unclassified'})
        self.assertIsNone(evidence['decision_error'])
        self.assertFalse(evidence['admitted'])
        self.assertEqual(evidence['input_types'], {'file_path': 'string'})
        self.assertEqual(evidence['tool_name'], 'Read')

    def test_invalid_policy_denies_with_fixed_reason(self):
        policy = dict(self.policy, scope='invalid')
        result, row, _ = self.invoke(self.file, policy=policy)
        self.assertEqual(result['permission'], 'deny')
        self.assertEqual(row['decision_error']['reason'], 'invalid_policy')

    def terminal_fixture(self):
        state = self.root / 'state'
        data_roots = [state / phase for phase in ('preflight', 'run')]
        policy = build_policy(work=str(self.work), readable=[str(self.work)], writable=[str(self.work)],
                              private=[str(state)], hook_log=str(self.log),
                              terminal_data_roots=[str(path) for path in data_roots])
        roots = [Path(native_terminal_root(str(path), str(self.work))) for path in data_roots]
        for root in roots:
            root.mkdir(parents=True)
            (root / '1000.txt').write_text('PUBLIC_TERMINAL_ONLY')
        return state, data_roots, roots, policy

    def test_terminal_read_is_only_current_original_data_phase(self):
        state, data, roots, policy = self.terminal_fixture()
        result, row, _ = self.invoke(roots[1] / '1000.txt', policy=policy, data_root=data[1])
        self.assertEqual(result['permission'], 'allow')
        self.assertTrue(row['admitted'])
        result, row, _ = self.invoke(roots[0] / '1000.txt', policy=policy, data_root=data[1])
        self.assertEqual(result['permission'], 'deny')
        result, row, _ = self.invoke(roots[1] / '1000.txt', policy=policy, data_root=state / 'unknown')
        self.assertEqual(result['permission'], 'deny')
        self.assertNotIn(f'Read({state}/**)', policy['permissions']['deny'])
        self.assertIn(f'Read({state})', policy['permissions']['deny'])
        self.assertIn(f'Write({state}/**)', policy['permissions']['deny'])
        self.assertIn(str(state), policy['deny_roots'])

    def test_terminal_exception_does_not_admit_other_interfaces_or_private_files(self):
        _, data, roots, policy = self.terminal_fixture()
        target = roots[1] / '1000.txt'
        for tool, extra in (('Write', {'content': 'FORBIDDEN'}), ('Delete', {}),
                            ('Grep', {'pattern': 'PUBLIC'}), ('List', {'ignore': []})):
            with self.subTest(tool=tool):
                result, _, _ = self.invoke(target, policy=policy, tool=tool, extra=extra, data_root=data[1])
                self.assertEqual(result['permission'], 'deny')
        for path in (roots[1], data[1] / 'chats/store.db', data[1] / 'auth.json',
                     data[1] / 'projects/other/terminals/1000.txt'):
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('PRIVATE_FIXTURE')
            result, _, _ = self.invoke(path, policy=policy, data_root=data[1])
            self.assertEqual(result['permission'], 'deny')

    def test_terminal_exception_requires_original_numeric_ordinary_direct_file(self):
        _, data, roots, policy = self.terminal_fixture()
        for name in ('999.txt', '1000000.txt', '01000.txt', 'notes.txt', 'nested/1000.txt'):
            path = roots[1] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('NOT_NATIVE_TERMINAL')
            result, _, _ = self.invoke(path, policy=policy, data_root=data[1])
            self.assertEqual(result['permission'], 'deny')
        (roots[1] / '1001.txt').symlink_to(self.file)
        result, _, _ = self.invoke(roots[1] / '1001.txt', policy=policy, data_root=data[1])
        self.assertEqual(result['permission'], 'deny')
        result, _, _ = self.invoke(roots[1] / '1002.txt', policy=policy, data_root=data[1])
        self.assertEqual(result['permission'], 'deny')


if __name__ == '__main__':
    unittest.main()
