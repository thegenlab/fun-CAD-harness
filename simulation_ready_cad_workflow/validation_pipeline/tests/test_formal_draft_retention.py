"""Public draft evidence survives native export, host publication and next-turn staging."""
import base64
import json
from pathlib import Path
import unittest

from ..benchmark_sandbox import formal_limits, formal_state
from ..benchmark_sandbox.agents.agent_support import collect_outputs
from ..benchmark_sandbox.formal_draft import draft_project
from ..benchmark_sandbox.formal_worker import _copy_tree, _publish_work
from ..benchmark_sandbox.remote.cpu import native_codex
from ..slim_harness.construction_budget import BudgetConfig, initialize_budget
from . import test_formal_work_export_failure as export_fixtures


class FormalDraftRetentionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = export_fixtures.FormalWorkExportFailureTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.work = self.root / 'work'
        self.work.mkdir()
        draft = '.cadharness-draft/'
        attempts = draft + '.runtime_runs/author_tools/'
        project = draft + '.runtime_runs/projects/own/'
        self.expected = {
            'model.py': b'# Current own source\n',
            attempts + 'check-first/model.py': b'# Earlier checked source\n',
            attempts + 'check-first/design/scene.json': b'{"bodies":[]}',
            attempts + 'check-first/initial-audit.json': b'{"passed":false}',
            attempts + 'check-first/result.json': b'{"status":"DEVELOPMENT_FAILURE"}',
            attempts + 'probe-first/cost-probe/request.json': b'{"test":"own"}',
            attempts + 'probe-first/cost-probe/physical.trace.data/prefix.json': b'{"complete":false,"t":0.1}',
            attempts + 'probe-first/result.json': b'{"status":"COST_PROBE_COMPLETE"}',
            draft + 'audit-123.json': b'{"passed":false,"samples":1}',
            draft + 'audits/custom-output.json': b'{"passed":false,"samples":2}',
            draft + 'build/design/scene.json': b'{"custom_build_output":true}',
            draft + 'notes.txt': b'OWN_DRAFT_NOTES',
            project + 'first-pass-coverage.json': b'{"visits":[{"test":{"id":"own"},"execution_started":true}]}',
            project + 'construction-evidence/check-first.json': b'{"status":"DEVELOPMENT_FAILURE"}',
            project + 'measurement-registration.json': b'{"own_registration":true}',
            project + 'construction-simulations/workload.json': b'{"status":"timed_out"}',
            project + 'construction_review_notes.md': b'Previous own probe has incomplete evidence.\n',
            draft + '.runtime_runs/projects/local-alias/construction-evidence/own.json': b'{"own_local_alias":true}',
        }
        self.omitted = {
            '.codex/auth.json': b'PRIVATE_NATIVE_CONTROL',
            project + 'construction_budget.json': b'{"active_seconds":700,"sessions":{"old-pid":{}}}',
            project + 'construction_budget.json.lock': b'OLD_LOCK',
            project + 'construction_budget.json.abcd.tmp': b'OLD_ATOMIC_WRITE',
            project + 'sandbox-stop-own.json.active.json': b'{"pid":12345}',
            project + 'workflow.json': b'{"request":{"construction":false}}',
            project + 'task.md': b'OLD_TASK_COPY',
            project + 'mode.json': b'{"old_mode":true}',
            project + 'workflow_runtime.json': b'{"pid":12345,"status":"running"}',
            project + 'construction_supervisor.json': b'{"pid":12345}',
            project + 'trajectory/pending/old.json': b'{"pid":12345}',
            attempts + 'check-first/.codex/config.toml': b'PRIVATE_NESTED_CONTROL',
        }
        for name, data in {**self.expected, **self.omitted}.items():
            path = self.work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def config(self):
        return {'formal_turn': {'schema_version': 1}, 'export_roots': [{'name': 'work', 'path': str(self.work)}],
                'work': str(self.work), 'pair_root': str(self.root / 'pair'), 'srt_output': str(self.root / 'runtime')}

    def test_guest_archive_publish_and_restage_keep_draft_evidence_and_refresh_local_controls(self):
        self.assertEqual(formal_state.work_export_issues(self.work), [])
        files, metadata = self.fixture.capture_work(self.work)
        actual = {name[5:]: data for name, data in files.items() if name.startswith('work/')}
        self.assertTrue(metadata['work_export_complete'])
        self.assertEqual(actual, self.expected)
        decoded = self.root / 'decoded'
        for name, data in actual.items():
            path = decoded / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        host = self.root / 'host-design'
        host.mkdir()
        outer_budget = self.root / 'construction_budget.json'
        original_budget = b'{"active_seconds":2100,"remaining_seconds":8700}'
        outer_budget.write_bytes(original_budget)
        _publish_work(decoded, host, complete=True)
        seed = self.root / 'next-turn'
        _copy_tree(host, seed)
        self.assertEqual({p.relative_to(seed).as_posix(): p.read_bytes()
                          for p in seed.rglob('*') if p.is_file()}, self.expected)
        reference = self.root / 'reference'
        (reference / 'project').mkdir(parents=True)
        (reference / 'project/task.md').write_text('CURRENT_PUBLIC_TASK', encoding='utf-8')
        _, project = draft_project(seed, reference / 'harness-context.json',
                                   {'project_id': 'own', 'construction': True})
        budget = initialize_budget(project, BudgetConfig(hours=3)).snapshot()
        self.assertEqual(budget['active_seconds'], 0)
        self.assertEqual(budget['active_sessions'], 0)
        self.assertEqual((project / 'task.md').read_text(), 'CURRENT_PUBLIC_TASK')
        self.assertTrue(json.loads((project / 'workflow.json').read_text())['request']['construction'])
        self.assertEqual((project / 'construction-evidence/check-first.json').read_bytes(),
                         b'{"status":"DEVELOPMENT_FAILURE"}')
        self.assertEqual(outer_budget.read_bytes(), original_budget)

    def test_native_collectors_select_the_same_public_draft_files(self):
        config = self.config()
        files, skipped, total = collect_outputs(config)
        self.assertEqual(skipped, [])
        self.assertEqual({name.removeprefix('outputs/work/'): base64.b64decode(data)
                          for name, data in files.items()}, self.expected)
        self.assertEqual(total, sum(map(len, self.expected.values())))
        (self.root / 'pair').mkdir()
        inventory = native_codex._publish(config, [])
        self.assertEqual(config['formal_export_issues'], [])
        self.assertEqual(sorted(row['path'].removeprefix('work/') for row in inventory), sorted(self.expected))
        self.assertEqual({p.relative_to(self.root / 'pair/public/work').as_posix(): p.read_bytes()
                          for p in (self.root / 'pair/public/work').rglob('*') if p.is_file()}, self.expected)

    def test_retained_draft_bytes_are_counted_against_existing_export_limit(self):
        path = self.work / '.cadharness-draft/.runtime_runs/author_tools/probe-first/large-trace.bin'
        with path.open('wb') as stream:
            stream.truncate(formal_limits.CONTENT_BYTES + 1)
        files, metadata = self.fixture.capture_work(self.work)
        self.assertFalse(metadata['work_export_complete'])
        self.assertEqual(metadata['work_export_error']['scope'], 'ordinary_work')
        self.assertIn('content_bytes', metadata['work_export_error']['exceeded'])
        self.assertFalse(any(name.startswith('work/') for name in files))
        self.assertIn('session/session.json', files)

    def test_draft_evidence_still_rejects_credentials_and_outside_links(self):
        root = self.work / '.cadharness-draft/.runtime_runs/author_tools/check-first'
        account = root / 'credentials.json'
        account.write_bytes(b'SYNTHETIC_ACCOUNT')
        self.assertEqual(formal_state.work_export_issues(self.work), [
            {'path': account.relative_to(self.work).as_posix(), 'reason': 'unsupported_ordinary_file'}])
        with self.assertRaisesRegex(ValueError, 'unsupported ordinary outputs'):
            self.fixture.capture_work(self.work)
        account.unlink()
        outside = self.root / 'other-project'
        outside.mkdir()
        (outside / 'private.txt').write_bytes(b'OTHER_PROJECT_PRIVATE')
        linked = root / 'linked-peer'
        try:
            linked.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest('Directory symlink creation is not available on this host')
        self.assertEqual(formal_state.work_export_issues(self.work), [
            {'path': linked.relative_to(self.work).as_posix(), 'reason': 'unsupported_directory'}])
        with self.assertRaisesRegex(ValueError, 'symbolic link'):
            _copy_tree(self.work, self.root / 'linked-seed')

    def test_no_visual_staging_keeps_draft_numbers_but_not_images(self):
        image = self.work / '.cadharness-draft/.runtime_runs/author_tools/check-first/preview.png'
        image.write_bytes(b'SYNTHETIC_IMAGE')
        target = self.root / 'no-visual-seed'
        _copy_tree(self.work, target, exclude_visual=True)
        self.assertFalse((target / image.relative_to(self.work)).exists())
        self.assertEqual({p.relative_to(target).as_posix(): p.read_bytes()
                          for p in target.rglob('*') if p.is_file()}, self.expected)


if __name__ == '__main__':
    unittest.main()
