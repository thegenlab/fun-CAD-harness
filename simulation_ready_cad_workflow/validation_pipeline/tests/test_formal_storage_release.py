"""A stopped formal turn keeps one copy of its work and cannot be steered outside its own folder."""
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_storage, formal_worker
from ..benchmark_sandbox.formal_storage import MANIFEST_NAME, release_turn_copies

MESH = '.cadharness-draft/.runtime_runs/author_tools/build-new/geometry/body.obj'
OLD_MESH = '.cadharness-draft/.runtime_runs/author_tools/build-old/geometry/body.obj'
STEP = '.cadharness-draft/.runtime_runs/author_tools/build-new/design/body.step'
REPORT = '.cadharness-draft/.runtime_runs/author_tools/build-new/result.json'


def write(root, files):
    for name, data in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def listing(root):
    root = Path(root)
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob('*')) if path.is_file() and not path.is_symlink()}


class TurnFolders(unittest.TestCase):
    """One native turn as the transport leaves it after a successful publication."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.design = self.root / 'project/runs/r01/design'
        self.private = self.root / 'project/worker_turns/t003_author/.benchmark-sandbox'
        self.stage = self.private / 'sandbox-input'
        self.output = self.private / 'sandbox-run'
        self.seed = self.stage / 'work'
        self.live = self.output / 'backend-run/work'
        self.exported = self.output / 'exported-work'
        self.outside = self.root / 'other-project'
        before = {'model.py': b'old source', 'notes.txt': b'kept by the agent', 'removed.txt': b'agent deletes this',
                  OLD_MESH: b'o' * 4096, 'draft.json': b'{"path": "/sandbox/work/model.py"}'}
        after = {'model.py': b'new source', 'notes.txt': b'kept by the agent', OLD_MESH: b'o' * 4096,
                 'draft.json': b'{"path": "/sandbox/work/model.py"}',
                 MESH: b'n' * 8192, STEP: b'step snapshot', REPORT: b'{"status": "BUILT"}'}
        write(self.seed, before)
        write(self.live, after)
        write(self.exported, after)
        # Publication wrote the export to the host and mapped draft JSON back to host paths.
        write(self.design, {**after, 'draft.json': b'{"path": "/host/design/model.py"}'})
        write(self.outside, {'secret.txt': b'OTHER_PROJECT_PRIVATE', 'body.obj': b'n' * 8192,
                             'notes.txt': b'kept by the agent'})
        self.outside_before = listing(self.outside)

    def release(self, **changes):
        options = {'transport_output': self.output, 'stage': self.stage, 'design': self.design,
                   'exported': self.exported, 'guest_work': str(self.live),
                   'guest_reference': str(self.output / 'backend-run/reference'),
                   'published': True, 'readonly': False}
        options.update(changes)
        return release_turn_copies(self.private, **options)

    def assert_outside_untouched(self):
        self.assertEqual(listing(self.outside), self.outside_before)


class PublishedTurnTests(TurnFolders):
    def test_native_handoff_releases_verified_volumes_and_only_duplicate_public_files(self):
        from ..benchmark_sandbox.remote.cpu.native_codex import _publish
        run = self.live.parent
        _publish(dict(pair_root=str(run), work=str(self.live), srt_output=str(run / 'runtime'),
                      formal_turn={'schema_version': 1}), [])
        public = run / 'public/work'
        self.assertEqual(listing(public), listing(self.live))
        write(public, {'unique.txt': b'unique'})
        report = self.release()
        self.assertTrue(report['passed'], report)
        self.assertFalse((run / 'offline-volumes').exists())
        self.assertEqual(listing(public), {'unique.txt': b'unique'})
        self.assertEqual((self.design / MESH).stat().st_size, 8192)
        self.assert_outside_untouched()

    def test_only_this_turns_changes_remain_and_the_design_is_never_modified(self):
        design_before = listing(self.design)
        report = self.release()
        self.assertTrue(report['passed'], report)
        self.assertEqual(listing(self.design), design_before)
        self.assertEqual(listing(self.live), {})
        # The staged input keeps what the turn replaced or deleted.
        self.assertEqual(listing(self.seed), {'model.py': b'old source', 'removed.txt': b'agent deletes this'})
        # The export keeps changed files, new evidence and the guest-path JSON that publication rewrote.
        self.assertEqual(listing(self.exported), {'model.py': b'new source', STEP: b'step snapshot',
            REPORT: b'{"status": "BUILT"}', 'draft.json': b'{"path": "/sandbox/work/model.py"}'})
        self.assertEqual(sorted(report['published_files']), sorted(['notes.txt', OLD_MESH, MESH]))
        self.assertEqual(report['removed']['sandbox_work']['files'], 7)
        self.assertEqual(report['removed']['exported_work'], {'files': 3, 'bytes': 17 + 4096 + 8192})
        self.assertEqual(json.loads((self.private / MANIFEST_NAME).read_text()), report)
        self.assertFalse((self.live / '.cadharness-draft').exists(), 'Emptied folders are removed')

    def test_cached_mesh_the_turn_deleted_is_not_kept_as_staged_evidence(self):
        evicted = '.cadharness-draft/.runtime_runs/author_tools/build-evicted/geometry/body.obj'
        partial = '.cadharness-draft/.runtime_runs/author_tools/build-partial/geometry/body.obj'
        report_file = '.cadharness-draft/.runtime_runs/author_tools/build-evicted/result.json'
        write(self.seed, {evicted: b'e' * 4096, partial: b'p' * 4096, report_file: b'{"status": "BUILT"}'})
        # A partial export does not apply deletions: the design still holds this one.
        write(self.design, {partial: b'p' * 4096})
        report = self.release()
        self.assertEqual(report['deleted_cached_meshes'], [evicted])
        self.assertEqual(report['removed']['deleted_cached_meshes'], {'files': 1, 'bytes': 4096})
        self.assertEqual(listing(self.seed), {'model.py': b'old source', 'removed.txt': b'agent deletes this',
                                              partial: b'p' * 4096, report_file: b'{"status": "BUILT"}'})

    def test_every_removed_file_still_has_its_bytes_in_the_design(self):
        exported_before = listing(self.exported)
        report = self.release()
        for name in report['published_files']:
            self.assertEqual((self.design / name).read_bytes(), exported_before[name])

    def test_unpublished_turn_keeps_all_three_work_copies(self):
        before = [listing(path) for path in (self.seed, self.live, self.exported)]
        report = self.release(published=False)
        self.assertTrue(report['passed'])
        self.assertEqual([listing(path) for path in (self.seed, self.live, self.exported)], before)
        self.assertNotIn('exported_work', report['removed'])

    def test_readonly_review_keeps_the_staged_input_only(self):
        shutil.rmtree(self.live)
        shutil.copytree(self.seed, self.live)
        (self.live / 'model.py').write_bytes(b'differs from the staged input')
        staged = listing(self.seed)
        report = self.release(published=False, readonly=True)
        self.assertTrue(report['passed'])
        self.assertEqual(listing(self.seed), staged)
        self.assertEqual(listing(self.live), {'model.py': b'differs from the staged input'})
        self.assertEqual(listing(self.exported), listing(self.output / 'exported-work'))

    def test_reference_and_session_copies_keep_the_one_the_sandbox_read(self):
        sdk = {'sdk/asset.py': b'PUBLIC_SDK', 'review/design/part.step': b's' * 2048, 'project/task.md': b'task'}
        kept = self.output / 'backend-run/reference'
        write(kept, {**sdk, 'prompt.txt': b'only in the sandbox copy'})
        copies = [self.stage / 'reference', self.output / 'sources/reference', self.output / 'bundle/reference']
        for copy in copies:
            write(copy, sdk)
        write(copies[0], {'project/task.md': b'staged version differs'})
        write(self.output / 'session-state', {'session.json': b'{}', 'dsh/sessions/a.jsonl': b'rollout'})
        write(self.output / 'backend-run/session-state', {'session.json': b'{}', 'dsh/sessions/a.jsonl': b'rollout'})
        readonly = copies[1] / 'review/design'
        readonly.chmod(0o555)
        self.addCleanup(lambda: readonly.exists() and readonly.chmod(0o755))
        kept_before = listing(kept)
        report = self.release()
        self.assertTrue(report['passed'], report)
        self.assertEqual(listing(kept), kept_before)
        self.assertEqual(listing(copies[0]), {'project/task.md': b'staged version differs'})
        self.assertEqual(listing(copies[1]), {})
        self.assertEqual(listing(copies[2]), {})
        self.assertEqual(report['removed']['reference_copies']['files'], 8)
        self.assertEqual(listing(self.output / 'session-state'), {'session.json': b'{}', 'dsh/sessions/a.jsonl': b'rollout'})
        self.assertEqual(listing(self.output / 'backend-run/session-state'), {})

    def test_guest_backend_paths_are_not_host_folders(self):
        # A guest reports /work and /reference inside its own image; only the staged input and export are host folders.
        untouched = listing(self.live)
        report = self.release(guest_work='/work', guest_reference='/reference')
        self.assertTrue(report['passed'])
        self.assertEqual(listing(self.live), untouched)
        self.assertNotIn('sandbox_work', report['removed'])
        self.assertNotIn('reference_copies', report['removed'])
        self.assertEqual(listing(self.seed), {'model.py': b'old source', 'removed.txt': b'agent deletes this'})
        self.assertEqual(listing(self.exported), {'model.py': b'new source', STEP: b'step snapshot',
            REPORT: b'{"status": "BUILT"}', 'draft.json': b'{"path": "/sandbox/work/model.py"}'})

    def test_release_never_raises(self):
        report = release_turn_copies(self.root / 'absent', transport_output=self.output, stage=self.stage)
        self.assertFalse(report['passed'])
        self.assertEqual(report['errors'][0]['error_type'], 'ValueError')

    def test_a_folder_that_is_not_a_private_turn_folder_is_left_alone(self):
        folder = self.root / 'project'
        before = listing(self.root)
        report = release_turn_copies(folder, transport_output=self.output, stage=self.stage, design=self.design,
                                     exported=self.exported, guest_work=str(self.live), published=True)
        self.assertFalse(report['passed'])
        self.assertEqual(listing(self.root), before, 'Nothing removed and no manifest written')


@unittest.skipIf(os.name == 'nt', 'POSIX links and FIFOs')
class AgentWrittenTreeTests(TurnFolders):
    """The sandbox's own directories are agent-written: nothing in them may redirect the host."""
    def test_links_to_other_projects_are_neither_followed_nor_removed(self):
        for tree in (self.seed, self.live, self.exported):
            os.symlink(self.outside / 'secret.txt', tree / 'secret-link.txt')
            os.symlink(self.outside, tree / 'linked-folder')
            # A link standing where an identical file is expected.
            (tree / 'notes.txt').unlink()
            os.symlink(self.outside / 'notes.txt', tree / 'notes.txt')
        report = self.release()
        self.assertTrue(report['passed'], report)
        self.assert_outside_untouched()
        for tree in (self.seed, self.live, self.exported):
            self.assertTrue((tree / 'secret-link.txt').is_symlink())
            self.assertTrue((tree / 'linked-folder').is_symlink())
            self.assertTrue((tree / 'notes.txt').is_symlink())
        self.assertNotIn('notes.txt', report['published_files'])

    def test_linked_directory_inside_the_draft_does_not_reach_identical_outside_files(self):
        geometry = MESH.rsplit('/', 1)[0]
        for tree in (self.live, self.seed):
            shutil.rmtree(tree / geometry, ignore_errors=True)
            (tree / geometry).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(self.outside, tree / geometry)
        self.release()
        self.assert_outside_untouched()
        self.assertTrue((self.outside / 'body.obj').is_file())

    def test_tree_roots_that_are_links_or_outside_the_turn_are_ignored(self):
        shutil.rmtree(self.exported)
        os.symlink(self.outside, self.exported)
        design_before = listing(self.design)
        report = self.release(guest_work=str(self.outside), guest_reference=str(self.design))
        self.assertTrue(report['passed'])
        self.assert_outside_untouched()
        self.assertEqual(listing(self.design), design_before)
        self.assertEqual(report['removed'], {})

    def test_a_linked_design_folder_is_not_used_as_the_retained_copy(self):
        shutil.rmtree(self.design / '.cadharness-draft')
        os.symlink(self.outside, self.design / '.cadharness-draft')
        report = self.release()
        self.assertTrue((self.exported / MESH).is_file(), 'No verified host copy, so the export keeps it')
        self.assertNotIn(MESH, report['published_files'])
        self.assert_outside_untouched()

    def test_hard_link_to_another_projects_file_only_drops_the_agents_own_name(self):
        (self.live / MESH).unlink()
        os.link(self.outside / 'body.obj', self.live / MESH)
        self.release()
        self.assertFalse((self.live / MESH).exists())
        self.assert_outside_untouched()

    def test_special_files_are_never_opened(self):
        for tree in (self.seed, self.live, self.exported):
            os.mkfifo(tree / 'pipe')
            (tree / 'model.py').unlink()
            os.mkfifo(tree / 'model.py')
        os.mkfifo(self.design / 'pipe')
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('release opened a FIFO')))
        signal.alarm(20)
        try:
            report = self.release()
        finally:
            signal.alarm(0)
        self.assertTrue(report['passed'], report)
        for tree in (self.seed, self.live, self.exported):
            self.assertTrue(stat.S_ISFIFO(os.lstat(tree / 'pipe').st_mode))
            self.assertTrue(stat.S_ISFIFO(os.lstat(tree / 'model.py').st_mode))

    def test_unreadable_agent_folder_does_not_fail_the_turn(self):
        locked = self.live / '.cadharness-draft'
        locked.chmod(0)
        self.addCleanup(lambda: locked.chmod(0o755))
        report = self.release()
        self.assertTrue(report['passed'], report)
        self.assert_outside_untouched()

    def test_only_paths_below_the_private_turn_folder_are_ever_removed(self):
        removed = []
        actual = os.unlink

        def record(path, *args, **kwargs):
            removed.append(os.path.realpath(os.path.dirname(path)))
            return actual(path, *args, **kwargs)

        os.symlink(self.outside, self.live / 'linked-folder')
        with patch.object(formal_storage.os, 'unlink', side_effect=record):
            self.release()
        self.assertTrue(removed)
        boundary = os.path.realpath(self.private)
        self.assertTrue(all(os.path.commonpath([path, boundary]) == boundary for path in removed), removed)


@unittest.skipIf(os.name == 'nt', 'POSIX hard links')
class PublicationKeepsSharedFilesTests(unittest.TestCase):
    """A cached mesh shared with an earlier revision survives publication, and is never written through."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name).resolve()
        self.earlier, self.design = root / 'runs/r01/design', root / 'runs/r02/design'
        self.seed, self.exported = root / 'turn/sandbox-input/work', root / 'turn/exported-work'
        files = {'model.py': b'source', OLD_MESH: b'o' * 4096, MESH: b'n' * 8192}
        write(self.earlier, files)
        write(self.design, {'model.py': b'source'})
        for name in (OLD_MESH, MESH):  # what creating revision r02 leaves behind
            (self.design / name).parent.mkdir(parents=True, exist_ok=True)
            os.link(self.earlier / name, self.design / name)
        write(self.seed, files)
        write(self.exported, files)

    def publish(self):
        formal_worker._publish_work(self.exported, self.design, seed=self.seed, complete=True)

    def test_failed_copy_preserves_design_and_can_be_retried(self):
        before = listing(self.design)
        write(self.exported, {'model.py': b'new', 'second.txt': b'more'})
        (self.exported / OLD_MESH).unlink()
        copy = shutil.copyfileobj

        def fail_second(src, dest, **kwargs):
            if Path(src.name).name == 'second.txt':
                dest.write(b'part')
                raise OSError(28, 'disk full')
            return copy(src, dest, **kwargs)

        with patch.object(shutil, 'copyfileobj', fail_second), self.assertRaises(OSError):
            self.publish()
        self.assertEqual(listing(self.design), before)
        self.publish()
        self.assertEqual(listing(self.design), listing(self.exported))

    def test_failed_relocation_rolls_back_edits_deletions_and_new_files(self):
        before = listing(self.design)
        write(self.exported, {'model.py': b'new', 'new/file.txt': b'more'})
        (self.exported / OLD_MESH).unlink()
        with self.assertRaises(OSError):
            formal_worker._publish_work(self.exported, self.design, seed=self.seed, complete=True,
                                            guest_work='/work', relocation_private=self.seed / 'model.py')
        self.assertEqual(listing(self.design), before)
        self.assertFalse((self.design / 'new').exists())
        self.assertTrue(os.path.samefile(self.earlier / OLD_MESH, self.design / OLD_MESH))

    def test_unchanged_files_are_left_in_place_and_stay_shared(self):
        before = {name: os.stat(self.design / name) for name in ('model.py', OLD_MESH, MESH)}
        self.publish()
        for name, stamp in before.items():
            now = os.stat(self.design / name)
            self.assertEqual((now.st_ino, now.st_mtime_ns), (stamp.st_ino, stamp.st_mtime_ns), name)
        self.assertEqual(os.stat(self.earlier / MESH).st_ino, os.stat(self.design / MESH).st_ino)
        self.assertEqual(os.stat(self.design / MESH).st_nlink, 2)

    def test_a_changed_file_is_replaced_without_writing_into_the_earlier_revision(self):
        (self.exported / MESH).write_bytes(b'rebuilt mesh')
        (self.exported / 'model.py').write_bytes(b'new source')
        self.publish()
        self.assertEqual((self.design / MESH).read_bytes(), b'rebuilt mesh')
        self.assertEqual((self.earlier / MESH).read_bytes(), b'n' * 8192, 'The earlier revision is frozen')
        self.assertNotEqual(os.stat(self.earlier / MESH).st_ino, os.stat(self.design / MESH).st_ino)
        self.assertEqual((self.design / 'model.py').read_bytes(), b'new source')
        self.assertEqual((self.earlier / 'model.py').read_bytes(), b'source')
        self.assertEqual(os.stat(self.design / OLD_MESH).st_nlink, 2, 'The untouched mesh is still shared')

    def test_a_file_the_agent_deleted_leaves_only_the_new_revision(self):
        (self.exported / OLD_MESH).unlink()
        self.publish()
        self.assertFalse((self.design / OLD_MESH).exists())
        self.assertEqual((self.earlier / OLD_MESH).read_bytes(), b'o' * 4096)

    def test_a_host_edit_during_the_turn_is_still_refused(self):
        (self.design / 'model.py').write_bytes(b'edited on the host')
        with self.assertRaisesRegex(ValueError, 'host design changed'):
            self.publish()


class WorkerTurnTests(unittest.TestCase):
    """The real worker entry point with a native-style layout below the turn folder."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name).resolve() / 'repo'
        self.project = self.repo / '.runtime_runs/projects/one'
        self.design = self.project / 'runs/r01/design'
        write(self.design, {'model.py': b'own source', 'notes.txt': b'unchanged notes', OLD_MESH: b'o' * 4096})
        (self.project / 'workflow.json').write_text(json.dumps({'revision': 1, 'request': {}}))
        (self.project / 'task.md').write_text('own task')
        (self.project / 'criteria.json').write_text('{}')
        sdk = self.repo / 'simulation_ready_cad_workflow/validation_pipeline'
        write(sdk, {'__init__.py': b'', 'slim_harness/asset.py': b'PUBLIC_SDK'})
        (self.repo / 'benchmark_templates').mkdir()
        runtime = self.repo / 'runtime.json'
        runtime.write_text(json.dumps({'backend': 'local_wsl', 'staging_root': '/cadharness-benchmark-sandbox/accepted'}))
        config = self.repo / 'sandbox-config.json'
        config.write_text(json.dumps({'schema_version': 1, 'clients': {'codex': {'runtime_profile': str(runtime)}}}))
        self.worker = types.SimpleNamespace(
            benchmark_sandbox_context={'workspace': str(self.repo), 'project': str(self.project),
                'role': 'author', 'client': 'codex', 'config_path': str(config), 'code_root': str(self.repo)},
            model='test-model', reasoning_effort='high', session_id=None)
        self.turn = self.project / 'worker_turns/t001_author'

    def native_layout(self, runtime_profile, output_dir, client, readonly=False):
        root = str(Path(output_dir).resolve() / 'backend-run')
        return {'root': root, 'work': root + '/work', 'reference': root + '/reference', 'task': root + '/input',
                'cwd': root + '/work', 'cad_python': sys.executable, 'chrono_python': None}

    def run_turn(self, *, released=True):
        session = '00000000-0000-4000-8000-000000000001'

        def start_turn(request_path, output):
            request = json.loads(request_path.read_text())
            live = output / 'backend-run'
            shutil.copytree(request['work_source'], live / 'work')
            shutil.copytree(request['reference_source'], live / 'reference')
            (live / 'work/model.py').write_text('completed source')
            write(live / 'work', {MESH: b'n' * 8192})
            shutil.copytree(live / 'work', output / 'exported-work')
            state = output / 'session-state'
            write(state, {'session.json': b'{}'})
            (output / 'formal-receipt.json').write_text(json.dumps({
                'status': 'completed', 'cleanup_confirmed': True, 'client_completed': True,
                'artifacts_released': released, 'work_export_complete': True, 'session_id': session,
                'session_state_path': str(state), 'exported_work_path': str(output / 'exported-work')}))
            (output / 'events.jsonl').write_text(json.dumps({'type': 'thread.started', 'thread_id': session})
                + '\n' + json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 3}}) + '\n')
            (output / 'response.json').write_text(json.dumps({'status': 'ready', 'summary': 'Complete',
                'evidence_paths': [], 'issues': []}))
            return types.SimpleNamespace(returncode=0, pid=12345, poll=lambda: 0,
                                         communicate=lambda timeout: (None, None))
        base = 'simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_transport.'
        with patch(base + 'start_turn', side_effect=start_turn), \
                patch(base + 'describe_layout', side_effect=self.native_layout):
            return formal_worker.run_turn(self.worker, self.design, 'task', self.turn, 10)

    def test_published_turn_leaves_the_design_complete_and_one_delta(self):
        result = self.run_turn()
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(listing(self.design), {'model.py': b'completed source', 'notes.txt': b'unchanged notes',
                                                OLD_MESH: b'o' * 4096, MESH: b'n' * 8192})
        private = self.turn / '.benchmark-sandbox'
        self.assertEqual(listing(private / 'sandbox-input/work'), {'model.py': b'own source'})
        self.assertEqual(listing(private / 'sandbox-run/backend-run/work'), {})
        self.assertEqual(listing(private / 'sandbox-run/exported-work'), {'model.py': b'completed source'})
        report = json.loads((private / MANIFEST_NAME).read_text())
        self.assertTrue(report['passed'])
        self.assertEqual(listing(private / 'sandbox-input/reference'), {}, 'The sandbox copy of the reference is the one kept')
        self.assertTrue((private / 'sandbox-run/backend-run/reference/sdk').is_dir())
        self.assertEqual(self.worker.session_id, '00000000-0000-4000-8000-000000000001')
        self.assertTrue((private / 'sandbox-run/session-state/session.json').is_file())
        self.assertTrue((self.turn / 'events.jsonl').is_file())
        self.assertNotIn('storage', json.dumps(result['sandbox']), 'The public receipt is unchanged')

    @unittest.skipIf(os.name == 'nt', 'POSIX hard links')
    def test_a_turn_keeps_untouched_meshes_shared_with_the_earlier_revision(self):
        earlier = self.project / 'runs/r00/design' / OLD_MESH
        earlier.parent.mkdir(parents=True)
        os.link(self.design / OLD_MESH, earlier)
        self.assertEqual(self.run_turn()['status'], 'ready')
        self.assertEqual(os.stat(earlier).st_ino, os.stat(self.design / OLD_MESH).st_ino)
        self.assertEqual(earlier.read_bytes(), b'o' * 4096)
        self.assertEqual((self.design / 'model.py').read_text(), 'completed source')

    def test_next_turn_is_staged_from_the_complete_design(self):
        self.run_turn()
        plan = formal_worker.prepare_turn(self.worker, self.design, 'task', self.project / 'worker_turns/t002_author')
        staged = listing(plan['request'].parent / 'work')
        self.assertEqual(staged, {'model.py': b'completed source', 'notes.txt': b'unchanged notes',
                                  OLD_MESH: b'o' * 4096, MESH: b'n' * 8192})

    def test_withheld_turn_publishes_nothing_and_keeps_every_copy(self):
        self.run_turn(released=False)
        self.assertEqual(listing(self.design), {'model.py': b'own source', 'notes.txt': b'unchanged notes',
                                                OLD_MESH: b'o' * 4096})
        private = self.turn / '.benchmark-sandbox'
        self.assertEqual(len(listing(private / 'sandbox-input/work')), 3)
        self.assertEqual(len(listing(private / 'sandbox-run/backend-run/work')), 4)
        self.assertEqual(len(listing(private / 'sandbox-run/exported-work')), 4)


if __name__ == '__main__':
    unittest.main()
