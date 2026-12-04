"""Real oversize work remains withheld while its native evidence survives privately."""
import base64
from contextlib import redirect_stdout
import gzip
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import threading
from types import ModuleType
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_archive, formal_limits, formal_state, formal_transport
from ..benchmark_sandbox.remote.hpc import formal_generation
from ..benchmark_sandbox.agents.agent_support import collect_outputs
from ..benchmark_sandbox.remote.cpu import native_codex


SESSION = '26efac93-97a6-42e2-8600-f7e8ceec0d47'


class FormalWorkExportFailureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        spec = importlib.util.spec_from_file_location('export_guest_fixture', formal_generation.BASE / 'formal_guest.py')
        self.helper = importlib.util.module_from_spec(spec)
        modules = {'formal_limits': formal_limits, 'formal_state': formal_state}
        if sys.platform == 'win32':
            modules['tty'] = ModuleType('tty')  # Capture uses no terminal operation.
        with patch.object(sys, 'path', list(sys.path)), patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.helper)

    def archive(self, files):
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode='w') as archive:
            for name, data in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
        return 'FORMAL_PRIVATE_BASE64_BEGIN\n' + base64.b64encode(gzip.compress(raw.getvalue())).decode() + '\nFORMAL_PRIVATE_BASE64_END'

    def capture_oversize_work(self, work_bytes=None, file_count=1):
        work = self.root / 'work'; work.mkdir()
        with (work / 'ordinary-large.step').open('wb') as stream:
            stream.truncate(formal_limits.WORK_BYTES + 1 if work_bytes is None else work_bytes)
        for index in range(1, file_count):
            (work / f'part-{index}.step').write_bytes(b'')
        return self.capture_work(work)

    def capture_work(self, work):
        private = self.root / 'cursor-private'; private.mkdir()
        (private / 'summary.json').write_text('{"guest_agent_cleanup_confirmed":true,"auth_absent_after_stop":true}')
        for name in ('ordinary-preflight.json', 'clock.json'):
            (private / name).write_text('{}')
        (private / 'events.jsonl').write_text('{"type":"result","session_id":"' + SESSION + '"}\n')
        control = self.root / 'control'; control.mkdir()
        config = {'client': 'cursor', 'work': str(work), 'events': str(private / 'events.jsonl'),
            'formal': {'response_file': str(private / 'absent-response')}, 'home': 'unused', 'cwd': str(work)}
        def mapped_path(*parts):
            path = Path(*parts)
            if path == Path('/run/cursor-private') or Path('/run/cursor-private') in path.parents:
                return private / path.relative_to('/run/cursor-private')
            if path == Path('/formal-private/review-source-identity'):
                return self.root / 'absent-identity'
            return path
        with patch.dict(sys.modules, {'formal_state': formal_state}), \
                patch.object(formal_state, 'capture_session', return_value={'session.json': b'{"session_id":"' + SESSION.encode() + b'"}'}), \
                patch.object(self.helper, 'Path', side_effect=mapped_path), patch.object(self.helper, 'require_guest'), \
                patch.object(self.helper, 'settings', return_value=config), patch.object(self.helper, 'CONTROL', control), \
                redirect_stdout(io.StringIO()) as captured:
            self.helper.capture()
        return formal_archive.read_files(captured.getvalue())

    def test_saved_hidden_cache_failures_export_all_ordinary_artifacts(self):
        work = self.root / 'work'; work.mkdir()
        expected = {
            'model.py': b'PUBLIC_MODEL_SOURCE', 'assembly.step': b'PUBLIC_STEP',
            'scene.json': b'{"bodies":[]}', '.tmp_scene_export/scene.json': b'PUBLIC_TEMP_SCENE',
            '.step-shape-cache/part.step': b'PUBLIC_SHAPE_CACHE',
            '.cad-step-cache/part.step': b'PUBLIC_CAD_CACHE',
            '.build-info': b'PUBLIC_BUILD_METADATA',
            'design/.previous_revision/model.py': b'PUBLIC_PREVIOUS_SOURCE',
        }
        for name, data in expected.items():
            path = work / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
        for name in formal_state.MANAGED_WORK_CONTROL_NAMES:
            path = work / name; path.mkdir(); (path / 'control.txt').write_bytes(b'PRIVATE_NATIVE_CONTROL')
        self.assertEqual(formal_state.work_export_issues(work), [])
        files, metadata = self.capture_work(work)
        self.assertTrue(metadata['work_export_complete'])
        self.assertEqual(sorted(metadata['work_files']), sorted(expected))
        self.assertEqual({name[5:]: value for name, value in files.items() if name.startswith('work/')}, expected)

    def test_hidden_artifact_bytes_still_receive_account_value_scan(self):
        work = self.root / 'work'; (work / '.step-shape-cache').mkdir(parents=True)
        (work / '.step-shape-cache/ordinary.txt').write_bytes(b'SYNTHETIC_ACCOUNT_VALUE')
        files, _ = self.capture_work(work)
        with self.assertRaisesRegex(ValueError, 'Private account value'):
            formal_archive.read_files(self.archive(files), [b'SYNTHETIC_ACCOUNT_VALUE'])

    def test_hidden_directory_does_not_allow_account_files_or_links(self):
        work = self.root / 'work'; (work / '.cad-step-cache').mkdir(parents=True)
        (work / '.cad-step-cache/auth.json').write_bytes(b'SYNTHETIC_PRIVATE_ACCOUNT')
        self.assertEqual(formal_state.work_export_issues(work), [
            {'path': '.cad-step-cache/auth.json', 'reason': 'unsupported_ordinary_file'}])
        (work / '.cad-step-cache/auth.json').unlink()
        target = self.root / 'outside'; target.mkdir(); (target / 'never-export.txt').write_bytes(b'OUTSIDE_WORK')
        link = work / '.cad-step-cache/linked'
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            self.skipTest('Directory symlink creation is not available on this host')
        self.assertEqual(formal_state.work_export_issues(work), [
            {'path': '.cad-step-cache/linked', 'reason': 'unsupported_directory'}])
        with self.assertRaisesRegex(ValueError, 'unsupported ordinary outputs'):
            self.capture_work(work)

    def test_hidden_cache_size_is_counted_and_never_silently_omitted(self):
        work = self.root / 'work'; (work / '.cad-step-cache').mkdir(parents=True)
        with (work / '.cad-step-cache/oversized.step').open('wb') as stream:
            stream.truncate(formal_limits.WORK_BYTES + 1)
        files, metadata = self.capture_work(work)
        self.assertFalse(metadata['work_export_complete'])
        self.assertEqual(metadata['work_export_error']['scope'], 'ordinary_work')
        self.assertEqual(metadata['work_export_error']['exceeded'], ['content_bytes'])
        self.assertEqual(metadata['work_export_error']['observed']['content_bytes'], formal_limits.WORK_BYTES + 1)
        self.assertFalse(any(name.startswith('work/') for name in files))
        self.assertIn('session/session.json', files)

    def test_native_exporters_keep_hidden_artifacts_without_releasing_root_controls(self):
        work = self.root / 'work'; (work / '.step-shape-cache').mkdir(parents=True)
        (work / '.step-shape-cache/part.step').write_bytes(b'PUBLIC_SHAPE')
        (work / '.build-info').write_bytes(b'PUBLIC_METADATA')
        (work / '.codex').mkdir(); (work / '.codex/config.toml').write_bytes(b'PRIVATE_CONTROL')
        config = {'formal_turn': {'schema_version': 1},
            'export_roots': [{'name': 'work', 'path': str(work)}],
            'work': str(work), 'pair_root': str(self.root / 'pair'), 'srt_output': str(self.root / 'runtime')}
        files, skipped, total = collect_outputs(config)
        self.assertEqual(skipped, [])
        self.assertEqual({name: base64.b64decode(data) for name, data in files.items()}, {
            'outputs/work/.step-shape-cache/part.step': b'PUBLIC_SHAPE',
            'outputs/work/.build-info': b'PUBLIC_METADATA'})
        self.assertEqual(total, len(b'PUBLIC_SHAPE') + len(b'PUBLIC_METADATA'))
        (self.root / 'pair').mkdir()
        inventory = native_codex._publish(config, [])
        self.assertEqual(sorted(row['path'] for row in inventory), [
            'work/.build-info', 'work/.step-shape-cache/part.step'])
        self.assertEqual(config['formal_export_issues'], [])
        self.assertFalse((self.root / 'pair/public/work/.codex').exists())
        self.assertEqual((self.root / 'pair/public/work/.step-shape-cache/part.step').read_bytes(), b'PUBLIC_SHAPE')

    def test_native_exporters_report_hidden_account_file_and_scan_hidden_artifact_secret(self):
        work = self.root / 'work'; (work / '.step-shape-cache').mkdir(parents=True)
        (work / '.step-shape-cache/auth.json').write_bytes(b'SYNTHETIC_PRIVATE_ACCOUNT')
        (work / '.step-shape-cache/result.txt').write_bytes(b'SYNTHETIC_PRIVATE_ACCOUNT')
        config = {'formal_turn': {'schema_version': 1},
            'export_roots': [{'name': 'work', 'path': str(work)}],
            'work': str(work), 'pair_root': str(self.root / 'pair'), 'srt_output': str(self.root / 'runtime')}
        files, skipped, _ = collect_outputs(config)
        self.assertEqual(skipped, [{'path': '.step-shape-cache/auth.json', 'reason': 'unsupported_ordinary_file'}])
        self.assertNotIn('outputs/work/.step-shape-cache/auth.json', files)
        with self.assertRaisesRegex(RuntimeError, 'Known account value'):
            native_codex._publish(config, [b'SYNTHETIC_PRIVATE_ACCOUNT'])
        self.assertFalse((self.root / 'pair/public').exists())

    def test_capture_keeps_session_and_reports_size_without_reading_or_exporting_large_work(self):
        files, metadata = self.capture_oversize_work()
        self.assertFalse(metadata['work_export_complete'])
        self.assertEqual(metadata['work_files'], [])
        self.assertEqual(metadata['work_export_error']['observed'], {
            'content_bytes': formal_limits.WORK_BYTES + 1, 'file_count': 1,
            'max_path_bytes': len('ordinary-large.step')})
        self.assertEqual(metadata['work_export_error']['exceeded'], ['content_bytes'])
        self.assertIn('session/session.json', files)
        self.assertIn('lifecycle/summary.json', files)
        self.assertIn('events.jsonl', files)
        self.assertFalse(any(name.startswith('work/') for name in files))
        self.assertNotIn('response.json', files)
        self.assertTrue((self.root / 'control/finished').exists())

    def test_inventory_reports_all_breached_dimensions_and_excludes_owned_controls(self):
        work = self.root / 'work'; work.mkdir()
        (work / 'first.step').write_bytes(b'ONE')
        (work / 'second.step').write_bytes(b'TWO')
        project = work / '.cadharness-draft/.runtime_runs/projects/own'
        project.mkdir(parents=True)
        (project / 'construction_budget.json').write_bytes(b'x' * 100)
        with patch.object(self.helper, 'MAX_RAW', 5), patch.object(self.helper, 'FILE_COUNT', 1), \
                patch.object(self.helper, 'PATH_BYTES', 20):
            files, error = self.helper.work_inventory(work, skip_roots=formal_state.MANAGED_WORK_CONTROL_NAMES)
        self.assertEqual(len(files), 2)
        self.assertEqual(error['observed'], {'content_bytes': 6, 'file_count': 2, 'max_path_bytes': 11})
        self.assertEqual(error['exceeded'], ['content_bytes', 'file_count', 'max_path_bytes'])

    def test_exact_work_byte_limit_leaves_room_for_session_and_metadata(self):
        with patch.object(self.helper, 'MAX_RAW', 1024), patch.object(formal_archive, 'WORK_BYTES', 1024):
            files, metadata = self.capture_oversize_work(work_bytes=1024)
        self.assertTrue(metadata['work_export_complete'])
        self.assertIsNone(metadata['work_export_error'])
        self.assertIn('session/session.json', files)
        self.assertEqual(len(files['work/ordinary-large.step']), 1024)

    def test_exact_work_file_limit_preserves_session_when_combined_file_count_exceeds_limit(self):
        files, metadata = self.capture_oversize_work(work_bytes=0, file_count=formal_limits.FILE_COUNT)
        error = metadata['work_export_error']
        self.assertEqual(error['scope'], 'combined_handoff')
        self.assertGreater(error['observed']['file_count'], formal_limits.FILE_COUNT)
        self.assertEqual(error['exceeded'], ['file_count'])
        self.assertIn('session/session.json', files)
        self.assertIn('lifecycle/summary.json', files)
        self.assertEqual(metadata['work_files'], [])
        self.assertFalse(metadata['work_export_complete'])
        self.assertFalse(any(name.startswith('work/') for name in files))

    def test_diagnostic_archive_cannot_claim_partial_work_or_unproven_failure_or_expose_secret(self):
        files, _ = self.capture_oversize_work()
        variants = [dict(files, **{'work/partial.step': b'PARTIAL'}), dict(files, **{'response.json': b'{}'})]
        metadata = json.loads(files['handoff.json'])
        metadata['work_export_error']['observed']['content_bytes'] = 1
        variants.append(dict(files, **{'handoff.json': json.dumps(metadata).encode()}))
        for data in variants:
            with self.subTest(files=list(data)), self.assertRaises(ValueError):
                formal_archive.read_files(self.archive(data))
        with self.assertRaises(ValueError):
            formal_archive.read_files(self.archive(files), [SESSION.encode()])

    def test_transport_keeps_diagnostic_state_but_never_offers_mismatched_work_session_for_resume(self):
        session = self.root / 'session'; session.mkdir()
        (session / 'session.json').write_text(json.dumps({'client': 'codex', 'session_id': SESSION}))
        rollout = session / 'codex/sessions/own.jsonl'; rollout.parent.mkdir(parents=True)
        rollout.write_text('\n'.join(json.dumps(row) for row in [
            {'type': 'session_meta', 'payload': {'id': SESSION}},
            {'type': 'event_msg', 'payload': {'type': 'task_started', 'turn_id': 'current-turn'}},
            {'type': 'turn_context', 'payload': {'turn_id': 'current-turn', 'model': 'gpt-6-astra', 'effort': 'high'}}]) + '\n')
        events = self.root / 'native-events.jsonl'
        events.write_text('\n'.join(json.dumps(row) for row in [
            {'type': 'thread.started', 'thread_id': SESSION},
            {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{"status":"draft_complete"}'}},
            {'type': 'turn.completed'}]) + '\n')
        schema = self.root / 'schema.json'; schema.write_text('{"type":"object"}')
        empty_work = self.root / 'empty-work'; empty_work.mkdir()
        _, metadata = self.capture_oversize_work()
        backend = {'receipt': {'cleanup_confirmed': True, 'passed': False, 'work_export_complete': False,
            'work_export_error': metadata['work_export_error']}, 'events': events, 'work': empty_work,
            'session': session, 'response': self.root / 'absent-response'}
        for readonly in (False, True):
            output = self.root / str(readonly); output.mkdir()
            request = {'client': 'codex', 'model': 'gpt-6-astra', 'reasoning_effort': 'high', 'readonly': readonly,
                'runtime_profile': {'backend': 'local_wsl'}, 'response_schema_file': str(schema)}
            with patch.object(formal_transport, '_local', return_value=backend):
                receipt = formal_transport.run_turn(request, output, threading.Event())
            self.assertEqual(receipt['status'], 'provider_error')
            self.assertEqual(receipt['provider_error']['kind'], 'work_export')
            self.assertIsNone(receipt['configuration_error'])
            self.assertIsNone(receipt['model_binding_error'])
            self.assertTrue(receipt['observed_model_binding']['verified'])
            self.assertTrue(receipt['diagnostic_session_state_preserved'])
            self.assertTrue((output / 'diagnostic-session-state/session.json').exists())
            self.assertFalse(receipt['session_state_preserved'])
            self.assertIsNone(receipt['session_state_path'])
            self.assertIsNone(receipt['session_id'])
            self.assertFalse(receipt['artifacts_released'])
            self.assertFalse(receipt['work_export_complete'])
            self.assertFalse((output / 'exported-work').exists())
            self.assertFalse((output / 'response.json').exists())


if __name__ == '__main__':
    unittest.main()
