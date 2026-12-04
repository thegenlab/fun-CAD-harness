import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import tarfile
import unittest
from unittest import mock

from ..benchmark_sandbox import formal_compute_wsl as wsl
from ..benchmark_sandbox.formal_relocation import map_paths, rebind_source_stats
from ..runtime.bounded_subprocess import BoundedSubprocessError


class WslComputeTests(unittest.TestCase):
    def test_nonportable_archive_paths_reject_before_any_outside_write(self):
        names = ['outputs/0/C:/escape.txt', 'outputs/0/a\\..\\escape.txt', 'outputs/0/../escape.txt',
                 'outputs//0/file.txt', 'outputs/0/./file.txt', 'outputs/0/CON.txt', 'outputs/0/trailing.']
        for name in names:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); raw = root / 'raw'; raw.mkdir()
                sentinel = root / 'outside.txt'; sentinel.write_bytes(b'KEEP')
                archive = root / 'malicious.tar'
                with tarfile.open(archive, 'w') as stream:
                    member = tarfile.TarInfo(name); member.size = 4
                    stream.addfile(member, io.BytesIO(b'TEST'))
                with self.assertRaises(ValueError):
                    wsl.extract_archive(archive, raw, {'0'})
                self.assertEqual(sentinel.read_bytes(), b'KEEP')
                self.assertEqual(list(raw.rglob('*')), [])
                self.assertEqual({path.name for path in root.iterdir()}, {'raw', 'outside.txt', 'malicious.tar'})

    def profile(self):
        return {'schema_version': 1, 'backend': 'wsl_srt', 'distribution': 'CADHarness-Isolation',
            'staging_root': '/cadharness-benchmark-sandbox/compute-tests', 'run_user': 'harness',
            'controller_python': '/public/cad-python', 'interpreter_map': {sys.executable: '/public/cad-python'},
            'runtime': {'node_executable': '/usr/bin/node', 'srt_entrypoint': '/public/srt/dist/cli.js',
                        'tini_executable': '/sbin/tini-static'}, 'runtime_read_paths': ['/usr/bin', '/public']}

    def test_profile_keeps_the_existing_distribution_and_no_network_account_options(self):
        profile = self.profile()
        self.assertEqual(wsl.validate_profile(profile), profile)
        for changed in ({**profile, 'distribution': 'Ubuntu'}, {**profile, 'run_user': 'root'},
                        {**profile, 'runtime_read_paths': ['/home']},
                        {**profile, 'runtime': {**profile['runtime'], 'allowed_domains': ['example.invalid']}}):
            with self.assertRaises(ValueError):
                wsl.validate_profile(changed)

    def test_relocation_maps_binding_keys_but_keeps_hashes_and_numbers(self):
        digest = 'a' * 64
        value = {'source_file': r'F:\work\design\part.step', 'source_sha256': digest,
                 'bindings': {r'f:\work\design\part.step': digest}, 'step_s': .001, 'status': 'unfinished'}
        mapped = map_paths(value, [(r'F:\work\design', '/isolated/input')])
        self.assertEqual(mapped['source_file'], '/isolated/input/part.step')
        self.assertEqual(mapped['bindings'], {'/isolated/input/part.step': digest})
        self.assertEqual((mapped['source_sha256'], mapped['step_s'], mapped['status']), (digest, .001, 'unfinished'))

    def test_source_stat_requires_exact_unchanged_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'source.dat'; source.write_bytes(b'UNCHANGED_SOURCE_BYTES')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            record = {'source_file': str(source), 'source_sha256': digest, 'source_stat': [0, 0, 0], 'mass': 2.5}
            changes = []
            updated = rebind_source_stats(record, allowed_roots=[root], records=changes)
            info = source.stat()
            self.assertEqual(updated['source_stat'], [info.st_size, info.st_mtime_ns, info.st_ino])
            self.assertEqual(updated['source_sha256'], digest)
            self.assertEqual(updated['mass'], 2.5)
            self.assertEqual(changes[0]['original_stat'], [0, 0, 0])
            source.write_bytes(b'CHANGED')
            with self.assertRaises(ValueError):
                rebind_source_stats(record, allowed_roots=[root], records=[])

    def test_prepare_keeps_source_bytes_and_records_distinct_request_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            project = workspace / '.runtime_runs/projects/p'
            design = project / 'runs/r01/design'; design.mkdir(parents=True)
            output = project / 'runs/r01/attempts/a'; output.mkdir(parents=True)
            (project / 'workflow.json').write_text('{"schema_version":"slim_harness_workflow_v1","revision":1}')
            source = design / 'model.py'; source.write_bytes(b'EXACT_SOURCE = "F:\\literal\\source"\n')
            request = output / 'request.json'
            original = json.dumps({'source': str(source), 'output': str(output / 'result.json'), 'step_s': .001}).encode()
            request.write_bytes(original)
            def sdk(_repository, destination, _project):
                destination.mkdir()
                (destination / 'public.txt').write_text('PUBLIC_SDK')
            with mock.patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=sdk):
                plan = wsl.prepare_call([sys.executable, '-m', 'public.worker', str(request)], profile=self.profile(),
                    workspace=workspace, project=project, inputs=[design, request], outputs=[output],
                    timeout_seconds=10, max_rss_bytes=1000000, max_output_bytes=10000, env={}, input_bytes=b'',
                    cwd=workspace, experimental_no_timeout=False)
            sources = [row for row in plan['job']['files'] if row['host'] == str(source)]
            self.assertEqual(Path(sources[0]['staged']).read_bytes(), source.read_bytes())
            requests = [row for row in plan['job']['files'] if row['host'] == str(request)]
            self.assertTrue(all(row['original_sha256'] != row['staged_sha256'] for row in requests))
            self.assertEqual(request.read_bytes(), original)
            self.assertNotIn(str(request), plan['job']['command'])
            self.assertTrue(plan['job']['command'][-1].startswith(plan['job']['root']))

    def test_runtime_bindings_export_real_verified_bytes_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); runtime = root / 'runtime'; runtime.mkdir()
            source = runtime / 'python'; source.write_bytes(b'PUBLIC_RUNTIME_EXACT_BYTES')
            output = root / 'output'; output.mkdir()
            digest = wsl._sha(source)
            records = []
            result = wsl._capture_runtime_bindings({'runtime_bindings': {str(source): digest}, 'completed': True},
                output=output, roots=[runtime], identity='run-one', evidence={}, records=records)
            captured = Path(next(iter(result['runtime_bindings'])))
            self.assertEqual(captured.read_bytes(), source.read_bytes())
            self.assertEqual(result['runtime_bindings'][str(captured)], digest)
            self.assertTrue(result['completed'])
            self.assertEqual(records[0]['original_linux_path'], str(source))
            outside = root / 'outside'; outside.write_bytes(b'UNGRANTED')
            with self.assertRaises(ValueError):
                wsl._capture_runtime_bindings({'runtime_bindings': {str(outside): wsl._sha(outside)}},
                    output=output, roots=[runtime], identity='run-two', evidence={}, records=[])

    def test_recovery_preserves_executed_request_hash_and_real_runtime_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); host = root / 'host'; host.mkdir(); raw = root / 'raw'; raw.mkdir()
            metadata = raw / 'metadata'; metadata.mkdir()
            source = root / 'design'; source.mkdir(); model = source / 'model.dat'; model.write_bytes(b'ORIGINAL_SOURCE')
            original_request = host / 'request.json'; original_request.write_bytes(b'{"original":true}\n')
            executed_request = b'{"executed":true}\n'
            output = raw / 'outputs/0'; output.mkdir(parents=True)
            (output / 'request.json').write_bytes(executed_request)
            evidence = output / 'runtime-evidence/run/python'; evidence.parent.mkdir(parents=True); evidence.write_bytes(b'RUNTIME')
            result = {'source_file': '/linux/design/model.dat', 'source_sha256': wsl._sha(model), 'source_stat': [0, 0, 0],
                'request_path': '/linux/out/request.json', 'request_sha256': hashlib.sha256(executed_request).hexdigest(),
                'runtime_bindings': {'/linux/out/runtime-evidence/run/python': wsl._sha(evidence)}, 'step_s': .001}
            (output / 'result.json').write_text(json.dumps(result))
            wsl._save(metadata / 'relocation-inputs.json', {'files': [{'linux': '/linux/out/request.json',
                'executed_sha256': hashlib.sha256(executed_request).hexdigest(), 'original_sha256': wsl._sha(original_request)}]})
            plan = {'scratch': root, 'job': {'outputs': [{'host': str(host), 'linux': '/linux/out', 'index': '0'}],
                'mappings': [(str(host), '/linux/out'), (str(source), '/linux/design')]}}
            wsl.recover_outputs(plan, raw)
            recovered = json.loads((host / 'result.json').read_text())
            self.assertEqual(original_request.read_bytes(), b'{"original":true}\n')
            self.assertEqual(recovered['request_sha256'], hashlib.sha256(executed_request).hexdigest())
            self.assertNotEqual(recovered['request_sha256'], wsl._sha(original_request))
            binding_path = Path(next(iter(recovered['runtime_bindings'])))
            self.assertTrue(binding_path.is_file())
            self.assertEqual(wsl._sha(binding_path), next(iter(recovered['runtime_bindings'].values())))
            self.assertEqual(recovered['source_sha256'], wsl._sha(model))
            self.assertEqual(recovered['source_stat'][2], model.stat().st_ino)

    def test_typed_linux_rss_failure_never_uses_windows_runner(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); metadata = root / 'metadata'; metadata.mkdir()
            wsl._save(metadata / 'controller-result.json', {'cleanup_confirmed': True,
                'error': {'code': 'BOUNDED_SUBPROCESS_RSS', 'message': 'Actual Linux descendant RSS limit'},
                'memory_budget': {'mode': 'explicit', 'max_rss_bytes': 123}, 'cooperative_cleanup': {'requested': True}})
            plan = {'scratch': root, 'job': {}, 'profile': self.profile()}
            runner = mock.Mock(side_effect=AssertionError('Windows RSS must not be used'))
            with mock.patch.object(wsl, 'prepare_call', return_value=plan), mock.patch.object(wsl, '_stage'), \
                 mock.patch.object(wsl, '_invoke', return_value=0), mock.patch.object(wsl, '_fetch', return_value=root), \
                 mock.patch.object(wsl, 'recover_outputs') as recovered:
                with self.assertRaises(BoundedSubprocessError) as raised:
                    wsl.run_compute([sys.executable], profile=self.profile(), workspace=root, project=root,
                        inputs=[], outputs=[], timeout_seconds=1, runner=runner)
            runner.assert_not_called(); recovered.assert_called_once()
            self.assertEqual(raised.exception.code, 'BOUNDED_SUBPROCESS_RSS')
            self.assertEqual(raised.exception.memory_budget['max_rss_bytes'], 123)
            self.assertFalse(raised.exception.sandbox_output_recovery_pending)

    def test_host_supervisor_identity_routes_stop_to_owned_linux_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); marker = root / 'sandbox-stop-one.json'; marker.write_text('{}')
            plan = {'scratch': root, 'profile': self.profile(), 'job': {'controller': '/isolated/__controller',
                'limits': {'timeout_seconds': 2}}, 'host_supervision': {'stop_file': str(marker),
                'workflow_pid': 4321, 'workflow_started_at_epoch': 1234.5}}
            class Process:
                pid = 9876
                returncode = None
                def poll(self): return self.returncode
                def wait(self, timeout=None): self.returncode = 0; return 0
            def stop(_plan):
                record = json.loads(Path(str(marker) + '.active.json').read_text())
                self.assertEqual(record['workflow_pid'], 4321)
                self.assertEqual(record['workflow_started_at_epoch'], 1234.5)
                self.assertEqual(record['stop_file'], str(marker))
                self.assertEqual(record['controller_pid'], 9876)
                self.assertEqual(record['controller_kind'], 'owned_wsl_transport')
            with mock.patch.object(wsl.subprocess, 'Popen', return_value=Process()), mock.patch.object(wsl, '_stop', side_effect=stop) as stopped:
                self.assertEqual(wsl._invoke(plan), 0)
            stopped.assert_called_once_with(plan)
            self.assertEqual(json.loads(Path(str(marker) + '.active.json').read_text())['status'], 'stopped')


if __name__ == '__main__':
    unittest.main()
