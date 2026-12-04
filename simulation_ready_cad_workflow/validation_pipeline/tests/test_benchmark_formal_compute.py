"""Compute routing contracts; no CAD, solver, client or network execution."""
import json
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ..benchmark_sandbox import formal_compute as compute
from ..runtime.bounded_subprocess import BoundedSubprocessError, BoundedSubprocessResult


class FormalComputeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.workspace = self.root / 'repository'; self.workspace.mkdir()
        self.project = self.workspace / '.runtime_runs/projects/current'
        self.design = self.project / 'runs/r01/design'; self.design.mkdir(parents=True)
        self.output = self.project / 'runs/r01/attempts/a001'; self.output.mkdir(parents=True)
        (self.project / 'workflow.json').write_text(json.dumps({'schema_version': 'slim_harness_workflow_v1', 'revision': 1}))
        (self.design / 'model.py').write_text('PUBLIC_SOURCE_ONLY')
        self.runtime = self.root / 'runtime'; self.runtime.mkdir()
        self.profile = {'schema_version': 1, 'backend': 'srt', 'controller_python': sys.executable,
            'interpreter_map': {sys.executable: sys.executable}, 'runtime_read_paths': [str(self.runtime)],
            'runtime': {'node_executable': str(self.runtime/'node'), 'srt_entrypoint': str(self.runtime/'cli.js'),
                        'tini_executable': str(self.runtime/'tini')}}
        self.fake_os = SimpleNamespace(name='posix', environ={}, sep=os.sep)

    def install(self, profile=None):
        selected = self.root / 'compute-profile.json'
        selected.write_text(json.dumps(profile or self.profile))
        directory = self.workspace / '.runtime_runs/benchmark_sandbox'; directory.mkdir()
        (directory / 'runtime.json').write_text(json.dumps({'schema_version': 1, 'clients': {}, 'compute': {'runtime_profile': str(selected)}}))

    def sdk(self, _repository, destination, _project):
        destination.mkdir()
        (destination / 'PUBLIC_RUNTIME.txt').write_text('public helper only')

    def call(self, runner, **kwargs):
        return compute.run_compute([sys.executable, '-c', 'synthetic'], workspace=self.workspace,
            project=self.project, inputs=kwargs.pop('inputs', [self.design]), outputs=[self.output],
            timeout_seconds=7, max_rss_bytes=123456, max_output_bytes=4096, runner=runner, **kwargs)

    def test_formal_missing_profile_never_starts_unconfined_runner(self):
        runner = Mock()
        with self.assertRaises(BoundedSubprocessError) as caught:
            self.call(runner)
        self.assertEqual(caught.exception.code, 'FORMAL_SANDBOX_CONFIGURATION')
        runner.assert_not_called()

    def test_declared_inside_boundary_draft_retains_existing_bounded_runner(self):
        self.workspace = self.root / '.cadharness-draft'
        self.project = self.workspace / '.runtime_runs/projects/draft'
        self.project.mkdir(parents=True)
        (self.project / 'workflow.json').write_text(json.dumps({'schema_version': 'slim_sandbox_draft_v1'}))
        expected = BoundedSubprocessResult(2, b'output', b'error', {'scope': 'existing'})
        runner = Mock(return_value=expected)
        self.assertIs(self.call(runner), expected)
        self.assertEqual(runner.call_args.args[0], [sys.executable, '-c', 'synthetic'])
        self.assertEqual(runner.call_args.kwargs['timeout_seconds'], 7)
        self.assertEqual(runner.call_args.kwargs['max_rss_bytes'], 123456)

    def test_missing_unknown_or_malformed_formal_state_never_falls_back(self):
        state = self.project / 'workflow.json'
        for value in (None, {'schema_version': 'unknown'}, {'schema_version': 'slim_sandbox_draft_v1'}, [], 'invalid-json'):
            if value is None:
                state.unlink(missing_ok=True)
            else:
                state.write_text(value if isinstance(value, str) else json.dumps(value))
            runner = Mock()
            with self.subTest(value=value), self.assertRaises(BoundedSubprocessError) as caught:
                self.call(runner)
            self.assertEqual(caught.exception.code, 'FORMAL_SANDBOX_CONFIGURATION')
            runner.assert_not_called()

    def test_other_project_and_current_private_history_are_not_data_grants(self):
        self.install()
        other = self.workspace / '.runtime_runs/projects/other/design'; other.mkdir(parents=True)
        private = self.project / 'worker_turns/reviewer'; private.mkdir(parents=True)
        for source in (other, private, self.project):
            runner = Mock()
            with patch.object(compute, 'os', self.fake_os), self.assertRaises(BoundedSubprocessError):
                self.call(runner, inputs=[source])
            runner.assert_not_called()

    def test_template_workflow_attempt_accepts_its_request_prepared_and_binding_only(self):
        attempt = self.project / 'runs/r01/template_runs/a001'; attempt.mkdir(parents=True)
        prepared = attempt / 'prepared'; prepared.mkdir()
        binding = attempt / 'reviewer_binding'; binding.mkdir()
        request = attempt / 'prepare-123.request.json'; request.write_text('{}')
        inputs, outputs = compute.validate_data_grants(self.workspace, self.project,
            [self.design, request, prepared, binding], [attempt])
        self.assertEqual(inputs, [self.design, request, prepared, binding])
        self.assertEqual(outputs, [attempt])
        sibling = attempt.parent / 'a002'; sibling.mkdir()
        older = self.project / 'runs/r00/template_runs/a001'; older.mkdir(parents=True)
        private = self.project / 'worker_turns/review'; private.mkdir(parents=True)
        for source in (sibling, older, private, attempt.parent):
            with self.subTest(source=source), self.assertRaises(ValueError):
                compute.validate_data_grants(self.workspace, self.project, [source], [attempt])
        for targets in ([attempt.parent], [older], [attempt, sibling]):
            with self.subTest(outputs=targets), self.assertRaises(ValueError):
                compute.validate_data_grants(self.workspace, self.project, [self.design], targets)

    def test_template_workflow_uses_real_attempt_name_and_one_attempt_per_call(self):
        invalid = self.project / 'runs/r01/template_runs/private'; invalid.mkdir(parents=True)
        with self.assertRaises(ValueError):
            compute.validate_data_grants(self.workspace, self.project, [self.design], [invalid])
        other = self.output.parent / 'a002'; other.mkdir()
        with self.assertRaises(ValueError):
            compute.validate_data_grants(self.workspace, self.project, [self.design], [self.output, other])

    def test_runtime_profile_cannot_select_network_or_accounts(self):
        self.install({**self.profile, 'allowed_domains': ['example.invalid']})
        runner = Mock()
        with patch.object(compute, 'os', self.fake_os), self.assertRaises(BoundedSubprocessError):
            self.call(runner)
        runner.assert_not_called()

    def test_nsjail_curated_runtime_mapping_is_readonly_and_keeps_owned_output(self):
        public = self.root / 'curated-system'; public.mkdir()
        target = self.root / 'guest-system'
        executable = self.runtime / 'fixed-python'; executable.write_text('trusted public runtime')
        profile = {**self.profile, 'backend': 'nsjail',
            'interpreter_map': {sys.executable: str(executable)},
            'runtime': {'nsjail_executable': str(self.runtime/'nsjail'), 'tini_executable': str(self.runtime/'tini')},
            'runtime_mounts': [{'source': str(public), 'target': str(target)}]}
        self.install(profile)
        def guarded(command, **_options):
            path = Path(command[-1]); job = json.loads(path.read_text())
            self.assertIn({'source': str(public), 'target': str(target), 'access': 'read'}, job['policy']['mounts'])
            self.assertEqual([row['source'] for row in job['policy']['mounts'] if row['access']=='write'], [str(self.output)])
            self.assertEqual(job['command'][0], str(executable))
            Path(job['result_dir']).mkdir()
            path.with_name('compute-result.json').write_text(json.dumps({'status':'completed', 'returncode':0,
                'cleanup_confirmed':True, 'declared_outputs_recovered':True}))
            return BoundedSubprocessResult(0, b'', b'')
        with patch.object(compute, 'os', self.fake_os), \
                patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=self.sdk):
            self.assertEqual(self.call(guarded).returncode, 0)

    def test_mapped_runtime_rejects_write_access_private_targets_and_srt(self):
        public = self.root / 'curated-system'; public.mkdir()
        executable = self.runtime / 'fixed-python'; executable.write_text('trusted public runtime')
        valid = {**self.profile, 'backend': 'nsjail',
            'interpreter_map': {sys.executable: str(executable)},
            'runtime': {'nsjail_executable': str(self.runtime/'nsjail'), 'tini_executable': str(self.runtime/'tini')}}
        self.install(valid)
        profile_path = self.root / 'compute-profile.json'
        variants = [
            {**valid, 'runtime_mounts':[{'source':str(public),'target':str(self.root/'guest'),'access':'write'}]},
            {**valid, 'runtime_mounts':[{'source':str(public),'target':str(self.project)}]},
            {**valid, 'runtime_mounts':[{'source':str(public),'target':str(self.runtime)}]},
            {**self.profile, 'runtime_mounts':[{'source':str(public),'target':str(self.root/'guest')}]},
        ]
        for profile in variants:
            profile_path.write_text(json.dumps(profile)); runner = Mock()
            with self.subTest(profile=profile), patch.object(compute, 'os', self.fake_os), \
                    patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=self.sdk), \
                    self.assertRaises(BoundedSubprocessError):
                self.call(runner)
            runner.assert_not_called()

    def test_native_controller_receives_rss_time_output_bounds_and_explicit_view(self):
        self.install()
        jobs = []
        memory = {'peak_rss_bytes': 1200, 'scope': 'owned Linux controller and boundary tree'}
        def guarded(command, **options):
            job_path = Path(command[-1]); job = json.loads(job_path.read_text()); jobs.append(job)
            self.assertEqual(options['timeout_seconds'], 7)
            self.assertEqual(options['max_rss_bytes'], 123456)
            self.assertEqual(options['max_output_bytes'], 4096)
            self.assertIsNone(job['policy']['timeout_seconds'])
            self.assertEqual(job['harness_timeout_seconds'], 7)
            writes = [row['source'] for row in job['policy']['mounts'] if row['access'] == 'write']
            self.assertEqual(writes, [str(self.output)])
            self.assertNotIn('HOST_ONLY_TOKEN', job['policy']['env'])
            self.assertNotIn(str(self.workspace), [row['source'] for row in job['policy']['mounts']])
            directory = Path(job['result_dir']); directory.mkdir()
            (directory / 'stdout.log').write_bytes(b'PUBLIC_COMPUTE_RESULT')
            (directory / 'stderr.log').write_bytes(b'')
            job_path.with_name('compute-result.json').write_text(json.dumps({
                'status': 'completed', 'returncode': 0, 'cleanup_confirmed': True}))
            return BoundedSubprocessResult(0, b'', b'', memory)
        with patch.object(compute, 'os', self.fake_os), \
                patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=self.sdk):
            result = self.call(guarded, env={'HOST_ONLY_TOKEN': 'never supplied to authored code'})
        self.assertEqual(result.stdout, b'PUBLIC_COMPUTE_RESULT')
        self.assertIs(result.memory_budget, memory)
        self.assertEqual(len(jobs), 1)

    def test_unknown_cleanup_cannot_be_relabelled_as_compute_success(self):
        self.install()
        def guarded(command, **_options):
            path = Path(command[-1]); job = json.loads(path.read_text())
            Path(job['result_dir']).mkdir()
            path.with_name('compute-result.json').write_text(json.dumps({
                'status': 'completed', 'returncode': 0, 'cleanup_confirmed': False}))
            return BoundedSubprocessResult(0, b'', b'')
        with patch.object(compute, 'os', self.fake_os), \
                patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=self.sdk), \
                self.assertRaises(BoundedSubprocessError) as caught:
            self.call(guarded)
        self.assertEqual(caught.exception.code, 'FORMAL_SANDBOX_CLEANUP')
        scratch = next((self.workspace / '.runtime_runs/sandbox_compute').iterdir())
        self.assertTrue((scratch / 'sdk/PUBLIC_RUNTIME.txt').is_file(), 'An unconfirmed boundary keeps everything')

    def scratch_after(self, receipt, *, returncode=0, error=None):
        self.install()
        def guarded(command, **_options):
            path = Path(command[-1]); job = json.loads(path.read_text())
            directory = Path(job['result_dir']); directory.mkdir()
            (directory / 'stdout.log').write_bytes(b'RESULT')
            path.with_name('compute-result.json').write_text(json.dumps(receipt))
            if error is not None:
                raise error
            return BoundedSubprocessResult(returncode, b'', b'')
        with patch.object(compute, 'os', self.fake_os), \
                patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=self.sdk):
            try:
                self.outcome = self.call(guarded)
            except BoundedSubprocessError as caught:
                self.outcome = caught
        return next((self.workspace / '.runtime_runs/sandbox_compute').iterdir())

    def test_finished_call_keeps_its_evidence_but_not_a_copy_of_the_sdk(self):
        scratch = self.scratch_after({'status': 'completed', 'returncode': 0, 'cleanup_confirmed': True})
        self.assertEqual(self.outcome.stdout, b'RESULT')
        self.assertFalse((scratch / 'sdk').exists())
        self.assertEqual(json.loads((scratch / 'sdk-released.json').read_text())['schema_version'], 1)
        for name in ('job.json', 'compute-result.json', 'compute-observation.json', 'controller.stdout.log',
                     'input-relocations.json', 'adapter/stdout.log'):
            self.assertTrue((scratch / name).is_file(), name)
        self.assertTrue((scratch / 'inputs').is_dir())

    def test_failed_command_also_releases_the_sdk_copy(self):
        scratch = self.scratch_after({'status': 'command_failed', 'returncode': 3, 'cleanup_confirmed': True})
        self.assertEqual(self.outcome.returncode, 3)
        self.assertFalse((scratch / 'sdk').exists())

    def test_bounded_failure_with_confirmed_cleanup_releases_the_sdk_copy(self):
        failure = BoundedSubprocessError('BOUNDED_SUBPROCESS_RSS', 'Synthetic memory boundary')
        scratch = self.scratch_after({'status': 'completed', 'returncode': 0, 'cleanup_confirmed': True}, error=failure)
        self.assertIs(self.outcome, failure)
        self.assertFalse((scratch / 'sdk').exists())
        self.assertTrue((scratch / 'compute-observation.json').is_file())

    def test_bounded_failure_without_confirmed_cleanup_keeps_the_sdk_copy(self):
        failure = BoundedSubprocessError('BOUNDED_SUBPROCESS_TIMEOUT', 'Synthetic deadline')
        scratch = self.scratch_after({'status': 'timeout', 'cleanup_confirmed': False}, error=failure)
        self.assertIs(self.outcome, failure)
        self.assertTrue((scratch / 'sdk/PUBLIC_RUNTIME.txt').is_file())

    def test_existing_rss_error_and_memory_report_are_preserved(self):
        self.install()
        failure = BoundedSubprocessError('BOUNDED_SUBPROCESS_RSS', 'Synthetic memory boundary')
        failure.memory_budget = {'peak_rss_bytes': 999}
        runner = Mock(side_effect=failure)
        with patch.object(compute, 'os', self.fake_os), \
                patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=self.sdk), \
                self.assertRaises(BoundedSubprocessError) as caught:
            self.call(runner)
        self.assertIs(caught.exception, failure)
        self.assertEqual(caught.exception.memory_budget, {'peak_rss_bytes': 999})
        self.assertTrue(Path(caught.exception.sandbox_evidence).is_dir())

    def test_template_file_payload_maps_verified_current_template_without_changing_hash(self):
        self.install()
        template = self.project / 'current-template.py'; template.write_text('PUBLIC_TEMPLATE = True\n')
        digest = hashlib.sha256(template.read_bytes()).hexdigest()
        (self.project / 'mode.json').write_text(json.dumps({'mode': 'custom', 'template_file': str(template), 'template_sha256': digest}))
        request = self.output / 'plan.request.json'
        original = {'template': str(template), 'bindings': {str(template): digest}, 'source_sha256': digest, 'mass_kg': 2.5}
        request.write_text(json.dumps(original, indent=2)); original_bytes = request.read_bytes()
        def sdk(_repository, destination, _project):
            self.sdk(_repository, destination, _project)
            selected = destination / 'benchmark_templates/selected/current-template.py'
            selected.parent.mkdir(parents=True); selected.write_bytes(template.read_bytes())
            return selected
        def guarded(command, **_options):
            path = Path(command[-1]); job = json.loads(path.read_text())
            self.assertEqual(job['command'][-2], 'plan')
            executed = json.loads(Path(job['command'][-1]).read_text())
            self.assertIn('/benchmark_templates/selected/current-template.py', executed['template'].replace('\\', '/'))
            self.assertEqual(executed['bindings'], {executed['template']: digest})
            self.assertEqual(executed['source_sha256'], digest)
            self.assertEqual(executed['mass_kg'], 2.5)
            relocations = json.loads(path.with_name('input-relocations.json').read_text())
            self.assertEqual(relocations['files'][0]['source_sha256'], hashlib.sha256(original_bytes).hexdigest())
            directory = Path(job['result_dir']); directory.mkdir()
            path.with_name('compute-result.json').write_text(json.dumps({'status': 'completed', 'returncode': 0, 'cleanup_confirmed': True}))
            return BoundedSubprocessResult(0, b'', b'')
        with patch.object(compute, 'os', self.fake_os), \
                patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker.stage_public_sdk', side_effect=sdk):
            compute.run_compute([sys.executable, '-m', 'simulation_ready_cad_workflow.validation_pipeline.slim_harness.template_tasks', 'plan', str(request)],
                workspace=self.workspace, project=self.project, inputs=[self.design, request], outputs=[self.output],
                timeout_seconds=7, max_rss_bytes=123456, runner=guarded)
        self.assertEqual(request.read_bytes(), original_bytes)


if __name__ == '__main__':
    unittest.main()
