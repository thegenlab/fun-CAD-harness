"""Offline tests for maintained task compilation and no-account launch ordering."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agent_spec import load_agent_spec
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.runtime import (
    DGRAM_SHA256, compile_job, load_runtime_profile)
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.agent_support import (
    collect_outputs, cursor_command, outer_mounts)
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.staging import build_public_archive, STAGE
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_policy import native_overrides
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents import cursor_worker


class AgentLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.guest = '/cadharness-benchmark-sandbox/offline-test-one'
        for name in ('input', 'work', 'extra-ro', 'extra-rw'):
            (self.root / name).mkdir()
            (self.root / name / 'public.txt').write_text(name)
        (self.root / 'prompt.md').write_text('Read declared public files and finish.')
        self.task = {'schema_version': 1, 'client': 'codex', 'prompt_file': 'prompt.md',
            'cwd': self.guest + '/work', 'timeout_seconds': 37,
            'env': {'OMP_NUM_THREADS': '2', 'PUBLIC_CAD_MODE': 'ordinary'},
            'mounts': [{'source': name, 'target': self.guest + '/' + name,
                        'access': 'write' if name in ('work', 'extra-rw') else 'read'}
                       for name in ('input', 'work', 'extra-ro', 'extra-rw')]}
        self.runtime = {'schema_version': 1, 'backend': 'local_wsl', 'distribution': 'CADHarness-Isolation',
            'staging_root': self.guest, 'run_user': 'harness', 'python_executable': '/usr/bin/python3',
            'node_executable': '/usr/bin/node', 'tini_executable': '/sbin/tini-static',
            'srt_entrypoint': '/cadharness-benchmark-sandbox/dgram-20260929-r02/node_modules/@anthropic-ai/sandbox-runtime/dist/cli.js',
            'srt_wrapper_sha256': DGRAM_SHA256, 'runtime_read_paths': ['/usr/bin', '/usr/lib', '/lib', '/bin', '/public-ca'],
            'ssl_cert_file': '/public-ca/ca.crt', 'normal_account_source': str(self.root / 'missing-normal-login.json'),
            'codex_executable': '/usr/local/bin/codex', 'codex_default_model': 'default-model',
            'cursor_public_root': '/cadharness-benchmark-sandbox/local_cursor_compat_20260929_r01',
            'cursor_candidate_root': '/cadharness-benchmark-sandbox/dgram-20260929-r02'}

    def compile(self, client='codex', **changes):
        self.task.update(client=client, **changes)
        source = self.root / 'task.json'
        source.write_text(json.dumps(self.task))
        profile = self.root / 'runtime.json'
        profile.write_text(json.dumps(self.runtime))
        spec = load_agent_spec(source)
        return spec, compile_job(spec, load_runtime_profile(profile, client), self.root / 'run', preflight_only=True)

    def test_extra_ro_rw_reach_outer_and_both_native_policies(self):
        spec, codex = self.compile(model='selected-codex')
        config = codex['config']
        grants = {m['target']: m['access'] for m in outer_mounts(config, readonly=config['runtime_read_paths'])}
        self.assertEqual(grants[self.guest + '/extra-ro'], 'read')
        self.assertEqual(grants[self.guest + '/extra-rw'], 'write')
        native = native_overrides(spec.policy, client_home=config['srt_output'] + '/private-home', runtime_read_paths=config['runtime_read_paths'])
        self.assertIn('"' + self.guest + '/extra-ro"="read"', native[1])
        self.assertIn('"' + self.guest + '/extra-rw"="write"', native[1])
        _, cursor = self.compile('cursor', model='selected-cursor')
        policy = cursor['config']['cursor_native_policies']['run']
        self.assertIn(self.guest + '/extra-ro', policy['additionalReadonlyPaths'])
        self.assertIn(self.guest + '/extra-rw', policy['additionalReadwritePaths'])
        argv = cursor_worker.view(cursor['config'], ['/bin/true'])
        self.assertIn(['--ro-bind', self.guest + '/extra-ro', self.guest + '/extra-ro'], [argv[i:i+3] for i in range(len(argv))])
        self.assertIn(['--bind', self.guest, self.guest], [argv[i:i+3] for i in range(len(argv))])

    def test_model_timeout_and_public_environment_consumed(self):
        _, job = self.compile('cursor', model='selected-cursor')
        config = job['config']
        self.assertEqual(cursor_command(config)[-2:], ['--model', 'selected-cursor'])
        self.assertEqual(config['authoring_timeout_seconds'], 37)
        self.assertEqual(config['outer_timeout_seconds'], 247)
        self.assertEqual(config['task_policy']['env'], self.task['env'])
        self.assertNotIn('normal_account_source', config['runtime'])

    def test_custom_api_stays_in_trusted_codex_profile_and_native_policy(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_policy import exec_command
        self.runtime['model_api'] = {'kind': 'openai_responses', 'base_url': 'https://selected.example.test/v1'}
        spec, job = self.compile(model='selected-api-model')
        c = job['config']
        self.assertEqual(c['model_api'], self.runtime['model_api'])
        command = exec_command(spec.policy, codex_executable=c['runtime']['codex_executable'],
                               client_home=c['srt_output'] + '/private-home', model=c['model'],
                               runtime_read_paths=c['runtime_read_paths'], model_api=c['model_api'])
        self.assertIn('forced_login_method="api"', command)
        self.assertIn('permissions.benchmark.network.enabled=false', command)
        self.assertIn('selected-api-model', command)
        with self.assertRaisesRegex(ValueError, 'not Cursor'):
            self.compile('cursor')

    def test_wrong_account_mode_stops_before_any_custom_api_client_run(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents import codex_entry
        source = self.root / 'synthetic-chatgpt.json'
        original = json.dumps({'auth_mode': 'chatgpt', 'tokens': {'access_token': 'SYNTHETIC_CHATGPT_ONLY_NOT_VALID'}}).encode()
        source.write_bytes(original)
        self.runtime['normal_account_source'] = str(source)
        self.runtime['model_api'] = {'kind': 'openai_responses', 'base_url': 'https://selected.example.test/v1'}
        _, job = self.compile()
        job['preflight_only'] = False
        stage = subprocess.CompletedProcess([], 0, stdout=b'{}', stderr=b'')
        preflight = {'returncode': 0, 'rows': [{'type': 'preflight', 'receipt': {'passed': True}}]}
        with patch.object(codex_entry.subprocess, 'run', return_value=stage), \
             patch.object(codex_entry, '_invoke', return_value=preflight) as invoke:
            with self.assertRaisesRegex(ValueError, 'ChatGPT credentials are rejected'):
                codex_entry._run(job, input_release_event=threading.Event(), cancel_event=threading.Event(),
                                 report=lambda event: None, synthetic=None)
        self.assertEqual([call.args[1] for call in invoke.call_args_list], ['preflight'])
        self.assertEqual(source.read_bytes(), original)

    def test_exact_targets_preserved_in_public_archive(self):
        _, job = self.compile()
        with tarfile.open(fileobj=io.BytesIO(build_public_archive(job)), mode='r:') as archive:
            names = archive.getnames()
            self.assertTrue(all(name + '/public.txt' in names for name in ('input', 'work', 'extra-ro', 'extra-rw')))
            self.assertNotIn('missing-normal-login.json', names)
            self.assertEqual(archive.extractfile('extra-ro/public.txt').read(), b'extra-ro')
        self.assertIn("control=root/'__controller';os.chown(control,1000,1000);control.chmod(0o700)", STAGE)

    def test_short_valid_api_key_is_delivered_and_still_blocks_reflected_export(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents import codex_entry
        source = self.root / 'synthetic-short-api.json'
        original = b'{"auth_mode":"apikey","OPENAI_API_KEY":"tiny-secret"}'
        source.write_bytes(original)
        self.runtime['normal_account_source'] = str(source)
        self.runtime['model_api'] = {'kind': 'openai_responses', 'base_url': 'https://selected.example.test/v1'}
        for reflected in (False, True):
            with self.subTest(reflected=reflected):
                _, job = self.compile()
                job['preflight_only'] = False
                job['run_root'] = str(self.root / ('short-key-' + str(reflected)))
                before = {'returncode': 0, 'rows': [{'type': 'preflight', 'receipt': {'passed': True}}]}
                terminal = {'returncode': 0, 'rows': [{'type': 'terminal', 'receipt': {
                    'passed': True, 'cleanup_confirmed': True, 'temporary_account_removed': True,
                    'shared_input_released': True}}]}
                payload = b'tiny-secret' if reflected else b'PUBLIC_RESULT'
                export = {'files': {'outputs/mount-1/result.txt': base64.b64encode(payload).decode()}, 'skipped': []}
                replies = [subprocess.CompletedProcess([], 0, b'{}', b''),
                           subprocess.CompletedProcess([], 0, json.dumps(export).encode(), b'')]
                with patch.object(codex_entry.subprocess, 'run', side_effect=replies), \
                     patch.object(codex_entry, '_invoke', side_effect=[before, terminal]) as invoke:
                    if reflected:
                        with self.assertRaisesRegex(RuntimeError, 'withheld evidence publication'):
                            codex_entry._run(job, input_release_event=threading.Event(), cancel_event=threading.Event(),
                                             report=lambda event: None, synthetic=None)
                    else:
                        result = codex_entry._run(job, input_release_event=threading.Event(), cancel_event=threading.Event(),
                                                 report=lambda event: None, synthetic=None)
                        self.assertTrue(result['passed'])
                    self.assertEqual(invoke.call_args.kwargs['data'], original)
                self.assertEqual(source.read_bytes(), original)

    def test_reserved_controls_and_unsupported_remapping_rejected(self):
        self.task['mounts'][0]['target'] = self.guest + '/__controller/public'
        with self.assertRaisesRegex(ValueError, 'controller'):
            self.compile()
        self.task['mounts'][0]['target'] = '/unrequested-alias'
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            self.compile()

    def test_task_environment_cannot_control_authenticated_startup(self):
        for name in ('OPENAI_API_KEY', 'CURSOR_API_KEY', 'CODEX_HOME', 'https_proxy', 'NODE_OPTIONS', 'LD_PRELOAD'):
            with self.subTest(name=name):
                self.task['env'] = {name: 'DO_NOT_PRINT_VALUE'}
                with self.assertRaises(ValueError) as error:
                    self.compile()
                self.assertIn(name, str(error.exception))
                self.assertNotIn('DO_NOT_PRINT_VALUE', str(error.exception))

    def test_configured_account_source_is_excluded_without_opening_it(self):
        self.runtime['normal_account_source'] = str(self.root / 'input/missing-login.json')
        with self.assertRaisesRegex(ValueError, 'account source'):
            self.compile()
        self.runtime['normal_account_source'] = str(self.root / 'prompt.md')
        with self.assertRaisesRegex(ValueError, 'prompt'):
            self.compile()

    def test_account_cannot_be_opened_as_task_spec(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import agent
        profile = self.root / 'runtime.json'
        profile.write_text(json.dumps(self.runtime))
        with patch.object(agent, 'load_agent_spec') as loader:
            with self.assertRaisesRegex(ValueError, 'account file'):
                agent.launch_agent(self.runtime['normal_account_source'], profile, self.root / 'run', preflight_only=True)
        loader.assert_not_called()

    def test_runtime_paths_cannot_alias_writable_task_tree(self):
        for name in ('python_executable', 'node_executable', 'tini_executable', 'srt_entrypoint',
                     'codex_executable', 'ssl_cert_file', 'cursor_public_root', 'cursor_candidate_root'):
            with self.subTest(name=name):
                original = self.runtime[name]
                self.runtime[name] = self.guest + '/work/' + name
                with self.assertRaisesRegex(ValueError, 'staging_root'):
                    self.compile()
                self.runtime[name] = original

    def test_launcher_error_requests_cancellation_before_pending_return(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import agent
        self.compile()
        cancel = threading.Event()
        def failing_client(job, *, report, **kwargs):
            report({'type': 'ready', 'pre_model_ready': True})
        def failing_callback(event):
            raise RuntimeError('A caller callback failed')
        with patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.staging.stage_task'), patch.object(agent, '_entry', return_value=failing_client):
            result = agent.launch_agent(self.root / 'task.json', self.root / 'runtime.json', self.root / 'failed-run',
                                        cancel_event=cancel, report=failing_callback)
        self.assertTrue(cancel.is_set())
        self.assertFalse(result['passed'])
        self.assertTrue(result['cleanup_confirmation_pending'])

    def test_preflight_only_does_not_open_missing_account_or_run_model(self):
        for client in ('codex', 'cursor'):
            with self.subTest(client=client):
                _, job = self.compile(client)
                job['run_root'] = str(self.root / ('preflight-' + client))
                Path(job['run_root']).mkdir()
                (Path(job['run_root']) / 'launch-started.json').write_text('{}')
                module = __import__('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.' + client + '_entry', fromlist=['run_agent'])
                before = {'returncode': 0, 'rows': [{'type': 'preflight', 'receipt': {'passed': True, 'runtime': {'cleanup_confirmed': True}}}]}
                with patch.object(module.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, b'{}', b'')) as staged, patch.object(module, '_invoke', return_value=before) as invoked:
                    result = module.run_agent(job, input_release_event=threading.Event(), cancel_event=threading.Event(), report=lambda event: None)
                self.assertTrue(result['passed'])
                self.assertFalse(result['account_accessed'])
                self.assertFalse(result['model_started'])
                self.assertEqual(invoked.call_args.args[1], 'preflight')
                self.assertEqual(invoked.call_count, 1)
                self.assertEqual(staged.call_count, 1)

    def test_staged_preflight_helpers_import_under_real_isolated_python(self):
        source = Path(cursor_worker.__file__).resolve().parent
        fixture = self.root / 'isolated-import'
        fixture.mkdir()
        # Stop exactly after importing the real copied helper, before any native
        # filesystem/identity operations. This fixture contains no account data.
        (fixture / 'agent_support.py').write_text((source / 'agent_support.py').read_text(encoding='utf-8')
            + '\nraise RuntimeError("PUBLIC_STAGED_HELPER_IMPORT_REACHED")\n', encoding='utf-8')
        config = {name: str(fixture / name) for name in ('work', 'input', 'reference', 'client_state')}
        config_path = fixture / 'config.json'
        config_path.write_text(json.dumps(config))
        for name in ('codex_preflight.py', 'cursor_probe.py'):
            with self.subTest(script=name):
                shutil.copyfile(source / name, fixture / name)
                arguments = [sys.executable, '-I', str(fixture / name), str(config_path)]
                if name == 'codex_preflight.py':
                    arguments.append(str(fixture / 'home'))
                result = subprocess.run(arguments, cwd=self.root,
                    env={**os.environ, 'HOME': str(fixture / 'home')}, capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'PUBLIC_STAGED_HELPER_IMPORT_REACHED', result.stderr)
                self.assertNotIn(b'ModuleNotFoundError', result.stderr)

    def test_all_rw_outputs_exported_with_bounds_and_no_overwrite_protocol(self):
        config = {'export_roots': [{'path': str(self.root / 'work'), 'name': 'mount-1'},
                                   {'path': str(self.root / 'extra-rw'), 'name': 'mount-3'}]}
        large = self.root / 'extra-rw/large.bin'
        with large.open('wb') as stream:
            stream.truncate(64 * 1024 * 1024 + 1)
        files, skipped, total = collect_outputs(config)
        self.assertEqual(base64.b64decode(files['outputs/mount-1/public.txt']), b'work')
        self.assertEqual(base64.b64decode(files['outputs/mount-3/public.txt']), b'extra-rw')
        self.assertEqual(skipped, [{'path': 'outputs/mount-3/large.bin', 'reason': 'size_bound'}])
        self.assertEqual(total, 12)

    def test_unconfirmed_cleanup_withholds_export(self):
        for client in ('codex', 'cursor'):
            with self.subTest(client=client):
                _, job = self.compile(client)
                job['preflight_only'] = False
                job['run_root'] = str(self.root / ('pending-' + client))
                Path(job['run_root']).mkdir()
                module = __import__('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.' + client + '_entry', fromlist=['_run'])
                preflight = {'returncode': 0, 'rows': [{'type': 'preflight', 'receipt': {'passed': True, 'runtime': {'cleanup_confirmed': True}}}]}
                failed_stop = {'returncode': 1, 'rows': [{'type': 'terminal', 'receipt': {'passed': False, 'cleanup_confirmed': False}}]}
                with patch.object(module.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, b'{}', b'')) as commands, patch.object(module, '_invoke', side_effect=[preflight, failed_stop]):
                    result = module._run(job, input_release_event=threading.Event(), cancel_event=threading.Event(),
                                         report=lambda event: None, synthetic=b'{"synthetic_placeholder":"NO_ACCOUNT"}')
                self.assertFalse(result['passed'])
                self.assertTrue(result['cleanup_confirmation_pending'])
                self.assertFalse(result['public_evidence_exported'])
                self.assertEqual(commands.call_count, 1)


if __name__ == '__main__':
    unittest.main()
