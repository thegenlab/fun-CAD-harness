"""Offline remote CPU preparation and lifecycle tests; no account or sandbox calls."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu import native_codex as native
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu._native import controller
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import Policy, Mount
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_policy import exec_command
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_api_provider import api_provider_domains


class NativeCpuCodexTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ('input', 'reference'):
            (self.root / name).mkdir()
            (self.root / name / 'public.txt').write_bytes(('PUBLIC_' + name).encode())
        (self.root / 'prompt.txt').write_bytes(b'Use declared folders. Write a result and finish.\n')
        self.runtime = {'schema_version': 1, 'backend': 'cpu_native_codex', 'allocation_id': '367519',
            'node': 'cpu-c13', 'uid': 33347, 'gid': 42320, 'python_executable': '/usr/bin/python3',
            'codex_executable': '/opt/cpu/codex/bin/codex', 'expected_codex_version': '0.155.1',
            'srt_node': '/opt/cpu/node/bin/node', 'srt_entrypoint': '/opt/cpu/srt/dist/cli.js',
            'tini': '/opt/cpu/bin/tini', 'controller_path': ['/usr/bin', '/opt/cpu/bin'],
            'runtime_read_paths': ['/usr/bin', '/usr/lib', '/lib', '/lib64', '/opt/cpu', '/etc/pki/tls/certs'],
            'ssl_cert_file': '/etc/pki/tls/certs/ca-bundle.crt', 'normal_account_source': '/home/cpu/.codex/auth.json'}

    def task(self, name='task', model='gpt-6-astra', seconds=17):
        path = self.root / (name + '.json')
        value = {'schema_version': 1, 'client': 'codex', 'prompt_file': 'prompt.txt',
            'input_directory': 'input', 'reference_directory': 'reference',
            'newremote_run_root': '/home/cpu/runs/' + name, 'model': model, 'timeout_seconds': seconds}
        path.write_text(json.dumps(value))
        return path

    def test_two_public_tasks_preserve_root_model_bound_and_bytes(self):
        for name, model, seconds in (('one', 'gpt-6-astra', 17), ('two', 'gpt-6-sol', 41)):
            prepared = native.prepare_cpu_codex(self.task(name, model, seconds), self.root / ('bundle-' + name), planned_runtime=self.runtime)
            bundle = Path(prepared['bundle'])
            manifest = json.loads((bundle / 'bundle.json').read_text())
            self.assertEqual(manifest['task']['model'], model)
            self.assertEqual(manifest['task']['timeout_seconds'], seconds)
            self.assertEqual(manifest['newremote_run_root'], '/home/cpu/runs/' + name)
            self.assertEqual((bundle / 'input/public.txt').read_bytes(), b'PUBLIC_input')
            self.assertEqual((bundle / 'reference/public.txt').read_bytes(), b'PUBLIC_reference')
            self.assertFalse(manifest['account_read'])
            self.assertFalse(prepared['model_started'])
            config = native._build_config(manifest['task'], self.runtime, manifest['newremote_run_root'],
                                          self.runtime['runtime_read_paths'], {'kind': 'offline-clock-fixture'})
            self.assertEqual(config['authoring_timeout_seconds'], seconds)
            self.assertEqual(config['outer_timeout_seconds'], seconds + 210)
            self.assertEqual([m['access'] for m in config['task_policy']['mounts']], ['read', 'read', 'write'])
            policy = Policy(tuple(Mount(Path(m['source']), m['target'], m['access']) for m in config['task_policy']['mounts']),
                            config['work'], {}, seconds)
            argv = exec_command(policy, codex_executable=self.runtime['codex_executable'],
                client_home=config['srt_output'] + '/private-home', runtime_read_paths=config['runtime_read_paths'], model=config['model'])
            self.assertEqual(argv[argv.index('--model') + 1], model)
            self.assertTrue(any('"' + config['work'] + '"="write"' in value for value in argv))

    def test_existing_output_and_unknown_task_fields_rejected(self):
        path = self.task()
        native.prepare_cpu_codex(path, self.root / 'bundle', planned_runtime=self.runtime)
        with self.assertRaises(ValueError):
            native.prepare_cpu_codex(path, self.root / 'bundle', planned_runtime=self.runtime)
        task = json.loads(path.read_text())
        task['api_key'] = 'SYNTHETIC_FIELD_NOT_A_REAL_KEY'
        path.write_text(json.dumps(task))
        with self.assertRaises(ValueError):
            native.prepare_cpu_codex(path, self.root / 'second-bundle')

    def test_known_account_exclusion_precedes_prompt_read(self):
        path = self.task()
        runtime = {**self.runtime, 'normal_account_source': str(self.root / 'prompt.txt')}
        with self.assertRaisesRegex(ValueError, 'account source'):
            native._task(path, runtime)
        runtime['normal_account_source'] = str(self.root / 'input/normal-login.json')
        with self.assertRaisesRegex(ValueError, 'encompasses'):
            native._task(path, runtime)
        runtime['normal_account_source'] = str(path)
        with patch.object(native, '_json') as read_json:
            with self.assertRaisesRegex(ValueError, 'task specification'):
                native._task(path, runtime)
        read_json.assert_not_called()

    def test_runtime_rejects_unknown_keys_and_account_read_grant(self):
        with self.assertRaises(ValueError):
            native._runtime({**self.runtime, 'api_key': 'SYNTHETIC'})
        with self.assertRaisesRegex(ValueError, 'account source'):
            native._runtime({**self.runtime, 'runtime_read_paths': ['/home/cpu']})
        with self.assertRaises(ValueError):
            native._runtime({**self.runtime, 'expected_codex_version': 'unverified'})

    def test_api_runtime_is_exact_and_task_cannot_select_provider(self):
        provider = {'kind': 'openai_responses', 'base_url': 'https://API.Example.test:9443/v1/'}
        runtime = native._runtime({**self.runtime, 'model_api': provider})
        self.assertEqual(runtime['model_api'], {'kind': 'openai_responses', 'base_url': 'https://api.example.test:9443/v1'})
        for invalid in (
            {'kind': 'openai_responses', 'base_url': 'https://api.example.test/v1', 'api_key': 'SYNTHETIC'},
            {'kind': 'openai_responses', 'base_url': 'https://name:secret@api.example.test/v1'},
            {'kind': 'openai_responses', 'base_url': 'http://api.example.test/v1'},
            {'kind': 'chat_completions', 'base_url': 'https://api.example.test/v1'},
        ):
            with self.subTest(provider=invalid), self.assertRaises(ValueError):
                native._runtime({**self.runtime, 'model_api': invalid})
        spec = self.task()
        data = json.loads(spec.read_text())
        data['model_api'] = provider
        spec.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            native.prepare_cpu_codex(spec, self.root / 'task-selected-provider')

    def test_api_model_ca_and_endpoint_reach_original_command_without_key(self):
        runtime = native._runtime({**self.runtime, 'model_api': {'kind': 'openai_responses', 'base_url': 'https://fixture.example.test:9443/v1'}})
        prepared = native.prepare_cpu_codex(self.task('api-task', 'fixture-model', 29), self.root / 'api-bundle', planned_runtime=runtime)
        bundle = Path(prepared['bundle'])
        task = json.loads((bundle / 'task.json').read_text())
        config = native._build_config(task, runtime, task['newremote_run_root'], runtime['runtime_read_paths'], {})
        policy = Policy(tuple(Mount(Path(m['source']), m['target'], m['access']) for m in config['task_policy']['mounts']), config['work'], {}, 29)
        command = exec_command(policy, codex_executable=runtime['codex_executable'], client_home=config['srt_output'] + '/private-home',
            runtime_read_paths=config['runtime_read_paths'], model=config['model'], model_api=config['model_api'])
        self.assertEqual(command[0], runtime['codex_executable'])
        self.assertEqual(command[command.index('--model') + 1], 'fixture-model')
        self.assertIn('forced_login_method="api"', command)
        self.assertIn('cli_auth_credentials_store="file"', command)
        self.assertTrue(any('base_url="https://fixture.example.test:9443/v1"' in part and 'wire_api="responses"' in part for part in command))
        self.assertEqual(config['allowed_domains'], ['fixture.example.test'])
        self.assertEqual(api_provider_domains(config['model_api']), config['allowed_domains'])
        self.assertEqual(config['ssl_cert_file'], runtime['ssl_cert_file'])
        self.assertIn('/etc/pki/tls/certs', config['runtime_read_paths'])
        self.assertEqual(config['runtime']['expected_codex_version'], '0.155.1')
        manifest_text = (bundle / 'bundle.json').read_text()
        self.assertNotIn('model_api', manifest_text)
        self.assertNotIn('OPENAI_API_KEY', manifest_text)
        self.assertNotIn('normal_account_source', json.dumps(config))

    def test_api_file_rejects_chatgpt_and_mixed_before_online_worker(self):
        invalid = ({'tokens': {'access_token': 'SYNTHETIC_CHATGPT_TOKEN'}},
                   {'auth_mode': 'apikey', 'OPENAI_API_KEY': 'SYNTHETIC_API_KEY', 'tokens': {}},
                   {'OPENAI_API_KEY': 'SYNTHETIC_API_KEY'},
                   {'auth_mode': 'chatgpt', 'OPENAI_API_KEY': 'SYNTHETIC_API_KEY'})
        for index, document in enumerate(invalid):
            run = self.root / ('invalid-api-' + str(index))
            run.mkdir()
            supplied = self.root / ('synthetic-file-' + str(index) + '.json')
            supplied.write_text(json.dumps(document))
            runtime = {**self.runtime, 'normal_account_source': str(supplied), 'model_api': {'kind': 'openai_responses', 'base_url': 'https://fixture.example.test/v1'}}
            config = {'pair_root': str(run), 'controller_timeout_seconds': 329}
            preflight = {'rows': [{'type': 'preflight', 'receipt': {'passed': True}}], 'cleanup_confirmed': True, 'cleanup_confirmation_pending': False}
            with self.subTest(document=index), patch.object(native, '_runtime', return_value=runtime), patch.object(native, '_require_allocation'), \
                 patch.object(native, '_stage', return_value=config), patch.object(native, 'invoke', return_value=preflight) as invoke, patch.object(native, '_expiry') as expiry:
                result = native.run_prepared(self.root, runtime)
            self.assertFalse(result['passed'])
            self.assertFalse(result['model_started'])
            self.assertEqual(result['error_type'], 'ValueError')
            self.assertEqual(invoke.call_count, 1)
            self.assertEqual(invoke.call_args.args[1], 'preflight')
            expiry.assert_not_called()

    def test_api_key_validation_does_not_transform_or_return_key(self):
        key = 'short-fake-key'
        raw = ('{ "OPENAI_API_KEY" : "' + key + '", "auth_mode" : "apikey" }\n').encode()
        runtime = {**self.runtime, 'model_api': {'kind': 'openai_responses', 'base_url': 'https://fixture.example.test/v1'}}
        with patch.object(native, '_expiry') as expiry:
            metadata, values = native._validate_authentication(raw, runtime, 329)
        expiry.assert_not_called()
        self.assertEqual(metadata['auth_mode'], 'apikey')
        self.assertFalse(metadata['credential_value_returned'])
        self.assertNotIn(key, json.dumps(metadata))
        self.assertEqual(values, [key.encode()])
        self.assertTrue(raw.endswith(b'}\n'))

    def test_private_worker_validates_before_releasing_exact_route(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu._native.worker import run_domains
        config = {'model_api': {'kind': 'openai_responses', 'base_url': 'https://fixture.example.test:9443/v1'}, 'validation_only': False}
        with self.assertRaises(ValueError):
            run_domains(config, b'{"tokens":{"access_token":"SYNTHETIC_CHATGPT"}}')
        self.assertEqual(run_domains(config, b'{"auth_mode":"apikey","OPENAI_API_KEY":"SYNTHETIC_ONLY"}'), ['fixture.example.test'])
        self.assertEqual(run_domains({'validation_only': False}, b'UNCHANGED_NORMAL_DOCUMENT'), ['chatgpt.com', 'api.openai.com', 'auth.openai.com'])
        # The owner's endpoint is declared to the proxy, so its requests are inspected like the built-in service's.
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu._native.worker import run_endpoints
        declared = run_endpoints(config)
        self.assertEqual([row['kind'] for row in declared], ['openai_responses'])
        self.assertEqual([row['host'] for row in declared], run_domains(config, b'{"auth_mode":"apikey","OPENAI_API_KEY":"SYNTHETIC_ONLY"}'))
        self.assertEqual(run_endpoints({'validation_only': False}), [])
        self.assertEqual(run_endpoints({**config, 'validation_only': True}), [])

    def test_api_only_handoff_keeps_original_bytes(self):
        run = self.root / 'api-handoff'
        run.mkdir()
        raw = b'{ "auth_mode":"apikey", "OPENAI_API_KEY":"SYNTHETIC_KEY_FOR_OFFLINE_TEST" }\n'
        supplied = self.root / 'supplied-synthetic-api.json'
        supplied.write_bytes(raw)
        runtime = {**self.runtime, 'normal_account_source': str(supplied), 'model_api': {'kind': 'openai_responses', 'base_url': 'https://fixture.example.test/v1'}}
        config = {'pair_root': str(run), 'controller_timeout_seconds': 329}
        preflight = {'rows': [{'type': 'preflight', 'receipt': {'passed': True}}], 'cleanup_confirmed': True, 'cleanup_confirmation_pending': False}
        terminal = {'passed': True, 'cleanup_confirmed': True, 'temporary_account_removed': True, 'turn_completed': True, 'shared_input_released': True}
        finished = {'rows': [{'type': 'terminal', 'receipt': terminal}], 'cleanup_confirmed': True,
                    'returncode': 0, 'owned_worker_stopped': True, 'io_threads_stopped': True, 'observation_error': None}
        with patch.object(native, '_runtime', return_value=runtime), patch.object(native, '_require_allocation'), \
             patch.object(native, '_stage', return_value=config), patch.object(native, 'invoke', side_effect=[preflight, finished]) as invoke, \
             patch.object(native, '_publish', return_value=[]):
            result = native.run_prepared(self.root, runtime)
        self.assertTrue(result['passed'])
        self.assertEqual(invoke.call_args_list[1].args[2], raw)
        self.assertEqual(supplied.read_bytes(), raw)
        self.assertNotIn('SYNTHETIC_KEY_FOR_OFFLINE_TEST', json.dumps(result))

    def test_account_mode_still_calls_original_expiry_and_domains(self):
        runtime = native._runtime(self.runtime)
        self.assertNotIn('model_api', runtime)
        self.assertEqual(api_provider_domains(runtime.get('model_api')), ['chatgpt.com', 'api.openai.com', 'auth.openai.com'])
        with patch.object(native, '_expiry', return_value={'tokens': {'access_token': 'SYNTHETIC_ORIGINAL_ACCOUNT_TOKEN'}}) as expiry:
            metadata, _ = native._validate_authentication(b'SYNTHETIC_UNCHANGED_BYTES', runtime, 329)
        expiry.assert_called_once_with(b'SYNTHETIC_UNCHANGED_BYTES', runtime, 329)
        self.assertFalse(metadata['api_route_selected'])

    def test_api_noaccount_preflight_does_not_open_key_file(self):
        run = self.root / 'api-public-preflight'
        run.mkdir()
        runtime = {**self.runtime, 'model_api': {'kind': 'openai_responses', 'base_url': 'https://fixture.example.test/v1'}}
        preflight = {'rows': [{'type': 'preflight', 'receipt': {'passed': True}}], 'cleanup_confirmed': True, 'cleanup_confirmation_pending': False}
        with patch.object(native, '_require_allocation'), patch.object(native, '_stage', return_value={'pair_root': str(run)}), \
             patch.object(native, 'invoke', return_value=preflight) as invoke, patch.object(native, '_validate_authentication') as auth:
            result = native.run_prepared(self.root, runtime, preflight_only=True)
        auth.assert_not_called()
        self.assertTrue(result['passed'])
        self.assertFalse(result['account_read'])
        self.assertEqual(invoke.call_count, 1)

    def test_public_source_filesystem_root_rejected_before_copy(self):
        path = self.task()
        task = json.loads(path.read_text())
        task['reference_directory'] = str(Path(self.root.anchor))
        path.write_text(json.dumps(task))
        with patch.object(native, '_copy_public') as copier:
            with self.assertRaisesRegex(ValueError, 'filesystem root'):
                native.prepare_cpu_codex(path, self.root / 'root-copy')
        copier.assert_not_called()

    def test_canonical_runtime_and_run_root_aliases_fail_before_use(self):
        # Pure POSIX resolution fixture models ordinary RHEL aliases on Windows.
        # The production helper receives Path.resolve results on the CPU host.
        aliases = {'/opt/cpu': '/home/cpu', '/home/cpu/alias-run': '/usr/bin/new-run'}
        resolve = lambda value: aliases.get(value, value)
        with self.assertRaisesRegex(ValueError, 'account source'):
            native._canonical_boundaries('/home/cpu/runs/new', self.runtime, resolve)
        aliases.pop('/opt/cpu')
        with self.assertRaisesRegex(ValueError, 'protected|operating-system'):
            native._canonical_boundaries('/home/cpu/alias-run', self.runtime, resolve)
        aliases.update({'/bin': '/usr/bin', '/lib64': '/usr/lib64'})
        root, paths = native._canonical_boundaries('/home/cpu/runs/new', self.runtime, resolve)
        self.assertEqual(root, '/home/cpu/runs/new')
        self.assertIn('/usr/lib64', paths)

    def test_pre_cancel_starts_no_worker_and_reads_no_account(self):
        cancelled = threading.Event()
        cancelled.set()
        with patch.object(native, '_require_allocation'), patch.object(native, '_stage') as stage:
            receipt = native.run_prepared(self.root / 'missing-bundle', self.runtime, cancelled)
        stage.assert_not_called()
        self.assertEqual(receipt['status'], 'cancelled_before_staging')
        self.assertFalse(receipt['account_read'])
        with patch.object(controller.subprocess, 'Popen') as spawn:
            result = controller.invoke({}, 'run', cancel_event=cancelled)
        spawn.assert_not_called()
        self.assertTrue(result['cleanup_confirmed'])

    def test_noaccount_preflight_never_loads_expiry_or_model(self):
        run = self.root / 'fake-preflight-run'
        run.mkdir()
        config = {'pair_root': str(run)}
        preflight = {'rows': [{'type': 'preflight', 'receipt': {'passed': True}}],
                     'cleanup_confirmed': True, 'cleanup_confirmation_pending': False}
        with patch.object(native, '_require_allocation'), patch.object(native, '_stage', return_value=config), \
             patch.object(native, 'invoke', return_value=preflight) as invoke, patch.object(native, '_expiry') as expiry:
            result = native.run_prepared(self.root, self.runtime, preflight_only=True)
        self.assertTrue(result['passed'])
        self.assertEqual(invoke.call_args.args[1], 'preflight')
        self.assertEqual(invoke.call_count, 1)
        expiry.assert_not_called()
        self.assertFalse(result['account_read'])
        self.assertFalse(result['model_started'])

    def test_failed_preflight_cleanup_never_opens_normal_login(self):
        run = self.root / 'fake-pending-run'
        run.mkdir()
        preflight = {'rows': [{'type': 'preflight', 'receipt': {'passed': False}}],
                     'cleanup_confirmed': False, 'cleanup_confirmation_pending': True}
        with patch.object(native, '_require_allocation'), patch.object(native, '_stage', return_value={'pair_root': str(run)}), \
             patch.object(native, 'invoke', return_value=preflight), patch.object(native, '_expiry') as expiry:
            result = native.run_prepared(self.root, self.runtime)
        expiry.assert_not_called()
        self.assertFalse(result['passed'])
        self.assertFalse(result['account_read'])
        self.assertTrue(result['cleanup_confirmation_pending'])

    def test_unknown_actual_cleanup_preserves_private_copy_and_withholds_export(self):
        run = self.root / 'synthetic-unknown-stop'
        private = run / 'srt/private-home/.codex/auth.json'
        private.parent.mkdir(parents=True)
        private.write_bytes(b'SYNTHETIC_DISPOSABLE_DOCUMENT')
        source = self.root / 'synthetic-source.json'
        source.write_bytes(b'{"synthetic_only":true}')
        runtime = {**self.runtime, 'normal_account_source': str(source)}
        config = {'pair_root': str(run), 'controller_timeout_seconds': 317}
        preflight = {'rows': [{'type': 'preflight', 'receipt': {'passed': True}}],
                     'cleanup_confirmed': True, 'cleanup_confirmation_pending': False}
        stopped_unknown = {'rows': [{'type': 'terminal', 'receipt': {'passed': False,
            'cleanup_confirmed': False, 'temporary_account_removed': False}}], 'returncode': None,
            'cleanup_confirmed': False, 'owned_worker_stopped': False, 'io_threads_stopped': False}
        with patch.object(native, '_runtime', return_value=runtime), patch.object(native, '_require_allocation'), \
             patch.object(native, '_stage', return_value=config), patch.object(native, '_expiry', return_value={'synthetic_only': True}), \
             patch.object(native, 'invoke', side_effect=[preflight, stopped_unknown]), patch.object(native, '_publish') as publish:
            result = native.run_prepared(self.root, runtime)
        publish.assert_not_called()
        self.assertFalse(result['passed'])
        self.assertFalse(result['public_export_released'])
        self.assertTrue(result['cleanup_confirmation_pending'])
        self.assertTrue(private.is_file())
        self.assertEqual(source.read_bytes(), b'{"synthetic_only":true}')

    def test_existing_proxy_is_explicit_and_loopback_only(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu._native.runtime_support import parent_proxy_environment
        with patch.dict('os.environ', {'CLUSTER_NET_ACTIVE': '1', 'HTTPS_PROXY': 'http://127.0.0.1:9999'}, clear=True):
            self.assertEqual(parent_proxy_environment(), {'HTTPS_PROXY': 'http://127.0.0.1:9999'})
        with patch.dict('os.environ', {'CLUSTER_NET_ACTIVE': '1', 'HTTPS_PROXY': 'http://other.example:9999'}, clear=True):
            with self.assertRaises(RuntimeError):
                parent_proxy_environment()

    def test_a_local_profile_is_for_an_ordinary_machine_outside_slurm(self):
        import os
        import platform
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu._native.runtime_support import parent_proxy_environment
        runtime = {**self.runtime, 'allocation_id': 'local', 'node': platform.node().split('.')[0],
                   'uid': os.getuid(), 'gid': os.getgid()}
        native._runtime(runtime)
        outside = {key: value for key, value in os.environ.items()
                   if key not in ('SLURM_JOB_ID', 'HTTP_PROXY', 'HTTPS_PROXY', 'CLUSTER_NET_ACTIVE')}
        with patch.dict('os.environ', outside, clear=True):
            native._require_allocation(runtime)             # no proxy and no cluster-net route is needed
            self.assertEqual(native._clock(runtime)['environment'], 'local')
            with self.assertRaises(RuntimeError):
                native._require_allocation({**runtime, 'allocation_id': '367519'})
        with patch.dict('os.environ', {**outside, 'SLURM_JOB_ID': '367519'}, clear=True):
            with self.assertRaises(RuntimeError):
                native._require_allocation(runtime)
        with patch.dict('os.environ', {'HTTPS_PROXY': 'http://proxy.example:3128'}, clear=True):
            self.assertEqual(parent_proxy_environment(local=True), {'HTTPS_PROXY': 'http://proxy.example:3128'})
            with self.assertRaises(RuntimeError):
                parent_proxy_environment()                   # an allocation still needs its loopback route

    def test_the_account_id_may_stay_in_the_private_session_state_but_no_token_and_nothing_in_exports(self):
        login = json.dumps({'auth_mode': 'chatgpt', 'last_refresh': '2026-11-23T11:10:59Z', 'tokens': {
            'id_token': 'I' * 40, 'access_token': 'A' * 40, 'refresh_token': 'R' * 40,
            'account_id': 'c91e8ba2-0000-4000-8000-00000000abcd', 'login_owner_id': 'user-0123456789abcdef'}}).encode()
        identifiers = native._account_identifiers(login)
        self.assertEqual(identifiers, [b'c91e8ba2-0000-4000-8000-00000000abcd', b'user-0123456789abcdef'])
        self.assertEqual(native._account_identifiers(b'{"auth_mode": "apikey", "OPENAI_API_KEY": "sk-x"}'), [])
        self.assertEqual(native._account_identifiers(b'not json'), [])
        secrets = native._values(json.loads(login))
        for value in identifiers:
            self.assertIn(value, secrets)                      # still scanned for in work files and evidence
        kept = [value for value in secrets if value not in identifiers]
        self.assertEqual(sorted(kept), sorted([b'I' * 40, b'A' * 40, b'R' * 40, b'2026-11-23T11:10:59Z']))

    def test_a_harness_turns_prompt_may_be_as_long_as_any_formal_clients(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_limits import PROMPT_BYTES
        (self.root / 'prompt.txt').write_bytes(b'F' * 438158)        # a real revision prompt with its feedback
        with self.assertRaisesRegex(ValueError, '65536 bytes'):
            native.prepare_cpu_codex(self.task('short'), self.root / 'bundle-smoke', planned_runtime=self.runtime)
        prepared = native.prepare_cpu_codex(self.task('long'), self.root / 'bundle-formal',
                                            planned_runtime=self.runtime, formal=True)
        self.assertEqual((self.root / 'bundle-formal/PROMPT.txt').stat().st_size, 438158)
        self.assertTrue(prepared['prepared'])
        (self.root / 'prompt.txt').write_bytes(b'F' * (PROMPT_BYTES + 1))
        with self.assertRaisesRegex(ValueError, str(PROMPT_BYTES)):
            native.prepare_cpu_codex(self.task('huge'), self.root / 'bundle-huge', planned_runtime=self.runtime, formal=True)

    def test_the_supported_codex_releases_are_a_range_not_one_pin(self):
        for version in ('0.155.1', '0.158.0', '0.166.0', '0.172.0'):
            native._runtime({**self.runtime, 'expected_codex_version': version})
        for version in ('0.154.0', '0.173.0', '1.0.0', '0.172', 'latest', 172):
            with self.assertRaisesRegex(ValueError, 'releases 0.155.1 to 0.172.0'):
                native._runtime({**self.runtime, 'expected_codex_version': version})

    def test_executable_support_uses_generic_policy_and_consumes_bound(self):
        worker = (native.SUPPORT / 'worker.py').read_text(encoding='utf-8')
        inner = (native.SUPPORT / 'inner.py').read_text(encoding='utf-8')
        preflight = (native.SUPPORT / 'preflight.py').read_text(encoding='utf-8')
        self.assertIn("timeout_seconds=config['outer_timeout_seconds']", worker)
        self.assertIn("timeout=config['authoring_timeout_seconds']", inner)
        self.assertIn("model=config['model']", inner)
        self.assertIn("config['runtime']['expected_codex_version']", preflight)
        self.assertNotIn('PEER_ACCESS', preflight)
        self.assertNotIn('own_prior', preflight)
        for source in (worker, inner, preflight):
            self.assertNotIn('sandbox_pair_smoke_', source)
            compile(source, '<public-maintained-source>', 'exec')

    def test_safe_export_uses_own_regular_files_and_refuses_existing(self):
        run = self.root / 'export-case'
        work = run / 'work'
        work.mkdir(parents=True)
        (work / 'model.py').write_bytes(b'PUBLIC_MODEL = 1\n')
        (work / 'auth.json').write_bytes(b'NAME_EXCLUDED')
        config = {'pair_root': str(run), 'work': str(work), 'srt_output': str(run / 'srt')}
        files = native._publish(config, [])
        self.assertEqual([r['path'] for r in files], ['work/model.py'])
        self.assertEqual((run / 'public/work/model.py').read_bytes(), (work / 'model.py').read_bytes())
        with self.assertRaises(FileExistsError):
            native._publish(config, [])


if __name__ == '__main__':
    unittest.main()
