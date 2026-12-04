import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from ..benchmark_sandbox import formal_state, formal_transport


SESSION = '26efac93-97a6-42e2-8600-f7e8ceec0d47'
OTHER = '126626a2-cd94-4190-83a8-b861ecf5e121'


class FormalTransportTests(unittest.TestCase):
    def test_native_codex_auth_failure_remains_external_action_not_response_retry(self):
        message = ('Your access token could not be refreshed because your refresh token was revoked. '
                   'Please log out and sign in again.')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root / 'output'; output.mkdir()
            session = root / 'session'; session.mkdir()
            (session / 'session.json').write_text(json.dumps({'client': 'codex', 'session_id': SESSION}))
            rollout = session / 'codex/sessions/own.jsonl'; rollout.parent.mkdir(parents=True)
            rollout.write_text('\n'.join(json.dumps(row) for row in [
                {'type': 'session_meta', 'payload': {'id': SESSION}},
                {'type': 'event_msg', 'payload': {'type': 'task_started', 'turn_id': 'failed-turn'}},
                {'type': 'turn_context', 'payload': {'turn_id': 'failed-turn', 'model': 'gpt-6-astra', 'effort': 'medium'}},
            ]) + '\n')
            events = root / 'native.jsonl'
            events.write_text('\n'.join(json.dumps(row) for row in [
                {'type': 'thread.started', 'thread_id': SESSION},
                {'type': 'turn.started'},
                {'type': 'error', 'message': message},
                {'type': 'turn.failed', 'error': {'message': message}},
            ]) + '\n')
            request = {'client': 'codex', 'role': 'reviewer', 'model': 'gpt-6-astra',
                       'runtime_profile': {'backend': 'cpu_native_codex'}}
            backend = {'receipt': {'cleanup_confirmed': True, 'passed': False}, 'events': events,
                       'work': root / 'missing-work', 'session': session}
            with mock.patch.object(formal_transport, '_native_cpu', return_value=backend):
                result = formal_transport.run_turn(request, output, threading.Event())
            self.assertEqual(result['status'], 'provider_error')
            self.assertEqual(result['provider_error']['kind'], 'auth')
            self.assertEqual(result['provider_error']['message'], message)
            self.assertTrue(result['provider_error']['needs_external_action'])
            self.assertFalse(result['artifacts_released'])
            self.assertTrue(result['cleanup_confirmed'])

    def test_native_codex_failure_before_success_is_not_a_terminal_provider_error(self):
        events = [{'type': 'error', 'message': 'stream disconnected'},
                  {'type': 'turn.failed', 'error': {'message': 'stream disconnected'}},
                  {'type': 'turn.started'}, {'type': 'turn.completed'}]
        self.assertIsNone(formal_transport._codex_provider_error(events))
        failed = [{'type': 'turn.failed', 'error': {'message': 'Service temporarily unavailable'}}]
        self.assertEqual(formal_transport._codex_provider_error(failed), {
            'kind': 'provider', 'message': 'Service temporarily unavailable'})

    def test_effective_reasoning_is_normalized_once_by_role(self):
        author = formal_transport.normalize_request({'client': 'codex', 'role': 'author', 'readonly': True})
        reviewer = formal_transport.normalize_request({'client': 'codex', 'role': 'reviewer', 'readonly': False})
        explicit = formal_transport.normalize_request({'client': 'codex', 'role': 'reviewer', 'reasoning_effort': 'xhigh'})
        cursor = formal_transport.normalize_request({'client': 'cursor', 'reasoning_effort': 'high'})
        self.assertEqual(author['reasoning_effort'], 'high')
        self.assertEqual(reviewer['reasoning_effort'], 'medium')
        self.assertEqual(explicit['reasoning_effort'], 'xhigh')
        self.assertIsNone(cursor['reasoning_effort'])

    def test_cursor_display_name_resolves_only_through_recorded_catalogue(self):
        request = formal_transport.normalize_request({'client': 'cursor', 'model': 'cursor-grok-4.6-xhigh-fast'})
        events = [{'type': 'system', 'subtype': 'init', 'session_id': SESSION, 'model': 'Grok 4.6 Extra High Fast'}]
        observed = formal_transport.observed_model_binding(request, None, events)
        self.assertTrue(observed['verified'])
        self.assertEqual(observed['resolved_model_id'], request['model'])
        self.assertIsNone(observed['reasoning_effort'])
        self.assertIsNone(formal_transport.model_binding_error(request, observed))
        events[0]['model'] = 'Grok 4.6 Medium Fast'
        observed = formal_transport.observed_model_binding(request, None, events)
        self.assertEqual(formal_transport.model_binding_error(request, observed)['code'], 'FORMAL_MODEL_BINDING_MISMATCH')
        events[0]['model'] = 'Unrecorded selection label'
        observed = formal_transport.observed_model_binding(request, None, events)
        self.assertFalse(observed['verified'])
        self.assertEqual(formal_transport.model_binding_error(request, observed)['code'], 'FORMAL_MODEL_EVIDENCE_UNAVAILABLE')

    def test_a_model_released_after_the_recorded_catalogue_resolves_through_the_installations_list(self):
        from ..benchmark_sandbox import cursor_cpu
        listed = cursor_cpu.parse_model_list(
            'Available models\n\nauto - Auto (default)\ngemini-4-neon-high - Gemini 4 Neon  High\n'
            'gemini-4-neon-low - Gemini 4 Neon  Low\n\nTip: use --model <id> (or /model <id> in interactive mode).\n')
        self.assertEqual(listed['gemini-4-neon-high'], {'display_name': 'Gemini 4 Neon  High'})
        self.assertEqual(listed['auto'], {'display_name': 'Auto'})   # the default's marker is not its label
        self.assertEqual(sorted(listed), ['auto', 'gemini-4-neon-high', 'gemini-4-neon-low'])
        request = formal_transport.normalize_request({'client': 'cursor', 'model': 'gemini-4-neon-high'})
        # What the CLI reports in a turn: the list's label with the context size it runs at.
        events = [{'type': 'system', 'subtype': 'init', 'session_id': SESSION, 'model': 'Gemini 4 Neon 300K High'}]
        self.assertFalse(formal_transport.observed_model_binding(request, None, events)['verified'])
        with tempfile.TemporaryDirectory() as temporary:
            installed = Path(temporary) / 'models.json'
            installed.write_text(json.dumps({'source': 'cursor-agent models of CLI X', 'models': listed}))
            observed = formal_transport.observed_model_binding(request, None, events, cursor_models=installed)
            self.assertTrue(observed['verified'])
            self.assertEqual((observed['resolved_model_id'], observed['requested_model_match']), ('gemini-4-neon-high', True))
            self.assertIn('context_size_not_compared', observed['reason'])
            self.assertIn('cursor-agent models of CLI X', observed['catalogue_source'])
            self.assertIsNone(formal_transport.model_binding_error(request, observed))
            # Two models that differ only in their context size cannot be told apart: neither is claimed.
            installed.write_text(json.dumps({'source': 'x', 'models': {
                **listed, 'gemini-4-neon-1m-high': {'display_name': 'Gemini 4 Neon 1M High'}}}))
            observed = formal_transport.observed_model_binding(request, None, events, cursor_models=installed)
            self.assertFalse(observed['verified'])
            # The default model still resolves once the list is installed.
            auto = formal_transport.normalize_request({'client': 'cursor', 'model': 'auto'})
            observed = formal_transport.observed_model_binding(
                auto, None, [{**events[0], 'model': 'Auto'}], cursor_models=installed)
            self.assertEqual((observed['verified'], observed['resolved_model_id']), (True, 'auto'))
            # A machine-local file may add a model the recorded catalogue and the list lack.
            local = Path(temporary) / 'cursor_model_catalogue.local.json'
            local.write_text(json.dumps({'runtime_labels': {'muse-wonder-1.0-high': ['Muse Wonder 1.0 High']}}))
            events[0]['model'] = 'Muse Wonder 1.0 High'
            with mock.patch.object(formal_transport, 'LOCAL_CURSOR_CATALOGUE', local):
                observed = formal_transport.observed_model_binding(
                    formal_transport.normalize_request({'client': 'cursor', 'model': 'muse-wonder-1.0-high'}), None, events)
            self.assertEqual((observed['verified'], observed['resolved_model_id']), (True, 'muse-wonder-1.0-high'))

    def test_verified_wrong_codex_effort_withholds_success_and_artifact_release(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root / 'output'; output.mkdir()
            native = root / 'native'; native.mkdir()
            session = root / 'session'; session.mkdir()
            (session / 'session.json').write_text(json.dumps({'client': 'codex', 'session_id': SESSION}))
            rollout = session / 'codex/sessions/own.jsonl'; rollout.parent.mkdir(parents=True)
            rollout.write_text('\n'.join(json.dumps(row) for row in [
                {'type': 'session_meta', 'payload': {'id': SESSION}},
                {'type': 'event_msg', 'payload': {'type': 'task_started', 'turn_id': 'current-turn'}},
                {'type': 'turn_context', 'payload': {'turn_id': 'current-turn', 'model': 'gpt-6-astra', 'effort': 'medium'}}]) + '\n')
            events = root / 'events.jsonl'
            events.write_text('\n'.join(json.dumps(row) for row in [
                {'type': 'thread.started', 'thread_id': SESSION},
                {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{"status":"draft_complete"}'}},
                {'type': 'turn.completed'}]) + '\n')
            (native / 'model.py').write_text('private_failed_revision = True\n')
            schema = root / 'schema.json'; schema.write_text('{"type":"object"}')
            backend = {'receipt': {'cleanup_confirmed': True, 'passed': True, 'work_export_complete': True},
                'events': events, 'work': native, 'session': session, 'response': root / 'absent-response'}
            request = {'client': 'codex', 'role': 'author', 'model': 'gpt-6-astra',
                'runtime_profile': {'backend': 'local_wsl'}, 'response_schema_file': str(schema)}
            with mock.patch.object(formal_transport, '_local', return_value=backend) as launch:
                result = formal_transport.run_turn(request, output, threading.Event())
            self.assertEqual(launch.call_args.args[0]['reasoning_effort'], 'high')
            self.assertEqual(result['status'], 'configuration_error')
            self.assertFalse(result['passed'])
            self.assertFalse(result['artifacts_released'])
            self.assertTrue(result['observed_model_binding']['verified'])
            self.assertTrue((output / 'exported-work/model.py').is_file())
            self.assertFalse((output / 'response.json').exists())

    def test_unverified_model_metadata_is_configuration_error_not_formal_success(self):
        request = formal_transport.normalize_request({'client': 'codex', 'role': 'author', 'model': 'gpt-6-astra'})
        error = formal_transport.model_binding_error(request, {'verified': False, 'model': None, 'reasoning_effort': None})
        self.assertEqual(error['code'], 'FORMAL_MODEL_EVIDENCE_UNAVAILABLE')
        self.assertIn('did not provide verified', error['message'])
        self.assertNotIn('differs', error['message'])

    def test_cursor_uses_native_last_message_not_concatenated_progress(self):
        events = [
            {'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': 'I will inspect the source.'}]}},
            {'type': 'assistant', 'message': {'content': [{'type': 'text', 'text': '{"status":"draft_complete"}'}]}},
            {'type': 'result', 'subtype': 'success', 'is_error': False,
             'result': 'I will inspect the source.{"status":"draft_complete"}'}]
        self.assertEqual(formal_transport._terminal_response('cursor', events), '{"status":"draft_complete"}')
        self.assertIsNone(formal_transport._terminal_response('cursor', events[:-1]))

    def test_codex_resume_retains_controls_and_uses_persisted_native_session(self):
        original = ['/opt/codex', 'exec', '--ignore-user-config', '--ephemeral', '--json',
                    '-C', '/work', '-c', 'approval_policy="never"', '-']
        args = formal_state.codex_arguments(original, {'session_id': SESSION,
            'response_schema': '/reference/response.json', 'response_file': '/private/final.json'})
        self.assertNotIn('--ephemeral', args)
        self.assertIn('approval_policy="never"', args)
        self.assertEqual(args[-3:], ['resume', SESSION, '-'])
        self.assertEqual(formal_state.codex_arguments(original, None), original)

    def test_codex_handoff_excludes_other_history_and_auth(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            home = root / 'home'
            sessions = home / '.codex/sessions/2026/10/01'
            sessions.mkdir(parents=True)
            raw = (json.dumps({'type': 'session_meta', 'payload': {'id': SESSION}}) + '\n' +
                   json.dumps({'type': 'event_msg', 'payload': {'message': 'native history'}}) + '\n').encode()
            (sessions / 'own.jsonl').write_bytes(raw)
            (sessions / 'other.jsonl').write_text(json.dumps({'type': 'session_meta', 'payload': {'id': OTHER}}))
            (home / '.codex/auth.json').write_text('PRIVATE_ACCOUNT_MUST_NOT_EXPORT')
            events = root / 'events.jsonl'
            events.write_text(json.dumps({'event': {'type': 'thread.started', 'thread_id': SESSION}}) + '\n')
            files = formal_state.capture_session('codex', {}, home, '/work', events)
            self.assertEqual(files, {})
            files = formal_state.capture_session('codex', {'session_id': None}, home, '/work', events)
            self.assertEqual(set(files), {'session.json', 'codex/sessions/2026/10/01/own.jsonl'})
            seed = root / 'seed'
            for name, data in files.items():
                path = seed / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            new_home = root / 'next-home'
            formal_state.restore_session('codex', {'session_id': SESSION, 'session_seed': str(seed)}, new_home, '/fresh-work')
            self.assertEqual((new_home / '.codex/sessions/2026/10/01/own.jsonl').read_bytes(), raw)
            self.assertFalse((new_home / '.codex/auth.json').exists())
            with self.assertRaises(ValueError):
                formal_state.load_seed(seed, 'codex', OTHER)

    def test_cursor_keeps_only_selected_native_database(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / 'work'
            work.mkdir()
            config = root / 'config'
            folder = config / 'chats' / hashlib.md5(str(work.resolve()).encode()).hexdigest() / SESSION
            folder.mkdir(parents=True)
            (folder / 'store.db').write_bytes(b'ORIGINAL_CURSOR_DATABASE')
            (folder / 'meta.json').write_text('{}')
            (config / 'auth.json').write_text('PRIVATE')
            events = root / 'events.jsonl'
            events.write_text(json.dumps({'type': 'system', 'subtype': 'init', 'session_id': SESSION}) + '\n')
            files = formal_state.capture_session('cursor', {'session_id': None}, root / 'home', str(work), events, config)
            self.assertEqual(set(files), {'session.json', 'cursor/meta.json', 'cursor/store.db'})
            seed = root / 'seed'
            for name, data in files.items():
                path = seed / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            new_config = root / 'fresh-config'
            new_config.mkdir()
            next_work = root / 'next-work'
            next_work.mkdir()
            formal_state.restore_session('cursor', {'session_id': SESSION, 'session_seed': str(seed)},
                root / 'new-home', str(next_work), new_config)
            target = new_config / 'chats' / hashlib.md5(str(next_work.resolve()).encode()).hexdigest() / SESSION / 'store.db'
            self.assertEqual(target.read_bytes(), b'ORIGINAL_CURSOR_DATABASE')

    def test_partial_capture_never_discards_interior_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'events.jsonl'
            path.write_bytes(b'{"type":"thread.started"}\n{"type":')
            with self.assertRaises(ValueError):
                formal_state.original_events(path)
            self.assertEqual(formal_state.original_events(path, allow_incomplete=True), [{'type': 'thread.started'}])
            path.write_bytes(b'{bad}\n{"type":"turn.completed"}\n')
            with self.assertRaises(ValueError):
                formal_state.original_events(path, allow_incomplete=True)

    def test_known_account_value_is_withheld_before_live_publication(self):
        rows = []
        account = json.dumps({'accessToken': 'secret-value-long-enough'}).encode()
        emit = lambda kind, **value: rows.append({'type': kind, **value})
        with self.assertRaises(RuntimeError):
            formal_state.relay_original_event({'formal_turn': {'session_id': None}},
                {'event': {'type': 'assistant', 'text': 'secret-value-long-enough'}}, account, emit)
        self.assertEqual(rows, [])
        formal_state.relay_original_event({'formal_turn': {'session_id': None}},
            {'event': {'type': 'assistant', 'text': 'ordinary'}}, account, emit)
        self.assertEqual(rows[0]['event']['text'], 'ordinary')

    def test_readonly_layout_keeps_work_outside_writable_response_cwd(self):
        profile = {'backend': 'local_wsl', 'staging_root': '/cadharness-benchmark-sandbox/accepted'}
        first = formal_transport.describe_layout(profile, 'same-output', 'codex', readonly=True)
        second = formal_transport.describe_layout(profile, 'same-output', 'codex', readonly=True)
        self.assertEqual(first, second)
        self.assertNotEqual(first['work'], first['cwd'])
        self.assertEqual(first['cwd'], first['root'] + '/response-work')

    def test_windows_and_posix_stop_marker_reaches_owned_controller(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / 'cancel'
            code = ('from pathlib import Path; import sys,time; p=Path(sys.argv[1]); '
                    'exec("while not p.exists(): time.sleep(.01)"); print("STOP_OBSERVED",flush=True)')
            process = formal_transport.TurnProcess([sys.executable, '-c', code, str(marker)],
                cancel_file=marker, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            formal_transport.request_stop(process)
            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, stderr)
            self.assertEqual(stdout.strip(), 'STOP_OBSERVED')

    def test_owned_transport_failure_keeps_receipt_and_stderr_without_model_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            request = root / 'request.json'
            request.write_text(json.dumps({'client': 'codex', 'runtime_profile': {'backend': 'unavailable'}}))
            process = formal_transport.start_turn(request, root / 'output')
            process.communicate(timeout=15)
            self.assertEqual(process.returncode, 1)
            receipt = json.loads((root / 'output/formal-receipt.json').read_text())
            self.assertFalse(receipt['client_completed'])
            self.assertFalse(receipt['cleanup_confirmed'])
            self.assertTrue((root / 'output/stderr.log').is_file())
            self.assertFalse((root / 'output/response.json').exists())

    def test_cleanup_without_actual_client_completion_is_not_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'output'
            output.mkdir()
            events = root / 'native.jsonl'
            events.write_text(json.dumps({'type': 'thread.started', 'thread_id': SESSION}) + '\n')
            request = {'client': 'codex', 'runtime_profile': {'backend': 'local_wsl'}}
            backend = {'receipt': {'cleanup_confirmed': True, 'passed': True}, 'events': events,
                'work': root / 'missing-work', 'session': root / 'missing-session', 'response': root / 'missing-response'}
            with mock.patch.object(formal_transport, '_local', return_value=backend), mock.patch('builtins.print'):
                result = formal_transport.run_turn(request, output, threading.Event())
            self.assertFalse(result['passed'])
            self.assertFalse(result['client_completed'])
            self.assertFalse((output / 'response.json').exists())

    def test_readonly_local_preparation_enforces_readonly_input_and_null_timers(self):
        from ..benchmark_sandbox.agents.runtime import DGRAM_SHA256
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('work', 'reference', 'output'):
                (root / name).mkdir()
            (root / 'work/model.py').write_text('original_source = True\n')
            (root / 'prompt.txt').write_text('Review the current source.')
            (root / 'schema.json').write_text('{"type":"object"}')
            profile = {'schema_version': 1, 'backend': 'local_wsl', 'distribution': 'CADHarness-Isolation',
                'staging_root': '/cadharness-benchmark-sandbox/accepted', 'run_user': 'harness',
                'python_executable': '/usr/bin/python3', 'node_executable': '/usr/bin/node',
                'tini_executable': '/sbin/tini-static', 'srt_entrypoint': '/opt/srt/cli.js',
                'srt_wrapper_sha256': DGRAM_SHA256, 'runtime_read_paths': ['/usr/bin', '/opt/cad'],
                'normal_account_source': str(root / 'not-opened-account.json'), 'codex_executable': '/usr/local/bin/codex',
                'codex_default_model': 'gpt-6-astra', 'ssl_cert_file': '/usr/bin/ca.crt'}
            request = {'client': 'codex', 'work_source': str(root / 'work'), 'reference_source': str(root / 'reference'),
                'prompt_file': str(root / 'prompt.txt'), 'response_schema_file': str(root / 'schema.json'),
                'readonly': True, 'model': 'gpt-6-astra', 'reasoning_effort': 'high'}
            captured = {}
            def entry(job, **kwargs):
                captured.update(job)
                kwargs['report']({'type': 'ready', 'pre_model_ready': True})
                self.assertTrue(kwargs['input_release_event'].is_set())
                return {'cleanup_confirmed': True, 'passed': False}
            with mock.patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agents.staging.stage_task'), \
                 mock.patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agent._entry', return_value=entry):
                formal_transport._local(request, profile, root / 'output', threading.Event(), lambda _: None)
            config = captured['config']
            mounts = config['task_policy']['mounts']
            self.assertEqual(mounts[0]['access'], 'read')
            self.assertEqual(mounts[-1]['access'], 'write')
            self.assertTrue(mounts[-1]['target'].endswith('/response-work'))
            self.assertEqual(config['work'], mounts[-1]['target'])
            self.assertEqual(config['timer_owner'], 'harness')
            for name in ('authoring_timeout_seconds', 'outer_timeout_seconds', 'controller_timeout_seconds'):
                self.assertIsNone(config[name])
            self.assertFalse((root / 'not-opened-account.json').exists())

    def test_success_requires_schema_valid_native_final_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'output'
            output.mkdir()
            (root / 'schema.json').write_text(json.dumps({'type': 'object', 'required': ['status'],
                'properties': {'status': {'const': 'draft_complete'}}, 'additionalProperties': False}))
            events = root / 'native.jsonl'
            events.write_text('\n'.join(json.dumps(event) for event in [
                {'type': 'thread.started', 'thread_id': SESSION},
                {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{"status":"draft_complete"}'}},
                {'type': 'turn.completed', 'usage': {}}]) + '\n')
            request = {'client': 'codex', 'runtime_profile': {'backend': 'local_wsl'},
                'response_schema_file': str(root / 'schema.json'), 'readonly': True}
            session = root / 'native-session'
            session.mkdir()
            (session / 'session.json').write_text(json.dumps({'client': 'codex', 'session_id': SESSION}))
            rollout = session / 'codex/sessions/own.jsonl'; rollout.parent.mkdir(parents=True)
            rollout.write_text('\n'.join(json.dumps(row) for row in [
                {'type': 'session_meta', 'payload': {'id': SESSION}},
                {'type': 'event_msg', 'payload': {'type': 'task_started', 'turn_id': 'this-review'}},
                {'type': 'turn_context', 'payload': {'turn_id': 'this-review', 'model': 'gpt-6-astra', 'effort': 'medium'}}]) + '\n')
            backend = {'receipt': {'cleanup_confirmed': True, 'passed': True}, 'events': events,
                'work': root / 'missing-work', 'session': session, 'response': root / 'missing-response'}
            with mock.patch.object(formal_transport, '_local', return_value=backend), mock.patch('builtins.print'):
                result = formal_transport.run_turn(request, output, threading.Event())
            self.assertTrue(result['passed'])
            self.assertTrue(result['client_completed'])
            self.assertEqual(json.loads((output / 'response.json').read_text()), {'status': 'draft_complete'})
            failed_output = root / 'failed-export-output'
            failed_output.mkdir()
            backend['receipt'].update(passed=False, work_export_complete=False)
            with mock.patch.object(formal_transport, '_local', return_value=backend), mock.patch('builtins.print'):
                failed = formal_transport.run_turn({**request, 'readonly': False}, failed_output, threading.Event())
            self.assertTrue(failed['client_completed'])
            self.assertFalse(failed['passed'])
            self.assertFalse(failed['work_export_complete'])
            self.assertFalse((failed_output / 'response.json').exists())

    def test_ordinary_export_accepts_hidden_outputs_but_not_account_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'model.py').write_text('source')
            (root / '.cursor').mkdir()
            (root / '.cursor/sandbox.json').write_text('managed controls')
            (root / '.agents').mkdir()
            (root / '.codex').mkdir()
            self.assertEqual(formal_state.work_export_issues(root), [])
            (root / '.omitted-state').write_text('ordinary model output')
            self.assertEqual(formal_state.work_export_issues(root), [])
            (root / 'credentials.json').write_text('SYNTHETIC_PRIVATE_ACCOUNT')
            self.assertEqual(formal_state.work_export_issues(root), [
                {'path': 'credentials.json', 'reason': 'unsupported_ordinary_file'}])

    def test_invalid_response_retains_confirmed_cleanup_and_native_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'output'
            output.mkdir()
            session = root / 'native-session'
            session.mkdir()
            (session / 'session.json').write_text(json.dumps({'client': 'codex', 'session_id': SESSION}))
            rollout = session / 'codex/sessions/own.jsonl'; rollout.parent.mkdir(parents=True)
            rollout.write_text('\n'.join(json.dumps(row) for row in [
                {'type': 'session_meta', 'payload': {'id': SESSION}},
                {'type': 'event_msg', 'payload': {'type': 'task_started', 'turn_id': 'this-review'}},
                {'type': 'turn_context', 'payload': {'turn_id': 'this-review', 'model': 'gpt-6-astra', 'effort': 'medium'}}]) + '\n')
            events = root / 'events.jsonl'
            events.write_text('\n'.join(json.dumps(event) for event in [
                {'type': 'thread.started', 'thread_id': SESSION},
                {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'Not a JSON response'}},
                {'type': 'turn.completed'}]) + '\n')
            backend = {'receipt': {'cleanup_confirmed': True, 'passed': True}, 'events': events,
                'work': root / 'missing-work', 'session': session, 'response': root / 'missing-response'}
            request = {'client': 'codex', 'runtime_profile': {'backend': 'local_wsl'}, 'readonly': True}
            with mock.patch.object(formal_transport, '_local', return_value=backend):
                result = formal_transport.run_turn(request, output, threading.Event())
            self.assertFalse(result['passed'])
            self.assertTrue(result['cleanup_confirmed'])
            self.assertTrue(result['session_state_preserved'])
            self.assertTrue(result['client_completed'])
            self.assertEqual(result['response_error_type'], 'JSONDecodeError')


if __name__ == '__main__':
    unittest.main()
