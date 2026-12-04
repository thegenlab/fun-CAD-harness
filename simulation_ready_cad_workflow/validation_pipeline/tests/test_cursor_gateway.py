import json
from pathlib import Path
import tempfile
import unittest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import cursor_cpu, cursor_gateway_shim as shim

CONFIG = {'model': 'claude-fable-5-1', 'effort': 'high', 'min_max_tokens': 32000,
          'max_output_tokens': 64000, 'context_length': 200000,
          'session_id': '6d1f2c3a-4b5e-4f60-8a71-92b3c4d5e6f7', 'device_id': 'ab' * 32}


class GatewayRetryTest(unittest.TestCase):
    def run_with_upstream(self, statuses):
        import http.client
        import os
        from unittest import mock
        sequence = list(statuses)

        class Response:
            def __init__(self, status):
                self.status, self._body = status, (b'data: {"usage":{"output_tokens":1}}\n' if status == 200 else b'Bad Gateway')

            def getheaders(self):
                return [('content-type', 'text/event-stream')]

            def read(self, n=-1):
                body, self._body = self._body, b''
                return body

            def read1(self, n=-1):
                return self.read(n)

        class Connection:
            debuglevel = 0

            def __init__(self, *a, **k):
                pass

            def set_tunnel(self, *a, **k):
                pass

            def request(self, *a, **k):
                pass

            def getresponse(self):
                return Response(sequence.pop(0))

            def close(self):
                pass
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'gw.jsonl'
            config = dict(CONFIG, upstream_host='relay.example.com', key_env='GW_KEY', log=str(log), timeout_seconds=30)
            with mock.patch.dict(os.environ, {'GW_KEY': 'masked', 'HTTPS_PROXY': 'http://localhost:3128'}), \
                    mock.patch.object(http.client, 'HTTPSConnection', Connection), \
                    mock.patch.object(shim, 'RETRY_DELAYS', (0, 0, 0)):
                server, base = shim.serve(config)
                try:
                    from urllib.parse import urlsplit
                    target = urlsplit(base)
                    client = http.client.HTTPConnection(target.hostname, target.port, timeout=10)
                    client.request('POST', target.path, body=json.dumps({'model': 'claude-fable-5-1', 'max_tokens': 5}),
                                   headers={'content-type': 'application/json'})
                    reply = client.getresponse()
                    status = reply.status
                    reply.read()
                    client.close()
                finally:
                    server.shutdown()
            row = json.loads(log.read_text().splitlines()[-1])
        return status, row

    def test_transient_gateway_errors_are_retried_before_cursor_sees_them(self):
        status, row = self.run_with_upstream([502, 502, 200])
        self.assertEqual(status, 200)
        self.assertEqual(len(row['retries']), 2)

    def test_persistent_gateway_error_is_returned_after_the_retry_budget(self):
        status, row = self.run_with_upstream([502] * 4)
        self.assertEqual(status, 502)
        self.assertEqual(len(row['retries']), 3)


class RelayWriteTest(unittest.TestCase):
    def test_write_all_survives_a_full_non_blocking_pipe(self):
        import importlib.util
        import os
        import threading
        import time
        path = Path(cursor_cpu.__file__).with_name('cursor_cpu_inner.py')
        spec = importlib.util.spec_from_file_location('cursor_cpu_inner_test', path)
        inner = importlib.util.module_from_spec(spec)
        import sys
        sys.path.insert(0, str(path.parent / 'agents'))
        try:
            spec.loader.exec_module(inner)
        finally:
            sys.path.pop(0)
        read_fd, write_fd = os.pipe()
        os.set_blocking(write_fd, False)
        payload = b'x' * (2 * 1024 * 1024)
        received = bytearray()

        def reader():
            while len(received) < len(payload):
                time.sleep(0.001)
                received.extend(os.read(read_fd, 65536))
        thread = threading.Thread(target=reader)
        thread.start()
        inner.write_all(write_fd, payload)
        thread.join(timeout=30)
        os.close(read_fd)
        os.close(write_fd)
        self.assertEqual(len(received), len(payload))


class GatewayAffinityTest(unittest.TestCase):
    def test_metadata_session_is_set_and_stable_per_project(self):
        value = shim.rewrite(json.dumps({'model': 'claude-fable-5-1', 'max_tokens': 10}).encode(), CONFIG)
        user = json.loads(value['metadata']['user_id'])
        self.assertEqual(user['session_id'], CONFIG['session_id'])
        a = cursor_cpu.gateway_affinity({}, '/w/projects/p1/worker_turns/t003_review/.benchmark-sandbox/sandbox-run')
        b = cursor_cpu.gateway_affinity({'session_id': 'x'}, '/w/projects/p1/worker_turns/t004_review/.benchmark-sandbox/sandbox-run')
        c = cursor_cpu.gateway_affinity({}, '/w/projects/p2/worker_turns/t003_review/.benchmark-sandbox/sandbox-run')
        self.assertEqual(a, b)
        self.assertNotEqual(a['session_id'], c['session_id'])


class GatewayAdapterTest(unittest.TestCase):
    def test_rewrite_sets_experiment_configuration(self):
        body = json.dumps({'model': 'claude-fable-5-1', 'max_tokens': 4096, 'temperature': 0.2,
                           'messages': [{'role': 'user', 'content': 'x'}], 'stream': True}).encode()
        value = shim.rewrite(body, CONFIG)
        self.assertEqual(value['thinking'], {'type': 'adaptive'})
        self.assertEqual(value['output_config']['effort'], 'high')
        self.assertEqual(value['max_tokens'], 32000)
        self.assertNotIn('temperature', value)
        self.assertTrue(value['stream'])

    def test_rewrite_keeps_larger_output_and_refuses_other_models(self):
        self.assertEqual(shim.rewrite(json.dumps({'model': 'claude-fable-5-1', 'max_tokens': 64000}).encode(),
                                      CONFIG)['max_tokens'], 64000)
        with self.assertRaises(ValueError):
            shim.rewrite(json.dumps({'model': 'claude-opus-5', 'max_tokens': 10}).encode(), CONFIG)

    def test_doubled_messages_path_is_repaired(self):
        self.assertEqual(shim.upstream_path('/v1/messages/messages'), '/v1/messages')
        self.assertEqual(shim.upstream_path('/v1/messages'), '/v1/messages')
        self.assertEqual(shim.upstream_path('/v1/messages/messages/count_tokens'), '/v1/messages/count_tokens')

    def test_models_document_declares_anthropic_messages(self):
        entry = shim.models_document(CONFIG)['data'][0]
        self.assertEqual(entry['id'], 'claude-fable-5-1')
        self.assertEqual(entry['api_types'], ['anthropic_messages'])
        self.assertEqual(entry['capabilities']['max_output_tokens'], 64000)

    def test_gateway_profile_requires_exact_https_host(self):
        profile = {field: None for field in cursor_cpu.PROFILE_FIELDS}
        profile.update(schema_version=1, backend='cpu_native_cursor', api_base_url='http://relay.example.com')
        with self.assertRaises(ValueError):
            cursor_cpu.load_profile(profile)
        profile['api_base_url'] = 'https://relay.example.com/v1'
        with self.assertRaises(ValueError):
            cursor_cpu.load_profile(profile)

    def test_gateway_summary_counts_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'gateway.jsonl'
            log.write_text('\n'.join(json.dumps(row) for row in [
                {'path': '/v1/messages', 'status': 200, 'model': 'claude-fable-5-1', 'effort': 'high',
                 'thinking': 'adaptive', 'max_tokens': 32000},
                {'path': '/v1/messages', 'status': 402, 'model': 'claude-fable-5-1', 'effort': 'high',
                 'thinking': 'adaptive', 'max_tokens': 32000, 'error': 'insufficient balance'}]) + '\n')
            summary = cursor_cpu.gateway_summary(log)
        self.assertEqual(summary['effort'], {'high': 2})
        self.assertEqual(summary['status'], {'200': 1, '402': 1})
        self.assertEqual(len(summary['errors']), 1)


class GatewayModelBindingTest(unittest.TestCase):
    REQUEST = {'client': 'cursor', 'model': 'claude-fable-5-1', 'reasoning_effort': None}

    def gateway(self, effort=None):
        return {'base_url': 'https://relay.example.com', 'adapter': {'effort': 'high'},
                'requests': {'messages_requests': 27, 'model': {'claude-fable-5-1': 27},
                             'effort': effort or {'high': 27}, 'thinking': {'adaptive': 27}}}

    def test_gateway_turn_with_every_request_at_high_effort_is_verified(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import formal_transport as ft
        events = [{'type': 'system', 'subtype': 'init', 'session_id': 'f59ca55e-69a6-4a1a-9ca9-b0b6879a5287', 'model': 'claude-fable-5-1'}]
        binding = ft.observed_model_binding(self.REQUEST, None, events, gateway=self.gateway())
        self.assertTrue(binding['verified'])
        self.assertEqual(binding['reasoning_effort'], 'high')
        self.assertIsNone(ft.model_binding_error(self.REQUEST, binding))

    def test_mixed_effort_or_wrong_label_is_not_verified(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import formal_transport as ft
        events = [{'type': 'system', 'subtype': 'init', 'session_id': 'f59ca55e-69a6-4a1a-9ca9-b0b6879a5287', 'model': 'claude-fable-5-1'}]
        mixed = ft.observed_model_binding(self.REQUEST, None, events, gateway=self.gateway({'high': 26, 'None': 1}))
        self.assertFalse(mixed['verified'])
        self.assertIsNotNone(ft.model_binding_error(self.REQUEST, mixed))
        other = [{'type': 'system', 'subtype': 'init', 'session_id': 'f59ca55e-69a6-4a1a-9ca9-b0b6879a5287', 'model': 'claude-opus-5'}]
        self.assertFalse(ft.observed_model_binding(self.REQUEST, None, other, gateway=self.gateway())['verified'])


if __name__ == '__main__':
    unittest.main()
