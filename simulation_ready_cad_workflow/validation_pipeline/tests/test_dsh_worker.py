import json
import os
from pathlib import Path
import tempfile
import unittest
import threading
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import dsh_events
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_transport import model_binding_error, normalize_request
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_state import codex_arguments, load_seed
from simulation_ready_cad_workflow.validation_pipeline.cold_start.worker_factory import create_worker
from simulation_ready_cad_workflow.validation_pipeline.slim_harness.sandbox_binding import bind_worker


SID = '11111111-1111-4111-8111-111111111111'


def event(kind, data, sid=SID):
    return {'jsonrpc': '2.0', 'method': 'session.event', 'params':
            {'sessionId': sid, 'event': {'type': kind, 'seq': 1, 'time': 0, 'data': data}}}


class DshWorkerTests(unittest.TestCase):
    def test_large_native_tool_frame_survives_nonblocking_stdout(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.dsh_sdk_driver import emit
        reader, writer = os.pipe()
        os.set_blocking(writer, False)
        expected = {'method': 'session.event', 'data': 'native tool output\n' * 65536}
        received = bytearray()
        def drain():
            while True:
                part = os.read(reader, 4096)
                if not part:
                    break
                received.extend(part)
        thread = threading.Thread(target=drain)
        thread.start()
        try:
            emit(expected, fd=writer)
        finally:
            os.close(writer)
            thread.join(timeout=5)
            os.close(reader)
        self.assertFalse(thread.is_alive())
        self.assertEqual(json.loads(received), expected)
        self.assertEqual(received.count(b'\n'), 1)

    def test_child_completion_cannot_complete_root(self):
        events = [{'type': 'dsh.session', 'session_id': SID},
                  event('assistant/message', {'message': {'content': [{'type': 'text', 'text': 'partial'}]}}),
                  event('turn/end', {'reason': {'kind': 'completed'}}, 'child'),
                  event('turn/end', {'reason': {'kind': 'max-tokens'}})]
        self.assertFalse(dsh_events.outcome(events)['completed'])
        events.append(event('turn/end', {'reason': {'kind': 'completed'}}))
        self.assertTrue(dsh_events.outcome(events)['completed'])

    def test_usage_includes_children_once_and_retains_failure(self):
        events = [{'type': 'dsh.session', 'session_id': SID},
                  event('assistant/message', {'usage': {'inputTokens': 2, 'cacheReadTokens': 8, 'outputTokens': 4}}),
                  event('assistant/message', {'usage': {'inputTokens': 3, 'outputTokens': 5}}, 'child'),
                  event('turn/end', {'reason': {'kind': 'error', 'error': {'code': 'AUTH', 'message': 'denied'}}})]
        result = dsh_events.outcome(events)
        self.assertEqual(result['usage']['inputTokens'], 5)
        self.assertEqual(result['usage']['outputTokens'], 9)
        self.assertEqual(result['provider_error']['code'], 'AUTH')
        self.assertFalse(result['completed'])

    def test_completion_counts_dsh_native_usage_including_cached_input(self):
        from simulation_ready_cad_workflow.validation_pipeline.slim_harness.construction_completion import _model_usage
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            turn = project / 'worker_turns/t001_author'
            private = turn / '.benchmark-sandbox/sandbox-run'
            private.mkdir(parents=True)
            (private / 'formal-receipt.json').write_text(json.dumps({'schema_version': 1, 'client': 'dsh',
                'session_id': SID, 'client_completed': True}))
            rows = [{'type': 'dsh.session', 'session_id': SID},
                    event('assistant/message', {'usage': {'inputTokens': 2, 'cacheReadTokens': 8, 'outputTokens': 4}}),
                    event('turn/end', {'reason': {'kind': 'completed'}})]
            (turn / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            usage = _model_usage(project)
            self.assertEqual(usage['calls'], 1)
            self.assertEqual(usage['reported_totals']['input_tokens'], 10)
            self.assertEqual(usage['reported_totals']['cached_input_tokens'], 8)
            self.assertEqual(usage['total_tokens'], 14)

    def test_native_compaction_usage_is_counted_but_manual_summary_is_not(self):
        rows = [{'type': 'dsh.session', 'session_id': SID},
                event('assistant/message', {'usage': {'inputTokens': 10, 'outputTokens': 2}}),
                event('compaction/summary', {'llmStreamCall': True,
                    'usage': {'inputTokens': 100, 'outputTokens': 20}}),
                event('compaction/summary', {'llmStreamCall': False,
                    'usage': {'inputTokens': 999, 'outputTokens': 999}})]
        self.assertEqual(dsh_events.outcome(rows)['usage'], {'inputTokens': 110, 'outputTokens': 22})

    def test_native_configuration_must_match_requested_window_and_effort(self):
        request = normalize_request({'client': 'dsh', 'model': 'deepseek-flash',
                                     'reasoning_effort': 'max', 'context_window': 1000000})
        events = [{'type': 'dsh.session', 'session_id': SID},
                  event('request/header', {'header': {'config': {'provider': 'deepseek-official',
                        'model': 'deepseek-flash', 'reasoningEffort': 'max'}}}),
                  event('request/context', {'contextWindow': 1000000})]
        binding = dsh_events.model_binding(events)
        self.assertIsNone(model_binding_error(request, binding))
        binding['context_window'] = 128000
        self.assertIsNotNone(model_binding_error(request, binding))
        binding.update(context_window=1000000, reasoning_effort='high')
        self.assertIsNotNone(model_binding_error(request, binding))

    def test_worker_requires_sandbox_and_binding_restores_role_window(self):
        worker = create_worker('dsh', reasoning_effort='max')
        self.assertEqual(worker.model, 'deepseek-flash')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                worker.run_turn(root, 'task', root / 'turn', 1)
            (root / 'workflow.json').write_text(json.dumps({'request':
                {'context_window': 1000000, 'reviewer_context_window': 900000}}))
            bind_worker(worker, root, root, 'author', context_window=1000000)
            self.assertEqual(worker.context_window, 1000000)
            self.assertEqual(worker.benchmark_sandbox_context['client'], 'dsh')
            judge = create_worker('codex')
            bind_worker(judge, root, root, 'reviewer', context_window=900000)
            self.assertEqual(judge.context_window, 900000)

    def test_codex_resume_keeps_window_override_before_subcommand(self):
        command = codex_arguments(['codex', 'exec', '--ephemeral', '-'],
                                  {'session_id': SID, 'context_window': 1000000})
        self.assertIn('model_context_window=1000000', command)
        self.assertIn('model_auto_compact_token_limit=850000', command)
        self.assertLess(command.index('model_context_window=1000000'), command.index('resume'))

    def test_dsh_seed_rejects_auth_and_other_client_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'session.json').write_text(json.dumps({'client': 'dsh', 'session_id': SID}))
            folder = root / 'dsh/sessions/workspace' / SID
            folder.mkdir(parents=True)
            (folder / 'session.v4.jsonl').write_text(json.dumps({'type': 'session', 'version': 4, 'id': SID}) + '\n')
            load_seed(root, 'dsh', SID)
            (root / 'dsh/.credentials.yaml').write_text('fake: value')
            with self.assertRaises(ValueError):
                load_seed(root, 'dsh', SID)


if __name__ == '__main__':
    unittest.main()
