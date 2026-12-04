"""Formal worker dispatch coverage without clients, physics or host commands."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from ..cold_start.claude_code_worker import ClaudeCodeWorker as DirectClaudeCodeWorker
from ..cold_start.cursor_worker import CursorCliWorker
from ..cold_start.provider_workers import CodexAppWorker, KimiCliWorker
from ..cold_start.worker import CodexCliWorker
from ..mechanism.io import write_json_atomic
from ..slim_harness import cli, workflow
from ..slim_harness.budget import BudgetedWorker
from ..slim_harness.frozen_experiment import install_experiment
from ..slim_harness.sandbox_binding import bind_worker


FORMAL = 'simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_worker'
CAPTURE = 'simulation_ready_cad_workflow.validation_pipeline.trajectory.capture.TurnCapture'
TASK = 'A slider must move.'


class SandboxBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.project = cli.create_project(self.root, 'machine', TASK)
        self.design = self.project / 'runs/r01/design'
        self.environment = patch.dict(os.environ, {}, clear=False)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        for name in ('CADHARNESS_SANDBOX_CONFIG', 'CADHARNESS_SANDBOX_STOP_FILE'):
            os.environ.pop(name, None)

    def handler(self, result=None):
        module = ModuleType(FORMAL)
        module.run_turn = Mock(return_value=result or {
            'status': 'needs_revision', 'summary': 'Synthetic dispatch', 'issues': [], 'evidence_paths': []})
        return module

    def test_binding_is_deferred_and_preserves_existing_worker_and_session(self):
        for worker, client in ((CodexCliWorker(session_id='same-author'), 'codex'),
                               (CursorCliWorker(session_id='same-author'), 'cursor')):
            with self.subTest(client=client), patch.object(Path, 'read_text', side_effect=AssertionError('No account/config reads while binding')):
                self.assertIs(bind_worker(worker, self.root, self.project, 'author'), worker)
            self.assertEqual(worker.session_id, 'same-author')
            self.assertEqual(worker.benchmark_sandbox_context, {
                'workspace': str(self.root), 'project': str(self.project), 'client': client,
                'code_root': str(Path(cli.__file__).resolve().parents[3]),
                'role': 'author', 'config_path': str(self.root / '.runtime_runs/benchmark_sandbox/runtime.json'),
                'author_visual_policy': 'full'})
        self.assertFalse((self.root / '.runtime_runs/benchmark_sandbox/runtime.json').exists())

    def test_operator_profile_and_owned_stop_file_are_explicit_absolute_paths(self):
        config = self.root / 'trusted/runtime.json'
        stop = self.project / 'owned-stop.json'
        with patch.dict(os.environ, {'CADHARNESS_SANDBOX_CONFIG': str(config), 'CADHARNESS_SANDBOX_STOP_FILE': str(stop)}):
            worker = bind_worker(CodexCliWorker(), self.root, self.project, 'reviewer')
        self.assertEqual(worker.benchmark_sandbox_context['config_path'], str(config))
        self.assertEqual(worker.benchmark_sandbox_context['stop_file'], str(stop))
        for name in ('CADHARNESS_SANDBOX_CONFIG', 'CADHARNESS_SANDBOX_STOP_FILE'):
            with patch.dict(os.environ, {name: 'relative.json'}), self.assertRaises(ValueError):
                bind_worker(CodexCliWorker(), self.root, self.project, 'author')

    def test_budget_wrapper_identity_is_preserved_and_real_other_transports_fail_closed(self):
        worker = CodexCliWorker()
        outer = BudgetedWorker(BudgetedWorker(worker, object()), object())
        self.assertIs(bind_worker(outer, self.root, self.project, 'author'), outer)
        self.assertEqual(worker.benchmark_sandbox_context['client'], 'codex')
        # The direct Claude Code worker subclasses the Cursor worker; it must not bind as client cursor.
        for other in (CodexAppWorker(), DirectClaudeCodeWorker()):
            with self.subTest(provider=other.provider), self.assertRaisesRegex(ValueError, 'Formal sandbox execution supports'):
                bind_worker(other, self.root, self.project, 'author')
        fake = SimpleNamespace(run_turn=Mock())
        self.assertIs(bind_worker(fake, self.root, self.project, 'author'), fake)
        self.assertFalse(hasattr(fake, 'benchmark_sandbox_context'))

    def test_both_existing_decorated_workers_dispatch_before_response_mutation_or_raw_spawn(self):
        for worker in (CodexCliWorker(session_id='author-session'), CursorCliWorker(session_id='author-session')):
            with self.subTest(worker=type(worker).__name__):
                bind_worker(worker, self.root, self.project, 'reviewer')
                output = self.project / 'worker_turns' / type(worker).__name__
                output.mkdir(parents=True)
                response = output / 'response.json'
                response.write_text('PREEXISTING_RESPONSE', encoding='utf-8')
                module = self.handler()
                capture = MagicMock()
                capture.__enter__.return_value = SimpleNamespace()
                images = [self.root / 'public-view.png']
                schema = {'type': 'object'}
                with patch.dict(sys.modules, {FORMAL: module}), patch(CAPTURE, return_value=capture), \
                        patch('subprocess.Popen', side_effect=AssertionError('Raw client launch is forbidden')) as spawn:
                    result = worker.run_turn(self.design, 'public prompt', output, 123,
                        images=images, readonly=True, fresh=True, response_schema=schema,
                        retain_independent_session=True, independent_session_id='review-session')
                module.run_turn.assert_called_once_with(worker, self.design, 'public prompt', output, 123,
                    images=images, readonly=True, fresh=True, response_schema=schema,
                    retain_independent_session=True, independent_session_id='review-session')
                self.assertEqual(result['status'], 'needs_revision')
                self.assertEqual(response.read_text(encoding='utf-8'), 'PREEXISTING_RESPONSE')
                self.assertEqual(worker.session_id, 'author-session')
                capture.__enter__.assert_called_once()
                capture.__exit__.assert_called_once()
                spawn.assert_not_called()

    def test_invalid_session_flags_are_rejected_before_formal_dispatch(self):
        for worker in (CodexCliWorker(), CursorCliWorker()):
            bind_worker(worker, self.root, self.project, 'author')
            module = self.handler()
            with patch.dict(sys.modules, {FORMAL: module}), patch(CAPTURE, return_value=nullcontext(SimpleNamespace())):
                with self.assertRaises(ValueError):
                    worker.run_turn(self.design, 'prompt', self.root / 'turn', 1, retain_independent_session=True)
            module.run_turn.assert_not_called()

    def test_initial_and_frozen_authors_bind_before_budget_wrapping(self):
        for frozen, worker in ((False, CodexCliWorker()), (True, CursorCliWorker())):
            project = cli.create_project(self.root, 'frozen' if frozen else 'ordinary', TASK)
            if frozen:
                source = self.root / 'frozen-input.json'
                write_json_atomic(source, {'schema_version': 'slim_frozen_experiment_v1', 'task_text': TASK,
                    'units': 'mm', 'criteria': [{'id': 'move', 'kind': 'function', 'statement': 'Move',
                    'source_quote': 'move', 'verification': 'Recorded movement'}],
                    'tests': [{'id': 'motion'}], 'reviewer_summary': 'Frozen fixture'})
                digest = install_experiment(project, source)
                state = json.loads((project / 'workflow.json').read_text(encoding='utf-8'))
                state['request']['frozen_experiment_sha256'] = digest
                write_json_atomic(project / 'workflow.json', state)
            def wrap(selected):
                self.assertEqual(selected.benchmark_sandbox_context['project'], str(project))
                self.assertEqual(selected.benchmark_sandbox_context['role'], 'author')
                return selected
            budget = SimpleNamespace(state=None, worker=wrap)
            module = self.handler()
            with patch.dict(sys.modules, {FORMAL: module}), patch.object(cli, 'create_worker', return_value=worker), \
                    patch.object(cli, 'RuntimeHeartbeat', return_value=nullcontext()), \
                    patch(CAPTURE, return_value=nullcontext(SimpleNamespace())), \
                    patch('subprocess.Popen', side_effect=AssertionError('No native launch')):
                result = cli._initialize_project(self.root, project, executable='unused',
                    worker_provider='cursor' if frozen else 'codex', model=None, budget=budget)
            self.assertEqual(result['status'], 'needs_revision')
            module.run_turn.assert_called_once()
            self.assertEqual(worker.benchmark_sandbox_context['client'], 'cursor' if frozen else 'codex')
            if frozen:
                self.assertIn('researcher-frozen tests', module.run_turn.call_args.args[2])

    def test_workflow_binds_both_resumed_author_and_independent_reviewer(self):
        criteria = [{'id': 'move', 'kind': 'function', 'statement': 'Move', 'source_quote': 'move', 'verification': 'Motion'}]
        write_json_atomic(self.project / 'criteria.json', {'schema_version': 'slim_frozen_criteria_v1',
            'task_file': str(self.project / 'task.md'), 'task_text': TASK, 'criteria': criteria, 'reviewer_summary': 'Bound fixture'})
        state = json.loads((self.project / 'workflow.json').read_text(encoding='utf-8'))
        state['events'] = [{'kind': 'criteria', 'result': {'status': 'ready', 'criteria': criteria, 'summary': 'Bound fixture'}}]
        state['author_session_id'] = 'existing-author'
        state['request'].update(reasoning_effort='high', reviewer_provider='codex',
                                reviewer_model='gpt-6-astra', reviewer_reasoning_effort='medium')
        write_json_atomic(self.project / 'workflow.json', state)
        author = CodexCliWorker(session_id='existing-author')
        reviewer = CursorCliWorker()
        with patch.object(workflow, 'create_worker', side_effect=[author, reviewer]) as factory, \
                patch('subprocess.Popen', side_effect=AssertionError('Constructor must not launch')):
            active = workflow.SlimWorkflow(self.root, self.project)
        self.assertIs(active.author, author)
        self.assertIs(active.reviewer, reviewer)
        self.assertEqual(author.benchmark_sandbox_context['role'], 'author')
        self.assertEqual(reviewer.benchmark_sandbox_context['role'], 'reviewer')
        self.assertEqual(author.session_id, 'existing-author')
        self.assertFalse(active.building)
        self.assertFalse(active.template_mode)
        self.assertEqual(factory.call_args_list[0].kwargs['reasoning_effort'], 'high')
        self.assertEqual(factory.call_args_list[1].kwargs['reasoning_effort'], 'medium')
        self.assertEqual(factory.call_args_list[1].kwargs['provider'], 'codex')
        self.assertEqual(factory.call_args_list[1].kwargs['model'], 'gpt-6-astra')


if __name__ == '__main__':
    unittest.main()
