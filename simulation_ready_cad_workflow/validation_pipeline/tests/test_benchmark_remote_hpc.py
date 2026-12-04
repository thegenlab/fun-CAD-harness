"""Offline public package fixtures; no SSH, account, VM or model execution."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import prepare_hpc
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import runner
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.prepare import package_manifest
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.guest_workspace import FILES, clear_preflight_workspace


class RemoteHpcPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def task(self, client, name='one', model='gpt-6-astra', seconds=71):
        root = self.root / name
        root.mkdir()
        inputs, reference = root / 'input', root / 'reference'
        inputs.mkdir(); reference.mkdir()
        (inputs / 'sample.txt').write_text(name + '-input')
        (reference / 'guide.txt').write_text(name + '-reference')
        prompt = root / 'prompt.txt'; prompt.write_text('Create output for ' + name + ' only.')
        value = {'schema_version': 1, 'client': client, 'prompt_file': str(prompt),
            'input_directory': str(inputs), 'reference_directory': str(reference),
            'newremote_run_root': '/user/new-test-runs/' + name,
            'model': model, 'timeout_seconds': seconds}
        path = root / 'spec.json'; path.write_text(json.dumps(value))
        return path, value

    def test_two_distinct_codex_tasks_reach_actual_guest_argv_and_budget(self):
        for name, model, seconds in [('first', 'gpt-6-astra', 43), ('second', 'selected-model-2', 97)]:
            source, spec = self.task('codex', name, model, seconds)
            output = self.root / ('package-' + name)
            result = prepare_hpc(source, output)
            guest = (output / 'payload/guest-init').read_text()
            self.assertIn('-C /work --model ' + model, guest)
            self.assertIn('timeout -s TERM -k 5 ' + str(seconds) + ' /opt/codex/codex exec', guest)
            self.assertIn('":root"="deny"', guest)
            self.assertIn('"/task"="read"', guest)
            self.assertIn('"/reference"="read"', guest)
            self.assertIn('--cleanup-agent', guest)
            self.assertEqual((output / 'payload/inputs/task/PROMPT.md').read_bytes(), Path(spec['prompt_file']).read_bytes())
            self.assertEqual((output / 'payload/inputs/reference/guide.txt').read_text(), name + '-reference')
            self.assertFalse(result['runtime_started'])
            required = json.loads((output / 'payload/public-input-contract.json').read_text())['required_files']
            self.assertNotIn('/task/TASK.md', required)
            self.assertFalse(any(path.startswith('/peer/') for path in required))

    def test_fixture_cleanup_leaves_empty_ordinary_workspace_and_preserves_inputs(self):
        for client in ('codex', 'cursor'):
            root = self.root / ('fixture-' + client); root.mkdir()
            work = root / 'work'; work.mkdir()
            task = root / 'task'; task.mkdir()
            reference = root / 'reference'; reference.mkdir()
            (task / 'input.txt').write_bytes(b'ACTUAL_TASK_INPUT')
            (reference / 'guide.txt').write_bytes(b'ACTUAL_REFERENCE')
            for name, content in FILES[client].items():
                path = work / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
            if client == 'cursor':
                for name in ('.cursor', '.git'):
                    (work / name).mkdir(); (work / name / 'control').write_bytes(b'KEEP_NATIVE_CONTROL')
            result = clear_preflight_workspace(work, client)
            self.assertTrue(result['ordinary_workspace_empty'])
            self.assertEqual({p.name for p in work.iterdir()}, set() if client == 'codex' else {'.cursor', '.git'})
            self.assertEqual((task / 'input.txt').read_bytes(), b'ACTUAL_TASK_INPUT')
            self.assertEqual((reference / 'guide.txt').read_bytes(), b'ACTUAL_REFERENCE')
            if client == 'cursor':
                self.assertEqual((work / '.cursor/control').read_bytes(), b'KEEP_NATIVE_CONTROL')
                self.assertEqual((work / '.git/control').read_bytes(), b'KEEP_NATIVE_CONTROL')

    def test_cleanup_refuses_unexpected_work_without_deleting_it(self):
        work = self.root / 'unexpected-work'; work.mkdir()
        for name, content in FILES['codex'].items():
            path = work / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
        (work / 'keep.txt').write_bytes(b'PRESERVE_UNEXPECTED_EVIDENCE')
        with self.assertRaisesRegex(RuntimeError, 'Unexpected workspace'):
            clear_preflight_workspace(work, 'codex')
        self.assertEqual((work / 'created.txt').read_bytes(), FILES['codex']['created.txt'])
        self.assertEqual((work / 'keep.txt').read_bytes(), b'PRESERVE_UNEXPECTED_EVIDENCE')

    def test_generic_cleanup_is_packaged_after_gates_before_original_model(self):
        for client in ('codex', 'cursor'):
            spec, _ = self.task(client, 'cleanup-order-' + client, None if client == 'cursor' else 'gpt-6-astra')
            output = self.root / ('cleanup-package-' + client)
            prepare_hpc(spec, output)
            guest = (output / 'payload/guest-init').read_text()
            call = '/usr/bin/cad-python -I /reference/guest_workspace.py ' + client
            self.assertEqual(guest.count(call), 1)
            if client == 'codex':
                self.assertLess(guest.index('if [ "$auth_control_exit"'), guest.index(call))
                self.assertLess(guest.index(call), guest.index("cat > /run-model.sh <<'MODEL'"))
                self.assertTrue((output / 'payload/inputs/reference/guest_workspace.py').is_file())
            else:
                self.assertLess(guest.index('preflight_cleanup_exit=$?'), guest.index(call))
                self.assertLess(guest.index(call), guest.index('/usr/bin/cad-python /reference/guest_guardian.py'))
                self.assertTrue((output / 'payload/guest_workspace.py').is_file())
                self.assertIn("'guest_workspace.py'", (output / 'payload/stage_public.py').read_text())

    def test_cursor_model_budget_and_supported_cpu_descriptor_are_real_inputs(self):
        source, _ = self.task('cursor', model='selected-cursor-model', seconds=83)
        output = self.root / 'cursor-package'
        prepare_hpc(source, output, planned_runtime={'outer_backend': 'cpu_srt_guest', 'runtime_descriptor': {'runtime_base': '/public/runtime'}})
        plan = json.loads((output / 'payload/launch-plan.json').read_text())
        self.assertEqual(plan['limits']['model_seconds'], 83)
        self.assertGreaterEqual(plan['limits']['outer_wall_seconds'], 83 + 450)
        tree = ast.parse((output / 'payload/guest_guardian.py').read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'client_argv')
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<public-argv-only>', 'exec'), namespace)
        argv = namespace['client_argv'](plan)
        self.assertEqual(argv[-2:], ['--model', 'selected-cursor-model'])
        self.assertIn('--disable-auto-update', argv)
        self.assertNotIn('--force', argv)
        checker = (output / 'payload/controller_checks.py').read_text()
        self.assertIn("('hpc_nsjail_guest', 'cpu_srt_guest')", checker)
        self.assertNotIn("adapter_code_root') != '/user", checker)
        self.assertIn('deadline = time.monotonic() + plan["limits"]["model_seconds"]', (output / 'payload/guest_guardian.py').read_text())

    def test_new_output_and_nonoverlapping_roles_are_required(self):
        source, spec = self.task('codex')
        with self.assertRaises(FileExistsError):
            prepare_hpc(source, self.root)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            prepare_hpc(source, Path(spec['input_directory']) / 'generated')
        with self.assertRaisesRegex(ValueError, 'parent'):
            prepare_hpc(source, self.root / 'missing-parent' / 'new')

    def test_manifest_covers_user_file_named_review_and_default_cursor(self):
        source, task = self.task('cursor', 'default-cursor', None, 37)
        (Path(task['input_directory']) / 'review.json').write_text('{"ordinary_public_data":true}')
        output = self.root / 'default-cursor-package'
        prepare_hpc(source, output)
        plan = json.loads((output / 'payload/launch-plan.json').read_text())
        self.assertIsNone(plan['client']['model'])
        self.assertEqual(plan['limits']['model_seconds'], 37)
        before = package_manifest(output)
        (output / 'payload/data/task/review.json').write_text('{"ordinary_public_data":false}')
        self.assertNotEqual(package_manifest(output), before)

    def test_known_account_is_rejected_before_prompt_read(self):
        source, spec = self.task('codex')
        runtime = {'outer_backend': 'hpc_nsjail_guest', 'runtime_descriptor': {'normal_account_source': spec['prompt_file']}}
        original = Path.read_bytes
        def guarded(path):
            if path == Path(spec['prompt_file']):
                raise AssertionError('Credential-shaped selected path must not be read')
            return original(path)
        with patch.object(Path, 'read_bytes', guarded), self.assertRaisesRegex(ValueError, 'account source'):
            prepare_hpc(source, self.root / 'blocked', planned_runtime=runtime)
        runtime['runtime_descriptor']['normal_account_source'] = str(source)
        with self.assertRaisesRegex(ValueError, 'account source'):
            prepare_hpc(source, self.root / 'blocked2', planned_runtime=runtime)

    def test_invalid_model_backend_and_root_tree_rejected(self):
        for i, model in enumerate(('-override', 'two models', 'bad\x00id')):
            source, _ = self.task('codex', 'bad' + str(i), model)
            with self.assertRaises(ValueError):
                prepare_hpc(source, self.root / ('bad-package-' + str(i)))
        source, spec = self.task('cursor', 'other', None)
        with self.assertRaises(ValueError):
            prepare_hpc(source, self.root / 'invalid-backend', planned_runtime={'outer_backend': 'host_unsandboxed', 'runtime_descriptor': {'x': 1}})
        spec['input_directory'] = str(Path(self.root.anchor))
        source.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, 'filesystem root'):
            prepare_hpc(source, self.root / 'root-tree')

    def test_verified_adapter_loads_its_own_safe_relative_package(self):
        base = self.root / 'maintained'
        pins = base / '_cursor/baseline'; pins.mkdir(parents=True)
        code = self.root / 'release'
        package = code / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox'; package.mkdir(parents=True)
        contents = {'__init__.py': '', 'policy.py': 'def parse_policy(*args): return "fixture-policy"\n',
            'nsjail.py': 'from .policy import parse_policy\ndef run_nsjail(*args): return parse_policy()\ndef _proxy_descendants(*args): return []\n'}
        for name, text in contents.items(): (package / name).write_text(text)
        (pins / 'adapter-release.json').write_text(json.dumps({'module_sha256': {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in contents}}))
        with patch.object(runner, 'BASE', base):
            execute, parse, descendants = runner.verified_adapter({'adapter_code_root': str(code)})
        self.assertEqual(execute(), 'fixture-policy')
        self.assertEqual(parse(), 'fixture-policy')
        self.assertEqual(descendants(), [])

    def test_generated_policy_uses_isolated_adapter_class_and_keeps_type_guard(self):
        source, _ = self.task('codex', 'policy-class', seconds=31)
        prepared = self.root / 'policy-package'
        prepare_hpc(source, prepared)
        package_root = Path(runner.__file__).resolve().parents[2]
        code = self.root / 'real-public-release'
        copied = code / 'simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox'
        copied.mkdir(parents=True)
        hashes = {}
        for path in package_root.glob('*.py'):
            data = path.read_bytes()
            (copied / path.name).write_bytes(data)
            hashes[path.name] = hashlib.sha256(data).hexdigest()
        fixture = self.root / 'manifest-fixture'
        pins = fixture / '_cursor/baseline'; pins.mkdir(parents=True)
        (pins / 'adapter-release.json').write_text(json.dumps({'module_sha256': hashes}))
        with patch.object(runner, 'BASE', fixture):
            original, parse, _ = runner.verified_adapter({'adapter_code_root': str(code)})
        work = self.root / 'policy-work'; work.mkdir()
        tree = ast.parse((prepared / 'payload/remote_payload.py').read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id in ('parse_policy', 'policy') for target in node.targets)]
        self.assertEqual(len(nodes), 2)
        namespace = {'PAIR_OBSERVED_RUN_NSJAIL': types.SimpleNamespace(parse_policy=parse),
                     'root': self.root, 'mounts': [{'source': str(work), 'target': '/work', 'access': 'write'}]}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<actual-generated-public-policy>', 'exec'), namespace)
        check = original.__globals__['_check_policy']
        check(namespace['policy'])
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy as canonical_parse
        wrong_class = canonical_parse({'schema_version': 1, 'mounts': namespace['mounts'], 'cwd': '/work'}, self.root)
        with self.assertRaises(TypeError):
            check(wrong_class)


if __name__ == '__main__':
    unittest.main(verbosity=2)
