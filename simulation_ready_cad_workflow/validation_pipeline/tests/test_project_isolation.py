import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from simulation_ready_cad_workflow.validation_pipeline.slim_harness import project_isolation as isolation

LIVE = os.name == 'posix' and hasattr(os, 'geteuid') and os.geteuid() == 0 and os.environ.get('CADHARNESS_ISOLATION_LIVE_TEST') == '1'


def section(root, **overrides):
    value = {'backend': 'unix_user', 'uid_range': [64000, 64099], 'private_root': str(root)}
    value.update(overrides)
    return value


class IsolationConfigTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.workspace = self.root / 'experiment' / 'workspace'
        self.workspace.mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_missing_section_keeps_the_existing_backend(self):
        config = self.workspace / '.runtime_runs/benchmark_sandbox/runtime.json'
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({'schema_version': 1, 'clients': {}}), encoding='utf-8')
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CADHARNESS_SANDBOX_CONFIG', None)
            self.assertIsNone(isolation.load(self.workspace))
            config.write_text(json.dumps({'schema_version': 1, 'isolation': section(self.root)}), encoding='utf-8')
            self.assertIsInstance(isolation.load(self.workspace), isolation.Isolation)

    def test_rejects_unsafe_configuration(self):
        cases = [
            section(self.root, extra=True),
            section(self.root, uid_range=[10, 20]),
            section(self.root, uid_range=[64000, True]),
            section(self.workspace / 'inner'),
            section(self.root, home_files={'codex': {'../auth.json': str(self.root / 'auth.json')}}),
            section(self.root, read_paths=['relative/path']),
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                isolation.Isolation(self.workspace, value)

    def test_code_root_cannot_be_the_private_workspace(self):
        with self.assertRaises(ValueError):
            isolation.Isolation(isolation.CODE_ROOT, section(isolation.CODE_ROOT.parent))

    def test_no_visual_guard_flags_precede_resume_and_reviewer_keeps_full_config(self):
        proof = self.root / 'proof.json'
        proof.write_text('{}', encoding='utf-8')
        configured = isolation.Isolation(self.workspace, section(self.root, native_visual_capability=str(proof)))
        output = self.root / 'turn'
        output.mkdir()
        home = self.root / 'home'
        home.mkdir()
        guard = output / '.visual-guard' / 'author-visual-guard'

        def place(holder, python):
            guard.mkdir(parents=True)
            for name in ('native_visual_hook.py', 'visual_policy.py', 'audit.jsonl'):
                (guard / name).write_text('', encoding='utf-8')
            return guard, 'hooks.PreToolUse=[]', ['--enable', 'hooks']

        def probe(codex, environment, directory):
            # The original client refuses to start when CODEX_HOME does not exist.
            self.assertTrue(Path(environment['CODEX_HOME']).is_dir())
            return {'binary_sha256': 'x'}

        turns = configured.turns(self.workspace / '.runtime_runs/projects/p', 'author', 'codex', 'worker_no_visuals_v1')
        launch = isolation.TurnLaunch(turns, 'cadhabc', 64000, home, self.root / 'tmp')
        client = str(Path(sys.executable).resolve())
        command = [client, 'exec', '--json', 'resume', 'session-1', '-']
        with mock.patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.native_visual_hook.place_guard', side_effect=place), \
             mock.patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.native_visual_hook.capability', side_effect=probe), \
             mock.patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.native_visual_hook.verify_proof') as verify, \
             mock.patch.object(isolation.os, 'chown', create=True), mock.patch.object(isolation.os, 'chmod'):
            changed = launch.codex_command(command, output, sys.executable)
        verify.assert_called_once()
        self.assertEqual(changed, [client, 'exec', '--json', '--enable', 'hooks', 'resume', 'session-1', '-'])
        self.assertEqual((home / '.codex/config.toml').read_text(encoding='utf-8'), 'hooks.PreToolUse=[]\n')
        self.assertEqual(launch.environment({})[isolation.ENV_VISUAL], 'worker_no_visuals_v1')

        reviewer = isolation.TurnLaunch(configured.turns(turns.project, 'reviewer', 'codex'), 'cadhabc', 64000, home, self.root / 'tmp')
        self.assertEqual(reviewer.codex_command(command, output, sys.executable), command)
        self.assertFalse((home / '.codex/config.toml').exists())
        self.assertNotIn(isolation.ENV_VISUAL, reviewer.environment({}))

    def test_no_visual_finish_rejects_commands_the_guard_did_not_observe(self):
        digests = {'binary_sha256': 'b', 'policy_sha256': 'p', 'hook_sha256': 'h'}
        proof = self.root / 'proof.json'
        proof.write_text(json.dumps(digests | {'native_denial_verified': True, 'ordinary_command_succeeded': True,
                                               'view_image_absent': True}), encoding='utf-8')
        configured = isolation.Isolation(self.workspace, section(self.root, native_visual_capability=str(proof)))
        turns = configured.turns(self.workspace / '.runtime_runs/projects/p', 'author', 'codex', 'worker_no_visuals_v1')
        output = self.root / 'turn'
        guard = output / '.visual-guard' / 'author-visual-guard'
        guard.mkdir(parents=True)
        (guard / 'capability.json').write_text(json.dumps(digests | {'guard_configured': True}), encoding='utf-8')
        observed = {'decision': 'allow', 'tool_name': 'exec_command', 'tool_use_id': 'call-1'}
        (guard / 'audit.jsonl').write_text(json.dumps(observed) + '\n', encoding='utf-8')
        launch = isolation.TurnLaunch(turns, 'cadhabc', 64000, self.root, self.root)
        launch._visual_holder = output / '.visual-guard'
        command = {'type': 'item.completed', 'item': {'type': 'command_execution', 'id': 'item_1'}}
        (output / 'events.jsonl').write_text(json.dumps(command) + '\n', encoding='utf-8')
        self.assertTrue(launch.finish(output)['native_capability_verified'])
        unobserved = {'type': 'item.completed', 'item': {'type': 'command_execution', 'id': 'item_2'}}
        (output / 'events.jsonl').write_text('\n'.join(json.dumps(row) for row in (command, unobserved)) + '\n',
                                             encoding='utf-8')
        with self.assertRaises(ValueError):
            launch.finish(output)

    def test_no_visual_without_native_proof_refuses_launch(self):
        configured = isolation.Isolation(self.workspace, section(self.root))
        turns = configured.turns(self.workspace / '.runtime_runs/projects/p', 'author', 'codex', 'worker_no_visuals_v1')
        launch = isolation.TurnLaunch(turns, 'cadhabc', 64000, self.root, self.root)
        with self.assertRaises(RuntimeError):
            launch.codex_command(['codex', 'exec', '-'], self.root, sys.executable)

    def test_account_environment_drops_host_client_state_and_keeps_python_deps(self):
        dependencies = self.workspace / '.runtime_runs/python_deps'
        dependencies.mkdir(parents=True)
        configured = isolation.Isolation(self.workspace, section(self.root))
        self.assertIn(dependencies, configured.read_paths)
        home, tmp = self.root / 'home', self.root / 'tmp'
        environment = isolation._account_environment(
            {'CODEX_HOME': '/root/.codex', 'CADHARNESS_SANDBOX_CONFIG': '/x', 'PATH': '/bin'}, home, tmp,
            self.workspace, configured.python_path)
        self.assertNotIn('CODEX_HOME', environment)
        self.assertNotIn('CADHARNESS_SANDBOX_CONFIG', environment)
        self.assertEqual(environment['HOME'], str(home))
        self.assertEqual(environment['PYTHONPATH'], os.pathsep.join([str(isolation.CODE_ROOT), str(dependencies)]))
        self.assertEqual(environment[isolation.ENV_PROJECT], str(self.workspace.resolve()))

    def test_bound_context_selects_isolation_only_at_turn_time(self):
        config = self.root / 'trusted/runtime.json'
        config.parent.mkdir()
        context = {'workspace': str(self.workspace), 'project': str(self.workspace / '.runtime_runs/projects/p'),
                   'client': 'codex', 'role': 'author', 'config_path': str(config), 'author_visual_policy': 'full'}
        self.assertIsNone(isolation.turns_for(context))
        config.write_text(json.dumps({'schema_version': 1, 'clients': {}}), encoding='utf-8')
        self.assertIsNone(isolation.turns_for(context))
        config.write_text(json.dumps({'schema_version': 1, 'isolation': section(self.root)}), encoding='utf-8')
        turns = isolation.turns_for(context)
        self.assertEqual((turns.role, turns.client, turns.project.name), ('author', 'codex', 'p'))

    def test_sharing_skips_a_ledger_temporary_replaced_during_the_walk(self):
        project = self.workspace / '.runtime_runs/projects/p'
        project.mkdir(parents=True)
        (project / 'task.md').write_text('task', encoding='utf-8')
        (project / 'construction_budget.json.tmp').write_text('{}', encoding='utf-8')
        lstat = Path.lstat

        def replaced(path):
            if path.name.endswith('.tmp'):
                raise FileNotFoundError(path)
            return lstat(path)

        with mock.patch.object(Path, 'lstat', replaced), mock.patch.object(isolation.os, 'chown', create=True), \
             mock.patch.object(isolation.os, 'chmod') as chmod:
            isolation._share_tree(project, 64000)
        self.assertEqual([call.args[0].name for call in chmod.call_args_list], ['task.md'])


@unittest.skipUnless(LIVE, 'Live account test requires root and CADHARNESS_ISOLATION_LIVE_TEST=1')
class LiveIsolationTest(unittest.TestCase):
    """Creates real accounts in a temporary tree; run only on a disposable Linux host."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get('CADHARNESS_ISOLATION_LIVE_ROOT'))
        self.root = Path(self.temp.name).resolve()
        os.chmod(self.root, 0o755)
        self.workspace = self.root / 'experiment' / 'workspace'
        runtime = self.workspace / '.runtime_runs'
        self.projects = [runtime / 'projects' / name for name in ('alpha', 'beta')]
        for project in self.projects:
            (project / 'runs/r01/design').mkdir(parents=True)
            (project / 'runs/r01/design/model.py').write_text('secret = 1\n', encoding='utf-8')
        (runtime / 'hf_sync').mkdir()
        (runtime / 'hf_sync/record.json').write_text('{}', encoding='utf-8')
        (self.root / 'experiment/older_run').mkdir()
        (self.root / 'experiment/older_run/result.json').write_text('{}', encoding='utf-8')
        self.tool = self.root / 'runtime/bin'
        self.tool.mkdir(parents=True)
        (self.root / 'runtime/private_notes').mkdir()
        self.auth = self.root / 'auth.json'
        self.auth.write_text('{"token": "x"}', encoding='utf-8')
        for path in [self.root, *self.root.rglob('*')]:
            os.chmod(path, 0o755 if path.is_dir() else 0o644)
        self.isolation = isolation.Isolation(self.workspace, section(
            self.root, uid_range=[64100, 64199], read_paths=[str(self.tool)],
            home_files={'codex': {'.codex/auth.json': str(self.auth)}}))
        self.accounts = []

    def tearDown(self):
        for name in self.accounts:
            subprocess.run(['userdel', name], capture_output=True)
            subprocess.run(['groupdel', name], capture_output=True)
        self.temp.cleanup()

    def as_account(self, uid, *command):
        return subprocess.run(list(command), capture_output=True, text=True, user=uid, group=uid, extra_groups=[],
                              cwd='/', env={'PATH': '/usr/bin:/bin'})

    def test_projects_only_reach_their_own_files_and_the_runtime(self):
        launches = []
        for project in self.projects:
            launch = self.isolation.turns(project, 'author', 'codex').launch()
            self.accounts.append(launch.name)
            launches.append(launch)
        alpha, beta = launches
        self.assertNotEqual(alpha.uid, beta.uid)
        own = self.projects[0] / 'runs/r01/design'
        self.assertEqual(self.as_account(alpha.uid, 'cat', str(own / 'model.py')).returncode, 0)
        self.assertEqual(self.as_account(alpha.uid, 'sh', '-c', f'echo x > {own}/new.py').returncode, 0)
        self.assertEqual(self.as_account(alpha.uid, 'ls', str(self.tool)).returncode, 0)
        self.assertEqual(self.as_account(alpha.uid, 'cat', str(alpha.home / '.codex/auth.json')).returncode, 0)
        denied = [
            ('cat', str(self.projects[1] / 'runs/r01/design/model.py')),
            ('ls', str(self.projects[1])),
            ('ls', str(self.workspace / '.runtime_runs/projects')),
            ('ls', str(self.workspace)),
            ('ls', str(self.root)),
            ('cat', str(self.workspace / '.runtime_runs/hf_sync/record.json')),
            ('cat', str(self.root / 'experiment/older_run/result.json')),
            ('ls', str(self.root / 'runtime/private_notes')),
            ('cat', str(self.auth)),
            ('cat', str(beta.home / '.codex/auth.json')),
            ('sh', '-c', f'echo x > {self.projects[1]}/runs/r01/design/injected.py'),
        ]
        for command in denied:
            with self.subTest(command=command):
                self.assertNotEqual(self.as_account(alpha.uid, *command).returncode, 0)
        tools = self.workspace / '.runtime_runs/author_tools'
        made = self.as_account(alpha.uid, '/usr/bin/python3', '-c',
                               f'import tempfile;print(tempfile.mkdtemp(dir={str(tools)!r}))')
        self.assertEqual(made.returncode, 0, made.stderr)
        self.assertNotEqual(self.as_account(beta.uid, 'ls', made.stdout.strip()).returncode, 0)
        self.assertNotEqual(self.as_account(beta.uid, 'ls', str(tools)).returncode, 0)

    def test_root_created_files_stay_writable_for_the_project_account(self):
        project = self.projects[0]
        launch = self.isolation.turns(project, 'author', 'codex').launch()
        self.accounts.append(launch.name)
        later = project / 'runs/r02/design'
        later.mkdir(parents=True)
        (later / 'state.json').write_text('{}', encoding='utf-8')
        self.assertEqual(self.as_account(launch.uid, 'sh', '-c', f'echo 1 >> {later}/state.json && echo y > {later}/own.py').returncode, 0)
        from simulation_ready_cad_workflow.validation_pipeline.mechanism.io import write_json_atomic
        from simulation_ready_cad_workflow.validation_pipeline.slim_harness.construction_budget import _write
        write_json_atomic(project / 'workflow.json', {'revision': 2})
        _write(project / 'construction_budget.json', {'active_seconds': 1})
        for name in ('workflow.json', 'construction_budget.json'):
            with self.subTest(rewritten=name):
                self.assertEqual(self.as_account(launch.uid, 'cat', str(project / name)).returncode, 0)
        options = self.isolation.compute_options(project, {'PATH': '/usr/bin:/bin'})
        self.assertEqual(options['popen_options']['user'], launch.uid)
        result = subprocess.run(['id', '-u'], capture_output=True, text=True, env=options['env'], **options['popen_options'])
        self.assertEqual(result.stdout.strip(), str(launch.uid))


if __name__ == '__main__':
    unittest.main()
