"""Harness timing contracts; synthetic processes, no client, network or account."""
import base64
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_benchmark_agent_launch as local_fixtures
from . import test_benchmark_remote_cpu_codex as cpu_fixtures
from ..benchmark_sandbox import agent
from ..benchmark_sandbox.agent_spec import load_agent_spec
from ..benchmark_sandbox.agents.runtime import compile_job, load_runtime_profile
from ..benchmark_sandbox.agents import codex_entry, cursor_entry, codex_inner, cursor_inner
from ..benchmark_sandbox.execution import HarnessControl
from ..benchmark_sandbox.remote.cpu import native_codex
from ..benchmark_sandbox.remote.cpu._native import inner as cpu_inner
from ..benchmark_sandbox.remote.cpu._native import controller


class HarnessOwnedTimingTests(unittest.TestCase):
    def retained_pipe_client(self, root):
        child = root / 'background.py'
        child.write_text('import os,signal,time\nfrom pathlib import Path\nsignal.signal(signal.SIGTERM,signal.SIG_IGN)\nPath(__file__).with_suffix(".ready").write_text("READY")\ntime.sleep(60)\n')
        parent = root / 'exiting_client.py'
        parent.write_text('import json,os,subprocess,sys,time\nfrom pathlib import Path\nroot=Path(__file__).parent\nchild=subprocess.Popen([sys.executable,str(root/"background.py")])\nwhile not (root/"background.ready").exists():time.sleep(.01)\n(root/"owned-processes.json").write_text(json.dumps({"leader":os.getpid(),"child":child.pid,"child_pgid":os.getpgid(child.pid)}))\n')
        return [sys.executable, str(parent)]

    def owned_child_live(self, pid):
        try:
            text = Path('/proc', str(pid), 'stat').read_text()
            return text[text.rfind(')') + 2:].split()[0] not in ('Z', 'X')
        except FileNotFoundError:
            return False

    def assert_retained_child_stopped(self, root):
        recorded = json.loads((root / 'owned-processes.json').read_text())
        self.assertEqual(recorded['child_pgid'], recorded['leader'])
        self.assertFalse(self.owned_child_live(recorded['child']))

    def emergency_owned_cleanup(self, root):
        path = root / 'owned-processes.json'
        if path.exists():
            recorded = json.loads(path.read_text())
            if self.owned_child_live(recorded['child']):
                os.killpg(recorded['leader'], signal.SIGKILL)

    def local_fixture(self):
        fixture = local_fixtures.AgentLaunchTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.compile()
        fixture.task['timeout_seconds'] = None
        (fixture.root / 'task.json').write_text(json.dumps(fixture.task))
        return fixture

    def test_null_local_config_requires_exact_control_before_staging(self):
        fixture = self.local_fixture()
        spec = load_agent_spec(fixture.root / 'task.json')
        runtime = load_runtime_profile(fixture.root / 'runtime.json', 'codex')
        cancel = threading.Event()
        for control, event in ((None, cancel), (HarnessControl(cancel), threading.Event())):
            with self.assertRaises(ValueError):
                compile_job(spec, runtime, fixture.root / 'new', harness_control=control, cancel_event=event)
        job = compile_job(spec, runtime, fixture.root / 'new', harness_control=HarnessControl(cancel), cancel_event=cancel)
        for field in ('authoring_timeout_seconds', 'outer_timeout_seconds', 'controller_timeout_seconds'):
            self.assertIsNone(job['config'][field])
        self.assertEqual(job['config']['startup_timeout_seconds'], 120)
        self.assertEqual(job['config']['timer_owner'], 'harness')
        self.assertNotIn('harness_control', json.dumps(job))
        self.assertFalse((fixture.root / 'new').exists())

    def test_null_local_launch_rejects_before_output_or_backend(self):
        fixture = self.local_fixture()
        output = fixture.root / 'not-created'
        with patch.object(agent, '_entry') as entry:
            with self.assertRaises(ValueError):
                agent.launch_agent(fixture.root / 'task.json', fixture.root / 'runtime.json', output)
        entry.assert_not_called()
        self.assertFalse(output.exists())

    def test_cpu_null_preparation_preserves_null_and_requires_control_before_stage(self):
        fixture = cpu_fixtures.NativeCpuCodexTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        bundle = fixture.root / 'null-bundle'
        native_codex.prepare_cpu_codex(fixture.task(seconds=None), bundle, planned_runtime=fixture.runtime)
        task = json.loads((bundle / 'task.json').read_text())
        config = native_codex._build_config(task, fixture.runtime, task['newremote_run_root'], [], {})
        for name in ('authoring_timeout_seconds', 'outer_timeout_seconds', 'controller_timeout_seconds'):
            self.assertIsNone(config[name])
        self.assertEqual(config['timer_owner'], 'harness')
        cancel = threading.Event()
        with patch.object(native_codex, '_canonical_boundaries', side_effect=RuntimeError('PUBLIC_STAGE_REACHED')) as stage:
            for control, event in ((None, cancel), (HarnessControl(cancel), threading.Event())):
                with self.assertRaises(ValueError):
                    native_codex._stage(bundle, fixture.runtime, harness_control=control, cancel_event=event)
            stage.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'PUBLIC_STAGE_REACHED'):
                native_codex._stage(bundle, fixture.runtime, harness_control=HarnessControl(cancel), cancel_event=cancel)

    def test_null_account_validity_is_only_bootstrap_and_numeric_cap_remains(self):
        encoded = base64.urlsafe_b64encode(json.dumps({'exp': 1700}).encode()).decode().rstrip('=')
        raw = json.dumps({'tokens': {'access_token': 'synthetic.' + encoded + '.synthetic'}}).encode()
        with patch.object(native_codex.time, 'time', return_value=1000):
            metadata, _ = native_codex._validate_authentication(raw, {}, None)
            self.assertEqual(metadata['validity_scope'], 'bootstrap_only')
            self.assertFalse(metadata['indefinite_authentication_claimed'])
            with self.assertRaises(ValueError):
                native_codex._validate_authentication(raw, {}, 200)

    @unittest.skipUnless(sys.platform == 'linux', 'Synthetic process cancellation is checked on CPU Linux')
    def test_both_codex_inner_loops_cancel_after_output_pipes_close(self):
        for module in (codex_inner, cpu_inner):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                cancel = threading.Event()
                trigger = threading.Timer(.25, cancel.set)
                trigger.start()
                try:
                    result = module.run_client([sys.executable, '-c',
                        'import os,sys,time;sys.stdin.buffer.read();os.close(1);os.close(2);time.sleep(60)'], b'PUBLIC',
                        environment=dict(os.environ), work=directory, home=directory, timeout=None,
                        validation_only=True, clock_domain={'kind': 'synthetic'}, cancel_event=cancel)
                finally:
                    trigger.cancel(); trigger.join()
                self.assertTrue(result['cancelled'])
                self.assertFalse(result['timed_out'])
                self.assertTrue(result['owned_child_stopped'])
                self.assertTrue(result['io_threads_stopped'])
                self.assertLess(result['wall_seconds'], 5)

    @unittest.skipUnless(sys.platform == 'linux', 'Synthetic smoke timer is checked on CPU Linux')
    def test_numeric_inner_smoke_timer_is_still_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            result = cpu_inner.run_client([sys.executable, '-c', 'import time;time.sleep(60)'], b'PUBLIC',
                environment=dict(os.environ), work=directory, home=directory, timeout=.15,
                validation_only=True, clock_domain={'kind': 'synthetic'})
        self.assertTrue(result['timed_out'])
        self.assertTrue(result['owned_child_stopped'])

    @unittest.skipUnless(sys.platform == 'linux', 'Owned descendant finalization is checked on CPU Linux')
    def test_codex_exit_with_background_pipe_holder_has_bounded_cleanup(self):
        for module in (codex_inner, cpu_inner):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                try:
                    result = module.run_client(self.retained_pipe_client(root), b'PUBLIC',
                        environment=dict(os.environ), work=directory, home=directory, timeout=None,
                        validation_only=True, clock_domain={'kind': 'synthetic'})
                    self.assertEqual(result['returncode'], 0)
                    self.assertTrue(result['cleanup_timed_out'])
                    self.assertFalse(result['timed_out'])
                    self.assertFalse(result['cancelled'])
                    self.assertEqual(result['error']['type'], 'TimeoutError')
                    self.assertTrue(result['io_threads_stopped'])
                    self.assertLess(result['wall_seconds'], 8)
                    self.assert_retained_child_stopped(root)
                finally:
                    self.emergency_owned_cleanup(root)

    @unittest.skipUnless(sys.platform == 'linux', 'Cursor loop descendant finalization is checked on CPU Linux')
    def test_cursor_exit_with_background_pipe_holder_has_bounded_cleanup(self):
        import agent_support
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            auth = root / 'private/cursor/auth.json'
            auth.parent.mkdir(parents=True)
            auth.write_text('{"synthetic":true}')
            config = {'work': directory, 'private_auth_root': str(root/'private'), 'client_state': str(root/'client-state'),
                      'case_file': str(root/'case.json'), 'source_clock_domain': {'kind':'synthetic'},
                      'validation_only': False, 'startup_timeout_seconds': 120, 'authoring_timeout_seconds': None}
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(config))
            observer = SimpleNamespace(open_seen=False, read_close_seen=False, write_close_seen=False,
                                       update=lambda: None, close=lambda: None)
            original_blocking = os.get_blocking(0)
            try:
                command = self.retained_pipe_client(root)
                with patch.dict(os.environ, {'HOME': directory}), \
                     patch.object(sys, 'argv', ['cursor_inner.py', 'run', str(config_path)]), \
                     patch.object(cursor_inner, 'prepare_controls', return_value={'passed':True}), \
                     patch.object(cursor_inner, 'SingleFileObservation', return_value=observer), \
                     patch.object(agent_support, 'cursor_command', return_value=command):
                    returned = cursor_inner.main()
                result = json.loads((root/'client-result.json').read_text())
                self.assertNotEqual(returned, 0)
                self.assertEqual(result['returncode'], 0)
                self.assertTrue(result['cleanup_timed_out'])
                self.assertFalse(result.get('cancelled',False))
                self.assertEqual(result['error']['type'], 'TimeoutError')
                self.assertTrue(result['io_threads_stopped'])
                self.assertLess(result['wall_seconds'], 8)
                self.assert_retained_child_stopped(root)
            finally:
                os.set_blocking(0, original_blocking)
                self.emergency_owned_cleanup(root)

    @unittest.skipUnless(sys.platform == 'linux', 'Transport observation fixture runs only on CPU Linux')
    def test_local_observers_cancel_closed_pipe_transport_without_deadline(self):
        real_spawn = subprocess.Popen
        for module in (codex_entry, cursor_entry):
            child = []
            clock = [0]
            def spawn(*_args, **_kwargs):
                process = real_spawn([sys.executable, '-c', 'import os,time;print(\'{"type":"ready","pre_model_ready":true}\',flush=True);os.close(1);os.close(2);time.sleep(60)'],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                child.append(process)
                return process
            def signal_owned(_config, kind):
                self.assertEqual(kind, 'cancel')
                child[0].terminate()
                return subprocess.CompletedProcess([], 0)
            cancel = threading.Event()
            trigger = threading.Timer(.25, cancel.set)
            config = {'timer_owner': 'harness', 'trusted_public': '/synthetic',
                      'runtime': {'distribution': 'unused-fixture', 'python_executable': sys.executable}}
            with self.subTest(module=module.__name__), patch.object(module.subprocess, 'Popen', side_effect=spawn), \
                    patch.object(module, '_signal', side_effect=signal_owned), \
                    patch.object(module, 'time', SimpleNamespace(monotonic=lambda: clock[0])):
                trigger.start()
                try:
                    result = module._invoke(config, 'run', data=None, release=threading.Event(), cancel=cancel,
                                            report=lambda _row: clock.__setitem__(0, 1000), timeout=None)
                finally:
                    trigger.cancel(); trigger.join()
                    if child and child[0].poll() is None: child[0].kill(); child[0].wait(timeout=2)
            self.assertTrue(result['io_threads_stopped'])
            self.assertIsNotNone(child[0].returncode)

    @unittest.skipUnless(sys.platform == 'linux', 'CPU controller observation fixture')
    def test_cpu_controller_keeps_cancel_polling_after_worker_pipes_close(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'worker.py').write_text('import os,sys,time\nfrom pathlib import Path\nprint(\'{"type":"ready","pre_model_ready":true}\',flush=True)\nos.close(1);os.close(2)\nwhile not (Path(sys.argv[2]).parent/"cancel").exists():time.sleep(.01)\n')
            config = {'controller_timeout_seconds': None, 'timer_owner': 'harness', 'trusted_public': directory,
                      'controller_root': directory, 'config_path': str(root / 'config.json'),
                      'runtime': {'python_executable': sys.executable}}
            cancel = threading.Event(); trigger = threading.Timer(.25, cancel.set); trigger.start()
            try:
                with patch.object(controller, 'time', SimpleNamespace(monotonic=lambda: 1000 if (root/'release').exists() else 0)):
                    result = controller.invoke(config, 'run', cancel_event=cancel)
            finally: trigger.cancel(); trigger.join()
            self.assertTrue(result['cancelled'])
            self.assertTrue(result['owned_worker_stopped'])
            self.assertTrue(result['io_threads_stopped'])
            self.assertIsNone(result['observation_error'])
            self.assertFalse(result['cleanup_confirmed'])


if __name__ == '__main__':
    unittest.main()
