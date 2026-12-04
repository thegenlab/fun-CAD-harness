"""Native free creation at the worker and process boundaries, without live agents."""

import io
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from ..cold_start import cli_invocation, cursor_worker, provider_transport
from ..cold_start import worker as codex_worker
from ..cold_start.claude_code_worker import ClaudeCodeWorker
from ..cold_start.provider_workers import ClaudeCodeWorker as FormalClaudeCodeWorker
from ..cold_start.worker_factory import create_worker
from ..runtime import bounded_subprocess, plain_runner
from ..slim_harness import host_mode
from ..slim_harness.sandbox_binding import bind_worker
from .test_parallel_runtime import _ConstantProbe, _job, _manifest


class NativeWindowsAgents(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="agent test "))).resolve()
        self.enterContext(patch.dict(os.environ, {"CODEX_HOME": str(self.root / "codex-home"),
                                                  "FUNCAD_HOME": str(self.root)}))
        os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
        self.enterContext(patch.object(host_mode, "native_windows", return_value=True))

    def npm_shim(self, name, entry):
        shim = self.root / (name + ".cmd")
        target = self.root / "node_modules" / name / entry
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        relative = PureWindowsPath(target.relative_to(self.root))
        shim.write_text(f'@"%_prog%" "%dp0%\\{relative}" %*', encoding="utf-8")
        return shim, target

    def test_npm_shim_preserves_literal_arguments(self):
        args = ["-p", 'gear & 50% "quoted"\nsecond line']
        for name, entry in (("codex", "codex.js"), ("claude", "cli.js"), ("kimi", "kimi.exe")):
            with self.subTest(name=name):
                shim, target = self.npm_shim(name, entry)
                node = str(self.root / "node.exe")
                lookup = {name: str(shim), "node.exe": node}
                with patch.object(cli_invocation.shutil, "which", side_effect=lookup.get):
                    command = cli_invocation.cli_command([name, *args])
                self.assertEqual(command, ([node] if entry.endswith(".js") else []) + [str(target), *args])

    def test_powershell_npm_shim_preserves_json_schema_by_launching_node(self):
        shim, target = self.npm_shim("claude", "cli.js")
        script = shim.with_suffix(".ps1")
        script.touch()
        node = str(self.root / "node.exe")
        args = ["--json-schema", '{"type":"object","title":"A & B"}']
        with patch.object(cli_invocation.shutil, "which", side_effect={"node.exe": node}.get):
            self.assertEqual(cli_invocation.cli_command([str(script), *args]), [node, str(target), *args])

    def test_explicit_batch_path_prefers_native_sibling(self):
        shim, _ = self.npm_shim("claude", "cli.js")
        exe = shim.with_suffix(".exe")
        exe.touch()
        for lookup in (str(shim), None):
            with self.subTest(lookup=lookup), patch.object(cli_invocation.shutil, "which", return_value=lookup):
                self.assertEqual(cli_invocation.cli_command([str(shim), "A & B"]), [str(exe), "A & B"])

    def test_unknown_batch_launcher_reports_how_to_select_a_cli(self):
        shim = self.root / "custom.cmd"
        shim.write_text("@echo off", encoding="utf-8")
        with patch.object(cli_invocation.shutil, "which", return_value=str(shim)):
            with self.assertRaisesRegex(FileNotFoundError, "Select the CLI executable"):
                cli_invocation.cli_command([str(shim), "--model", "two words"])

    def test_workers_use_the_installed_executables_or_the_explicit_override(self):
        paths = {name: str(self.root / "Agent CLIs" / (exe + ".cmd"))
                 for name, exe in (("codex", "codex"), ("claude-code", "claude"), ("kimi", "kimi"))}
        (self.root / "setup.json").write_text(json.dumps({"agents": {name: {"cli": path}
            for name, path in paths.items()}}), encoding="utf-8")
        for provider, agent in (("codex", "codex"), ("claude", "claude-code"), ("kimi_cli", "kimi")):
            with self.subTest(provider=provider):
                self.assertEqual(create_worker(provider, workspace=self.root).executable, paths[agent])
                for override in ("custom.exe", "codex"):
                    self.assertEqual(create_worker(provider, workspace=self.root, executable=override).executable, override)

    def test_configured_workspace_keeps_its_formal_claude_transport(self):
        configured = self.root / host_mode.WORKSPACE_SANDBOX_CONFIG
        configured.parent.mkdir(parents=True)
        configured.write_text("{}", encoding="utf-8")
        worker = create_worker("claude", workspace=self.root)
        self.assertIsInstance(worker, FormalClaudeCodeWorker)
        bind_worker(worker, self.root, self.root / "project", "author")
        self.assertEqual(worker.benchmark_sandbox_context["config_path"], str(configured))

    def test_direct_workers_receive_utf8_prompts_and_explicit_permissions(self):
        prompt = 'Make a gear & test "quoted" dimensions.\n' * 600
        answer = {"status": "ready", "summary": "gear", "issues": [], "evidence_paths": []}
        for provider in ("codex", "claude_code", "claude"):
            for readonly in (False, True):
                with self.subTest(provider=provider, readonly=readonly):
                    worker = create_worker(provider, workspace=self.root)
                    if provider != "codex":
                        self.assertIsInstance(worker, ClaudeCodeWorker)
                    role = "reviewer" if readonly else "author"
                    worker = bind_worker(worker, self.root, self.root / "project", role)
                    self.assertFalse(hasattr(worker, "benchmark_sandbox_context"))
                    exe = str(self.root / ("codex.exe" if provider == "codex" else "claude.exe"))
                    process = Mock(returncode=0, stdin=None, poll=Mock(return_value=0))

                    module = codex_worker if provider == "codex" else cursor_worker

                    def launch(argv, **options):
                        self.assertEqual(argv[0], exe)
                        self.assertTrue(options["creationflags"] & module.WINDOWS_CREATE_SUSPENDED)
                        self.assertEqual(options["stdin"].read().decode("utf-8").splitlines(), prompt.splitlines())
                        self.assertEqual(options["encoding"], "utf-8")
                        self.assertEqual(options["env"]["PYTHONUTF8"], "1")
                        self.assertEqual(options["env"]["PYTHONIOENCODING"], "utf-8")
                        self.assertFalse(options["shell"])
                        if provider == "codex":
                            self.assertEqual(argv[argv.index("--sandbox") + 1], "danger-full-access")
                            self.assertIn('approval_policy="never"', argv)
                            self.assertNotIn("--approve-for-me", argv)
                            Path(argv[argv.index("-o") + 1]).write_text(json.dumps(answer), encoding="utf-8")
                            event = {"type": "turn.completed"}
                        else:
                            self.assertEqual(argv[argv.index("--permission-mode") + 1],
                                             "dontAsk" if readonly else "bypassPermissions")
                            self.assertNotIn("--settings", argv)
                            if readonly:
                                self.assertEqual(argv[argv.index("--tools") + 1], "Read,Grep,Glob")
                            event = {"type": "result", "is_error": False, "structured_output": answer}
                        options["stdout"].write(json.dumps(event) + "\n")
                        return process

                    with patch.object(module, "os") as windows, \
                            patch.object(module, "ProcessContainment") as tree, \
                            patch.object(cli_invocation.shutil, "which", return_value=exe), \
                            patch.object(subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True), \
                            patch.object(subprocess, "Popen", side_effect=launch):
                        windows.name = "nt"
                        result = worker.run_turn(self.root, prompt, self.root / f"{provider}-{role}", 5, readonly=readonly)
                    tree.return_value.__enter__.return_value.attach_and_resume.assert_called_once_with(
                        process, max_job_memory_bytes=None)
                    tree.return_value.__exit__.assert_called_once()
                    self.assertEqual(result["summary"], answer["summary"])
                    process.communicate.assert_called_once_with(input=None, timeout=5)

    def test_kimi_transport_resolves_its_inner_cli_and_uses_print_permissions(self):
        shim, target = self.npm_shim("kimi", "kimi.exe")
        prompt = self.root / "prompt.txt"
        prompt.write_text('gear "x" & y', encoding="utf-8")
        request = {"executable": "kimi", "model": "k3", "prompt_path": str(prompt), "readonly": False}
        worker = bind_worker(create_worker("kimi"), self.root, self.root / "project", "author")
        self.assertFalse(hasattr(worker, "benchmark_sandbox_context"))
        child = Mock(stderr=io.StringIO())
        command = provider_transport.kimi_command(request)
        with patch.object(cli_invocation.shutil, "which", return_value=str(shim)), \
                patch.object(subprocess, "Popen", return_value=child) as launch:
            provider_transport._launch(command, str(self.root))
        self.assertEqual(launch.call_args.args[0], [str(target), "-m", "k3", "-p", 'gear "x" & y',
                                                   "--output-format", "stream-json"])
        self.assertEqual(launch.call_args.kwargs["encoding"], "utf-8")

    def test_cursor_direct_worker_refuses_before_cli_launch(self):
        worker = create_worker("cursor_cli")
        with patch.object(subprocess, "Popen") as launch, self.assertRaisesRegex(ValueError, "Cursor CLI.*WSL2"):
            worker.run_turn(self.root, "fixture", self.root / "cursor", 1)
        launch.assert_not_called()


class WindowsProcessCleanup(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "The WSL controller runs on Linux")
    def test_bounded_child_runs_from_staged_wsl_controller(self):
        from ..benchmark_sandbox.formal_compute_wsl import _controller_archive

        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            stdin = scratch / "stdin.bin"
            stdin.write_bytes(b"")
            staging = {"config": {"pair_root": "/fixture"}, "staging_mounts": [], "prompt_file": str(stdin)}
            data = _controller_archive({"staging": staging, "scratch": scratch, "job": {}})
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(scratch, filter="data")
            probe = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from simulation_ready_cad_workflow.validation_pipeline.runtime.bounded_subprocess "
                "import run_bounded_subprocess; "
                "result = run_bounded_subprocess([sys.executable, '-V'], timeout_seconds=5); "
                "assert result.returncode == 0 and result.stdout.startswith(b'Python ')"
            )
            subprocess.run([sys.executable, "-I", "-B", "-c", probe, str(scratch / "__controller/public-code")],
                           cwd=scratch, check=True, timeout=10)

    def test_taskkill_tree_failure_falls_back_to_owned_child(self):
        process = Mock(pid=123)
        with patch.object(bounded_subprocess.os, "name", "nt"), patch.object(subprocess, "run",
                side_effect=subprocess.CalledProcessError(1, "taskkill")) as kill_tree:
            bounded_subprocess._kill_process_group(process)
        self.assertEqual(kill_tree.call_args.args[0], ["taskkill", "/PID", "123", "/T", "/F"])
        process.kill.assert_called_once_with()

    @unittest.skipUnless(host_mode.native_windows(), "Requires Windows Job Objects")
    def test_native_queue_reaps_grandchild_holding_output_pipes(self):
        import psutil

        code = ("import subprocess,sys; from pathlib import Path; "
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']); "
                "Path('child.pid').write_text(str(child.pid))")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = plain_runner.PlainQueueRunner(_manifest(_job("sample", code, output="child.pid"),
                max_parallel_jobs=1), workspace_root=root, run_dir=root / "queue", probe=_ConstantProbe())
            result = runner.run()
            self.assertEqual(result["status"], "SUCCEEDED")
            pid = int((root / "child.pid").read_text(encoding="utf-8"))
            try:
                psutil.Process(pid).wait(timeout=1)
            except psutil.NoSuchProcess:
                pass

    def test_queue_attaches_suspended_worker_and_closes_job_after_parent_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = plain_runner.PlainQueueRunner(_manifest(_job("sample", "pass"), max_parallel_jobs=1),
                workspace_root=root, run_dir=root / "queue", probe=_ConstantProbe())
            process = Mock(pid=123, stdout=io.BytesIO(), stderr=io.BytesIO(), poll=Mock(return_value=0))
            # Keep pathlib and the test's file operations on the real filesystem.
            with patch.object(plain_runner, "os", wraps=os) as platform_os, \
                    patch.object(host_mode, "native_windows", return_value=True), \
                    patch.object(plain_runner, "ProcessContainment") as containment, \
                    patch.object(subprocess, "Popen", return_value=process) as launch:
                platform_os.name = "nt"
                result = runner.run()
            self.assertEqual(result["status"], "SUCCEEDED")
            self.assertFalse(launch.call_args.kwargs["start_new_session"])
            self.assertTrue(launch.call_args.kwargs["creationflags"] & plain_runner.WINDOWS_CREATE_SUSPENDED)
            self.assertEqual(launch.call_args.kwargs["env"]["PYTHONIOENCODING"], "utf-8")
            containment.return_value.attach_and_resume.assert_called_once_with(process, max_job_memory_bytes=None)
            containment.return_value.close.assert_called_once_with()


class ResumeClaudeTests(unittest.TestCase):
    def test_start_and_resume_select_both_workers_using_the_current_workspace(self):
        from contextlib import chdir, redirect_stderr
        from ..slim_harness import cli, modes, workflow

        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        local, configured = root / "local", root / "configured"
        local.mkdir()
        config = configured / host_mode.WORKSPACE_SANDBOX_CONFIG
        config.parent.mkdir(parents=True)
        config.write_text("{}", encoding="utf-8")
        self.enterContext(patch.dict(os.environ, {"FUNCAD_HOME": str(root / "empty")}))
        os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.object(host_mode, "native_windows", return_value=True))
        direct = self.enterContext(patch.object(ClaudeCodeWorker, "run_turn", return_value={"status": "ready"}))
        formal = self.enterContext(patch.object(FormalClaudeCodeWorker, "run_turn", return_value={"status": "ready"}))
        loop = self.enterContext(patch.object(workflow.SlimWorkflow, "run", autospec=True, return_value={"status": "READY"}))

        for workspace, cwd, kind, turn in ((local, configured, ClaudeCodeWorker, direct),
                                           (configured, local, FormalClaudeCodeWorker, formal)):
            with self.subTest(root=workspace), chdir(cwd):
                cli.start(workspace, "demo", "Make a foot.", mode="free", construction=False,
                          worker_provider="claude", reviewer_provider="claude")
                turn.assert_called_once()
                flow = loop.call_args.args[0]
                for worker in (flow.author, flow.reviewer):
                    self.assertIsInstance(worker, kind)
                    self.assertEqual(hasattr(worker, "benchmark_sandbox_context"), workspace == configured)
                default = modes.reviewer_request("codex", None, None, None, provider="claude", workspace=workspace)
                self.assertEqual(default["reviewer_model"], flow.reviewer.model)

        # Resume a local Windows project's saved direct names in WSL.
        with patch.object(host_mode, "native_windows", return_value=False):
            cli.resume_project(local, local / ".runtime_runs/projects/demo")
            flow = loop.call_args.args[0]
            for worker in (flow.author, flow.reviewer):
                self.assertIsInstance(worker, FormalClaudeCodeWorker)
                self.assertEqual(worker.benchmark_sandbox_context["client"], "claude")
        # A formal project's saved names also work when received on an unconfigured native host.
        config.unlink()
        cli.resume_project(configured, configured / ".runtime_runs/projects/demo")
        flow = loop.call_args.args[0]
        for worker in (flow.author, flow.reviewer):
            self.assertIsInstance(worker, ClaudeCodeWorker)
            self.assertFalse(hasattr(worker, "benchmark_sandbox_context"))
