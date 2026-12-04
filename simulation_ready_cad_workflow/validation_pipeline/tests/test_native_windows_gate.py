"""Exercise the public dispatch and persisted run state without launching workers or authored code."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import Mock, patch

from ..cold_start.worker import CodexCliWorker
from ..slim_harness import bench, bench_batch, bench_setup, cli, execution, execution_profile, host_mode, modes, run_hooks
from ..slim_harness.sandbox_binding import bind_worker


class NativeWindowsGateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.enterContext(patch.dict(os.environ, {"FUNCAD_HOME": str(self.root / "install")}))
        os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
        self.enterContext(patch.object(host_mode, "native_windows", return_value=True))
        self.enterContext(patch.object(cli, "create_worker", side_effect=AssertionError("no worker may start")))
        self.enterContext(patch(cli.__package__ + ".construction_supervisor.supervise_project",
                               side_effect=AssertionError("no supervisor may start")))

    def refused(self, *args):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as raised:
            cli.main(["--workspace", str(self.root), *map(str, args)])
        self.assertNotEqual(raised.exception.code, 0)
        self.assertIn(host_mode.BENCHMARK_REFUSAL, errors.getvalue())
        self.assertNotIn(host_mode.UNSANDBOXED_NOTE, errors.getvalue())

    def test_cli_imports_without_fcntl_and_refuses_a_bench_run(self):
        code = textwrap.dedent("""
            import sys
            from unittest.mock import patch
            from simulation_ready_cad_workflow.validation_pipeline.slim_harness import host_mode
            sys.modules["fcntl"] = None
            with patch.object(host_mode, "native_windows", return_value=True):
                from simulation_ready_cad_workflow.validation_pipeline.slim_harness import cli
                try:
                    cli.main(["create", "--help"])
                except SystemExit as exit:
                    assert exit.code == 0
                cli.main(["bench", "run", "-a", "codex", "-o", sys.argv[1]])
            """)
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(self.root / "out")],
                                cwd=cli.CODE_ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--project", result.stdout)
        self.assertIn(host_mode.BENCHMARK_REFUSAL, result.stderr)
        self.assertFalse((self.root / "out").exists())

    def test_formal_compute_stays_required_on_linux_and_configured_windows(self):
        with patch.object(execution, "find_spec", return_value=object()), \
                patch.object(execution_profile, "LOCAL_EXECUTION_ALLOWED", True):
            with patch.object(host_mode, "native_windows", return_value=False):
                self.assertTrue(execution.formal_sandbox_required(self.root))
            self.assertFalse(execution.formal_sandbox_required(self.root))
            config = self.root / host_mode.WORKSPACE_SANDBOX_CONFIG
            config.parent.mkdir(parents=True)
            config.touch()
            self.assertEqual(execution.mode(self.root), "formal")
            with patch(execution._FORMAL_COMPUTE + ".run_compute", return_value="sandbox") as formal:
                result = execution.run_compute(["python"], workspace=self.root, project=self.root / "p",
                                               inputs=[], outputs=[], timeout_seconds=1)
            self.assertEqual(result, "sandbox")
            self.assertEqual(formal.call_args.kwargs["workspace"], self.root)

    def test_unconfigured_windows_runs_the_plain_bounded_command(self):
        with patch.object(execution_profile, "LOCAL_EXECUTION_ALLOWED", False):
            runner = Mock(return_value="local")
            result = execution.run_compute(["python"], workspace=self.root, project=self.root / "p",
                                           inputs=[], outputs=[], timeout_seconds=3, runner=runner)
            self.assertEqual(result, "local")
            self.assertEqual(runner.call_args.kwargs["cwd"], self.root)
            self.assertEqual(runner.call_args.kwargs["timeout_seconds"], 3)
            self.assertEqual(execution.mode(self.root), "local")
            worker = CodexCliWorker()
            self.assertIs(bind_worker(worker, self.root, self.root / "p", "author"), worker)
            self.assertIsNone(getattr(worker, "benchmark_sandbox_context", None))

    def test_bench_commands_refuse_before_setup_or_dispatch(self):
        with patch.object(bench_setup, "apply_environment") as apply, patch.object(bench_setup, "run_setup") as setup:
            for args in [
                ("run", "-a", "oracle", "-o", self.root / "output"),
                ("batch", "-a", "codex", "-o", self.root / "output"),
                ("_task", "--task", "25", "--project", "t25"),
                ("result", "t25"), ("status", self.root),
                ("report", self.root, "--organization", "Lab"),
                ("replay", self.root), ("submit", self.root, "-o", self.root / "submission"),
                ("setup", "--benchmark", "checkout"), ("setup", "--evaluation-only"),
            ]:
                with self.subTest(command=args):
                    self.refused("bench", *args)
            apply.assert_not_called()
            setup.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])
        with patch.object(bench_setup, "run_setup", return_value=({}, 0)), \
                patch.object(bench_setup, "run_doctor", return_value=({}, 0)), redirect_stdout(io.StringIO()):
            for verb in ("setup", "doctor"):
                self.assertEqual(cli.main(["--workspace", str(self.root), "bench", verb]), 0)

    def test_python_bench_entry_points_refuse_before_reading_data(self):
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            bench.run(self.root, "BM25", start=Mock())
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            bench_batch.run(self.root, agent="oracle", launch=Mock())
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            bench_batch.submit(self.root, self.root / "submission")
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            bench.replay(self.root, self.root / "absent")

    def test_configured_windows_still_refuses_explicitly_local_evaluation(self):
        with patch.dict(os.environ, {"CADHARNESS_SANDBOX_CONFIG": str(self.root / "selected.json")}), \
                patch.object(bench_setup, "run_setup") as setup:
            self.refused("bench", "setup", "--evaluation-only")
            self.refused("bench", "run", "-a", "codex", "-o", self.root / "output")
            self.refused("create", "--project", "trial", "--mode", "benchmark", "--template", "BM25")
            setup.assert_not_called()

    def test_default_batch_concurrency_when_sysconf_is_unavailable(self):
        with patch.object(os, "sysconf", side_effect=AttributeError, create=True):
            self.assertEqual(bench_batch.recommended_jobs(), 1)

    def test_draft_tools_refuse_a_submitted_design_and_a_reference_model(self):
        task = self.root / "submission/tasks/task-25"
        (task / "binding").mkdir(parents=True)
        (task / "binding/binding.py").touch()
        self.refused("check", task / "design/scene.json")
        from ..slim_harness import author_tools
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            author_tools.run_tool("simulate", task / "design/scene.json", workspace=self.root)
        self.refused("check", self.root / "benchmark_templates/reference_models/W11/design/scene.json")
        self.assertFalse((self.root / ".runtime_runs").exists())

    def test_explicit_benchmark_inputs_and_run_directory_are_refused(self):
        create = ("create", "--project", "candidate")
        prompts = self.root / "benchmark_templates/prompts"
        prompts.mkdir(parents=True)
        (prompts / "BM25.txt").write_text("Registered task.\n", encoding="utf-8")
        (prompts / "catalog.json").write_text(json.dumps({"families": [{"prompt_file": "prompts/BM25.txt"}]}))
        (self.root / "benchmark_templates/families").mkdir()
        self.assertEqual(modes.available_modes(self.root), ("free",))
        self.refused("prompt", "BM25")
        self.refused(*create, "--mode", "benchmark", "--template", "BM25")
        self.refused(*create, "--mode", "custom", "--template", "BM25", "--custom-config", "absent")
        self.refused(*create, "--mode", "free", "--task", prompts / "BM25.txt")
        self.refused(*create, "--mode", "free", "--task", self.root / "benchmark_templates/tasks.json")
        with patch.object(run_hooks, "find_spec", return_value=None) as archive_lookup:
            self.refused(*create, "--mode", "free", "--brief", "Registered task.")
            archive_lookup.assert_not_called()
        data = self.root / "separate-data"
        with patch.dict(os.environ, {"FUNCADBENCH_DATA": str(data)}):
            for filename in ("tasks.json", "families/BM25.py", "requirements/BM25.json"):
                self.refused(*create, "--mode", "free", "--task", data / filename)
        (self.root / "bench.json").write_text(json.dumps({"benchmark": "FunCADBench"}))
        self.refused(*create, "--mode", "free", "--brief", "A slider.")
        self.assertFalse((self.root / ".runtime_runs").exists())

    def test_frozen_experiment_refuses_before_creation_and_on_resume(self):
        experiment = self.root / "my-frozen-experiment.json"
        for verb in ("create", "submit"):
            args = ["absent"] if verb == "submit" else []
            self.refused(verb, "--project", "frozen", "--experiment", experiment, "--brief", "Move.", *args)
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            cli.start(self.root, "frozen", "Move.", experiment_path=experiment)
        self.assertFalse((self.root / ".runtime_runs/projects").exists())

        project = self.root / ".runtime_runs/projects/frozen"
        project.mkdir(parents=True)
        workflow = project / "workflow.json"
        workflow.write_text('{"request":{"frozen_experiment_sha256":"fixture"}}', encoding="utf-8")
        self.refused("resume", "frozen")
        workflow.write_text('{"request":{}}', encoding="utf-8")
        (project / "frozen_experiment.json").write_text("{}", encoding="utf-8")
        self.refused("resume", "frozen")
        self.assertNotIn("isolation", json.loads(workflow.read_text(encoding="utf-8")))

    def test_existing_benchmark_cannot_be_resumed_or_run_by_draft_tools(self):
        path = self.root / ".runtime_runs/projects/t25"
        path.mkdir(parents=True)
        workflow = path / "workflow.json"
        workflow.write_text('{"request":{"mode":"benchmark"}}')
        with patch.object(run_hooks, "find_spec", return_value=None) as archive_lookup:
            with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
                cli.start(self.root, "t25", "Another slider.", mode="free")
            archive_lookup.assert_not_called()
        self.refused("resume", "t25")
        self.refused("_construction-execute", "--project", "t25")
        self.refused("simulate", path / "runs/r01/design/scene.json")
        runner = Mock()
        with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
            execution.run_compute(["python"], workspace=self.root, project=path,
                                  inputs=[], outputs=[], timeout_seconds=1, runner=runner)
        runner.assert_not_called()
        workflow.write_text('{"request":{}}')
        (path / "mode.json").write_text('{"mode":"custom","family":"BM25"}')
        self.refused("resume", "t25")
        self.assertNotIn("isolation", json.loads(workflow.read_text()))

    def test_resuming_an_existing_free_project_preserves_its_visual_restriction(self):
        project = self.root / ".runtime_runs/projects/restricted"
        project.mkdir(parents=True)
        workflow = project / "workflow.json"
        workflow.write_text('{"request":{"mode":"free","author_visual_policy":"worker_no_visuals_v1"}}')
        with self.assertRaisesRegex(ValueError, "requires the formal sandbox"):
            cli.resume_project(self.root, project)
        self.assertNotIn("isolation", json.loads(workflow.read_text()))

    def test_free_creation_marks_workflow_and_announces_once_on_start_and_resume(self):
        task = self.root / "examples/tasks/slider.md"
        task.parent.mkdir(parents=True)
        task.write_text("Build my slider.", encoding="utf-8")
        (self.root / "bench.json").write_text('{"timings":[]}')
        with patch.object(cli, "initialize_project", return_value={"status": "READY"}), redirect_stdout(io.StringIO()):
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertEqual(cli.main(["--workspace", str(self.root), "--tier", "medium", "create", "--project",
                                           "own", "--mode", "free", "--task", str(task)]), 0)
            self.assertEqual(errors.getvalue().splitlines(), [host_mode.UNSANDBOXED_NOTE])
            project = self.root / ".runtime_runs/projects/own"
            workflow = project / "workflow.json"
            state = json.loads(workflow.read_text(encoding="utf-8"))
            self.assertEqual(state.pop("isolation"), host_mode.run_marking(self.root))
            workflow.write_text(json.dumps(state), encoding="utf-8")  # an older project
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertEqual(cli.main(["--workspace", str(self.root), "resume", "own"]), 0)
                cli.resume_project(self.root, project, in_process=True)
            self.assertEqual(errors.getvalue().splitlines(), [host_mode.UNSANDBOXED_NOTE])
            self.assertEqual(json.loads(workflow.read_text(encoding="utf-8"))["isolation"], host_mode.run_marking(self.root))

    def test_configured_run_has_no_unsandboxed_marking_or_note(self):
        config = self.root / host_mode.WORKSPACE_SANDBOX_CONFIG
        config.parent.mkdir(parents=True)
        config.write_text("{}")
        with patch.object(cli, "initialize_project", return_value={"status": "READY"}), redirect_stderr(io.StringIO()) as errors:
            cli.start(self.root, "own", "Build my slider.", mode="free", construction=False)
        workflow = self.root / ".runtime_runs/projects/own/workflow.json"
        self.assertNotIn("isolation", json.loads(workflow.read_text(encoding="utf-8")))
        self.assertEqual(errors.getvalue(), "")

    def test_geometry_grants_follow_workspace_for_both_physics_launchers(self):
        from contextlib import nullcontext
        from ..runtime.bounded_subprocess import BoundedSubprocessResult
        from ..slim_harness.construction_limits import run_simulation_bounded
        from ..slim_harness.physics_invocation import run_physics_attempts

        config = self.root / host_mode.WORKSPACE_SANDBOX_CONFIG
        config.parent.mkdir(parents=True)
        config.touch()
        project = self.root / ".runtime_runs/projects/fixture"
        source = project / "runs/r01/design"
        geometry = {"bodies": [{"id": "fixture", "source_file": str(source / "part.step")}]}
        test = {"id": "fixture"}
        budget = Mock()
        budget.active.return_value = nullcontext()
        budget.limit.side_effect = lambda timeout: timeout
        stopped = BoundedSubprocessResult(1, b"", b"fixture")
        with patch(execution._FORMAL_COMPUTE + ".run_compute", return_value=stopped) as compute:
            run_physics_attempts(workspace=self.root, project=project, folder=project / "physics",
                                 scene=geometry, test=test, chrono_python="fixture", budget=budget, timeout_seconds=2)
            run_simulation_bounded(["fixture", str(project / "request.json")], scene={}, test=test,
                                   geometry=geometry, policy={}, cwd=source,
                                   history_dir=project / "construction-simulations")
        self.assertEqual(compute.call_count, 2)
        for call in compute.call_args_list:
            self.assertIn(source, call.kwargs["inputs"])
            self.assertEqual(call.kwargs["workspace"], self.root)

    def test_policy_prefix_and_budget_arguments_are_literal_powershell_paths(self):
        from ..slim_harness import construction, project_isolation
        from ..slim_harness.construction_budget import BudgetConfig, initialize_budget

        workspace = self.root / "user's workspace & files"
        project = cli.create_project(workspace, "foot's base", "Build a foot.")
        initialize_budget(project, BudgetConfig(hours=1))
        (workspace / ".runtime_runs/python_deps").mkdir()
        with patch.object(project_isolation, "CODE_ROOT", Path("harness's files")), \
                patch.object(sys, "executable", "exe's folder/python.exe"), patch.object(os, "pathsep", ";"):
            prompt = construction.policy_prompt(project)
        quoted_workspace = str(workspace).replace("'", "''")
        deps = str(workspace / ".runtime_runs/python_deps").replace("'", "''")
        self.assertIn(f"$env:PYTHONPATH='harness''s files;{deps}'; & 'exe''s folder/python.exe' -m "
                      f"simulation_ready_cad_workflow.validation_pipeline.slim_harness --workspace '{quoted_workspace}'", prompt)
        self.assertIn("budget status --project 'foot''s base'", prompt)
        config = workspace / host_mode.WORKSPACE_SANDBOX_CONFIG
        config.parent.mkdir(parents=True)
        config.touch()
        self.assertIn("`PYTHONPATH=", construction.policy_prompt(project))
