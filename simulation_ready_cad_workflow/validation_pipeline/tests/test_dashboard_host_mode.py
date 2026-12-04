"""Host isolation in the launch, queue, monitor and run-detail interfaces."""

from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ..cold_start.provider_workers import DEFAULT_CLAUDE_MODEL
from ..dashboard import launcher, server as dashboard
from ..dashboard.i18n_catalog import canonical, load_catalog
from ..dashboard.live_workflow import read_live_project
from ..dashboard.render import UNSANDBOXED_NOTE_ZH, render_snapshot
from ..slim_harness import host_mode
from ..slim_harness.cli import create_project
from .test_dashboard_launch import AUTH, _call, _launch_server, _popen


class DashboardHostModeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
        self.enterContext(mock.patch.object(host_mode, "native_windows", return_value=True))

    def test_unsandboxed_pages_and_free_launch(self):
        with _launch_server(sandbox=False) as (root, server), _popen() as calls, mock.patch.object(launcher, "_checks", return_value={}):
            cli_dir = root / "agent tools"
            cli_dir.mkdir()
            exe = cli_dir / "claude.exe"
            exe.touch()
            setup = Path(os.environ["FUNCAD_HOME"]) / "setup.json"
            installation = json.loads(setup.read_text())
            installation["agents"]["claude-code"]["cli"] = str(exe)
            setup.write_text(json.dumps(installation))
            paths = ["/", "/runs", "/launch"]
            if dashboard.maintenance_routes:
                paths += ["/maintenance", "/maintenance/proposals"]
            for path in paths:
                status, page = _call(server, "GET", path)
                self.assertEqual(status, 200, path)
                self.assertIn('class="host-warning"', page["raw"], path)
                self.assertIn(UNSANDBOXED_NOTE_ZH, page["raw"], path)
            self.assertEqual(load_catalog()[canonical(UNSANDBOXED_NOTE_ZH)] + ".", host_mode.UNSANDBOXED_NOTE)
            self.assertIn('<aside class="host-warning"', render_snapshot({}, workspace=root))
            status, options = _call(server, "GET", "/api/launch/options")
            self.assertEqual((status, options["modes"], options["families"]), (200, ["free"], []))
            self.assertEqual(options["execution"]["mode"], "local")
            providers = {row["id"] for row in options["providers"]}
            self.assertIn("claude_code", providers)
            self.assertNotIn("claude", providers)
            status, result = _call(server, "POST", "/api/launch", {
                "mode": "free", "project": "demo", "task": "Build a linkage.", "provider": "claude_code"}, AUTH)
            self.assertEqual(status, 200, result)
            self.assertIn("claude_code", calls[0].argv)
            self.assertEqual(calls[0].kwargs["env"]["PATH"].split(os.pathsep)[0], str(cli_dir))
            self.assertNotIn("CADHARNESS_SANDBOX_CONFIG", calls[0].kwargs["env"])
            with mock.patch.dict(os.environ, {"CADHARNESS_SANDBOX_CONFIG": str(root / "wsl.json")}):
                self.assertNotIn('class="host-warning"', _call(server, "GET", "/")[1]["raw"])
                self.assertIn("claude", launcher._agents(root))

    def test_native_workspace_with_its_own_sandbox_offers_formal_free_creation(self):
        with _launch_server(sandbox=False) as (root, server), chdir(root / "installation"), \
                mock.patch.object(launcher, "_checks", return_value={}), _popen() as calls:
            config = root / host_mode.WORKSPACE_SANDBOX_CONFIG
            config.parent.mkdir()
            config.write_text("{}")
            status, options = _call(server, "GET", "/api/launch/options")
            self.assertEqual(status, 200, options)
            self.assertEqual((options["modes"], options["families"]), (["free"], []))
            self.assertEqual(options["execution"], {"mode": "formal", "error": None})
            providers = {row["id"]: row["default_model"] for row in options["providers"]}
            self.assertNotIn("claude_code", providers)
            self.assertEqual(providers["claude"], DEFAULT_CLAUDE_MODEL)
            status, result = _call(server, "POST", "/api/launch", {
                "mode": "free", "project": "demo", "task": "Build a linkage.", "provider": "claude"}, AUTH)
            self.assertEqual(status, 200, result)
            argv = calls[0].argv
            self.assertEqual(argv[argv.index("--worker-provider") + 1], "claude")
            self.assertEqual(argv[argv.index("--model") + 1], DEFAULT_CLAUDE_MODEL)

    def test_configured_native_workspace_hides_benchmark_and_frozen_resumes(self):
        with _launch_server() as (root, server), mock.patch.object(launcher, "_start") as start:
            project = create_project(root, "saved", "Build a machine.")
            for mode in ("benchmark", "custom", "free"):
                with self.subTest(mode=mode):
                    (project / "mode.json").write_text(json.dumps({"mode": mode}))
                    if mode == "free":
                        self.assertTrue(launcher.status(root, "saved")["can_resume"])
                        (project / "frozen_experiment.json").write_text("{}")
                    self.assertFalse(launcher.status(root, "saved")["can_resume"])
                    self.assertFalse(launcher.runs_overview(root)["runs"][0]["can_resume"])
                    status, error = _call(server, "POST", "/api/launch/resume", {"project": "saved"}, AUTH)
                    self.assertEqual((status, error["detail"]), (403, host_mode.BENCHMARK_REFUSAL))
            start.assert_not_called()

    def test_unsandboxed_benchmark_actions_are_refused_including_queued_and_resumed(self):
        with _launch_server(sandbox=False) as (root, server), mock.patch.object(launcher, "_start") as start:
            requests = [{"mode": "benchmark", "project": "p", "family": "BM01"},
                        {"mode": "custom", "project": "q", "family": "BM01", "custom": {"notes": "variant"}}]
            # A queue restored from Linux still passes through the host check when dispatched.
            with mock.patch.object(host_mode, "native_windows", return_value=False):
                launcher.enqueue(root, requests[0])
            item = launcher.advance_queue(root)
            self.assertEqual(item["status"], "failed")
            self.assertIn(host_mode.BENCHMARK_REFUSAL, item["error"])
            for body in requests:
                for route in ("/api/launch", "/api/launch/queue"):
                    status, error = _call(server, "POST", route, body, AUTH)
                    self.assertEqual((status, error["detail"]), (403, host_mode.BENCHMARK_REFUSAL))
            project = create_project(root, "saved", "Build a machine.")
            for mode in ("benchmark", "custom"):
                (project / "mode.json").write_text(json.dumps({"mode": mode}))
                self.assertFalse(launcher.status(root, "saved")["can_resume"])
                self.assertFalse(launcher.runs_overview(root)["runs"][0]["can_resume"])
                status, error = _call(server, "POST", "/api/launch/resume", {"project": "saved"}, AUTH)
                self.assertEqual((status, error["detail"]), (403, host_mode.BENCHMARK_REFUSAL))
            start.assert_not_called()
            (project / "mode.json").write_text('{"mode":"free"}')
            self.assertTrue(launcher.status(root, "saved")["can_resume"])

    def test_queued_claude_uses_the_dispatching_hosts_provider(self):
        for native in (True, False):
            with self.subTest(native=native), _launch_server(sandbox=False) as (root, server), _popen() as calls:
                saved = "claude" if native else "claude_code"
                current = "claude_code" if native else "claude"
                with mock.patch.object(host_mode, "native_windows", return_value=not native):
                    status, result = _call(server, "POST", "/api/launch/queue", {"project": "moved",
                        "mode": "free", "task": "Design a linkage.", "provider": saved, "reviewer_provider": saved}, AUTH)
                    self.assertEqual(status, 200, result)
                with mock.patch.object(host_mode, "native_windows", return_value=native):
                    self.assertEqual(launcher.advance_queue(root)["status"], "started")
                argv = calls[0].argv
                self.assertEqual(argv[argv.index("--worker-provider") + 1], current)
                self.assertEqual(argv[argv.index("--reviewer-provider") + 1], current)

    def test_badges_follow_the_saved_run_when_viewed_on_another_host(self):
        with _launch_server(sandbox=False) as (root, server), mock.patch.object(host_mode, "native_windows", return_value=False):
            project = create_project(root, "saved", "Build a machine.")
            state_file = project / "workflow.json"
            state = json.loads(state_file.read_text())
            for marking, expected in [(None, False), ("none", False), ({"sandbox": "full"}, False),
                                      ({"sandbox": "none", "platform": "windows"}, True)]:
                state_file.write_text(json.dumps({**state, "isolation": marking}))
                workflow = read_live_project(workspace_root=root, run_dir=project / "runs/r01")["live_workflow"]
                self.assertIs(workflow["unsandboxed"], expected)
                self.assertIs(launcher.runs_overview(root)["runs"][0]["unsandboxed"], expected)
            status, listing = _call(server, "GET", "/api/runs-overview")
            self.assertTrue(listing["runs"][0]["unsandboxed"])
            with mock.patch.object(server, "studio_preview", return_value={}):
                status, detail = _call(server, "GET", "/api/run?id=.runtime_runs/projects/saved/runs/r01")
            self.assertEqual(status, 200, detail)
            self.assertTrue(detail["live_workflow"]["unsandboxed"])
            self.assertNotIn('class="host-warning"', _call(server, "GET", "/")[1]["raw"])

    def test_wsl_startup_uses_assigned_port_and_base_path(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(host_mode, "wsl", return_value=True), \
                mock.patch.object(dashboard.DashboardServer, "serve_forever"), redirect_stdout(StringIO()) as output:
            root = Path(temporary)
            os.environ["FUNCAD_HOME"] = temporary
            dashboard.serve(workspace_root=root, runs_root=root / ".runtime_runs", host="127.0.0.1", port=0,
                            base_path="/harness")
            self.assertRegex(output.getvalue(), r"Dashboard: http://127\.0\.0\.1:([1-9]\d*)/harness/\n"
                             r"Open the dashboard in your Windows browser at http://localhost:\1/harness/")
