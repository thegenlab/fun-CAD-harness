"""Public CLI routing tests; no sandbox, network or agent process is started."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import signal
import threading
import unittest
from unittest.mock import ANY, patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import __main__ as cli


class SandboxCliTests(unittest.TestCase):
    def test_old_ambiguous_commands_fail_before_launch(self):
        with patch("subprocess.Popen") as process, patch.object(Path, "read_bytes") as read:
            for command in ("run", "verify", "wsl-verify"):
                with self.subTest(command=command), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        cli.main([command, "--output", "unused"])
                    self.assertEqual(raised.exception.code, 2)
            process.assert_not_called()
            read.assert_not_called()

    def test_launch_routes_only_to_explicit_profile(self):
        result = {"backend": "srt", "status": "completed", "returncode": 0,
                  "cleanup_confirmed": True, "wall_seconds": 1}
        with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.launch.launch_profile",
                   return_value=result) as launch, contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = cli.main(["launch", "--profile", "selected.json", "--output", "new-evidence",
                             "--", "selected-command", "argument"])
        self.assertEqual(code, 0)
        launch.assert_called_once_with(Path("selected.json"), ["selected-command", "argument"],
                                       Path("new-evidence"), input_data=None, cancel_event=ANY)
        self.assertEqual(json.loads(stdout.getvalue())["backend"], "srt")

    def test_zero_exit_does_not_hide_timeout_or_missing_cleanup(self):
        for status, cleanup in (("timeout", True), ("cancelled", True), ("completed", False)):
            with self.subTest(status=status, cleanup=cleanup), patch(
                    "simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.launch.launch_profile",
                    return_value={"status": status, "returncode": 0, "cleanup_confirmed": cleanup}), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = cli.main(["launch", "--profile", "selected.json", "--output", "new-evidence",
                                 "--", "selected-command"])
                self.assertEqual(code, 1)

    def test_cli_signal_handlers_request_cancellation_and_restore_prior_handlers(self):
        previous = object()
        with patch.object(cli.signal, "signal", return_value=previous) as register:
            with cli._cli_cancellation() as cancel:
                self.assertFalse(cancel.is_set())
                handlers = {call.args[0]: call.args[1] for call in register.call_args_list}
                self.assertEqual(set(handlers), {signal.SIGINT, signal.SIGTERM})
                handlers[signal.SIGTERM](signal.SIGTERM, None)
                self.assertTrue(cancel.is_set())
            self.assertEqual(register.call_args_list[-2].args, (signal.SIGINT, previous))
            self.assertEqual(register.call_args_list[-1].args, (signal.SIGTERM, previous))

    def test_non_main_thread_never_changes_global_signal_handlers(self):
        events = []

        def worker():
            with cli._cli_cancellation() as cancel:
                events.append(cancel)

        with patch.object(cli.signal, "signal") as register:
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
        register.assert_not_called()
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0].is_set())

    def test_profile_failure_does_not_fallback_to_prototype(self):
        with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.launch.launch_profile",
                   side_effect=ValueError("Unavailable selected backend")), \
                patch("subprocess.Popen") as process, contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = cli.main(["launch", "--profile", "selected.json", "--output", "new-evidence",
                             "--", "selected-command"])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(stderr.getvalue())["status"], "failed")
        process.assert_not_called()

    def test_prototype_verification_is_explicit(self):
        with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.verify.verify_sandbox",
                   return_value={"passed": False, "checks": []}) as verify, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["prototype-verify", "--output", "diagnostic-evidence"]), 1)
        verify.assert_called_once_with(Path("diagnostic-evidence"), backend="namespace")

    def test_diagnostic_child_command_still_reaches_its_backend(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import verify

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("fixtures", "reference", "attempts"):
                (root / name).mkdir()
            # Stop before any subprocess exists, then feed the captured argv
            # through the real parser with the actual execution backend mocked.
            with patch.object(verify.subprocess, "Popen", side_effect=RuntimeError("captured")) as process:
                with self.assertRaisesRegex(RuntimeError, "captured"):
                    verify._parent_cancellation_attempt(root, root / "fixtures", root / "reference",
                                                        root / "attempts", runtime_mounts=[])
            arguments = process.call_args.args[0][3:]
            policy = object()
            with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy.load_policy",
                       return_value=policy), patch(
                    "simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.runner.run_sandbox",
                    return_value={"status": "launch_failed"}) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(arguments), 1)
            self.assertIs(run.call_args.args[0], policy)


if __name__ == "__main__":
    unittest.main()
