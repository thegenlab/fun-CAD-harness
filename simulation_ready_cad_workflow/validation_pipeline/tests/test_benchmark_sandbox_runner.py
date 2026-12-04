"""Launch-boundary regressions that never execute an untrusted host command."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ..benchmark_sandbox import runner
from ..benchmark_sandbox.policy import parse_policy


class RunnerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        for name in ("work", "reference", "runtime"):
            (self.root / name).mkdir()
        self.policy = parse_policy({
            "schema_version": 1,
            "mounts": [
                {"source": "work", "target": "/work", "access": "write"},
                {"source": "reference", "target": "/reference", "access": "read"},
                {"source": "runtime", "target": "/usr", "access": "read"},
            ],
            "cwd": "/work",
        }, self.root)

    def linux_preflight(self):
        """Reach Linux preflight on Windows without changing pathlib's platform."""
        stack = ExitStack()
        simulated_os = Mock(wraps=os)
        simulated_os.name = "posix"
        stack.enter_context(patch.object(runner, "os", simulated_os))
        stack.enter_context(patch.object(runner.platform, "system", return_value="Linux"))
        stack.enter_context(patch.object(runner.platform, "machine", return_value="x86_64"))
        stack.enter_context(patch.object(runner.shutil, "which", return_value="/usr/bin/bwrap"))
        return stack

    def assert_failed_before_launch(self, output, error_type):
        with patch.object(runner.subprocess, "Popen") as launch, \
                patch.object(runner.subprocess, "run") as fallback:
            result = runner.run_sandbox(self.policy, ["untrusted-command"], output)
        launch.assert_not_called()
        fallback.assert_not_called()
        self.assertEqual(result["status"], "launch_failed")
        self.assertIsNone(result["returncode"])
        self.assertEqual(result["error"]["type"], error_type)
        self.assertEqual(json.loads((output / "result.json").read_text(encoding="utf-8")), result)
        return result

    def test_controller_evidence_cannot_be_exposed_by_any_mount(self):
        for mount in self.policy.mounts:
            output = mount.source / "controller-evidence"
            with self.subTest(access=mount.access, target=mount.target), \
                    patch.object(runner.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(ValueError, "outside all mounted sources"):
                    runner.run_sandbox(self.policy, ["untrusted-command"], output)
                launch.assert_not_called()
                self.assertFalse(output.exists())

    def test_prototype_null_is_rejected_before_output_or_process_creation(self):
        output = self.root / "no-deadline"
        with patch.object(runner.subprocess, "Popen") as process, \
                self.assertRaisesRegex(ValueError, "Prototype backends require a finite"):
            runner.run_sandbox(replace(self.policy, timeout_seconds=None), ["/bin/true"], output)
        process.assert_not_called()
        self.assertFalse(output.exists())

    def test_invalid_argv_and_input_never_create_evidence_or_launch(self):
        for index, argv in enumerate(("shell command", [], (), [1], ["bad\0argument"])):
            output = self.root / ("bad-argv-%d" % index)
            with self.subTest(argv=argv), patch.object(runner.subprocess, "Popen") as launch:
                with self.assertRaises(ValueError):
                    runner.run_sandbox(self.policy, argv, output)
                launch.assert_not_called()
                self.assertFalse(output.exists())
        output = self.root / "bad-input"
        with self.assertRaises(TypeError):
            runner.run_sandbox(self.policy, ["untrusted-command"], output, input_data="not bytes")
        self.assertFalse(output.exists())

    def test_non_linux_has_no_native_execution_fallback(self):
        with patch.object(runner.platform, "system", return_value="Windows"):
            self.assert_failed_before_launch(self.root / "no-linux", "SandboxUnavailable")

    def test_missing_bubblewrap_has_no_host_execution_fallback(self):
        with self.linux_preflight(), patch.object(runner.shutil, "which", return_value=None):
            result = self.assert_failed_before_launch(self.root / "no-bwrap", "SandboxUnavailable")
        self.assertIn("bubblewrap", result["error"]["message"])

    def test_missing_seccomp_library_does_not_downgrade_network_isolation(self):
        with self.linux_preflight(), patch.object(runner.ctypes.util, "find_library", return_value=None):
            result = self.assert_failed_before_launch(self.root / "no-seccomp", "SandboxUnavailable")
        self.assertIn("libseccomp", result["error"]["message"])

    def test_source_symlink_swap_after_policy_validation_is_rejected(self):
        source = self.root / "work"
        original = self.root / "original-work"
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "canary.txt").write_text("UNCHANGED", encoding="utf-8")
        source.rename(original)
        try:
            source.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            self.skipTest("Directory symlinks unavailable: %s" % exc)
        with self.linux_preflight(), patch.object(runner, "_seccomp_filter") as seccomp:
            result = self.assert_failed_before_launch(self.root / "swapped-source", "ValueError")
            seccomp.assert_not_called()
        self.assertIn("changed since policy validation", result["error"]["message"])
        self.assertEqual((outside / "canary.txt").read_text(encoding="utf-8"), "UNCHANGED")

    def test_removed_source_is_rejected_before_filter_or_process_launch(self):
        (self.root / "work").rmdir()
        with self.linux_preflight(), patch.object(runner, "_seccomp_filter") as seccomp:
            self.assert_failed_before_launch(self.root / "removed-source", "FileNotFoundError")
            seccomp.assert_not_called()

    def test_launch_has_explicit_environment_and_closes_unapproved_descriptors(self):
        private = tempfile.TemporaryFile()
        self.addCleanup(private.close)
        private.write(b"FAKE_PRIVATE_DESCRIPTOR_CANARY")
        filter_file = tempfile.TemporaryFile()
        self.addCleanup(filter_file.close)
        filter_descriptor = filter_file.fileno()
        with self.linux_preflight(), \
                patch.dict(os.environ, {"PRIVATE_HOST_SENTINEL": "FAKE_ENV_CANARY"}), \
                patch.object(runner, "_seccomp_filter", return_value=filter_file), \
                patch.object(runner.subprocess, "Popen", side_effect=OSError("Synthetic launch failure")) as launch, \
                patch.object(runner.subprocess, "run") as fallback:
            result = runner.run_sandbox(self.policy, ["untrusted-command"], self.root / "launch-failure")
        self.assertEqual(launch.call_count, 1)
        fallback.assert_not_called()
        self.assertEqual(result["status"], "launch_failed")
        self.assertIsNone(result["returncode"])
        args, kwargs = launch.call_args
        self.assertEqual(kwargs["env"], {})
        self.assertTrue(kwargs["close_fds"])
        self.assertIn(filter_descriptor, kwargs["pass_fds"])
        self.assertNotIn(private.fileno(), kwargs["pass_fds"])
        self.assertEqual(kwargs["cwd"], "/")
        self.assertTrue(kwargs["start_new_session"])
        self.assertFalse(kwargs.get("shell", False))
        self.assertNotIn("FAKE_ENV_CANARY", args[0])

    def test_legacy_shared_network_or_root_bind_cannot_enter_launch_arguments(self):
        # This prevents accidentally substituting the older model-auth launcher,
        # which intentionally shared its network and had a different boundary.
        argv = runner._command(self.policy, ["program", "--bind", "/", "/"], 17, "/usr/bin/bwrap")
        separator = argv.index("--")
        options = argv[:separator]
        self.assertEqual(argv[separator + 1:], ["program", "--bind", "/", "/"])
        self.assertIn("--unshare-pid", options)
        self.assertIn("--unshare-net", options)
        self.assertIn("--die-with-parent", options)
        self.assertNotIn("--share-net", options)
        self.assertNotIn("--unshare-user-try", options)
        mounted = [(options[index], options[index + 1], options[index + 2])
                   for index, value in enumerate(options) if value in ("--bind", "--ro-bind")]
        self.assertEqual(set(mounted), {
            ("--bind", str(self.root / "work"), "/work"),
            ("--ro-bind", str(self.root / "reference"), "/reference"),
            ("--ro-bind", str(self.root / "runtime"), "/usr"),
        })
        self.assertEqual(options[options.index("--seccomp") + 1], "17")


if __name__ == "__main__":
    unittest.main()
