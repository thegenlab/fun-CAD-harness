"""Host isolation policy, independent of the machine running the tests."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ..slim_harness import host_mode


class HostModeTests(unittest.TestCase):
    def test_wsl_requires_a_linux_kernel_with_the_microsoft_release_marker(self):
        with patch.object(sys, "platform", "linux"):
            for release, expected in [("6.6-microsoft-standard-WSL2", True), ("4.4.0-Microsoft", True),
                                      ("6.6.36-WSL2", True),
                                      ("6.8.0-generic", False)]:
                with self.subTest(release=release), patch.object(Path, "read_text", return_value=release):
                    self.assertIs(host_mode.wsl(), expected)
                    self.assertFalse(host_mode.unsandboxed())
            with patch.object(Path, "read_text", side_effect=FileNotFoundError):
                self.assertFalse(host_mode.wsl())
        with patch.object(sys, "platform", "win32"), patch.object(Path, "read_text") as read:
            self.assertTrue(host_mode.native_windows())
            self.assertFalse(host_mode.wsl())
            read.assert_not_called()

    def test_all_native_windows_benchmarks_refuse_and_only_local_runs_get_the_marking(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), patch.object(sys, "platform", "win32"):
            workspace = Path(directory)
            os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
            self.assertFalse(host_mode.sandbox_configured(workspace))
            self.assertTrue(host_mode.unsandboxed(workspace))
            self.assertEqual(host_mode.run_marking(workspace), {
                "platform": "windows", "sandbox": "none", "note": host_mode.UNSANDBOXED_NOTE})
            with self.assertRaises(host_mode.BenchmarkNeedsSandbox) as raised:
                host_mode.refuse_benchmark(workspace)
            self.assertEqual(str(raised.exception), host_mode.BENCHMARK_REFUSAL)
            with patch.dict(os.environ, {"CADHARNESS_SANDBOX_CONFIG": str(workspace / "selected.json")}):
                self.assertTrue(host_mode.sandbox_configured(workspace))
                self.assertFalse(host_mode.unsandboxed(workspace))
                self.assertIsNone(host_mode.run_marking(workspace))
                with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
                    host_mode.refuse_benchmark(workspace)
            config = workspace / host_mode.WORKSPACE_SANDBOX_CONFIG
            config.parent.mkdir(parents=True)
            config.touch()
            self.assertTrue(host_mode.sandbox_configured(workspace))
            self.assertFalse(host_mode.unsandboxed(workspace))
            self.assertIsNone(host_mode.run_marking(workspace))
            with self.assertRaises(host_mode.BenchmarkNeedsSandbox):
                host_mode.refuse_benchmark(workspace)
            self.assertTrue(host_mode.unsandboxed(workspace / "another"))
