"""Trusted profile contracts with disposable files and mocked launch adapters."""

import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import launch


class ProfileLaunchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.profile_path = self.root / "profile.json"
        for name in ("work", "public", "tools"):
            (self.root / name).mkdir()
        for name in ("nsjail", "tini", "node", "cli.js"):
            (self.root / "tools" / name).write_text("INERT_TEST_FILE", encoding="utf-8")
        self.document = {
            "schema_version": 1, "backend": "nsjail",
            "runtime": {"nsjail_executable": "tools/nsjail", "tini_executable": "tools/tini"},
            "mounts": [{"source": "work", "target": "/work", "access": "write"},
                       {"source": "public", "target": "/reference", "access": "read"}],
            "cwd": "/work", "env": {"PATH": "/selected/bin"}, "timeout_seconds": 12,
        }

    def write(self, document=None):
        self.profile_path.write_text(json.dumps(document or self.document), encoding="utf-8")
        return self.profile_path

    def test_paths_and_grants_are_exactly_the_selected_profile(self):
        profile = launch.load_profile(self.write())
        self.assertEqual([(mount.source, mount.target, mount.access) for mount in profile["policy"].mounts],
                         [(self.root / "work", "/work", "write"),
                          (self.root / "public", "/reference", "read")])
        self.assertEqual(profile["runtime"]["nsjail_executable"], str(self.root / "tools" / "nsjail"))
        self.assertEqual(dict(profile["policy"].env), {"PATH": "/selected/bin"})
        self.assertEqual(profile["allowed_domains"], [])
        self.assertEqual(profile["credentials"], {})
        self.assertIsNone(profile["provider_auth"])

    def test_offline_dispatch_does_not_import_host_credentials_or_proxy(self):
        self.write()
        with patch.dict(os.environ, {"FAKE_HOST_SECRET": "LOCAL_TEST_VALUE",
                                     "HTTPS_PROXY": "http://example.invalid:3128"}, clear=True), \
                patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail.run_nsjail",
                      return_value={"status": "fixture"}) as nsjail, \
                patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt.run_srt") as srt, \
                patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.provider_auth.prepare_codex_chatgpt_auth") as auth:
            result = launch.launch_profile(self.profile_path, ["/selected/agent", "argument"],
                                           self.root / "evidence", input_data=b"public task")
        self.assertEqual(result, {"status": "fixture"})
        nsjail.assert_called_once()
        srt.assert_not_called()
        auth.assert_not_called()
        self.assertEqual(nsjail.call_args.args[1:], (["/selected/agent", "argument"], self.root / "evidence"))
        self.assertEqual(nsjail.call_args.kwargs["input_data"], b"public task")
        self.assertEqual(nsjail.call_args.kwargs["credential_environment"], {})
        self.assertEqual(nsjail.call_args.kwargs["parent_proxy_environment"], {})
        self.assertEqual(dict(nsjail.call_args.args[0].env), {"PATH": "/selected/bin"})

    def test_selected_adapter_failure_never_falls_back(self):
        self.write()
        with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail.run_nsjail",
                   side_effect=RuntimeError("Selected capability unavailable")) as nsjail, \
                patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt.run_srt") as srt, \
                patch("subprocess.Popen") as process:
            with self.assertRaisesRegex(RuntimeError, "Selected capability unavailable"):
                launch.launch_profile(self.profile_path, ["/selected/agent"], self.root / "evidence")
        nsjail.assert_called_once()
        srt.assert_not_called()
        process.assert_not_called()

    def test_invalid_profile_stops_before_any_adapter(self):
        cases = [
            {"backend": None}, {"backend": []}, {"backend": {}}, {"backend": "automatic"},
            {"runtime": {"nsjail_executable": "tools/nsjail", "node_executable": "tools/node"}},
            {"network": {"allowed_domains": "example.invalid"}},
            {"network": {"inherit_parent_proxy": "yes"}},
            {"env": {"__CADHARNESS_CODEX_AUTH_TEMPLATE": "unexpected"}},
            {"provider_auth": {"kind": "codex_chatgpt", "source_file": None}},
            {"provider_auth": {"kind": "codex_chatgpt", "source_file": []}},
            {"provider_auth": {"kind": "codex_chatgpt", "source_file": 123}},
            {"unexpected": True},
        ]
        with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail.run_nsjail") as nsjail, \
                patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.srt.run_srt") as srt, \
                patch("subprocess.Popen") as process:
            for changes in cases:
                document = copy.deepcopy(self.document)
                document.update(changes)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    launch.launch_profile(self.write(document), ["/selected/agent"], self.root / "evidence")
        nsjail.assert_not_called()
        srt.assert_not_called()
        process.assert_not_called()

    def test_profile_cannot_be_editable_by_its_workload(self):
        self.document["mounts"] = [{"source": ".", "target": "/work", "access": "write"}]
        with patch("subprocess.Popen") as process, self.assertRaisesRegex(ValueError, "profile must remain outside"):
            launch.launch_profile(self.write(), ["/selected/agent"], self.root / "evidence")
        process.assert_not_called()

    def test_missing_requested_parent_proxy_fails_before_dispatch(self):
        self.document["network"] = {"inherit_parent_proxy": True}
        self.write()
        with patch.dict(os.environ, {}, clear=True), \
                patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail.run_nsjail") as nsjail, \
                self.assertRaisesRegex(ValueError, "parent proxy is not present"):
            launch.launch_profile(self.profile_path, ["/selected/agent"], self.root / "evidence")
        nsjail.assert_not_called()

    def test_explicit_offline_null_and_cancel_event_reach_the_selected_adapter(self):
        self.document["timeout_seconds"] = None
        cancel = threading.Event()
        with patch("simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.nsjail.run_nsjail",
                   return_value={"status": "fixture"}) as run:
            launch.launch_profile(self.write(), ["/bin/true"], self.root / "offline", cancel_event=cancel)
        self.assertIsNone(run.call_args.args[0].timeout_seconds)
        self.assertIs(run.call_args.kwargs["cancel_event"], cancel)

    def test_unbounded_online_profile_rejected_before_provider_reads(self):
        for changes in (
            {"network": {"allowed_domains": ["chatgpt.com"]}},
            {"network": {"inherit_parent_proxy": True}},
            {"credentials": {"files": [{"path": "/private/never-read"}]}},
            {"provider_auth": {"kind": "codex_chatgpt", "source_file": "absent-auth.json"}},
        ):
            document = {**self.document, "timeout_seconds": None, **changes}
            with self.subTest(changes=changes), patch(
                    "simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.provider_auth.prepare_codex_chatgpt_auth") as auth, \
                    patch.object(launch, "reject_credential_sources") as credential_scan, \
                    patch("subprocess.Popen") as process, \
                    self.assertRaisesRegex(ValueError, "only for offline"):
                launch.launch_profile(self.write(document), ["/bin/true"], self.root / "offline")
            auth.assert_not_called()
            credential_scan.assert_not_called()
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
