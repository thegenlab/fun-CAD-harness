"""Pinned runtime, environment and lifecycle contracts for the NsJail adapter."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from ..benchmark_sandbox.policy import parse_policy
from ..benchmark_sandbox import nsjail
from ..benchmark_sandbox.execution import HarnessControl


class NsJailTests(unittest.TestCase):
    def test_harness_timing_keeps_runtime_capability_checks(self):
        cancel = threading.Event()
        data = self.data(); data['timeout_seconds'] = None
        with patch.object(nsjail.platform, 'system', return_value='Linux'), \
             patch.object(nsjail.os, 'name', 'posix'), \
             patch.object(nsjail.os, 'geteuid', return_value=0, create=True), \
             patch.object(nsjail, '_runtime', side_effect=RuntimeError('Public capability fixture')) as check, \
             patch.object(nsjail.subprocess, 'Popen') as spawn:
            result = nsjail.run_nsjail(self.policy(data), ['/bin/true'], self.root / 'harness-controlled',
                nsjail_executable=self.binary, tini_executable=self.tini,
                allowed_domains=['example.invalid'], cancel_event=cancel, harness_control=HarnessControl(cancel))
        check.assert_called_once()
        spawn.assert_not_called()
        self.assertEqual(result['timer_owner'], 'harness')
        self.assertIsNone(result['timeout_seconds'])
        self.assertEqual(result['status'], 'launch_failed')

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        for name in ("work", "reference", "runtime", "dependencies"):
            (self.root / name).mkdir()
        self.binary = self.root / "runtime/nsjail"
        self.tini = self.root / "runtime/tini"
        self.binary.write_bytes(b"AUDITED_NSJAIL_BINARY")
        self.tini.write_bytes(b"TRUSTED_TINI_BINARY")
        self.manifest = self.root / "runtime/nsjail-build.json"
        self.metadata = {"version": nsjail.NSJAIL_VERSION, "source_commit": nsjail.NSJAIL_COMMIT,
            "binary_sha256": hashlib.sha256(self.binary.read_bytes()).hexdigest(),
            "dependency_roots": [str(self.root / "dependencies")]}
        self.manifest.write_text(json.dumps(self.metadata), encoding="utf-8")

    def data(self):
        return {"schema_version": 1, "mounts": [
            {"source": "work", "target": "/work", "access": "write"},
            {"source": "reference", "target": "/reference", "access": "read"}], "cwd": "/work"}

    def policy(self, data=None):
        return parse_policy(self.data() if data is None else data, self.root)

    def load_runtime(self, policy=None):
        checked = subprocess.CompletedProcess([], 0, "tini version 0.18.0 - git.fec3683\n", "")
        with patch.object(nsjail.os, "access", return_value=True), \
                patch.object(nsjail.subprocess, "run", return_value=checked) as run:
            value = nsjail._runtime(policy or self.policy(), self.binary, self.tini)
        return value, run

    def test_verified_manifest_and_explicit_dependencies_bind_the_runtime(self):
        (binary, tini, environment, pins), called = self.load_runtime()
        self.assertEqual((binary, tini), (self.binary, self.tini))
        self.assertEqual(pins["nsjail_binary_sha256"], self.metadata["binary_sha256"])
        self.assertEqual(pins["tini_version"], "0.18.0")
        self.assertEqual(environment["LD_LIBRARY_PATH"], str(self.root / "dependencies"))
        self.assertEqual(set(environment), {"PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH"})
        called.assert_called_once()

    def test_missing_manifest_and_modified_binary_never_execute(self):
        self.manifest.unlink()
        with patch.object(nsjail.os, "access", return_value=True), patch.object(nsjail.subprocess, "run") as run:
            with self.assertRaises(FileNotFoundError):
                nsjail._runtime(self.policy(), self.binary, self.tini)
        run.assert_not_called()
        self.manifest.write_text(json.dumps(self.metadata), encoding="utf-8")
        self.binary.write_bytes(b"MODIFIED_BINARY")
        with patch.object(nsjail.os, "access", return_value=True), patch.object(nsjail.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "differs from its audited"):
                nsjail._runtime(self.policy(), self.binary, self.tini)
        run.assert_not_called()

    def test_wrong_release_or_dependency_root_is_rejected(self):
        self.manifest.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON object"):
            self.load_runtime()
        for key, value in (("version", "3.5"), ("source_commit", "unknown"),
                           ("dependency_roots", ["relative"]), ("dependency_roots", None)):
            with self.subTest(key=key):
                self.manifest.write_text(json.dumps({**self.metadata, key: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.load_runtime()

    def test_writable_sources_cannot_cover_runtime_or_dependency_roots(self):
        for source in ("runtime", "dependencies"):
            data = self.data()
            data["mounts"].append({"source": source, "target": "/mutable", "access": "write"})
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "trusted upstream"):
                self.load_runtime(self.policy(data))

    def test_reserved_launcher_and_writable_interpreter_are_rejected(self):
        for target in ("/__sandbox", "/__sandbox/bin", "/usr", "/usr/bin"):
            data = self.data()
            data["mounts"][0]["target"] = target
            data["cwd"] = target
            with self.subTest(target=target), self.assertRaises(ValueError):
                nsjail._check_policy(self.policy(data))

    def test_loader_environment_is_only_staged_for_post_barrier_workload(self):
        data = self.data()
        data["env"] = {"LD_PRELOAD": "/work/owned.so", "CUSTOM_VALUE": "literal value"}
        policy = self.policy(data)
        rootfs = self.root / "rootfs"
        rootfs.mkdir()
        with patch.object(nsjail.os, "chown", create=True), patch.object(Path, "chmod"):
            nsjail._stage_launch(rootfs, self.tini, policy)
        staged = rootfs / "__sandbox/environment.json"
        self.assertEqual(json.loads(staged.read_text(encoding="utf-8")), data["env"])
        argv = nsjail._arguments(policy, ["/usr/bin/python3", "-c", "print('work')"], self.binary, self.tini,
                                 rootfs, self.root / "seccomp.policy", b"READY\n")
        native_env = [argv[index + 1] for index, value in enumerate(argv[:-1]) if value == "--env"]
        self.assertFalse(any("LD_PRELOAD" in value or "CUSTOM_VALUE" in value for value in native_env))
        self.assertIn("/__sandbox/environment.json", argv)
        self.assertEqual((rootfs / "__sandbox/bin/tini").read_bytes(), self.tini.read_bytes())

    def test_upstream_argv_preserves_declared_resource_scope_and_nonroot_mapping(self):
        policy = self.policy()
        argv = nsjail._arguments(policy, ["/bin/true"], self.binary, self.tini,
            self.root / "rootfs", self.root / "seccomp.policy", b"READY\n")
        self.assertEqual(argv[:6], [str(self.tini), "-s", "-p", "SIGTERM", "--", str(self.binary)])
        for option in ("--disable_clone_newns", "--disable_proc", "--disable_rlimits"):
            self.assertIn(option, argv)
        self.assertEqual(argv[argv.index("--nice_level") + 1], "0")
        self.assertEqual(argv[argv.index("--user") + 1], "1000:65534:1")
        self.assertEqual(argv[argv.index("--group") + 1], "1000:65534:1")
        self.assertEqual(argv[argv.index("--chroot") + 1], ".")
        self.assertEqual(argv[argv.index("--cwd") + 1], policy.cwd)
        inner = argv.index("/__sandbox/bin/tini")
        self.assertEqual(argv[inner:inner + 4], ["/__sandbox/bin/tini", "-p", "SIGKILL", "--"])

    def test_policy_uses_kafel_names_and_allows_trusted_init_prctl(self):
        self.assertIn("mount, umount,", nsjail.SECCOMP_POLICY)
        self.assertIn("ERRNO(38) { clone3 }", nsjail.SECCOMP_POLICY)
        self.assertIn("(flags & 0x7e020080) != 0", nsjail.SECCOMP_POLICY)
        self.assertNotIn("prctl", nsjail.SECCOMP_POLICY)

    def test_seven_day_policy_keeps_a_finite_native_backstop(self):
        data = self.data()
        data["timeout_seconds"] = 604800
        policy = self.policy(data)
        argv = nsjail._arguments(policy, ["/bin/true"], self.binary, self.tini,
            self.root / "rootfs", self.root / "seccomp.policy", b"READY\n")
        self.assertEqual(policy.timeout_seconds, 604800)
        self.assertEqual(argv[argv.index("--time_limit") + 1], "604801")

    def test_explicit_null_disables_only_the_native_wall_backstop(self):
        data = self.data()
        data["timeout_seconds"] = None
        argv = nsjail._arguments(self.policy(data), ["/bin/true"], self.binary, self.tini,
            self.root / "rootfs", self.root / "seccomp.policy", b"READY\n")
        self.assertEqual(argv[argv.index("--time_limit") + 1], "0")
        self.assertIn("--seccomp_policy", argv)
        self.assertIn("--disable_proc", argv)
        self.assertEqual(argv[argv.index("--user") + 1], "1000:65534:1")

    def test_unbounded_online_run_fails_before_runtime_or_process_creation(self):
        data = self.data()
        data["timeout_seconds"] = None
        for options in ({"allowed_domains": ["example.invalid"]},
                        {"credential_rules": {"files": [{"path": "/private/never-read"}]}},
                        {"credential_environment": {"SYNTHETIC": "unused"}},
                        {"parent_proxy_environment": {"HTTPS_PROXY": "http://example.invalid"}},
                        {"proxy_runtime": {}}):
            with self.subTest(options=options), patch.object(nsjail, "_runtime") as runtime, \
                    patch.object(nsjail.subprocess, "Popen") as process, \
                    self.assertRaisesRegex(ValueError, "only for offline"):
                nsjail.run_nsjail(self.policy(data), ["/bin/true"], self.root / "unbounded-rejected",
                                 nsjail_executable=self.binary, tini_executable=self.tini, **options)
            runtime.assert_not_called()
            process.assert_not_called()
        self.assertFalse((self.root / "unbounded-rejected").exists())

    def test_zero_exit_never_overrides_timeout_interruption_or_failed_cleanup(self):
        for status in ("timeout", "cancelled", "interrupted", "output_limit", "launch_failed"):
            with self.subTest(status=status):
                self.assertEqual(nsjail._finished_status(status, 0, namespace_observed=True,
                    cleanup_confirmed=True), status)
        self.assertEqual(nsjail._finished_status("completed", 0, namespace_observed=True,
            cleanup_confirmed=False), "cleanup_failed")
        self.assertEqual(nsjail._finished_status("completed", 2, namespace_observed=True,
            cleanup_confirmed=True), "command_failed")
        self.assertEqual(nsjail._finished_status("completed", 0, namespace_observed=False,
            cleanup_confirmed=False), "launch_failed")

    def test_unsupported_host_keeps_failure_and_never_launches(self):
        with patch.object(nsjail.platform, "system", return_value="Windows"), \
                patch.object(nsjail, "_runtime") as runtime, patch.object(nsjail.subprocess, "Popen") as launch:
            result = nsjail.run_nsjail(self.policy(), ["/bin/true"], self.root / "result",
                nsjail_executable=self.binary, tini_executable=self.tini)
        self.assertEqual(result["status"], "launch_failed")
        self.assertFalse(result["source_writeback"])
        self.assertEqual(result["boundary"], "upstream_nsjail_snapshot")
        runtime.assert_not_called()
        launch.assert_not_called()

    def proxy_runtime(self):
        package = self.root / "node_modules/@anthropic-ai/sandbox-runtime"
        (package / "dist").mkdir(parents=True)
        (package / "vendor").mkdir()
        (package / "package.json").write_text(json.dumps({"name": "@anthropic-ai/sandbox-runtime",
            "version": nsjail.SRT_VERSION}), encoding="utf-8")
        (package / "dist/cli.js").write_text("UPSTREAM", encoding="utf-8")
        (package / "dist/sandbox").mkdir()
        (package / "dist/sandbox/sandbox-manager.js").write_text("getModelAuthPolicy: modelAuthHeaders.getPolicy", encoding="utf-8")
        (package / "dist/sandbox/model-auth-headers.mjs").write_text("strict-model-auth-headers-v1", encoding="utf-8")
        for name in ("node", "socat", "proxy_bridge.mjs"):
            (self.root / "runtime" / name).write_text("TRUSTED", encoding="utf-8")
        return {"node_executable": self.root / "runtime/node", "srt_entrypoint": package / "dist/cli.js",
            "proxy_bridge_script": self.root / "runtime/proxy_bridge.mjs", "socat_executable": self.root / "runtime/socat"}

    def test_network_or_credentials_require_explicit_proxy_runtime(self):
        self.assertIsNone(nsjail._online_configuration(self.policy(), (), None, None, None, self.tini))
        with self.assertRaisesRegex(ValueError, "complete explicit"):
            nsjail._online_configuration(self.policy(), ["api.example.test"], None, None, None, self.tini)
        with self.assertRaisesRegex(ValueError, "complete explicit"):
            nsjail._online_configuration(self.policy(), (), {"files": []}, None, {}, self.tini)

    def test_raw_credential_sources_are_rejected_before_snapshot_copy(self):
        runtime = self.proxy_runtime()
        raw = self.root / "work/auth.json"
        raw.write_text("REAL_FILE_SECRET", encoding="utf-8")
        rules = {"files": [{"path": str(raw), "mode": "mask", "injectHosts": ["api.example.test"]}]}
        with patch.object(nsjail.os, "access", return_value=True), self.assertRaisesRegex(ValueError, "outside all workload"):
            nsjail._online_configuration(self.policy(), ["api.example.test"], rules, None, runtime, self.tini)

    def test_tls_termination_is_only_requested_for_explicit_masking(self):
        runtime = self.proxy_runtime()
        rules = {"envVars": [{"name": "API_TOKEN", "mode": "mask", "injectHosts": ["api.example.test"]}]}
        with patch.object(nsjail.os, "access", return_value=True):
            opaque = nsjail._online_configuration(self.policy(), ["api.example.test"], None, None, runtime, self.tini)
            masked = nsjail._online_configuration(self.policy(), ["api.example.test"], rules,
                {"API_TOKEN": "FAKE_TEST_SECRET"}, runtime, self.tini)
            denied = nsjail._online_configuration(self.policy(), ["api.example.test"],
                {"envVars": [{"name": "UNUSED_TOKEN", "mode": "deny"}]}, None, runtime, self.tini)
        self.assertNotIn("tlsTerminate", opaque["settings"]["network"])
        self.assertNotIn("tlsTerminate", denied["settings"]["network"])
        self.assertEqual(masked["settings"]["network"]["tlsTerminate"], {})
        self.assertTrue(opaque["settings"]["network"]["strictAllowlist"])

    def test_opaque_proxy_keeps_client_trust_and_creates_no_ca_or_credential_shadow(self):
        data = self.data()
        data["env"] = {"SSL_CERT_FILE": "/usr/share/ca-certificates/ca.pem", "HTTP_PROXY": "http://wrong.invalid"}
        rootfs = self.root / "rootfs"; (rootfs / "__sandbox").mkdir(parents=True)
        descriptor = {"tls_terminated": False, "ca_cert_path": None, "guest_ca_path": None,
            "proxy_environment": {"HTTPS_PROXY": "http://srt:session@localhost:3128"},
            "masked_environment": {}, "masked_files": []}
        configuration = {"settings": {"network": {}}, "credentials": {}, "file_modes": {}}
        with patch.object(nsjail.os, "chown", create=True) as chown:
            overlay = nsjail._proxy_overlay(self.policy(data), descriptor, configuration, rootfs)
        self.assertEqual(overlay["SSL_CERT_FILE"], data["env"]["SSL_CERT_FILE"])
        self.assertEqual(overlay["HTTPS_PROXY"], "http://srt:session@127.0.0.1:3128")
        self.assertNotIn("HTTP_PROXY", overlay)
        self.assertFalse((rootfs / "__sandbox/proxy-ca.pem").exists())
        chown.assert_not_called()
        for replacement in ({"tls_terminated": True}, {"tls_terminated": None},
                {"ca_cert_path": "/unexpected.pem"}, {"guest_ca_path": "/unexpected.pem"},
                {"masked_environment": {"TOKEN": "FAKE"}}, {"masked_files": [{"target": "/auth"}]}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                nsjail._proxy_overlay(self.policy(), {**descriptor, **replacement}, configuration, rootfs)
        with self.assertRaisesRegex(ValueError, "TLS mode differs"):
            nsjail._proxy_overlay(self.policy(), descriptor,
                {**configuration, "settings": {"network": {"tlsTerminate": {}}}}, rootfs)

    def test_proxy_environment_overrides_user_routes_and_keeps_raw_values_out(self):
        data = self.data()
        data["env"] = {"HTTP_PROXY": "http://unapproved.invalid", "NO_PROXY": "*", "REMOVE_ME": "unused", "KEEP": "value"}
        rootfs = self.root / "rootfs"; (rootfs / "__sandbox").mkdir(parents=True)
        certificate = self.root / "ca.pem"
        certificate.write_text("-----BEGIN CERTIFICATE-----\nPUBLIC\n-----END CERTIFICATE-----\n", encoding="utf-8")
        shadow = self.root / "shadow.json"; shadow.write_text('{"token":"MASKED_TOKEN"}', encoding="utf-8")
        target = "/home/agent/.codex/auth.json"
        descriptor = {"tls_terminated": True,
            "masked_environment": {"API_TOKEN": "MASKED_TOKEN"}, "unset_environment": ["REMOVE_ME"],
            "proxy_environment": {"HTTP_PROXY": "http://user:capability@localhost:3128",
                "HTTPS_PROXY": "http://user:capability@localhost:3128",
                "ALL_PROXY": "http://user:capability@localhost:3128"},
            "ca_cert_path": str(certificate), "masked_files": [{"target": target, "source": str(shadow)}]}
        configuration = {"settings": {"network": {"tlsTerminate": {}}},
                         "credentials": {"API_TOKEN": "REAL_PROVIDER_SECRET"}, "declared_files": {target},
                         "file_modes": {target: "mask"}}
        with patch.object(nsjail.os, "chown", create=True) as chown, patch.object(Path, "chmod") as chmod:
            overlay = nsjail._proxy_overlay(self.policy(data), descriptor, configuration, rootfs)
        self.assertEqual(overlay["HTTP_PROXY"], "http://user:capability@127.0.0.1:3128")
        self.assertEqual(overlay["HTTPS_PROXY"], overlay["HTTP_PROXY"])
        self.assertEqual(overlay["API_TOKEN"], "MASKED_TOKEN")
        self.assertNotIn("REMOVE_ME", overlay)
        self.assertNotIn("NO_PROXY", overlay)
        self.assertNotIn("REAL_PROVIDER_SECRET", json.dumps(overlay))
        self.assertEqual((rootfs / target.lstrip("/")).read_bytes(), shadow.read_bytes())
        self.assertTrue(any(call.args == (0o1770,) for call in chmod.call_args_list))
        self.assertTrue(any(call.args[1:] == (0, 65534) for call in chown.call_args_list))

    def test_plaintext_proxy_output_and_original_credential_alias_fail(self):
        with self.assertRaisesRegex(ValueError, "plaintext"):
            nsjail._safe_proxy_data({"TOKEN": "REAL_SECRET_VALUE"}, {"TOKEN": "REAL_SECRET_VALUE"})
        rootfs = self.root / "rootfs"; (rootfs / "__sandbox").mkdir(parents=True)
        certificate = self.root / "ca.pem"; certificate.write_bytes(b"-----BEGIN CERTIFICATE-----\nPUBLIC")
        raw = self.root / "raw.json"; raw.write_bytes(b"REAL_FILE_SECRET")
        descriptor = {"tls_terminated": True, "proxy_environment": {"HTTPS_PROXY": "http://localhost:3128"},
            "ca_cert_path": str(certificate), "masked_files": [{"target": str(raw), "source": str(raw)}]}
        with patch.object(nsjail.os, "chown", create=True), patch.object(Path, "chmod"), \
                self.assertRaisesRegex(ValueError, "alias the original"):
            nsjail._proxy_overlay(self.policy(), descriptor, {"settings": {"network": {"tlsTerminate": {}}},
                "credentials": {}, "declared_files": {str(raw)},
                "file_modes": {str(raw): "mask"}}, rootfs)
        self.assertFalse((rootfs / "raw.json").exists())

    def test_broker_receives_raw_environment_only_through_anonymous_fd(self):
        output = self.root / "out"; output.mkdir()
        configuration = {"settings": {"network": {}}, "credentials": {"API_TOKEN": "REAL_PROVIDER_SECRET"},
            "node": self.root / "runtime/node", "bridge": self.root / "runtime/bridge.mjs", "package": self.root / "package"}
        descriptor = {"schema_version": 1, "ready": True, "http_proxy_port": 32123, "socks_proxy_port": 32123,
            "component_mode": "proxy_only_external_sandbox", "upstream_version": nsjail.SRT_VERSION,
            "credential_injection_policy": "strict-model-auth-headers-v1",
            "masked_environment": {"API_TOKEN": "MASKED"}}
        process = MagicMock(pid=123)
        process.poll.return_value = None
        def start(argv, **options):
            self.assertNotIn("REAL_PROVIDER_SECRET", json.dumps(argv))
            self.assertNotIn("REAL_PROVIDER_SECRET", json.dumps(options["env"]))
            descriptor_path = Path(argv[argv.index("--descriptor") + 1])
            descriptor_path.write_text(json.dumps(descriptor), encoding="utf-8")
            contents = os.read(options["pass_fds"][0], 65536)
            self.assertEqual(json.loads(contents), configuration["credentials"])
            self.assertEqual(options["stdout"], subprocess.DEVNULL)
            self.assertEqual(options["stderr"], subprocess.DEVNULL)
            return process
        with patch.object(nsjail.subprocess, "Popen", side_effect=start), \
                patch.object(nsjail, "_process_identity", return_value=("S", "10")), \
                patch.object(nsjail, "_proxy_descendants", return_value=[{"pid": 123, "starttime": "10"}]):
            returned = nsjail._start_broker(configuration, output, self.tini, {"PATH": "/usr/bin:/bin"}, [])
        self.assertEqual(returned, descriptor)
        self.assertNotIn("REAL_PROVIDER_SECRET", (output / "proxy-controller/settings.json").read_text())
        self.assertNotIn("REAL_PROVIDER_SECRET", (output / "proxy-controller/descriptor.json").read_text())

    def test_proxy_cleanup_never_signals_a_reused_pid(self):
        process = MagicMock(pid=123, stdin=None)
        process.poll.return_value = 0
        owned = [{"process": process, "identity": ("S", "old"),
                  "identities": [{"pid": 124, "starttime": "old-child"}]}]
        with patch.object(nsjail, "_process_identity", return_value=("S", "new-owner")), \
                patch.object(nsjail, "_proxy_descendants") as descendants, \
                patch.object(nsjail, "_inits_finished", return_value=True), patch.object(nsjail.os, "kill") as kill:
            self.assertTrue(nsjail._stop_proxy_processes(owned))
        descendants.assert_not_called()
        kill.assert_not_called()

    def test_proxy_socket_profile_keeps_other_kernel_guards(self):
        self.assertIn("socket(domain,type,protocol)", nsjail.PROXY_SECCOMP_POLICY)
        self.assertIn("(domain != 1 && domain != 2)", nsjail.PROXY_SECCOMP_POLICY)
        self.assertIn("(type & 15) != 1", nsjail.PROXY_SECCOMP_POLICY)
        self.assertIn("clone(flags) { (flags & 0x7e020080) != 0 }", nsjail.PROXY_SECCOMP_POLICY)
        self.assertIn("ERRNO(38) { clone3 }", nsjail.PROXY_SECCOMP_POLICY)


if __name__ == "__main__":
    unittest.main()
