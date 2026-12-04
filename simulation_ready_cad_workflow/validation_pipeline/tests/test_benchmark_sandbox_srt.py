"""Policy and orchestration contracts for the pinned upstream SRT adapter."""

import json
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import unittest
from types import MappingProxyType
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import srt
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.execution import HarnessControl
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import Mount, Policy


class SrtAdapterTests(unittest.TestCase):
    def test_harness_timing_passes_only_the_online_timer_guard(self):
        cancel = threading.Event()
        with patch.object(srt.platform, 'system', return_value='Linux'), \
             patch.object(srt.os, 'geteuid', return_value=1000, create=True), \
             patch.object(srt, '_upstream_paths', side_effect=RuntimeError('Public capability fixture')) as check, \
             patch.object(srt.subprocess, 'Popen') as spawn:
            result = srt.run_srt(replace(self.policy, timeout_seconds=None), ['/bin/true'],
                self.root / 'harness-controlled', node_executable=self.root / 'node',
                srt_entrypoint=self.root / 'srt', tini_executable=self.root / 'tini',
                allowed_domains=['example.invalid'], cancel_event=cancel, harness_control=HarnessControl(cancel))
        check.assert_called_once()
        spawn.assert_not_called()
        self.assertEqual(result['timer_owner'], 'harness')
        self.assertIsNone(result['timeout_seconds'])
        self.assertEqual(result['status'], 'launch_failed')
        self.assertFalse(result['cleanup_confirmed'])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.work = self.root / "work"
        self.reference = self.root / "reference"
        self.vendor = self.root / "upstream" / "vendor"
        for directory in (self.work, self.reference, self.vendor):
            directory.mkdir(parents=True)
        self.policy = self.make_policy()

    def tearDown(self):
        self.temporary.cleanup()

    def make_policy(self, env=None):
        return Policy((Mount(self.work, str(self.work), "write"),
                       Mount(self.reference, str(self.reference), "read")),
                      str(self.work), MappingProxyType(env or {}), 10)

    def settings(self, policy=None, **kwargs):
        return srt._settings_and_environment(policy or self.policy, self.root / "evidence", self.vendor,
                                              kwargs.get("allowed_domains", ()),
                                              kwargs.get("credential_rules"),
                                              kwargs.get("credential_environment"),
                                              model_endpoints=kwargs.get("model_endpoints", ()),
                                              shared_proc=kwargs.get("shared_proc", False))

    def test_identity_mappings_are_required(self):
        mapped = Policy((Mount(self.work, "/work", "write"),), str(self.work), MappingProxyType({}), 1)
        with self.assertRaisesRegex(ValueError, "actual host paths"):
            srt._identity_policy(mapped)

    def test_controller_evidence_and_private_keys_are_outside_grants(self):
        settings, controller_env, workload_env, _ = self.settings()
        readable = settings["filesystem"]["allowRead"]
        writable = settings["filesystem"]["allowWrite"]
        self.assertNotIn(str(self.root / "evidence"), readable)
        self.assertNotIn(controller_env["HOME"], readable)
        self.assertNotIn(controller_env["HOME"], writable)
        self.assertNotIn(controller_env["TMPDIR"], readable)
        self.assertIn(workload_env["HOME"], readable)
        self.assertIn(workload_env["HOME"], writable)
        self.assertNotEqual(controller_env["HOME"], workload_env["HOME"])
        self.assertIn(str(self.reference), readable)
        self.assertNotIn(str(self.reference), writable)
        self.assertEqual(settings["filesystem"]["denyRead"], ["/", "/tmp/claude", "/private/tmp/claude"])
        self.assertFalse(settings["enableWeakerNestedSandbox"])
        self.assertFalse(settings["network"]["allowAllUnixSockets"])

    def test_only_a_runtime_marked_at_setup_keeps_the_containers_proc(self):
        package = self.root / "package"
        (package / "dist").mkdir(parents=True)
        entrypoint = package / "dist/cli.js"
        entrypoint.write_text("")
        self.assertFalse(srt.shared_proc(entrypoint))
        (package / srt.SHARED_PROC).write_text("written by bench setup\n")
        self.assertTrue(srt.shared_proc(entrypoint))
        shared = self.settings(shared_proc=True)[0]
        self.assertTrue(shared["enableWeakerNestedSandbox"])
        # Nothing else of the boundary changes with it.
        full = self.settings()[0]
        self.assertEqual({key: value for key, value in shared.items() if key != "enableWeakerNestedSandbox"},
                         {key: value for key, value in full.items() if key != "enableWeakerNestedSandbox"})

    def test_policy_loader_environment_applies_only_inside_boundary(self):
        policy = self.make_policy({"NODE_OPTIONS": "--require /work/untrusted.js",
                                   "LD_PRELOAD": "/work/untrusted.so", "PATH": str(self.work)})
        with patch.dict("os.environ", {"HOST_AUTH_TOKEN": "FAKE_HOST_SECRET", "CODEX_HOME": "/host/private"}):
            _, controller_env, workload_env, _ = self.settings(policy)
        self.assertNotIn("HOST_AUTH_TOKEN", controller_env)
        self.assertNotIn("HOST_AUTH_TOKEN", workload_env)
        self.assertNotIn("CODEX_HOME", controller_env)
        self.assertNotIn("NODE_OPTIONS", controller_env)
        self.assertNotIn("LD_PRELOAD", controller_env)
        self.assertEqual(controller_env["PATH"], "/usr/bin:/bin")
        self.assertEqual(workload_env["NODE_OPTIONS"], policy.env["NODE_OPTIONS"])
        self.assertEqual(workload_env["PATH"], str(self.work))

    def test_private_workload_home_cannot_be_replaced(self):
        with self.assertRaisesRegex(ValueError, "private directories"):
            self.settings(self.make_policy({"HOME": "/host/private"}))

    def test_masked_credentials_enable_tls_without_persisting_values(self):
        rules = {"envVars": [{"name": "FAKE_TOKEN", "mode": "mask", "injectHosts": ["example.invalid"]}]}
        settings, controller_env, workload_env, _ = self.settings(
            allowed_domains=("example.invalid",), credential_rules=rules,
            credential_environment={"FAKE_TOKEN": "FAKE_CREDENTIAL_VALUE"})
        self.assertEqual(settings["network"]["tlsTerminate"], {})
        self.assertFalse(settings["credentials"]["allowPlaintextInject"])
        self.assertEqual(controller_env["FAKE_TOKEN"], "FAKE_CREDENTIAL_VALUE")
        self.assertNotIn("FAKE_TOKEN", workload_env)
        self.assertNotIn("FAKE_CREDENTIAL_VALUE", json.dumps(settings))

    def test_network_allowlist_alone_preserves_client_tls(self):
        settings, _, _, _ = self.settings(allowed_domains=("example.invalid",))
        self.assertEqual(settings["network"]["allowedDomains"], ["example.invalid"])
        self.assertTrue(settings["network"]["strictAllowlist"])
        self.assertNotIn("tlsTerminate", settings["network"])
        self.assertNotIn("credentials", settings)

    def test_a_declared_endpoint_is_inspected_and_given_to_the_proxy(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.model_endpoints import declare
        row = declare("openai_chat", "https://Model.Vendor.example:443/api/v3/")
        self.assertEqual(row, {"kind": "openai_chat", "host": "model.vendor.example", "port": "", "prefix": "/api/v3"})
        policy = self.make_policy({'SSL_CERT_FILE': '/public/ordinary-ca.pem'})
        settings, controller_env, workload_env, _ = self.settings(
            policy, allowed_domains=("model.vendor.example",), model_endpoints=[row])
        self.assertEqual(settings["network"]["tlsTerminate"], {}, "Inspection needs the request in the clear")
        self.assertEqual(json.loads(controller_env["FUNCAD_MODEL_ENDPOINTS"]), [row])
        self.assertNotIn("FUNCAD_MODEL_ENDPOINTS", workload_env)
        self.assertNotIn("SSL_CERT_FILE", workload_env)
        _, controller_env, _, _ = self.settings(allowed_domains=("model.vendor.example",))
        self.assertNotIn("FUNCAD_MODEL_ENDPOINTS", controller_env)

    def test_a_declaration_names_an_allowed_host_once_and_comes_from_declare(self):
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.model_endpoints import declare
        row = declare("anthropic_messages", "https://model.vendor.example:8443")
        self.assertEqual(row["port"], "8443")
        for domains, rows in ((("other.example",), [row]), (("model.vendor.example",), [row, row]),
                              (("model.vendor.example",), [{**row, "host": "MODEL.vendor.example"}]),
                              (("model.vendor.example",), [{**row, "prefix": "/v1/"}]),
                              (("model.vendor.example",), [{**row, "extra": 1}]),
                              (("model.vendor.example",), ["model.vendor.example"])):
            with self.assertRaises(ValueError):
                self.settings(allowed_domains=domains, model_endpoints=rows)
        for kind, address in (("files", "https://a.example"), ("openai_chat", "http://a.example/v1"),
                              ("openai_chat", "https://a.example/v1?x=1"), ("openai_chat", "https://a.example/v 1"),
                              ("openai_chat", "https://user:key@a.example/v1"), ("openai_chat", "https://*.example/v1"),
                              ("openai_chat", "https://a.example/v1/%2e%2e")):
            with self.assertRaises(ValueError, msg=address):
                declare(kind, address)

    def test_native_judge_without_mask_still_inspects_model_https(self):
        policy = self.make_policy({'SSL_CERT_FILE': '/public/ordinary-ca.pem'})
        settings, _, workload, _ = self.settings(policy, allowed_domains=('chatgpt.com', 'api.openai.com'))
        self.assertEqual(settings['network']['tlsTerminate'], {})
        self.assertNotIn('credentials', settings)
        self.assertNotIn('SSL_CERT_FILE', workload)  # Inherit the proxy's generated trust bundle.
        for host in ('api.moonshot.cn', 'api.anthropic.com', 'relay2.example.com'):   # the other hosts with a fixed rule
            self.assertEqual(self.settings(allowed_domains=(host,))[0]['network']['tlsTerminate'], {}, host)

    def test_private_transport_executable_is_readable_without_opening_its_parent(self):
        executable = self.root / "private-tools" / "socat"
        executable.parent.mkdir()
        executable.write_text("INERT_TEST_EXECUTABLE")
        settings, _, _, _ = self.settings()
        with patch.object(srt.shutil, "which", return_value=str(executable)):
            srt._include_transport_runtime(settings, self.policy, (str(executable.parent),))
        self.assertEqual(settings["socatPath"], str(executable))
        self.assertIn(str(executable), settings["filesystem"]["allowRead"])
        self.assertNotIn(str(executable.parent), settings["filesystem"]["allowRead"])

    def test_workload_cannot_supply_the_transport_executable(self):
        executable = self.work / "socat"
        executable.write_text("UNTRUSTED_FIXTURE")
        settings, _, _, _ = self.settings()
        with patch.object(srt.shutil, "which", return_value=str(executable)), \
                self.assertRaisesRegex(ValueError, "writable grant"):
            srt._include_transport_runtime(settings, self.policy, (str(self.work),))

    def test_offline_mask_rule_without_injection_is_valid(self):
        settings, _, _, _ = self.settings(
            credential_rules={"envVars": [{"name": "FAKE_TOKEN", "mode": "mask"}]},
            credential_environment={"FAKE_TOKEN": "FAKE_VALUE"})
        self.assertEqual(settings["network"]["allowedDomains"], [])
        self.assertEqual(settings["network"]["tlsTerminate"], {})

    def test_structured_credentials_force_fail_closed(self):
        rules = {"envVars": [{"name": "FAKE_TOKEN", "mode": "mask", "extract": "(token)"}]}
        settings, _, _, _ = self.settings(credential_rules=rules,
                                        credential_environment={"FAKE_TOKEN": "token"})
        self.assertEqual(settings["credentials"]["envVars"][0]["onExtractNoMatch"], "error")
        self.assertNotIn("onExtractNoMatch", rules["envVars"][0])
        rules["envVars"][0]["onExtractNoMatch"] = "warn"
        with self.assertRaisesRegex(ValueError, "onExtractNoMatch"):
            self.settings(credential_rules=rules, credential_environment={"FAKE_TOKEN": "token"})

    def test_undeclared_or_controller_loader_credentials_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "undeclared"):
            self.settings(credential_environment={"FAKE_TOKEN": "value"})
        for name in ("NODE_OPTIONS", "PATH", "SHELL"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "controller configuration"):
                self.settings(credential_rules={"envVars": [{"name": name, "mode": "mask"}]},
                              credential_environment={name: "/work/unsafe"})

    def test_injection_host_cannot_exceed_network_grant(self):
        with self.assertRaisesRegex(ValueError, "injectHosts"):
            self.settings(allowed_domains=("example.invalid",),
                          credential_rules={"envVars": [{"name": "FAKE_TOKEN", "mode": "mask",
                                                         "injectHosts": ["elsewhere.invalid"]}]},
                          credential_environment={"FAKE_TOKEN": "value"})

    def test_controller_output_cannot_be_inside_readable_source(self):
        with self.assertRaisesRegex(ValueError, "outside all mounted sources"):
            srt._settings_and_environment(self.policy, self.reference / "evidence", self.vendor, (), None, None)

    def test_writable_runtime_dependency_is_rejected(self):
        entrypoint = self.work / "node_modules" / "@anthropic-ai" / "sandbox-runtime" / "dist" / "cli.js"
        with self.assertRaisesRegex(ValueError, "relocate runtime"):
            srt._protect_runtime(self.policy, self.root / "node", entrypoint, self.root / "tini")
        with self.assertRaisesRegex(ValueError, "relocate runtime"):
            srt._protect_runtime(self.policy, self.work / "node", self.root / "runtime" / "dist" / "cli.js",
                                 self.root / "tini")

    def test_missing_upstream_capability_never_launches_command(self):
        with patch.object(srt.platform, "system", return_value="Linux"), \
                patch.object(srt.os, "geteuid", return_value=1000, create=True), \
                patch.object(srt, "_upstream_paths", side_effect=OSError("Missing explicit dependency")), \
                patch.object(srt.subprocess, "Popen") as launch:
            result = srt.run_srt(self.policy, ["/usr/bin/python3", "example.py"], self.root / "failed",
                                 node_executable=self.root / "node", srt_entrypoint=self.root / "cli.js",
                                 tini_executable=self.root / "tini")
        self.assertEqual(result["status"], "launch_failed")
        self.assertFalse(result["cleanup_confirmed"])
        launch.assert_not_called()

    def test_root_caller_is_refused_before_upstream_or_command_launch(self):
        with patch.object(srt.platform, "system", return_value="Linux"), \
                patch.object(srt.os, "geteuid", return_value=0, create=True), \
                patch.object(srt, "_upstream_paths") as dependencies, \
                patch.object(srt.subprocess, "Popen") as launch:
            result = srt.run_srt(self.policy, ["/usr/bin/python3"], self.root / "root-refused",
                                 node_executable=self.root / "node", srt_entrypoint=self.root / "cli.js",
                                 tini_executable=self.root / "tini")
        self.assertEqual(result["status"], "launch_failed")
        self.assertIn("non-root", result["error"]["message"])
        dependencies.assert_not_called()
        launch.assert_not_called()

    def test_short_scratch_keeps_unix_socket_budget_and_separates_controller(self):
        controller = Path("/tmp/bsrt-abcdefgh")
        workload = Path("/tmp/bsrtw-ijklmnop")
        srt._socket_path_budget(controller)
        self.assertLess(len(str(controller).encode()) + len("/srt-mux-4194304-zzzzzzzz.sock"), 108)
        settings, controller_env, workload_env, _ = srt._settings_and_environment(
            self.policy, self.root / "evidence", self.vendor, (), None, None,
            controller_scratch=controller, private_scratch=workload)
        self.assertEqual(controller_env["TMPDIR"], str(controller))
        self.assertEqual(workload_env["TMPDIR"], str(workload))
        self.assertNotIn(str(controller), settings["filesystem"]["allowRead"])
        self.assertIn(str(workload), settings["filesystem"]["allowWrite"])
        self.assertIn(str(controller / "claude-http-*.sock"), settings["filesystem"]["allowRead"])
        self.assertIn(str(controller / "claude-socks-*.sock"), settings["filesystem"]["allowRead"])
        self.assertNotIn(str(controller / "*"), settings["filesystem"]["allowRead"])
        self.assertNotIn(str(controller), settings["filesystem"]["allowWrite"])
        with self.assertRaisesRegex(ValueError, "Unix sockets"):
            srt._socket_path_budget(Path("/tmp") / ("x" * 80))

    def test_portable_controller_path_cannot_be_writable(self):
        self.assertEqual(srt._controller_path(self.policy, (self.reference,)), (str(self.reference),))
        with self.assertRaisesRegex(ValueError, "writable grant"):
            srt._controller_path(self.policy, (self.work,))

    def test_namespace_init_observed_even_when_ptrace_gated_links_and_children_are_hidden(self):
        def read(path, *args, **kwargs):
            value = str(path).replace("\\", "/")
            content = {"/proc/self/status": "NSpid:\t90\n", "/proc/100/status": "NSpid:\t100\n",
                       "/proc/100/task/100/children": "200", "/proc/200/status": "NSpid:\t200\t1\n"}
            for suffix, result in content.items():
                if value.endswith(suffix):
                    return result
            raise PermissionError(value)

        def children(path):
            if str(path).replace("\\", "/").endswith("/proc/100/task"):
                return iter([Path("/proc/100/task/100")])
            raise PermissionError(str(path))

        with patch.object(Path, "read_text", read), patch.object(Path, "iterdir", children), \
                patch.object(srt.os, "readlink", side_effect=PermissionError("nondumpable")), \
                patch.object(srt, "_process_identity", return_value=("S", "recorded-start")):
            recorded = srt._namespace_inits(100)
        self.assertEqual(recorded, [{"pid": 200, "starttime": "recorded-start",
                                     "pid_namespace": None, "nspid_depth": 2}])

    def test_cleanup_requires_recorded_namespace_identity(self):
        self.assertFalse(srt._inits_finished([], timeout=0))
        recorded = [{"pid": 123, "starttime": "456", "pid_namespace": "pid:[test]"}]
        with patch.object(srt, "_process_identity", return_value=("S", "456")):
            self.assertFalse(srt._inits_finished(recorded, timeout=0))
        for identity in (None, ("Z", "456"), ("S", "different-starttime")):
            with self.subTest(identity=identity), patch.object(srt, "_process_identity", return_value=identity):
                self.assertTrue(srt._inits_finished(recorded, timeout=0))

    def test_unbounded_online_run_fails_before_upstream_or_process_creation(self):
        for options in ({"allowed_domains": ["example.invalid"]},
                        {"credential_rules": {"files": [{"path": "/private/never-read"}]}},
                        {"credential_environment": {"SYNTHETIC": "unused"}},
                        {"parent_proxy_environment": {"HTTPS_PROXY": "http://example.invalid"}}):
            with self.subTest(options=options), patch.object(srt, "_upstream_paths") as runtime, \
                    patch.object(srt.subprocess, "Popen") as process, \
                    self.assertRaisesRegex(ValueError, "only for offline"):
                srt.run_srt(replace(self.policy, timeout_seconds=None), ["/bin/true"],
                            self.root / "unbounded-rejected", node_executable=self.root / "node",
                            srt_entrypoint=self.root / "cli.js", tini_executable=self.root / "tini", **options)
            runtime.assert_not_called()
            process.assert_not_called()
        self.assertFalse((self.root / "unbounded-rejected").exists())


if __name__ == "__main__":
    unittest.main()
