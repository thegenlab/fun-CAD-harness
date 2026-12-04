"""Meaningful boundaries in the original-client policy compiler."""
import tempfile
import unittest
from pathlib import Path
import tomllib

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_policy import (
    exec_command, native_overrides, sandbox_command,
)
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy


class CodexPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "work").mkdir(); (self.root / "reference").mkdir()
        self.document = {"schema_version": 1, "cwd": "/work", "mounts": [
            {"source": "work", "target": "/work", "access": "write"},
            {"source": "reference", "target": "/reference", "access": "read"},
        ]}
        self.policy = parse_policy(self.document, self.root)

    def test_compiled_toml_preserves_scope_and_no_escalation(self):
        values = native_overrides(self.policy, client_home="/home/agent",
                                  runtime_read_paths=["/opt/codex"])
        config = tomllib.loads("\n".join(values))
        permissions = config["permissions"]["benchmark"]
        self.assertEqual(permissions["filesystem"], {
            ":root": "deny", ":minimal": "read", "/work": "write",
            "/reference": "read", "/opt/codex": "read", "/home/agent/.codex/tmp": "read",
        })
        self.assertFalse(permissions["network"]["enabled"])
        self.assertEqual(config["approval_policy"], "never")

    def test_home_alias_and_writable_runtime_are_rejected(self):
        for home in ("/work", "/work/private-home", "/reference/home"):
            with self.subTest(home=home), self.assertRaisesRegex(ValueError, "private client home"):
                native_overrides(self.policy, client_home=home)
        for path in ("/work", "/work/bin", "/home/agent"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                native_overrides(self.policy, client_home="/home/agent", runtime_read_paths=[path])

    def test_preflight_and_model_use_identical_native_boundaries(self):
        common = dict(codex_executable="/opt/codex/codex", client_home="/home/agent",
                      runtime_read_paths=["/opt/codex"])
        preflight = sandbox_command(self.policy, ["/bin/sh", "-c", "true"], **common)
        model = exec_command(self.policy, model="gpt-6-astra", **common)
        overrides = lambda argv: [argv[i + 1] for i, item in enumerate(argv[:-1]) if item == "-c"]
        # The command's own '-c' is after -- and must not be treated as config.
        preflight_config = overrides(preflight[:preflight.index("--")])
        self.assertEqual(overrides(model)[:len(preflight_config)], preflight_config)
        self.assertIn("--ephemeral", model)
        self.assertNotIn("danger-full-access", model)
        self.assertEqual(model[-1], "-")

    def test_quoted_target_round_trips_as_data(self):
        document = dict(self.document)
        document["mounts"] = [dict(item) for item in self.document["mounts"]]
        document["mounts"][1]["target"] = '/reference "quoted"'
        policy = parse_policy(document, self.root)
        result = tomllib.loads("\n".join(native_overrides(policy, client_home="/home/agent")))
        self.assertEqual(result["permissions"]["benchmark"]["filesystem"]['/reference "quoted"'], "read")


if __name__ == "__main__":
    unittest.main()
