"""Public configuration checks; no account, process, model or host connection."""
import json
from pathlib import Path
import tempfile
import unittest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.agent_spec import (
    load_agent_spec, resolved_task_document, validate_agent_output,
)


class AgentSpecTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("inputs", "work", "reference", "prior-own", "evidence"):
            (self.root / name).mkdir()
        (self.root / "inputs/prompt.md").write_text("Read the declared task folders only.\n")
        self.path = self.root / "task.json"
        self.value = {"schema_version": 1, "client": "codex", "prompt_file": "inputs/prompt.md",
                      "model": "gpt-6-astra", "reasoning_effort": "low", "cwd": "/work",
                      "timeout_seconds": 120, "mounts": [
                          {"source": name, "target": "/" + name, "access": "write" if name == "work" else "read"}
                          for name in ("inputs", "work", "reference", "prior-own")]}

    def load(self):
        self.path.write_text(json.dumps(self.value))
        return load_agent_spec(self.path)

    def test_all_grants_and_model_options_survive_resolution(self):
        spec = self.load()
        document = resolved_task_document(spec)
        self.assertEqual([item["target"] for item in document["mounts"]],
                         ["/inputs", "/work", "/reference", "/prior-own"])
        self.assertEqual(document["mounts"][-1]["access"], "read")
        self.assertEqual(document["mounts"][-1]["source"], str((self.root / "prior-own").resolve()))
        self.assertEqual(document["model"], "gpt-6-astra")
        self.assertEqual(document["reasoning_effort"], "low")
        output = self.root / "evidence/new-run"
        self.assertEqual(validate_agent_output(spec, output), output.resolve())
        self.assertFalse(output.exists())

    def test_task_and_prompt_cannot_be_mutable_agent_inputs(self):
        self.value["prompt_file"] = "work/prompt.md"
        (self.root / "work/prompt.md").write_text("Public prompt\n")
        with self.assertRaisesRegex(ValueError, "outside writable"):
            self.load()
        self.value["prompt_file"] = "inputs/prompt.md"
        self.path = self.root / "work/task.json"
        for mount in self.value["mounts"]:
            mount["source"] = str(self.root / Path(mount["source"]).name)
        self.value["prompt_file"] = str(self.root / "inputs/prompt.md")
        with self.assertRaisesRegex(ValueError, "outside writable"):
            self.load()

    def test_output_never_reuses_or_overlaps_task_folders(self):
        spec = self.load()
        with self.assertRaises(FileExistsError):
            validate_agent_output(spec, self.root / "work")
        for folder in ("work", "inputs", "reference", "prior-own"):
            with self.subTest(folder=folder), self.assertRaisesRegex(ValueError, "overlap"):
                validate_agent_output(spec, self.root / folder / "new-run")

    def test_agent_timeout_and_client_options_fail_closed(self):
        for change in ({"timeout_seconds": False}, {"client": "unsupported"}, {"model": " "},
                       {"model": {"ignored": True}}, {"api_key": "SYNTHETIC_NOT_A_KEY"},
                       {"client": "cursor", "reasoning_effort": "low"}):
            original = self.value.copy()
            self.value.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load()
            self.value = original
        self.value.update(client="cursor", model="auto")
        del self.value["reasoning_effort"]
        self.assertEqual(self.load().model, "auto")

    def test_null_declares_harness_timing_without_starting_a_run(self):
        self.value['timeout_seconds'] = None
        spec = self.load()
        self.assertIsNone(spec.policy.timeout_seconds)
        self.assertIsNone(resolved_task_document(spec)['timeout_seconds'])

    def test_agent_workspace_must_be_writable(self):
        self.value["cwd"] = "/inputs"
        with self.assertRaisesRegex(ValueError, "writable workspace"):
            self.load()


if __name__ == "__main__":
    unittest.main()
