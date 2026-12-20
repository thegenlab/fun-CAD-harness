"""Protocol isolation for the opt-in Codex pairing."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ..slim_harness import bench, bench_batch, host_mode


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class MixedReviewTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(host_mode, "native_windows", return_value=False))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        self.code = Path(tmp.name) / "code"
        write(self.code / "benchmark_templates/tasks.json", {"tasks": [{"id": 1, "family": "BM01"}]})

    def test_internal_mixed_dispatch_resume_and_report(self):
        from ..slim_harness import modes

        options = dict(agent="codex", model="gpt-6.3-astra", reasoning="high", tasks="all", code_root=self.code)
        with self.assertRaisesRegex(ValueError, "requires Codex"):
            bench_batch.prepare(self.out, **{**options, "reasoning": "medium"}, internal_mixed=True)
        directory, config, state, _ = bench_batch.prepare(self.out, **options, internal_mixed=True)
        with self.assertRaisesRegex(ValueError, "protocol"):
            bench_batch.prepare(self.out, **options)
        row = state["tasks"]["1"]
        command = bench_batch.task_command(directory, config, row)
        self.assertIn("--internal-mixed", command)
        project = directory / ".runtime_runs/projects/t01"

        def start(workspace, project_id, task, **kwargs):
            author = kwargs["worker_provider"], kwargs["model"], kwargs["reasoning"]
            settings = modes.reviewer_request(*author, kwargs["binding"])
            self.assertEqual(settings["binding"], "fresh")
            request = dict(mode="benchmark", worker_provider=author[0], model=author[1],
                           reasoning_effort=author[2], **settings)
            write(project / "workflow.json", {"request": request, "complete_instance_pass": True})
            write(project / "mode.json", {"family": kwargs["template_family"]})
            return {"status": "PASS"}

        result = bench.run(directory, 1, model=options["model"], reasoning="high", project="t01",
                           internal_mixed=True, start=start)
        self.assertEqual((result["protocol"], result["reviewer_model"], result["reviewer_reasoning"]),
                         ("internal-v2-mixed", "gpt-6-astra", "medium"))
        self.assertEqual(bench_batch.task_command(directory, config, row)[-2:], ["resume", "t01"])
        row.update(state="done", status="passed", ended_utc=bench_batch.now())
        write(directory / "state.json", state)
        bench_batch.report(directory, organization="Lab")
        metadata = (directory / "metadata.yaml").read_text()
        for line in ("track: internal", "protocol: internal-v2-mixed", "reviewer_model: gpt-6-astra",
                     "reviewer_reasoning: medium"):
            self.assertIn(line, metadata)
        self.assertNotIn("track: harness", metadata)

    def test_standard_codex_keeps_same_reviewer_and_rejects_switch(self):
        from ..slim_harness import modes

        options = dict(agent="codex", model="gpt-6.3-astra", reasoning="high", tasks="1", code_root=self.code)
        directory, config, state, _ = bench_batch.prepare(self.out, **options)
        self.assertEqual(config["protocol"], "v1")
        self.assertNotIn("--internal-mixed", bench_batch.task_command(directory, config, state["tasks"]["1"]))
        settings = modes.reviewer_request("codex", options["model"], "high", "fresh")
        self.assertEqual((settings["reviewer_model"], settings["reviewer_reasoning_effort"]),
                         ("gpt-6.3-astra", "high"))
        with self.assertRaisesRegex(ValueError, "protocol"):
            bench_batch.prepare(self.out, **options, internal_mixed=True)

    def test_foreign_protocol_rejected_before_resume_report_and_submit(self):
        from ..slim_harness import modes

        for mixed_batch in (False, True):
            directory, config, state, _ = bench_batch.prepare(
                self.out / str(mixed_batch), agent="codex", model="gpt-6.3-astra", reasoning="high",
                tasks="all", code_root=self.code, internal_mixed=mixed_batch)
            project = directory / ".runtime_runs/projects/t01"
            row = state["tasks"]["1"]
            row.update(state="done", status="passed", ended_utc=bench_batch.now())
            write(directory / "state.json", state)
            settings = modes.reviewer_request(*bench.MIXED_AUTHOR, "fresh" if mixed_batch else bench.MIXED)
            request = dict(mode="benchmark", worker_provider="codex", model=config["model"],
                           reasoning_effort="high", **settings)
            request.pop("protocol", None)  # Legacy project restored from a pilot.
            write(project / "workflow.json", {"request": request, "complete_instance_pass": True})
            write(project / "mode.json", {"family": "BM01"})
            bench.write_result(directory, project)
            with self.assertRaisesRegex(ValueError, "t01.*protocol"):
                bench_batch.task_command(directory, config, row)
            with self.assertRaisesRegex(ValueError, "t01.*protocol"):
                bench_batch.report(directory, organization="Lab")
            self.assertFalse((directory / "results.json").exists())
            with self.assertRaisesRegex(ValueError, "t01.*protocol"):
                bench_batch.submit(directory, directory / "export")
            self.assertFalse((directory / "export").exists())

    def test_conflicting_result_and_reviewer_are_rejected(self):
        from ..slim_harness import modes

        directory, config, state, _ = bench_batch.prepare(
            self.out, agent="codex", model="gpt-6.3-astra", reasoning="high",
            tasks="all", code_root=self.code, internal_mixed=True)
        row = state["tasks"]["1"]
        row.update(state="done", status="passed", ended_utc=bench_batch.now())
        write(directory / "state.json", state)
        project = directory / ".runtime_runs/projects/t01"
        request = dict(mode="benchmark", worker_provider="codex", model=config["model"], reasoning_effort="high",
                       **modes.reviewer_request(*bench.MIXED_AUTHOR, bench.MIXED))
        self.assertEqual(request["protocol"], bench.MIXED)
        write(project / "workflow.json", {"request": request})
        write(project / bench.RESULT_FILE, {"protocol": "v1"})
        with self.assertRaisesRegex(ValueError, "t01.*protocol"):
            bench_batch.report(directory, organization="Lab")
        request["reviewer_provider"] = "other"
        with self.assertRaisesRegex(ValueError, "protocol"):
            bench.result_protocol(request)
