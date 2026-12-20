"""The evaluation core runs without a Harness project, and loading it loads no agent-loop code."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..slim_harness import template_evaluation as evaluation

PACKAGE = __package__.rsplit(".", 1)[0]
# Agent loop, agent clients, agent sandbox, budgets, dashboard: none of it may be needed to evaluate a design.
HARNESS_ONLY = ("cold_start", "dashboard", "trajectory", "benchmark_sandbox", "react_loop", "hf_sync",
                "slim_harness.workflow", "slim_harness.template_workflow", "slim_harness.modes", "slim_harness.budget",
                "slim_harness.construction", "slim_harness.construction_budget", "slim_harness.cli",
                "slim_harness.bench", "slim_harness.publication", "slim_harness.rejudge")


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value), encoding="utf-8")


class SubmittedBinding(evaluation.Host):
    """A standalone evaluation: the binding is a file the submitter wrote, and it is delivered once."""
    fillings, chrono_python = 1, "fixture-python"

    def __init__(self, *args, programs, binding_text="# submitted binding"):
        super().__init__(*args)
        self.programs, self.binding_text, self.stages = programs, binding_text, []

    def compute(self, argv, timeout, request):
        return self.programs(argv[-2], json.loads(Path(request).read_text(encoding="utf-8")))

    def implementation_binding(self):
        return {}

    def obtain_binding(self, filling, context, feedback):
        if self.binding_text is not None:
            context["binding"].write_text(self.binding_text)
        return {"status": "ready", "submitted": True}

    def stage(self, name, **details):
        self.stages.append(name)


class StructuralMotionTests(unittest.TestCase):
    def test_independent_roles_cannot_share_one_body(self):
        from benchmark_templates.runtime import Template, Trial
        from ..slim_harness.template_tasks import resolved_plan
        template = Template("example", (), (), (Trial("cycle", 1., (), ()),))
        rules = {"cycle": {"left": "turn", "right": "turn"}}
        self.assertNotIn("structure_motion", resolved_plan(template, {})["trials"][0])
        with self.assertRaisesRegex(ValueError, "distinct"):
            resolved_plan(template, {}, rules, {"left": "shaft", "right": "shaft"})
        separate = resolved_plan(template, {}, rules, {"left": "x", "right": "y"})
        self.assertEqual(separate["trials"][0]["structure_motion"]["right"]["body"], "y")

    def test_full_revolution_between_replay_frames_is_still_detected(self):
        import math
        from benchmark_templates import native, runtime

        class Rotor:
            time = 0.

            def GetChTime(self):
                return self.time

            def DoStepDynamics(self, dt):
                self.time += dt
                return True

            def GetPos(self):
                return SimpleNamespace(x=0., y=0., z=0.)

            def GetRot(self):
                angle = math.pi * 50 * self.time
                return SimpleNamespace(e0=math.cos(angle), e1=0., e2=0., e3=math.sin(angle))

        rotor = Rotor()
        model = native.NativeModel(rotor, {}, {})
        model.objects = {"bodies": {"disc": rotor}}
        check = runtime.Check("clock", ("1",), "max(signal('time_s')) > 0", "clock advanced")
        trial = runtime.Trial("spin", .1, (), (check,))
        template = runtime.Template("test", ("1",), (), (trial,))
        plan = {"id": "spin", "duration_s": .1, "checks": [{"id": "clock"}],
                "structure_motion": {"shaft": {"body": "disc", "motion": "turn"}}}
        prepared = {"bodies": [{"id": "disc", "fixed": False}]}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            runtime.execute(template, SimpleNamespace(build_model=lambda *_: model), {}, source_dir=tmp,
                            step_s=.001, output=output, motion_bodies=("disc",))
            write(output / "native-model-binding.json", {"body_ids": ["disc"], "trial_id": "spin",
                  "source_model_retained": True, "source_callbacks_retained": True})
            frames = (output / "spin/body_poses.jsonl").read_text().splitlines()
            self.assertEqual(len(frames), 6)
            evidence = {}
            self.assertTrue(evaluation.trial_complete(output, plan, prepared, structure_report=evidence))
            self.assertAlmostEqual(evidence["shaft"]["angle_rad"], math.pi)

    def test_passing_scalars_do_not_replace_source_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = {"id": "play", "duration_s": 1., "checks": [{"id": "speed"}],
                     "structure_motion": {"record": {"body": "disc", "motion": "drop_turn"}}}
            prepared = {"bodies": [{"id": "disc", "fixed": False}]}
            write(root / "summary.json", {"trials": [{"id": "play", "status": "completed",
                  "functional_pass": True, "checks": [{"id": "speed", "passed": True}], "steps": 1}]})
            write(root / "native-model-binding.json", {"body_ids": ["disc"], "trial_id": "play",
                  "source_model_retained": True, "source_callbacks_retained": True})
            write(root / "play/report.json", {"status": "completed", "steps": 1, "actual_time_s": 1.})
            (root / "play/motion.csv").write_text("time_s,native_time_s\n0,0\n1,1\n")

            def accepted(z, rotation):
                samples = [{"time_s": t, "bodies": {"disc": {"position_m": [0, 0, height],
                            "rotation_wxyz": q}}} for t, height, q in
                           [(0, 0, [1, 0, 0, 0]), (1, z, rotation)]]
                (root / "play/body_poses.jsonl").write_text("\n".join(map(json.dumps, samples)))
                from benchmark_templates.native import MotionExtrema
                motion = MotionExtrema(samples[0]["bodies"])
                motion.observe("disc", samples[1]["bodies"]["disc"])
                write(root / "play/report.json", {"status": "completed", "steps": 1, "actual_time_s": 1.,
                                                 "motion_extrema": motion.values})
                return evaluation.trial_complete(root, trial, prepared)

            self.assertFalse(accepted(-.02, [-1, 0, 0, 0]))
            self.assertFalse(accepted(.02, [0, 0, 0, 1]))
            self.assertTrue(accepted(-.02, [0, 0, 0, 1]))
            prepared["bodies"][0]["fixed"] = True
            self.assertFalse(accepted(-.02, [0, 0, 0, 1]))


class StandaloneEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.design, self.attempt = root / "design", root / "out"
        self.design.mkdir()
        self.attempt.mkdir()
        (self.design / "part.step").write_text("fixture; never opened by CAD")
        write(self.design / "scene.json", {"schema_version": "slim_scene_v1", "units": "m",
                                           "bodies": [{"id": "part", "source": "part.step"}]})
        (root / "template").mkdir()
        self.template = root / "template/T01.py"
        self.template.write_text("# fixture template")
        self.operations, self.precheck_error, self.trial_status = [], None, "binding_or_execution_error"
        for target, value in (("resolve_physical_part_inventory", lambda *a, **k: {}),
                              ("check_physical_part_inventory", lambda *a, **k: [])):
            patcher = patch(PACKAGE + ".slim_harness.physical_parts." + target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def programs(self, operation, request):
        self.operations.append(operation)
        output = Path(request["output"])
        if operation == "prepare":
            write(output / "prepared.json", {"bodies": [{"id": "part"}]})
            write(output / "geometry/geometry.json", {"bodies": [{"id": "part"}]})
        elif operation == "audit":
            write(output, {"passed": True})
        elif operation == "plan":
            write(output, {"trials": [{"id": "only", "duration_s": 1.0, "checks": [{"id": "check"}]}]})
        elif operation == "precheck":
            if self.precheck_error:
                return SimpleNamespace(returncode=1, stdout=b"", stderr=self.precheck_error.encode())
            write(output / "precheck.json", {"status": "ready"})
        elif operation == "run":
            write(output / "summary.json", {"trials": [{"id": "only", "status": self.trial_status, "checks": [],
                                                        "functional_pass": None, "error": "fixture"}]})
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    def evaluate(self, **options):
        self.host = SubmittedBinding(self.design / "scene.json", self.attempt, self.template, "fixture task",
                                     programs=self.programs, **options)
        return evaluation.evaluate(self.host)

    def test_a_submitted_binding_is_evaluated_without_a_project(self):
        result = self.evaluate()
        self.assertEqual(self.operations, ["prepare", "audit", "plan", "precheck", "run"])
        self.assertEqual((result["status"], result["execution_mode"]), ("EVIDENCE_REQUIRED", "benchmark"))
        self.assertEqual([row["execution_status"] for row in result["tests"]], ["binding_or_execution_error"])
        self.assertEqual(result, json.loads((self.attempt / "template-result.json").read_text()))
        receipt = json.loads((self.attempt / "template-review.json").read_text())
        self.assertEqual((receipt["ready"], receipt["responses"]), (True, [{"status": "ready", "submitted": True}]))
        self.assertEqual(self.host.stages, ["geometry", "physics"])
        self.assertTrue((self.attempt / "template/T01.py").is_file())

    def test_a_single_delivery_that_fails_the_precheck_is_a_binding_error_not_a_design_failure(self):
        self.precheck_error = "Missing actuator: drive"
        result = self.evaluate()
        self.assertEqual((result["status"], result["template_binding_error"]), ("EVIDENCE_REQUIRED", True))
        self.assertIn("Missing actuator: drive", result["issues"][0])
        self.assertNotIn("run", self.operations)

    def test_a_missing_binding_file_is_reported_and_nothing_is_simulated(self):
        result = self.evaluate(binding_text=None)
        self.assertEqual((result["status"], result["template_binding_error"]), ("EVIDENCE_REQUIRED", True))
        self.assertEqual(self.operations, ["prepare", "audit"])

    def test_a_host_can_end_the_evaluation_with_its_own_result(self):
        class Refusing(SubmittedBinding):
            def obtain_binding(self, filling, context, feedback):
                raise evaluation.Ended("HARNESS_ERROR", ["no binder here"], reason="fixture")
        self.host = Refusing(self.design / "scene.json", self.attempt, self.template, "task", programs=self.programs)
        result = evaluation.evaluate(self.host)
        self.assertEqual((result["status"], result["issues"], result["reason"]),
                         ("HARNESS_ERROR", ["no binder here"], "fixture"))


class LayeringTests(unittest.TestCase):
    def test_loading_the_evaluation_core_loads_no_agent_loop_module(self):
        code = ("import sys, importlib; importlib.import_module(%r); "
                "print('\\n'.join(sorted(m for m in sys.modules if m.startswith(%r))))"
                % (PACKAGE + ".slim_harness.template_evaluation", PACKAGE + "."))
        loaded = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[3]).stdout.split()
        names = [name[len(PACKAGE) + 1:] for name in loaded]
        self.assertIn("slim_harness.template_evaluation", names)
        crossed = [name for name in names if any(name == part or name.startswith(part + ".") for part in HARNESS_ONLY)]
        self.assertEqual(crossed, [])


if __name__ == "__main__":
    unittest.main()
