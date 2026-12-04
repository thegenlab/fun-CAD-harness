"""Interface verification of trial identity, actual counterweight and transmission branch, independent of the run directory."""

from pathlib import Path
import sys, unittest, importlib.util
from types import SimpleNamespace
from benchmark_templates.runtime import (
    build_trial_model,
    Action,
    Trial,
    Template,
    ProtocolValues,
)
from benchmark_templates import audit_interfaces as audit


# Diagnostic parameters used only for interface unit tests, no CAD loading, and not indicating that mechanical function passes.
class TrialDispatchTests(unittest.TestCase):
    def test_original_three_argument_factory_unchanged(self):
        seen = []
        binding = SimpleNamespace(
            build_model=lambda *args: seen.append(args) or "model"
        )
        trial = SimpleNamespace(id="rest")
        self.assertEqual(
            "model", build_trial_model(binding, "source", 0.001, {"p": 1}, trial)
        )
        self.assertEqual((Path("source"), 0.001, {"p": 1}), seen[0])

    def test_trial_factory_receives_only_trial_id(self):
        seen = []
        binding = SimpleNamespace(
            build_model=lambda *args: self.fail("oldfactory called"),
            build_model_for_trial=lambda *args: seen.append(args) or "loaded",
        )
        trial = Trial("loaded", 1.0, (), ())
        self.assertEqual(
            "loaded", build_trial_model(binding, "source", 0.001, {}, trial)
        )
        self.assertEqual(seen[0][3], trial.id)

    def test_fixture_specific_phases_not_merged(self):
        action = Action("a", 0, 1, "effort", 1, 1)
        t = Template(
            "probe",
            (),
            (),
            (Trial("empty", 1, (action,), ()), Trial("loaded", 1, (action,), ())),
        )
        self.assertEqual(1, len(audit.stage_plan(t)))
        self.assertEqual(2, len(audit.stage_plan(t, by_trial=True)))


class InterfaceAuditExitTests(unittest.TestCase):
    def test_failed_physical_number_is_not_an_interface_error(self):
        summary = {
            "trial_interfaces": [
                {
                    "expressions": [
                        {
                            "status": "synthetic_evaluation_completed",
                            "synthetic_result": False,
                        },
                        {"status": "manual_evidence_required"},
                    ]
                }
            ],
            "phase_calls": [{"status": "native_interface_call_completed"}],
        }
        self.assertEqual(audit.audit_exit_code(summary), 0)

    def test_missing_binding_or_failed_native_call_is_not_exit_zero(self):
        for summary in (
            {"trial_interfaces": [{"missing_ports": ["handle"]}]},
            {"trial_interfaces": [{"reading_errors": {"angle": "bad getter"}}]},
            {"phase_calls": [{"status": "interface_call_error"}]},
            {"original_prefix": {"trials": [{"status": "binding_or_execution_error"}]}},
        ):
            with self.subTest(summary=summary):
                self.assertEqual(audit.audit_exit_code(summary), 2)


if __name__ == "__main__":
    unittest.main()
