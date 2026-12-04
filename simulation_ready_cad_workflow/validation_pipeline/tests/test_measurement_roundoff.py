import unittest

from simulation_ready_cad_workflow.validation_pipeline.slim_harness import measurements

STEP = 0.6283185307179586  # 2*pi/10
SIGNALS = {"time_s": [0.0, 0.3, 0.45, 0.6], "dial.angle_rad": [0.0, 0.0, 0.3, 0.6283185307179577]}


class RoundoffBoundTest(unittest.TestCase):
    def test_bound_missed_only_by_roundoff_is_met_and_marked(self):
        """A2 BM18: one exact 2*pi/10 dial step measured 9e-16 short of the bound."""
        row = measurements.evaluate("span(window(signal('dial.angle_rad'), 0.0, 0.6)) >= %r" % STEP, SIGNALS)
        self.assertTrue(row["passed"])
        self.assertEqual(row["roundoff_tolerance_applied"], measurements.ROUNDOFF_RELATIVE)

    def test_real_shortfall_still_fails(self):
        signals = dict(SIGNALS, **{"dial.angle_rad": [0.0, 0.0, 0.3, 0.62]})
        row = measurements.evaluate("span(window(signal('dial.angle_rad'), 0.0, 0.6)) >= %r" % STEP, signals)
        self.assertFalse(row["passed"])
        self.assertNotIn("roundoff_tolerance_applied", row)

    def test_strict_and_upper_bounds(self):
        strict = measurements.evaluate("span(window(signal('dial.angle_rad'), 0.0, 0.6)) > %r" % STEP, SIGNALS)
        self.assertFalse(strict["passed"])
        upper = measurements.evaluate("-span(window(signal('dial.angle_rad'), 0.0, 0.6)) <= %r" % -STEP, SIGNALS)
        self.assertTrue(upper["passed"])

    def test_passing_bound_is_unchanged(self):
        row = measurements.evaluate("span(window(signal('dial.angle_rad'), 0.0, 0.6)) >= 0.5", SIGNALS)
        self.assertTrue(row["passed"])
        self.assertNotIn("roundoff_tolerance_applied", row)


if __name__ == "__main__":
    unittest.main()
