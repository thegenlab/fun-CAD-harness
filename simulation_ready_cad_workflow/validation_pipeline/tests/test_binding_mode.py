"""Protocol binding (`create --binding fresh`): the same-model reviewer settings and the final 40-minute limit."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..slim_harness import cli, modes, template_workflow as workflow
from . import test_template_workflow_preflight as preflight

TIME_LIMIT = {"status": "provider_error", "summary": "The turn reached its time limit.",
              "provider_error": {"kind": "timeout", "message": "time limit"}}
READY = {"status": "ready", "summary": "bound"}


class ReviewerRequestTests(unittest.TestCase):
    def test_fresh_binder_is_the_constructor_model_with_its_effort_and_context(self):
        request = modes.reviewer_request("cursor", "claude-fable-5-1-thinking-high", "high", "fresh", context_window=None)
        self.assertEqual(request, {"binding": "fresh", "reviewer_provider": "cursor",
                                   "reviewer_model": "claude-fable-5-1-thinking-high", "reviewer_reasoning_effort": "high"})
        codex = modes.reviewer_request("codex", "gpt-6-astra", "high", "fresh", context_window=1_000_000)
        self.assertEqual(codex["reviewer_context_window"], 1_000_000)

    def test_a_binding_mode_refuses_another_reviewer(self):
        for option in ({"provider": "codex"}, {"reviewer_model": "gpt-6-astra"}, {"reviewer_reasoning": "medium"},
                       {"executable": "codex"}, {"reviewer_context_window": 1_000_000}):
            with self.assertRaisesRegex(ValueError, "--reviewer-"):
                modes.reviewer_request("cursor", "m", "high", "fresh", **option)
        with self.assertRaisesRegex(ValueError, "Binding mode"):
            modes.reviewer_request("cursor", "m", "high", "self")

    def test_without_a_binding_mode_the_earlier_defaults_stay(self):
        self.assertEqual(modes.reviewer_request("cursor", "cursor-grok-4.6-xhigh", "xhigh", None),
                         {"reviewer_provider": "codex", "reviewer_model": "gpt-6-astra", "reviewer_reasoning_effort": "medium"})
        self.assertEqual(modes.reviewer_request("kimi", "kimi-code/k3", "medium", None), {})
        self.assertEqual(modes.reviewer_request("kimi", "kimi-code/k3", "medium", None, provider="kimi",
                                                reviewer_reasoning="high", reviewer_context_window=7),
                         {"reviewer_provider": "kimi", "reviewer_reasoning_effort": "high", "reviewer_context_window": 7})


class Worker:
    """Scripted responses; like a real client it opens a session when it has none and keeps it."""

    def __init__(self, responses, session=None, opens="new-session"):
        self.responses, self.calls, self.session_id, self.opens = list(responses), [], session, opens

    def run_turn(self, binding_dir, prompt, directory, timeout, **kwargs):
        self.session_id = self.session_id or self.opens
        self.calls.append({"prompt": prompt, "timeout": timeout, "session": self.session_id, **kwargs})
        return self.responses.pop(0)


Reviewer = Worker


def flow_for(reviewer, binding):
    return SimpleNamespace(reviewer=reviewer, publish=lambda *a, **k: None,
                           turn=lambda kind, call: call("turn-dir"),
                           state={"request": {"binding": binding} if binding else {}})


class BindingTimeLimitTests(unittest.TestCase):
    def turn(self, reviewer, binding, timeout=2400):
        replies = []
        response = workflow.review_turn(flow_for(reviewer, binding), "binding-dir", "fill", lambda: timeout, replies,
                                        sleep=lambda seconds: None, clock=lambda: 0.0)
        return response, replies

    def test_the_time_limit_is_final_with_a_binding_mode(self):
        reviewer = Reviewer([TIME_LIMIT, READY])
        response, _ = self.turn(reviewer, "fresh")
        self.assertEqual(response, TIME_LIMIT)
        self.assertEqual(len(reviewer.calls), 1)

    def test_without_a_binding_mode_a_stopped_turn_is_still_continued(self):
        reviewer = Reviewer([TIME_LIMIT, READY])
        with patch.dict("os.environ", clear=False) as environment:
            environment.pop("CADHARNESS_REVIEW_TIME_LIMIT_CONTINUES", None)
            environment.pop("CADHARNESS_REVIEW_SHARED_TIME_LIMIT", None)
            response, _ = self.turn(reviewer, None)
        self.assertEqual(response, READY)
        self.assertEqual(len(reviewer.calls), 2)

    def test_a_provider_interruption_is_continued_inside_the_same_limit(self):
        reviewer = Reviewer([{"status": "provider_error", "summary": "429 Too Many Requests"}, READY])
        response, _ = self.turn(reviewer, "fresh")
        self.assertEqual(response, READY)
        # 2400 s minus the 60 s back-off before "continue"; the clock itself does not advance here.
        self.assertEqual([call["timeout"] for call in reviewer.calls], [2400, 2340])

    def test_no_turn_is_sent_when_the_binding_has_under_a_minute_left(self):
        reviewer = Reviewer([READY])
        response, _ = self.turn(reviewer, "fresh", timeout=30)
        self.assertTrue(workflow.turn_time_limit(response))
        self.assertEqual(reviewer.calls, [])


class RevisionBindingTests(unittest.TestCase):
    """run_revision on the offline fixture of the template workflow tests."""

    def setUp(self):
        self.fixture = preflight.TemplateWorkflowPrecheckTests("test_assessment_error_remains_technical")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.flow = self.fixture.flow
        self.calls, self.ready_after, self.clock, self.edit_design, self.reply = [], 1, None, False, None
        self.fill_seconds = 1500.0  # a filling takes 25 minutes when a test drives the clock
        self.flow.reviewer = SimpleNamespace(run_turn=lambda *a, **k: self.fill("reviewer", *a, **k), session_id=None)
        self.flow.author = SimpleNamespace(run_turn=lambda *a, **k: self.fill("author", *a, **k), session_id="author-session")
        self.flow.state["request"] = modes.reviewer_request("cursor", "m", "high", "fresh")

    def fill(self, who, binding_dir, prompt, directory, timeout, **kwargs):
        self.calls.append({"who": who, "prompt": prompt, "timeout": timeout, "workspace": binding_dir})
        if self.clock is not None:
            self.clock["now"] += self.fill_seconds
        if self.edit_design:
            (self.fixture.design / "scene.json").write_text('{"changed": true}')
        if self.reply is not None:
            return dict(self.reply)
        if len(self.calls) < self.ready_after:
            return {"status": "needs_more_work"}
        (binding_dir / "binding.py").write_text("# fixture binding")
        return {"status": "ready"}

    def test_the_reviewer_binds_with_the_independent_role_and_the_constructor_is_not_asked(self):
        workflow.run_revision(self.flow)
        self.assertEqual([call["who"] for call in self.calls], ["reviewer"])
        self.assertTrue(self.calls[0]["prompt"].startswith(workflow.INDEPENDENT_BINDER_ROLE))
        self.assertEqual(self.flow.reviewer.session_id, None)

    def test_the_two_fillings_of_one_binding_share_forty_minutes(self):
        self.ready_after = 2
        self.clock = {"now": 100.0}
        with patch.object(workflow.time, "monotonic", lambda: self.clock["now"]):
            workflow.run_revision(self.flow)
        self.assertEqual([call["timeout"] for call in self.calls], [2400, 900])

    def test_harness_checks_between_the_fillings_do_not_use_the_binding_time(self):
        self.fixture.precheck_failures = 1  # the first binding fails the Harness precheck; one correction filling
        self.clock = {"now": 100.0}
        command = self.fixture.command

        def slow_precheck(argv, **kwargs):
            if argv[-2] == "precheck":
                self.clock["now"] += 1000.0
            return command(argv, **kwargs)
        with patch.object(workflow.time, "monotonic", lambda: self.clock["now"]), \
                patch.object(workflow, "run_bounded_subprocess", slow_precheck):
            workflow.run_revision(self.flow)
        self.assertEqual([call["timeout"] for call in self.calls], [2400, 900])

    def test_a_binding_that_reaches_its_limit_ends_the_evaluation_without_a_retry(self):
        self.reply, self.clock, self.fill_seconds = TIME_LIMIT, {"now": 100.0}, 2400.0
        with patch.object(workflow.time, "monotonic", lambda: self.clock["now"]):
            result = workflow.run_revision(self.flow)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((result["status"], result["template_binding_error"], result["binding_time_limit"]),
                         ("EVIDENCE_REQUIRED", True, True))
        self.assertEqual(result["issues"][0], workflow.BINDING_TIME_LIMIT_ISSUE)

    def test_a_turn_cut_before_the_forty_minutes_are_used_is_not_the_binding_limit(self):
        """The project budget ran out, or a request timed out: a provider error as before, not the final limit."""
        self.reply, self.clock, self.fill_seconds = TIME_LIMIT, {"now": 100.0}, 600.0
        with patch.object(workflow.time, "monotonic", lambda: self.clock["now"]):
            result = workflow.run_revision(self.flow)
        self.assertEqual(result["status"], "provider_error")
        self.assertNotIn("binding_time_limit", result)

    def test_without_a_binding_mode_a_time_limit_stays_a_provider_error(self):
        self.flow.state["request"] = {}
        self.reply = TIME_LIMIT
        with patch.object(workflow.time, "sleep", lambda seconds: None):
            result = workflow.run_revision(self.flow)
        self.assertEqual(result["status"], "provider_error")
        self.assertNotIn("binding_time_limit", result)

    def test_without_a_binding_mode_each_filling_has_its_own_limit(self):
        self.flow.state["request"] = {}
        self.ready_after = 2
        workflow.run_revision(self.flow)
        self.assertEqual([(call["who"], call["timeout"]) for call in self.calls], [("reviewer", 2400), ("reviewer", 2400)])


class CreateValidationTests(unittest.TestCase):
    def setUp(self):
        fixture = preflight.TemplateWorkflowPrecheckTests("test_assessment_error_remains_technical")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.workspace = fixture.root / "workspace"
        self.workspace.mkdir()

    def start(self, **options):
        return cli.start(self.workspace, "p", None, mode="benchmark", template_family="BM25", **options)

    def test_a_refused_reviewer_option_creates_nothing(self):
        with self.assertRaisesRegex(ValueError, "--reviewer-"):
            self.start(binding="fresh", reviewer_model="gpt-6-astra")
        self.assertFalse((self.workspace / ".runtime_runs").exists())

if __name__ == "__main__":
    unittest.main()
