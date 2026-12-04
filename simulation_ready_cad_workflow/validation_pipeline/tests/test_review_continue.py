from types import SimpleNamespace

from simulation_ready_cad_workflow.validation_pipeline.slim_harness import template_workflow as tw

RATE = {"status": "provider_error", "summary": "exceeded retry limit, last status: 429 Too Many Requests",
        "provider_error": {"kind": "quota", "message": "exceeded retry limit, last status: 429 Too Many Requests",
                           "needs_external_action": True}}
CAPACITY = {"status": "provider_error", "summary": "Selected model is at capacity. Please try a different model.",
            "provider_error": {"kind": "provider", "message": "Selected model is at capacity. Please try a different model."}}
USAGE = {"status": "provider_error", "summary": "You've hit your usage limit. Try again in 3 days.",
         "provider_error": {"kind": "quota", "message": "You've hit your usage limit. Try again in 3 days. (429)"}}
READY = {"status": "ready", "summary": "bound"}


class Reviewer:
    """Records each call; a provider error leaves its session retained, as the formal sandbox does."""

    def __init__(self, responses):
        self.responses, self.calls, self.session_id, self.sessions = list(responses), [], None, 0

    def run_turn(self, binding_dir, prompt, directory, timeout, **kwargs):
        if self.session_id is None:
            self.sessions += 1
            self.session_id = "s%d" % self.sessions
        self.calls.append({"prompt": prompt, "session": self.session_id, **kwargs})
        return self.responses.pop(0)


def flow_for(reviewer):
    return SimpleNamespace(reviewer=reviewer, publish=lambda *a, **k: None,
                           turn=lambda kind, call: call("turn-dir"))


def test_rate_limit_and_capacity_continue_the_same_session():
    reviewer, replies, slept = Reviewer([RATE, CAPACITY, READY]), [], []
    response = tw.review_turn(flow_for(reviewer), "binding", "review prompt", lambda: 2400, replies, sleep=slept.append)
    assert response == READY
    assert [c["prompt"] for c in reviewer.calls] == ["review prompt", tw.REVIEW_CONTINUE_PROMPT, tw.REVIEW_CONTINUE_PROMPT]
    assert {c["session"] for c in reviewer.calls} == {"s1"} and all(c["fresh"] is False for c in reviewer.calls)
    assert slept == [60, 120]
    assert [r["continued_after_seconds"] for r in replies] == [60, 120]
    assert reviewer.session_id is None  # the next filling starts a new session


def test_usage_limit_and_login_failures_are_not_continued():
    for error in (USAGE, {"status": "provider_error", "summary": "401 Unauthorized",
                          "provider_error": {"kind": "auth", "message": "401 Unauthorized"}}):
        reviewer, slept = Reviewer([error]), []
        assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 1, [], sleep=slept.append) == error
        assert len(reviewer.calls) == 1 and slept == []


def test_continuation_is_bounded_and_each_filling_gets_a_new_session():
    reviewer, replies, slept = Reviewer([RATE] * (tw.REVIEW_CONTINUE_RETRIES + 1) + [READY]), [], []
    flow = flow_for(reviewer)
    assert tw.review_turn(flow, "b", "p", lambda: 1, replies, sleep=slept.append) == RATE
    assert len(reviewer.calls) == tw.REVIEW_CONTINUE_RETRIES + 1
    assert slept == [60, 120, 240, 300, 300, 300]
    assert tw.review_turn(flow, "b", "p", lambda: 1, replies, sleep=slept.append) == READY
    assert reviewer.calls[-1]["session"] == "s2" and reviewer.calls[-1]["prompt"] == "p"


def test_no_retained_session_means_no_continuation():
    class Ephemeral(Reviewer):
        def run_turn(self, *args, **kwargs):
            response = super().run_turn(*args, **kwargs)
            self.session_id = None
            return response

    reviewer = Ephemeral([RATE, READY])
    assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 1, [], sleep=lambda s: None) == RATE
    assert len(reviewer.calls) == 1


TIME_LIMIT = {"status": "provider_error", "summary": "The Harness stopped this sandbox turn at its time limit.",
              "provider_error": {"kind": "timeout", "message": "The Harness stopped this sandbox turn at its time limit."}}


def test_time_limit_continues_the_same_session_a_bounded_number_of_times():
    reviewer, replies = Reviewer([TIME_LIMIT, READY]), []
    assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 1, replies, sleep=lambda s: None) == READY
    assert [c["prompt"] for c in reviewer.calls] == ["p", tw.REVIEW_TIME_LIMIT_PROMPT]
    assert {c["session"] for c in reviewer.calls} == {"s1"}
    capped = Reviewer([TIME_LIMIT] * (tw.REVIEW_TIME_LIMIT_CONTINUES + 2))
    assert tw.review_turn(flow_for(capped), "b", "p", lambda: 1, [], sleep=lambda s: None) == TIME_LIMIT
    assert len(capped.calls) == tw.REVIEW_TIME_LIMIT_CONTINUES + 1


def test_rerun_resumes_the_saved_session_once_and_restores_its_files(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(); new.mkdir()
    (old / "binding.py").write_text("PROTOCOL = {}\n")
    reviewer, replies = Reviewer([READY, READY]), []
    reviewer.session_id = None
    flow = flow_for(reviewer)
    flow.resume_review_session, flow.resume_review_files = "s9", str(old)

    def run_turn(binding_dir, prompt, directory, timeout, **kwargs):
        reviewer.calls.append({"prompt": prompt, "session": reviewer.session_id, **kwargs})
        return reviewer.responses.pop(0)
    reviewer.run_turn = run_turn
    assert tw.review_turn(flow, str(new), "p", lambda: 1, replies, sleep=lambda s: None) == READY
    assert reviewer.calls[0]["session"] == "s9" and reviewer.calls[0]["prompt"].startswith("continue")
    assert (new / "binding.py").read_text() == "PROTOCOL = {}\n"
    assert replies[0]["resumed_session"] == "s9" and flow.resume_review_session is None
    tw.review_turn(flow, str(new), "p", lambda: 1, [], sleep=lambda s: None)
    assert reviewer.calls[1]["session"] is None and reviewer.calls[1]["prompt"] == "p"


def test_budgeted_wrapper_is_unwrapped_for_the_session():
    inner = Reviewer([RATE, READY])
    wrapper = SimpleNamespace(worker=inner, budget=object(), run_turn=inner.run_turn)
    assert tw.review_turn(flow_for(wrapper), "b", "p", lambda: 1, [], sleep=lambda s: None) == READY
    assert {c["session"] for c in inner.calls} == {"s1"} and inner.session_id is None


def test_relay_gateway_timeouts_continue_the_same_session():
    """Messages observed from the relay.example.com relay on CE (2026-11-13)."""
    for message in ('API Error: 524 {"title":"Error 524: A timeout occurred","status":524,'
                    '"error_name":"origin_response_timeout","zone":"relay.example.com"}',
                    "API Error: 503 No service resources are currently available, please try again later / No service capacity is currently available"):
        error = {"status": "provider_error", "summary": message,
                 "provider_error": {"kind": "quota", "message": message}}
        reviewer, slept = Reviewer([error, READY]), []
        assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 1, [], sleep=slept.append) == READY
        assert slept == [60] and [c["prompt"] for c in reviewer.calls] == ["p", tw.REVIEW_CONTINUE_PROMPT]


def test_campaign_can_shorten_the_backoff():
    import os
    old = os.environ.get("CADHARNESS_REVIEW_CONTINUE_BACKOFF")
    os.environ["CADHARNESS_REVIEW_CONTINUE_BACKOFF"] = "10,20"
    try:
        assert [tw.review_continue_delay(n) for n in range(4)] == [10, 20, 20, 20]
    finally:
        if old is None:
            os.environ.pop("CADHARNESS_REVIEW_CONTINUE_BACKOFF")
        else:
            os.environ["CADHARNESS_REVIEW_CONTINUE_BACKOFF"] = old
    assert [tw.review_continue_delay(n) for n in range(4)] == [60, 120, 240, 300]


def test_campaign_can_raise_the_continue_budget():
    import os
    old = os.environ.get("CADHARNESS_REVIEW_CONTINUE_RETRIES")
    os.environ["CADHARNESS_REVIEW_CONTINUE_RETRIES"] = "12"
    try:
        reviewer, slept = Reviewer([RATE] * 10 + [READY]), []
        assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 1, [], sleep=slept.append) == READY
        assert len(reviewer.calls) == 11 and {c["session"] for c in reviewer.calls} == {"s1"}
        assert slept[-1] == 300
    finally:
        if old is None:
            os.environ.pop("CADHARNESS_REVIEW_CONTINUE_RETRIES")
        else:
            os.environ["CADHARNESS_REVIEW_CONTINUE_RETRIES"] = old


def test_time_limit_is_final_when_the_campaign_sets_zero_continues(monkeypatch):
    monkeypatch.setenv("CADHARNESS_REVIEW_TIME_LIMIT_CONTINUES", "0")
    reviewer, replies, slept = Reviewer([TIME_LIMIT, READY]), [], []
    assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 2400, replies, sleep=slept.append) == TIME_LIMIT
    assert len(reviewer.calls) == 1 and slept == [] and replies == []


class TimedReviewer(Reviewer):
    """Each turn advances the clock by its scripted duration and records the limit it was given."""

    def __init__(self, responses, durations, now):
        super().__init__(responses)
        self.durations, self.now, self.limits = list(durations), now, []

    def run_turn(self, binding_dir, prompt, directory, timeout, **kwargs):
        self.limits.append(timeout)
        self.now[0] += self.durations.pop(0)
        return super().run_turn(binding_dir, prompt, directory, timeout, **kwargs)


def shared(monkeypatch):
    monkeypatch.setenv("CADHARNESS_REVIEW_SHARED_TIME_LIMIT", "1")
    monkeypatch.setenv("CADHARNESS_REVIEW_TIME_LIMIT_CONTINUES", "0")
    monkeypatch.setenv("CADHARNESS_REVIEW_CONTINUE_BACKOFF", "10,20")


def test_shared_limit_gives_a_continued_turn_only_the_time_left(monkeypatch):
    shared(monkeypatch)
    now = [1000.0]
    reviewer = TimedReviewer([CAPACITY, CAPACITY, READY], [600, 300, 50], now)
    slept, replies = [], []
    response = tw.review_turn(flow_for(reviewer), "b", "p", lambda: 2400, replies,
                              sleep=lambda seconds: (slept.append(seconds), now.__setitem__(0, now[0] + seconds)),
                              clock=lambda: now[0])
    assert response == READY and {c["session"] for c in reviewer.calls} == {"s1"}
    # 2400 s in all: 600 used + 10 backoff -> 1790 left; then 300 more + 20 backoff -> 1470 left.
    assert reviewer.limits == [2400, 1790, 1470] and slept == [10, 20]


def test_shared_limit_stops_when_an_interruption_leaves_no_time(monkeypatch):
    shared(monkeypatch)
    now = [0.0]
    reviewer = TimedReviewer([CAPACITY, READY], [2380], now)
    replies, slept = [], []
    response = tw.review_turn(flow_for(reviewer), "b", "p", lambda: 2400, replies, sleep=slept.append, clock=lambda: now[0])
    assert tw.turn_time_limit(response) and not tw.transient_provider_error(response)
    assert len(reviewer.calls) == 1 and slept == [] and replies == [CAPACITY]
    assert reviewer.session_id is None


def test_shared_limit_counts_the_interrupted_turns_of_a_resumed_session(monkeypatch):
    shared(monkeypatch)
    now = [0.0]
    reviewer = TimedReviewer([READY], [100], now)
    flow = flow_for(reviewer)
    flow.resume_review_session, flow.resume_review_files, flow.resume_review_elapsed = "saved", None, 900.0
    assert tw.review_turn(flow, "b", "p", lambda: 2400, [], sleep=lambda s: None, clock=lambda: now[0]) == READY
    assert reviewer.limits == [1500] and reviewer.calls[0]["session"] == "saved"
    spent = flow_for(TimedReviewer([READY], [1], now))
    spent.resume_review_session, spent.resume_review_files, spent.resume_review_elapsed = "saved", None, 2390.0
    response = tw.review_turn(spent, "b", "p", lambda: 2400, [], sleep=lambda s: None, clock=lambda: now[0])
    assert tw.turn_time_limit(response) and spent.reviewer.calls == []


def test_without_the_shared_limit_every_turn_keeps_its_full_limit(monkeypatch):
    monkeypatch.delenv("CADHARNESS_REVIEW_SHARED_TIME_LIMIT", raising=False)
    now = [0.0]
    reviewer = TimedReviewer([CAPACITY, READY], [2000, 10], now)
    flow = flow_for(reviewer)
    flow.resume_review_session, flow.resume_review_files, flow.resume_review_elapsed = "saved", None, 2390.0
    assert tw.review_turn(flow, "b", "p", lambda: 2400, [], sleep=lambda s: None, clock=lambda: now[0]) == READY
    assert reviewer.limits == [2400, 2400]


def test_a_resumed_review_is_given_its_instructions_again(tmp_path):
    reviewer = Reviewer([READY])
    flow = flow_for(reviewer)
    flow.resume_review_session, flow.resume_review_files = "s9", None
    tw.review_turn(flow, str(tmp_path), "FULL INSTRUCTIONS WITH NEW PATHS", lambda: 1, [], sleep=lambda s: None)
    prompt = reviewer.calls[0]["prompt"]
    assert prompt.startswith("continue") and prompt.endswith("FULL INSTRUCTIONS WITH NEW PATHS")
    assert str(tmp_path) in prompt and tw.REVIEW_RESUME_INSTRUCTIONS in prompt


NO_RESPONSE = {"status": "provider_error", "summary": "Original client completion and cleanup are required",
               "provider_error": {"kind": "response", "message": "Original client completion and cleanup are required"},
               "sandbox": {"client_completed": True}}


def test_a_turn_that_ended_without_its_final_response_is_asked_for_it_in_the_same_session():
    reviewer, replies, slept = Reviewer([NO_RESPONSE, READY]), [], []
    assert tw.review_turn(flow_for(reviewer), "b", "p", lambda: 2400, replies, sleep=slept.append) == READY
    assert [c["prompt"] for c in reviewer.calls] == ["p", tw.REVIEW_RESPONSE_PROMPT] and {c["session"] for c in reviewer.calls} == {"s1"}
    assert slept == [0]                                                 # asked at once, no backoff charged to the time limit
    cancelled = {**NO_RESPONSE, "sandbox": {"client_completed": False}}  # a turn the Harness cancelled is not continued
    stopped = Reviewer([cancelled, READY])
    assert tw.review_turn(flow_for(stopped), "b", "p", lambda: 2400, [], sleep=slept.append) == cancelled and len(stopped.calls) == 1
    bounded = Reviewer([NO_RESPONSE] * 5)
    assert tw.review_turn(flow_for(bounded), "b", "p", lambda: 2400, [], sleep=lambda s: None) == NO_RESPONSE
    assert len(bounded.calls) == 1 + tw.REVIEW_RESPONSE_CONTINUES
    assert not tw.response_missing(RATE) and not tw.response_missing(TIME_LIMIT) and not tw.response_missing(READY)
