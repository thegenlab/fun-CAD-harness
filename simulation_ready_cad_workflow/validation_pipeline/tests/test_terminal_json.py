import pytest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_transport import terminal_json

READY = {"status": "ready", "summary": "binding filled {not json}", "evidence_paths": [], "issues": []}


def test_plain_json_is_unchanged():
    import json
    assert terminal_json(json.dumps(READY)) == READY


def test_sentence_before_the_object_is_accepted():
    """Kimi on CE (A2 re-judge, 2026-11-13) ended 20 completed reviews this way."""
    import json
    text = ("Both development probes confirm real, healthy mechanism behavior. The binding is complete and verified. "
            "Returning the required JSON.\n\n" + json.dumps(READY, ensure_ascii=False))
    assert terminal_json(text) == READY


def test_fenced_object_is_accepted():
    import json
    assert terminal_json("Done.\n```json\n" + json.dumps(READY, indent=2) + "\n```\n") == READY


def test_late_reply_after_an_opening_object_is_accepted():
    """Cursor (A2 BM03, 2026-11-14) appended its reply to a background task notice after the object."""
    import json
    text = json.dumps(READY) + "The full trial already finished and was reported. Status remains ready."
    assert terminal_json(text) == READY


def test_object_between_a_summary_and_a_late_reply_is_accepted():
    """Cursor (A2 BM03 second run): summary sentence, the object, then a reply to a background notice."""
    import json
    text = ("All five checks passed.\n\n" + json.dumps(READY) +
            "The background trial that finished is the one I already reported {as noted}.")
    assert terminal_json(text) == READY


def test_no_response_object_is_rejected():
    for text in ("I could not finish.", "partial {\"status\": \"ready\"", "an example {\"x\": 1} only"):
        with pytest.raises(ValueError):
            terminal_json(text)
