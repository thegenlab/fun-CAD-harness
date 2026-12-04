"""What an evaluation result becomes before the author reads it as feedback."""
from __future__ import annotations

import re

SHA256 = re.compile(r"[0-9a-f]{64}")


def without_digests(value):
    """Copy ``value`` without its SHA-256 digests.

    A result binds every file it rests on to a digest so that it can be checked
    later. The author revises a mechanism and cannot use them; in a real result
    they are most of the text. An entry whose value is a digest is left out, and
    so is a table or list that held nothing else.
    """
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return value
    kept = []
    for key, item in items:
        if isinstance(item, str) and SHA256.fullmatch(item):
            continue
        copy = without_digests(item)
        if copy in ({}, []) and item not in ({}, []):
            continue
        kept.append((key, copy))
    return dict(kept) if isinstance(value, dict) else [copy for _, copy in kept]


def transform_feedback(result: dict, mode: str | None) -> dict:
    """Return the feedback the author gets from a revision result.

    ``full`` (or ``None``) is the result without its digests.
    ``binary`` keeps only the top-level status, per-test pass/fail, and budget timing.
    """
    if mode is None or mode == "full":
        return without_digests(result)
    if mode == "binary":
        transformed: dict = {"status": result.get("status")}
        tests = result.get("tests") or result.get("completed_tests") or []
        transformed["tests"] = [
            {"test_id": t.get("test_id"), "passed": bool(t.get("physical_pass"))}
            for t in tests
            if isinstance(t, dict) and "test_id" in t
        ]
        if "budget_timing" in result:
            transformed["budget_timing"] = result["budget_timing"]
        return transformed
    raise ValueError(f"Unknown feedback mode: {mode!r}")
