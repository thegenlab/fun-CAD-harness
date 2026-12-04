"""Values of an agent's login that must not leave with what a turn publishes.

An agent CLI needs its login inside the sandbox, so a model can print it: `cat` of the credential file is
a tool call like any other. The turn's events are kept as the trajectory, and a submission publishes
trajectories. The clients that hand a login file to the CLI therefore look for its secret values in every
event before it is recorded, withhold them, and stop the turn.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

SECRET_NAME = re.compile(r"(?i)token|secret|password|api[_-]?key|^key$")
ASSIGNMENT = re.compile(r"""(?im)^\s*["']?([A-Za-z0-9_.-]+)["']?\s*[=:]\s*["']([^"'\r\n]+)["']""")
MINIMUM = 12        # shorter values are words, not credentials
MARK = "[login value withheld]"


def values_of(paths):
    """The secret values in the login files `paths`: of a JSON document, every string under a name that says
    token, secret, password or key; of any other text, the quoted value of such a name."""
    found = set()
    for path in paths:
        path = Path(path)
        files = [item for item in path.rglob("*") if item.is_file()] if path.is_dir() else [path]
        for item in files:
            try:
                if item.is_symlink() or item.stat().st_size > 1024 * 1024:
                    continue
                text = item.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            try:
                _named(json.loads(text), None, found)
            except ValueError:
                found.update(value for name, value in ASSIGNMENT.findall(text) if SECRET_NAME.search(name))
    return sorted((value for value in found if len(value) >= MINIMUM), key=len, reverse=True)


def _named(value, name, found):
    if isinstance(value, dict):
        for key, item in value.items():
            _named(item, str(key), found)
    elif isinstance(value, list):
        for item in value:
            _named(item, name, found)
    elif isinstance(value, str) and name is not None and SECRET_NAME.search(name):
        found.add(value)


def withhold(text, values):
    """(text without the values, whether one was there)."""
    present = [value for value in values if value in text]
    for value in present:
        text = text.replace(value, MARK)
    return text, bool(present)
