"""`oracle`: an agent that calls no model. It delivers a design, and then a binding, that are already known.

Two uses. It checks an installation end to end without any model or login: `bench run -a oracle -t 3` drives
the whole Harness loop (author turn in the sandbox, reviewer turn in a new session, plan, simulation, audit,
verdict) and must end in a pass. And it is the worked example of an agent adapter (agent_adapter.py): a CLI
that runs one process per turn, keeps a session, and prints its turn as JSON lines.

Its "CLI" is the small program at the end of this file. For the task named in its prompt it copies the
matching bundled example (examples/evaluated_designs/<name>/{design,reviewer_binding}) into its working
directory. It is not a benchmark participant and its results are not scores.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from .agent_adapter import CliAdapter, private_copy

MODEL = "oracle"
CLI = r'''
import json, pathlib, shutil, sys, uuid
role, home, prompt_file, designs, session = sys.argv[1:6]
home, cwd = pathlib.Path(home), pathlib.Path.cwd()
store = home / "sessions"
store.mkdir(parents=True, exist_ok=True)
sid = session if session != "-" else str(uuid.uuid4())
record = store / (sid + ".json")
if session != "-" and not record.is_file():
    print(json.dumps({"type": "error", "message": "unknown session " + sid}))
    sys.exit(1)
state = json.loads(record.read_text()) if record.is_file() else {"turns": 0}
state["turns"] += 1
record.write_text(json.dumps(state))
print(json.dumps({"type": "session", "session_id": sid}), flush=True)
prompt = pathlib.Path(prompt_file).read_text(encoding="utf-8")
found = [d for d in sorted(pathlib.Path(designs).iterdir())
         if (d / "task.md").is_file() and (d / "task.md").read_text(encoding="utf-8").strip() in prompt]
if len(found) != 1:
    answer = {"status": "unsupported", "summary": "The oracle has no bundled design for this task.",
              "evidence_paths": [], "issues": ["no bundled example matches the task text"]}
else:
    source = found[0] / ("design" if role == "author" else "reviewer_binding")
    shutil.copytree(source, cwd, dirs_exist_ok=True)
    answer = {"status": "ready", "summary": "Delivered the bundled %s of %s (turn %d of this session)."
              % ("design" if role == "author" else "binding", found[0].name, state["turns"]),
              "evidence_paths": [], "issues": []}
print(json.dumps({"type": "message", "text": json.dumps(answer)}), flush=True)
print(json.dumps({"type": "completed", "model": "oracle", "usage": {"input_tokens": 0, "output_tokens": 0}}), flush=True)
'''


def bundled_designs():
    """The directory of bundled evaluated designs (see bench_setup.example_roots)."""
    from ..slim_harness.bench_setup import example_roots
    for base in example_roots():
        if (base / "evaluated_designs").is_dir():
            return base / "evaluated_designs"
    return None


class OracleAdapter(CliAdapter):
    default_model = MODEL
    shell_note = "This agent is the model-free oracle. "

    def check_settings(self, settings):
        designs = settings.get("designs")
        if set(settings) != {"designs"} or not isinstance(designs, str) or not Path(designs).is_dir():
            raise ValueError("The oracle's settings name its directory of bundled designs")

    def setup(self, options):
        designs = bundled_designs()
        if designs is None:
            raise ValueError("This distribution carries no bundled evaluated designs for the oracle")
        return {"designs": str(designs.resolve())}, {"cli": None, "cli_version": "built in"}

    def allowed_domains(self, settings):
        return []    # it calls nothing

    def read_paths(self, settings):
        return [settings["designs"]]

    def prepare_home(self, turn):
        (turn.launcher / "oracle_cli.py").write_text(CLI, encoding="utf-8")

    def command(self, turn):
        return ([turn.profile["cad_python"], "-I", str(turn.launcher / "oracle_cli.py"), turn.role, str(turn.home),
                 str(turn.prompt_file), turn.settings["designs"], turn.session_id or "-"], {})

    def events(self, line, turn):
        try:
            row = json.loads(line)
        except ValueError:
            return [{"type": "output", "text": line}]
        return [row] if isinstance(row, dict) else []

    def capture_session(self, turn, session_id):
        # The CLI could have replaced its record by a link to a file of the host; private_copy refuses that.
        private_copy(turn.home / "sessions" / (session_id + ".json"), turn.session_state / "session-record.json", turn.home)

    def restore_session(self, turn):
        target = turn.home / "sessions"
        target.mkdir(parents=True)
        shutil.copyfile(turn.session_seed / "session-record.json", target / (turn.session_id + ".json"))
