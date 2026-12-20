"""`bench run` for many tasks: one output directory, rolling dispatch, resume by running the command again.

The output directory is a Harness workspace of its own:

    DIR/bench.json                      what is being run (agent, model, reasoning) - fixed at the first run
    DIR/state.json                      one row per task: queued, running, done or stopped, with its dispatches
    DIR/logs/tNN-K.log                  output of the K-th dispatch of task NN
    DIR/benchmark_templates/            the task set used by this run
    DIR/.runtime_runs/projects/tNN/     the project of task NN (design, binding, results, trajectories)
    DIR/results.json, DIR/metadata.yaml written by `bench report`

`bench submit DIR -o SUBMISSION` writes the designs and bindings in the layout the benchmark evaluates, with the
agent turns redacted for publication (`submission_redact`).

Every task is one child process of the normal Harness entry, inside the sandbox. A task that ended is
never dispatched again; a task that was interrupted or stopped on a runtime fault continues in its own
project (same sessions, same budget) the next time the same command is run.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time

from . import bench, host_mode, submission_redact
from .sample_outcome import classify

AGENTS = {"kimi": "kimi", "codex": "codex", "claude-code": "claude", "cursor": "cursor"}
# Protocol v1 runs every agent at one reasoning effort unless the run names another: the constructor's and,
# with it, the reviewer's. (Kimi K3 runs at high whatever is asked; a run that asked for less had every
# delivered turn refused for the mismatch.)
REASONING = "high"
TASK_DATA = ("tasks.json", "families", "prompts", "requirements")   # what a benchmark run needs of the task set
DONE, STOPPED = "done", "stopped"   # done: decided (passed or not); stopped: runtime fault or interruption
CPUS_PER_TASK, GIB_PER_TASK = 2, 8
POLL_SECONDS = 2.0


def provider_of(agent):
    """The Harness provider name of an agent: a built-in one, or a configured agent adapter's own name."""
    if agent in AGENTS:
        return AGENTS[agent]
    from ..benchmark_sandbox import agent_adapter
    if not agent_adapter.valid_name(agent):
        raise ValueError("Agent must be one of " + ", ".join(AGENTS) + ", or an agent adapter set up with "
                         "`bench setup -a NAME --adapter package.module:Class`")
    agent_adapter.require(agent)     # says so when it is not set up, or its module cannot be imported here
    return agent


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_tasks(spec, count):
    """Task numbers for 'all', or a list such as '1-10,25'."""
    if spec in (None, "", "all"):
        return list(range(1, count + 1))
    chosen = set()
    for part in str(spec).split(","):
        low, dash, high = part.strip().partition("-")
        if not low.isdigit() or (dash and not high.isdigit()):
            raise ValueError(f"Tasks are numbers and ranges such as 1-10,25, not {part!r}")
        chosen.update(range(int(low), int(high or low) + 1))
    if not chosen or min(chosen) < 1 or max(chosen) > count:
        raise ValueError(f"Task numbers run from 1 to {count}")
    return sorted(chosen)


def shard(tasks, spec):
    """The I-th of N interleaved parts of a task list, for 'I/N'."""
    if not spec:
        return tasks
    index, _, total = str(spec).partition("/")
    if not (index.isdigit() and total.isdigit()) or not 1 <= int(index) <= int(total):
        raise ValueError("--shard is I/N with 1 <= I <= N")
    return [task for position, task in enumerate(tasks) if position % int(total) == int(index) - 1]


def recommended_jobs():
    """Parallel tasks this machine carries: 2 CPUs and 8 GiB each (a simulation runs 3 solver threads)."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        gib = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (AttributeError, ValueError, OSError):
        gib = GIB_PER_TASK
    return max(1, min(cpus // CPUS_PER_TASK, int(gib // GIB_PER_TASK)))


@contextmanager
def owned(directory):
    """One supervisor per output directory."""
    from ..runtime.file_lock import lock_file
    with (Path(directory) / "bench.lock").open("w") as handle:
        try:
            lock_file(handle.fileno(), blocking=False)
        except OSError:
            raise ValueError(f"Another bench run is working in {directory}") from None
        yield


def prepare(directory, *, agent, model, reasoning, tasks, code_root, data_root=None, sandbox="full", internal_mixed=False):
    """Create or reopen an output directory; the agent and model of an existing one cannot change. `sandbox`
    is formal_compute.sandbox_kind: a run any part of which was not made in the full sandbox on the machine's own
    kernel records how it was made."""
    directory = Path(directory).resolve()
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    data_root = data_root or Path(code_root) / "benchmark_templates"
    templates = directory / "benchmark_templates"
    if not templates.is_dir():
        # The template library belongs to the Harness; the task data comes from the installed benchmark.
        library = Path(code_root) / "benchmark_templates"
        templates.mkdir()
        for path in library.iterdir():
            if path.is_file():
                shutil.copy2(path, templates / path.name)
        for name in TASK_DATA:
            source = Path(data_root) / name
            if source.is_dir():
                shutil.copytree(source, templates / name, ignore=shutil.ignore_patterns("__pycache__"))
            elif source.is_file():
                shutil.copy2(source, templates / name)
    index = {row["id"]: row for row in bench.read(templates / "tasks.json")["tasks"]}
    selected = parse_tasks(tasks, len(index)) if not isinstance(tasks, list) else tasks
    settings = {"benchmark": bench.BENCHMARK, "protocol": bench.PROTOCOL, "agent": agent, "model": model,
                "reasoning": reasoning or REASONING}
    if internal_mixed:
        if (agent, model, settings["reasoning"]) != bench.MIXED_AUTHOR:
            raise ValueError("--internal-mixed requires Codex gpt-6.3-astra high")
        settings["protocol"] = bench.MIXED
    config_path, state_path = directory / "bench.json", directory / "state.json"
    if config_path.is_file():
        config = bench.read(config_path)
        if reasoning is None:
            settings["reasoning"] = config.get("reasoning")   # a run keeps the effort it was started with
        changed = [key for key in ("agent", "model", "reasoning", "protocol") if config.get(key) != settings[key]]
        if changed:
            raise ValueError(f"{directory} was started with another {', '.join(changed)}; use a new output directory")
        state = bench.read(state_path)
        if sandbox != "full" and config.get("sandbox") != sandbox:
            config["sandbox"] = sandbox
            save(config_path, config)
    else:
        config = {**settings, "sandbox": sandbox, "created_utc": now()}
        state = {"tasks": {}}
        save(config_path, config)
    for task in selected:
        state["tasks"].setdefault(str(task), {"task": task, "family": index[task]["family"], "project": "t%02d" % task,
                                              "state": "queued", "dispatches": []})
    for row in state["tasks"].values():
        # A row left running by a supervisor that died, and every stopped row, continues in its project.
        if row["state"] in ("running", STOPPED):
            row.update(state="queued")
    save(state_path, state)
    return directory, config, state, selected


def check_task_protocol(directory, config, row):
    """Do not resume or publish tasks copied from a differently configured run."""
    project = directory / ".runtime_runs/projects" / row["project"]
    workflow = project / "workflow.json"
    if not workflow.is_file():
        raise ValueError(f"{project.name}: missing workflow for protocol check")
    request = bench.read(workflow).get("request") or {}
    try:
        protocol = bench.result_protocol(request)
    except ValueError as error:
        raise ValueError(f"{project.name}: {error}") from error
    if (protocol != config["protocol"] or request.get("mode") != "benchmark"
            or request["worker_provider"] != AGENTS.get(config["agent"], config["agent"])
            or (config.get("model") and request["model"] != config["model"])
            or request["reasoning_effort"] != config["reasoning"]):
        raise ValueError(f"{project.name}: task protocol or constructor conflicts with bench.json")
    result_file = project / bench.RESULT_FILE
    if result_file.is_file():
        result = bench.read(result_file)
        expected = {"protocol": protocol, "worker_provider": request["worker_provider"],
                    "model": request["model"], "reasoning": request["reasoning_effort"]}
        if protocol == bench.MIXED:
            expected.update(reviewer_model=request["reviewer_model"],
                            reviewer_reasoning=request["reviewer_reasoning_effort"])
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{project.name}: result protocol or models conflict with workflow.json")


def task_command(directory, config, row, python=sys.executable):
    """The child process of one dispatch: a new attempt, or the continuation of an existing project."""
    command = [python, "-P", "-m", __package__, "--workspace", str(directory)]
    if (directory / ".runtime_runs/projects" / row["project"] / "workflow.json").is_file():
        check_task_protocol(directory, config, row)
        return command + ["resume", row["project"]]
    command += ["--worker-provider", provider_of(config["agent"])]
    if config.get("model"):
        command += ["--model", config["model"]]
    if config.get("reasoning"):
        command += ["--reasoning", config["reasoning"]]
    command += ["bench", "_task"]
    if config.get("protocol") == bench.MIXED:
        command.append("--internal-mixed")
    return command + ["--task", str(row["task"]), "--project", row["project"]]


def brief(error, limit=200):
    """What stopped a task, in one line. A client prints its error after everything the turn wrote before it
    (tool output included), so the end of the message says what happened and its start does not: the last
    line that starts with "error", else the last line."""
    if not isinstance(error, dict):
        return str(error)[:limit]
    lines = [line.strip() for line in str(error.get("message") or "").splitlines() if line.strip()]
    line = next((line for line in reversed(lines) if line.lower().startswith("error")), lines[-1] if lines else "no message")
    return (str(error.get("kind") or "error") + ": " + line)[:limit]


def outcome(directory, row, exit_code):
    """State of a task whose child process ended, from the project's own evidence."""
    project = directory / ".runtime_runs/projects" / row["project"]
    found = classify(project, exit_code, row["dispatches"][-1]["log"] if row["dispatches"] else None)
    if found["state"] == "terminal":
        result = bench.write_result(directory, project)
        return {"state": DONE, "status": result["status"], "harness_status": found.get("harness_status"),
                "active_seconds": result.get("active_seconds"), "error": None, "blocking": False}
    return {"state": STOPPED, "status": None, "harness_status": found.get("harness_status"),
            "error": found.get("error"), "blocking": bool(found.get("dispatch_blocking"))}


def run(directory, *, agent, model=None, reasoning=None, tasks="all", jobs=None, shard_spec=None, internal_mixed=False,
        code_root=None, launch=None, sleep=time.sleep, announce=print):
    """Dispatch the selected tasks of an output directory until all have ended or dispatching is paused."""
    host_mode.refuse_benchmark(directory)
    provider_of(agent)
    if code_root is None:
        bench.benchmark()
        from funcadbench import tasks as benchmark_tasks
        code_root, data_root = Path(__file__).resolve().parents[3], benchmark_tasks.data_root()
    else:
        code_root, data_root = Path(code_root), None
    directory = Path(directory).resolve()
    sandbox = "full"
    if launch is None:
        bench.require_sandbox(directory)
        from ..benchmark_sandbox.formal_compute import sandbox_kind
        sandbox = sandbox_kind(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with owned(directory):
        directory, config, state, selected = prepare(directory, agent=agent, model=model, reasoning=reasoning,
                                                     tasks=tasks, code_root=code_root, data_root=data_root,
                                                     sandbox=sandbox, internal_mixed=internal_mixed)
        selected = set(shard(selected, shard_spec))
        jobs = jobs or recommended_jobs()
        launch = launch or (lambda command, log: subprocess.Popen(
            command, cwd=directory, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True))
        rows = [row for key, row in sorted(state["tasks"].items(), key=lambda item: int(item[0]))
                if row["task"] in selected]
        # Validate every restored project before the first parallel child starts.
        for row in rows:
            if row["state"] == DONE or (directory / ".runtime_runs/projects" / row["project"] / "workflow.json").is_file():
                check_task_protocol(directory, config, row)
        active, paused, stop, signalled = {}, None, [], False
        handlers = {name: signal.signal(name, lambda *_: stop.append(True)) for name in (signal.SIGINT, signal.SIGTERM)}
        announce(f"{len(rows)} tasks, {sum(row['state'] == DONE for row in rows)} already ended; {jobs} in parallel")
        try:
            while True:
                for key, (process, log) in list(active.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    log.close()
                    row = state["tasks"][key]
                    row.update(outcome(directory, row, code), ended_utc=now())
                    row["dispatches"][-1]["exit_code"] = code
                    del active[key]
                    announce(f"task {row['task']:>2}: " + (row["status"] if row["state"] == DONE
                                                           else "stopped (" + brief(row["error"], 160) + ")"))
                    if row.pop("blocking", False):
                        # Login, quota, sandbox or storage: starting more tasks would only repeat it.
                        paused = paused or {"task": row["task"], "error": row["error"]}
                queued = [row for row in rows if row["state"] == "queued"]
                while queued and len(active) < jobs and not paused and not stop:
                    row = queued.pop(0)
                    command = task_command(directory, config, row)
                    log_path = directory / "logs" / f"{row['project']}-{len(row['dispatches']) + 1}.log"
                    log = log_path.open("wb")
                    process = launch(command, log)
                    row["dispatches"].append({"started_utc": now(), "pid": getattr(process, "pid", None),
                                              "log": str(log_path), "command": command})
                    row.update(state="running")
                    active[str(row["task"])] = process, log
                state.update(updated_utc=now(), paused=paused)
                save(directory / "state.json", state)
                if not active and (paused or stop or not queued):
                    break
                if stop and not signalled:
                    signalled = True
                    for process, _ in active.values():
                        if process.poll() is None:
                            process.send_signal(signal.SIGTERM)  # the project supervisor stops its own work
                sleep(POLL_SECONDS)
        finally:
            for name, handler in handlers.items():
                signal.signal(name, handler)
        summary = summarise(state, selected)
        if paused:
            announce(f"Dispatching paused after task {paused['task']}: {brief(paused['error'])}. "
                     "Fix it and run the same command again; started tasks continue where they stopped.")
        return summary


def summarise(state, selected=None):
    rows = [row for row in state["tasks"].values() if selected is None or row["task"] in selected]
    count = lambda name: sum(row["state"] == name for row in rows)  # noqa: E731
    return {"tasks": len(rows), "passed": sum(row.get("status") == "passed" for row in rows),
            "not_passed": sum(row.get("status") == "not_passed" for row in rows),
            "running": count("running"), "queued": count("queued"), "stopped": count(STOPPED),
            "paused": state.get("paused"), "complete": bool(rows) and all(row["state"] == DONE for row in rows)}


def status(directory):
    """The run's configuration, counts, and one line per task."""
    host_mode.refuse_benchmark(directory)
    directory = Path(directory).resolve()
    config, state = bench.read(directory / "bench.json"), bench.read(directory / "state.json")
    lines = []
    for key, row in sorted(state["tasks"].items(), key=lambda item: int(item[0])):
        project = directory / ".runtime_runs/projects" / row["project"]
        ledger = bench.read(project / "construction_budget.json") if (project / "construction_budget.json").is_file() else {}
        workflow = bench.read(project / "workflow.json") if (project / "workflow.json").is_file() else {}
        lines.append({"task": row["task"], "family": row["family"], "state": row["state"], "status": row.get("status"),
                      "phase": workflow.get("phase"), "revision": workflow.get("revision"),
                      "active_minutes": round(ledger["active_seconds"] / 60, 1) if "active_seconds" in ledger else None,
                      "dispatches": len(row["dispatches"]), "error": row.get("error")})
    return {**config, **summarise(state), "rows": lines}


USAGE_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens")
USAGE_EVENTS = ("result", "turn.completed", "completed")   # Cursor and Claude Code; Codex; agent adapters


def turn_usage(turn):
    """Token usage one agent turn reported, normalised (input includes cached input), or None. Cursor, Claude
    Code and agent adapters report each call segment's own usage in a `result` (`completed`) event; Claude
    Code writes one more whenever a background task wakes it, so all of them are added. A turn that did not
    end normally has none. Codex's `turn.completed` is the thread's running total: only the last counts, and
    only without the rollout (`codex_threads`); Kimi is read from its session (`kimi_records`)."""
    from ..cold_start.token_watch import normalize_token_usage
    events = turn / "events.jsonl"
    lines = events.read_text(encoding="utf-8", errors="replace").splitlines() \
        if events.is_file() and not events.is_symlink() else []
    summed, running = None, None
    for line in lines:
        if '"usage"' not in line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") not in USAGE_EVENTS:
            continue
        usage = normalize_token_usage(event.get("usage"))
        if not usage:
            continue
        if event["type"] == "turn.completed":
            running = usage
        else:
            summed = {key: (summed or {}).get(key, 0) + usage.get(key, 0) for key in set(summed or {}) | set(usage)}
    return summed or running


def session_files(turn, pattern):
    """The agent's session files of a turn (under its `.benchmark-sandbox`), never through a link."""
    sandbox = turn / ".benchmark-sandbox"
    return [path for path in (sandbox.rglob(pattern) if sandbox.is_dir() else ())
            if path.is_file() and not path.is_symlink()]


def kimi_records(turn):
    """Kimi CLI writes one usage record per model request into its session (`wire.jsonl`), not into its
    output. The session is restored into every later turn, so the same records recur: they are returned
    as raw lines, for the caller to count each once."""
    found = set()
    for wire in session_files(turn, "wire.jsonl"):
        for line in wire.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"usage.record"' in line and '"turn"' in line:
                found.add(line)
    return found


def codex_threads(turn):
    """{thread: usage} from Codex's rollouts. Codex resumes one thread across a role's turns and reports the
    thread's running total (`token_count.total_token_usage`), also in `turn.completed`; the rollout is
    restored into every later turn and records the total after each model response, so the largest total
    of a thread is its usage, interrupted calls included."""
    from ..cold_start.token_watch import normalize_token_usage
    found = {}
    for rollout in session_files(turn, "rollout-*.jsonl"):
        thread = rollout.stem[-36:]
        for line in rollout.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"token_count"' not in line:
                continue
            try:
                info = json.loads(line)["payload"]["info"]
                usage = normalize_token_usage(info["total_token_usage"])
            except (ValueError, KeyError, TypeError):
                continue
            if usage and usage["total_tokens"] >= found.get(thread, {}).get("total_tokens", -1):
                found[thread] = usage
    return found


def role_of(turn):
    """`constructor` for the author's turns, `reviewer` for the binding turns."""
    return "constructor" if turn.name.partition("_")[2].startswith("author") else "reviewer"


def task_usage(project):
    """Token usage of a task's agent turns, summed per role: `constructor` (the author) and `reviewer` (every
    binding turn). `turns` and `turns_with_usage` say how much was reported; a turn without a report
    (interrupted Cursor, Claude Code or adapter turns) is missing from the sums, so they are a lower bound.
    None when the task has no agent turn."""
    from ..cold_start.token_watch import normalize_token_usage
    turns = sorted(turn for turn in (Path(project) / "worker_turns").glob("*") if (turn / "prompt.txt").is_file())
    if not turns:
        return None
    result, kimi, codex = {}, {}, {}
    for turn in turns:
        name = role_of(turn)
        role = result.setdefault(name, {**dict.fromkeys(USAGE_KEYS, 0), "turns": 0, "turns_with_usage": 0})
        role["turns"] += 1
        records, threads = kimi_records(turn), codex_threads(turn)
        usage = None if records or threads else turn_usage(turn)
        kimi.setdefault(name, set()).update(records)
        for thread, total in threads.items():
            known = codex.setdefault(name, {}).get(thread)
            if known is None or total["total_tokens"] > known["total_tokens"]:
                codex[name][thread] = total
        if usage:
            for key in USAGE_KEYS:
                role[key] += usage.get(key, 0)
        if records or threads or usage:
            role["turns_with_usage"] += 1
    for name, threads in codex.items():
        for usage in threads.values():
            for key in USAGE_KEYS:
                result[name][key] += usage.get(key, 0)
    for name, lines in kimi.items():
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("type") != "usage.record" or record.get("usageScope") != "turn":
                continue                 # a session-scope record restates the running total
            raw = record.get("usage")
            if not isinstance(raw, dict):
                continue
            usage = normalize_token_usage({"inputTokens": raw.get("inputOther", 0), "outputTokens": raw.get("output", 0),
                                           "cacheReadTokens": raw.get("inputCacheRead", 0),
                                           "cacheWriteTokens": raw.get("inputCacheCreation", 0)})
            for key in USAGE_KEYS:
                result[name][key] += (usage or {}).get(key, 0)
    return result


def report(directory, *, name=None, organization=None):
    """Write results.json and metadata.yaml in the leaderboard's entry format; needs every task ended. Each
    task's result carries its token usage (see `task_usage`); the leaderboard prices it."""
    host_mode.refuse_benchmark(directory)
    if not isinstance(organization, str) or not organization.strip():
        raise ValueError("Name who submits the entry: --organization (a lab, a company or your name)")
    directory = Path(directory).resolve()
    config, state = bench.read(directory / "bench.json"), bench.read(directory / "state.json")
    count = len(bench.read(directory / "benchmark_templates/tasks.json")["tasks"])
    rows = {int(key): row for key, row in state["tasks"].items()}
    missing = [task for task in range(1, count + 1) if rows.get(task, {}).get("state") != DONE]
    summary = summarise(state)
    if missing:
        return {**summary, "complete": False, "tasks_not_ended": missing}
    results = {}
    for task in range(1, count + 1):
        check_task_protocol(directory, config, rows[task])
        usage = task_usage(directory / ".runtime_runs/projects" / rows[task]["project"])
        results[str(task)] = {"status": rows[task]["status"], **({"usage": usage} if usage else {})}
    save(directory / "results.json", {"benchmark": bench.BENCHMARK, "results": results})
    minutes = [rows[task]["active_seconds"] / 60 for task in rows if rows[task].get("active_seconds") is not None]
    constructor = [entry["usage"]["constructor"] for entry in results.values()
                   if entry.get("usage", {}).get("constructor", {}).get("turns_with_usage")]
    tokens = [(usage["input_tokens"] + usage["output_tokens"]) / 1e6 for usage in constructor]
    ended = max(row["ended_utc"] for row in rows.values())
    mixed = config.get("protocol") == bench.MIXED
    lines = [
        "# Internal mixed-model run." if mixed else "# One entry on the FunCADBench leaderboard, written by `bench report`.",
        f"name: {json.dumps(name or config['model'] or config['agent'])}",
        f"organization: {json.dumps(organization.strip())}",
        f"model: {json.dumps(config['model'] or 'default')}",
        f"agent: {json.dumps(config['agent'])}",
        f"reasoning: {json.dumps(config['reasoning'] or 'default')}",
        *([f"reviewer_model: {bench.MIXED_REVIEWER[0]}", f"reviewer_reasoning: {bench.MIXED_REVIEWER[1]}"] if mixed else []),
        "", "track: internal" if mixed else "track: harness",
        f"protocol: {config.get('protocol', bench.PROTOCOL)}", f"date: {json.dumps(ended[:10])}",
        "# full; shared-proc: made in a container whose /proc the sandbox shared; gvisor: the full sandbox in a",
        "# gVisor kernel (a container that refuses a new /proc), whose sandbox starts take longer.",
        f"sandbox: {config.get('sandbox', 'full')}",
        "# Where the submission written by `bench submit` can be downloaded. Publish that directory, not this",
        "# run directory: the run directory also holds the agents' private session files.",
        'artifacts: ""', "",
        "# Per-task medians: active time over all tasks; the constructor's tokens over the tasks whose usage was",
        "# reported (each task's usage is in results.json). The leaderboard prices it; no cost is entered here.",
        "medians:", f"  active_minutes: {round(statistics.median(minutes), 1) if minutes else 0}"]
    if tokens:
        lines.append(f"  tokens_millions: {round(statistics.median(tokens), 2)}")
    lines.append("")
    (directory / "metadata.yaml").write_text("\n".join(lines), encoding="utf-8")
    return {**summary, "results": str(directory / "results.json"), "metadata": str(directory / "metadata.yaml")}


TRAJECTORY_FILES = ("prompt.txt", "events.jsonl", "response.json", "timing.segments.json")


def trajectory(project, target):
    """Copy what the protocol asks a harness-track submission to carry beside the design and the binding: every
    agent turn of the task (the constructor's and each binding turn) as the Harness recorded it, and the task's
    time ledger. Only the files the Harness keeps beside a turn are taken. A turn's own folder of the sandbox
    (`.benchmark-sandbox`) holds the agent's private session files, with its login, and is never copied."""
    turns = project / "worker_turns"
    for turn in sorted(turns.iterdir()) if turns.is_dir() else ():
        if not (turn / "prompt.txt").is_file():
            continue                     # a step of the Harness itself (preparation, simulation, audit): no agent
        for name in TRAJECTORY_FILES:
            source = turn / name
            if source.is_file() and not source.is_symlink():
                (target / "trajectory" / turn.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target / "trajectory" / turn.name / name)
    ledger = project / "construction_budget.json"
    if ledger.is_file() and not ledger.is_symlink():
        shutil.copy2(ledger, target / "time.json")


def submit(directory, output, *, redact=True):
    """Write a run as a submission: for each ended task its result, its agent trajectories and its time ledger,
    and the design and binding of its last evaluation. A task that ended before any binding was delivered
    (not passed) has no design and binding to give, but its trajectories and time ledger still show how it
    failed. A task that has not ended is left out.

    The submitter publishes the submission, so by default its records are redacted (`submission_redact`:
    paths of this machine, the host name, credentials and e-mail addresses); `redaction.json` says what was
    replaced. `redact=False` keeps them as recorded."""
    host_mode.refuse_benchmark(directory)
    given = Path(directory).absolute()
    directory, output = Path(directory).resolve(), Path(output).resolve()
    state = bench.read(directory / "state.json")
    if output.exists():
        raise ValueError(f"{output} exists; a submission is written to a new directory")
    config = bench.read(directory / "bench.json")
    for row in state["tasks"].values():
        if row["state"] == DONE:
            check_task_protocol(directory, config, row)
    exported, without, not_ended = [], [], []
    for key, row in sorted(state["tasks"].items(), key=lambda item: int(item[0])):
        if row["state"] != DONE:
            not_ended.append(row["task"])
            continue
        project = directory / ".runtime_runs/projects" / row["project"]
        target = output / "tasks" / ("task-%02d" % row["task"])
        target.mkdir(parents=True)
        found = bench.last_evaluated(project)
        if found is None:
            without.append(row["task"])
        else:
            ignore = shutil.ignore_patterns("__pycache__", ".runtime_runs")
            shutil.copytree(found[0], target / "design", ignore=ignore)
            shutil.copytree(found[1], target / "binding", ignore=ignore)
            exported.append(row["task"])
        if (project / bench.RESULT_FILE).is_file():
            shutil.copy2(project / bench.RESULT_FILE, target / "result.json")
        trajectory(project, target)
    output.mkdir(parents=True, exist_ok=True)
    reported = [name for name in ("results.json", "metadata.yaml") if (directory / name).is_file()]
    for name in reported:
        shutil.copy2(directory / name, output / name)
    if redact:
        from .bench_setup import home
        record = submission_redact.redact(output, run_directories=sorted({directory, given}), installation=home(),
                                          code=Path(__file__).resolve().parents[3])   # as `run` uses it
    else:
        record = submission_redact.unredacted(output)
    return {"submission": str(output), "tasks": exported, "tasks_without_a_binding": without,
            "tasks_not_ended": not_ended, "complete": len(reported) == 2,
            "redaction": {key: record[key] for key in ("redaction", "replaced") if key in record},
            **({} if len(reported) == 2 else {"missing": "run `bench report` first"})}
