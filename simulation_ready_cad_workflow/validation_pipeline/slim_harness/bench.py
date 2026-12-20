"""FunCADBench commands (protocol v1). Everything runs inside the sandbox; there is no unsandboxed mode.

    bench setup [-a AGENT] ...      install the environments, the sandbox and an agent profile (bench_setup.py)
    bench doctor [--quick]          check the installation without calling a model
    bench run -a AGENT [-m MODEL] [--reasoning R] [-t TASKS] [-j N] -o DIR [--shard I/N]
        Runs the tasks (default: all 46) in DIR, N at a time. Each task is one attempt: benchmark mode,
        3 hours of active time, 300 s per formal simulation, the tests bound by the same model in a new
        session. Running the same command again continues: ended tasks are skipped, interrupted ones resume.
    bench status DIR
    bench report DIR --organization ORG [--name NAME]
        Writes DIR/results.json and DIR/metadata.yaml (the leaderboard's entry format). No model, no simulation.
    bench submit DIR -o SUBMISSION
        Copies each ended task's last evaluated design and its binding to SUBMISSION/tasks/task-NN/, with the
        run's results.json and metadata.yaml: the layout `funcadbench evaluate SUBMISSION` reads.
    bench replay PROJECT_DIR
        Evaluates a project's last evaluated design and binding again with the benchmark's evaluation
        program, without any model, and reports whether the recorded pass is reproduced. The replay has
        no 300 s simulation limit: that limit belongs to the run.

The bench commands are the Harness's connection to FunCADBench and need the `funcadbench` package with its
task data. The Harness itself runs without them.
    bench result PROJECT
        Writes one project's bench-result.json again from its state.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

from ..mechanism.io import write_json_atomic
from . import host_mode

BENCHMARK, PROTOCOL, BINDING = "FunCADBench", "v1", "fresh"
MIXED = "internal-v2-mixed"
MIXED_AUTHOR = ("codex", "gpt-6.3-astra", "high")
MIXED_REVIEWER = ("gpt-6-astra", "medium")
BUDGET_HOURS, SIMULATION_SECONDS, AUDIT_SECONDS = 3, 300, 600
RESULT_FILE, REPLAY_FILE = "bench-result.json", "bench-replay.json"
NOT_INSTALLED = ("FunCADBench is not installed: the bench commands need the funcadbench package and its task "
                 "data. The Harness itself works without them. To add them, get the FunCADBench repository and "
                 "run `funcad bench setup --benchmark /path/to/it` once")


def benchmark():
    """The funcadbench package, or a ValueError saying that the benchmark is not installed."""
    try:
        import funcadbench
        from funcadbench import tasks
        tasks.data_root()
    except (ImportError, FileNotFoundError):
        raise ValueError(NOT_INSTALLED) from None
    return funcadbench


def last_evaluated(project):
    """(design directory, binding directory) of the newest evaluation of a project that had a binding."""
    attempts = []
    for attempt in (Path(project) / "runs").glob("r*/template_runs/a*"):
        revision, index = attempt.parent.parent.name[1:], attempt.name[1:]
        if revision.isdigit() and index.isdigit() and (attempt / "reviewer_binding/binding.py").is_file():
            attempts.append((int(revision), int(index), attempt))
    if not attempts:
        return None
    attempt = max(attempts)[2]
    return attempt.parent.parent / "design", attempt / "reviewer_binding"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require_formal(workspace):
    host_mode.refuse_benchmark(workspace)
    if execution_mode(workspace) != "formal":
        raise ValueError("FunCADBench runs only inside the sandbox, and this installation has none. "
                         "Run `bench setup` first")


def require_sandbox(workspace=None):
    """Require the formal sandbox and, for a dispatch workspace, its compute profile."""
    _require_formal(workspace)
    if workspace is not None:
        from ..benchmark_sandbox import formal_compute
        try:
            formal_compute._profile(Path(workspace).resolve())
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"The sandbox is not configured for this run ({error}). Run `bench setup` first") from None


def task_family(workspace, task):
    """(task id, family id) for a task number 1-46 or a family id such as BM25."""
    index = Path(workspace) / "benchmark_templates" / "tasks.json"
    if not index.is_file():
        from .modes import BENCHMARK_DATA_MISSING
        raise ValueError(BENCHMARK_DATA_MISSING)
    for row in read(index)["tasks"]:
        if str(task).strip().upper() in (str(row["id"]), row["family"].upper()):
            return row["id"], row["family"]
    raise ValueError(f"Unknown FunCADBench task: {task!r}")


def execution_mode(workspace=None):
    """'formal' when this installation runs agents and authored programs in the sandbox."""
    from ..runtime.bounded_subprocess import BoundedSubprocessError
    from . import execution
    try:
        return execution.mode(workspace)
    except BoundedSubprocessError:
        return "unavailable"


def result_protocol(request):
    """Infer legacy protocol only from a complete, supported pair of roles."""
    author = (request.get("worker_provider"), request.get("model"), request.get("reasoning_effort"))
    reviewer = (request.get("reviewer_provider"), request.get("reviewer_model"),
                request.get("reviewer_reasoning_effort"))
    if request.get("binding") != BINDING or not all(author):
        raise ValueError("Incomplete benchmark protocol settings")
    if reviewer == author:
        protocol = PROTOCOL
    elif author == MIXED_AUTHOR and reviewer == ("codex", *MIXED_REVIEWER):
        protocol = MIXED
    else:
        raise ValueError("Reviewer does not match a supported benchmark protocol")
    if request.get("protocol", protocol) != protocol:
        raise ValueError("Recorded protocol disagrees with the reviewer")
    return protocol


def write_result(workspace, project):
    """bench-result.json for a project that `bench run` created; the verdict is the project's own."""
    host_mode.refuse_benchmark(workspace)
    project = Path(project)
    state = read(project / "workflow.json")
    request = state["request"]
    if request.get("mode") != "benchmark" or request.get("binding") is None:
        raise ValueError("Not a FunCADBench run: the project was not created by bench run")
    mode = read(project / "mode.json")
    task, family = task_family(workspace, mode["family"])
    ledger = project / "construction_budget.json"
    budget = read(ledger) if ledger.is_file() else {}
    hours = (budget.get("config") or {}).get("hours")
    result = {
        "benchmark": BENCHMARK, "protocol": result_protocol(request), "task": task, "family": family, "project": project.name,
        "binding": request["binding"], "model": request.get("model"),
        "worker_provider": request.get("worker_provider"), "reasoning": request.get("reasoning_effort"),
        "status": "passed" if state.get("complete_instance_pass") is True else "not_passed",
        "phase": state.get("phase"), "stop_reason": state.get("stop_reason"),
        "revisions": state.get("revision"), "budget_hours": hours,
        "active_seconds": budget.get("active_seconds"),
        "execution": execution_mode(workspace),
        "written_utc": datetime.now(timezone.utc).isoformat(),
    }
    if result["protocol"] == MIXED:
        result.update(reviewer_model=request["reviewer_model"], reviewer_reasoning=request["reviewer_reasoning_effort"])
    write_json_atomic(project / RESULT_FILE, result)
    return result


def run(workspace, task, *, worker_provider="codex", model=None, reasoning=None, project=None,
        executable="codex", chrono_python=None, context_window=None, start=None, internal_mixed=False):
    """Start one sandboxed attempt and, when it has ended, write its bench-result.json."""
    host_mode.refuse_benchmark(workspace)
    from .budget import get_tier
    from .construction_budget import BudgetConfig
    workspace = Path(workspace).resolve()
    task_id, family = task_family(workspace, task)
    tier = get_tier("high")
    project_id = project or "bench_t%02d_%s" % (task_id, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if start is None:
        _require_formal(workspace)
        from .cli import start
    outcome = start(
        workspace, project_id, None, mode="benchmark", template_family=family, binding=MIXED if internal_mixed else BINDING, tier="high",
        budget_config=BudgetConfig(hours=BUDGET_HOURS, simulation_timeout_seconds=SIMULATION_SECONDS,
                                   max_tests=tier.max_tasks_per_design, max_tasks=tier.max_tasks_per_design,
                                   audit_timeout_seconds=AUDIT_SECONDS),
        worker_provider=worker_provider, model=model, reasoning=reasoning, executable=executable,
        chrono_python=chrono_python, context_window=context_window)
    directory = workspace / ".runtime_runs" / "projects" / project_id
    if outcome.get("status") == "RUNNING":
        return {"benchmark": BENCHMARK, "task": task_id, "project": project_id, "status": "running"}
    return {**write_result(workspace, directory), "harness_status": outcome.get("status")}


def replay(workspace, source, *, output=None, chrono_python=None, evaluate=None):
    """Evaluate a project's last evaluated design and binding again, model-free, in a new workspace."""
    host_mode.refuse_benchmark(workspace)
    benchmark()
    workspace, source = Path(workspace).resolve(), Path(source).resolve()
    recorded = read(source / RESULT_FILE) if (source / RESULT_FILE).is_file() else None
    state = read(source / "workflow.json")
    protocol = result_protocol(state.get("request", {}))
    if recorded and recorded.get("protocol") != protocol:
        raise ValueError("Recorded result protocol disagrees with the workflow")
    family = read(source / "mode.json")["family"]
    found = last_evaluated(source)
    if found is None:
        raise ValueError(f"{source} has no evaluation with a binding to replay")
    output = Path(output) if output else workspace / ".runtime_runs/bench_replays" / (
        source.name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    installed = workspace / ".runtime_runs/benchmark_sandbox/runtime.json"
    if "CADHARNESS_SANDBOX_CONFIG" not in os.environ and installed.is_file():
        os.environ["CADHARNESS_SANDBOX_CONFIG"] = str(installed)   # the replay workspace has none of its own
    if evaluate is None:
        from funcadbench.evaluation import evaluate
    record = evaluate(family, found[0], found[1], output,
                      chrono_python=chrono_python or state.get("chrono_python"))
    report = {
        "benchmark": BENCHMARK, "protocol": protocol, "source": str(source), "replay": str(output),
        "task": record["task"], "family": record["family"], "model": (state.get("request") or {}).get("model"),
        "recorded": recorded.get("status") if recorded else None, "replayed": record["status"],
        # Only a recorded pass is vouched for: without the run's 300 s limit a recorded failure may pass here.
        "reproduced": record["status"] == "passed" if recorded and recorded.get("status") == "passed" else None,
        "evaluation": record["evaluation"], "issues": record["issues"], "execution": record["execution"],
        "finished_utc": record["evaluated_utc"],
    }
    write_json_atomic(output / REPLAY_FILE, report)
    return report


def add_parser(sub):
    from .cli import REASONING_EFFORTS
    from .bench_batch import AGENTS
    from . import bench_setup
    bench = sub.add_parser("bench", help="FunCADBench protocol v1: set up, run the tasks in the sandbox, report, replay")
    commands = bench.add_subparsers(dest="bench_command", required=True)
    bench_setup.add_setup_arguments(commands.add_parser("setup", help="Install the environments, the sandbox and an agent profile"))
    bench_setup.add_doctor_arguments(commands.add_parser("doctor", help="Check the installation without calling a model"))
    start = commands.add_parser("run", aliases=["batch"] if host_mode.native_windows() else [],
                                help="Run tasks in an output directory; run again to continue")
    start.add_argument("-a", "--agent", required=True, metavar="{" + ",".join(AGENTS) + ",oracle,<agent adapter>}",
                       help="Agent CLI that drives the model; oracle calls no model and delivers a bundled design")
    start.add_argument("-m", "--model", dest="bench_model", default=None, help="Model name; default: the agent's default")
    start.add_argument("--reasoning", dest="bench_reasoning", choices=REASONING_EFFORTS, default=None)
    start.add_argument("-t", "--tasks", default="all", help="Task numbers, e.g. 25 or 1-10,25; default all")
    start.add_argument("-j", "--jobs", type=int, default=None,
                       help="Tasks in parallel; default: what this machine carries at 2 CPUs and 8 GiB per task")
    start.add_argument("-o", "--output", type=Path, required=True, help="Output directory of this run")
    start.add_argument("--shard", default=None, help="I/N: run the I-th of N parts of the task list (several machines)")
    one = commands.add_parser("_task")  # one dispatch of `bench run`
    for parser in (start, one):
        parser.add_argument("--internal-mixed", action="store_true",
                            help="Internal only: Codex gpt-6.3-astra high with fresh gpt-6-astra medium reviewer")
    one.add_argument("--task", required=True)
    one.add_argument("--project", required=True)
    one.add_argument("--chrono-python", default=None)
    for name, text in (("status", "Progress of a run"), ("report", "Write results.json and metadata.yaml of a finished run")):
        listing = commands.add_parser(name, help=text)
        listing.add_argument("directory", type=Path)
        if name == "report":
            listing.add_argument("--name", help="Display name on the leaderboard; default: the model name")
            listing.add_argument("--organization", required=True,
                                 help="Who submits the entry: a lab, a company or your name (shown on the leaderboard)")
    again = commands.add_parser("result", help="Write bench-result.json again from a project's state")
    again.add_argument("project")
    export = commands.add_parser("submit", help="Write a finished run as a submission: tasks/task-NN/{design,binding}")
    export.add_argument("directory", type=Path)
    export.add_argument("-o", "--output", type=Path, required=True, help="New submission directory")
    export.add_argument("--no-redact", dest="redact", action="store_false",
                        help="Keep the records as recorded; by default paths of this machine, the host name, "
                             "credentials and e-mail addresses are replaced (see redaction.json)")
    check = commands.add_parser("replay", help="Evaluate a project's last design and binding again, without any model")
    check.add_argument("source", type=Path, help="Project directory of a bench run")
    check.add_argument("-o", "--output", type=Path, help="New directory for the replay; default under .runtime_runs/bench_replays")
    check.add_argument("--chrono-python", default=None)


def command(args):
    """Run a parsed `bench` command; returns (printed object, exit code)."""
    from . import bench_batch, bench_setup
    if args.bench_command == "setup":
        if args.benchmark or args.evaluation_only:
            host_mode.refuse_benchmark(args.workspace, sandbox=not args.evaluation_only)
        return bench_setup.run_setup(args)
    if args.bench_command == "doctor":
        return bench_setup.run_doctor(args)
    batch = args.bench_command in ("run", "batch")
    workspace = args.output if batch else getattr(args, "directory", args.workspace)
    host_mode.refuse_benchmark(workspace)
    bench_setup.apply_environment()   # the installed sandbox configuration and interpreters, unless set already
    if batch:
        if args.jobs is not None and args.jobs < 1:
            raise ValueError("--jobs must be at least 1")
        summary = bench_batch.run(args.output, agent=args.agent, model=args.bench_model, reasoning=args.bench_reasoning,
                                  internal_mixed=args.internal_mixed, tasks=args.tasks, jobs=args.jobs, shard_spec=args.shard)
        return summary, 0 if summary["complete"] else 2
    if args.bench_command == "_task":
        result = run(args.workspace, args.task, project=args.project, worker_provider=args.worker_provider,
                     internal_mixed=args.internal_mixed, model=args.model, reasoning=args.reasoning, executable=args.codex,
                     chrono_python=args.chrono_python or os.environ.get("SIMREADY_PYCHRONO_EXECUTABLE"),
                     context_window=args.context_window)
        return result, 0 if result["status"] in ("passed", "not_passed", "running") else 2
    if args.bench_command == "status":
        return bench_batch.status(args.directory), 0
    if args.bench_command == "report":
        summary = bench_batch.report(args.directory, name=args.name, organization=args.organization)
        return summary, 0 if summary["complete"] else 2
    if args.bench_command == "result":
        return write_result(args.workspace, Path(args.workspace) / ".runtime_runs" / "projects" / args.project), 0
    if args.bench_command == "submit":
        summary = bench_batch.submit(args.directory, args.output, redact=args.redact)
        return summary, 0 if summary["complete"] else 2
    report = replay(args.workspace, args.source, output=args.output,
                    chrono_python=args.chrono_python or os.environ.get("SIMREADY_PYCHRONO_EXECUTABLE"))
    return report, 0 if report["reproduced"] is not False else 3
