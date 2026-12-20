"""Explicit project modes; reuse the existing author/feedback loop."""
from __future__ import annotations
import json
import hashlib
import os
from pathlib import Path
import shutil
from ..mechanism.io import write_json_atomic
from . import host_mode
from .experiment_arm import EXPERIMENT_ARMS, arm_of, assemble_task
from .project_isolation import CODE_ROOT

MODES = ("benchmark", "free", "custom")
_CUSTOM_KEYS = {"notes", "template_override", "template_dependencies",
                "allow_equivalent_models", "unlimited_time", "experiment_arm"}
BENCHMARK_DATA_MISSING = ("The FunCADBench templates and prompts are not included in this distribution; "
                          "use --mode free with your own task")


# FunCADBench protocol binding (request.binding in workflow.json, set by `create --binding fresh`): the task
# template is filled by the constructor's own model and reasoning effort in a new session, as an independent
# reviewer, and one binding has a final 40-minute limit.
# A project created without --binding has no such key and keeps the reviewer settings it was given.
BINDING_MODES = ("fresh",)
BINDING_SECONDS = 2400  # one binding, in either mode


def binding_of(state):
    """Binding mode recorded in a workflow state, or None."""
    return ((state or {}).get("request") or {}).get("binding")


def reviewer_request(worker_provider, model, reasoning, binding, *, workspace=None, provider=None, reviewer_model=None,
                     reviewer_reasoning=None, executable=None, context_window=None, reviewer_context_window=None):
    """Reviewer settings a new project stores (keys of workflow.json request; absent keys are not written).

    With a binding mode the reviewer is the constructor's own model with the same reasoning effort and
    context window, and naming another reviewer is refused. Without one the earlier defaults apply:
    Codex gpt-6-astra at medium reasoning for a Codex, Cursor or DSH constructor.
    """
    from ..cold_start.worker_factory import default_worker_model, normalize_worker_provider
    worker_provider = normalize_worker_provider(worker_provider, workspace)
    if provider is not None:
        provider = normalize_worker_provider(provider, workspace)
    if binding is not None:
        from . import bench
        # Only bench run can select this preset. Preserve fresh sessions and the binding clock.
        mixed = binding == bench.MIXED
        if mixed:
            if (worker_provider, model, reasoning) != bench.MIXED_AUTHOR:
                raise ValueError("--internal-mixed requires Codex gpt-6.3-astra high")
            binding = "fresh"
            model, reasoning = bench.MIXED_REVIEWER
        if binding not in BINDING_MODES:
            raise ValueError("Binding mode must be one of " + ", ".join(BINDING_MODES))
        if any(value is not None for value in (provider, reviewer_model, reviewer_reasoning, executable, reviewer_context_window)):
            raise ValueError("--binding uses the constructor's model as the binder; do not combine it with --reviewer-* options")
        return {"binding": binding, **({"protocol": bench.MIXED} if mixed else {}),
                "reviewer_provider": worker_provider, "reviewer_model": model,
                "reviewer_reasoning_effort": reasoning,
                **({"reviewer_context_window": context_window} if context_window is not None else {})}
    if worker_provider in {"codex", "cursor", "dsh"}:
        provider = provider or "codex"
        reviewer_model = reviewer_model if reviewer_model is not None else default_worker_model(provider, workspace=workspace)
        reviewer_reasoning = reviewer_reasoning if reviewer_reasoning is not None else "medium"
    values = {"reviewer_provider": provider, "reviewer_model": reviewer_model, "reviewer_executable": executable,
              "reviewer_reasoning_effort": reviewer_reasoning, "reviewer_context_window": reviewer_context_window}
    return {key: value for key, value in values.items() if value is not None}


def benchmark_data_available(workspace) -> bool:
    root = Path(workspace) / "benchmark_templates"
    return (root / "families").is_dir() and (root / "prompts").is_dir()


def available_modes(workspace):
    return MODES if not host_mode.native_windows() and benchmark_data_available(workspace) else ("free",)


def _benchmark_project(project, workspace):
    # Older and partially initialized projects may record the mode in only one of these files.
    if (project / "frozen_experiment.json").is_file():
        return True
    mode = project / "mode.json"
    if mode.is_file() and json.loads(mode.read_text(encoding="utf-8")).get("mode") in ("benchmark", "custom"):
        return True
    workflow = project / "workflow.json"
    if not workflow.is_file():
        return False
    request = json.loads(workflow.read_text(encoding="utf-8")).get("request", {})
    return (request.get("mode") in ("benchmark", "custom") or request.get("frozen_experiment_sha256") is not None
            or bool(request.get("brief") and _registered_prompt(workspace, request["brief"])))


def _metadata(path):
    """An optional benchmark record may share its filename with an unrelated user file."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _benchmark_workspace(workspace):
    return _metadata(Path(workspace) / "bench.json").get("benchmark") == "FunCADBench"


def _benchmark_input(path):
    path = Path(path).resolve()
    selected = os.environ.get("FUNCADBENCH_DATA")
    data = Path(selected).expanduser().resolve() if selected else None
    if path.name == "tasks.json" and (path.parent.name == "benchmark_templates" or path.parent == data
                                      or _metadata(path).get("benchmark") == "FunCADBench"):
        return True
    for parent in (path, *path.parents):
        if parent.name in (
                "prompts", "families", "requirements", "bindings", "reference_models", "bench_v2_demo"):
            if (parent.parent.name == "benchmark_templates" or parent.parent == data
                    or _metadata(parent.parent / "tasks.json").get("benchmark") == "FunCADBench"):
                return True
        if parent.name == "evaluated_designs" and parent.parent.name == "examples":
            return True
        if parent.parent.name == "projects" and parent.parent.parent.name == ".runtime_runs":
            return _benchmark_workspace(parent.parents[2]) or _benchmark_project(parent, parent.parents[2])
        if (parent.parent.name == "tasks" and parent.match("task-[0-9][0-9]")
                and (parent / "binding/binding.py").is_file()):
            return True
    # `funcadbench task --out` exports a registered request together with its requirements and template.
    return (path.name == "request.md" and (path.parent / "template.py").is_file()
            and _metadata(path.parent / "requirements.json").get("family_id"))


def _registered_prompt(workspace, task):
    """Recognize a verbatim catalog prompt supplied via --brief or a copy of its text file."""
    roots = {Path(workspace) / "benchmark_templates", CODE_ROOT / "benchmark_templates"}
    if os.environ.get("FUNCADBENCH_DATA"):
        roots.add(Path(os.environ["FUNCADBENCH_DATA"]).expanduser())
    for root in roots:
        prompts = root / "prompts"
        for family in _metadata(prompts / "catalog.json").get("families", []):
            source = prompts / Path(family["prompt_file"]).name
            if source.is_file() and source.read_text(encoding="utf-8").strip() == task.strip():
                return True
    return False


def check_run_host(workspace, *, mode=None, paths=(), task=None, project=None):
    """Free runs may share the checkout containing the catalog. Check the selected inputs and run directory."""
    if not host_mode.native_windows():
        return
    if (mode in ("benchmark", "custom") or _benchmark_workspace(workspace)
            or (project is not None and _benchmark_project(Path(project), workspace))
            or any(_benchmark_input(path) for path in paths if path is not None)
            or (task and _registered_prompt(workspace, task))):
        host_mode.refuse_benchmark(workspace)


def resolve_task(workspace, configuration, task=None):
    """Bind the registered English task before creating a project or calling a model."""
    if not configuration or configuration["mode"] == "free":
        if task is None or not task.strip():
            raise ValueError("Provide a task for free creation or a non-template run")
        return task
    arm = arm_of(configuration)
    if arm:
        assembled = assemble_task(workspace, configuration["family"], arm)
        if task is not None and task != assembled:
            raise ValueError("Experiment arms use the registered construction prompt; omit --task/--brief")
        configuration["startup_prompt"] = {
            "family_id": configuration["family"], "experiment_arm": arm,
            "text": assembled, "customized": False,
        }
        configuration["language"] = "en"
        configuration["experiment_arm"] = arm
        return assembled
    from benchmark_templates.prompts import load_prompt
    registered = load_prompt(workspace, configuration["family"])
    canonical = registered["text"]
    if configuration["mode"] == "benchmark" and task is not None and task != canonical:
        raise ValueError("Benchmark uses the registered English prompt verbatim at startup; omit --task/--brief. "
                         "During the run, request difficulty changes through template_adjustment.json; "
                         "the reviewer implements the worker's parameter decisions. "
                         "Select custom mode only to start from a different task text")
    selected = canonical if task is None else task
    if not selected.strip():
        raise ValueError("A custom task must not be empty")
    configuration["startup_prompt"] = {**registered, "customized": selected != canonical}
    configuration["language"] = "en"
    return selected


def configure(workspace, mode, family=None, custom=None):
    check_run_host(workspace, mode=mode)
    if mode not in MODES:raise ValueError("Select benchmark, free or custom before starting")
    if mode=="free":
        if family or custom:raise ValueError("Free creation receives a new prompt, not a benchmark template")
        return {"mode":mode}
    if not benchmark_data_available(workspace):raise ValueError(BENCHMARK_DATA_MISSING)
    catalog=Path(workspace)/"benchmark_templates/families"
    if (not family or Path(family).name!=family or not (catalog/(family+".py")).is_file()
            or not (Path(workspace)/"benchmark_templates/requirements"/(family+".json")).is_file()):
        raise ValueError("Select an existing mechanical family, e.g. BM25")
    if mode=="benchmark" and custom:raise ValueError("Benchmark modifications belong to custom mode")
    changes=json.loads(Path(custom).read_text(encoding="utf-8-sig")) if custom else {}
    if not isinstance(changes,dict) or set(changes)-_CUSTOM_KEYS:raise ValueError("Unknown custom-experiment setting")
    for key in ("allow_equivalent_models","unlimited_time"):
        if key in changes and not isinstance(changes[key],bool):raise ValueError(key+" must be boolean")
    arm=changes.get("experiment_arm")
    if arm is not None and arm not in EXPERIMENT_ARMS:
        raise ValueError("experiment_arm must be A, B or C")
    if mode=="custom" and not changes:raise ValueError("Custom mode requires the experiment's explicit changes")
    if arm:
        if changes.get("template_override") or changes.get("template_dependencies"):
            raise ValueError("Experiment arms do not copy family test templates")
        return {"mode":mode,"family":family,"experiment_arm":arm,"changes":changes}
    if changes.get("template_override"):
        source=Path(changes["template_override"])
        if not source.is_absolute():source=Path(custom).resolve().parent/source
        source=source.resolve()
    else:source=catalog/(family+".py")
    if not source.is_file():raise ValueError("Custom template source is missing")
    dependencies=changes.get('template_dependencies',[])
    if not isinstance(dependencies,list) or any(not isinstance(v,str) for v in dependencies):
        raise ValueError('template_dependencies must list template-local files')
    for name in dependencies:
        target=(source.parent/name).resolve()
        if not target.is_relative_to(source.parent.resolve()) or not target.is_file():
            raise ValueError('Template dependency is missing or outside its source directory: '+name)
    return {"mode":mode,"family":family,"source_template":str(source),"template_dependencies":dependencies,"changes":changes}


def install(project, configuration):
    project=Path(project);value=dict(configuration)
    if value.get("source_template"):
        target=project/"template_source";target.mkdir()
        source=Path(value.pop("source_template"))
        shutil.copy2(source,target/source.name)
        for name in value.pop('template_dependencies',[]):
            destination=target/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source.parent/name,destination)
        value["template_file"]=str(target/source.name)
        value["template_sha256"]=hashlib.sha256((target/source.name).read_bytes()).hexdigest()
    write_json_atomic(project/"mode.json",value)
    return value


def settings(project):
    path=Path(project)/"mode.json"
    if not path.is_file():return None
    value=json.loads(path.read_text(encoding="utf-8"))
    if value.get("mode") not in MODES:raise ValueError("Unknown stored project mode")
    from ..snapshot_paths import workspace_for, resolve
    archive = workspace_for(project)
    if archive and value.get("template_file"):
        # Resolve the receiving copy in memory; retain the original archived JSON.
        value["template_file"] = str(resolve(archive, value["template_file"]))
    if value.get("template_file") and hashlib.sha256(Path(value["template_file"]).read_bytes()).hexdigest()!=value.get("template_sha256"):
        raise ValueError("The selected template snapshot changed; preserve the original or start a new custom experiment")
    original = value.get("startup_prompt")
    if value["mode"] == "benchmark" and original and (Path(project)/"task.md").read_text(encoding="utf-8") != original["text"]:
        raise ValueError("The registered Benchmark task changed; preserve the original startup text. "
                         "Runtime difficulty changes belong in template_adjustment.json and reviewer bindings")
    return value


def template_owned_tests(project) -> bool:
    """Benchmark/custom families fix the functional tests, so tier part and declared-test caps do not apply."""
    config = settings(project)
    return bool(config) and config["mode"] in ("benchmark", "custom") and arm_of(config) is None


def author_instructions(project):
    config=settings(project)
    if not config or arm_of(config):return ""
    creation=("Decompose the new prompt into task points and create task_template.py using the public "
              "benchmark_templates.runtime Template/Trial/Action/Check API. Declare PARAMETERS and build(p). "
              "The independent Harness reviewer reviews this template and fills the actual instance. "
              if config["mode"]=="free" else
              f"Use the existing {config['family']} functional task types; the Harness owns their template. ")
    language = ("Use English for all newly authored code comments, documentation, parameter explanations, "
                "public progress messages and reports. " if config.get("language") == "en" else "")
    return ("\nEXPLICIT MODE: "+config["mode"]+". "+language+creation+
            "Deliver model source, STEP, scene.json and source-bound parts.json. Source scene tests may be empty: "
            "the template owns the functional tests. Do not write binding.py or fill your own template instance. "
            "The Harness review agent maps actual parts, operations, measurements and parameters. "
            "You decide tradeoffs between mechanical design, allowed flexible models and task difficulty. "
            "To adjust difficulty, write template_adjustment.json with parameters (name/value object) and reason. "
            "The reviewer implements your parameter decisions; its advice is not a veto. Preserve the original "
            "prompt and core functions; report the actual adjusted target. Do not replace public physics or tests. "
            "All new template sources and dependencies stay in this design directory. "
            "MODE-SPECIFIC CONDITIONS: "+json.dumps(config.get("changes",{}),ensure_ascii=False)+"\n")
