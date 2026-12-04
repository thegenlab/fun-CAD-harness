"""Custom-mode A/B/C construction arms: assembled prompts and isolated workspaces."""
from __future__ import annotations

import shutil
from pathlib import Path

from ..mechanism.io import write_json_atomic

EXPERIMENT_ARMS = ("A", "B", "C")
CAD_BRIEF_START = "Create an actual, complete and recognizable CAD assembly"


def arm_of(config) -> str | None:
    if not config:
        return None
    changes = config.get("changes") if isinstance(config.get("changes"), dict) else {}
    arm = changes.get("experiment_arm") or config.get("experiment_arm")
    if arm in EXPERIMENT_ARMS:
        return arm
    return None


def mechanical_requirement(registered_text: str) -> str:
    """Arm A is the mechanical task paragraph only; the shared CAD brief is not added."""
    task = registered_text.strip().split("\n\n", 1)[0].strip()
    if not task:
        raise ValueError("Registered prompt has no mechanical requirement")
    if CAD_BRIEF_START in task:
        raise ValueError("Mechanical requirement must not include the shared CAD brief")
    return task


def load_construction_prompt(workspace, family) -> dict:
    from benchmark_templates.prompts import load_prompt
    registered = load_prompt(workspace, family)
    path = Path(workspace) / "benchmark_templates/prompts/construction" / f"{registered['family_id']}.txt"
    if not path.is_file():
        raise ValueError(f"Construction prompt is missing for {registered['family_id']}")
    text = path.read_text(encoding="utf-8").strip()
    if text != mechanical_requirement(registered["text"]):
        raise ValueError(f"Construction prompt drifted from the mechanical requirement: {registered['family_id']}")
    return {**registered, "text": text, "prompt_file": path.relative_to(workspace).as_posix()}


def assemble_task(workspace, family, arm: str) -> str:
    if arm not in EXPERIMENT_ARMS:
        raise ValueError("Unknown experiment arm")
    text = load_construction_prompt(workspace, family)["text"].rstrip()
    if arm == "A":
        return text + "\n"
    suffix = Path(workspace) / f"benchmark_templates/prompts/experiment_suffix_{arm}.txt"
    added = suffix.read_text(encoding="utf-8").strip()
    if not added:
        raise ValueError(f"Experiment suffix {arm} is empty")
    return text + "\n\n" + added + "\n"


def isolated_root(workspace, project_id) -> Path:
    return Path(workspace).resolve() / ".runtime_runs" / "experiment_workspaces" / project_id


def _link_directory(link: Path, target: Path):
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.resolve() == target:
            return
        if link.is_dir() and not any(link.iterdir()):
            link.rmdir()
        else:
            raise ValueError("Cannot replace a non-empty design directory with the isolated workspace")
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        import subprocess
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            capture_output=True, text=True,
        )
        if completed.returncode:
            raise ValueError("Could not link the isolated design directory") from None


def prepare_isolated_workspace(workspace, project, arm: str, *, chrono_python=None) -> Path:
    workspace = Path(workspace).resolve()
    project = Path(project).resolve()
    root = isolated_root(workspace, project.name)
    project_design = project / "runs" / "r01" / "design"
    isolated_design = root / "design"
    root.mkdir(parents=True, exist_ok=True)
    isolated_design.mkdir(parents=True, exist_ok=True)
    if project_design.is_dir() and not project_design.is_symlink():
        for item in project_design.iterdir():
            destination = isolated_design / item.name
            if item.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        project_design.rmdir()
    _link_directory(project_design, isolated_design)
    (root / "TASK.md").write_text((project / "task.md").read_text(encoding="utf-8"), encoding="utf-8")
    if arm == "C":
        notes = root / "pychrono"
        source = workspace / "benchmark_templates/pychrono_notes"
        if notes.exists():
            shutil.rmtree(notes)
        shutil.copytree(source, notes)
        (notes / "python.txt").write_text(str(Path(chrono_python or "python")), encoding="utf-8")
    write_json_atomic(project / "isolated_workspace.json", {
        "schema_version": "experiment_arm_workspace_v1",
        "experiment_arm": arm,
        "workspace": str(root),
        "design": str(isolated_design),
    })
    return root


def author_prompt(task: str, isolated: Path, previous=None) -> str:
    prompt = (
        task.rstrip()
        + "\n\nWork only inside this workspace. Write deliverables under design/. "
        "Return ready when the delivery is complete.\n"
        f"Workspace: {isolated}\n"
    )
    if previous:
        prompt += "\nPrevious incomplete turn: " + str(previous) + "\n"
    return prompt
