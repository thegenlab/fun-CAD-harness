"""Read the registered English construction prompt from the selected workspace."""

import json
from pathlib import Path


def load_prompt(workspace, family) -> dict:
    workspace = Path(workspace)
    family_id = str(family).strip().upper()
    catalog = json.loads((workspace / "benchmark_templates/prompts/catalog.json").read_text(encoding="utf-8"))
    entry = next((item for item in catalog["families"] if item["family_id"] == family_id), None)
    if entry is None:
        raise ValueError(f"Unknown benchmark prompt family: {family_id}")
    text = (workspace / entry["prompt_file"]).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Registered benchmark prompt is empty: {family_id}")
    return {"family_id": family_id, "language": entry["language"], "version": entry["version"],
            "text": text, "prompt_file": entry["prompt_file"], "task_ids": entry["task_ids"]}
