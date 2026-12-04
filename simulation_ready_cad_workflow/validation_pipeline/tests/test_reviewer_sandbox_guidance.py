import hashlib
import json
from pathlib import Path

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import formal_worker

LAYOUT = {"work": "/run/work", "cwd": "/run/work", "reference": "/run/reference", "cad_python": "/rt/cad-python",
          "chrono_python": "/rt/chrono-python"}


def repository(root):
    repo = root / "repo"
    (repo / "simulation_ready_cad_workflow/validation_pipeline").mkdir(parents=True)
    templates = repo / "benchmark_templates"
    (templates / "families").mkdir(parents=True)
    (templates / "runtime.py").write_text("RUNTIME = 1\n")
    (templates / "audit_interfaces.py").write_text("AUDIT = 1\n")
    (templates / "families/BM01.py").write_text("OTHER_FAMILY_MUST_NOT_ENTER\n")
    return repo


def project_with_template(root):
    project = root / "project"
    installed = project / "template_source"
    installed.mkdir(parents=True)
    (installed / "BM45.py").write_text("SELECTED = 45\n")
    (installed / "BM45.meta.json").write_text('{"id": "BM45"}')
    digest = hashlib.sha256((installed / "BM45.py").read_bytes()).hexdigest()
    (project / "mode.json").write_text(json.dumps({"mode": "benchmark", "template_file": str(installed / "BM45.py"),
                                                   "template_sha256": digest}))
    return project


def test_sdk_exposes_only_the_selected_template_as_a_family(tmp_path):
    repo, project = repository(tmp_path), project_with_template(tmp_path)
    sdk = tmp_path / "sdk"
    selected = formal_worker.stage_public_sdk(repo, sdk, project)
    assert selected == sdk / "benchmark_templates/selected/BM45.py"
    families = sdk / "benchmark_templates/families"
    assert sorted(p.name for p in families.iterdir()) == ["BM45.meta.json", "BM45.py", "__init__.py"]
    assert (families / "BM45.py").read_text() == "SELECTED = 45\n"
    texts = "\n".join(p.read_text() for p in sdk.rglob("*") if p.is_file())
    assert "OTHER_FAMILY_MUST_NOT_ENTER" not in texts


def test_sdk_without_a_selected_template_has_no_families(tmp_path):
    sdk = tmp_path / "sdk"
    assert formal_worker.stage_public_sdk(repository(tmp_path), sdk) is None
    assert not (sdk / "benchmark_templates/families").exists()


def test_reviewer_note_gives_the_chrono_self_check_and_forbids_tmp():
    note = formal_worker._reviewer_sandbox_note(LAYOUT, Path("/x/selected/BM45.py"))
    assert ("`PYTHONPATH=/run/reference/sdk /rt/chrono-python -m benchmark_templates.audit_interfaces --family BM45 "
            "--binding /run/work/binding.py --source /run/reference/review/prepared/prepared.json "
            "--output /run/work/audit-1 --notes /run/work/parameter_sources.json --native") in note
    assert "`/rt/cad-python` has no PyChrono" in note
    assert "NEW directory" in note and "/run/work or $TMPDIR" in note
    assert "does not validate a binding" in note


def test_reviewer_note_without_chrono_still_names_scratch():
    note = formal_worker._reviewer_sandbox_note({**LAYOUT, "chrono_python": None}, None)
    assert "audit_interfaces" not in note and "Write scratch files inside /run/work" in note


def test_codex_scratch_stays_in_the_workspace():
    note = formal_worker._reviewer_sandbox_note(LAYOUT, Path("/x/selected/BM45.py"), "codex")
    assert "/run/work/.cadharness-draft/scratch" in note
    assert "$TMPDIR are not writable" in note and "or $TMPDIR" not in note


def test_srt_clients_keep_tmpdir_and_kimi_hears_its_shell_limit():
    kimi = formal_worker._reviewer_sandbox_note(LAYOUT, Path("/x/selected/BM45.py"), "kimi")
    claude = formal_worker._reviewer_sandbox_note(LAYOUT, Path("/x/selected/BM45.py"), "claude")
    assert "inside /run/work or $TMPDIR" in kimi and "inside /run/work or $TMPDIR" in claude
    assert "killed after 300 s" in kimi and "killed after 300 s" not in claude
    assert "absolute paths" in claude


def test_reviewer_note_names_actuators_and_the_binding_interpreter_limits():
    note = formal_worker._reviewer_sandbox_note(LAYOUT, Path("/x/selected/BM45.py"), "codex")
    assert "model.actuators" in note and "there is no model.ports" in note
    assert "no trimesh, scipy or OCP" in note


CLI = "/rt/cad-python /run/reference/harness-cli.py --context /run/reference/harness-context.json"


def test_author_note_says_where_to_deliver_and_how_to_run_scripts():
    note = formal_worker._author_sandbox_note(LAYOUT, CLI, "full", "codex", readonly=False)
    assert "design folder of the revision you are delivering" in note
    assert "/run/reference (project history, earlier runs and feedback paths) is read-only" in note
    assert "`PYTHONPATH=/run/reference/sdk /rt/cad-python /run/work/model.py`" in note
    assert "PyChrono is only in `/rt/chrono-python`" in note
    assert "`PYTHONPATH=/run/reference/sdk " + CLI + "`, then append" in note
    readonly = formal_worker._author_sandbox_note({**LAYOUT, "cwd": "/run/response-work"}, CLI, "full", "codex",
                                                  readonly=True)
    assert "revision you are delivering" not in readonly
    # A read-only turn can write only its response folder.
    assert "Write scratch files inside /run/response-work" in readonly and "inside /run/work" not in readonly


def test_construction_prefix_maps_to_the_sdk_without_a_stray_period(tmp_path, monkeypatch):
    import sys
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness import construction
    from simulation_ready_cad_workflow.validation_pipeline.slim_harness.project_isolation import CODE_ROOT

    class Budget:
        def snapshot(self):
            return {"config": {"max_tasks": 3, "max_tests": 5, "simulation_timeout_seconds": 300},
                    "remaining_seconds": 100.0, "strategy_tier": "normal"}

    root = tmp_path / "data"
    project = root / ".runtime_runs/projects/P1"
    project.mkdir(parents=True)
    (root / ".runtime_runs/python_deps").mkdir()
    monkeypatch.setattr(construction, "budget_for", lambda _: Budget())
    prompt = construction.policy_prompt(project)
    # The same rewriting chain prepare_turn applies.
    mapped = formal_worker._replace_paths(prompt, [(root, "/run/reference/sdk"), (CODE_ROOT, "/run/reference/sdk")])
    mapped = mapped.replace(sys.executable, "/rt/cad-python")
    mapped = mapped.replace("/rt/cad-python -m simulation_ready_cad_workflow.validation_pipeline.slim_harness "
                            "--workspace /run/reference/sdk", CLI)
    mapped = formal_worker._sandbox_draft_prefix(mapped, "/run/reference/sdk", CLI)
    assert "`PYTHONPATH=/run/reference/sdk " + CLI + "`. Budget query" in mapped
    assert str(root) not in mapped and "python_deps" not in mapped
