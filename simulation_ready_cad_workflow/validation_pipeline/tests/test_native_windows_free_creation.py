"""Simulate native free creation through a real Codex worker's first turn and a bounded CAD build.

A tiny Python CLI writes the design and requests a follow-up, so no model, reviewer or physics run
is needed. The Python launcher stands in for an installed agent binary. This does not exercise
PowerShell, Windows DLL loading, a CLI login, or native process containment on a Linux host.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from ..cold_start import worker
from ..slim_harness import author_tools, cli, execution, host_mode
from ..trajectory import capture


def _stop(processes):
    # Publishers run on after the command returns; Windows cannot delete their open publisher.log.
    for process in processes:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


class NativeWindowsFreeCreation(unittest.TestCase):
    def test_installed_agent_writes_a_design_and_the_build_runs_locally(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="free creation "))).resolve()
        self.addCleanup(_stop, self.enterContext(patch.object(capture, "_PUBLISHER_PROCESSES", [])))
        workspace = root / "my workspace"
        home = root / "installation"
        home.mkdir()
        fake = home / "codex fixture.py"
        model = textwrap.dedent("""\
            from build123d import Box
            from simulation_ready_cad_workflow.validation_pipeline.slim_harness.asset import Asset, Part

            def build():
                return Asset(parts={"foot": Part(Box(10, 5, 2), "foot", role="fixed")})
            """)
        fake.write_text(textwrap.dedent(f"""\
            import json, sys
            from pathlib import Path

            assert "Make a small foot." in sys.stdin.read()
            assert sys.argv[sys.argv.index("--sandbox") + 1] == "danger-full-access"
            Path("model.py").write_text({model!r}, encoding="utf-8")
            response = {{"status": "needs_revision", "summary": "Draft foot", "issues": [],
                         "evidence_paths": ["model.py"]}}
            Path(sys.argv[sys.argv.index("-o") + 1]).write_text(json.dumps(response), encoding="utf-8")
            print(json.dumps({{"type": "turn.completed"}}))
            """), encoding="utf-8")
        (home / "setup.json").write_text(json.dumps({"agents": {"codex": {"cli": str(fake)}}}), encoding="utf-8")
        self.enterContext(patch.dict(os.environ, {
            "FUNCAD_HOME": str(home), "CODEX_HOME": str(root / "codex"),
            "SIMREADY_CAD_PYTHON": sys.executable, "PYTHONPATH": str(cli.CODE_ROOT),
        }))
        os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
        self.enterContext(patch.object(host_mode, "native_windows", return_value=True))
        stderr = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))

        def python_cli(command):
            self.assertEqual(command[0], str(fake))
            return [sys.executable, *command]

        with patch.object(worker, "cli_command", side_effect=python_cli) as launch:
            code = cli.main(["--workspace", str(workspace), "--tier", "medium", "create",
                             "--mode", "free", "--brief", "Make a small foot.", "--project", "foot"])
        self.assertEqual(code, 2)  # the author requested another turn
        launch.assert_called_once()
        project = workspace / ".runtime_runs/projects/foot"
        state = json.loads((project / "workflow.json").read_text(encoding="utf-8"))
        self.assertEqual(state["events"][-1]["result"]["summary"], "Draft foot")
        self.assertEqual(state["isolation"], host_mode.run_marking(workspace))
        self.assertEqual(stderr.getvalue().splitlines().count(host_mode.UNSANDBOXED_NOTE), 1)
        self.assertFalse(execution.formal_sandbox_required(workspace))

        design = project / "runs/r01/design"
        with patch.object(author_tools, "run_bounded_subprocess", wraps=author_tools.run_bounded_subprocess) as local:
            code = cli.main(["--workspace", str(workspace), "build", str(design / "model.py")])
        self.assertEqual(code, 0)
        local.assert_called_once()
        self.assertEqual(local.call_args.args[0][0], sys.executable)
        self.assertEqual(local.call_args.kwargs["cwd"], workspace)
        scene = json.loads((design / "scene.json").read_text(encoding="utf-8"))
        self.assertEqual(scene["bodies"][0]["id"], "foot")
        self.assertTrue((design / scene["bodies"][0]["source"]).is_file())
