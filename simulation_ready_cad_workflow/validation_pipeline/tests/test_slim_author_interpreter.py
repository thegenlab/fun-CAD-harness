"""Declared CAD wrapper plumbing without CAD, solver, model or network execution."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ..runtime.bounded_subprocess import BoundedSubprocessResult
from ..slim_harness import author_tools, host_mode


class AuthorInterpreterTests(unittest.TestCase):
    def test_build_boundary_receives_declared_wrapper_and_keeps_default_interpreter(self):
        for override in (None, '/declared/public/cad-python'):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);source=root/'model.py';source.write_text('PUBLIC_SOURCE_ONLY')
                attempt=root/'attempt';attempt.mkdir();destination=attempt/'design';destination.mkdir()
                scene=destination/'scene.json';scene.write_text('{}')
                def run(command, **options):
                    self.assertEqual(command[0],override or sys.executable)
                    self.assertEqual(command[1:5],['-X','utf8','-m','simulation_ready_cad_workflow.validation_pipeline.slim_harness.asset'])
                    self.assertEqual(command[5:7],[str(source),str(destination)])
                    self.assertEqual(options['timeout_seconds'],17)
                    self.assertEqual(options['max_rss_bytes'],'auto')
                    self.assertEqual(options['outputs'],[attempt])
                    Path(command[-1]).write_text(json.dumps({'scene':str(scene)}))
                    return BoundedSubprocessResult(0,b'original stdout',b'original stderr')
                with patch('simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_compute.run_compute',side_effect=run):
                    actual=author_tools._build(source,destination,attempt,root,timeout_seconds=17,cad_python=override)
                self.assertEqual(actual,scene)
                self.assertEqual((attempt/'build.stdout.log').read_bytes(),b'original stdout')
                self.assertEqual(source.read_text(),'PUBLIC_SOURCE_ONLY')

    def test_native_build_prefers_explicit_then_installed_then_host_python(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = root / "model.py"
        source.touch()
        attempt = root / "attempt"
        attempt.mkdir()
        (attempt / "build-result.json").write_text(json.dumps({"scene": str(attempt / "scene.json")}))
        self.enterContext(patch.object(host_mode, "native_windows", return_value=True))
        self.enterContext(patch.dict(os.environ))
        for explicit, installed, expected in ((None, "", sys.executable), (None, "cad.exe", "cad.exe"),
                                              ("custom.exe", "cad.exe", "custom.exe")):
            os.environ["SIMREADY_CAD_PYTHON"] = installed
            with self.subTest(expected=expected), patch.object(author_tools, "run_bounded_subprocess",
                    return_value=BoundedSubprocessResult(0, b"", b"")) as run:
                author_tools._build(source, attempt / "design", attempt, root, cad_python=explicit)
            self.assertEqual(run.call_args.args[0][0], expected)

    def test_public_tool_forwards_wrapper_only_when_declared(self):
        for override in (None, '/declared/public/cad-python'):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);source=root/'model.py';source.write_text('PUBLIC_SOURCE_ONLY')
                with patch.object(author_tools,'publish_attempt'), \
                        patch.object(author_tools,'_build',side_effect=RuntimeError('STOP_BEFORE_CAD')) as build:
                    result=author_tools.run_tool('build',source,workspace=root,cad_python=override)
                self.assertEqual(result['status'],'HARNESS_ERROR')
                self.assertEqual(result['issues'],['STOP_BEFORE_CAD'])
                if override is None:self.assertNotIn('cad_python',build.call_args.kwargs)
                else:self.assertEqual(build.call_args.kwargs['cad_python'],override)
                self.assertEqual(source.read_text(),'PUBLIC_SOURCE_ONLY')


if __name__=='__main__':unittest.main()
