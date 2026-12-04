"""Draft wrapper lifetime and asynchronous publisher contracts without processes."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from ..benchmark_sandbox import formal_draft
from ..slim_harness import author_tools
from ..trajectory import capture


class DraftInterpreterTests(unittest.TestCase):
    def test_declared_wrapper_is_scoped_and_restored_on_success_or_exception(self):
        for previous in (None, '/existing/operator/python'):
            for fails in (False, True):
                with self.subTest(previous=previous, fails=fails), tempfile.TemporaryDirectory() as directory:
                    root=Path(directory);work=root/'work';work.mkdir();source=work/'model.py';source.write_text('not executed')
                    context={'project_id':'fixture','work':str(work),'construction':False,
                             'cad_python':'/declared/cad-python','chrono_python':'/declared/chrono-python'}
                    config=root/'harness-context.json';config.write_text(json.dumps(context))
                    environment={key:value for key,value in os.environ.items() if key!='SIMREADY_CAD_PYTHON'}
                    if previous is not None:environment['SIMREADY_CAD_PYTHON']=previous
                    def tool(command, path, **options):
                        self.assertEqual(command,'build');self.assertEqual(path,source.resolve())
                        self.assertEqual(options['cad_python'],context['cad_python'])
                        self.assertEqual(options['chrono_python'],context['chrono_python'])
                        self.assertEqual(os.environ['SIMREADY_CAD_PYTHON'],context['cad_python'])
                        if fails:raise RuntimeError('synthetic child setup failure')
                        return {'status':'BUILT'}
                    with patch.dict(os.environ,environment,clear=True), patch('sys.argv',
                            ['draft','--context',str(config),'build',str(source)]), \
                            patch('sys.stdout',io.StringIO()), patch.object(author_tools,'run_tool',side_effect=tool):
                        if fails:
                            with self.assertRaisesRegex(RuntimeError,'synthetic child'):formal_draft.main()
                        else:formal_draft.main()
                        self.assertEqual(os.environ.get('SIMREADY_CAD_PYTHON'),previous)

    def test_publisher_launch_uses_declared_wrapper_or_original_default_without_wait(self):
        original=sys.executable
        for declared in (None, '/declared/cad-python'):
            with self.subTest(declared=declared), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);path=root/'capture.json';path.write_text('{}')
                environment={key:value for key,value in os.environ.items() if key!='SIMREADY_CAD_PYTHON'}
                if declared:environment['SIMREADY_CAD_PYTHON']=declared
                process=Mock();process.poll.return_value=None
                with patch.dict(os.environ,environment,clear=True), patch.object(capture,'_PUBLISHER_PROCESSES',[]), \
                        patch.object(capture.subprocess,'Popen',return_value=process) as launched:
                    self.assertIs(capture.launch_publisher(root,'attempt',path),process)
                    self.assertEqual(launched.call_args.args[0][0],declared or original)
                    self.assertEqual(launched.call_args.args[0][4],
                                     'simulation_ready_cad_workflow.validation_pipeline.trajectory.publisher')
                    process.wait.assert_not_called();process.communicate.assert_not_called()
                self.assertEqual(sys.executable,original)

    def test_publication_metadata_records_same_declared_cad_wrapper(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);project=root/'.runtime_runs/projects/fixture';project.mkdir(parents=True)
            capture.write_json(project/'workflow.json',{'revision':1,'active_turn':{'id':'t001_author'}})
            attempt=root/'.runtime_runs/author_tools/build-one';attempt.mkdir(parents=True)
            with patch.dict(os.environ,{'SIMREADY_CAD_PYTHON':'/declared/cad-python'}), \
                    patch.object(capture,'_ATTEMPT_PUBLISHERS',{}), \
                    patch.object(capture,'launch_publisher',return_value=Mock(poll=lambda:None)) as launched:
                capture._publish_attempt(root,attempt,{'command':'build','source':str(project/'runs/r01/design/model.py')},project=project)
            self.assertEqual(capture.read_json(attempt/'capture.json')['cad_python'],'/declared/cad-python')
            launched.assert_called_once()


if __name__=='__main__':unittest.main()
