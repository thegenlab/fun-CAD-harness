"""Exercise the actual Messages worker's recording hooks with a local API double."""
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from ..cold_start.anthropic_worker import AnthropicWorker
from ..trajectory.capture import write_json, launch_publisher
from ..trajectory.store import HistoryStore


class AnthropicHistoryTests(unittest.TestCase):
    def test_public_events_are_saved_before_return_and_indexed_by_publisher(self):
        with tempfile.TemporaryDirectory() as d:
            project=Path(d)/'.runtime_runs/projects/messages';design=project/'runs/r01/design';design.mkdir(parents=True)
            write_json(project/'workflow.json',{'revision':1,'phase':'author','request':{'project_id':'messages'}})
            turn=project/'worker_turns/t001_author'
            Block=types.SimpleNamespace
            answer={'status':'ready','summary':'created source','evidence_paths':['model.py'],'issues':[]}
            responses=[Block(content=[Block(type='text',text='Creating the source.'),
                Block(type='tool_use',id='write1',name='write_file',input={'path':'model.py','content':'width = 24'})],
                usage=Block(input_tokens=10,output_tokens=3),stop_reason='tool_use'),
                Block(content=[Block(type='tool_use',id='submit',name='submit_response',input=answer)],
                usage=Block(input_tokens=12,output_tokens=4),stop_reason='tool_use')]
            def respond(**kwargs):
                if len(responses)==1:
                    # The first tool's complete public lifecycle must already be on disk.
                    events=[json.loads(line) for line in (turn/'events.jsonl').read_text().splitlines()]
                    self.assertEqual(['assistant','tool_call','tool_call'],[e['type'] for e in events])
                    self.assertEqual('completed',events[-1]['subtype'])
                return responses.pop(0)
            client=Block(messages=Block(create=respond))
            worker=AnthropicWorker(max_tool_rounds=5)
            processes=[]
            def launch(*args):
                process=launch_publisher(*args);processes.append(process);return process
            self.addCleanup(lambda:[p.wait(timeout=15) for p in processes])
            with patch.object(worker,'_get_client',return_value=client), patch(
                'simulation_ready_cad_workflow.validation_pipeline.trajectory.capture.launch_publisher',side_effect=launch):
                result=worker.run_turn(design,'Create source',turn,20)
            processes[-1].wait(timeout=15)
            self.assertEqual('ready',result['status'],result.get('summary'))
            items=HistoryStore(project).event_page(turn=turn.name)['items']
            self.assertTrue(any('Creating' in item['text'] for item in items))
            tools=[item for item in items if item['kind']=='tool']
            self.assertEqual(2,len(tools));self.assertIn('Written',tools[0]['output'])
            self.assertTrue(all(item.get('at_ms') for item in items))
