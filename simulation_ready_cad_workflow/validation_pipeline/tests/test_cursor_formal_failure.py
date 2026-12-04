"""Offline replay of a Cursor quota failure; no account, WSL or model calls."""
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ..benchmark_sandbox.agents import cursor_entry, cursor_worker
from ..benchmark_sandbox import formal_transport, formal_worker

SID='01a0f5ee-aaaa-7000-8000-000000000001'
QUOTA="ActionRequiredError: Increase limits for faster responses You're out of usage. Switch to Auto, or ask your admin to increase your limit to continue.\n"


def export_failure(root, terminal=None, stderr=QUOTA, events=None):
    root=Path(root);case=root/'remote/evidence';home=root/'remote/srt/private-home';work=root/'remote/work'
    for path in (case,home,work):path.mkdir(parents=True)
    terminal=terminal or {'passed':False,'cleanup_confirmed':True,'temporary_account_removed':True,
        'turn_completed':False,'cancelled':False,'client_result':{'returncode':1},'shared_input_released':True}
    events=events or [{'type':'system','subtype':'init','session_id':SID,'model':'Grok 4.6 Extra High Fast'},
                      {'type':'user','session_id':SID,'message':{'content':'Own task input'}}]
    data=''.join(json.dumps(row)+'\n' for row in events)
    (home/'events.jsonl').write_text(data);(case/'sanitized-events.jsonl').write_text(data)
    (case/'backend-receipt.json').write_text(json.dumps(terminal));(case/'sanitized-client.stderr.log').write_bytes(stderr.encode())
    config={'controller_root':str(case),'work':str(work),'srt_output':str(home.parent),
        'client_state':str(root/'remote/client-state'),'public_code':str(Path(__file__).resolve().parents[3]),
        'formal_turn':{'readonly':False},'export_roots':[],'trusted_public':'/public',
        'runtime':{'distribution':'not-launched','python_executable':'/python'},'controller_timeout_seconds':60}
    output=io.StringIO()
    with patch.object(sys,'path',[str(Path(cursor_worker.__file__).parent),*sys.path]),patch('sys.stdout',output):
        cursor_worker.export(config)
    return config,terminal,json.loads(output.getvalue())


def replay_entry(root, config, terminal, bundle):
    job={'config':config,'run_root':str(Path(root)/'host'),'runtime_profile':{},'preflight_only':False}
    before={'returncode':0,'rows':[{'type':'preflight','receipt':{'passed':True}}]}
    outcome={'returncode':1,'rows':[{'type':'terminal','receipt':terminal}]}
    with patch.object(cursor_entry,'_invoke',side_effect=[before,outcome]),patch.object(cursor_entry.subprocess,'run',side_effect=[
            subprocess.CompletedProcess([],0,b'{}',b''),subprocess.CompletedProcess([],0,json.dumps(bundle).encode(),b'')]):
        result=cursor_entry._run(job,input_release_event=threading.Event(),cancel_event=threading.Event(),report=lambda _row:None,synthetic=b'{}')
    return job,result


class CursorFormalFailureTests(unittest.TestCase):
    def test_init_only_state_does_not_hide_quota_or_confirmed_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,terminal,bundle=export_failure(root)
            self.assertFalse(bundle['session_export']['available']);self.assertFalse(bundle['session_export']['resumable'])
            self.assertFalse(any(name.startswith('session-state/') for name in bundle['files']))
            self.assertEqual(base64.b64decode(bundle['files']['evidence/client.stderr.log']).decode(),QUOTA)
            job,result=replay_entry(root,config,terminal,bundle)
            self.assertFalse(result['passed']);self.assertTrue(result['cleanup_confirmed']);self.assertTrue(result['temporary_account_removed'])
            self.assertFalse(result['work_export_complete']);self.assertFalse(result['session_state_preserved'])
            self.assertEqual(result['provider_error']['kind'],'quota')
            self.assertIn('no resumable native session state',result['provider_error']['message'])
            self.assertTrue((Path(job['run_root'])/'evidence/cursor/backend-receipt.json').is_file())

    def test_completed_turn_missing_native_state_remains_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            terminal={'passed':True,'cleanup_confirmed':True,'temporary_account_removed':True,'turn_completed':True,
                'client_result':{'returncode':0},'shared_input_released':True}
            config,terminal,bundle=export_failure(directory,terminal,stderr='')
            _,result=replay_entry(directory,config,terminal,bundle)
            self.assertFalse(result['passed']);self.assertFalse(result['session_state_preserved'])
            self.assertTrue(result['turn_completed']);self.assertTrue(result['cleanup_confirmed'])
            self.assertIsNone(result['provider_error'])

    def test_original_authentication_failure_and_cancellation_are_not_quota(self):
        terminal={'cleanup_confirmed':True,'turn_completed':False,'client_result':{'returncode':1}}
        value=cursor_entry.provider_failure(terminal,'Authentication failed. Please log in.',session_available=False)
        self.assertEqual(value['kind'],'authentication')
        self.assertIsNone(cursor_entry.provider_failure({**terminal,'cancelled':True},QUOTA,session_available=False))
        self.assertIsNone(cursor_entry.provider_failure({**terminal,'client_result':{'returncode':1,'timed_out':True}},QUOTA,session_available=False))

    def test_quota_survives_formal_transport_and_worker_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config,terminal,bundle=export_failure(root)
            job,backend=replay_entry(root,config,terminal,bundle)
            output=root/'private-transport';output.mkdir()
            events=Path(job['run_root'])/'evidence/cursor/events.jsonl'
            backend_result={'receipt':backend,'events':events,'work':root/'no-work','session':root/'no-session','response':root/'no-response'}
            request={'client':'cursor','role':'author','model':'cursor-grok-4.6-xhigh-fast','runtime_profile':{'backend':'local_wsl'}}
            with patch.object(formal_transport,'_local',return_value=backend_result):
                formal=formal_transport.run_turn(request,output,threading.Event())
            self.assertEqual(formal['status'],'provider_error');self.assertEqual(formal['provider_error']['kind'],'quota')
            self.assertFalse(formal['passed']);self.assertFalse(formal['client_completed']);self.assertTrue(formal['cleanup_confirmed'])
            project=root/'project';project.mkdir();(project/'workflow.json').write_text('{"request":{}}')
            worker=SimpleNamespace(benchmark_sandbox_context={'client':'cursor'},session_id=None)
            process=Mock(returncode=1);process.poll.return_value=1
            plan={'output':output,'request':root/'request.json','project':project,'source':None,'mappings':[]}
            with patch.object(formal_worker,'prepare_turn',return_value=plan),patch.object(formal_transport,'start_turn',return_value=process):
                result=formal_worker.run_turn(worker,project,'own prompt',root/'public-turn',30)
            self.assertEqual(result['status'],'provider_error');self.assertEqual(result['provider_error']['kind'],'quota')
            self.assertTrue(result['provider_error']['cleanup_confirmed']);self.assertFalse(result['provider_error']['cleanup_confirmation_pending'])
            self.assertIsNone(result['session_id'])


if __name__=='__main__':unittest.main()
