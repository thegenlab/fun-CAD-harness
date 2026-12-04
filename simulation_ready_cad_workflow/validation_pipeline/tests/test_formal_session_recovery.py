"""Formal recovery requires own persisted native state, never an init-only UUID."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..slim_harness import construction

SID='01a0f5ee-aaaa-7000-8000-000000000001'
OTHER='01a0f5ee-bbbb-7000-8000-000000000002'


class FormalRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.project=Path(self.temp.name).resolve();self.turn=self.project/'worker_turns/t001_author'
        (self.turn/'.benchmark-sandbox').mkdir(parents=True)
        self.events=self.turn/'events.jsonl'
        self.events.write_text(json.dumps({'type':'system','subtype':'init','session_id':SID})+'\n'+json.dumps({'type':'user','session_id':SID})+'\n')
        self.state={'request':{'worker_provider':'cursor'},'author_session_id':None}
        (self.project/'workflow.json').write_text(json.dumps(self.state))
        self.budget=patch.object(construction,'budget_for',return_value=object());self.budget.start();self.addCleanup(self.budget.stop)

    def save_session(self,sid=SID):
        payload=self.turn/'.benchmark-sandbox/sandbox-run/session-state';(payload/'cursor').mkdir(parents=True)
        (payload/'session.json').write_text(json.dumps({'client':'cursor','session_id':sid}))
        (payload/'cursor/store.db').write_bytes(b'OWN_SYNTHETIC_NATIVE_STORE')
        records=self.project/'.benchmark-sandbox/sessions/cursor/author-persistent';records.mkdir(parents=True)
        value=json.dumps({'session_id':sid,'session_state_path':str(payload)})
        for name in (sid+'.json','current.json'):(records/name).write_text(value)
        return records

    def test_init_only_formal_events_never_create_recoverable_session(self):
        state=construction.recover_author_session(self.project,copy.deepcopy(self.state))
        self.assertIsNone(state['author_session_id']);self.assertNotIn('author_session_recovered_from',state)

    def test_verified_canonical_record_wins_over_new_raw_init(self):
        records=self.save_session();self.events.write_text(json.dumps({'type':'system','subtype':'init','session_id':OTHER})+'\n')
        state=construction.recover_author_session(self.project,copy.deepcopy(self.state))
        self.assertEqual(state['author_session_id'],SID)
        self.assertEqual(state['author_session_recovered_from'],str(records/'current.json'))
        explicit={**self.state,'author_session_id':SID}
        self.assertEqual(construction.recover_author_session(self.project,copy.deepcopy(explicit)),explicit)

    def test_only_proven_old_auto_inference_is_rejected_with_original_workflow_retained(self):
        state={**self.state,'author_session_id':SID,'author_session_recovered_from':str(self.events)}
        path=self.project/'workflow.json';path.write_text(json.dumps(state,indent=2));original=path.read_bytes()
        ledger=self.project/'construction_budget.json';ledger.write_bytes(b'PRESERVED_LEDGER')
        result=construction.recover_author_session(self.project,copy.deepcopy(state))
        self.assertIsNone(result['author_session_id'])
        evidence=result['author_session_recovery_rejected']
        self.assertEqual(evidence['session_id'],SID);self.assertEqual(Path(evidence['preserved_workflow']).read_bytes(),original)
        self.assertEqual(path.read_bytes(),original);self.assertEqual(ledger.read_bytes(),b'PRESERVED_LEDGER')

    def test_explicit_or_completed_session_is_never_discarded(self):
        explicit={**self.state,'author_session_id':SID}
        self.assertEqual(construction.recover_author_session(self.project,copy.deepcopy(explicit)),explicit)
        with self.events.open('a') as stream:stream.write(json.dumps({'type':'result','subtype':'success','is_error':False,'session_id':SID})+'\n')
        inferred={**explicit,'author_session_recovered_from':str(self.events)}
        self.assertEqual(construction.recover_author_session(self.project,copy.deepcopy(inferred)),inferred)
        with self.assertRaisesRegex(ValueError,'no verified saved state'):
            construction.recover_author_session(self.project,copy.deepcopy(self.state))

    def test_saved_record_cannot_reference_another_projects_private_payload(self):
        records=self.save_session();value=json.loads((records/'current.json').read_text())
        value['session_state_path']=str(self.project/'outside/session-state');Path(value['session_state_path']).mkdir(parents=True)
        (records/'current.json').write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'own private author turn'):
            construction.recover_author_session(self.project,copy.deepcopy(self.state))


if __name__=='__main__':unittest.main()
