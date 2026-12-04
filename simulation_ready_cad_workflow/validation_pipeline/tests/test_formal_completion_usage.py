"""Count reported CLI invocation usage; never infer API requests or session deltas."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from ..slim_harness.construction_completion import _model_usage


class FormalCompletionUsageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.project=Path(self.temp.name)
        self.saved=json.loads((Path(__file__).parent/'fixtures/formal_cli_usage.json').read_text(encoding='utf-8'))

    def turn(self,name,client,*,events=None,receipt=None,response=None):
        row=self.saved[client];turn=self.project/'worker_turns'/name
        private=turn/'.benchmark-sandbox/sandbox-run';private.mkdir(parents=True)
        self.write(private/'formal-receipt.json',row['receipt'] if receipt is None else receipt)
        values=row['events'] if events is None else events
        (turn/'events.jsonl').write_text(''.join(json.dumps(value)+'\n' for value in values),encoding='utf-8')
        if response is not None:self.write(turn/'response.json',response)
        return turn

    def write(self,path,value):
        path.write_text(json.dumps(value),encoding='utf-8')

    def test_saved_cursor_and_codex_reports_are_collected_without_live_files(self):
        self.turn('t004_author','cursor',response={'usage':self.saved['cursor']['events'][-1]['usage']})
        self.turn('t007_template_review_fill','codex')
        usage=_model_usage(self.project)
        self.assertEqual(usage['calls'],2)
        self.assertEqual(usage['calls_without_reported_usage'],0)
        self.assertEqual(usage['incomplete_call_snapshots'],0)
        self.assertEqual(usage['reported_totals'],{
            'input_tokens':914573,'cached_input_tokens':736384,'output_tokens':5461})
        self.assertEqual(usage['total_tokens'],920034)

    def test_existing_live_snapshot_has_precedence_and_is_not_double_counted(self):
        turn=self.turn('t004_author','cursor',response={'usage':self.saved['cursor']['events'][-1]['usage']})
        self.write(turn/'usage.live.json',{'call_id':'original-cli-call','status':'completed',
            'usage':{'input_tokens':12,'cached_input_tokens':3,'output_tokens':4}})
        usage=_model_usage(self.project)
        self.assertEqual(usage['calls'],1)
        self.assertEqual(usage['total_tokens'],16)

    def test_pre_model_failure_and_untrusted_response_are_not_cli_invocations(self):
        self.turn('t003_author','cursor',events=[],receipt={**self.saved['cursor']['receipt'],
            'status':'failed','client_completed':False},response={'usage':self.saved['cursor']['events'][-1]['usage']})
        turn=self.turn('t008_author','codex')
        (turn/'.benchmark-sandbox/sandbox-run/formal-receipt.json').unlink()
        self.assertEqual(_model_usage(self.project)['calls'],0)

    def test_initialized_cli_without_usage_is_counted_as_missing_not_estimated(self):
        self.turn('t002_author','cursor',events=[self.saved['cursor']['events'][0]],
            receipt={**self.saved['cursor']['receipt'],'status':'cancelled','client_completed':False})
        usage=_model_usage(self.project)
        self.assertEqual(usage['calls'],1)
        self.assertEqual(usage['calls_without_reported_usage'],1)
        self.assertEqual(usage['incomplete_call_snapshots'],1)
        self.assertEqual(usage['reported_totals']['input_tokens'],0)

    def test_resumed_native_session_does_not_merge_two_cli_invocations(self):
        self.turn('t002_author','cursor',events=[self.saved['cursor']['events'][0]],
            receipt={**self.saved['cursor']['receipt'],'status':'cancelled','client_completed':False})
        self.turn('t004_author','cursor')
        usage=_model_usage(self.project)
        self.assertEqual(usage['calls'],2)
        self.assertEqual(usage['calls_without_reported_usage'],1)
        self.assertEqual(usage['total_tokens'],700938)

    def test_existing_cli_call_identity_deduplicates_repeated_records(self):
        receipt={**self.saved['codex']['receipt'],'call_id':'same-recorded-cli-call'}
        self.turn('t007_template_review_fill','codex',receipt=receipt)
        self.turn('t009_template_review_fill','codex',receipt=receipt)
        self.assertEqual(_model_usage(self.project)['calls'],1)

    def test_mismatched_native_session_initialization_is_not_counted(self):
        event=copy.deepcopy(self.saved['cursor']['events'][0]);event['session_id']='different-session'
        self.turn('t004_author','cursor',events=[event])
        self.assertEqual(_model_usage(self.project)['calls'],0)

    def test_codex_mismatched_initialization_cannot_be_masked_by_completion(self):
        events=copy.deepcopy(self.saved['codex']['events']);events[0]['thread_id']='different-session'
        self.turn('t007_template_review_fill','codex',events=events)
        self.assertEqual(_model_usage(self.project)['calls'],0)


if __name__=='__main__':unittest.main()
