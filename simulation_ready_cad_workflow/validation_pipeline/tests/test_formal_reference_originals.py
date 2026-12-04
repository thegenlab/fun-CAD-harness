"""Large readonly review originals are restored from the exact host snapshot."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_relocation, formal_state
from ..benchmark_sandbox.formal_guest_transport import decode_handoff
from ..benchmark_sandbox.remote.hpc.prepare import source_files
from . import test_formal_streaming_archive as streaming_fixtures


class FormalReferenceOriginalTests(unittest.TestCase):
    def setUp(self):
        fixture=streaming_fixtures.FormalStreamingArchiveTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root,self.guest=fixture.root,fixture.guest

    def test_large_prepared_json_rebind_capture_and_restore_keeps_exact_original(self):
        reference=self.root/'reference';review=reference/'review'
        for name in ('design','prepared','template'):(review/name).mkdir(parents=True)
        source=review/'design/body.step';source.write_bytes(b'OWN_PUBLIC_STEP')
        original=json.dumps({'padding':'x'*(16*1024*1024), 'source_file':str(source),
            'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_stat':[0,0,0]}).encode()
        document=review/'prepared/measurement.json';document.write_bytes(original)
        snapshot=self.root/'retained-reference';shutil.copytree(reference,snapshot)
        self.assertIn(document,source_files(reference,formal=True,reference=True))
        private=self.root/'private'
        with patch.dict(sys.modules,{'formal_relocation':formal_relocation}):
            manifest=self.guest.rebind_review(reference,private)
        self.assertTrue(manifest['passed'])
        self.assertNotEqual(document.read_bytes(),original)
        self.assertFalse((private/'review-source-identity/originals').exists())
        work=self.root/'work';work.mkdir();(work/'response.txt').write_bytes(b'OWN_REVIEW_RESPONSE')
        lifecycle=self.root/'cursor-private';lifecycle.mkdir()
        (lifecycle/'summary.json').write_text('{"guest_agent_cleanup_confirmed":true,"auth_absent_after_stop":true}')
        for name in ('ordinary-preflight.json','clock.json'):(lifecycle/name).write_text('{}')
        (lifecycle/'events.jsonl').write_text('')
        control=self.root/'control';control.mkdir()
        config={'client':'cursor','work':str(work),'cwd':str(work),'home':'unused',
            'events':str(lifecycle/'events.jsonl'),'formal':{'response_file':str(self.root/'absent-response')}}
        def mapped_path(*parts):
            path=Path(*parts)
            if path==Path('/run/cursor-private') or Path('/run/cursor-private') in path.parents:
                return lifecycle/path.relative_to('/run/cursor-private')
            if path==Path('/formal-private/review-source-identity'):
                return private/'review-source-identity'
            if path==Path('/formal-private/draft-source-relocation.json'):
                return self.root/'absent-relocation'
            return path
        captured=io.StringIO()
        with patch.dict(sys.modules,{'formal_state':formal_state}), \
                patch.object(formal_state,'capture_session',return_value={'session.json':b'{}'}), \
                patch.object(self.guest,'Path',side_effect=mapped_path),patch.object(self.guest,'require_guest'), \
                patch.object(self.guest,'settings',return_value=config),patch.object(self.guest,'CONTROL',control), \
                redirect_stdout(captured):
            self.guest.capture()
        wire=captured.getvalue()
        self.assertLess(len(wire),1024*1024)
        output=self.root/'decoded'
        receipt=decode_handoff(wire,output,[],reference_source=snapshot)
        self.assertTrue(receipt['work_export_complete'])
        self.assertEqual((output/'lifecycle/review-source-identity/originals/prepared/measurement.json').read_bytes(),original)
        self.assertEqual((output/'work/response.txt').read_bytes(),b'OWN_REVIEW_RESPONSE')
        for label,reference_source in [('missing-snapshot',None),('wrong-snapshot',self.root/'absent')]:
            destination=self.root/label
            with self.assertRaises((ValueError,FileNotFoundError)):
                decode_handoff(wire,destination,[],reference_source=reference_source)
            self.assertFalse(destination.exists())
        retained=snapshot/'review/prepared/measurement.json'
        retained.write_bytes(b'CHANGED')
        with self.assertRaisesRegex(ValueError,'differs'):
            decode_handoff(wire,self.root/'mismatch',[],reference_source=snapshot)
        self.assertFalse((self.root/'mismatch').exists())
        retained.write_bytes(original)
        with self.assertRaisesRegex(ValueError,'Private account value'):
            decode_handoff(wire,self.root/'secret', [b'padding'], reference_source=snapshot)
        self.assertFalse((self.root/'secret').exists())
        retained.unlink()
        with self.assertRaisesRegex(ValueError,'absent'):
            decode_handoff(wire,self.root/'missing-file',[],reference_source=snapshot)
        self.assertFalse((self.root/'missing-file').exists())


if __name__=='__main__':unittest.main()
