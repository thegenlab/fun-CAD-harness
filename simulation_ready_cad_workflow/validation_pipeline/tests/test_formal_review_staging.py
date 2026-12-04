"""Final copied-source identities and sealing; no account, model or sandbox launch."""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..benchmark_sandbox.formal_review import rebind_review_inputs
from ..benchmark_sandbox.remote.cpu import native_codex as native
from ..benchmark_sandbox.agents import staging
from ..benchmark_sandbox.formal_relocation import map_review_document
from ..slim_harness.validation_scope import make_validation_scope, validate_validation_scope


class ReviewStagingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve()
        self.addCleanup(self.clean)

    def clean(self):
        for path in self.root.rglob('*'):
            path.chmod(0o700 if path.is_dir() else 0o600)
        self.temp.cleanup()

    def reference(self, root, final=None):
        for name in ('design','prepared','template'):(root/'review'/name).mkdir(parents=True)
        source=root/'review/design/model.step';source.write_bytes(b'UNCHANGED_PUBLIC_SOURCE')
        actual=(final or root)/'review/design/model.step'
        value={'source_file':str(actual),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
               'source_stat':[0,0,0],'mass_kg':.125,'physical_pass':False}
        prepared=root/'review/prepared/prepared.json';prepared.write_text(json.dumps(value))
        (root/'review/design/scene.json').write_text('{"not_prepared":true}')
        (root/'project').mkdir();(root/'project/frozen_experiment.json').write_bytes(b'{"exact": "format"}\n')
        return source,prepared,value

    def assert_rebound(self, reference, evidence):
        source=reference/'review/design/model.step';prepared=reference/'review/prepared/prepared.json'
        value=json.loads(prepared.read_text());info=source.stat()
        self.assertEqual(value['source_stat'],[info.st_size,info.st_mtime_ns,info.st_ino])
        self.assertEqual(value['source_sha256'],hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(value['mass_kg'],.125);self.assertFalse(value['physical_pass'])
        manifest=json.loads((evidence/'review-source-identity/manifest.json').read_text())
        self.assertTrue(manifest['passed']);self.assertTrue(manifest['records'])
        self.assertEqual(json.loads((evidence/'review-source-identity/originals/prepared/prepared.json').read_text())['source_stat'],[0,0,0])
        self.assertEqual((reference/'project/frozen_experiment.json').read_bytes(),b'{"exact": "format"}\n')

    def test_pure_hook_preserves_source_and_nonprepared_documents(self):
        reference=self.root/'reference';source,prepared,value=self.reference(reference)
        original=prepared.read_bytes();source_bytes=source.read_bytes()
        rebind_review_inputs(reference,self.root/'private')
        self.assert_rebound(reference,self.root/'private')
        self.assertEqual(source.read_bytes(),source_bytes)
        self.assertEqual((self.root/'private/review-source-identity/originals/prepared/prepared.json').read_bytes(),original)

    def test_relocated_scope_stays_valid_after_final_source_stat_rebind(self):
        reference=self.root/'reference';source,prepared,_value=self.reference(reference)
        old=str(self.root/'old-model.step')
        body={'id':'body','source_file':old,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'source_solid_ids':['solid'],'source_stat':[0,0,0]}
        value={'bodies':[body],'validation_scope':make_validation_scope([body])}
        mapped=map_review_document(value,[(old,str(source))])
        prepared.write_text(json.dumps(mapped))
        rebind_review_inputs(reference,self.root/'private-signed')
        final=json.loads(prepared.read_text())
        validate_validation_scope(final['validation_scope'],final['bodies'])
        self.assertEqual(final['validation_scope'],mapped['validation_scope'])
        info=source.stat()
        self.assertEqual(final['bodies'][0]['source_stat'],[info.st_size,info.st_mtime_ns,info.st_ino])

    def test_changed_source_or_outside_view_prevents_every_prepared_write(self):
        for outside in (False,True):
            reference=self.root/('outside' if outside else 'changed');source,prepared,value=self.reference(reference)
            other=prepared.with_name('z-second.json')
            bad=dict(value)
            if outside:
                external=self.root/'external.step';external.write_bytes(source.read_bytes());bad['source_file']=str(external)
            else:bad['source_sha256']='0'*64
            other.write_text(json.dumps(bad));originals={p:p.read_bytes() for p in (prepared,other)}
            with self.subTest(outside=outside),self.assertRaises(ValueError):
                rebind_review_inputs(reference,self.root/('private-'+str(outside)))
            self.assertEqual({p:p.read_bytes() for p in originals},originals)

    def test_native_stage_runs_hook_after_actual_copy_before_existing_readonly_seal(self):
        final=self.root/'native-final';bundle=self.root/'bundle';bundle.mkdir();(bundle/'input').mkdir()
        self.reference(bundle/'reference',final/'reference')
        (bundle/'PROMPT.txt').write_text('No model starts in this test.')
        task={key:'' for key in native.TASK_FIELDS|{'source_spec'}}
        task.update(schema_version=1,client='codex',model='gpt-6-astra',timeout_seconds=17,newremote_run_root='/declared/native-final')
        files=[]
        for path in bundle.rglob('*'):
            if path.is_file():files.append({'path':path.relative_to(bundle).as_posix(),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        (bundle/'task.json').write_text(json.dumps(task));(bundle/'bundle.json').write_text(json.dumps({'task':task,'files':files}))
        runtime_root=self.root/'runtime';runtime_root.mkdir();runtime={}
        for name in ('python_executable','codex_executable','srt_node','tini','ssl_cert_file'):
            path=runtime_root/name;path.write_bytes(b'PUBLIC_FAKE_EXECUTABLE');runtime[name]=str(path)
        entry=runtime_root/'srt/dist/cli.js';entry.parent.mkdir(parents=True);entry.write_text('')
        wrapper=entry.parent.parent/'vendor/seccomp/x64/apply-seccomp';wrapper.parent.mkdir(parents=True);wrapper.write_bytes(b'public wrapper')
        runtime.update(srt_entrypoint=str(entry),allocation_id='367519')
        work=self.root/'seed';work.mkdir()
        with patch.object(native,'_exclude_account'),patch.object(native,'_canonical_boundaries',return_value=(str(final),[str(runtime_root)])), \
                patch.object(native,'WRAPPER_DIGEST',hashlib.sha256(wrapper.read_bytes()).hexdigest()),patch.object(native,'_clock',return_value={}), \
                patch.object(native,'_build_config',return_value={'task_policy':{'mounts':[]}}):
            native._stage(bundle,runtime,formal_turn={'work_source':str(work),'readonly':False})
        self.assert_rebound(final/'reference',final/'controller')
        self.assertFalse((final/'reference/review/prepared/prepared.json').stat().st_mode&stat.S_IWUSR)
        self.assertFalse((final/'reference/review/design/model.step').stat().st_mode&stat.S_IWUSR)
        self.assertEqual(json.loads((bundle/'reference/review/prepared/prepared.json').read_text())['source_stat'],[0,0,0])

    def test_linux_stage_extracts_then_rebinds_then_seals_without_model_or_account(self):
        final=self.root/'wsl-final';source=self.root/'source';self.reference(source,final/'reference')
        prompt=self.root/'prompt.txt';prompt.write_text('No model starts.')
        entry=self.root/'runtime/dist/cli.js';entry.parent.mkdir(parents=True);entry.write_text('')
        wrapper=entry.parent.parent/'vendor/seccomp/x64/apply-seccomp';wrapper.parent.mkdir(parents=True);wrapper.write_bytes(b'public wrapper')
        target=(final/'reference').as_posix()
        config={'pair_root':final.as_posix(),'work':str(final/'work'),'srt_entrypoint':str(entry),
            'runtime':{'run_user':'harness','srt_wrapper_sha256':hashlib.sha256(wrapper.read_bytes()).hexdigest()},
            'task_policy':{'mounts':[{'target':target,'access':'read'}]},
            'formal_turn':{'response_schema':str(final/'reference/formal-response-schema.json')}}
        job={'config':config,'prompt_file':str(prompt),'staging_mounts':[{'source':str(source),'target':target,'access':'read'}]}
        payload=staging.build_public_archive(job)
        pwd=SimpleNamespace(getpwnam=lambda _:SimpleNamespace(pw_uid=1000,pw_gid=1000))
        with patch.dict(sys.modules,{'pwd':pwd}),patch.object(os,'chown',create=True), \
                patch('sys.argv',['stage',str(final)]),patch('sys.stdin',SimpleNamespace(buffer=io.BytesIO(payload))), \
                patch('sys.stdout',io.StringIO()),patch.object(sys,'path',list(sys.path)):
            exec(compile(staging.STAGE,'actual-linux-stage','exec'),{})
        self.assert_rebound(final/'reference',final/'__controller')
        self.assertFalse((final/'reference/review/prepared/prepared.json').stat().st_mode&stat.S_IWUSR)
        self.assertEqual(json.loads((source/'review/prepared/prepared.json').read_text())['source_stat'],[0,0,0])


if __name__=='__main__':unittest.main()
