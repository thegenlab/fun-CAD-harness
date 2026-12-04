"""Formal guest preparation and handoff checks without VM, account or model."""
import ast
import base64
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox.remote.hpc.prepare import prepare_hpc
from ..benchmark_sandbox.remote.cpu.cursor_guest import _preflight_init
from ..benchmark_sandbox.formal_guest_transport import decode_handoff, decode_native_line, send_stop
from ..benchmark_sandbox import formal_archive, formal_limits, formal_relocation, formal_state
from ..benchmark_sandbox.remote.hpc import formal_generation
from ..benchmark_sandbox.remote.hpc import prepare as hpc_prepare
from ..benchmark_sandbox.remote.hpc._cursor.phase_evidence import inspect_phase


class FormalGuestTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        for name in ('input','reference','work'):(self.root/name).mkdir()
        (self.root/'prompt.md').write_text('Use the declared own workspace and return JSON.')
        (self.root/'work/model.py').write_text('PUBLIC_OWN_MODEL')
        (self.root/'reference/formal-response-schema.json').write_text('{"type":"object"}')

    def prepare(self,client,readonly=False,effort='high',chrono=False):
        name=client+('-review' if readonly else '-author')
        task={'schema_version':1,'client':client,'prompt_file':'prompt.md','input_directory':'input',
            'reference_directory':'reference','newremote_run_root':'/owned-runs/'+name,
            'model':'gpt-6-astra' if client=='codex' else 'cursor-grok-4.6-xhigh-fast','timeout_seconds':None}
        spec=self.root/(name+'.json');spec.write_text(json.dumps(task))
        formal={'work_source':str(self.root/'work'),'readonly':readonly,'reasoning_effort':effort,
                'session_id':None,'session_state_source':None,'images':[]}
        if chrono:
            folder=self.root/(client+'-runtime');folder.mkdir()
            image=folder/'chrono.squashfs'
            image.write_bytes(b'PUBLIC_IMAGE_FIXTURE');image.chmod(0o444)
            formal.update(chrono_image=str(image),chrono_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
        output=self.root/name
        prepare_hpc(spec,output,planned_runtime={'outer_backend':'hpc_nsjail_guest',
            'runtime_descriptor':{'normal_account_source':'/private/normal-account.json'}},formal_turn=formal)
        return output/'payload'

    def test_codex_author_and_readonly_reviewer_keep_exact_model_and_effort(self):
        for readonly,effort in ((False,'high'),(True,'medium')):
            payload=self.prepare('codex',readonly,effort)
            source=(payload/'guest-init').read_text()
            self.assertIn('for directory in formal-private bin ',source)
            self.assertIn('export PYTHONPATH=/reference/sdk:/reference',source)
            subprocess.run(['/bin/sh','-n',str(payload/'guest-init')],check=True,timeout=5)
            self.assertIn('--model gpt-6-astra',source)
            self.assertIn('model_reasoning_effort="'+effort+'"',source)
            self.assertIn('formal_guest.py codex-exec /opt/codex/codex exec',source)
            self.assertLess(source.index('formal_guest.py rebind-review'),source.index('mount --bind /reference /reference'))
            self.assertLess(source.index('mount -o remount,bind,ro /reference'),source.index('formal_guest.py codex-exec'))
            if readonly:self.assertIn('"/work"="read","/response-work"="write"',source)
            self.assertEqual((payload/'inputs/formal-private/work-seed/model.py').read_text(),'PUBLIC_OWN_MODEL')
            self.assertFalse((payload/'inputs/reference/work-seed').exists())
            ast.parse((payload/'remote_payload.py').read_text())
            self.assertIn('isa-serial,chardev=formalstop,index=1',(payload/'remote_payload.py').read_text())

    def test_codex_collection_allows_full_archive_after_model_cleanup(self):
        encoded_bytes = ((formal_limits.GZIP_BYTES + 2) // 3) * 4
        required_seconds = (encoded_bytes + 128 * 1024 - 1) // (128 * 1024) + 300
        for readonly, effort in ((False, 'high'), (True, 'medium')):
            with self.subTest(readonly=readonly):
                payload = self.prepare('codex', readonly, effort)
                source = (payload / 'guest-init').read_text()
                commands = [line.strip() for line in source.splitlines()
                            if line.strip().endswith('/reference/formal_guest.py capture')]
                self.assertEqual(len(commands), 1)
                command = commands[0]
                argv = shlex.split(command)
                self.assertEqual(argv[:6], ['/bin/busybox', 'timeout', '-s', 'TERM', '-k', '3'])
                self.assertGreaterEqual(int(argv[6]), required_seconds)
                self.assertEqual(int(argv[6]), formal_limits.POST_MODEL_CAPTURE_SECONDS)
                self.assertLessEqual(int(argv[6]), 6800)
                self.assertEqual(argv[7:], ['/usr/bin/cad-python', '-I', '/reference/formal_guest.py', 'capture'])
                cleanup_gate = 'if [ "$guest_agent_process_cleanup_confirmed" = true ] && [ "$auth_removed" = true ]; then'
                self.assertLess(source.index('model_exit=$?'), source.index(cleanup_gate))
                self.assertLess(source.index(cleanup_gate), source.index(command))
                self.assertIn('as_agent /run-model.sh > /model.events.jsonl', source)
                self.assertIn("'timeout_seconds':None", (payload / 'remote_payload.py').read_text())
                self.assertLess(source.index(command), source.index('wait "$formal_stop_pid"'))

    def test_cursor_formal_hooks_preserve_noaccount_preflight_branch(self):
        payload=self.prepare('cursor',True,'medium')
        source=(payload/'guest-init').read_text()
        self.assertIn('for directory in formal-private bin ',source)
        self.assertIn('export PYTHONPATH=/reference/sdk:/reference',source)
        self.assertIsNone(json.loads((payload/'data/reference/formal-turn.json').read_text())['reasoning_effort'])
        self.assertIn('formal_guest.py capture',source)
        self.assertLess(source.index('formal_guest.py rebind-review'),source.index('seal /reference\n'))
        self.assertLess(source.index('mount -t squashfs -o ro,nodev,nosuid /dev/vdb'),source.index('formal_guest.py rebind-review'))
        ordinary=_preflight_init(source)
        subprocess.run(['/bin/sh','-n'],input=ordinary,text=True,check=True,timeout=5)
        self.assertIn('formal_guest.py rebind-review',ordinary)
        self.assertIn('formal_guest.py prepare-runtime',ordinary)
        self.assertNotIn('formal_guest.py prepare ||',ordinary)
        for action in ('stop-listener','events','capture'):
            self.assertNotIn('formal_guest.py '+action,ordinary)
        self.assertNotIn('formal_events_pid',ordinary)
        self.assertNotIn('guest_guardian.py >',ordinary)
        self.assertEqual((payload/'formal-private/work-seed/model.py').read_text(),'PUBLIC_OWN_MODEL')
        for path in payload.rglob('*.py'):ast.parse(path.read_text())

    def guest_helper(self):
        source=formal_generation.BASE/'formal_guest.py'
        spec=importlib.util.spec_from_file_location('reviewed_formal_guest',source)
        module=importlib.util.module_from_spec(spec)
        with patch.object(sys,'path',list(sys.path)),patch.dict(sys.modules,{'formal_limits': formal_limits, 'formal_state': formal_state}):
            spec.loader.exec_module(module)
        return module

    def test_cursor_terminal_binding_uses_only_actual_role_native_state(self):
        for readonly,slug in ((False,'home-agent-work'),(True,'response-work')):
            payload=self.prepare('cursor',readonly)
            policy=json.loads((payload/'data/reference/formal-turn.json').read_text())['formal_cursor_policy']
            expected='/home/agent/state/projects/'+slug+'/terminals'
            self.assertEqual(policy['terminal_outputs'],[{'data_root':'/home/agent/state','root':expected}])
            self.assertIn('/home/agent/state',policy['deny_roots'])
            self.assertNotIn('/home/agent/state',policy['read_roots'])
            self.assertNotIn(expected,policy['read_roots'])
            self.assertNotIn(expected,policy['write_roots'])
            self.assertIn('Write(/home/agent/state/**)',policy['permissions']['deny'])
            self.assertNotIn('Read(/home/agent/state/**)',policy['permissions']['deny'])
            self.assertIn('CURSOR_DATA_DIR=/home/agent/state',(payload/'guest-init').read_text())

    def hook_export_helper(self):
        payload=self.prepare('cursor')
        spec=importlib.util.spec_from_file_location('formal_hook_private_export',payload/'private_export.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        helper.PRIVATE=self.root/'private';helper.PRIVATE.mkdir()
        log=self.root/'hook-log.jsonl';log.write_bytes(b'')
        helper.Path=lambda value:log if value=='/run/cursor-policies/formal-hook-events.jsonl' else Path(value)
        return payload,helper,log

    def test_model_hook_export_is_metadata_projection_after_preflight_offset(self):
        payload,helper,log=self.hook_export_helper()
        before=b'{"preflight":"not a model event"}\n'
        row={'hook_source':'enterprise-formal-folders','tool_name':'Write','input_keys':['file_path'],
            'input_types':{'file_path':'string'},'admitted':False,'tool_use_id':'original-model-call',
            'decision_error':{'name':'Error','code':'ENOENT','reason':'missing_read_target'},
            'content':'MUST_NOT_EXPORT','command':'MUST_NOT_EXPORT'}
        log.write_bytes(before+json.dumps(row).encode()+b'\n')
        (helper.PRIVATE/'formal-model-hook-offset.json').write_text(json.dumps({'offset':len(before)}))
        helper.capture_model_hook_metadata()
        captured=(helper.PRIVATE/'formal-model-hook-events.jsonl').read_bytes()
        self.assertEqual(json.loads(captured),{key:row[key] for key in ('tool_name','input_keys','input_types','admitted','tool_use_id','decision_error')})
        self.assertNotIn(b'MUST_NOT_EXPORT',captured)
        source=(payload/'guest-init').read_text()
        self.assertLess(source.index('FORMAL_HOOK_OFFSET'),source.index('guest_guardian.py >'))
        self.assertLess(source.index("s['auth_absent_after_stop']="),source.index('private_export.py --formal-model-hooks'))
        self.assertLess(source.index('private_export.py --formal-model-hooks'),source.index('formal_guest.py capture'))
        preflight=_preflight_init(source)
        self.assertNotIn('--formal-model-hooks',preflight)
        self.assertNotIn('FORMAL_HOOK_OFFSET',preflight)
        self.assertEqual(preflight.count('/reference/private_export.py'),1)

    def test_model_hook_export_rejects_partial_invalid_and_oversize_rows(self):
        _,helper,log=self.hook_export_helper()
        (helper.PRIVATE/'formal-model-hook-offset.json').write_text('{"offset":0}')
        row={'hook_source':'enterprise-formal-folders','tool_name':'Write','input_keys':['path'],'input_types':{'path':'string'},'admitted':False,'tool_use_id':None}
        invalid=[json.dumps(row).encode(),b'{"broken":true}\n',b'x'*1048577,
            json.dumps({**row,'input_keys':['x']*65}).encode()+b'\n',
            json.dumps({**row,'admitted':'false'}).encode()+b'\n',
            json.dumps({**row,'input_types':{'path':'actual secret text'}}).encode()+b'\n',
            json.dumps({**row,'decision_error':{'name':'Error','code':None,'reason':'actual secret text'}}).encode()+b'\n',
            json.dumps({**row,'decision_error':{'name':'Error','code':None,'reason':'unclassified','message':'secret'}}).encode()+b'\n']
        for data in invalid:
            log.write_bytes(data)
            with self.subTest(length=len(data)),self.assertRaises(ValueError):helper.capture_model_hook_metadata()
        self.assertFalse((helper.PRIVATE/'formal-model-hook-events.jsonl').exists())

    def test_model_hook_private_envelope_requires_cleanup_but_not_saved_session(self):
        _,helper,log=self.hook_export_helper()
        (helper.PRIVATE/'formal-model-hook-offset.json').write_text('{"offset":0}')
        row={'hook_source':'enterprise-formal-folders','tool_name':'Write','input_keys':['path'],'input_types':{'path':'string'},'admitted':False,'tool_use_id':'original'}
        log.write_text(json.dumps(row)+'\n')
        summary=helper.PRIVATE/'summary.json';summary.write_text('{"guest_agent_cleanup_confirmed":false,"auth_absent_after_stop":true}')
        with patch.dict(os.environ,{'GUEST_CURSOR_HANDOFF':'1'}),patch.object(os,'geteuid',return_value=0,create=True),patch.object(sys,'argv',['private_export.py','--formal-model-hooks']),redirect_stdout(io.StringIO()) as output:
            self.assertEqual(helper.main(),32)
            self.assertNotIn('CURSOR_PRIVATE_BASE64_BEGIN',output.getvalue())
            self.assertFalse((helper.PRIVATE/'formal-model-hook-events.jsonl').exists())
            self.assertFalse((helper.PRIVATE/'formal-client-stderr.tail.log').exists())
            self.assertFalse((helper.PRIVATE/'formal-client-stderr.json').exists())
            summary.write_text('{"guest_agent_cleanup_confirmed":true,"auth_absent_after_stop":true}')
            self.assertEqual(helper.main(),0)
        block=output.getvalue().split('CURSOR_PRIVATE_BASE64_BEGIN\n',1)[1].split('\nCURSOR_PRIVATE_BASE64_END',1)[0]
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode(block)))) as archive:
            self.assertEqual(set(archive.getnames()),{'private/summary.json','private/formal-model-hook-events.jsonl',
                'private/formal-client-stderr.tail.log','private/formal-client-stderr.json'})
        self.assertFalse((helper.PRIVATE/'session').exists())

    def stderr_export(self,helper):
        (helper.PRIVATE/'summary.json').write_text(
            '{"guest_agent_cleanup_confirmed":true,"auth_absent_after_stop":true,"client_returncode":1}')
        with patch.dict(os.environ,{'GUEST_CURSOR_HANDOFF':'1'}),\
                patch.object(os,'geteuid',return_value=0,create=True),\
                patch.object(sys,'argv',['private_export.py','--formal-model-hooks']),\
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(helper.main(),0)
        return output.getvalue()

    def private_frame_files(self,wire):
        block=wire.split('CURSOR_PRIVATE_BASE64_BEGIN\n',1)[1].split('\nCURSOR_PRIVATE_BASE64_END',1)[0]
        packed=base64.b64decode(block,validate=True)
        self.assertLessEqual(len(packed),1048576)
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(packed))) as archive:
            self.assertTrue(all(row.mode==0o600 for row in archive.getmembers()))
            return {row.name:archive.extractfile(row).read() for row in archive.getmembers()}

    def private_decoder(self,payload):
        spec=importlib.util.spec_from_file_location('formal_stderr_private_decoder',payload/'host_evidence.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        return helper

    def formal_frame(self):
        files={'events.jsonl':b'{"type":"system","subtype":"init"}\n',
               'lifecycle/summary.json':b'{"client_returncode":1}',
               'lifecycle/ordinary-preflight.json':b'{}','lifecycle/clock.json':b'{}',
               'work/model.py':b'PUBLIC_OWN_MODEL',
               'handoff.json':b'{"work_files":["model.py"],"work_export_complete":true}'}
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w') as archive:
            for name,data in files.items():
                entry=tarfile.TarInfo(name);entry.size=len(data)
                archive.addfile(entry,io.BytesIO(data))
        return ('FORMAL_PRIVATE_BASE64_BEGIN\n'+base64.b64encode(gzip.compress(buffer.getvalue())).decode()
                +'\nFORMAL_PRIVATE_BASE64_END')

    def test_formal_stderr_small_tail_has_private_host_readback_without_public_or_account_exposure(self):
        payload,helper,_=self.hook_export_helper()
        secret=b'SYNTHETIC_PRIVATE_DIAGNOSTIC_VALUE_123456789'
        stderr=b'Native request failed: '+secret+b'\n'
        source=helper.PRIVATE/'client.stderr.log';source.write_bytes(stderr)
        (helper.PRIVATE/'auth.json').write_bytes(b'ACCOUNT_FILE_MUST_NOT_BE_READ_OR_EXPORTED')
        wire=self.stderr_export(helper)
        retained=self.root/'private-serial.stdout.log';retained.write_text(wire);retained.chmod(0o600)
        files=self.private_frame_files(retained.read_text())
        decoded=self.private_decoder(payload).decode_private(retained.read_text(),self.root/'private-decoded')
        self.assertEqual(decoded,files)
        self.assertEqual(set(files),{'private/summary.json','private/formal-client-stderr.tail.log',
                                    'private/formal-client-stderr.json'})
        self.assertEqual(files['private/formal-client-stderr.tail.log'],stderr)
        metadata=json.loads(files['private/formal-client-stderr.json'])
        self.assertEqual((metadata['status'],metadata['original_size_bytes'],metadata['tail_offset_bytes'],
                          metadata['retained_bytes'],metadata['truncated']),('captured',len(stderr),0,len(stderr),False))
        self.assertEqual(source.read_bytes(),stderr)
        self.assertNotIn(secret.decode(),wire)
        combined=wire+self.formal_frame()
        public=formal_archive.cursor_lifecycle_files(combined,self.root/'normal-lifecycle')
        self.assertEqual(public,formal_archive.cursor_lifecycle_files(self.formal_frame(),self.root/'without-diagnostics'))
        self.assertFalse(any('stderr' in name for name in public))
        self.assertFalse(any(secret in data for data in public.values()))
        destination=self.root/'normal-handoff'
        decode_handoff(combined,destination,[secret])
        self.assertEqual((destination/'work/model.py').read_bytes(),b'PUBLIC_OWN_MODEL')
        self.assertFalse(any('stderr' in path.name for path in destination.rglob('*')))

    def test_formal_stderr_large_tail_is_bounded_and_original_is_unchanged(self):
        payload,helper,_=self.hook_export_helper()
        data=os.urandom(3*1024*1024+17)
        source=helper.PRIVATE/'client.stderr.log';source.write_bytes(data)
        wire=self.stderr_export(helper)
        files=self.private_decoder(payload).decode_private(wire,self.root/'private-large-decoded')
        self.assertEqual(files['private/formal-client-stderr.tail.log'],data[-65536:])
        metadata=json.loads(files['private/formal-client-stderr.json'])
        self.assertEqual(metadata['original_size_bytes'],len(data))
        self.assertEqual(metadata['tail_offset_bytes'],len(data)-65536)
        self.assertEqual(metadata['retained_bytes'],65536)
        self.assertTrue(metadata['truncated'])
        self.assertEqual(source.read_bytes(),data)

    def test_formal_stderr_missing_and_empty_are_distinguishable(self):
        _,helper,_=self.hook_export_helper()
        for present in (False,True):
            if present:(helper.PRIVATE/'client.stderr.log').write_bytes(b'')
            with self.subTest(present=present):
                files=self.private_frame_files(self.stderr_export(helper))
                metadata=json.loads(files['private/formal-client-stderr.json'])
                self.assertEqual(metadata['status'],'captured' if present else 'missing')
                self.assertEqual(metadata['original_size_bytes'],0 if present else None)
                self.assertEqual(metadata['retained_bytes'],0)
                self.assertFalse(metadata['truncated'])
                self.assertEqual(files['private/formal-client-stderr.tail.log'],b'')

    def test_formal_stderr_read_error_keeps_private_metadata_and_main_handoff_usable(self):
        _,helper,_=self.hook_export_helper()
        source=helper.PRIVATE/'client.stderr.log';source.write_bytes(b'UNCHANGED')
        original_open=Path.open
        def unreadable(path,*args,**kwargs):
            if path==source:raise PermissionError('synthetic diagnostic read failure')
            return original_open(path,*args,**kwargs)
        with patch.object(Path,'open',unreadable):
            wire=self.stderr_export(helper)
        metadata=json.loads(self.private_frame_files(wire)['private/formal-client-stderr.json'])
        self.assertEqual(metadata['status'],'unavailable')
        self.assertEqual(metadata['error_type'],'PermissionError')
        self.assertEqual(source.read_bytes(),b'UNCHANGED')
        files,_=formal_archive.read_files(wire+self.formal_frame())
        self.assertEqual(files['work/model.py'],b'PUBLIC_OWN_MODEL')

    def test_failed_work_export_retains_private_paths_but_withholds_archive(self):
        helper=self.guest_helper();private=self.root/'control';private.mkdir()
        summary=self.root/'summary.json';summary.write_text('{"guest_agent_cleanup_confirmed":true,"auth_absent_after_stop":true}')
        (self.root/'work/auth.json').write_text('PRIVATE_FILE_CONTENT_NOT_METADATA')
        config={'client':'cursor','formal':{},'home':str(self.root/'home'),'cwd':str(self.root/'work'),
            'work':str(self.root/'work'),'events':str(self.root/'events.jsonl')}
        def paths(value):
            return summary if value=='/run/cursor-private/summary.json' else Path(value)
        with patch.object(helper,'require_guest'),patch.object(helper,'settings',return_value=config),\
                patch.object(helper,'CONTROL',private),patch.object(helper,'Path',paths),\
                patch.dict(sys.modules,{'formal_state':formal_state}),\
                patch.object(formal_state,'capture_session',return_value={}),redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(ValueError,'Formal workspace contains unsupported ordinary outputs'):
                helper.capture()
        report=json.loads((private/'work-export-issues.json').read_text())
        self.assertEqual(report['issues'],[{'path':'auth.json','reason':'unsupported_ordinary_file'}])
        self.assertEqual(report['issue_count'],1);self.assertEqual(report['omitted_issue_count'],0)
        self.assertFalse(report['contents_included']);self.assertFalse(report['work_export_complete'])
        self.assertNotIn('PRIVATE_FILE_CONTENT_NOT_METADATA',output.getvalue())
        self.assertNotIn('FORMAL_PRIVATE_BASE64_BEGIN',output.getvalue())
        self.assertEqual((private/'work-export-issues.json').stat().st_mode&0o777,0o600)

    def test_review_rebind_uses_final_copy_and_preserves_source_bytes_and_sha(self):
        review=self.root/'reference/review'
        for name in ('design','prepared','template'):(review/name).mkdir(parents=True)
        source=review/'design/body.step';source.write_bytes(b'ORIGINAL_PUBLIC_STEP_BYTES')
        source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
        original_doc={'bodies':[{'source_file':str(source),'source_sha256':source_sha,'source_stat':[1,2,3]}],
                      'physical_pass':False,'certificate':'UNCHANGED'}
        document=review/'prepared/geometry.json';original=json.dumps(original_doc).encode();document.write_bytes(original)
        for name in ('design','template'):(review/name/'untouched.json').write_bytes(original)
        (self.root/'reference/unrelated.json').write_bytes(original)
        with patch.dict(sys.modules,{'formal_relocation':formal_relocation}):
            receipt=self.guest_helper().rebind_review(self.root/'reference',self.root/'private')
        result=json.loads(document.read_bytes());info=source.stat()
        expected={**original_doc,'bodies':[{**original_doc['bodies'][0],'source_stat':[info.st_size,info.st_mtime_ns,info.st_ino]}]}
        self.assertEqual(result,expected)
        self.assertEqual(source.read_bytes(),b'ORIGINAL_PUBLIC_STEP_BYTES')
        for name in ('design','template'):self.assertEqual((review/name/'untouched.json').read_bytes(),original)
        self.assertEqual((self.root/'reference/unrelated.json').read_bytes(),original)
        evidence=self.root/'private/review-source-identity'
        self.assertFalse((evidence/'originals').exists())
        self.assertEqual(receipt['documents'][0]['original_sha256'],hashlib.sha256(original).hexdigest())
        self.assertEqual(receipt['original_documents']['source'],'trusted_host_reference_snapshot')
        self.assertTrue(receipt['passed']);self.assertEqual(len(receipt['records']),1)
        self.assertEqual(receipt['records'][0]['source_sha256'],source_sha)
        self.assertEqual((evidence/'manifest.json').stat().st_mode&0o777,0o600)
        self.assertEqual((self.root/'private').stat().st_mode&0o777,0o700)

    def test_review_missing_changed_or_undeclared_source_withholds_all_prepared_writes(self):
        for mode in ('missing','changed','outside'):
            with self.subTest(mode=mode):
                reference=self.root/mode/'reference';review=reference/'review'
                for name in ('design','prepared','template'):(review/name).mkdir(parents=True)
                source=review/'design/body.step';source.write_bytes(b'ORIGINAL')
                good={'source_file':str(source),'source_sha256':hashlib.sha256(b'ORIGINAL').hexdigest(),'source_stat':[1,2,3]}
                invalid=dict(good)
                if mode=='missing':invalid['source_file']=str(review/'design/missing.step')
                elif mode=='changed':invalid['source_sha256']=hashlib.sha256(b'DIFFERENT').hexdigest()
                else:
                    outside=self.root/'undeclared.step';outside.write_bytes(b'ORIGINAL');invalid['source_file']=str(outside)
                original=json.dumps(good).encode();(review/'prepared/a.json').write_bytes(original)
                (review/'prepared/b.json').write_text(json.dumps(invalid))
                private=self.root/mode/'private'
                with patch.dict(sys.modules,{'formal_relocation':formal_relocation}),self.assertRaises((ValueError,FileNotFoundError)):
                    self.guest_helper().rebind_review(reference,private)
                self.assertEqual((review/'prepared/a.json').read_bytes(),original)
                receipt=json.loads((private/'review-source-identity/manifest.json').read_text())
                self.assertFalse(receipt['passed'])

    def capture_workspace(self,work):
        helper=self.guest_helper();control=self.root/'capture-control';control.mkdir(exist_ok=True)
        private=self.root/'cursor-private';private.mkdir(exist_ok=True)
        (private/'summary.json').write_text('{"guest_agent_cleanup_confirmed":true,"auth_absent_after_stop":true}')
        for name in ('ordinary-preflight.json','clock.json'):(private/name).write_text('{}')
        (private/'events.jsonl').write_text('')
        config={'client':'cursor','work':str(work),'events':str(private/'events.jsonl'),
            'formal':{'response_file':str(private/'absent-response.json')},'home':'unused-fixture-home','cwd':str(work)}
        def mapped_path(*parts):
            path=Path(*parts)
            if path==Path('/run/cursor-private') or Path('/run/cursor-private') in path.parents:
                return private/path.relative_to('/run/cursor-private')
            if path==Path('/formal-private/review-source-identity'):return self.root/'absent-identity'
            return path
        captured=io.StringIO()
        with patch.dict(sys.modules,{'formal_state':formal_state}),patch.object(formal_state,'capture_session',return_value={'session.json':b'{}'}),\
                patch.object(helper,'Path',side_effect=mapped_path),patch.object(helper,'require_guest'),\
                patch.object(helper,'settings',return_value=config),patch.object(helper,'CONTROL',control),redirect_stdout(captured):
            helper.capture()
        return formal_archive.read_files(captured.getvalue())

    def test_actual_guest_capture_excludes_all_declared_controls_and_keeps_ordinary_files(self):
        work=self.root/'work'
        for name in ('.git','.cursor','.claude','.codex','.agents'):
            (work/name).mkdir();(work/name/'private-control.txt').write_bytes(b'SYNTHETIC_CONTROL_NOT_AN_OUTPUT')
        (work/'.mcp.json').write_text('{"control":true}')
        (work/'.cursorignore').write_text('OWNED_NATIVE_IGNORE')
        (work/'.bashrc').write_text('')
        (work/'result.bin').write_bytes(b'ORDINARY_PUBLIC_OUTPUT')
        draft=work/'.cadharness-draft'
        (draft/'custom-output').mkdir(parents=True)
        (draft/'custom-output/check.json').write_bytes(b'PUBLIC_DRAFT_EVIDENCE')
        local_project=draft/'.runtime_runs/projects/own';local_project.mkdir(parents=True)
        (local_project/'construction_budget.json').write_bytes(b'LOCAL_BUDGET_TO_REFRESH')
        files,metadata=self.capture_workspace(work)
        self.assertEqual(sorted(name for name in files if name.startswith('work/')),['work/.cadharness-draft/custom-output/check.json','work/model.py','work/result.bin'])
        self.assertEqual(files['work/result.bin'],b'ORDINARY_PUBLIC_OUTPUT')
        self.assertEqual(set(metadata['excluded_native_controls']),{'.git','.cursor','.claude','.codex','.agents','.mcp.json','.cursorignore','.bashrc'})
        self.assertEqual(files['work/.cadharness-draft/custom-output/check.json'],b'PUBLIC_DRAFT_EVIDENCE')
        self.assertEqual(metadata['harness_draft_retention'],'ordinary local draft outputs and history retained; local controls recreated')
        self.assertTrue(metadata['work_export_complete'])

    def test_actual_guest_capture_preserves_ordinary_hidden_output_directory(self):
        (self.root/'work/.ordinary-hidden').mkdir()
        (self.root/'work/.ordinary-hidden/result.txt').write_text('PUBLIC_OWN_RESULT')
        files,metadata=self.capture_workspace(self.root/'work')
        self.assertEqual(files['work/.ordinary-hidden/result.txt'],b'PUBLIC_OWN_RESULT')
        self.assertTrue(metadata['work_export_complete'])

    def test_empty_work_seed_is_explicit_and_survives_root_transition(self):
        (self.root/'work/model.py').unlink()
        for client in ('codex','cursor'):
            payload=self.prepare(client)
            private=payload/'inputs/formal-private' if client=='codex' else payload/'formal-private'
            self.assertEqual(json.loads((private/'work-seed-manifest.json').read_text()),{'schema_version':1,'files':[]})
            self.assertIn('for directory in formal-private bin ',(payload/'guest-init').read_text())

    def test_formal_cursor_file_grants_and_readonly_response_controls_match_native_cwd(self):
        for readonly in (False,True):
            payload=self.prepare('cursor',readonly)
            config=json.loads((payload/'data/reference/formal-turn.json').read_text())
            policy=config['formal_cursor_policy'];cwd='/response-work' if readonly else '/home/agent/work'
            self.assertEqual(policy['work'],cwd);self.assertEqual(policy['write_roots'],[cwd])
            self.assertIn('Read(/reference/**)',policy['permissions']['allow'])
            self.assertIn('Write('+cwd+'/**)',policy['permissions']['allow'])
            self.assertIn('Read(/home/agent/client-state/**)',policy['permissions']['deny'])
            if readonly:
                self.assertIn('/home/agent/work',policy['read_roots'])
                self.assertNotIn('Write(/home/agent/work/**)',policy['permissions']['allow'])
            init=(payload/'guest-init').read_text();ordinary=_preflight_init(init)
            subprocess.run(['/bin/sh','-n'],input=ordinary,text=True,check=True,timeout=5)
            self.assertLess(init.index('seal '+cwd+'/.cursorignore'),init.index('as_agent /component.sh >'))
            self.assertIn("formal=json.loads(Path('/reference/case.json').read_text())",(payload/'guest_preflight.py').read_text())
            preflight_tree=ast.parse((payload/'guest_preflight.py').read_text())
            work_assignment=next(node for node in preflight_tree.body if isinstance(node,ast.Assign)
                and any(isinstance(target,ast.Name) and target.id=='WORK' for target in node.targets))
            self.assertEqual(ast.literal_eval(work_assignment.value.args[0]),cwd)
            self.assertIn('permissions_declared_folders',(payload/'component.cjs').read_text())
            self.assertNotIn('IMMUTABLE_ENTERPRISE_TOOL_DENY',(payload/'guard.cjs').read_text())
            loader=importlib.util.spec_from_file_location('formal_cursor_workspace_fixture',payload/'guest_workspace.py')
            module=importlib.util.module_from_spec(loader);loader.loader.exec_module(module)
            folder=self.root/('native-work-'+str(readonly));folder.mkdir()
            (folder/'.cursor').mkdir();(folder/'.git').mkdir()
            from ..benchmark_sandbox.formal_cursor_policy import CONTROL_NAMES
            (folder/'.cursorignore').write_text('\n'.join(CONTROL_NAMES)+'\n')
            (folder/'.bashrc').write_bytes(b'')
            (folder/'input.txt').write_bytes(b'SYNTHETIC_OWN')
            result=module.clear_preflight_workspace(folder,'cursor')
            self.assertTrue(result['ordinary_workspace_empty'])
            self.assertEqual(result['retained_native_control_files'],['.bashrc','.cursorignore'])

    def test_preserved_invalid_user_python_is_input_data_for_both_guest_backends(self):
        invalid=b'def incomplete(\n'
        history=self.root/'reference/review/design/failed_attempts';history.mkdir(parents=True)
        (history/'task_template_01.py').write_bytes(invalid)
        (self.root/'work/failed_draft.py').write_bytes(invalid)
        (self.root/'input/failed_example.py').write_bytes(invalid)
        for client in ('codex','cursor'):
            payload=self.prepare(client)
            prefix=payload/'inputs' if client=='codex' else payload/'data'
            private=payload/'inputs/formal-private' if client=='codex' else payload/'formal-private'
            self.assertEqual((prefix/'reference/review/design/failed_attempts/task_template_01.py').read_bytes(),invalid)
            self.assertEqual((prefix/'task/failed_example.py').read_bytes(),invalid)
            self.assertEqual((private/'work-seed/failed_draft.py').read_bytes(),invalid)
            for path in hpc_prepare.compiled_controller_sources(payload,client,formal=True):
                compile(path.read_text(),str(path),'exec')

    def test_invalid_trusted_controller_or_formal_helper_still_blocks_preparation(self):
        real_loader=hpc_prepare.load_file_module
        for client in ('codex','cursor'):
            def load(path,name):
                module=real_loader(path,name);original=module.prepare_bundle
                def corrupt(*args,**kwargs):
                    result=original(*args,**kwargs);payload=Path(args[1])
                    target=payload/'remote_payload.py' if client=='codex' else payload/'data/reference/formal_guest.py'
                    target.write_text('def invalid_controller(\n')
                    return result
                module.prepare_bundle=corrupt
                return module
            with self.subTest(client=client),patch.object(hpc_prepare,'load_file_module',side_effect=load),self.assertRaises(SyntaxError):
                self.prepare(client)

    def test_formal_chrono_attachment_preserves_fixed_readonly_prefix(self):
        for client in ('codex','cursor'):
            payload=self.prepare(client,chrono=True)
            reference=payload/'inputs/reference' if client=='codex' else payload/'data/reference'
            config=json.loads((reference/'formal-turn.json').read_text())
            self.assertEqual(config['chrono']['guest_root'],'/user/cad-physics-e06/mamba/envs/sr-chrono-py312')
            self.assertIn('PYTHONPATH=/reference/sdk:/reference',(reference/'formal_guest.py').read_text())
            source=(payload/('remote_payload.py' if client=='codex' else 'outer_entry.py')).read_text()
            self.assertIn('chrono.squashfs,if=none,id=chrono,format=raw,readonly=on',source)
            subprocess.run(['/bin/sh','-n',str(payload/'guest-init')],check=True,timeout=5)
            for path in payload.rglob('*.py'):ast.parse(path.read_text())

    def archive(self,files):
        raw=io.BytesIO()
        with tarfile.open(fileobj=raw,mode='w') as archive:
            for name,data in files.items():
                member=tarfile.TarInfo(name);member.size=len(data);archive.addfile(member,io.BytesIO(data))
        return 'FORMAL_PRIVATE_BASE64_BEGIN\n'+base64.b64encode(gzip.compress(raw.getvalue())).decode()+'\nFORMAL_PRIVATE_BASE64_END'

    def test_formal_archive_keeps_non_cad_suffix_and_exact_inventory(self):
        files={'work/native-result.bin':b'PUBLIC_BINARY','events.jsonl':b'',
            'session/session.json':b'{"client":"codex"}',
            'handoff.json':json.dumps({'work_export_complete':True,'work_files':['native-result.bin']}).encode()}
        metadata=decode_handoff(self.archive(files),self.root/'handoff',[])
        self.assertTrue(metadata['work_export_complete'])
        self.assertEqual((self.root/'handoff/work/native-result.bin').read_bytes(),b'PUBLIC_BINARY')

    def test_formal_archive_withholds_known_account_value_and_missing_inventory(self):
        files={'work/result.txt':b'SYNTHETIC_SECRET','events.jsonl':b'',
               'handoff.json':json.dumps({'work_export_complete':True,'work_files':['result.txt']}).encode()}
        with self.assertRaises(ValueError):decode_handoff(self.archive(files),self.root/'secret',[b'SYNTHETIC_SECRET'])
        self.assertFalse((self.root/'secret').exists())
        files['handoff.json']=b'{"work_export_complete":true,"work_files":[]}'
        with self.assertRaises(ValueError):decode_handoff(self.archive(files),self.root/'incomplete',[])

    def test_fixed_stop_fifo_has_no_command_payload(self):
        path=self.root/'formal-stop.in'
        self.assertFalse(send_stop(self.root))
        os.mkfifo(path,0o600)
        self.assertFalse(send_stop(self.root))
        keeper=os.open(path,os.O_RDWR|os.O_NONBLOCK)
        try:
            self.assertTrue(send_stop(self.root))
            self.assertEqual(os.read(keeper,64),b'STOP\n')
        finally:os.close(keeper)

    def test_native_event_and_adjacent_complete_progress_preserve_the_original_value(self):
        native={'client':'cursor','event':{'type':'tool_call','subtype':'completed','result':'x'*22300}}
        progress={'kind':'tool_call:completed','sequence':16,'guest_monotonic':86.131663379,
            'guest_boot_id':'d0d3e7ab-a145-4000-8000-000000000001'}
        payload=json.dumps(native).encode()
        line=b'FORMAL_NATIVE_EVENT='+payload+b'HPC_PAIR_EVENT='+json.dumps(progress,separators=(',',':')).encode()+b'\r\n'
        row=decode_native_line(line,'cursor')
        self.assertEqual(row,native)
        self.assertEqual(json.dumps(row).encode(),payload)
        self.assertEqual(decode_native_line(b'FORMAL_NATIVE_EVENT='+payload+b'\n','cursor'),native)
        with self.assertRaisesRegex(RuntimeError,'Known account value'):
            formal_state.relay_original_event({'formal_turn':True},row,b'{"token":"xxxxxxxxxxxxxxxx"}',lambda *args,**kwargs:self.fail('Private event released'))

    def test_native_event_decoder_rejects_other_corruption_and_wrong_client(self):
        native={'client':'cursor','event':{'type':'result','result':'PUBLIC'}}
        prefix=b'FORMAL_NATIVE_EVENT='+json.dumps(native).encode()
        progress={'kind':'tool_call:completed','sequence':16,'guest_monotonic':86.131663379,
            'guest_boot_id':'d0d3e7ab-a145-4000-8000-000000000001'}
        suffix=b'HPC_PAIR_EVENT='+json.dumps(progress).encode()
        for line,client in ((prefix[:-1],'cursor'),(prefix+b'UNKNOWN=data','cursor'),
            (prefix+suffix[:-1],'cursor'),(prefix+b'{}','cursor'),(prefix,'codex'),
            (prefix[:30]+suffix+prefix[30:],'cursor'),
            (prefix+b'HPC_PAIR_EVENT='+json.dumps({**progress,'kind':'turn.completed'}).encode(),'cursor')):
            with self.subTest(line=line[:50],client=client),self.assertRaises((ValueError,TypeError)):
                decode_native_line(line,client)

    def test_native_producer_writes_payload_and_newline_together(self):
        helper=self.guest_helper();log=self.root/'native-log.jsonl';log.write_text('{"type":"assistant","message":"PUBLIC"}\n')
        stop=self.root/'event-stop';stop.touch();writes=[]
        class Sink:
            def write(self,value):writes.append(value)
            def flush(self):pass
        with patch.object(helper,'require_guest'),patch.object(helper.sys,'stdout',Sink()):
            helper.emit_events('cursor',log,stop)
        self.assertEqual(len(writes),1)
        self.assertTrue(writes[0].startswith('FORMAL_NATIVE_EVENT=') and writes[0].endswith('\n'))
        self.assertEqual(decode_native_line(writes[0].encode(),'cursor')['event'],{'type':'assistant','message':'PUBLIC'})

    def test_incompressible_export_above_old_two_mib_limit_is_complete(self):
        payload=os.urandom(3*1024*1024)
        files={'work/model.step':payload,'events.jsonl':b'',
            'handoff.json':json.dumps({'work_export_complete':True,'work_files':['model.step']}).encode()}
        stdout=self.archive(files)
        metadata=decode_handoff(stdout,self.root/'large',[])
        self.assertGreater(metadata['gzip_bytes'],2*1024*1024)
        self.assertEqual((self.root/'large/work/model.step').read_bytes(),payload)
        self.assertTrue(metadata['work_export_complete'])
        self.assertEqual(formal_limits.CAPTURE_BYTES,896*1024*1024)
        self.assertLess(((formal_limits.GZIP_BYTES+2)//3)*4+2*formal_limits.EVENT_BYTES,formal_limits.CAPTURE_BYTES)

    def test_oversized_declared_content_and_malformed_archive_fail_before_writes(self):
        member=tarfile.TarInfo('work/oversize.step');member.size=formal_limits.CONTENT_BYTES+1
        raw=member.tobuf()+b'\0'*1024
        stdout='FORMAL_PRIVATE_BASE64_BEGIN\n'+base64.b64encode(gzip.compress(raw)).decode()+'\nFORMAL_PRIVATE_BASE64_END'
        with self.assertRaises(ValueError):decode_handoff(stdout,self.root/'oversized',[])
        self.assertFalse((self.root/'oversized').exists())
        ordinary=self.archive({'handoff.json':b'{"work_export_complete":true,"work_files":[]}'})
        with patch.object(formal_archive,'GZIP_BYTES',8),self.assertRaises(ValueError):
            decode_handoff(ordinary,self.root/'gzip-over',[])
        with self.assertRaises((ValueError,KeyError)):
            decode_handoff(self.archive({'work/result.txt':b'PUBLIC'}),self.root/'missing-manifest',[])

    def test_complete_formal_archive_cannot_override_original_client_failure(self):
        summary={name:True for name in ('owned_child_session_confirmed','owned_client_reaped','prompt_eof_released',
            'auth_removed_before_eof','stdin_prefix_consumed','sole_file_open_and_close_observed',
            'auth_absent_after_stop','guest_agent_cleanup_confirmed')}
        summary.update(auth_removed_monotonic=1,prompt_eof_monotonic=2,
            status='client_finished_pending_evidence_review',client_returncode=7)
        files={'work/result.bin':b'PUBLIC_BINARY','events.jsonl':b'{"type":"result","subtype":"success","is_error":false}\n',
            'lifecycle/summary.json':json.dumps(summary).encode(),
            'lifecycle/ordinary-preflight.json':b'{"passed":true,"hook_loaded":true,"effective_native_workspace_network_deny_preflight":true}',
            'lifecycle/clock.json':b'{}','handoff.json':b'{"work_export_complete":true,"work_files":["result.bin"]}'}
        decoded=formal_archive.cursor_lifecycle_files(self.archive(files),self.root/'lifecycle')
        verdict=inspect_phase(decoded,{'pair':{'phase':'task'}})
        self.assertTrue(verdict['ordering_and_cleanup_passed'])
        self.assertFalse(verdict['guest_candidate_passed'])
        self.assertIn('artifacts/result.bin',decoded)


if __name__=='__main__':unittest.main()
