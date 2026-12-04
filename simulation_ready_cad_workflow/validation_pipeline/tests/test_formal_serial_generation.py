"""Formal host adapters use private serial spools without changing guest IO."""
import ast
import base64
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, call, patch

from ..benchmark_sandbox import formal_guest_transport as transport
from ..benchmark_sandbox import formal_limits, formal_transport, serial_capture
from ..benchmark_sandbox.remote.cpu import cursor_guest
from ..benchmark_sandbox.remote.hpc import prepare, runner
from .test_benchmark_sandbox_cpu_cursor_guest import profile as cpu_profile


@unittest.skipUnless(sys.platform.startswith('linux'), 'The generated outer adapters run on Linux')
class FormalSerialGenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def bundle(self, name, client='cursor', *, formal=True):
        root = self.root / name
        root.mkdir()
        for folder in ('input', 'reference', 'work'):
            (root / folder).mkdir()
        (root / 'prompt.txt').write_text('Use this synthetic task.')
        (root / 'work/model.py').write_text('OWN_FIXTURE = True\n')
        (root / 'reference/formal-response-schema.json').write_text('{"type":"object"}')
        task = {'schema_version': 1, 'client': client, 'prompt_file': 'prompt.txt',
            'input_directory': 'input', 'reference_directory': 'reference',
            'newremote_run_root': '/owned-runs/' + name, 'model': 'original-model',
            'timeout_seconds': None if formal else 17}
        spec = root / 'task.json'
        spec.write_text(json.dumps(task))
        turn = {'work_source': str(root / 'work'), 'readonly': False,
            'reasoning_effort': 'high', 'session_id': None, 'session_state_source': None, 'images': []}
        output = root / 'bundle'
        prepare.prepare_hpc(spec, output, formal_turn=turn if formal else None)
        return output / 'payload'

    def test_formal_hpc_clients_stage_host_helper_and_keep_both_serial_channels(self):
        for client in ('codex', 'cursor'):
            with self.subTest(client=client):
                payload = self.bundle(client, client)
                host_helper = payload / ('inputs/serial_capture.py' if client == 'codex' else 'serial_capture.py')
                self.assertEqual(host_helper.read_bytes(), Path(serial_capture.__file__).read_bytes())
                self.assertIn(host_helper, prepare.compiled_controller_sources(payload, client, formal=True))
                reference = payload / ('inputs/reference' if client == 'codex' else 'data/reference')
                self.assertFalse(list(reference.rglob('serial_capture.py')))
                source = (payload / ('remote_payload.py' if client == 'codex' else 'outer_entry.py')).read_text()
                candidates = [source]
                candidates += [node.value for node in ast.walk(ast.parse(source))
                               if isinstance(node, ast.Constant) and isinstance(node.value, str)
                               and 'run_spooled(command' in node.value]
                calls = []
                for candidate in candidates:
                    try:
                        tree = ast.parse(candidate)
                    except SyntaxError:
                        continue
                    calls.extend(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                                 and isinstance(node.func, ast.Name) and node.func.id == 'run_spooled')
                self.assertEqual(len(calls), 1)
                invoked = calls[0]
                self.assertEqual(invoked.args[0].id, 'command')
                self.assertEqual(ast.literal_eval(invoked.args[1].args[0]), '/work/formal-serial.log')
                keywords = {item.arg: item.value for item in invoked.keywords}
                self.assertEqual(ast.literal_eval(keywords['capture_limit_bytes']), formal_limits.CAPTURE_BYTES)
                self.assertEqual(ast.unparse(keywords['env']), 'os.environ')
                self.assertIn("'-serial'", source)
                self.assertIn("'stdio'", source)
                self.assertIn('isa-serial,chardev=formalstop,index=1', source)
                staging = source if client == 'codex' else (payload / 'stage_public.py').read_text()
                self.assertIn("fixture/'serial_capture.py'", staging)
                if client == 'codex':
                    self.assertIn("Path(PAIR_BUNDLE)/'inputs/serial_capture.py'", staging)
                else:
                    self.assertIn("bundle/'serial_capture.py'", staging)

    def test_standalone_hpc_smoke_keeps_the_original_exec_path(self):
        for client in ('codex', 'cursor'):
            with self.subTest(client=client):
                payload = self.bundle('smoke-' + client, client, formal=False)
                self.assertFalse((payload / 'serial_capture.py').exists())
                self.assertFalse((payload / 'inputs/serial_capture.py').exists())
                source = (payload / ('remote_payload.py' if client == 'codex' else 'outer_entry.py')).read_text()
                self.assertNotIn('run_spooled', source)
                self.assertIn('os.execve(', source)
                self.assertNotIn('isa-serial,chardev=formalstop,index=1', source)

    def stage_cpu(self, name, *, formal=True, preflight=False):
        payload = self.bundle(name, formal=formal)
        base = self.root / (name + '-runtime')
        for folder in ('qemu', 'images', 'support'):
            (base / folder).mkdir(parents=True)
        profile = cpu_profile()
        profile.update(runtime_base=str(base), runtime_read_paths=[str(base / 'qemu')])
        destination = self.root / (name + '-execution')
        destination.mkdir()
        plan = json.loads((payload / 'launch-plan.json').read_text())
        with patch.object(cursor_guest, '_public_manifest', return_value=(base, {'support': {}, 'drivers': {}, 'files': []})), \
                patch.object(cursor_guest.shutil, 'which', return_value='/usr/bin/true'):
            fixture, archive, _ = cursor_guest._stage(destination, payload, profile, plan, preflight=preflight)
        return fixture, archive, json.loads((fixture / 'config.json').read_text())

    def test_formal_cpu_stage_copies_only_host_helper_and_explicit_capture_bound(self):
        for preflight in (False, True):
            with self.subTest(preflight=preflight):
                fixture, archive, config = self.stage_cpu('formal-cpu-' + str(preflight), preflight=preflight)
                self.assertEqual((fixture / 'serial_capture.py').read_bytes(), Path(serial_capture.__file__).read_bytes())
                self.assertEqual(config['formal_capture_limit_bytes'], formal_limits.CAPTURE_BYTES)
                self.assertNotIn('/reference/serial_capture.py', config['extras'])
                self.assertFalse(any(Path(value).name == 'serial_capture.py' for value in config['extras'].values()))
                if preflight:
                    self.assertNotIn('formal_stop_pipe', config)
                else:
                    self.assertEqual(config['formal_stop_pipe'], str(archive.parent / 'formal-stop'))

    def test_standalone_cpu_stage_has_no_formal_capture_configuration(self):
        fixture, _, config = self.stage_cpu('smoke-cpu', formal=False, preflight=True)
        self.assertFalse((fixture / 'serial_capture.py').exists())
        self.assertNotIn('formal_capture_limit_bytes', config)
        self.assertNotIn('formal_stop_pipe', config)

    def outer(self):
        source = cursor_guest.HELPERS / 'outer.py'
        builder = types.ModuleType('build_initramfs')
        builder.build_initramfs = Mock()
        spec = importlib.util.spec_from_file_location('cpu_outer_serial_fixture', source)
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', list(sys.path)), patch.dict(sys.modules, {'build_initramfs': builder}):
            spec.loader.exec_module(module)
        return module, builder.build_initramfs

    def test_cpu_outer_passes_original_qemu_io_and_stop_channel_to_spool(self):
        outer, build = self.outer()
        root = self.root / 'outer-formal'
        root.mkdir()
        archive = root / 'account.cpio.gz'
        config = {'extras': {}, 'archive': str(archive), 'runtime_base': str(root / 'runtime'),
            'preflight_only': False, 'socat': sys.executable, 'formal_stop_pipe': str(root / 'formal-stop'),
            'formal_capture_limit_bytes': formal_limits.CAPTURE_BYTES}
        path = root / 'config.json'
        path.write_text(json.dumps(config))
        account = b'{"synthetic":true}'
        fake_stdin = types.SimpleNamespace(buffer=io.BytesIO(account))
        capture = Mock(return_value=37)
        with patch.object(sys, 'argv', ['outer.py', str(path)]), patch.object(sys, 'stdin', fake_stdin), \
                patch.dict(sys.modules, {'serial_capture': types.SimpleNamespace(run_spooled=capture)}), \
                patch.dict(os.environ, {'HTTPS_PROXY': 'http://127.0.0.1:3128'}), \
                patch.object(outer.os, 'chdir'), patch.object(outer.os, 'mkfifo') as fifo, \
                patch.object(outer.os, 'umask'), patch.object(outer.os, 'execve') as execute:
            self.assertEqual(outer.main(), 37)
        execute.assert_not_called()
        self.assertEqual(build.call_args.args[2]['/runtime-login/auth.json'], account)
        command, spool = capture.call_args.args
        self.assertEqual(spool, root / 'formal-serial.log')
        self.assertEqual(command[command.index('-serial') + 1], 'stdio')
        self.assertIn('isa-serial,chardev=formalstop,index=1', command)
        self.assertIn('pipe,id=formalstop,path=formal-stop', command)
        self.assertEqual(capture.call_args.kwargs['capture_limit_bytes'], formal_limits.CAPTURE_BYTES)
        self.assertIs(capture.call_args.kwargs['env'], os.environ)
        self.assertEqual(fifo.call_args_list, [call('formal-stop.in', 0o600), call('formal-stop.out', 0o600)])

    def test_cpu_smoke_outer_does_not_use_formal_spool(self):
        outer, _ = self.outer()
        root = self.root / 'outer-smoke'
        root.mkdir()
        config = {'extras': {}, 'archive': str(root / 'public.cpio.gz'),
                  'runtime_base': str(root / 'runtime'), 'preflight_only': True}
        path = root / 'config.json'
        path.write_text(json.dumps(config))
        capture = Mock()
        with patch.object(sys, 'argv', ['outer.py', str(path)]), \
                patch.dict(sys.modules, {'serial_capture': types.SimpleNamespace(run_spooled=capture)}), \
                patch.object(outer.os, 'umask'), patch.object(outer.os, 'execve') as execute:
            outer.main()
        capture.assert_not_called()
        execute.assert_called_once()
        command = execute.call_args.args[1]
        self.assertEqual(command[command.index('-serial') + 1], 'stdio')
        self.assertIn('none', command)
        self.assertNotIn('isa-serial,chardev=formalstop,index=1', command)

    def frame(self):
        files = {'work/own.txt': b'OWN_PUBLIC_RESULT',
            'handoff.json': b'{"work_export_complete":true,"work_files":["own.txt"]}'}
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode='w') as archive:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        return 'FORMAL_PRIVATE_BASE64_BEGIN\n' + base64.b64encode(gzip.compress(raw.getvalue())).decode() + '\nFORMAL_PRIVATE_BASE64_END'

    def test_canonical_capture_is_retained_for_success_failure_and_unknown_cleanup(self):
        for label, cleanup, valid in (('complete', True, True), ('failed', True, False), ('pending', False, False)):
            with self.subTest(state=label):
                root = self.root / label
                root.mkdir()
                output = root / 'output'
                output.mkdir()
                reference = root / 'reference'
                reference.mkdir()
                (root / 'prompt.txt').write_text('PUBLIC_FIXTURE')
                (root / 'schema.json').write_text('{"type":"object"}')
                account = root / 'synthetic-account.json'
                account.write_text('{"fixture":"synthetic-account-record"}')
                profile = {'backend': 'hpc_nsjail_guest', 'normal_account_source': str(account)}
                layout = {'root': str(root / 'runtime'), 'reference': '/reference'}
                request = {'client': 'cursor', 'reference_source': str(reference),
                    'response_schema_file': str(root / 'schema.json'), 'prompt_file': str(root / 'prompt.txt'),
                    'model': 'original-model', 'work_source': str(root)}
                canonical = self.frame() if valid else 'INCOMPLETE_ORIGINAL_SERIAL_FRAME'
                def prepare_bundle(_spec, bundle, **_kwargs):
                    payload = Path(bundle) / 'payload'
                    payload.mkdir(parents=True)
                    (payload / 'launch-plan.json').write_text('{"case":"fixture"}')
                def execute(*_args, **_kwargs):
                    runtime = Path(layout['root']) / 'fixture'
                    private = runtime / 'rootfs/work'
                    private.mkdir(parents=True)
                    (private / 'formal-serial.log').write_text(canonical)
                    (runtime / 'stdout.log').write_text(canonical)
                    return {'cleanup_confirmed': cleanup, 'passed': valid, 'status': 'completed'}
                with patch.object(formal_transport, 'describe_layout', return_value=layout), \
                        patch.object(transport, 'prepare_hpc', side_effect=prepare_bundle), \
                        patch.object(runner, 'run_prepared', side_effect=execute):
                    result = transport.run_guest_turn(request, profile, output, threading.Event(), lambda _row: None)
                evidence = result['receipt']['private_serial_capture']
                original = Path(evidence['path'])
                self.assertTrue(evidence['retained'])
                self.assertEqual(original.read_text(), canonical)
                self.assertEqual(evidence['bounded_bytes'], formal_limits.CAPTURE_BYTES + 1)
                retained = output / 'private-serial.stdout.log'
                if cleanup:
                    self.assertEqual(retained.read_text(), canonical)
                    self.assertEqual(stat.S_IMODE(retained.stat().st_mode), 0o600)
                    self.assertEqual(evidence['evidence_path'], str(retained))
                else:
                    self.assertFalse(retained.exists())
                    self.assertEqual(evidence['evidence_path'], str(original))
                self.assertEqual(result['receipt']['formal_handoff_released'], valid)
                if not valid:
                    self.assertFalse((output / 'guest-handoff/work/own.txt').exists())


if __name__ == '__main__':
    unittest.main()
