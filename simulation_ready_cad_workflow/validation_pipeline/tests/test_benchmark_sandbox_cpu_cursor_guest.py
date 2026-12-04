"""Offline contracts for the maintained CPU original-Cursor guest entry."""
import json
import ast
import types
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.cpu import cursor_guest as entry


def profile():
    return {'schema_version': 1, 'backend': 'cpu_srt_guest', 'allocation_id': '367519', 'node': 'cpu-c13',
        'uid': 33347, 'gid': 42320, 'runtime_base': '/public/runtime', 'adapter_code_root': '/public/code',
        'srt_node': '/public/node', 'srt_entrypoint': '/public/srt/dist/cli.js', 'tini': '/public/tini',
        'controller_path': ['/usr/bin', '/public/socat'], 'runtime_read_paths': ['/usr/bin', '/usr/lib'],
        'normal_account_source': '/private/cursor/auth.json'}


class CpuCursorGuestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def spec(self, name='one', model='auto', seconds=17):
        base = self.root / name
        base.mkdir()
        (base / 'input').mkdir()
        (base / 'ref').mkdir()
        (base / 'prompt.txt').write_text('Read /task/input.txt and write your result in /home/agent/work.')
        (base / 'input/input.txt').write_text('PUBLIC_INPUT')
        (base / 'ref/reference.txt').write_text('PUBLIC_REFERENCE')
        task = {'schema_version': 1, 'client': 'cursor', 'prompt_file': 'prompt.txt', 'input_directory': 'input',
                'reference_directory': 'ref', 'newremote_run_root': '/runs/' + name, 'model': model, 'timeout_seconds': seconds}
        (base / 'task.json').write_text(json.dumps(task))
        return base / 'task.json', base / 'bundle'

    def test_two_roots_models_and_budgets_reach_original_guest(self):
        for name, model, seconds in [('one', 'auto', 17), ('two', 'test-model-2', 41)]:
            spec, out = self.spec(name, model, seconds)
            record = entry.prepare_cpu_cursor(spec, out, runtime_profile=profile())
            plan = json.loads((out / 'payload/launch-plan.json').read_text())
            self.assertEqual(plan['newremote_run_root'], '/runs/' + name)
            self.assertEqual(plan['client']['model'], model)
            self.assertEqual(plan['limits']['model_seconds'], seconds)
            self.assertEqual(plan['limits']['outer_wall_seconds'], seconds + 540)
            self.assertEqual(plan['pair']['phase'], 'task')
            guardian = (out / 'payload/guest_guardian.py').read_text()
            tree = ast.parse(guardian)
            argv_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'client_argv')
            namespace = {}
            exec(compile(ast.Module(body=[argv_fn], type_ignores=[]), 'prepared-client-argv', 'exec'), namespace)
            self.assertEqual(namespace['client_argv'](plan)[-2:], ['--model', model])
            deadline = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign) and isinstance(node.value, ast.BinOp) and 'model_seconds' in ast.dump(node.value))
            self.assertEqual(eval(compile(ast.Expression(deadline), 'prepared-model-deadline', 'eval'), {'time': types.SimpleNamespace(monotonic=lambda:100), 'plan':plan}), 100+seconds)
            self.assertEqual(record['guest_paths']['workspace'], '/home/agent/work')
            self.assertFalse(record['runtime_started'])
            self.assertEqual((out / 'payload/data/task/input.txt').read_text(), 'PUBLIC_INPUT')
        self.assertNotEqual(json.loads((self.root/'one/bundle/package-manifest.json').read_text())['bundle_digest'],
                            json.loads((self.root/'two/bundle/package-manifest.json').read_text())['bundle_digest'])

    def test_current_sources_are_exclusive_and_task_unknown_fields_rejected(self):
        spec, out = self.spec()
        entry.prepare_cpu_cursor(spec, out)
        with self.assertRaises(FileExistsError):
            entry.prepare_cpu_cursor(spec, out)
        value = json.loads(spec.read_text()); value['shell_allow'] = '*'; spec.write_text(json.dumps(value))
        other = out.parent / 'other'
        with self.assertRaises(ValueError):
            entry.prepare_cpu_cursor(spec, other)
        self.assertFalse(other.exists())

    def test_configured_account_prompt_excluded_before_read_and_copy(self):
        spec, out = self.spec()
        account = spec.parent / 'prompt.txt'
        selected = profile(); selected['normal_account_source'] = str(account)
        original = Path.read_bytes
        seen = []
        def observe(path):
            seen.append(path.resolve())
            return original(path)
        with patch.object(entry, 'load_runtime_profile', return_value=selected), patch.object(Path, 'read_bytes', observe):
            with self.assertRaises(ValueError):
                entry.prepare_cpu_cursor(spec, out, runtime_profile=selected)
        self.assertNotIn(account.resolve(), seen)
        self.assertFalse(out.exists())

    def test_configured_account_tree_and_overbroad_runtime_rejected(self):
        spec, out = self.spec()
        selected = profile(); selected['normal_account_source'] = str(spec.parent/'input/normal.json')
        (spec.parent/'input/normal.json').write_text('{"synthetic":true}')
        with patch.object(entry, 'load_runtime_profile', return_value=selected):
            with self.assertRaises(ValueError):
                entry.prepare_cpu_cursor(spec, out, runtime_profile=selected)
        selected = profile(); selected['runtime_read_paths'].append('/private')
        with self.assertRaises(ValueError):
            entry.load_runtime_profile(selected)

    def test_runtime_schema_rejects_unspecified_switches(self):
        for field, value in [('disable_sandbox', True), ('network_allow', ['*'])]:
            selected = profile(); selected[field] = value
            with self.assertRaises(ValueError): entry.load_runtime_profile(selected)
        selected = profile(); selected['uid'] = 0
        with self.assertRaises(ValueError): entry.load_runtime_profile(selected)
        spec, out = self.spec()
        with self.assertRaises(ValueError):
            entry.prepare_cpu_cursor(spec, out, planned_runtime={'outer_backend':'cpu_srt_guest','runtime_descriptor':{'normal_account_source':'/private/a'}})

    def test_protected_runtime_target_alias_fails_before_creation(self):
        selected = profile()
        installed = self.root / 'installed'
        alias = self.root / 'runtime-alias'
        selected.update(runtime_base=str(installed), adapter_code_root=str(self.root/'adapter'),
                        srt_node=str(self.root/'node/bin/node'), tini=str(self.root/'tini/bin/tini'),
                        srt_entrypoint=str(self.root/'srt/dist/cli.js'), controller_path=[str(self.root/'controller')],
                        runtime_read_paths=[str(self.root/'runtime-read')])
        real_resolve = Path.resolve
        def resolve(path, *args, **kwargs):
            if path == alias or alias in path.parents:
                return installed / path.relative_to(alias)
            return real_resolve(path, *args, **kwargs)
        with patch.object(Path, 'resolve', resolve):
            with self.assertRaises(ValueError):
                entry._exclude_runtime_target(alias/'new-case', selected)
        self.assertFalse(installed.exists())
        self.assertFalse(alias.exists())
        entry._exclude_runtime_target(self.root/'fresh-case', selected)
        for name in ('adapter_code_root','srt_entrypoint','srt_node','tini'):
            selected2 = dict(selected)
            selected2[name] = str(self.root/'protected/item')
            with self.assertRaises(ValueError):
                entry._exclude_runtime_target(self.root/'protected', selected2)

    def test_preflight_removes_account_guardian_and_guest_network_only(self):
        spec, out = self.spec()
        entry.prepare_cpu_cursor(spec, out)
        original = (out/'payload/guest-init').read_text()
        prepared = entry._preflight_init(original)
        self.assertNotIn('/reference/guest_guardian.py >', prepared)
        self.assertIn('/reference/guest_preflight.py', prepared)
        self.assertIn('/reference/component.cjs', prepared)
        self.assertIn('mount -t proc proc /proc', prepared)
        self.assertIn('guardian_exit=0', prepared)
        self.assertIn('/reference/guest_workspace.py cursor', prepared)
        self.assertNotIn('ip addr add 10.0.2.15', prepared)
        self.assertIn('/reference/guest_guardian.py >', original)

    def test_unknown_outer_cleanup_cannot_pass(self):
        files={'private/ordinary-preflight.json':json.dumps({'passed':True,'effective_native_workspace_network_deny_preflight':True}).encode(),
            'private/summary.json':json.dumps({'guest_agent_cleanup_confirmed':True,'component_exit':0,'preflight_exit':0,'preflight_cleanup_exit':0,'final_cleanup_exit':0}).encode()}
        runtime={'status':'completed','returncode':0,'cleanup_confirmed':True}
        self.assertTrue(entry._preflight_passed(files,runtime)['passed'])
        for value in (False,None):
            self.assertFalse(entry._preflight_passed(files,{**runtime,'cleanup_confirmed':value})['passed'])

    def test_unknown_cleanup_retains_archive_and_blocks_export(self):
        spec, out = self.spec()
        selected = profile()
        entry.prepare_cpu_cursor(spec, out, runtime_profile=selected)
        verified = entry._verify_bundle(out, selected)
        verified[1]['task']['newremote_run_root'] = str(self.root / 'execution')
        files = {'private/ordinary-preflight.json': json.dumps({'passed': True, 'effective_native_workspace_network_deny_preflight': True}).encode(),
                 'private/summary.json': json.dumps({'guest_agent_cleanup_confirmed': True, 'component_exit': 0, 'preflight_exit': 0, 'preflight_cleanup_exit': 0, 'final_cleanup_exit': 0}).encode()}
        artifact = []
        def stage(root, *_args, **_kwargs):
            fixture = root / 'fixture'; fixture.mkdir()
            archive = root / 'synthetic.cpio.gz'; archive.write_bytes(b'SYNTHETIC_ONLY')
            artifact.append(archive)
            return fixture, archive, object()
        def fake_runtime(_policy, _command, directory, **kwargs):
            self.assertIsNone(kwargs['input_data'])
            self.assertEqual(kwargs['allowed_domains'], [])
            directory.mkdir(); (directory/'stdout.log').write_text('PUBLIC_ONLY'); (directory/'stderr.log').write_text('')
            return {'status': 'completed', 'returncode': 0, 'cleanup_confirmed': False}
        evidence = types.SimpleNamespace(decode_private=lambda *_: files)
        phase = types.SimpleNamespace(decode_artifacts=lambda *_: {})
        with patch.object(entry, '_verify_bundle', return_value=verified), patch.object(entry, '_require_host'), \
             patch.object(entry, '_stage', side_effect=stage), patch.object(entry, 'run_srt', side_effect=fake_runtime), \
             patch.object(entry, 'load_file_module', side_effect=[evidence, phase]), patch.object(entry, 'parent_proxy_environment', return_value={}):
            result = entry.run_prepared(out, selected, preflight_only=True)
        self.assertFalse(result['passed'])
        self.assertTrue(result['cleanup_confirmation_pending'])
        self.assertFalse(result['temporary_archive_removed'])
        self.assertTrue(artifact[0].exists())
        self.assertFalse((self.root/'execution/preflight/public').exists())

    def test_stage_mounts_are_explicit_readonly_with_one_own_write(self):
        spec, out = self.spec()
        entry.prepare_cpu_cursor(spec,out)
        base=self.root/'runtime'
        for name in ('qemu','images','support'): (base/name).mkdir(parents=True)
        runtime=profile(); runtime.update(runtime_base=str(base),runtime_read_paths=[str(base/'qemu'),str(base/'qemu')])
        runroot=self.root/'execution';runroot.mkdir()
        plan=json.loads((out/'payload/launch-plan.json').read_text())
        with patch.object(entry,'_public_manifest',return_value=(base,{'support':{},'drivers':{},'files':[]})), \
             patch.object(entry.shutil,'which',return_value='/usr/bin/socat'), \
             patch('subprocess.run'), patch.object(entry,'parse_policy',side_effect=lambda doc,*a,**kw:doc):
            _,_,policy=entry._stage(runroot,out/'payload',runtime,plan,preflight=True)
        grants=policy['mounts']
        self.assertEqual([x['target'] for x in grants if x['access']=='write'],[str(runroot/'private-work')])
        self.assertEqual(len(grants),len({x['target'] for x in grants}))
        self.assertTrue(all(x['source']==x['target'] for x in grants))
        self.assertNotIn(str(runroot/'preflight-peer.txt'),[x['source'] for x in grants])
        self.assertEqual(policy['timeout_seconds'],300)

    def stopped_run(self, status, *, outer_cleanup=True, remove_archive=True,
                    with_account=False, change_account=False):
        spec, out = self.spec()
        selected = profile()
        entry.prepare_cpu_cursor(spec, out, runtime_profile=selected)
        verified = entry._verify_bundle(out, selected)
        target = self.root / 'execution'
        verified[1]['task']['newremote_run_root'] = str(target)
        account = self.root / 'synthetic-account.json'
        original = b'{"synthetic":"ACCOUNT_FIXTURE"}'
        if with_account:
            account.write_bytes(original)
            selected['normal_account_source'] = str(account)
            (target / 'preflight').mkdir(parents=True)
            (target / 'execution-identity.json').write_text(json.dumps({
                'bundle_digest': verified[2]['bundle_digest'], 'runtime_profile': selected}))
            (target / 'preflight/receipt.json').write_text(json.dumps({
                'passed': True, 'cleanup_confirmed': True}))
        archives = []
        def stage(root, *_args, **_kwargs):
            fixture = root / 'fixture'; fixture.mkdir()
            archive = root / 'synthetic.cpio.gz'; archive.write_bytes(b'SYNTHETIC_ONLY')
            archives.append(archive)
            return fixture, archive, object()
        def runtime(_policy, _command, directory, **kwargs):
            self.assertEqual(kwargs['input_data'], original if with_account else None)
            self.assertEqual(kwargs['allowed_domains'], entry.ALLOWED_DOMAINS if with_account else [])
            directory.mkdir()
            (directory / 'stdout.log').write_text('PUBLIC_ACTIVITY_WITHOUT_TERMINAL_ARCHIVE')
            (directory / 'stderr.log').write_text('')
            if change_account:
                account.write_bytes(b'{"synthetic":"CHANGED_FIXTURE"}')
            return {'status': status, 'returncode': 0, 'cleanup_confirmed': outer_cleanup}
        evidence = types.SimpleNamespace(decode_private=Mock(side_effect=ValueError('No terminal guest archive')))
        phase = types.SimpleNamespace(decode_artifacts=Mock(), export_phase=Mock(), publish_artifacts=Mock())
        ordinary_unlink = Path.unlink
        def unlink(path, *args, **kwargs):
            if not remove_archive and path in archives:
                raise PermissionError('Synthetic archive removal failure')
            return ordinary_unlink(path, *args, **kwargs)
        with patch.object(entry, 'load_runtime_profile', return_value=selected), \
             patch.object(entry, '_verify_bundle', return_value=verified), patch.object(entry, '_require_host'), \
             patch.object(entry, '_stage', side_effect=stage), patch.object(entry, 'run_srt', side_effect=runtime), \
             patch.object(entry, 'load_file_module', side_effect=[evidence, phase]), \
             patch.object(entry, 'parent_proxy_environment', return_value={}), \
             patch.object(verified[4], 'minimum_account_expiry', return_value={'synthetic': True}), \
             patch.object(Path, 'unlink', unlink):
            result = entry.run_prepared(out, selected, preflight_only=not with_account)
        phase.export_phase.assert_not_called()
        phase.publish_artifacts.assert_not_called()
        self.assertFalse(result['passed'])
        self.assertFalse(result.get('public_export_released', False))
        self.assertNotIn('turn', result)
        self.assertNotIn('guest_cleanup', result)
        if status in ('cancelled', 'timeout'):
            evidence.decode_private.assert_not_called()
            phase.decode_artifacts.assert_not_called()
            self.assertEqual(result['status'], status)
        else:
            evidence.decode_private.assert_called_once()
        receipt = target / ('run' if with_account else 'preflight') / 'receipt.json'
        self.assertEqual(json.loads(receipt.read_text()), result)
        return result, archives[0]

    def test_cancelled_runtime_cleanup_does_not_require_terminal_guest_archive(self):
        result, archive = self.stopped_run('cancelled')
        self.assertTrue(result['cleanup_confirmed'])
        self.assertFalse(result['cleanup_confirmation_pending'])
        self.assertTrue(result['temporary_archive_removed'])
        self.assertFalse(result['account_accessed'])
        self.assertNotIn('failure_type', result)
        self.assertFalse(archive.exists())

    def test_timed_out_runtime_cleanup_retains_timeout_with_zero_child_exit(self):
        result, _ = self.stopped_run('timeout')
        self.assertEqual(result['runtime']['returncode'], 0)
        self.assertTrue(result['cleanup_confirmed'])
        self.assertFalse(result['cleanup_confirmation_pending'])

    def test_cancelled_unknown_outer_cleanup_retains_archive_and_pending_state(self):
        result, archive = self.stopped_run('cancelled', outer_cleanup=False)
        self.assertFalse(result['cleanup_confirmed'])
        self.assertTrue(result['cleanup_confirmation_pending'])
        self.assertFalse(result['temporary_archive_removed'])
        self.assertTrue(archive.exists())

    def test_cancelled_archive_removal_failure_is_saved_as_pending(self):
        result, archive = self.stopped_run('cancelled', remove_archive=False)
        self.assertFalse(result['cleanup_confirmed'])
        self.assertTrue(result['cleanup_confirmation_pending'])
        self.assertEqual(result['failure_type'], 'PermissionError')
        self.assertTrue(archive.exists())

    def test_cancelled_supplied_account_requires_unchanged_source(self):
        result, _ = self.stopped_run('cancelled', with_account=True)
        self.assertTrue(result['account_accessed'])
        self.assertTrue(result['original_account_unchanged'])
        self.assertTrue(result['cleanup_confirmed'])

    def test_cancelled_changed_source_cannot_confirm_cleanup(self):
        result, _ = self.stopped_run('cancelled', with_account=True, change_account=True)
        self.assertFalse(result['original_account_unchanged'])
        self.assertFalse(result['cleanup_confirmed'])
        self.assertTrue(result['cleanup_confirmation_pending'])

    def test_completed_missing_guest_archive_is_still_a_failure(self):
        result, _ = self.stopped_run('completed')
        self.assertEqual(result['failure_type'], 'ValueError')
        self.assertFalse(result['cleanup_confirmed'])
        self.assertTrue(result['cleanup_confirmation_pending'])


if __name__=='__main__':unittest.main()
