"""Formal hook deadlines preserve normal tools and fail-closed folder checks."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from ..benchmark_sandbox.agents import cursor_worker
from ..benchmark_sandbox import formal_cursor_policy as policy
from ..benchmark_sandbox.remote.hpc.prepare import prepare_hpc


class FormalCursorHookConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_local_staging_changes_only_formal_hook_deadline(self):
        permissions = policy.build_policy(work='/own/work', readable=['/own/work', '/reference'],
            writable=['/own/work'], private=['/private'], hook_log='/private/events.jsonl')['permissions']
        for formal in (False, True):
            with self.subTest(formal=formal):
                root = self.root / str(formal)
                root.mkdir()
                for name in ('public', 'work', 'input'):
                    (root / name).mkdir()
                config = {key: str(root / name) for key, name in {
                    'pair_root': '.', 'controller_parent': 'parent', 'controller_root': 'controller',
                    'client_state': 'state', 'controls': 'controls', 'etc_root': 'etc',
                    'private_auth_root': 'auth', 'trusted_public': 'public', 'work': 'work',
                    'input': 'input', 'srt_output': 'srt', 'case_file': 'case.json', 'public_code': 'public/code',
                }.items()}
                config.update(formal_turn={'schema_version': 1} if formal else None,
                    task_policy={'mounts': [{'target': str(root / 'work'), 'access': 'write'}]},
                    cursor_native_policies={'run': {'scope': 'UNCHANGED'}, 'preflight': {'scope': 'UNCHANGED'}})
                original_read = Path.read_text
                def read(path, *args, **kwargs):
                    if str(path).replace('\\', '/') == '/proc/sys/kernel/random/boot_id':
                        return '00000000-0000-0000-0000-000000000001'
                    return original_read(path, *args, **kwargs)
                with patch.object(os, 'chown', create=True), patch.object(Path, 'read_text', read), \
                     patch.object(cursor_worker.time, 'get_clock_info', return_value=types.SimpleNamespace(
                         implementation='clock_gettime(CLOCK_MONOTONIC)')), \
                     patch.object(cursor_worker, 'view', return_value=['unused']), \
                     patch.object(cursor_worker.subprocess, 'run', return_value=types.SimpleNamespace(
                         returncode=0, stdout='', stderr='')), \
                     patch.object(policy, 'configure_local', return_value=permissions), \
                     patch.object(cursor_worker, 'emit'), patch.object(sys, 'path', list(sys.path)):
                    cursor_worker.stage({'config': config})
                hook = json.loads((root / 'etc/cursor/hooks.json').read_text())['hooks']['preToolUse'][0]
                self.assertEqual(hook, {'command': '/opt/cursor/node ' + str(root / 'public/cursor_guard.cjs'),
                    'matcher': '*', 'failClosed': True, 'timeout': 60 if formal else 5})
                cli = json.loads((root / 'state/cli-config.json').read_text())
                self.assertEqual(cli['approvalMode'], 'allowlist')
                self.assertEqual(cli['sandbox']['mode'], 'enabled')
                self.assertEqual(cli['permissions'], permissions if formal else {
                    'allow': [], 'deny': ['Read(/**)', 'Write(/**)', 'WebFetch(*)', 'Mcp(*:*)']})

    def prepare(self, formal):
        root = self.root / ('formal' if formal else 'smoke')
        root.mkdir()
        for name in ('input', 'reference', 'work'):
            (root / name).mkdir()
        (root / 'prompt.txt').write_text('Use only the declared own workspace.')
        (root / 'reference/formal-response-schema.json').write_text('{"type":"object"}')
        spec = root / 'task.json'
        spec.write_text(json.dumps({'schema_version': 1, 'client': 'cursor', 'prompt_file': 'prompt.txt',
            'input_directory': 'input', 'reference_directory': 'reference',
            'newremote_run_root': '/runs/' + root.name, 'model': 'test-model',
            'timeout_seconds': None if formal else 30}))
        turn = {'work_source': str(root / 'work'), 'readonly': False, 'reasoning_effort': 'high',
            'session_id': None, 'session_state_source': None, 'images': []} if formal else None
        prepare_hpc(spec, root / 'bundle', formal_turn=turn)
        return root / 'bundle/payload'

    def test_shared_cpu_hpc_guest_hook_keeps_native_policy_and_smoke_unchanged(self):
        formal = self.prepare(True)
        source = (formal / 'guest-init').read_text()
        marker = "cat > /etc/cursor/hooks.json <<'FORMAL_ENTERPRISE_HOOKS'\n"
        hooks = json.loads(source.split(marker, 1)[1].split('\nFORMAL_ENTERPRISE_HOOKS', 1)[0])
        self.assertEqual(hooks['hooks']['preToolUse'], [{'command': '/opt/cursor/node /reference/guard.cjs',
            'matcher': '*', 'failClosed': True, 'timeout': 60}])
        config_marker = "cat > /home/agent/client-state/cli-config.json <<'FORMAL_CLI_CONFIG'\n"
        cli = json.loads(source.split(config_marker, 1)[1].split('\nFORMAL_CLI_CONFIG', 1)[0])
        turn = json.loads((formal / 'data/reference/formal-turn.json').read_text())
        self.assertEqual(cli['permissions'], turn['formal_cursor_policy']['permissions'])
        self.assertIn('Write(/home/agent/client-state/**)', cli['permissions']['deny'])
        self.assertIn('Read(/home/agent/work/**)', cli['permissions']['allow'])
        self.assertEqual(cli['sandbox']['mode'], 'enabled')
        smoke = (self.prepare(False) / 'guest-init').read_text()
        self.assertNotIn('FORMAL_ENTERPRISE_HOOKS', smoke)
        line = next(line for line in smoke.splitlines() if line.endswith('> /etc/cursor/hooks.json'))
        original = json.loads(shlex.split(line)[1].removesuffix('\\n'))
        self.assertEqual(original['hooks']['preToolUse'][0]['timeout'], 5)
        self.assertTrue(original['hooks']['preToolUse'][0]['failClosed'])


@unittest.skipUnless(os.name == 'posix' and shutil.which('node'), 'Requires Linux Node hook runtime')
class FormalCursorHookDeadlineExecutionTests(unittest.TestCase):
    def test_slow_ordinary_read_finishes_and_denials_still_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix='formal-guard-timeout-') as temporary:
            root = Path(temporary)
            work = root / 'work'
            work.mkdir()
            target = work / 'own.txt'
            target.write_text('PUBLIC_OWN')
            outside = root / 'outside.txt'
            outside.write_text('PRIVATE_OTHER')
            guard = root / 'guard.cjs'
            guard.write_text(policy.GUARD_SOURCE)
            config = policy.build_policy(work=str(work), readable=[str(work)], writable=[str(work)],
                private=[], hook_log=str(root / 'events.jsonl'))
            policy_file = root / 'hook-policy.json'
            policy_file.write_text(json.dumps(config))
            delay = root / 'delay.cjs'
            delay.write_text("const fs=require('node:fs');const orig=fs.lstatSync;let first=true;"
                "fs.lstatSync=function(...args){if(first){first=false;"
                "Atomics.wait(new Int32Array(new SharedArrayBuffer(4)),0,0,5100);}return orig.apply(this,args);};")
            deadline = policy.formal_hook_config('unused')['hooks']['preToolUse'][0]['timeout']
            def invoke(path, delayed=False):
                command = [shutil.which('node')]
                if delayed:
                    command += ['--require', str(delay)]
                command.append(str(guard))
                request = {'tool_name': 'Read', 'tool_input': {'file_path': str(path)}, 'cwd': str(work)}
                result = subprocess.run(command, input=json.dumps(request), text=True,
                    capture_output=True, timeout=deadline, check=True)
                return json.loads(result.stdout)['permission']
            self.assertEqual(invoke(target, delayed=True), 'allow')
            self.assertEqual(invoke(outside), 'deny')
            policy_file.write_text(json.dumps(dict(config, scope='invalid')))
            self.assertEqual(invoke(target), 'deny')
            policy_file.write_text(json.dumps(dict(config, hook_log=str(work))))
            self.assertEqual(invoke(target), 'deny')


if __name__ == '__main__':
    unittest.main()
