"""Offline generated-controller tests using synthetic files; no client/network."""
import ast
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest.mock import Mock

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc import prepare_hpc
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc.api_route import (
    route_settings, validate_account_for_route, validate_public_ca_file, verify_frozen_route,
)
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.remote.hpc._codex.api_generation import guest_with_api, remote_with_api


PUBLIC_CA = b'''-----BEGIN CERTIFICATE-----
MIIBYTCCAQigAwIBAgIBATAKBggqhkjOPQQDAjAwMS4wLAYDVQQDDCVCZW5jaG1h
cmsgb2ZmbGluZSBzeW50aGV0aWMgcHVibGljIENBMB4XDTI2MDEwMTAwMDAwMFoX
DTM2MDEwMTAwMDAwMFowMDEuMCwGA1UEAwwlQmVuY2htYXJrIG9mZmxpbmUgc3lu
dGhldGljIHB1YmxpYyBDQTBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABPtvSyXh
5qu+zYFtKpm2xexLVS4/PRcIEdkszDQgmJp2CmpdUzZKC8yAGn5G5pK6K4iw87mR
+mizyedMG5Q73pWjEzARMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZIzj0EAwIDRwAw
RAIgYuyg5vhoetyY/uj5l2Z0d6ZyU6Tt/MsFGegfmNxSdogCIASexRO/DRzaaYUk
RcJCwTYbCSB/ydnyhnweMUXqELLJ
-----END CERTIFICATE-----
'''


class HpcApiRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.provider = {'kind': 'openai_responses', 'base_url': 'https://api.example.test:8443/v1'}
        self.settings = {'model_api': self.provider, 'ssl_cert_file': '/trusted/public-ca.pem'}

    def prepare(self, name='api', descriptor=None, client='codex'):
        task = self.root / name; task.mkdir()
        (task / 'input').mkdir(); (task / 'reference').mkdir()
        (task / 'input/input.txt').write_text('PUBLIC_SYNTHETIC')
        (task / 'reference/readme.txt').write_text('PUBLIC_REFERENCE')
        (task / 'prompt.txt').write_text('Use the selected model and ordinary public inputs.')
        spec = {'schema_version': 1, 'client': client, 'prompt_file': 'prompt.txt', 'input_directory': 'input',
            'reference_directory': 'reference', 'newremote_run_root': '/new-runs/' + name,
            'model': 'selected-provider-model', 'timeout_seconds': 181}
        (task / 'spec.json').write_text(json.dumps(spec))
        output = self.root / (name + '-prepared')
        prepare_hpc(task / 'spec.json', output, planned_runtime={'outer_backend': 'hpc_nsjail_guest',
            'runtime_descriptor': descriptor if descriptor is not None else self.settings})
        return output / 'payload'

    def test_original_argv_endpoint_network_ca_and_boundaries_are_connected(self):
        payload = self.prepare()
        guest = (payload / 'guest-init').read_text()
        block = guest.split("cat > /run-model.sh <<'MODEL'\n", 1)[1].split('\nMODEL\n', 1)[0]
        command = block[block.index('exec /bin/busybox timeout'):].replace('\\\n', ' ')
        argv = shlex.split(command)
        self.assertIn('/opt/codex/codex', argv)
        self.assertEqual(argv[argv.index('--model') + 1], 'selected-provider-model')
        configs = [argv[i + 1] for i, value in enumerate(argv[:-1]) if value == '-c']
        self.assertIn('forced_login_method="api"', configs)
        self.assertIn('cli_auth_credentials_store="file"', configs)
        self.assertIn('model_provider="benchmark_api"', configs)
        table = next(value for value in configs if value.startswith('model_providers.benchmark_api='))
        self.assertIn('base_url="https://api.example.test:8443/v1"', table)
        self.assertIn('wire_api="responses"', table)
        self.assertIn('requires_openai_auth=true', table)
        self.assertIn('permissions.smoke.network.enabled=false', configs)
        filesystem = next(value for value in configs if value.startswith('permissions.smoke.filesystem='))
        self.assertIn('\":root\"=\"deny\"', filesystem)
        self.assertNotIn('/certs', filesystem)
        self.assertIn('SSL_CERT_FILE=/certs/ca.crt', block)
        self.assertIn('remount,bind,ro /certs', guest)
        self.assertNotIn('https://api.openai.com/v1/models', guest)
        remote = (payload / 'remote_payload.py').read_text()
        self.assertIn("'/certs/ca.crt':Path(PAIR_RUNTIME_PROFILE['ssl_cert_file'])", remote)
        self.assertIn("allowed_domains=['api.example.test']", remote)
        self.assertNotIn('allowed_domains=[\'api.openai.com\'', remote)
        self.assertLess(remote.index('PAIR_VALIDATE_API_ACCOUNT(original'), remote.index('r=run_nsjail('))
        self.assertLess(remote.index('validate_mapping('), remote.index('original=auth_path.read_bytes()'))
        self.assertIn('input_data=original', remote)
        self.assertIn("auth_path.read_bytes()==original", remote)
        self.assertIn('archive.unlink(missing_ok=True)', remote)
        ast.parse(remote, feature_version=(3, 8))

    def test_actual_generated_auth_gate_rejects_before_adapter_and_preserves_bytes(self):
        payload = self.prepare()
        tree = ast.parse((payload / 'remote_payload.py').read_text())
        start = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'auth_path' for t in node.targets))
        stop = next(i for i in range(start, len(tree.body)) if isinstance(tree.body[i], ast.Try))
        call = tree.body[stop].body[0]
        self.assertIsInstance(call, ast.Assign)
        code = compile(ast.Module(body=tree.body[start:stop] + [call], type_ignores=[]), '<generated-before-adapter>', 'exec')
        fake = self.root / 'synthetic-auth.json'
        for value, permitted in [({'auth_mode': 'chatgpt', 'tokens': {'access_token': 'SYNTHETIC_ONLY'}}, False),
            ({'auth_mode': 'apikey', 'OPENAI_API_KEY': 'SYNTHETIC_ONLY', 'tokens': {}}, False),
            ({'auth_mode': 'apikey', 'OPENAI_API_KEY': 'sk-benchmark-synthetic-not-a-real-key'}, True)]:
            raw = json.dumps(value).encode(); fake.write_bytes(raw)
            execute = Mock(return_value={'status': 'synthetic_no_execution'})
            namespace = {'Path': Path, 'PAIR_RUNTIME_PROFILE': {'normal_account_source': str(fake)},
                'PAIR_API_SETTINGS': self.settings, 'PAIR_VALIDATE_API_ACCOUNT': validate_account_for_route,
                'time': __import__('time'), 'run_nsjail': execute, 'policy': object(), 'entry': 'PUBLIC_SYNTHETIC',
                'case_dir': self.root / 'unused-output', 'base': self.root}
            if permitted:
                exec(code, namespace)
                execute.assert_called_once()
                self.assertEqual(execute.call_args.kwargs['input_data'], raw)
                self.assertEqual(execute.call_args.kwargs['allowed_domains'], ['api.example.test'])
                self.assertTrue(namespace['api_auth_validation']['original_file_shape_verified'])
            else:
                with self.assertRaises(ValueError): exec(code, namespace)
                execute.assert_not_called()
            self.assertEqual(fake.read_bytes(), raw)

    def test_no_api_keeps_original_guest_remote_and_network_defaults(self):
        payload = self.prepare('normal', {'runtime_base': '/public/runtime'})
        settings = route_settings({}, 'codex')
        guest = (payload / 'guest-init').read_text()
        remote = (payload / 'remote_payload.py').read_text()
        self.assertEqual(guest_with_api(guest, settings), guest)
        self.assertEqual(remote_with_api(remote, settings), remote)
        self.assertNotIn('benchmark_api', guest)
        self.assertIn("allowed_domains=['api.openai.com','chatgpt.com','auth.openai.com','ab.chatgpt.com']", remote)
        self.assertIn('https://api.openai.com/v1/models', guest)

    def test_ca_is_public_only_and_optional_with_pinned_default(self):
        path = self.root / 'public-ca.pem'; path.write_bytes(PUBLIC_CA)
        result = validate_public_ca_file(path)
        self.assertEqual(result['certificate_count'], 1)
        self.assertTrue(result['tls_verification_enabled'])
        for data in (b'PRIVATE_KEY_SYNTHETIC', PUBLIC_CA + b'-----BEGIN PRIVATE KEY-----\nSYNTHETIC\n-----END PRIVATE KEY-----',
                     b'-----BEGIN CERTIFICATE-----\nYWJj\n-----END CERTIFICATE-----'):
            path.write_bytes(data)
            with self.assertRaises(ValueError): validate_public_ca_file(path)
        payload = self.prepare('default-ca', {'model_api': self.provider})
        self.assertIn("'/certs/ca.crt':qemu/'etc/ssl/certs/ca-certificates.crt'", (payload / 'remote_payload.py').read_text())

    def test_frozen_settings_reject_drift_cursor_and_ca_without_api(self):
        self.assertEqual(verify_frozen_route(self.settings, self.settings, 'codex'), self.settings)
        for actual in ({}, {'model_api': self.provider}, dict(self.settings, ssl_cert_file='/other.pem')):
            with self.assertRaises(ValueError): verify_frozen_route(self.settings, actual, 'codex')
        with self.assertRaises(ValueError): route_settings(self.settings, 'cursor')
        with self.assertRaises(ValueError): route_settings({'ssl_cert_file': '/public.pem'}, 'codex')
        with self.assertRaises(ValueError): self.prepare('cursor-api', self.settings, 'cursor')


if __name__ == '__main__':
    unittest.main()
