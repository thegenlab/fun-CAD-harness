"""Public provider compilation and synthetic-only authentication separation."""
import json
import unittest

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_api_provider import (
    api_client_environment, api_provider_domains, api_provider_overrides, normalize_api_provider, validate_original_api_key_file,
)


class CodexApiProviderTests(unittest.TestCase):
    def test_exact_provider_host_and_normal_original_configuration(self):
        provider = {"kind": "openai_responses", "base_url": "https://API.Example.test:8443/v1/"}
        normalized = normalize_api_provider(provider)
        self.assertEqual(normalized["base_url"], "https://api.example.test:8443/v1")
        self.assertEqual(api_provider_domains(provider), ["api.example.test"])
        options = api_provider_overrides(provider)
        self.assertIn('forced_login_method="api"', options)
        self.assertIn('cli_auth_credentials_store="file"', options)
        self.assertIn('model_provider="benchmark_api"', options)
        self.assertIn('requires_openai_auth=true', options[-1])
        self.assertIn('wire_api="responses"', options[-1])

    def test_normal_account_route_is_unchanged(self):
        self.assertIsNone(normalize_api_provider(None))
        self.assertEqual(api_provider_overrides(None), [])
        self.assertEqual(api_provider_domains(None), ['chatgpt.com', 'api.openai.com', 'auth.openai.com'])

    def test_selected_loopback_api_uses_same_proxy_instead_of_namespace_localhost(self):
        environment = {'HTTPS_PROXY': 'http://127.0.0.1:3128', 'HTTP_PROXY': 'http://127.0.0.1:3128',
                       'NO_PROXY': 'localhost,127.0.0.1', 'no_proxy': 'localhost,127.0.0.1',
                       'SSL_CERT_FILE': '/public/test-ca.pem', 'CODEX_HOME': '/private/client'}
        provider = {'kind': 'openai_responses', 'base_url': 'https://127.0.0.1:8443/v1'}
        actual = api_client_environment(environment, provider)
        self.assertEqual(actual, {**environment, 'NO_PROXY': '', 'no_proxy': ''})
        self.assertEqual(environment['NO_PROXY'], 'localhost,127.0.0.1')
        self.assertEqual(api_client_environment(environment, None), environment)
        self.assertEqual(api_provider_domains(provider), ['127.0.0.1'])

    def test_reject_secret_bearing_or_unrestricted_endpoint_configuration(self):
        for address in ('http://api.example.test/v1', 'https://user:secret@api.example.test/v1',
                        'https://*.example.test/v1', 'https://api.example.test/v1?key=SYNTHETIC',
                        'https://api.example.test/v1#fragment', 'https://api.example.test:bad/v1',
                        'https://api.example.test/\nother'):
            with self.subTest(address=address), self.assertRaises(ValueError):
                normalize_api_provider({"kind": "openai_responses", "base_url": address})
        with self.assertRaises(ValueError):
            normalize_api_provider({"kind": "openai_responses", "base_url": "https://api.example.test", "headers": {}})

    def test_accept_original_synthetic_api_file_without_returning_key(self):
        fake = "sk-benchmark-synthetic-not-a-real-key"
        result = validate_original_api_key_file(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": fake}).encode())
        self.assertTrue(result["original_file_shape_verified"])
        self.assertFalse(result["credential_value_returned"])
        self.assertNotIn(fake, json.dumps(result))

    def test_chatgpt_and_mixed_credentials_never_become_custom_api_auth(self):
        for value in ({"auth_mode": "chatgpt", "tokens": {"access_token": "SYNTHETIC_ONLY"}},
                      {"auth_mode": "apikey", "OPENAI_API_KEY": "SYNTHETIC_ONLY", "tokens": {}},
                      {"auth_mode": "apikey", "OPENAI_API_KEY": None},
                      {"auth_mode": "apikey", "OPENAI_API_KEY": "secret\nvalue"}):
            with self.subTest(keys=list(value)), self.assertRaises(ValueError):
                validate_original_api_key_file(json.dumps(value).encode())


if __name__ == "__main__":
    unittest.main()
