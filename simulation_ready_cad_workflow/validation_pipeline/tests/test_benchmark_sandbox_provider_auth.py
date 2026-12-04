import base64
import json
from pathlib import Path
import tempfile
import time
import unittest

from ..benchmark_sandbox.provider_auth import prepare_codex_chatgpt_auth


def token(exp):
    encode = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return encode({"alg": "RS256"}) + "." + encode({"sub": "fake-subject", "exp": exp}) + ".FAKE_SIGNATURE"


class ProviderAuthTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "auth.json"
        self.data = {"auth_mode": "chatgpt", "tokens": {
            "id_token": token(time.time() - 3600), "access_token": token(time.time() + 7200),
            "refresh_token": "NONSECRET_OPAQUE_REFRESH", "account_id": "fake-account"},
            "last_refresh": "2026-09-27T00:00:00Z"}
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.data), encoding="utf-8")

    def test_expired_identity_metadata_does_not_force_refresh(self):
        before = self.path.read_bytes()
        prepared = prepare_codex_chatgpt_auth(self.path, ["chatgpt.com"], 300)
        self.assertEqual(before, self.path.read_bytes())
        for field in ("id_token", "access_token", "refresh_token"):
            self.assertNotIn(self.data["tokens"][field], repr(prepared))
            self.assertNotIn(self.data["tokens"][field], json.dumps(prepared.bootstrap_descriptor))
        rules = prepared.credential_rules["envVars"]
        self.assertEqual(rules[0]["maskClaims"], ["sub"])
        self.assertEqual(rules[1]["decode"], "jwt")
        self.assertNotIn("decode", rules[2])

    def test_access_expiry_and_bounds_fail_before_launch(self):
        for duration in (7201, -1, float("nan"), True):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                prepare_codex_chatgpt_auth(self.path, ["chatgpt.com"], duration)
        self.data["tokens"]["access_token"] = token(time.time() - 1)
        self.write()
        with self.assertRaises(ValueError):
            prepare_codex_chatgpt_auth(self.path, ["chatgpt.com"])

    def test_secret_is_not_injected_into_other_approved_domains(self):
        p = prepare_codex_chatgpt_auth(self.path, ["chatgpt.com", "api.openai.com"])
        self.assertEqual([r["injectHosts"] for r in p.credential_rules["envVars"]], [[], ["chatgpt.com"], []])
        for domains in ([], ["*.chatgpt.com"], ["https://chatgpt.com"], ["chatgpt.com", "*"]):
            with self.subTest(domains=domains), self.assertRaises(ValueError):
                prepare_codex_chatgpt_auth(self.path, domains)

    def test_malformed_credentials_do_not_return_partially_masked_state(self):
        for key, value in (("id_token", "opaque"), ("access_token", "broken"), ("refresh_token", "")):
            old = self.data["tokens"][key]
            self.data["tokens"][key] = value
            self.write()
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare_codex_chatgpt_auth(self.path, ["chatgpt.com"])
            self.data["tokens"][key] = old


if __name__ == "__main__":
    unittest.main()
