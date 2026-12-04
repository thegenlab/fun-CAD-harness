import os
from pathlib import Path
import tempfile
import unittest

from ..benchmark_sandbox.policy import parse_policy, reject_credential_sources


class CredentialScopeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.public = self.root / "public"
        self.public.mkdir()
        self.secrets = self.root / "secrets"
        self.secrets.mkdir()
        self.auth = self.secrets / "auth.json"
        self.auth.write_text("NONSECRET_TEST_CREDENTIAL")

    def policy(self, source=None):
        return parse_policy({"schema_version": 1, "mounts": [
            {"source": str(source or self.public), "target": "/public", "access": "read"}],
            "cwd": "/public"}, self.root)

    def test_denied_directory_cannot_be_reintroduced_as_a_mounted_descendant(self):
        nested = self.secrets / "nested"
        nested.mkdir()
        with self.assertRaisesRegex(ValueError, "outside all workload"):
            reject_credential_sources(self.policy(nested), [self.secrets])

    def test_direct_credential_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside all workload"):
            reject_credential_sources(self.policy(self.secrets), [self.auth])

    def test_readonly_hardlink_alias_does_not_copy_raw_credentials(self):
        alias = self.public / "innocent-name.txt"
        try:
            os.link(self.auth, alias)
        except OSError as exc:
            self.skipTest("This filesystem cannot create the required hardlink: " + str(exc))
        with self.assertRaisesRegex(ValueError, "hardlink"):
            reject_credential_sources(self.policy(), [self.auth])
        with self.assertRaisesRegex(ValueError, "hardlink"):
            reject_credential_sources(self.policy(), [self.secrets])

    def test_disjoint_ordinary_input_is_unchanged(self):
        item = self.public / "input.txt"
        item.write_text("PUBLIC")
        reject_credential_sources(self.policy(), [self.auth])
        self.assertEqual(item.read_text(), "PUBLIC")


if __name__ == "__main__":
    unittest.main()
