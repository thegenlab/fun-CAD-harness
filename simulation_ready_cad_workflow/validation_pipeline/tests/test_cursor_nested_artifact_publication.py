"""Nested ordinary work must survive the original Cursor publication helper."""
import tempfile
from pathlib import Path
import unittest

from ..benchmark_sandbox.remote.hpc._cursor import phase_evidence


class NestedArtifactPublicationTests(unittest.TestCase):
    @staticmethod
    def sanitize_private(files, directory, values):
        directory.mkdir(mode=0o700)
        return []

    def test_retained_draft_and_binary_artifacts_publish_exactly(self):
        files = {
            'artifacts/.cadharness-draft/.runtime_runs/author_tools/build-own/result.json': b'{"status":"ready"}\n',
            'artifacts/parts/body-001.step': b'ISO-10303-21;\n\x00exact bytes\xff',
            'artifacts/model.py': b'print("source")\n',
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            public = root / 'public'
            manifest = phase_evidence.export_phase(files, public, [], self.sanitize_private)
            mirror = root / 'mirror'
            mirror.mkdir()
            published = phase_evidence.publish_artifacts(public, str(mirror), manifest)
            self.assertEqual(set(published), {name.removeprefix('artifacts/') for name in files})
            for name, data in files.items():
                self.assertEqual((public / name).read_bytes(), data)
                self.assertEqual((mirror / name.removeprefix('artifacts/')).read_bytes(), data)

    def test_nested_artifact_still_rejects_known_account_value(self):
        marker = 'fixture-secret-not-a-real-token'
        with tempfile.TemporaryDirectory() as folder:
            public = Path(folder) / 'public'
            with self.assertRaisesRegex(ValueError, 'Known account value'):
                phase_evidence.export_phase(
                    {'artifacts/.cadharness-draft/nested/result.json': marker.encode()},
                    public, [marker], self.sanitize_private)
            self.assertFalse(public.exists())


if __name__ == '__main__':
    unittest.main()
