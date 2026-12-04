"""Ordinary hidden CAD files survive the next formal turn's public seed."""
from pathlib import Path
import tempfile
import unittest

from ..benchmark_sandbox.formal_worker import _copy_tree


class HiddenRestagingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'design'
        self.source.mkdir()

    def test_actual_hidden_export_and_cache_folders_remain_available(self):
        for name in ('.tmp_scene_export', '.step-shape-cache', '.cad-step-cache'):
            path = self.source / name / 'assembly.step'
            path.parent.mkdir()
            path.write_bytes(b'ISO-10303-21;\r\nEND-ISO-10303-21;\r\n')
        (self.source / '.model-notes.txt').write_text('Own design notes')
        target = self.root / 'work'
        _copy_tree(self.source, target)
        for path in self.source.rglob('*'):
            if path.is_file():
                self.assertEqual((target / path.relative_to(self.source)).read_bytes(), path.read_bytes())

    def test_managed_controls_still_do_not_enter_the_public_seed(self):
        for name in ('.cursor', '.git', '.codex', '.benchmark-sandbox'):
            path = self.source / name / 'private.txt'
            path.parent.mkdir()
            path.write_text('private control')
        target = self.root / 'work'
        _copy_tree(self.source, target)
        self.assertEqual(list(target.iterdir()), [])

    def test_hidden_auth_payload_is_still_rejected(self):
        folder = self.source / '.tmp_scene_export'
        folder.mkdir()
        (folder / 'auth.json').write_text('{"test":"synthetic"}')
        with self.assertRaisesRegex(ValueError, 'Credential files'):
            _copy_tree(self.source, self.root / 'work')

    def test_no_visual_seed_filters_images_but_keeps_numeric_hidden_outputs(self):
        folder = self.source / '.tmp_scene_export'
        folder.mkdir()
        (folder / 'trace.csv').write_text('t,x\n0,1\n')
        (folder / 'preview.png').write_bytes(b'visual test fixture')
        target = self.root / 'work'
        _copy_tree(self.source, target, exclude_visual=True)
        self.assertEqual((target / '.tmp_scene_export/trace.csv').read_text(), 't,x\n0,1\n')
        self.assertFalse((target / '.tmp_scene_export/preview.png').exists())

    def test_public_sdk_source_filter_is_unchanged(self):
        folder = self.source / '.private-sdk'
        folder.mkdir()
        (folder / 'internal.py').write_text('SECRET = 1')
        (self.source / 'public.py').write_text('PUBLIC = 1')
        target = self.root / 'sdk'
        _copy_tree(self.source, target, source_code=True)
        self.assertFalse((target / '.private-sdk').exists())
        self.assertTrue((target / 'public.py').exists())


if __name__ == '__main__':
    unittest.main()
