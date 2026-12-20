"""Native CPU formal export regression cases. No model or account required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..benchmark_sandbox import offline_volumes as volumes
from ..benchmark_sandbox.remote.cpu.native_codex import _publish


class CPUWorkVolumes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / 'work'
        self.work.mkdir()
        self.config = dict(pair_root=str(self.root), work=str(self.work),
                           srt_output=str(self.root / 'runtime'), formal_turn={'schema_version': 1})

    def test_exact_total_and_large_file(self):
        (self.work / 'part.step').write_bytes(b'abcdefghij')
        (self.work / 'empty').touch()
        with patch.object(volumes, 'CPU_WORK_BYTES', 10), patch.object(volumes, 'WORK_BYTES', 4):
            inventory = _publish(self.config, [])
        self.assertEqual(sum(row['bytes'] for row in inventory), 10)
        self.assertEqual((self.root / 'public/work/part.step').read_bytes(), b'abcdefghij')
        self.assertTrue((self.root / 'public/work/empty').is_file())

    def test_total_includes_evidence(self):
        self.assertEqual(volumes.CPU_WORK_BYTES, 32 * 1024**3)
        (self.work / 'part.step').write_bytes(b'abc')
        obj = self.work / '.cadharness-draft/.runtime_runs/author_tools/body.obj'
        obj.parent.mkdir(parents=True)
        obj.write_bytes(b'de')
        with patch.object(volumes, 'CPU_WORK_BYTES', 4), self.assertRaisesRegex(RuntimeError, 'export bound'):
            _publish(self.config, [])
        self.assertFalse((self.root / 'public').exists())

    def test_file_count_reserves_metadata_and_separates_evidence(self):
        files = [(str(i), b'x') for i in range(4096)]
        files.append(('.cadharness-draft/.runtime_runs/author_tools/body.obj', b'obj'))
        root = self.root / 'volumes'
        index = volumes.export(root, files)
        self.assertEqual(list(map(len, index)), [4095, 1, 1])
        volumes.restore(root, self.root / 'result', index)
        self.assertEqual((self.root / 'result' / files[-1][0]).read_bytes(), b'obj')
        self.assertEqual((self.root / 'result/4095').read_bytes(), b'x')

    def test_wrong_last_volume_cannot_publish_partial_work(self):
        root = self.root / 'volumes'
        with patch.object(volumes, 'WORK_BYTES', 3):
            index = volumes.export(root, [('a', b'abcdef')])
        (root / '1.tgz').write_bytes((root / '0.tgz').read_bytes())
        with self.assertRaisesRegex(ValueError, 'content mismatch'):
            volumes.restore(root, self.root / 'result', index)
        self.assertFalse((self.root / 'result').exists())

    def test_secret_spans_blocks_and_volumes(self):
        (self.work / 'test').write_bytes(b'abcDEFxyz')
        with patch.object(volumes, 'BLOCK', 4), patch.object(volumes, 'WORK_BYTES', 4):
            with self.assertRaisesRegex(RuntimeError, 'withheld'):
                _publish(self.config, [b'DEF'])
        self.assertFalse((self.root / 'offline-volumes').exists())
        self.assertFalse((self.root / 'public').exists())

    def test_32_gib_plus_one_is_rejected_before_reading(self):
        with (self.work / 'large').open('wb') as stream:
            stream.truncate(32 * 1024**3 + 1)
        with self.assertRaisesRegex(RuntimeError, 'export bound'):
            _publish(self.config, [])
