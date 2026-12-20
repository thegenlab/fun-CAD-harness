"""Large, closed-book CPU handoffs. No agent, credentials or live benchmark needed."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_limits as limits, formal_worker, offline_volumes
from ..benchmark_sandbox.remote.cpu import native_codex as cpu
from ..benchmark_sandbox.remote.hpc.prepare import source_files


class CPUReferenceCapacity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.dest = self.root / 'staged'

    def sparse(self, name, size):
        with (self.source / name).open('wb') as stream:
            stream.truncate(size)

    def stage(self, prefix='reference', formal=True):
        rows = []
        cpu._copy_public(self.source, self.dest, rows, prefix, formal=formal)
        return rows

    def test_cpu_allows_full_design_and_review_overhead_only(self):
        with patch.object(offline_volumes, 'CPU_WORK_BYTES', 12), patch.object(limits, 'PUBLIC_INPUT_BYTES', 4):
            self.sparse('part.step', 12)
            self.sparse('report', 5)
            with self.assertRaisesRegex(limits.PublicInputSizeError, 'tree 17 > 16'):
                self.stage()
            self.assertFalse(self.dest.exists())
            self.sparse('report', 4)
            self.assertEqual(sum(row['bytes'] for row in self.stage()), 16)

    def test_oversize_refused_before_copying(self):
        self.sparse('part.step', 32 * 1024**3 + 1)
        with self.assertRaisesRegex(limits.PublicInputSizeError, 'file 34359738369 > 34359738368'):
            self.stage()
        self.assertFalse(self.dest.exists())

    def test_guest_task_and_smoke_limits_stay_independent(self):
        self.sparse('part.step', limits.WORK_BYTES + 1)
        with self.assertRaises(limits.PublicInputSizeError):
            source_files(self.source, formal=True, reference=True)
        with self.assertRaises(limits.PublicInputSizeError):
            self.stage('input')
        with self.assertRaisesRegex(ValueError, '64 MiB'):
            self.stage(formal=False)

    def test_public_tree_still_refuses_controls_and_links(self):
        for name in ('auth.json', 'credentials.json', '.benchmark-sandbox'):
            path = self.source / name
            path.touch()
            with self.assertRaisesRegex(ValueError, 'credentials'):
                self.stage()
            path.unlink()
        (self.source / 'link').symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, 'ordinary'):
            self.stage()

    def test_streamed_inventory_and_publication_compare_all_blocks(self):
        data = b'x' * (1024**2) + b'end'
        (self.source / 'source.step').write_bytes(data)
        seed = self.root / 'seed'
        seed.mkdir()
        (seed / 'source.step').write_bytes(data)
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('unbounded read')):
            rows = self.stage()
            self.assertEqual(rows[0]['sha256'], hashlib.sha256(data).hexdigest())
            out = self.dest / 'source.step'
            self.assertEqual(cpu._stream_digest(out), (len(data), rows[0]['sha256']))
            out.write_bytes(data[:-1] + b'!')
            formal_worker._publish_work(self.dest, self.source, seed=seed)
            with self.assertRaisesRegex(ValueError, 'host design changed'):
                formal_worker._publish_work(self.dest, self.source, seed=seed)
        self.assertEqual((self.source / 'source.step').read_bytes(), data[:-1] + b'!')
