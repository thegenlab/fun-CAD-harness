"""Bounded streaming frames publish only after the complete gzip validates."""
import base64
import gzip
import importlib.util
import io
import json
from pathlib import Path
import random
import sys
import tarfile
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_archive, formal_limits, formal_state
from ..benchmark_sandbox.formal_guest_transport import decode_handoff
from ..benchmark_sandbox.remote.hpc import formal_generation


BEGIN = 'FORMAL_PRIVATE_BASE64_BEGIN\n'
END = '\nFORMAL_PRIVATE_BASE64_END'


class FormalStreamingArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        spec = importlib.util.spec_from_file_location(
            'streaming_guest_fixture', formal_generation.BASE / 'formal_guest.py')
        self.guest = importlib.util.module_from_spec(spec)
        modules = {'formal_limits': formal_limits, 'formal_state': formal_state}
        if sys.platform == 'win32':
            modules['tty'] = ModuleType('tty')
        with patch.object(sys, 'path', list(sys.path)), patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.guest)
        self.files = {
            'work/result.data': random.Random(417).randbytes(2048),
            'work/.runtime_runs/report.json': b'{"status":"PARTIAL"}',
            'session/session.json': b'{"client":"codex","session_id":"fixture"}',
            'session/codex/sessions/own.jsonl': b'{"type":"event_msg","payload":{"type":"task_started"}}\n',
            'events.jsonl': b'{"type":"turn.completed"}\n',
            'lifecycle/summary.json': b'{"cleanup_confirmed":true}',
        }
        self.files['handoff.json'] = json.dumps({
            'work_export_complete': True,
            'work_files': sorted(name[5:] for name in self.files if name.startswith('work/')),
        }).encode()

    def tar_bytes(self, files=None):
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode='w') as archive:
            for name, data in sorted((files or self.files).items()):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        return raw.getvalue()

    def frame(self, compressed):
        return BEGIN + base64.b64encode(compressed).decode('ascii') + END

    def guest_frame(self, files=None):
        output = io.StringIO()
        output.write(BEGIN)
        encoded = self.guest.EncodedArchive(output)
        with gzip.GzipFile(fileobj=encoded, mode='wb', mtime=0) as compressed:
            bounded = self.guest.TarWriter(compressed)
            with tarfile.open(fileobj=bounded, mode='w|') as archive:
                for name, data in sorted((files or self.files).items()):
                    member = tarfile.TarInfo(name)
                    member.size = len(data)
                    archive.addfile(member, io.BytesIO(data))
        encoded.finish()
        output.write(END.lstrip('\n'))
        return output.getvalue()

    def assert_not_published(self, frame, name, exception=ValueError):
        destination = self.root / name
        with self.assertRaises(exception):
            decode_handoff(frame, destination, [])
        self.assertFalse(destination.exists())

    def test_guest_chunked_frame_and_legacy_long_line_restore_identical_files(self):
        files = dict(self.files)
        files['work/result.data'] = random.Random(418).randbytes(70 * 1024)
        with patch.object(self.guest, 'BASE64_CHUNK_BYTES', 1536):
            chunked = self.guest_frame(files)
        body = chunked[len(BEGIN):chunked.index(END)]
        self.assertGreater(len(body.splitlines()), 2)
        self.assertTrue(all(len(line) <= 2048 for line in body.splitlines()))
        legacy = BEGIN + ''.join(body.splitlines()) + END
        self.assertGreater(len(legacy.splitlines()[1]), 65536)
        for name, frame in (('chunked', chunked), ('legacy', legacy)):
            with self.subTest(frame=name):
                actual, metadata = formal_archive.read_files(frame)
                self.assertEqual(actual, files)
                self.assertTrue(metadata['work_export_complete'])
                published = self.root / name
                decode_handoff(frame, published, [])
                self.assertEqual({path.relative_to(published).as_posix(): path.read_bytes()
                                  for path in published.rglob('*') if path.is_file()}, files)

    def test_crc_and_size_trailer_corruption_after_tar_eof_withhold_all_files(self):
        raw = self.tar_bytes() + b'\0' * (32 * 1024)
        original = gzip.compress(raw, mtime=0)
        for label, offset in (('crc', -8), ('uncompressed-size', -4)):
            with self.subTest(trailer=label):
                corrupted = bytearray(original)
                corrupted[offset] ^= 1
                with gzip.GzipFile(fileobj=io.BytesIO(corrupted)) as compressed:
                    with tarfile.open(fileobj=compressed, mode='r|') as archive:
                        before_trailer = {member.name: archive.extractfile(member).read()
                                          for member in archive}
                self.assertEqual(before_trailer, self.files)
                self.assert_not_published(self.frame(corrupted), label, gzip.BadGzipFile)

    def test_truncated_gzip_trailer_with_complete_frame_is_not_published(self):
        compressed = gzip.compress(self.tar_bytes() + b'\0' * (32 * 1024), mtime=0)
        self.assert_not_published(self.frame(compressed[:-4]), 'truncated-trailer', EOFError)

    def test_data_after_base64_padding_is_rejected_in_same_or_later_read_block(self):
        compressed = gzip.compress(self.tar_bytes(), mtime=0)
        if len(compressed) % 3 == 0:
            compressed += b'\0'
        body = base64.b64encode(compressed).decode('ascii')
        self.assertTrue(body.endswith('='))
        for label, separator in (('same-block', ''), ('later-block', '\n' + ' ' * 65536)):
            with self.subTest(block=label):
                self.assert_not_published(BEGIN + body + separator + 'AAAA' + END, label)

    def test_incomplete_markers_and_invalid_base64_never_create_output(self):
        compressed = gzip.compress(self.tar_bytes(), mtime=0)
        encoded = base64.b64encode(compressed).decode('ascii')
        cases = {
            'missing-end': BEGIN + encoded,
            'partial-end': BEGIN + encoded + END[:-2],
            'duplicate-begin': BEGIN + BEGIN + encoded + END,
            'invalid-character': BEGIN + encoded[:12] + '!' + encoded[13:] + END,
            'incomplete-quartet': BEGIN + encoded[:-1] + END,
        }
        for label, frame in cases.items():
            with self.subTest(error=label):
                self.assert_not_published(frame, label)

    def test_host_raw_compressed_encoded_and_component_limits_withhold_every_file(self):
        raw = self.tar_bytes()
        compressed = gzip.compress(raw, mtime=0)
        frame = self.frame(compressed)
        work_size = sum(len(data) for name, data in self.files.items() if name.startswith('work/'))
        session_size = sum(len(data) for name, data in self.files.items()
                           if name.startswith('session/') and name != 'session/session.json')
        metadata_size = sum(len(data) for name, data in self.files.items()
                            if not name.startswith(('work/', 'session/')) or name == 'session/session.json')
        limits = {
            'TAR_BYTES': len(raw) - 1,
            'GZIP_BYTES': len(compressed) - 1,
            'ENCODED_BYTES': len(base64.b64encode(compressed)) - 1,
            'CONTENT_BYTES': sum(map(len, self.files.values())) - 1,
            'WORK_BYTES': work_size - 1,
            'SESSION_BYTES': session_size - 1,
            'METADATA_BYTES': metadata_size - 1,
            'SESSION_METADATA_BYTES': len(self.files['session/session.json']) - 1,
        }
        for constant, value in limits.items():
            with self.subTest(limit=constant), patch.object(formal_archive, constant, value):
                self.assert_not_published(frame, constant)

    def test_guest_encoded_writer_enforces_compressed_limit_and_flushes_remainder(self):
        data = bytes(range(32))
        output = io.StringIO()
        with patch.object(self.guest, 'MAX_COMPRESSED', len(data)), \
                patch.object(self.guest, 'BASE64_CHUNK_BYTES', 6):
            writer = self.guest.EncodedArchive(output)
            for chunk in (data[:1], data[1:12], data[12:]):
                self.assertEqual(writer.write(chunk), len(chunk))
            writer.finish()
            self.assertEqual(base64.b64decode(''.join(output.getvalue().splitlines()), validate=True), data)
            self.assertEqual(writer.pending, b'')
            before = output.getvalue()
            with self.assertRaisesRegex(ValueError, 'compressed limit'):
                writer.write(b'X')
            self.assertEqual(output.getvalue(), before)

    def test_guest_tar_writer_rejects_overhead_before_forwarding_excess(self):
        sink = io.BytesIO()
        with patch.object(self.guest, 'TAR_BYTES', 32):
            writer = self.guest.TarWriter(sink)
            self.assertEqual(writer.write(b'A' * 13), 13)
            self.assertEqual(writer.write(b'B' * 19), 19)
            with self.assertRaisesRegex(ValueError, 'tar overhead'):
                writer.write(b'X')
        self.assertEqual(sink.getvalue(), b'A' * 13 + b'B' * 19)


if __name__ == '__main__':
    unittest.main()
