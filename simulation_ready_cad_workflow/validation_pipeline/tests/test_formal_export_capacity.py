"""Measured formal artifact capacity keeps all other handoff bounds intact."""
import unittest

from ..benchmark_sandbox import formal_limits


class FormalExportCapacityTests(unittest.TestCase):
    def test_measured_bm18_work_and_maximum_native_session_fit(self):
        measured_work_bytes = 292_221_012
        representative_session_bytes = 64 * 1024 * 1024
        lifecycle_and_event_reserve = 8 * 1024 * 1024
        self.assertEqual(formal_limits.WORK_BYTES, 512 * 1024 * 1024)
        self.assertEqual(formal_limits.CONTENT_BYTES, 592 * 1024 * 1024)
        self.assertLess(measured_work_bytes + representative_session_bytes + lifecycle_and_event_reserve,
                        formal_limits.CONTENT_BYTES)
        self.assertEqual(formal_limits.TAR_BYTES, formal_limits.CONTENT_BYTES + 16 * 1024 * 1024)
        self.assertEqual(formal_limits.GZIP_BYTES, formal_limits.TAR_BYTES + 1024 * 1024)
        self.assertEqual(formal_limits.FILE_COUNT, 4096)
        self.assertEqual(formal_limits.PATH_BYTES, 1024)
        self.assertEqual(formal_limits.EVENT_BYTES, 8 * 1024 * 1024)
        self.assertEqual(formal_limits.CAPTURE_BYTES, 896 * 1024 * 1024)

    def test_encoded_archive_fits_capture_and_post_model_transfer_grace(self):
        encoded_bytes = ((formal_limits.GZIP_BYTES + 2) // 3) * 4
        self.assertLess(encoded_bytes + 2 * formal_limits.EVENT_BYTES,
                        formal_limits.CAPTURE_BYTES)
        required_seconds = (encoded_bytes + formal_limits.ENCODED_LINES + 128 + 128 * 1024 - 1) // (128 * 1024) + 300
        self.assertEqual(formal_limits.POST_MODEL_CAPTURE_SECONDS, required_seconds)
        self.assertEqual(required_seconds, 6797)


if __name__ == '__main__':
    unittest.main()
