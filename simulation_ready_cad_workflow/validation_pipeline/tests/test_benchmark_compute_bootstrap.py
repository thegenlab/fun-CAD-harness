"""Copied-file cache rebinding without running CAD, physics or authored code."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_compute_bootstrap as bootstrap


class ComputeBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / 'source.step'; self.source.write_bytes(b'PUBLIC_SOURCE_BYTES')
        self.sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.prepared = self.root / 'prepared.json'
        self.prepared.write_text(json.dumps({'bodies': [{'source_file': str(self.source), 'source_sha256': self.sha,
            'source_stat': [len(self.source.read_bytes()), 1, 2], 'mass_kg': 3.5}], 'physical_pass': False}))
        self.request = self.root / 'request.json'
        self.request.write_text(json.dumps({'prepared': str(self.prepared), 'step_s': .001}))
        self.config = self.root / 'bootstrap.json'
        self.config.write_text(json.dumps({'command': [sys.executable, '-m', 'synthetic-only', str(self.request)],
            'ready_marker': 'PUBLIC_READY', 'rebind_snapshot_stats': True,
            'derived_root': str(self.root / 'derived'), 'json_inputs': [str(self.request)],
            'allowed_roots': [str(self.root)]}))

    def test_nested_prepared_request_rebinds_only_cache_stats_after_sha_verification(self):
        before = {path: path.read_bytes() for path in (self.request, self.prepared, self.source)}
        with patch.object(bootstrap.os, 'execvpe') as execute, patch.dict(os.environ, {'PUBLIC_ONLY': '1'}, clear=True), redirect_stdout(io.StringIO()) as log:
            bootstrap.main(self.config)
        executed_request = json.loads(Path(execute.call_args.args[1][-1]).read_text())
        executed_prepared = json.loads(Path(executed_request['prepared']).read_text())
        info = self.source.stat()
        self.assertEqual(executed_prepared['bodies'][0]['source_stat'], [info.st_size, info.st_mtime_ns, info.st_ino])
        self.assertEqual(executed_prepared['bodies'][0]['source_sha256'], self.sha)
        self.assertEqual(executed_prepared['bodies'][0]['mass_kg'], 3.5)
        self.assertFalse(executed_prepared['physical_pass'])
        self.assertEqual(executed_request['step_s'], .001)
        self.assertEqual(log.getvalue(), 'PUBLIC_READY\n')
        for path, data in before.items():self.assertEqual(path.read_bytes(), data)
        manifest = json.loads((self.root / 'derived/relocation-manifest.json').read_text())
        self.assertEqual(len(manifest['documents']), 2)
        self.assertEqual(len(manifest['source_stat_rebindings']), 1)
        self.assertEqual(manifest['source_stat_rebindings'][0]['source_sha256'], self.sha)

    def test_changed_source_bytes_cannot_receive_a_new_identity_or_execute(self):
        self.source.write_bytes(b'CHANGED_SOURCE')
        with patch.object(bootstrap.os, 'execvpe') as execute, self.assertRaises(ValueError):
            bootstrap.main(self.config)
        execute.assert_not_called()
        self.assertEqual(json.loads(self.prepared.read_text())['bodies'][0]['source_sha256'], self.sha)


if __name__ == '__main__':
    unittest.main()
