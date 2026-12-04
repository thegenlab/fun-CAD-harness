"""Actual capture statements must expose public progress before file close."""
import ast
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ..benchmark_sandbox import nsjail, srt
from ..benchmark_sandbox.policy import Mount, Policy
from ..benchmark_sandbox.runner import MAX_CAPTURE_BYTES, MAX_CAPTURE_LIMIT_BYTES, validate_capture_limit


def capture_statements(function):
    tree = ast.parse(inspect.getsource(function))
    matches = []
    for parent in ast.walk(tree):
        for _, body in ast.iter_fields(parent):
            if not isinstance(body, list):
                continue
            for index, node in enumerate(body):
                if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                    continue
                method = node.value.func
                if (isinstance(method, ast.Attribute) and method.attr == 'write'
                        and isinstance(method.value, ast.Attribute) and method.value.attr == 'data'
                        and isinstance(method.value.value, ast.Name) and method.value.value.id == 'key'):
                    matches.append(body[index:index + 2])
    if len(matches) != 1 or len(matches[0]) != 2:
        raise AssertionError('The maintained capture write point is no longer unique')
    return compile(ast.Module(body=matches[0], type_ignores=[]), '<actual-capture-statements>', 'exec')


class CaptureVisibilityTests(unittest.TestCase):
    def test_trusted_capacity_override_does_not_change_default_or_maximum(self):
        self.assertEqual(MAX_CAPTURE_BYTES, 2 * 1024 * 1024)
        for function in (srt.run_srt, nsjail.run_nsjail):
            self.assertEqual(inspect.signature(function).parameters['capture_limit_bytes'].default, MAX_CAPTURE_BYTES)
        self.assertEqual(validate_capture_limit(MAX_CAPTURE_LIMIT_BYTES), 256 * 1024 * 1024)
        for value in (None, True, False, 0, -1, 1.5, float('nan'), float('inf'), MAX_CAPTURE_LIMIT_BYTES + 1, '4096'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_capture_limit(value)

    def test_capture_limit_rejected_before_any_runtime_or_evidence_creation(self):
        calls = ((srt.run_srt, {'node_executable': '/unused/node', 'srt_entrypoint': '/unused/srt', 'tini_executable': '/unused/tini'}),
                 (nsjail.run_nsjail, {'nsjail_executable': '/unused/nsjail', 'tini_executable': '/unused/tini'}))
        for function, arguments in calls:
            with self.subTest(backend=function.__name__), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / 'not-created'
                with self.assertRaisesRegex(ValueError, 'capture_limit_bytes'):
                    function(None, ['/bin/true'], output, capture_limit_bytes=MAX_CAPTURE_LIMIT_BYTES + 1, **arguments)
                self.assertFalse(output.exists())

    def test_explicit_capacity_recorded_even_when_runtime_unavailable(self):
        calls = ((srt, srt.run_srt, {'node_executable': '/unused/node', 'srt_entrypoint': '/unused/srt', 'tini_executable': '/unused/tini'}),
                 (nsjail, nsjail.run_nsjail, {'nsjail_executable': '/unused/nsjail', 'tini_executable': '/unused/tini'}))
        for module, function, arguments in calls:
            with self.subTest(backend=function.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve(); work = root / 'work'; work.mkdir()
                policy = Policy((Mount(work, str(work), 'write'),), str(work), {}, 1)
                with mock.patch.object(module.platform, 'system', return_value='Unavailable-fixture'):
                    result = function(policy, ['/bin/true'], root / 'output', capture_limit_bytes=MAX_CAPTURE_LIMIT_BYTES, **arguments)
                self.assertEqual(result['capture_limit_bytes'], MAX_CAPTURE_LIMIT_BYTES)
                self.assertEqual(json.loads((root / 'output/result.json').read_text())['capture_limit_bytes'], MAX_CAPTURE_LIMIT_BYTES)
                self.assertEqual(result['status'], 'launch_failed')

    def test_explicit_capture_can_exceed_the_unchanged_two_mib_default(self):
        data = b'x' * (MAX_CAPTURE_BYTES + 1024)
        for function in (srt.run_srt, nsjail.run_nsjail):
            with self.subTest(backend=function.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'stdout.log'
                with path.open('wb', buffering=4 * 1024 * 1024) as stream:
                    exec(capture_statements(function), {'key': SimpleNamespace(data=stream), 'stdout': stream,
                        'data': data, 'captured': 0, 'capture_limit_bytes': 4 * 1024 * 1024})
                    self.assertEqual(path.read_bytes(), data)
                    self.assertFalse(stream.closed)

    def test_public_stdout_visible_before_close_with_four_mib_buffer(self):
        for function in (srt.run_srt, nsjail.run_nsjail):
            with self.subTest(backend=function.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'public-stdout.log'
                record = b'PUBLIC_PROGRESS={"sequence":1}\n'
                with path.open('wb', buffering=4 * 1024 * 1024) as stream:
                    stream.write(b'PUBLIC_PREFIX\n')
                    self.assertEqual(path.read_bytes(), b'')
                    exec(capture_statements(function), {'key': SimpleNamespace(data=stream), 'stdout': stream,
                        'data': record, 'captured': 0, 'capture_limit_bytes': 2 * 1024 * 1024})
                    self.assertEqual(path.read_bytes(), b'PUBLIC_PREFIX\n' + record)
                    self.assertFalse(stream.closed)

    def test_other_stream_keeps_existing_buffering_and_capture_byte_limit(self):
        for function in (srt.run_srt, nsjail.run_nsjail):
            with self.subTest(backend=function.__name__), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'stderr.log'
                with path.open('wb', buffering=4 * 1024 * 1024) as stream:
                    exec(capture_statements(function), {'key': SimpleNamespace(data=stream), 'stdout': object(),
                        'data': b'PUBLIC_RECORD', 'captured': 3, 'capture_limit_bytes': 7})
                    self.assertEqual(path.read_bytes(), b'')
                self.assertEqual(path.read_bytes(), b'PUBL')


if __name__ == '__main__':
    unittest.main()
