"""Exercise real inherited pipes and owned subprocess cleanup on Linux."""
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest


@unittest.skipUnless(sys.platform.startswith('linux'), 'The guest serial adapter runs on Linux')
class FormalSerialCaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.helper = Path(__file__).resolve().parents[1] / 'benchmark_sandbox/serial_capture.py'

    def wait_for(self, predicate):
        deadline = time.monotonic() + 8
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail('Owned child did not reach the expected checkpoint')
            time.sleep(0.01)

    def launch(self, name, child_code, cap, *, existing=False):
        root = self.root / name
        root.mkdir()
        spool = root / 'formal-serial.log'
        pid_file = root / 'child.pid'
        state = root / 'parent-state.json'
        if existing:
            spool.write_bytes(b'RETAINED_OLD_OUTPUT')
        code = ('import os,sys,time,signal\nfrom pathlib import Path\n'
                + f'Path({str(pid_file)!r}).write_text(str(os.getpid()))\n' + child_code)
        command = [sys.executable, '-u', '-c', code]
        wrapper = f'''
import importlib.util,json,os,resource,signal,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('owned_serial_capture',{str(self.helper)!r})
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
before_limit=resource.getrlimit(resource.RLIMIT_FSIZE)
before_handler=signal.getsignal(signal.SIGTERM)
before_blocking=os.get_blocking(sys.stdout.fileno())
try:
    result=module.run_spooled({command!r},{str(spool)!r},capture_limit_bytes={cap})
finally:
    Path({str(state)!r}).write_text(json.dumps({{
        'parent_limit_unchanged':before_limit==resource.getrlimit(resource.RLIMIT_FSIZE),
        'term_handler_restored':before_handler==signal.getsignal(signal.SIGTERM),
        'stdout_mode_restored':before_blocking==os.get_blocking(sys.stdout.fileno())}}))
raise SystemExit(result)
'''
        process = subprocess.Popen([sys.executable, '-u', '-c', wrapper],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(self.cleanup_owned, process, pid_file)
        return process, spool, pid_file, state

    def cleanup_owned(self, process, pid_file):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                if pid_file.exists():
                    try:
                        os.kill(int(pid_file.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.kill()
                process.wait(timeout=4)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    def assert_child_gone(self, pid_file):
        pid = int(pid_file.read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def assert_parent_restored(self, state):
        self.assertEqual(json.loads(state.read_text()), {
            'parent_limit_unchanged': True, 'term_handler_restored': True, 'stdout_mode_restored': True})

    def test_nonblocking_child_slow_pipe_preserves_every_byte_and_inherited_input(self):
        prefix = b'OWN_STDIN\n'
        payload = bytes(range(256)) * 4096
        code = ("input_data=sys.stdin.buffer.read()\n"
                "os.set_blocking(1,False)\n"
                "os.write(2,b'OWN_STDERR\\n')\n"
                "data=input_data+bytes(range(256))*4096\n"
                "assert os.write(1,data)==len(data)\n")
        process, spool, pid, state = self.launch('slow', code, len(prefix) + len(payload) + 100)
        process.stdin.write(prefix)
        process.stdin.close()
        self.wait_for(lambda: spool.exists() and spool.stat().st_size == len(prefix) + len(payload))
        self.assertEqual(stat.S_IMODE(spool.stat().st_mode), 0o600)
        self.assertIsNone(process.poll())
        output = []
        while True:
            block = process.stdout.read(4096)
            if not block:
                break
            output.append(block)
            time.sleep(0.001)
        self.assertEqual(process.wait(timeout=8), 0)
        self.assertEqual(b''.join(output), prefix + payload)
        self.assertEqual(spool.read_bytes(), prefix + payload)
        self.assertEqual(process.stderr.read(), b'OWN_STDERR\n')
        self.assert_child_gone(pid)
        self.assert_parent_restored(state)

    def test_exact_cap_is_valid_and_parent_file_limit_is_unchanged(self):
        process, spool, pid, state = self.launch('exact', "os.write(1,b'A'*8192)\n", 8192)
        stdout, stderr = process.communicate(timeout=8)
        self.assertEqual(process.returncode, 0, stderr)
        self.assertEqual(stdout, b'A' * 8192)
        self.assertEqual(spool.read_bytes(), stdout)
        self.assert_child_gone(pid)
        self.assert_parent_restored(state)

    def test_overflow_is_detected_while_downstream_is_blocked(self):
        cap = 1024 * 1024
        code = ("os.write(1,b'A'*131072)\ntime.sleep(.2)\n"
                "try:\n    os.write(1,b'B'*1048576)\nexcept OSError:\n    pass\n"
                "time.sleep(60)\n")
        process, spool, pid, state = self.launch('overflow', code, cap)
        process.stdin.close()
        self.assertNotEqual(process.wait(timeout=8), 0)
        self.assertEqual(spool.stat().st_size, cap + 1)
        self.assertIn(b'Canonical serial file exceeds its capture bound', process.stderr.read())
        self.assertLessEqual(len(process.stdout.read()), cap)
        self.assert_child_gone(pid)
        self.assert_parent_restored(state)

    def test_broken_downstream_keeps_spool_and_cleans_only_owned_child(self):
        code = "os.write(1,b'A'*65536)\nwhile True:\n    os.write(1,b'B'*4096)\n    time.sleep(.01)\n"
        process, spool, pid, state = self.launch('broken', code, 1024 * 1024)
        process.stdin.close()
        self.wait_for(lambda: pid.exists() and spool.exists() and spool.stat().st_size > 0)
        process.stdout.close()
        self.assertNotEqual(process.wait(timeout=8), 0)
        self.assertGreater(spool.stat().st_size, 0)
        self.assertEqual(stat.S_IMODE(spool.stat().st_mode), 0o600)
        self.assert_child_gone(pid)
        self.assert_parent_restored(state)

    def test_signals_clean_owned_child_and_restore_parent_state(self):
        for selected in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signal=selected):
                process, spool, pid, state = self.launch(str(selected), 'time.sleep(60)\n', 8192)
                self.wait_for(pid.exists)
                process.send_signal(selected)
                self.assertNotEqual(process.wait(timeout=8), 0)
                self.assert_child_gone(pid)
                self.assertTrue(spool.exists())
                self.assert_parent_restored(state)

    def test_existing_canonical_output_is_never_overwritten(self):
        process, spool, pid, state = self.launch('existing', "os.write(1,b'NEW')\n", 8192, existing=True)
        _, stderr = process.communicate(timeout=8)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn(b'FileExistsError', stderr)
        self.assertEqual(spool.read_bytes(), b'RETAINED_OLD_OUTPUT')
        self.assertFalse(pid.exists())
        self.assert_parent_restored(state)


if __name__ == '__main__':
    unittest.main()
