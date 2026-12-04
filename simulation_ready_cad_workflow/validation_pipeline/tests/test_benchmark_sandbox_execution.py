"""Deadline and cancellation regressions without starting a workload."""
import subprocess
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ..benchmark_sandbox import execution


class ExecutionTests(unittest.TestCase):
    def test_online_unbounded_requires_explicit_harness_control_and_same_event(self):
        policy = SimpleNamespace(timeout_seconds=None)
        cancel = threading.Event()
        control = execution.HarnessControl(cancel)
        for online in ({'allowed_domains': ['example.invalid']}, {'credential_rules': {'synthetic': True}},
                       {'credential_environment': {'SYNTHETIC': 'fixture'}},
                       {'parent_proxy_environment': {'HTTPS_PROXY': 'http://127.0.0.1:1'}},
                       {'proxy_runtime': {}}):
            with self.subTest(online=online):
                with self.assertRaises(ValueError):
                    execution.require_offline_if_unbounded(policy, cancel_event=cancel, **online)
                execution.require_offline_if_unbounded(policy, harness_control=control, cancel_event=cancel, **online)
                with self.assertRaises(ValueError):
                    execution.require_offline_if_unbounded(policy, harness_control=control,
                        cancel_event=threading.Event(), **online)

    def test_public_values_cannot_select_trusted_harness_control(self):
        cancel = threading.Event()
        for value in (None, True, {}, {'timer_owner': 'harness', 'cancel_event': cancel},
                      SimpleNamespace(contract_version=True, timer_owner='harness', cancel_event=cancel),
                      SimpleNamespace(contract_version=1, timer_owner='model', cancel_event=cancel)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                execution.validate_harness_control(value, cancel)
        with self.assertRaises(ValueError):
            execution.HarnessControl(None)

    def test_finite_online_and_unbounded_offline_keep_existing_behavior(self):
        execution.require_offline_if_unbounded(SimpleNamespace(timeout_seconds=1), allowed_domains=['example.invalid'])
        execution.require_offline_if_unbounded(SimpleNamespace(timeout_seconds=None))
        self.assertEqual(execution.timer_owner(1), 'sandbox_smoke')
        self.assertEqual(execution.timer_owner(1, execution.HarnessControl(threading.Event())), 'sandbox_smoke')
        self.assertEqual(execution.timer_owner(None), 'offline_caller')
        self.assertEqual(execution.timer_owner(None, execution.HarnessControl(threading.Event())), 'harness')

    def test_startup_ready_removes_only_startup_deadline(self):
        now = [10.0]
        guard = execution.StartupGuard(2, lambda stream, line: stream == 'stdout' and line == 'TRUSTED_READY\n')
        cancel = threading.Event()
        with patch.object(execution.time, 'monotonic', side_effect=lambda: now[0]):
            guard.start()
            guard.observe('stderr', b'TRUSTED_READY\n')
            guard.observe('stdout', b'TRUSTED_')
            self.assertFalse(guard.ready)
            guard.observe('stdout', b'READY\n')
            now[0] = 100000
            self.assertTrue(guard.ready)
            self.assertIsNone(execution.stop_status(None, cancel, startup_guard=guard))
            self.assertEqual(execution.stop_status(12, cancel, startup_guard=guard), 'timeout')
            cancel.set()
            self.assertEqual(execution.stop_status(None, cancel, startup_guard=guard), 'cancelled')
        self.assertEqual(guard.snapshot(), {'timeout_seconds': 2, 'started': True, 'ready': True, 'scope': 'startup_only'})

    def test_expired_startup_cannot_be_revived_by_a_late_marker(self):
        now = [10.0]
        guard = execution.StartupGuard(2, lambda *_: True)
        with patch.object(execution.time, 'monotonic', side_effect=lambda: now[0]):
            guard.start()
            now[0] = 12
            guard.observe('stdout', b'late\n')
            self.assertFalse(guard.ready)
            self.assertEqual(execution.stop_status(None, startup_guard=guard), 'startup_timeout')
            with self.assertRaises(ValueError):
                guard.start()

    def test_startup_remains_bounded_after_output_pipes_close(self):
        now = [10.0]
        guard = execution.StartupGuard(2, lambda *_: False)
        process = Mock()
        process.poll.return_value = None
        def wait(*, timeout):
            now[0] = 12
            raise subprocess.TimeoutExpired('fixture', timeout)
        process.wait.side_effect = wait
        with patch.object(execution.time, 'monotonic', side_effect=lambda: now[0]):
            guard.start()
            self.assertEqual(execution.wait_for_exit(process, None, startup_guard=guard), 'startup_timeout')
        process.wait.assert_called_once()

    def test_startup_guard_rejects_invalid_bounds_and_unstarted_observation(self):
        for value in (None, True, 0, -1, float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                execution.StartupGuard(value, lambda *_: True)
        with self.assertRaises(ValueError):
            execution.StartupGuard(1, None)
        with self.assertRaises(ValueError):
            execution.StartupGuard(1, lambda *_: True).observe('stdout', b'ready\n')

    def test_pending_release_holds_both_payload_and_eof_after_bootstrap(self):
        for payload in (b"task input", b""):
            with self.subTest(payload=payload):
                release = threading.Event()
                delivery = execution.StdinDelivery(payload, release)
                self.assertEqual(bytes(delivery.chunk()), b"1")
                delivery.consume(1)
                self.assertIsNone(delivery.chunk())
                self.assertFalse(delivery.released)
                release.set()
                self.assertEqual(bytes(delivery.chunk()), payload)
                self.assertTrue(delivery.released)

    def test_release_is_per_call_and_partial_delivery_cannot_be_revoked(self):
        first, second = threading.Event(), threading.Event()
        a = execution.StdinDelivery(b"abcdef", first)
        b = execution.StdinDelivery(b"second", second)
        a.consume(1); b.consume(1)
        first.set()
        self.assertEqual(bytes(a.chunk()), b"abcdef")
        a.consume(2)
        first.clear()
        self.assertEqual(bytes(a.chunk()), b"cdef")
        self.assertIsNone(b.chunk())
        a.consume(4)
        self.assertEqual(bytes(a.chunk()), b"")

    def test_default_delivery_keeps_original_bootstrap_and_payload(self):
        delivery = execution.StdinDelivery(b"payload")
        self.assertEqual(bytes(delivery.chunk()), b"1")
        delivery.consume(1)
        self.assertEqual(bytes(delivery.chunk()), b"payload")
        delivery.consume(7)
        self.assertEqual(bytes(delivery.chunk()), b"")

    def test_unbounded_wait_after_closed_pipes_still_observes_cancellation(self):
        cancel = threading.Event()
        process = Mock()
        process.poll.return_value = None

        def wait(*, timeout):
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, .05)
            cancel.set()
            raise subprocess.TimeoutExpired("fixture", timeout)

        process.wait.side_effect = wait
        self.assertEqual(execution.wait_for_exit(process, None, cancel), "cancelled")
        process.wait.assert_called_once()

    def test_finite_wait_after_closed_pipes_retains_its_deadline(self):
        now = [10.0]
        process = Mock()
        process.poll.return_value = None

        def wait(*, timeout):
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, .05)
            now[0] = 10.2
            raise subprocess.TimeoutExpired("fixture", timeout)

        process.wait.side_effect = wait
        with patch.object(execution.time, "monotonic", side_effect=lambda: now[0]):
            self.assertEqual(execution.wait_for_exit(process, 10.1), "timeout")
        process.wait.assert_called_once()

    def test_natural_exit_needs_no_artificial_wall_deadline(self):
        process = Mock()
        process.poll.side_effect = [None, 0]
        self.assertIsNone(execution.wait_for_exit(process, None))
        process.wait.assert_called_once_with(timeout=.05)

    def test_cancellation_is_per_call_and_never_relabels_timeout_as_success(self):
        first, second = threading.Event(), threading.Event()
        first.set()
        self.assertEqual(execution.stop_status(None, first), "cancelled")
        self.assertIsNone(execution.stop_status(None, second))
        with patch.object(execution.time, "monotonic", return_value=100):
            self.assertEqual(execution.stop_status(99, second), "timeout")
            self.assertEqual(execution.command_deadline(300), 400)
            self.assertIsNone(execution.command_deadline(None))


if __name__ == "__main__":
    unittest.main()
