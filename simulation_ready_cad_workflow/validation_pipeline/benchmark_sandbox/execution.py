"""Per-launch wall deadlines and cooperative cancellation for maintained backends."""
from __future__ import annotations

import math
import os
import selectors
import subprocess
import time


POLL_SECONDS = 0.05


class HarnessControl:
    """Trusted caller control; never loaded from a public task document."""

    contract_version = 1
    timer_owner = "harness"

    def __init__(self, cancel_event):
        self.cancel_event = cancel_event
        validate_harness_control(self, cancel_event)


def validate_harness_control(control, cancel_event):
    # Isolated, pinned adapter packages have different Python class identities.
    if (type(getattr(control, "contract_version", None)) is not int or control.contract_version != 1
            or getattr(control, "timer_owner", None) != "harness"
            or cancel_event is None or getattr(control, "cancel_event", None) is not cancel_event
            or not all(callable(getattr(cancel_event, name, None)) for name in ("is_set", "set", "wait"))):
        raise ValueError("Harness timing requires explicit trusted control and the same caller-owned cancellation Event")
    return control


def timer_owner(timeout_seconds, harness_control=None):
    return "sandbox_smoke" if timeout_seconds is not None else "harness" if harness_control is not None else "offline_caller"


class StartupGuard:
    """One finite readiness wait, disabled once a trusted source reports ready."""

    def __init__(self, timeout_seconds, ready_when):
        if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or timeout_seconds <= 0 or not callable(ready_when)):
            raise ValueError("A positive finite startup bound and trusted readiness predicate are required")
        self.timeout_seconds = timeout_seconds
        self.ready_when = ready_when
        self.deadline = None
        self.started = False
        self.ready = False
        self.pending = {}

    def start(self):
        if self.started:
            raise ValueError("A startup guard belongs to one launch")
        self.started = True
        self.deadline = time.monotonic() + self.timeout_seconds

    def observe(self, stream, data):
        if not self.started:
            raise ValueError("Startup observation requires a started guard")
        if self.ready or self.status() is not None:
            return
        pending = self.pending.get(stream, b"") + data
        lines = pending.split(b"\n")
        self.pending[stream] = lines.pop()
        for line in lines:
            if self.ready_when(stream, (line + b"\n").decode("utf-8", errors="replace")) is True:
                self.ready = True
                self.pending.clear()
                break

    def status(self):
        if self.started and not self.ready and time.monotonic() >= self.deadline:
            return "startup_timeout"
        return None

    def snapshot(self):
        return {"timeout_seconds": self.timeout_seconds, "started": self.started, "ready": self.ready,
                "scope": "startup_only"}


class StdinDelivery:
    """Release the trusted bootstrap immediately, then optionally hold input/EOF.

    A trusted controller may keep a stock client's prompt pending while its
    startup completes. The event is an input-delivery control, not an attestation
    of authentication or isolation. Once released, delivery cannot be revoked.
    """

    def __init__(self, data=None, release_event=None):
        if data is not None and not isinstance(data, bytes):
            raise TypeError("input_data must be bytes or None")
        if release_event is not None and not callable(getattr(release_event, "is_set", None)):
            raise TypeError("input_release_event must expose is_set()")
        self._data = data or b""
        self._event = release_event
        self._pending = memoryview(b"1")
        self._bootstrap = True
        self.released = False

    def chunk(self):
        if self._bootstrap:
            return self._pending
        if not self.released:
            if self._event is not None and not self._event.is_set():
                return None
            self.released = True
            self._pending = memoryview(self._data)
        return self._pending

    def consume(self, count):
        if not 0 <= count <= len(self._pending):
            raise ValueError("Invalid stdin write count")
        self._pending = self._pending[count:]
        if self._bootstrap and not self._pending:
            self._bootstrap = False

    def sync(self, selector, stream):
        """Avoid polling a writable pipe while the trusted release is pending."""
        if stream.closed:
            return
        chunk = self.chunk()
        registered = stream in selector.get_map()
        if chunk is None or not chunk:
            if registered:
                selector.unregister(stream)
            if chunk is not None:
                stream.close()
        elif not registered:
            selector.register(stream, selectors.EVENT_WRITE, "stdin")

    def write(self, selector, stream):
        chunk = self.chunk()
        if chunk:
            try:
                self.consume(os.write(stream.fileno(), chunk[:65536]))
            except BrokenPipeError:
                selector.unregister(stream)
                stream.close()
                return
            except BlockingIOError:
                return
        self.sync(selector, stream)


def require_offline_if_unbounded(policy, *, allowed_domains=(), credential_rules=None,
                                credential_environment=None, parent_proxy_environment=None,
                                proxy_runtime=None, harness_control=None, cancel_event=None):
    if harness_control is not None:
        validate_harness_control(harness_control, cancel_event)
    if policy.timeout_seconds is None and (proxy_runtime is not None or any((
            allowed_domains, credential_rules, credential_environment, parent_proxy_environment))):
        if harness_control is None:
            raise ValueError("timeout_seconds null is supported only for offline commands or explicit Harness cancellation control")


def command_deadline(timeout_seconds):
    return None if timeout_seconds is None else time.monotonic() + timeout_seconds


def stop_status(deadline, cancel_event=None, *, startup_guard=None):
    if cancel_event is not None and cancel_event.is_set():
        return "cancelled"
    if startup_guard is not None:
        startup_status = startup_guard.status()
        if startup_status is not None:
            return startup_status
    if deadline is not None and time.monotonic() >= deadline:
        return "timeout"
    return None


def poll_seconds(deadline):
    return POLL_SECONDS if deadline is None else min(POLL_SECONDS, max(0, deadline - time.monotonic()))


def wait_for_exit(process, deadline, cancel_event=None, *, startup_guard=None):
    """Keep cancellation responsive when a running child has closed both pipes."""
    while process.poll() is None:
        status = stop_status(deadline, cancel_event, startup_guard=startup_guard)
        if status is not None:
            return status
        try:
            process.wait(timeout=poll_seconds(deadline))
        except subprocess.TimeoutExpired:
            pass
    return None
