"""Select the formal sandbox or local execution for agent turns and authored programs.

Native Windows without a sandbox configuration runs free creation locally.
Other hosts use the installed formal sandbox. A distribution without it
retains its execution profile's local-execution policy.
"""
from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path

from . import execution_profile, host_mode

_FORMAL_COMPUTE = __package__.rsplit('.', 1)[0] + '.benchmark_sandbox.formal_compute'
CONTAINER_ENV = 'SIMREADY_CONTAINER_ISOLATION'


def formal_sandbox_required(workspace=None):
    if host_mode.unsandboxed(workspace):
        return False
    if find_spec(_FORMAL_COMPUTE) is not None:
        return True
    if host_mode.native_windows() or not execution_profile.LOCAL_EXECUTION_ALLOWED:
        from ..runtime.bounded_subprocess import BoundedSubprocessError
        raise BoundedSubprocessError('FORMAL_SANDBOX_CONFIGURATION',
                                     'The formal sandbox is not installed and local execution is not allowed')
    return False


def mode(workspace=None):
    """Recorded execution mode: formal, container or local."""
    if formal_sandbox_required(workspace):
        return 'formal'
    return 'container' if not host_mode.native_windows() and os.environ.get(CONTAINER_ENV) == '1' else 'local'


def run_compute(command, *, workspace, project, inputs, outputs, timeout_seconds,
                max_rss_bytes='auto', max_output_bytes=16 * 1024 * 1024, env=None,
                input_bytes=b'', cwd=None, experimental_no_timeout=False, runner=None):
    if host_mode.native_windows():
        from .modes import check_run_host
        check_run_host(workspace, project=project)
    if formal_sandbox_required(workspace):
        from ..benchmark_sandbox.formal_compute import run_compute as run_formal
        return run_formal(command, workspace=workspace, project=project, inputs=inputs, outputs=outputs,
                          timeout_seconds=timeout_seconds, max_rss_bytes=max_rss_bytes,
                          max_output_bytes=max_output_bytes, env=env, input_bytes=input_bytes, cwd=cwd,
                          experimental_no_timeout=experimental_no_timeout, runner=runner)
    from ..runtime.bounded_subprocess import run_bounded_subprocess
    return (runner or run_bounded_subprocess)(
        command, timeout_seconds=timeout_seconds, max_rss_bytes=max_rss_bytes,
        max_output_bytes=max_output_bytes, env=env, cwd=cwd or Path(workspace).resolve(),
        input_bytes=input_bytes, experimental_no_timeout=experimental_no_timeout)


def geometry_inputs(scene, workspace=None):
    if formal_sandbox_required(workspace):
        from ..benchmark_sandbox.formal_compute import geometry_inputs as formal_inputs
        return formal_inputs(scene)
    # Local launches have no data grants to declare.
    return []
