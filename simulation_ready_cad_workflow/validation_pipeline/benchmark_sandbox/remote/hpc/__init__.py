"""Public preparation and explicit host execution of the accepted HPC guests."""


def prepare_hpc(spec_path, output_directory, *, planned_runtime=None):
    from .prepare import prepare_hpc as prepare
    return prepare(spec_path, output_directory, planned_runtime=planned_runtime)


def run_prepared(bundle, runtime_profile, *, cancel_event=None, trusted_now=None):
    from .runner import run_prepared as run
    return run(bundle, runtime_profile, cancel_event=cancel_event, trusted_now=trusted_now)
