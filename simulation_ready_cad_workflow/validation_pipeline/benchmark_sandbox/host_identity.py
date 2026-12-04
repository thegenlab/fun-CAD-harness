"""Where an installed runtime profile is valid: one Slurm allocation, or one host outside Slurm."""
import os

LOCAL = 'local'


def selected_host(profile):
    """True when this process runs where the profile was installed for: on the named node, as the named
    non-root user, and inside the named Slurm allocation. A profile whose allocation_id is 'local' is for
    an ordinary machine and is valid only outside any Slurm job."""
    if profile['allocation_id'] == LOCAL:
        allocated = 'SLURM_JOB_ID' not in os.environ
    else:
        allocated = str(os.environ.get('SLURM_JOB_ID')) == str(profile['allocation_id'])
    return (allocated and os.uname().nodename.split('.')[0] == profile['node']
            and os.geteuid() == profile['uid'] and profile['uid'] != 0)
