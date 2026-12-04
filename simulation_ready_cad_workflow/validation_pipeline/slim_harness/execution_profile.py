"""Settings that differ between this distribution and the open-source release.

LOCAL_EXECUTION_ALLOWED: whether authored programs may run without the formal sandbox.
DEFAULT_BUDGET_HOURS / DEFAULT_SIMULATION_TIMEOUT_SECONDS: recommended limits for a
new high-tier run when none are given; None keeps the tier table's values.
FLOATING_PART_ADVICE: tell authors about floating parts (floating_parts.py).
"""
LOCAL_EXECUTION_ALLOWED = False
DEFAULT_BUDGET_HOURS = None
DEFAULT_SIMULATION_TIMEOUT_SECONDS = None
FLOATING_PART_ADVICE = False
