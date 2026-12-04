"""A runtime profile is valid in its Slurm allocation, or (allocation_id 'local') on its host outside Slurm."""
import os
import unittest
from unittest.mock import patch

from ..benchmark_sandbox.host_identity import selected_host


class SelectedHostTests(unittest.TestCase):
    def profile(self, **changes):
        return {"allocation_id": "local", "node": os.uname().nodename.split(".")[0], "uid": os.geteuid(), **changes}

    def environment(self, job):
        environment = {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}
        if job is not None:
            environment["SLURM_JOB_ID"] = job
        return patch.dict("os.environ", environment, clear=True)

    def test_a_local_profile_is_valid_outside_slurm_only(self):
        with self.environment(None):
            self.assertTrue(selected_host(self.profile()))
            self.assertFalse(selected_host(self.profile(allocation_id="4242")))
        with self.environment("4242"):
            self.assertFalse(selected_host(self.profile()))

    def test_an_allocation_profile_is_valid_in_that_job_only(self):
        with self.environment("4242"):
            self.assertTrue(selected_host(self.profile(allocation_id="4242")))
            self.assertTrue(selected_host(self.profile(allocation_id=4242)))
            self.assertFalse(selected_host(self.profile(allocation_id="4243")))

    def test_another_node_or_user_or_root_is_refused(self):
        with self.environment(None):
            self.assertFalse(selected_host(self.profile(node="elsewhere")))
            self.assertFalse(selected_host(self.profile(uid=os.geteuid() + 1)))
        with self.environment(None), patch("os.geteuid", return_value=0):
            self.assertFalse(selected_host(self.profile(uid=0)))


if __name__ == "__main__":
    unittest.main()
