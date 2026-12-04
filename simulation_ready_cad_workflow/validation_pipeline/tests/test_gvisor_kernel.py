"""The installation's gVisor kernel: started by the first command, entered by each, stopped by the last; no
gVisor here, a stand-in runsc records what it is asked."""
import json
import os
import signal
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import gvisor_kernel

# A runsc that keeps the kernel's state in a file, records each subcommand, and runs an exec'd command's
# process file through `cat` so that the test can read it; the exit status of an exec is 7.
RUNSC = r"""#!/bin/sh
for a in "$@"; do case "$a" in state|run|delete|exec) sub=$a;; esac; done
echo "$sub${WRAPPED:+-wrapped}" >> "$LOG"
case "$sub" in
  state) [ -f "$STATE" ] && echo '{"status": "running"}' || exit 1;;
  run) touch "$STATE";;
  delete) rm -f "$STATE";;
  exec) for a in "$@"; do [ "$prev" = --process ] && cp "$a" "$PROCESS"; prev=$a; done
        [ -n "$SLOW" ] && { trap 'echo interrupted >> "$LOG"; exit 3' INT; sleep 30 & wait; }; exit 7;;
esac
"""


class Kernel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / "home"
        runsc = self.root / "runsc"
        runsc.write_text(RUNSC)
        runsc.chmod(0o755)
        gvisor_kernel.directory(self.home).mkdir(parents=True)
        self.config = {"runsc": str(runsc), "wrapper": [], "uid": 1000, "gid": 1000, "init": ["/bin/sleep", "infinity"],
                       "cached": [str(self.root), str(self.root / "absent"), "/bin" if os.path.islink("/bin") else "/nonexistent"]}
        (gvisor_kernel.directory(self.home) / "kernel.json").write_text(json.dumps(self.config))
        self.environment = {**os.environ, "LOG": str(self.root / "log"), "STATE": str(self.root / "state"),
                            "PROCESS": str(self.root / "process.json"), "SECRET_TOKEN": "s3cret"}

    def enter(self, *command):
        return subprocess.run([sys.executable, "-I", gvisor_kernel.__file__, "enter", str(self.home), *command],
                              env=self.environment, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=60)

    def test_a_command_starts_the_kernel_runs_in_it_and_the_last_one_stops_it(self):
        done = self.enter("/bin/true", "an argument")
        self.assertEqual(done.returncode, 7, done.stdout)                  # the command's own exit status
        self.assertEqual((self.root / "log").read_text().split(), ["state", "delete", "run", "exec", "delete"])
        self.assertFalse((self.root / "state").exists())
        process = json.loads((self.root / "process.json").read_text())
        self.assertEqual((process["args"], process["cwd"], process["user"]), (["/bin/true", "an argument"],
                                                                               str(self.root), {"uid": 1000, "gid": 1000}))
        environment = dict(entry.split("=", 1) for entry in process["env"])
        self.assertEqual((environment["SECRET_TOKEN"], environment[gvisor_kernel.INSIDE]), ("s3cret", str(self.home)))
        # The environment travels in a private file, not on the command line, and the file is gone afterwards.
        self.assertEqual(list(gvisor_kernel.directory(self.home).glob("process-*")), [])

    def test_a_running_kernel_is_entered_and_kept_while_another_command_uses_it(self):
        (self.root / "state").touch()
        with open(gvisor_kernel.directory(self.home) / "users.lock", "a") as other:
            import fcntl
            fcntl.flock(other, fcntl.LOCK_SH)          # another command of the installation is running
            self.assertEqual(self.enter("/bin/true").returncode, 7)
            with patch.dict("os.environ", self.environment):
                self.assertFalse(gvisor_kernel.idle(self.home))
        self.assertEqual((self.root / "log").read_text().split(), ["state", "exec"])
        self.assertTrue((self.root / "state").exists())
        with patch.dict("os.environ", self.environment):
            self.assertTrue(gvisor_kernel.idle(self.home))     # and once it has ended, setup may proceed
        self.assertFalse((self.root / "state").exists())

    def test_a_wrapper_starts_and_stops_the_kernel_and_a_signal_reaches_the_command(self):
        self.config["wrapper"] = ["/usr/bin/env", "WRAPPED=1"]
        (gvisor_kernel.directory(self.home) / "kernel.json").write_text(json.dumps(self.config))
        self.environment["SLOW"] = "1"
        process = subprocess.Popen([sys.executable, "-I", gvisor_kernel.__file__, "enter", str(self.home), "/bin/true"],
                                   env=self.environment, cwd=self.root)
        for _ in range(100):
            if "exec" in (self.root / "log").read_text() if (self.root / "log").exists() else "":
                break
            time.sleep(0.1)
        time.sleep(0.3)
        process.send_signal(signal.SIGINT)              # as a terminal's Ctrl-C reaches the command's launcher
        self.assertEqual(process.wait(timeout=30), 3)   # the command's own status after it handled the signal
        self.assertEqual((self.root / "log").read_text().split(),
                         ["state-wrapped", "delete-wrapped", "run-wrapped", "exec", "interrupted", "delete-wrapped"])

    def test_the_kernels_container_is_this_containers_files_and_never_root_inside(self):
        spec = gvisor_kernel.spec(self.home, self.config)
        self.assertEqual(spec["root"], {"path": "/", "readonly": False})
        cached = [mount["destination"] for mount in spec["mounts"] if mount["type"] == "bind"]
        self.assertEqual(cached, [str(self.root)])        # missing directories and symbolic links are not mounted
        self.assertEqual(spec["linux"]["uidMappings"], [{"containerID": 1000, "hostID": os.getuid(), "size": 1}])
        self.assertEqual(spec["process"]["user"], {"uid": 1000, "gid": 1000})
        self.assertNotIn("network", [row["type"] for row in spec["linux"]["namespaces"]])   # the container's network
        self.assertEqual(spec["hostname"], os.uname().nodename)   # the installation is tied to the host name
        # A container that runs as root: runsc runs as user 1000 of bubblewrap's namespace, and maps that one.
        with patch("os.geteuid", return_value=0), patch("os.getuid", return_value=0):
            spec = gvisor_kernel.spec(self.home, self.config)
        self.assertEqual(spec["linux"]["uidMappings"], [{"containerID": 1000, "hostID": 1000, "size": 1}])


if __name__ == "__main__":
    unittest.main()
