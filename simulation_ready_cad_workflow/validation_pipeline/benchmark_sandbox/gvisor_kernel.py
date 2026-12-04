"""One gVisor kernel per installation, for a container that refuses the sandbox a /proc of its own.

Such a container (Docker without systempaths=unconfined, a GPU container, Kubernetes without procMount:
Unmasked) covers parts of its /proc, and Linux then refuses every new /proc in it; the sandbox needs one per
task. gVisor (runsc) is a kernel that runs as an ordinary program and starts there without privileges. Inside
it the harness and its sandbox run unchanged, each task with a /proc of its own; the container's processes do
not exist in it.

`bench setup` builds runsc (bench_setup.gvisor_runtime) and writes <home>/gvisor/kernel.json. Each
command of the installation (bin/funcad, bin/funcadbench, bin/funcad-dashboard) enters the installation's
kernel through this program, so that all of them share one kernel, as they share one on a bare machine: file
locks (two `bench run` in one directory) and /proc work across them. The first command starts the kernel, the
last one to leave stops it, so that a kernel never outlives its commands.

The container's files are the kernel's root file system and every change made outside is seen at once
(--file-access=shared). The system directories and the installation's environments are mounted separately
with a cache (exclusive), because the sandbox inspects every file it grants at each start (policy.
validate_mount_contents) and uncached that costs seconds per start; only `bench setup` changes the
environments, and it refuses to while a kernel of the installation runs.

Runs with /usr/bin/python3 -I and nothing but the standard library: it is the first thing a command runs.

    python3 -I gvisor_kernel.py enter HOME PROGRAM [ARGUMENTS...]
    python3 -I gvisor_kernel.py idle HOME        exit 0 when no command of HOME is running (and no kernel)
"""
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

INSIDE = "FUNCAD_GVISOR_KERNEL"     # set in every process the kernel starts: the installation's home
FLAGS = ("--rootless", "--network=host", "--ignore-cgroups", "--overlay2=none", "--file-access=shared",
         "--file-access-mounts=exclusive", "--dcache=300000")


def inside():
    """Whether this process runs in a gVisor kernel."""
    return "gvisor" in os.uname().release


def directory(home):
    """The kernel's files: runsc, its state and control socket, the process files of the commands (their
    environment). Not under <home>/runtime, which every sandbox may read; the home itself is never granted."""
    return Path(home) / "gvisor"


def settings(home):
    return json.loads((directory(home) / "kernel.json").read_text(encoding="utf-8"))


def container_id(home):
    return "funcad-" + hashlib.sha256(str(Path(home)).encode()).hexdigest()[:12]


def runsc(home, config, *arguments, wrapped=True):
    """The runsc command line: under the approved bubblewrap where the host's rule on user namespaces needs it
    (setup decided which, `wrapper`). `exec` needs no namespace of its own and is never wrapped: a signal
    passed on must reach runsc, which passes it to the command, and not end a bubblewrap around it."""
    return [*(config["wrapper"] if wrapped else []), config["runsc"], *FLAGS, "--root", str(directory(home) / "state"),
            *arguments]


def spec(home, config):
    """The kernel's container: the files and network of this container, the user's own uid and gid inside
    (1000 when the container runs as root, which runsc then sees as 1000 too: bench_setup.gvisor_kernel),
    and one process that keeps the kernel alive."""
    uid, gid = config["uid"], config["gid"]
    host_uid, host_gid = (os.getuid(), os.getgid()) if os.geteuid() else (uid, gid)
    mounts = [{"destination": "/proc", "type": "proc", "source": "proc"},
              {"destination": "/dev", "type": "tmpfs", "source": "tmpfs"},
              {"destination": "/dev/shm", "type": "tmpfs", "source": "tmpfs"},
              {"destination": "/sys", "type": "sysfs", "source": "sysfs", "options": ["nosuid", "noexec", "nodev", "ro"]}]
    mounts += [{"destination": path, "type": "bind", "source": path, "options": ["rbind", "rw"]}
               for path in config["cached"] if os.path.isdir(path) and not os.path.islink(path)]
    return {
        "ociVersion": "1.0.0",
        "process": {"user": {"uid": uid, "gid": gid}, "args": config["init"], "cwd": "/",
                    "env": ["PATH=/usr/bin:/bin"], "capabilities": {name: [] for name in
                                                                     ("bounding", "effective", "inheritable", "permitted")},
                    "rlimits": [{"type": "RLIMIT_NOFILE", "hard": 1048576, "soft": 65536}]},
        "root": {"path": "/", "readonly": False},
        "hostname": os.uname().nodename,
        "mounts": mounts,
        "linux": {"namespaces": [{"type": name} for name in ("pid", "ipc", "uts", "mount", "user")],
                  "uidMappings": [{"containerID": uid, "hostID": host_uid, "size": 1}],
                  "gidMappings": [{"containerID": gid, "hostID": host_gid, "size": 1}]},
    }


@contextmanager
def locked(path, mode):
    with open(path, "a") as handle:
        fcntl.flock(handle, mode)
        yield handle


def running(home, config):
    done = subprocess.run(runsc(home, config, "state", container_id(home)), stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True)
    try:
        return done.returncode == 0 and json.loads(done.stdout).get("status") == "running"
    except ValueError:
        return False


def stop(home, config):
    """Remove the kernel, also one a previous container left behind in the state directory."""
    subprocess.run(runsc(home, config, "delete", "--force", container_id(home)),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start(home, config):
    stop(home, config)
    bundle = directory(home) / "bundle"
    bundle.mkdir(mode=0o700, exist_ok=True)
    (bundle / "config.json").write_text(json.dumps(spec(home, config)), encoding="utf-8")
    log = directory(home) / "kernel.log"
    with log.open("w") as stream:
        done = subprocess.run(runsc(home, config, "run", "--detach", "--bundle", str(bundle), container_id(home)),
                              stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    if done.returncode:
        raise SystemExit(f"The gVisor kernel of {home} did not start:\n" + log.read_text()[-2000:])


def execute(home, config, program, arguments):
    """Run one command in the kernel as the user, in this directory and environment; its exit status is
    returned and the signals this process receives are passed on. The environment goes in a private file,
    not on runsc's command line, where the container's other processes could read it."""
    environment = {**os.environ, INSIDE: str(home)}
    process = {"user": {"uid": config["uid"], "gid": config["gid"]}, "args": [program, *arguments],
               "cwd": os.getcwd(), "env": [f"{key}={value}" for key, value in environment.items()],
               "capabilities": {name: [] for name in ("bounding", "effective", "inheritable", "permitted")}}
    with tempfile.NamedTemporaryFile("w", dir=directory(home), prefix="process-", suffix=".json") as stream:
        json.dump(process, stream)
        stream.flush()
        child = subprocess.Popen(runsc(home, config, "exec", "--process", stream.name, container_id(home),
                                       wrapped=False), start_new_session=True)
        # runsc passes each signal it receives on to the command; a terminal's Ctrl-C reaches this process,
        # which is in the terminal's process group, not runsc, which is in a session of its own.
        forward = lambda number, _frame: child.send_signal(number)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGUSR1, signal.SIGUSR2):
            signal.signal(number, forward)
        while True:
            try:
                return child.wait()
            except InterruptedError:
                continue


def enter(home, program, arguments):
    home = Path(home)
    config = settings(home)
    lock = directory(home)
    with locked(lock / "users.lock", fcntl.LOCK_SH) as users:
        with locked(lock / "start.lock", fcntl.LOCK_EX):
            if not running(home, config):
                start(home, config)
        code = execute(home, config, program, arguments)
        fcntl.flock(users, fcntl.LOCK_UN)
        # The last command of the installation stops the kernel; one that starts meanwhile holds the shared
        # lock, and one that arrives later starts a new kernel.
        try:
            fcntl.flock(users, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return code
        with locked(lock / "start.lock", fcntl.LOCK_EX):
            stop(home, config)
    return code


def idle(home):
    """True when no command of the installation is running; the kernel is then stopped, so that `bench setup`
    may change the files it caches."""
    home = Path(home)
    if not (directory(home) / "kernel.json").is_file():
        return True
    with open(directory(home) / "users.lock", "a") as users:
        try:
            fcntl.flock(users, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        with locked(directory(home) / "start.lock", fcntl.LOCK_EX):
            stop(home, settings(home))
    return True


def main(argv):
    if len(argv) >= 3 and argv[0] == "enter":
        return enter(argv[1], argv[2], argv[3:])
    if len(argv) == 2 and argv[0] == "idle":
        return 0 if idle(argv[1]) else 1
    print(__doc__.split("\n\n")[-1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
