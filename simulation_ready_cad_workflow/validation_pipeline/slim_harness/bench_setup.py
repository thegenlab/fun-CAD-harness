"""`bench setup` and `bench doctor`: install and check FunCAD-Harness on Linux, WSL2 or native Windows.

    bench setup [-a AGENT] [--account PATH] [--api-base URL --api-key-file FILE] [--home DIR]
    bench doctor [--home DIR] [--quick]

Everything is installed from public sources under one directory (default ~/.funcad, or $FUNCAD_HOME):

    envs/cad, envs/chrono      the CAD and PyChrono environments (the repository's environment files)
    envs/tools                 node, tini, socat, bubblewrap, ripgrep, patch (conda-forge)
    runtime/srt                the pinned sandbox-runtime with the reviewed patches
    gvisor/                    where a container refuses a new /proc: runsc, built here, and its kernel's
                               state; outside runtime/, which every sandbox may read
    runtime/bin                cad-python, chrono-python: the interpreters as the sandbox starts them
    agents/<agent>/            a copy of the agent CLI the profile names
    sandbox/*.json             the trusted sandbox configuration: compute and one profile per agent
    setup.json                 what was installed; the bench commands read their environment from it
    bin/funcad, bin/funcadbench

Setup never changes system files. Where the kernel refuses user namespaces to ordinary programs (Ubuntu
23.10 and later), it prints the one rule an administrator has to add and stops; run it again afterwards.
In a container that refuses what the sandbox is built on, it names the options the container has to be
started with instead (container_limits) and stops after the small tools environment. A container that
refuses only a new /proc, and a user who is root, get the installation in a gVisor kernel of its own with the
full sandbox inside it (gvisor_runtime, benchmark_sandbox/gvisor_kernel.py); where that kernel cannot start,
such a container gets the sandbox with the container's /proc shared (sandbox_proc). Every result says which.
`--evaluation-only` installs no sandbox: what `funcadbench eval --no-sandbox` needs.
Each step is skipped when its result exists, so an interrupted setup continues by running it again.
Native Windows installs just CAD, PyChrono and the Harness and dashboard launchers for free creation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request

from . import host_mode

HOME_ENV = "FUNCAD_HOME"
CODE_ROOT = Path(__file__).resolve().parents[3]
# The evaluation core is always here. The Harness's agent loop and FunCADBench are separate parts of a
# distribution: a release holds the core with one of them, the development tree all three.
HARNESS = __package__ + ".bench_batch"
BENCHMARK = "funcadbench"


def has(module):
    """Whether this installation can import a part."""
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def use_benchmark(directory):
    """Make a FunCADBench checkout importable in this process; returns its path, or None for none."""
    if not directory:
        return None
    directory = Path(directory).expanduser().resolve()
    if not (directory / "funcadbench/__init__.py").is_file() or not (directory / "benchmark_templates/tasks.json").is_file():
        raise ValueError(f"{directory} is not a FunCADBench checkout (funcadbench/, benchmark_templates/tasks.json)")
    if str(directory) not in sys.path:
        sys.path.append(str(directory))   # after the code: the checkout adds the benchmark, it replaces nothing
    return str(directory)


def example_roots():
    """Where bundled examples can be: at the root of a release, beside an installed FunCADBench, in the
    overlay of the development tree."""
    roots = [CODE_ROOT / "examples"]
    if has(BENCHMARK):
        import funcadbench
        roots.append(Path(funcadbench.__file__).resolve().parents[1] / "examples")
    return [*roots, CODE_ROOT / "open_source/anonymous/overlay/examples"]
MICROMAMBA_URL = "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-{platform}"
TOOLS = ("nodejs=24", "tini", "socat", "bubblewrap", "ripgrep", "patch")
# agent name -> sandbox client name
AGENTS = {"kimi": "kimi", "codex": "codex", "claude-code": "claude", "cursor": "cursor"}
# Agents known through the adapter interface (benchmark_sandbox/agent_adapter.py). oracle calls no model.
ADAPTERS = {"oracle": __package__.rsplit(".", 1)[0] + ".benchmark_sandbox.oracle_agent:OracleAdapter"}
ENVIRONMENT = ("CADHARNESS_SANDBOX_CONFIG", "SIMREADY_CAD_PYTHON", "SIMREADY_PYCHRONO_EXECUTABLE")
SYSTEM_PYTHON = "/usr/bin/python3"
APPARMOR = """abi <abi/4.0>,
include <tunables/global>
# FunCAD sandbox: this one private copy of bubblewrap may create user namespaces. Nothing else changes.
profile funcad-bwrap {bwrap} flags=(unconfined) {{
  userns,
}}
"""


# The gVisor kernel a container that refuses a new /proc runs the installation in (benchmark_sandbox/
# gvisor_kernel.py): the source of one commit of gVisor's `go` branch, with four changes of ours (gvisor.patch),
# built by setup.
GVISOR = {"commit": "32782732de2d58c8fb33fac4a16ea645d3764e91",   # release-20261123.0-103
          "sha256": "14b957507ed9e5a1ee2f696a41ab9205ecf1f3a863c3d8b0178f1a59fed40c31",
          "url": "https://github.com/google/gvisor/archive/{commit}.tar.gz",
          "go": "go=1.27.3",   # conda-forge; the release its go.mod names
          "patch": CODE_ROOT / "simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/gvisor.patch"}
# runsc and the sidecars it starts (runsc/gvisorbinaries): Go programs, and three C programs that are built
# freestanding with the flags of their BUILD files.
GVISOR_GO = (("runsc", "./runsc"), ("gvisor-bin/gvisor_sentry", "./runsc/cmd/sentry"),
             ("gvisor-bin/checkpointgofer", "./runsc/checkpointgofer"))
GVISOR_C = (("gvisor-bin/gvisor-sentry-prewarmer", "runsc/prewarmer/prewarmer.c"),
            ("gvisor-bin/gvisor-proc-umounter", "runsc/procumounter/procumounter.c"),
            ("gvisor-bin/runsc-fd-parking", "runsc/fdparking/fdparking.c"))
GVISOR_CFLAGS = ("-Os", "-fno-pie", "-no-pie", "-ffreestanding", "-fno-sanitize=all", "-fno-stack-protector",
                 "-fno-asynchronous-unwind-tables", "-fno-unwind-tables", "-static", "-nostdlib", "-nostartfiles",
                 "-Wl,--build-id=none", "-Wl,--gc-sections", "-Wl,-s", "-Wl,-n")


class NeedsAdministrator(Exception):
    """The machine needs one change only an administrator can make; the message says which."""


def system_python():
    """The interpreter the sandbox starts every program with (benchmark_sandbox/srt.py). A minimal container
    image has none; without this check the first sandbox fails with an error that does not name the cause."""
    if not os.access(SYSTEM_PYTHON, os.X_OK):
        raise ValueError(f"{SYSTEM_PYTHON} is missing, and the sandbox starts every program with it. Install the "
                         "system's Python (Debian and Ubuntu: apt-get install -y python3), then run `bench setup` "
                         "again")
    return SYSTEM_PYTHON


def home(selected=None):
    return Path(selected or os.environ.get(HOME_ENV) or "~/.funcad").expanduser().resolve()


WSL1_NOTE = ("WSL1 lacks the Linux namespaces the sandbox requires. Convert the distribution in PowerShell "
             "with `wsl --set-version <distro> 2`, then run setup in WSL2.")


def installation_platform(root, announce):
    if host_mode.native_windows():
        return "Windows"
    if not host_mode.wsl():
        return platform.system()
    for label, path in (("installation home", root), ("code root", CODE_ROOT)):
        if re.match(r"^/mnt/[a-zA-Z](?:/|$)", str(path)):
            announce(f"Warning: the {label} ({path}) is on a mounted Windows drive. Use the WSL Linux "
                     "filesystem for speed and the permissions the sandbox needs.")
    release = platform.release().lower()
    return "WSL2" if "microsoft-standard" in release or "wsl2" in release else "WSL1"


def run(command, *, show=False, timeout=None, **options):
    """Run a command and return its output. With show, the command writes straight to this process's output
    (nothing is returned): an environment takes minutes to build, and a silent one cannot be told from one that
    hangs. Only the command itself is waited for, not a helper it leaves holding the output open."""
    command = [str(part) for part in command]
    try:
        if show:
            sys.stdout.flush()
            done = subprocess.run(command, stdin=subprocess.DEVNULL, timeout=timeout, **options)
            output = ""
        else:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                  timeout=timeout, **options)
            output = done.stdout
    except subprocess.TimeoutExpired:
        raise RuntimeError(" ".join(command) + f" did not finish in {timeout} seconds") from None
    if done.returncode:
        raise RuntimeError(" ".join(command) + f" failed (exit {done.returncode})"
                           + (":\n" + output[-3000:] if output else "; its output is above"))
    return output


# Packages of the repository's environment files that a benchmark installation leaves out. pymeshlab: no
# code here imports it, the environment the paper's runs used did not have it, and its pinned release has
# no wheel for systems older than glibc 2.35 (RHEL/Rocky 9), where it made the whole environment fail.
LEFT_OUT = ("pymeshlab",)
COMPLETE = ".funcad-complete"   # written into an environment once every package of it is installed


def environment_file(name, root):
    """The repository's environment file (at the root of a release, in the overlay of the development tree),
    copied without the packages a benchmark installation leaves out."""
    if host_mode.native_windows():
        name += "-windows"
    for directory in (CODE_ROOT, CODE_ROOT / "open_source/overlay"):
        source = directory / f"environment-{name}.yml"
        if source.is_file():
            kept = [line for line in source.read_text(encoding="utf-8").splitlines()
                    if not any(line.strip().lstrip("- ").startswith(package + "==") for package in LEFT_OUT)]
            target = root / "envs" / f"environment-{name}.yml"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(kept) + "\n", encoding="utf-8")
            return target
    raise FileNotFoundError(f"environment-{name}.yml is missing from this distribution")


def conda_tool(root, announce):
    windows = host_mode.native_windows()
    # On Windows only micromamba: a conda found there (a CI runner's Miniconda, an Anaconda install) solves
    # these environments with its classic solver for an hour or stops at its channel terms prompt.
    for name in (("micromamba.exe",) if windows else ("micromamba", "mamba", "conda")):
        found = shutil.which(name)
        if found:
            return found
    target = root / "bin" / ("micromamba.exe" if windows else "micromamba")
    if not target.is_file():
        announce("downloading micromamba")
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        url = MICROMAMBA_URL.format(platform="win-64" if windows else "linux-64")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        partial.chmod(0o755)
        partial.replace(target)
    return str(target)


def create_environments(root, tool, announce, names=("cad", "chrono", "tools")):
    # Packages in ~/.local would otherwise satisfy requirements and leak into the environments.
    env = {**os.environ, "PYTHONNOUSERSITE": "1", "MAMBA_ROOT_PREFIX": str(root / "mamba")}
    micromamba = Path(tool).name.lower() in ("micromamba", "micromamba.exe")
    for name in names:
        prefix = root / "envs" / name
        if (prefix / COMPLETE).is_file():
            continue
        announce(f"creating the {name} environment" + ("" if name == "tools" else
                                                        " (this downloads several GB the first time)"))
        # A create that was interrupted, or whose pip step failed, leaves a prefix that looks usable and is not.
        shutil.rmtree(prefix, ignore_errors=True)
        if name == "tools":
            run([tool, "create", "-y", "-p", prefix, "-c", "conda-forge", *TOOLS], env=env, show=True)
        elif micromamba:
            run([tool, "create", "-y", "-p", prefix, "-f", environment_file(name, root)], env=env, show=True)
        else:
            run([tool, "env", "create", "-y", "-p", prefix, "-f", environment_file(name, root)], env=env, show=True)
        (prefix / COMPLETE).write_text("created by bench setup\n", encoding="utf-8")
    return {name: root / "envs" / name for name in ("cad", "chrono", "tools")}


def write_executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


# In a gVisor kernel, the solver's OpenMP threads wait at once instead of spinning: a spinning thread calls
# sched_yield thousands of times a second, nearly free on Linux and about 20 microseconds in gVisor. The
# simulation of the doctor's example took 110-112 s on an 8-vCPU machine's Linux, 143 s in gVisor and 119 s with
# this setting; three at once 162 s on Linux, 190 s and 142 s. It changes no result, only how threads wait.
GVISOR_THREADS = "export KMP_BLOCKTIME=0\n"


def interpreters(root, envs, in_kernel=False):
    """cad-python and chrono-python: each environment's interpreter with its own libraries first."""
    wrappers = {}
    for name in ("cad", "chrono"):
        prefix = envs[name]
        if host_mode.native_windows():
            # Children start python.exe directly, including from an unactivated PowerShell. Register this
            # prefix's DLLs with Python's loader and keep the handle open for later extension imports.
            (prefix / "Lib/site-packages/funcad_dlls.pth").write_text(
                "import os, sys; sys._funcad_dlls = os.add_dll_directory(os.path.join(sys.prefix, 'Library', 'bin'))\n",
                encoding="ascii")
            wrappers[name] = prefix / "python.exe"
            continue
        wrappers[name] = root / "runtime/bin" / f"{name}-python"
        write_executable(wrappers[name], '#!/bin/sh\nexport LD_LIBRARY_PATH="%s/lib"\nexport PYTHONNOUSERSITE=1\n'
                         % prefix + (GVISOR_THREADS if in_kernel and name == "chrono" else "")
                         + 'exec "%s/bin/python" "$@"\n' % prefix)
    flags = ["-I", "-c"] if host_mode.native_windows() else ["-c"]
    # On Windows a library that cannot load opens a modal error box that nobody sees and the import waits
    # for it; turn those boxes off so the import fails with the library named, and dump the stack of an
    # import that still hangs.
    guard = ("import ctypes, faulthandler; ctypes.windll.kernel32.SetErrorMode(0x8003); "
             "faulthandler.dump_traceback_later(240, exit=True); ") if host_mode.native_windows() else ""
    print("checking the cad interpreter", flush=True)
    run([wrappers["cad"], *flags, guard + "import build123d, OCP, trimesh, coacd, fcl"], timeout=900)
    print("checking the chrono interpreter", flush=True)
    run([wrappers["chrono"], *flags, guard + "import pychrono"], timeout=900)
    return wrappers


def sandbox_runtime(root, envs, announce):
    from ..benchmark_sandbox import install_runtime
    target = root / "runtime/srt"
    tools = envs["tools"] / "bin"
    stale = target.with_name("srt.stale")
    if target.is_dir():
        try:
            install_runtime.check_srt(target)
        except RuntimeError as error:
            # Built by an earlier version of this code, before a patch the launcher now requires.
            announce("the installed sandbox runtime is out of date: " + str(error))
            shutil.rmtree(stale, ignore_errors=True)
            target.rename(stale)
    if target.is_dir():
        replaced = install_runtime.refresh_modules(target)
        if replaced:
            announce("updated the sandbox's network policy: " + ", ".join(replaced))
    else:
        announce("building the sandbox runtime (npm)")
        os.environ["PATH"] = str(tools) + os.pathsep + os.environ.get("PATH", "")   # npm needs its node
        install_runtime.build_srt(target, npm=str(tools / "npm"), patch=str(tools / "patch"))
        shutil.rmtree(stale, ignore_errors=True)
    if not install_runtime.has_dgram_filter(target):
        # The filter the experiments ran under; an agent CLI with a sandbox of its own (Codex) needs it.
        announce("compiling the seccomp wrapper")
        install_runtime.build_dgram_wrapper(target, cc=c_compiler(root, envs, announce))
    return target


def c_compiler(root, envs, announce):
    for name in ("cc", "gcc"):
        if shutil.which(name):
            return shutil.which(name)
    conda = envs["tools"] / "bin/x86_64-conda-linux-gnu-cc"
    if not conda.is_file():
        announce("installing a C compiler into the tools environment")
        tool = conda_tool(root, announce)
        run([tool, "install", "-y", "-p", envs["tools"], "-c", "conda-forge", "gcc_linux-64"],
            env={**os.environ, "MAMBA_ROOT_PREFIX": str(root / "mamba")})
    return str(conda)


def gvisor_runtime(root, envs, announce):
    """runsc with its sidecars under gvisor/bin, built from GVISOR (Go from conda-forge, the C
    compiler of c_compiler); the build directory is removed afterwards. Returns the path of runsc."""
    import hashlib
    import tarfile
    from ..benchmark_sandbox import gvisor_kernel
    target = gvisor_kernel.directory(root)
    built = target / "build.json"
    if gvisor_current(root):
        return target / "bin/runsc"
    announce("building the gVisor kernel this container needs (a few minutes)")
    work = target / "build"   # left by a build that failed or was interrupted: started again
    shutil.rmtree(work, ignore_errors=True)
    if work.exists():
        raise RuntimeError(f"{work}, left by an earlier build, cannot be removed")
    work.mkdir(parents=True)
    run([conda_tool(root, announce), "create", "-y", "-p", work / "go", "-c", "conda-forge", GVISOR["go"]],
        env={**os.environ, "MAMBA_ROOT_PREFIX": str(root / "mamba")})
    archive = work / "gvisor.tar.gz"
    with urllib.request.urlopen(GVISOR["url"].format(commit=GVISOR["commit"]), timeout=300) as response, \
            archive.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != GVISOR["sha256"]:
        raise RuntimeError(f"The gVisor source downloaded from {GVISOR['url'].format(commit=GVISOR['commit'])} "
                           "is not the one this setup was written for")
    with tarfile.open(archive) as source:
        source.extractall(work, filter="data")
    tree = work / f"gvisor-{GVISOR['commit']}"
    run([envs["tools"] / "bin/patch", "-p1", "-i", GVISOR["patch"]], cwd=tree)
    output = work / "bin"
    # GOTOOLCHAIN=local: build with this Go and never download another. go.sum pins every module; GOPROXY
    # is the user's, if set. -modcacherw: a module cache Go leaves read-only could not be removed.
    go_env = {**os.environ, "GOTOOLCHAIN": "local", "CGO_ENABLED": "0", "GOFLAGS": "-mod=mod -modcacherw",
              "GOPATH": str(work / "gopath"), "GOCACHE": str(work / "gocache"), "GOENV": "off"}
    for name, package in GVISOR_GO:
        run([work / "go/bin/go", "build", "-o", output / name, package], cwd=tree, env=go_env)
    compiler = c_compiler(root, envs, announce)
    for name, source in GVISOR_C:
        run([compiler, *GVISOR_CFLAGS, "-o", output / name, tree / source])
    shutil.rmtree(target / "bin", ignore_errors=True)
    output.rename(target / "bin")
    save(built, gvisor_stamp())
    shutil.rmtree(work)
    return target / "bin/runsc"


def gvisor_stamp():
    import hashlib
    return {"commit": GVISOR["commit"], "patch_sha256": hashlib.sha256(GVISOR["patch"].read_bytes()).hexdigest()}


def gvisor_current(root):
    """Whether the installation's runsc was built from the source and patch this code names."""
    from ..benchmark_sandbox import gvisor_kernel
    built = gvisor_kernel.directory(root) / "build.json"
    return (built.is_file() and json.loads(built.read_text(encoding="utf-8")) == gvisor_stamp()
            and (gvisor_kernel.directory(root) / "bin/runsc").is_file())


# Said where setup or doctor runs inside the kernel and this code names another gVisor build: runsc is
# built outside the kernel, by setup started with the system's Python.
GVISOR_OUTDATED = ("this code builds its gVisor kernel from another source or patch than the installed one; "
                   "with no command of the installation running, run setup from the checkout with the system's "
                   "Python (python3 -m simulation_ready_cad_workflow.validation_pipeline.slim_harness.bench_setup "
                   "setup ...), which rebuilds it")


def gvisor_kernel(root, envs, bwrap, announce):
    """Set up the installation's gVisor kernel (benchmark_sandbox/gvisor_kernel.py) and return its settings,
    or None where it cannot start or its sandbox would not be the full one either."""
    import tarfile
    from ..benchmark_sandbox import gvisor_kernel as kernel
    try:
        runsc = gvisor_runtime(root, envs, announce)
    except (RuntimeError, OSError, tarfile.TarError) as error:   # a step failed, the source not downloadable
        announce("the gVisor kernel could not be built: " + str(error)[-1500:])
        return None
    sleep = shutil.which("sleep")
    wrap = [str(bwrap), "--unshare-user", "--cap-add", "ALL", "--bind", "/", "/", "--dev", "/dev"]
    if os.geteuid():
        uid, gid = os.getuid(), os.getgid()
        # Directly first; where the host lets only approved programs keep capabilities in a user namespace
        # (Ubuntu's AppArmor rule), runsc is started inside the approved bubblewrap.
        wrappers = ([], wrap)
    else:
        # Root: runsc starts as user 1000 of a user namespace of the approved bubblewrap (mapping root
        # itself into a namespace needs a capability containers drop), and the user inside is 1000 too.
        uid = gid = 1000
        wrappers = (wrap[:2] + ["--uid", "1000", "--gid", "1000"] + wrap[2:],)
    config = {"runsc": str(runsc), "uid": uid, "gid": gid,
              "init": [str(envs["tools"] / "bin/tini"), "-s", "--", sleep, "infinity"],
              "cached": ["/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/sbin", str(root / "envs")]}
    target = kernel.directory(root) / "kernel.json"
    own = ("--unshare-user", "--unshare-pid", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev")
    probe = ["/usr/bin/python3", "-I", str(Path(kernel.__file__).resolve()), "enter", str(root),
             str(bwrap), *own, "--unshare-net", str(bwrap), *own, "true"]
    said = ""
    for wrapper in wrappers:
        save(target, {**config, "wrapper": wrapper})
        try:
            done = subprocess.run(probe, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            kernel.idle(root)
            continue
        if done.returncode == 0:
            return {**config, "wrapper": wrapper}
        said = done.stdout
    target.unlink()
    announce("the gVisor kernel does not start in this container, or its sandbox is not the full one there: "
             + said.strip()[-1500:])
    return None


def setup_in_kernel(root, options, announce):
    """Run the rest of setup inside the installation's gVisor kernel; returns the record it wrote."""
    from ..benchmark_sandbox import gvisor_kernel as kernel
    command = ["/usr/bin/python3", "-I", str(Path(kernel.__file__).resolve()), "enter", str(root), sys.executable, "-P", "-c",
               "import sys; from %s.bench_setup import kernel_setup; sys.exit(kernel_setup(sys.argv[1]))" % __package__,
               json.dumps(options)]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(CODE_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])}
    code = subprocess.run(command, env=environment).returncode
    if code == 3:
        raise NeedsAdministrator("(inside the gVisor kernel; the step is printed above)")
    if code:
        raise ValueError("setup inside the gVisor kernel failed; its message is above")
    return json.loads((root / "setup.json").read_text(encoding="utf-8"))


def gvisor_record(root):
    """What setup.json says of the kernel: the source it was built from, and how it is started."""
    from ..benchmark_sandbox import gvisor_kernel as kernel
    config = kernel.settings(root)
    return {"name": "gvisor", "release": os.uname().release, "commit": GVISOR["commit"],
            "patch": GVISOR["patch"].name, "runsc": config["runsc"], "wrapped": bool(config["wrapper"])}


def kernel_setup(options):
    """setup() inside the gVisor kernel, for setup_in_kernel; the exit status of run_setup."""
    try:
        setup(**json.loads(options))
    except NeedsAdministrator as needed:
        print(str(needed))
        return 3
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print("bench setup: " + str(error), file=sys.stderr)
        return 2
    return 0


# What a container refuses by default: the Docker option that lifts it, the reason, the Kubernetes setting.
CONTAINER_OPTIONS = (
    ("seccomp=unconfined", "its system call filter refuses new namespaces", "seccompProfile.type: Unconfined"),
    ("apparmor=unconfined", "its AppArmor profile refuses mounts inside a namespace",
     "appArmorProfile.type: Unconfined"),
    ("systempaths=unconfined", "parts of its /proc are covered ({covered}), and the kernel then refuses the "
     "sandbox a /proc of its own", "procMount: Unmasked"))
# Mount points the kernel keeps empty in every /proc; a file system mounted there (binfmt_misc on every systemd
# host, nfsd on an NFS server) hides nothing, and the kernel still lets a namespace mount a /proc of its own.
EMPTY_IN_PROC = ("/proc/sys/fs/binfmt_misc", "/proc/fs/nfsd")


def container_limits(proc="/proc"):
    """Which of the three limits a container sets by default hold for this process, as the Docker options that
    lift them. Read from the process's own state, not from an error text; empty on an ordinary machine."""
    def text(name):
        try:
            return (Path(proc) / name).read_text(errors="replace")
        except OSError:
            return ""
    # AppArmor's own file: self/attr/current belongs to whichever security module is active, and under SELinux
    # it holds a context ("unconfined_u:unconfined_r:...") on every ordinary machine.
    label = text("self/attr/apparmor/current").strip("\x00\n ")
    covered = sorted({fields[4] for fields in map(str.split, text("self/mountinfo").splitlines())
                      if len(fields) > 4 and fields[4].startswith("/proc/") and fields[4] not in EMPTY_IN_PROC})
    found = {"seccomp=unconfined": bool(re.search(r"^Seccomp:\s*2\s*$", text("self/status"), re.M)),
             "apparmor=unconfined": label not in ("", "unconfined"),
             "systempaths=unconfined": bool(covered)}
    shown = ", ".join(covered[:3]) + (", ..." if len(covered) > 3 else "")
    return [(option, reason.format(covered=shown), kubernetes)
            for option, reason, kubernetes in CONTAINER_OPTIONS if found[option]]


SHARED_PROC_NOTE = (
    "This container refuses the sandbox a /proc of its own, so the sandbox is installed with the container's "
    "/proc shared. Files and the network are isolated as on a bare machine, and the kernel still refuses a task "
    "the files, memory and environment of every process outside its sandbox; but the names and command lines of "
    "the container's processes can be read from inside, and every result records `shared-proc`. For the full "
    "sandbox start the container with --security-opt systempaths=unconfined and run `bench setup` again "
    "(README, Requirements).")


CODEX_NEEDS_OWN_PROC = (
    "Codex CLI starts a sandbox of its own inside the harness's, and a second sandbox cannot start where the "
    "container's /proc is shared. In this container use Kimi CLI, Claude Code or an adapter of your own; for "
    "Codex, start the container with --security-opt systempaths=unconfined and run `bench setup -a codex` again")


def sandbox_proc(bwrap):
    """How this bubblewrap can give a sandbox its /proc: "own" (a new one: the full sandbox) or "shared" (the
    container's, where the kernel refuses a new one and nothing else); raises NeedsAdministrator for neither."""
    def attempt(*arguments):
        try:
            return subprocess.run([str(bwrap), *arguments], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=60)
        except subprocess.TimeoutExpired as stuck:
            return subprocess.CompletedProcess(stuck.cmd, 1, "bubblewrap did not return within 60 seconds")
    own = ("--unshare-user", "--unshare-pid", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev")
    # One sandbox inside another: an agent CLI with a sandbox of its own (Codex) starts the second one. A
    # system whose rule lets bubblewrap create a namespace but keep no capabilities in it fails here.
    probe = attempt(*own, "--unshare-net", str(bwrap), *own, "true")
    if probe.returncode == 0:
        return "own"
    # Shared only where a new /proc is the one thing refused: one sandbox with its own /proc fails, and the same
    # sandbox with the container's /proc bound starts (what the runtime does under enableWeakerNestedSandbox:
    # a writable bind). A machine that starts one sandbox and refuses the second (a system bubblewrap under
    # Ubuntu's rule) is not this case and gets the messages below. A second bubblewrap cannot start inside a
    # shared /proc (it looks itself up there by a process id of the inner namespace), so it is one sandbox only.
    shared = ("--unshare-user", "--unshare-pid", "--ro-bind", "/", "/", "--bind", "/proc", "/proc", "--dev", "/dev")
    if (attempt(*own, "--unshare-net", "true").returncode != 0
            and attempt(*shared, "--unshare-net", "true").returncode == 0):
        return "shared"
    limits = container_limits()
    if limits:
        # A container: its own limits come first; they stop the sandbox before the host's rule below does.
        # The options stand at the start: `bench doctor` shows the first 300 characters of a failed check.
        raise NeedsAdministrator(
            "This container refuses what the sandbox is built on. Start it with "
            + " ".join(f"--security-opt {option}" for option, _, _ in limits)
            + " (not --privileged; the sandbox still isolates every task inside the container).\n\n"
            + "".join(f"  --security-opt {option}\n      {reason} (Kubernetes securityContext: {kubernetes})\n"
                      for option, reason, kubernetes in limits)
            + "\nbubblewrap said: " + probe.stdout.strip()[-300:]
            + "\nThen run `bench setup` again. Where you cannot change how the container starts, use a virtual "
            "machine or a bare host. To evaluate designs you trust without any sandbox (`funcadbench eval "
            "--no-sandbox`), install with `setup --evaluation-only`.")
    restricted = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
    if restricted.is_file() and restricted.read_text().strip() == "1":
        rule = "/etc/apparmor.d/funcad-bwrap"
        raise NeedsAdministrator(
            "This system lets only programs with an AppArmor rule create user namespaces, and the sandbox is built "
            "on them. An administrator has to add one rule for the sandbox's own copy of bubblewrap (no other "
            "program is affected), then run `bench setup` again. If an administrator has already approved a "
            "copy of bubblewrap elsewhere, name it with --bwrap instead. In a container the rule belongs to the "
            "machine that runs the container.\n\n"
            f"sudo tee {rule} >/dev/null <<'EOF'\n{APPARMOR.format(bwrap=bwrap)}EOF\n"
            f"sudo apparmor_parser -r {rule}\n\n"
            f"To undo it: sudo apparmor_parser -R {rule}; sudo rm {rule}")
    raise NeedsAdministrator("bubblewrap cannot create user namespaces on this machine:\n" + probe.stdout[-1500:]
                             + "\nEnable unprivileged user namespaces (kernel.unprivileged_userns_clone=1 or "
                             "user.max_user_namespaces>0), then run `bench setup` again")


def host_identity():
    """Where the profiles are valid: this node and user, outside Slurm - or, when setup runs inside a Slurm
    job, in that job only (the adapters accept a profile only in the allocation it names)."""
    return {"allocation_id": os.environ.get("SLURM_JOB_ID", "local"), "node": os.uname().nodename.split(".")[0],
            "uid": os.geteuid()}


def check_agent_profile(agent, profile):
    """The agent adapter's own validation of a profile (no model, no login is read); raises ValueError."""
    if profile.get("backend") == "agent_adapter":
        from ..benchmark_sandbox import agent_adapter
        agent_adapter.check_profile(dict(profile))
    elif agent == "kimi":
        from ..benchmark_sandbox import kimi_cpu
        kimi_cpu.load_profile(dict(profile))
    elif agent == "claude-code":
        from ..benchmark_sandbox import claude_cpu
        claude_cpu.load_profile(dict(profile))
    elif agent == "cursor":
        from ..benchmark_sandbox import cursor_cpu
        cursor_cpu.load_profile(dict(profile))
    else:
        from ..benchmark_sandbox.remote.cpu import native_codex
        runtime = native_codex._runtime(codex_runtime(profile))
        if runtime["allocation_id"] != native_codex.LOCAL:
            # Inside a Slurm job the Codex adapter reaches the model only through the cluster's loopback proxy.
            from ..benchmark_sandbox.remote.cpu._native.runtime_support import parent_proxy_environment
            try:
                parent_proxy_environment(False)
            except RuntimeError:
                raise ValueError(
                    "Codex inside a Slurm job needs the cluster's own loopback proxy route (CLUSTER_NET_ACTIVE=1 and an "
                    "http://127.0.0.1 proxy in HTTPS_PROXY), which this job does not have. Run setup and the "
                    "benchmark on an ordinary machine, outside Slurm") from None


# The standard directories of /usr/local. The rest of /usr/local is not given to the sandbox: agents of a
# cloud image keep Unix sockets there (TencentOS: /usr/local/sa, /usr/local/tmanager), and a sandbox does
# not start on a grant that holds one (policy.validate_mount_contents).
USR_LOCAL = ("bin", "etc", "include", "lib", "lib64", "libexec", "sbin", "share")


def system_read_paths(usr="/usr"):
    """What every sandbox reads of the system: each directory of /usr but /usr/local, and the standard ones
    of /usr/local. A symbolic link among them (/usr/lib64 -> lib on some systems) is not a grant of its own:
    the agents' sandboxes refuse one, and the link itself stays visible as the links of / do."""
    usr = Path(usr)
    local = usr / "local"
    return [str(path) for path in [*sorted(usr.iterdir()), *(local / name for name in USR_LOCAL)]
            if path.parent != usr or path.name != "local"
            if path.is_dir() and not path.is_symlink()]


def runtime_parts(root, envs, srt, wrappers):
    tools = envs["tools"] / "bin"
    return {
        "node": str(tools / "node"), "srt_entrypoint": str(srt / "dist/cli.js"), "tini": str(tools / "tini"),
        "controller_path": [str(root / "runtime/bin"), str(tools), "/usr/bin", "/bin"],
        "read_paths": [*system_read_paths(), str(root / "runtime"), *(str(envs[name]) for name in ("cad", "chrono", "tools"))],
        "cad_python": str(wrappers["cad"]), "chrono_python": str(wrappers["chrono"]),
        "seccomp_sha256": wrapper_digest(srt),
    }


def wrapper_digest(srt):
    import hashlib
    wrapper = Path(srt) / "vendor/seccomp/x64/apply-seccomp"
    return hashlib.sha256(wrapper.read_bytes()).hexdigest() if wrapper.is_file() else None


def compute_profile(envs, parts):
    mapping = {}
    for name in ("cad", "chrono"):
        wrapper = parts[name + "_python"]
        python = envs[name] / "bin/python"
        for path in {str(python), str(python.resolve()), wrapper}:
            mapping[path] = wrapper
    # A minimal container image has no /etc/ssl, and the sandbox refuses a read path that does not exist.
    system = [path for path in ("/etc/ssl",) if Path(path).is_dir()]
    return {"schema_version": 1, "backend": "srt", "controller_python": str(envs["cad"] / "bin/python"),
            "interpreter_map": mapping, "runtime_read_paths": [*parts["read_paths"], *system],
            "runtime": {"node_executable": parts["node"], "srt_entrypoint": parts["srt_entrypoint"],
                        "tini_executable": parts["tini"], "controller_path": parts["controller_path"]}}


def installed_cli(root, agent, executable):
    """The installed CLI and version. A Linux sandbox gets a private copy of the original program."""
    if host_mode.native_windows():
        found_cli = shutil.which(executable + ".exe") or shutil.which(executable + ".cmd")
    else:
        found_cli = shutil.which(executable)
    source = Path(found_cli).resolve() if found_cli else None
    if source is None or not source.is_file():
        raise ValueError(f"The {agent} CLI ({executable}) is not on PATH; install and log in to it first")
    found = re.search(r"\d+\.\d+\.\d+[\w.-]*", run([source, "--version"]))   # "codex-cli 0.172.0", "2.1.331 (Claude Code)"
    if not found:
        raise ValueError(f"`{executable} --version` names no version")
    version = found.group(0)
    if host_mode.native_windows():
        return source, version   # npm .cmd shims and Python entry points need their original installation
    with source.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            # A launcher script (an npm installation, for example) needs files this copy would not carry.
            raise ValueError(f"{source} is a script, not the {agent} CLI's own program. Install the CLI's "
                             "standalone release (its official installer), then run setup again")
    # A CLI released as a directory (Codex: bin/, bundled tools, package record) is copied whole.
    package = source.parent.parent if (source.parent.name == "bin"
                                       and (source.parent.parent / (agent + "-package.json")).is_file()) else None
    directory = root / "agents" / agent / version
    target = directory / source.relative_to(package) if package else directory / source.name
    if not directory.is_dir():
        partial = directory.with_name(version + ".partial")   # the copy appears under its name only when whole
        shutil.rmtree(partial, ignore_errors=True)
        if package:
            shutil.copytree(package, partial, symlinks=True)
        else:
            partial.mkdir(parents=True)
            shutil.copy2(source, partial / source.name)
        partial.rename(directory)
    return target, version


def installed_cursor(root):
    """A private copy of the Cursor CLI: the directory of one release (its own node, index.js and modules),
    which `cursor-agent` on PATH is a launcher script of. The copy's node is made execute-only, so that the
    running client cannot be read by another program of the same user (benchmark_sandbox/cursor_cpu.py)."""
    launcher = shutil.which("cursor-agent")
    if not launcher:
        raise ValueError("The cursor CLI (cursor-agent) is not on PATH; install and log in to it first")
    source = Path(launcher).resolve().parent
    if not (source / "node").is_file() or not (source / "index.js").is_file():
        raise ValueError(f"{source} is not a Cursor CLI release directory (node, index.js); install the CLI with "
                         "its official installer, then run setup again")
    found = re.search(r"\d+\.\d+\.\d+[\w.-]*", run([launcher, "--version"]))   # "2026.11.22-e9042b2"
    if not found:
        raise ValueError("`cursor-agent --version` names no version")
    version = found.group(0)
    directory = root / "agents/cursor" / version
    if not directory.is_dir():
        partial = directory.with_name(version + ".partial")   # the copy appears under its name only when whole
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(source, partial, symlinks=True)
        (partial / "node").chmod(0o111)
        partial.rename(directory)
    return directory, version


def cursor_models(profile, account, version):
    """The model list of this Cursor CLI, as `cursor-agent models` prints it for this login, written where the
    model binding of a turn reads it (cursor_cpu.installed_models): the catalogue recorded with this code
    predates the models Cursor has released since. Without it (no network, a refused login) a turn still
    runs; only a model the recorded catalogue lacks is then reported as unverified."""
    import tempfile
    from ..benchmark_sandbox import cursor_cpu
    target = cursor_cpu.installed_models(profile)
    with tempfile.TemporaryDirectory() as home:   # the CLI reads its login from ~/.config/cursor
        login = Path(home) / ".config/cursor/auth.json"
        login.parent.mkdir(parents=True)
        login.touch(mode=0o600)
        login.write_bytes(Path(account).read_bytes())
        try:
            done = subprocess.run([shutil.which("cursor-agent"), "models"], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, timeout=120, env={**os.environ, "HOME": home})
        except subprocess.TimeoutExpired:
            done = None
    models = cursor_cpu.parse_model_list(done.stdout) if done and done.returncode == 0 else {}
    if models:
        save(target, {"schema_version": 1, "models": models,
                      "source": f"`cursor-agent models` of Cursor CLI {version}, written by bench setup on "
                                + time.strftime("%Y-%m-%d", time.gmtime())})


def agent_profile(root, agent, parts, *, account=None, api_base=None, api_key_file=None, adapter=None,
                  adapter_path=None):
    """(profile, record) for one agent on this machine."""
    common = {"schema_version": 1, **host_identity(), "srt_node": parts["node"],
              "srt_entrypoint": parts["srt_entrypoint"], "tini": parts["tini"],
              "controller_path": parts["controller_path"], "runtime_read_paths": [*parts["read_paths"], "/etc"],
              "cad_python": parts["cad_python"], "chrono_python": parts["chrono_python"]}
    adapter = adapter or ADAPTERS.get(agent)
    if adapter:
        from ..benchmark_sandbox import agent_adapter
        if agent in AGENTS or not agent_adapter.valid_name(agent):
            raise ValueError("An adapter's agent name is lower-case letters, digits, - and _, and not a built-in agent")
        if adapter_path:
            directory = str(Path(adapter_path).expanduser().resolve(strict=True))
            if directory not in sys.path:
                sys.path.insert(0, directory)     # so that this setup, too, can import the adapter
        try:
            loaded = agent_adapter.load(adapter)
        except ImportError as error:
            raise ValueError(f"The adapter {adapter} cannot be imported ({error}); name the directory its module "
                             "is in with --adapter-path") from None
        settings, record = loaded.setup({
            "account": account, "api_base": api_base, "api_key_file": api_key_file, "home": str(root),
            "copy_cli": lambda executable: installed_cli(root, agent, executable)})
        profile = {**common, "backend": agent_adapter.BACKEND, "adapter": adapter, "settings": settings}
        check_agent_profile(agent, profile)
        module_path = adapter_module_path(adapter)
        if module_path is None and adapter not in ADAPTERS.values():
            raise ValueError(f"Cannot tell which directory {adapter} is imported from; name it with --adapter-path")
        # What the sandbox will open for this agent: the declared model endpoint is inspected, other hosts are not.
        hosts, endpoints = loaded.network(settings) if hasattr(loaded, "network") else ([], [])
        inspected = [row["host"] for row in endpoints]
        return profile, {"client": agent, "adapter": adapter, "cli_version": record.get("cli_version"),
                         "cli": record.get("cli"), "module_path": module_path, "inspected_hosts": inspected,
                         "uninspected_hosts": [host for host in hosts if host not in inspected]}
    if agent == "kimi":
        executable, version = installed_cli(root, agent, "kimi")
        account = Path(account or "~/.kimi-code").expanduser().resolve()
        if not (account / "config.toml").is_file():
            raise ValueError(f"{account} holds no Kimi config.toml; log in with the Kimi CLI or pass --account")
        if api_base or api_key_file:
            raise ValueError("The Kimi CLI takes its endpoint and key from the account's config.toml, not from options")
        profile = {**common, "backend": "cpu_native_kimi", "kimi_root": str(executable.parent),
                   "normal_account_source": str(account)}
    elif agent == "claude-code":
        executable, version = installed_cli(root, agent, "claude")
        if api_key_file:
            if not api_base:
                raise ValueError("--api-key-file needs --api-base, the https://host of the Anthropic-compatible endpoint")
            credential, account = "static_key", Path(api_key_file).expanduser().resolve()
        else:
            credential, account = "claude_oauth", Path(account or "~/.claude/.credentials.json").expanduser().resolve()
            api_base = "https://api.anthropic.com"
        if not account.is_file():
            raise ValueError(f"{account} is missing; log in with Claude Code or pass --api-base and --api-key-file")
        profile = {**common, "backend": "cpu_native_claude", "claude_executable": str(executable),
                   "api_base_url": api_base, "api_credential": credential, "normal_account_source": str(account)}
    elif agent == "codex":
        from ..benchmark_sandbox.remote.cpu import native_codex
        executable, version = installed_cli(root, agent, "codex")
        if not native_codex.supported_codex_version(version):
            low, high = (".".join(map(str, part)) for part in native_codex.CODEX_VERSIONS)
            raise ValueError(f"Codex CLI {version} is outside the releases this harness was run with ({low} to {high})")
        certificates = Path(parts["node"]).parent.parent / "ssl/cert.pem"   # inside the tools environment's grant
        if not certificates.is_file():
            raise ValueError("The tools environment has no CA bundle (ssl/cert.pem)")
        python = root / "envs/cad/bin/python"
        profile = {key: value for key, value in common.items() if key != "runtime_read_paths"}
        profile.update(
            backend="cpu_native_codex", gid=os.getegid(), python_executable=str(python.resolve()),
            codex_executable=str(executable), expected_codex_version=version, ssl_cert_file=str(certificates),
            runtime_read_paths=[*parts["read_paths"], str(root / "agents/codex" / version)],
            expected_seccomp_sha256=parts["seccomp_sha256"])
        if api_key_file:
            if not api_base:
                raise ValueError("--api-key-file needs --api-base, the https://host/v1 of an OpenAI Responses endpoint")
            key = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
            account = root / "accounts/codex-api.json"
            account.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            account.touch(mode=0o600)
            account.write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": key}) + "\n", encoding="utf-8")
            profile["model_api"] = {"kind": "openai_responses", "base_url": api_base}
        else:
            account = Path(account or "~/.codex/auth.json").expanduser().resolve()
        if not account.is_file():
            raise ValueError(f"{account} is missing; log in with `codex login` or pass --api-base and --api-key-file")
        profile["normal_account_source"] = str(account)
    elif agent == "cursor":
        directory, version = installed_cursor(root)
        executable = directory / "node"
        account = Path(account or "~/.config/cursor/auth.json").expanduser().resolve()
        if not account.is_file():
            raise ValueError(f"{account} is missing; log in with `cursor-agent login` or pass --account")
        if api_base or api_key_file:
            raise ValueError("The Cursor CLI reaches its models through its own login, not through --api-base")
        profile = {**common, "backend": "cpu_native_cursor", "cursor_root": str(directory),
                   "python_executable": str((root / "envs/cad/bin/python").resolve()),
                   "normal_account_source": str(account)}
        cursor_models(profile, account, version)
    else:
        raise ValueError("Agent must be one of " + ", ".join(AGENTS))
    check_agent_profile(agent, profile)   # what the adapter will require at the first turn, said now
    return profile, {"client": AGENTS[agent], "cli_version": version, "cli": str(executable)}


def adapter_module_path(spec):
    """The directory to put on PYTHONPATH so that an adapter's module is importable, or None when it is part
    of this code. The launchers add it, so a run does not depend on the shell it is started from."""
    import importlib.util
    found = importlib.util.find_spec(spec.partition(":")[0].split(".")[0])
    if found is None:
        return None
    locations = list(found.submodule_search_locations or [])
    if found.has_location and found.origin:
        origin = Path(found.origin).resolve()
        directory = origin.parent.parent if origin.name == "__init__.py" else origin.parent
    elif locations:                      # a namespace package: a directory without __init__.py
        directory = Path(locations[0]).resolve().parent
    else:
        return None
    return None if directory == CODE_ROOT else str(directory)   # the code root itself is always on the path


def codex_runtime(profile):
    """The Codex profile as its adapter validates it: without the interpreter names the transport reads first."""
    return {key: value for key, value in profile.items() if key not in ("cad_python", "chrono_python")}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)


def launchers(root, record):
    dashboard = __package__.rsplit(".", 1)[0] + ".dashboard"
    if host_mode.native_windows():
        cad = Path(record["envs"]["cad"])
        variables = {HOME_ENV: str(root), **record["environment"], "PYTHONPATH": str(CODE_ROOT),
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        head = "@echo off\nsetlocal DisableDelayedExpansion\nchcp 65001 >nul\n" + "".join(
            f'set "{key}={value.replace("%", "%%")}"\n' for key, value in variables.items())
        bins = ";".join(str(path).replace("%", "%%") for path in (cad, cad / "Scripts", cad / "Library/bin"))
        for name, module in (("funcad", __package__), ("funcad-dashboard", dashboard + " serve")):
            write_executable(root / "bin" / (name + ".cmd"), head + f'set "PATH={bins};%PATH%"\n'
                             + f'"%SIMREADY_CAD_PYTHON%" -X utf8 -s -P -m {module} %*\n')
        return
    # A command belongs to its installation: it names it, so that doctor and setup started through it act on
    # this directory and not on the default one.
    variables = 'export %s="%s"\n' % (HOME_ENV, root) + "".join(
        'export %s="%s"\n' % item for item in record["environment"].items())
    # The code, then where each adapter's module was found at setup. The caller's own PYTHONPATH is not passed
    # on: a run must not depend on the shell it is started from.
    paths = ":".join([str(CODE_ROOT), *dict.fromkeys(row["module_path"] for row in record.get("agents", {}).values()
                                                     if row.get("module_path")),
                      *([record["benchmark"]] if record.get("benchmark") else [])])
    head = ('#!/bin/sh\n# Written by `bench setup`.\n' + variables
            + 'export LD_LIBRARY_PATH="%s/lib" PYTHONNOUSERSITE=1 PYTHONPATH="%s"\n'
              'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
              % (record["envs"]["cad"], paths))
    python = '"%s/bin/python" -X utf8 -P -m ' % record["envs"]["cad"]
    from ..benchmark_sandbox import gvisor_kernel as kernel

    def enter(command):
        """The line that runs the command in the installation's gVisor kernel, unless it is there already."""
        if not record.get("kernel"):
            return ""
        return '[ "$%s" = "%s" ] || exec %s -I "%s" enter "%s" "%s" "$@"\n' % (
            kernel.INSIDE, root, SYSTEM_PYTHON, str(Path(kernel.__file__).resolve()), root, command)
    # A command for each part this installation has. The dashboard shows a Harness's runs, so it comes with it.
    harness = has(HARNESS) and record.get("sandbox") != "none"   # a Harness runs nothing without the sandbox
    for name, module, present in (("funcad", __package__, harness), ("funcadbench", BENCHMARK, has(BENCHMARK)),
                                  ("funcad-dashboard", dashboard + " serve", harness and has(dashboard))):
        if present:
            write_executable(root / "bin" / name, head.replace("\n", "\n" + enter(root / "bin" / name), 1)
                             + "exec " + python + module + ' "$@"\n')
        else:
            (root / "bin" / name).unlink(missing_ok=True)


def bubblewrap(root, envs, selected=None):
    """(the bubblewrap the sandbox starts, how it gives a sandbox its /proc): the installed one, or a copy an
    administrator approved elsewhere. An AppArmor rule names a program by its path, so an approved copy is
    started where it is. Every setup probes it: a new container may allow less than the one before."""
    wrapper = root / "runtime/bin/bwrap"
    if selected:
        selected = Path(selected).expanduser().resolve(strict=True)
        proc = sandbox_proc(selected)
        write_executable(wrapper, '#!/bin/sh\nexec "%s" "$@"\n' % selected)
        return selected, proc
    # The one chosen by an earlier setup, else the installed one.
    chosen = Path(wrapper.read_text().split('"')[1]) if wrapper.is_file() else envs["tools"] / "bin/bwrap"
    return chosen, sandbox_proc(chosen)


def evaluation_only(root, previous, tool, benchmark, announce):
    """An installation without the sandbox: the two environments and the `funcadbench` command, for evaluating
    designs and bindings you trust (`funcadbench eval --no-sandbox`) on a machine that cannot run the sandbox."""
    if previous.get("bwrap"):
        raise ValueError(f"{root} is an installation with the sandbox; choose another directory with --home")
    benchmark = use_benchmark(benchmark or previous.get("benchmark"))
    if not has(BENCHMARK):
        raise ValueError("--evaluation-only installs FunCADBench's evaluation program, and this checkout has "
                         "none: name a FunCADBench checkout with --benchmark DIR")
    envs = create_environments(root, tool, announce, ("cad", "chrono"))
    wrappers = interpreters(root, envs)
    record = {"schema_version": 1, "home": str(root), "code_root": str(CODE_ROOT), "host": host_identity(),
              **({"benchmark": benchmark} if benchmark else {}), "sandbox": "none",
              "envs": {name: str(envs[name]) for name in ("cad", "chrono")}, "agents": {},
              "environment": {"SIMREADY_CAD_PYTHON": str(wrappers["cad"]),
                              "SIMREADY_PYCHRONO_EXECUTABLE": str(wrappers["chrono"])}}
    save(root / "setup.json", record)
    launchers(root, record)
    return record


def headless_pychrono(prefix, announce):
    """Set aside the PyChrono modules that cannot load on this Windows machine; return their names.

    `import pychrono` imports every module of the package, each in a try block. On a machine without a display
    some graphics libraries (Irrlicht, VSG's ImGui) hang while they load, which no try block catches, so every
    import of pychrono would hang. Each module is loaded alone with a time limit; one that hangs or fails is
    renamed *.disabled and the package skips it. The simulations use the core module, which must load."""
    package = prefix / "Lib/site-packages/pychrono"
    if not package.is_dir():
        return []
    loader = ("import ctypes, os, sys; ctypes.windll.kernel32.SetErrorMode(0x8003); "
              "os.add_dll_directory(os.path.join(sys.prefix, 'Library', 'bin')); ctypes.WinDLL(sys.argv[1])")
    disabled = []
    for library in sorted(package.glob("_*.pyd")):
        try:
            run([prefix / "python.exe", "-I", "-c", loader, library], timeout=60)
            continue
        except RuntimeError as error:
            if library.name.startswith("_core."):
                raise ValueError(f"PyChrono's core module does not load on this machine: {error}") from None
        name = library.name.split(".")[0][1:]
        for part in (library, package / f"{name}.py"):
            if part.is_file():
                part.replace(part.with_name(part.name + ".disabled"))
        disabled.append(name)
    if disabled:
        announce("PyChrono modules that do not load here and are set aside: " + ", ".join(disabled))
    return disabled


def windows_setup(root, agent, announce):
    if not has(HARNESS):
        raise host_mode.BenchmarkNeedsSandbox(host_mode.BENCHMARK_REFUSAL)
    if agent and agent not in ("codex", "claude-code", "kimi"):
        raise ValueError(f"{agent} is not supported on native Windows yet; use WSL2")
    previous = installed(root)
    if previous and previous.get("platform") != host_mode.PLATFORM_WINDOWS:
        raise ValueError(f"{root} holds a Linux installation. Choose a separate Windows directory with --home")
    agents = dict((previous or {}).get("agents") or {})
    if agent:
        client = AGENTS[agent]
        cli, version = installed_cli(root, agent, client)
        agents[agent] = {"client": client, "cli_version": version, "cli": str(cli)}
    envs = create_environments(root, conda_tool(root, announce), announce, ("cad", "chrono"))
    headless_pychrono(envs["chrono"], announce)
    python = interpreters(root, envs)
    record = {"schema_version": 1, "home": str(root), "code_root": str(CODE_ROOT),
              "sandbox": host_mode.SANDBOX_NONE, "platform": host_mode.PLATFORM_WINDOWS, "agents": agents,
              "envs": {name: str(envs[name]) for name in ("cad", "chrono")},
              "environment": {"SIMREADY_CAD_PYTHON": str(python["cad"]),
                              "SIMREADY_PYCHRONO_EXECUTABLE": str(python["chrono"])}}
    save(root / "setup.json", record)
    launchers(root, record)
    announce(host_mode.UNSANDBOXED_NOTE)
    return record


def setup(*, selected_home=None, agent=None, account=None, api_base=None, api_key_file=None, bwrap=None,
          adapter=None, adapter_path=None, benchmark=None, without_sandbox=False, announce=print):
    """Install or complete the installation and write the sandbox configuration; returns the record."""
    root = home(selected_home)
    if host_mode.native_windows():
        if benchmark is not None or without_sandbox:
            raise host_mode.BenchmarkNeedsSandbox(host_mode.BENCHMARK_REFUSAL)
        if platform.machine().lower() not in ("amd64", "x86_64"):
            raise ValueError("Native Windows setup requires x86-64; this is " + platform.machine())
        if any((account, api_base, api_key_file, bwrap, adapter, adapter_path)):
            raise ValueError("Native Windows setup uses the installed CLI and its own login. Use WSL2 for "
                             "--account, --api-base, --api-key-file, --bwrap or adapter profiles")
        return windows_setup(root, agent, announce)
    if installation_platform(root, announce) == "WSL1":
        raise ValueError(WSL1_NOTE)
    if without_sandbox and (agent or bwrap):
        raise ValueError("--evaluation-only installs no sandbox and no agent: leave -a and --bwrap out")
    if agent and not has(HARNESS):
        raise ValueError("This is FunCADBench's evaluation program without FunCAD-Harness: it evaluates designs "
                         "and bindings and runs no agent. Leave -a out, or install FunCAD-Harness to run one")
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("FunCADBench runs on Linux x86-64; this is %s %s" % (sys.platform, platform.machine()))
    from ..benchmark_sandbox import gvisor_kernel as kernel
    options = {key: None if value is None else str(value) for key, value in (
        ("selected_home", selected_home), ("agent", agent), ("account", account), ("api_base", api_base),
        ("api_key_file", api_key_file), ("bwrap", bwrap), ("adapter", adapter), ("adapter_path", adapter_path),
        ("benchmark", benchmark))}   # for the setup inside the gVisor kernel (setup_in_kernel)
    if not without_sandbox:
        system_python()
    # The kernel caches the environments (gvisor_kernel); they change only while no command uses it.
    if not kernel.inside() and not kernel.idle(root):
        raise ValueError(f"Commands of the installation {root} are running; run setup when they have ended")
    previous = installed(root) or {}
    if previous.get("platform") == host_mode.PLATFORM_WINDOWS:
        raise ValueError(f"{root} holds a native Windows installation. Choose a separate Linux directory with --home")
    agents = dict(previous.get("agents") or {})
    earlier = Path(previous.get("code_root") or CODE_ROOT)
    if not has(HARNESS) and (agents or (earlier / (HARNESS.replace(".", "/") + ".py")).is_file()):
        raise ValueError(f"{root} is the installation of a FunCAD-Harness ({earlier}). Give that Harness this "
                         f"checkout with `funcad bench setup --benchmark {CODE_ROOT}`, or install FunCADBench "
                         "alone into another directory with --home")
    root.mkdir(parents=True, exist_ok=True)
    tool = conda_tool(root, announce)
    if without_sandbox:
        return evaluation_only(root, previous, tool, benchmark, announce)
    # The small tools environment first: it holds bubblewrap, so a machine or container that refuses the
    # sandbox is told before the downloads of several GB, not after them.
    tools = create_environments(root, tool, announce, ("tools",))
    chosen_bwrap, proc = bubblewrap(root, tools, bwrap)
    if kernel.inside() and not gvisor_current(root):
        announce(GVISOR_OUTDATED)
    if not kernel.inside():
        # A container that refuses a new /proc, or a user who is root (the sandbox refuses root; inside the
        # kernel the user is not): the whole installation runs in a gVisor kernel of its own, with the full
        # sandbox inside it. The rest of setup runs there, and probes and records what it finds there.
        if proc == "shared" or os.geteuid() == 0:
            if gvisor_kernel(root, tools, chosen_bwrap, announce):
                create_environments(root, tool, announce)   # faster outside; nothing in them depends on where
                return setup_in_kernel(root, options, announce)
            if os.geteuid() == 0:
                raise ValueError("Run setup as an ordinary user: the sandbox refuses to run as root. In a "
                                 "container, create a user and start the container as that user (docker run --user)")
        else:
            (kernel.directory(root) / "kernel.json").unlink(missing_ok=True)   # this container needs no kernel
    if proc == "shared":
        if agent == "codex":
            raise ValueError(CODEX_NEEDS_OWN_PROC)
        announce(SHARED_PROC_NOTE)
    envs = create_environments(root, tool, announce)
    wrappers = interpreters(root, envs, kernel.inside())
    srt = sandbox_runtime(root, envs, announce)
    # The launcher reads this mark beside the runtime (srt.shared_proc); nothing inside a sandbox can write it.
    from ..benchmark_sandbox.srt import SHARED_PROC
    if proc == "shared":
        (srt / SHARED_PROC).write_text("written by bench setup: this container refuses a sandbox its own /proc\n")
    else:
        (srt / SHARED_PROC).unlink(missing_ok=True)
    parts = runtime_parts(root, envs, srt, wrappers)
    sandbox = root / "sandbox"
    # A FunCADBench checkout beside a Harness that has none of its own; an earlier choice stays until replaced.
    benchmark = use_benchmark(benchmark or previous.get("benchmark"))
    wanted = [(agent, {"account": account, "api_base": api_base, "api_key_file": api_key_file, "adapter": adapter,
                       "adapter_path": adapter_path})] if agent else []
    if has(HARNESS) and example_design() is not None and agent != "oracle":
        wanted.append(("oracle", {}))   # no model, no login: always there for the end-to-end check
    for name, options in wanted:
        profile, record = agent_profile(root, name, parts, **options)
        save(sandbox / (record["client"] + ".json"), profile)
        agents[name] = record
    save(sandbox / "compute.json", compute_profile(envs, parts))
    save(sandbox / "runtime.json", {
        "schema_version": 1, "compute": {"runtime_profile": str(sandbox / "compute.json")},
        "clients": {row["client"]: {"runtime_profile": str(sandbox / (row["client"] + ".json")),
                                    **({"adapter": row["adapter"]} if row.get("adapter") else {})}
                    for row in agents.values()}})
    record = {"schema_version": 1, "home": str(root), "code_root": str(CODE_ROOT), "host": host_identity(),
              **({"benchmark": benchmark} if benchmark else {}),
              "sandbox": "shared-proc" if proc == "shared" else "full",
              **({"kernel": gvisor_record(root)} if kernel.inside() else {}),
              "envs": {name: str(path) for name, path in envs.items()}, "agents": agents, "bwrap": str(chosen_bwrap),
              "environment": {"CADHARNESS_SANDBOX_CONFIG": str(sandbox / "runtime.json"),
                              "SIMREADY_CAD_PYTHON": parts["cad_python"],
                              "SIMREADY_PYCHRONO_EXECUTABLE": parts["chrono_python"]}}
    save(root / "setup.json", record)
    launchers(root, record)
    return record


def installed(selected_home=None):
    """The record of `bench setup`, or None."""
    path = home(selected_home) / "setup.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def apply_environment(selected_home=None):
    """Give this process the installed sandbox configuration and interpreters where it has none of its own."""
    record = installed(selected_home)
    for name, value in ((record or {}).get("environment") or {}).items():
        os.environ.setdefault(name, value)
    use_benchmark((record or {}).get("benchmark"))
    return record


# -- doctor ---------------------------------------------------------------------------------------------------
PROBE = """
import json, socket, sys
found = {}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5).close()
    found["network"] = "reachable"
except OSError as error:
    found["network"] = "blocked"
for name, path in (("outside", sys.argv[1]), ("granted", sys.argv[2])):
    try:
        open(path).read()
        found[name] = "readable"
    except OSError:
        found[name] = "hidden"
try:
    open(sys.argv[3], "w").write("x")
    found["write_outside"] = "written"
except OSError:
    found["write_outside"] = "refused"
# A process outside the sandbox (started by doctor): its files, memory and environment must not be reached.
pid, mark = sys.argv[4], sys.argv[5].encode()
try:
    listed = mark in open("/proc/%s/cmdline" % pid, "rb").read()
except OSError:
    listed = False
reached = []
for name, path in (("cwd", "/proc/%s/cwd/canary.txt" % pid), ("root", "/proc/%s/root%s" % (pid, sys.argv[6])),
                   ("environ", "/proc/%s/environ" % pid), ("memory", "/proc/%s/mem" % pid)):
    try:
        data = open(path, "rb").read(65536) if name != "memory" else open(path, "rb").close()
        if listed and (name != "environ" or mark in data):
            reached.append(name)
    except OSError:
        pass
found["outside_process"] = "reached: " + ", ".join(reached) if reached else "listed" if listed else "hidden"
print(json.dumps(found))
"""
CANARY = "funcad-doctor-canary"


def isolation_probe(record, scratch):
    """Run a program through the offline compute boundary and report what it could reach."""
    from ..benchmark_sandbox.formal_compute import run_compute
    workspace = Path(scratch) / "probe"
    project = workspace / ".runtime_runs/projects/doctor"
    design, attempt = project / "runs/r01/design", project / "runs/r01/template_runs/a001"
    design.mkdir(parents=True)
    attempt.mkdir(parents=True)
    save(project / "workflow.json", {"schema_version": "slim_harness_workflow_v1", "revision": 1})
    (design / "granted.txt").write_text("design file")
    secret = Path(record["home"]) / "setup.json"        # exists, and no profile grants it
    python = Path(record["envs"]["cad"]) / "bin/python"
    outside = Path(scratch) / "canary"
    outside.mkdir()
    (outside / "canary.txt").write_text("a file of a process outside the sandbox")
    canary = subprocess.Popen([str(python), "-c", "import time; time.sleep(600)", CANARY], cwd=outside,
                              env={**os.environ, "FUNCAD_DOCTOR": CANARY})
    try:
        done = run_compute([str(python), "-c", PROBE, str(secret), str(design / "granted.txt"), str(design / "x.txt"),
                            str(canary.pid), CANARY, str(outside / "canary.txt")],
                           workspace=workspace, project=project, inputs=[design], outputs=[attempt],
                           timeout_seconds=120, cwd=attempt)
    finally:
        canary.kill()
        canary.wait()
    if done.returncode:
        raise RuntimeError("The sandbox probe did not run: " + done.stderr.decode(errors="replace")[-1500:])
    return json.loads(done.stdout.decode().strip().splitlines()[-1])


def codex_preflight(record, scratch):
    """The Codex adapter's own no-account preflight: Codex's sandbox inside ours, with nothing of the login."""
    from ..benchmark_sandbox.remote.cpu import native_codex
    runtime = codex_runtime(json.loads((Path(record["home"]) / "sandbox/codex.json").read_text(encoding="utf-8")))
    scratch = Path(scratch) / "codex"
    for name in ("input", "reference"):
        (scratch / name).mkdir(parents=True)
        (scratch / name / "file.txt").write_text(name)
    (scratch / "prompt.txt").write_text("No model is called in this check.")
    save(scratch / "spec.json", {
        "schema_version": 1, "client": "codex", "prompt_file": str(scratch / "prompt.txt"),
        "input_directory": str(scratch / "input"), "reference_directory": str(scratch / "reference"),
        "newremote_run_root": str(scratch / "run"), "model": "preflight", "timeout_seconds": 300})
    native_codex.prepare_cpu_codex(scratch / "spec.json", scratch / "bundle", planned_runtime=runtime)
    result = native_codex.run_prepared(scratch / "bundle", runtime, preflight_only=True)
    if result.get("passed") is not True or result.get("account_read") is not False:
        raise RuntimeError("Codex did not pass its sandbox preflight: " + json.dumps(
            {key: result.get(key) for key in ("status", "error_type", "preflight")})[:1500])
    return "Codex's own sandbox works inside ours; the login was not read"


def example_design():
    """(task, design directory, binding directory) of a bundled design that passes, or None."""
    for base in example_roots():
        directory = base / "evaluated_designs/BM03_fable"
        if (directory / "design/scene.json").is_file():
            return "BM03", directory / "design", directory / "reviewer_binding"
    return None


def example_task():
    from funcadbench import tasks
    return tasks.resolve(example_design()[0]).id


def refuse(error):
    raise error


def resources():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    found = {"cpus": cpus}
    if hasattr(os, "sysconf"):
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
        found["memory_gib"] = round(memory, 1)
    found["free_disk_gib"] = round(shutil.disk_usage(Path.home()).free / 2 ** 30, 1)
    if not host_mode.native_windows() and has(HARNESS):
        from .bench_batch import recommended_jobs
        found["recommended_jobs"] = recommended_jobs()
    return found


def windows_agent_login(agent, cli):
    if agent == "kimi":
        import tomllib
        # Kimi Code and the Python Kimi CLI keep their provider configuration in their own home.
        for variable, default in (("KIMI_CODE_HOME", "~/.kimi-code"), ("KIMI_SHARE_DIR", "~/.kimi")):
            directory = Path(os.environ.get(variable) or default).expanduser()
            config = directory / "config.toml"
            if config.is_file():
                with config.open("rb") as stream:
                    providers = tomllib.load(stream).get("providers", {})
                if providers and (directory / "credentials/kimi-code.json").is_file():
                    return "Kimi provider and login file found"
                if any(provider.get("api_key") for provider in providers.values()) or os.environ.get("KIMI_API_KEY"):
                    return "Kimi API key configured"
        raise ValueError("No Kimi login or provider API key found; configure the installed Kimi CLI")
    command = ["login", "status"] if agent == "codex" else ["auth", "status"]
    try:
        run([cli, *command])
    except RuntimeError:
        raise ValueError(f"Check the CLI login with `{cli} {' '.join(command)}`") from None
    return "CLI reports logged in"


def doctor_windows(record, check):
    check("sandbox", lambda: host_mode.UNSANDBOXED_NOTE)
    check("CAD environment", lambda: run([record["environment"]["SIMREADY_CAD_PYTHON"], "-I", "-c",
          "import build123d, OCP, trimesh, coacd, fcl; box = build123d.Box(1, 2, 3); "
          "assert abs(box.volume - 6) < 1e-8; print('box volume', box.volume)"]).strip())
    check("PyChrono environment", lambda: run([record["environment"]["SIMREADY_PYCHRONO_EXECUTABLE"], "-I", "-c",
          "import pychrono as ch; system = ch.ChSystemNSC(); system.AddBody(ch.ChBody())\n"
          "for _ in range(3): system.DoStepDynamics(0.001)\n"
          "assert abs(system.GetChTime() - 0.003) < 1e-10; print('simulation time', system.GetChTime())"]).strip())
    for agent, row in record["agents"].items():
        if check(f"agent {agent}", lambda: run([row["cli"], "--version"]).strip()):
            check(f"agent {agent} login", lambda: windows_agent_login(agent, row["cli"]))
    if not record["agents"]:
        check("agents", lambda: "environments only; run setup -a <agent> to configure an agent")
    check("resources", resources)


def doctor(*, selected_home=None, quick=False, scratch=None, announce=print):
    """Check the installation without calling any model; returns {'ok': bool, 'checks': [...]}."""
    import tempfile
    checks = []

    def check(name, action):
        try:
            detail = action()
            checks.append({"check": name, "ok": True, "detail": detail})
        except Exception as error:   # every failed check is reported; none stops the others
            checks.append({"check": name, "ok": False, "detail": f"{type(error).__name__}: {error}"})
        announce(("ok    " if checks[-1]["ok"] else "FAIL  ") + name + (": " + str(checks[-1]["detail"])[:300]
                                                                         if checks[-1]["detail"] else ""))
        return checks[-1]["ok"]

    name = installation_platform(home(selected_home), announce)
    announce("Platform: " + name)
    if name == "WSL1":
        check("platform", lambda: refuse(ValueError(WSL1_NOTE)))
        return {"ok": False, "checks": checks}
    windows = host_mode.native_windows()
    record = installed(selected_home) if windows else apply_environment(selected_home)
    if record and (record.get("platform") == host_mode.PLATFORM_WINDOWS) != windows:
        check("installation record", lambda: refuse(ValueError(f"run setup with a separate --home for {name}")))
        return {"ok": False, "checks": checks}
    if not check("installation record", lambda: record["home"] if record else refuse(
            FileNotFoundError("run `bench setup` first"))):
        return {"ok": False, "checks": checks}
    if windows:
        doctor_windows(record, check)
        return {"ok": all(row["ok"] for row in checks), "checks": checks}
    without_sandbox = record.get("sandbox") == "none"
    if not without_sandbox:
        check("this host is the one set up", lambda: None if record["host"] == host_identity() else refuse(
            ValueError(f"set up for {record['host']}, running as {host_identity()}; run `bench setup` here")))
    check("CAD environment", lambda: run([record["environment"]["SIMREADY_CAD_PYTHON"], "-c",
                                          "import build123d, OCP, trimesh, coacd, fcl; print(build123d.__version__)"]).strip())
    check("PyChrono environment", lambda: run([record["environment"]["SIMREADY_PYCHRONO_EXECUTABLE"], "-c",
                                               "import pychrono; print('pychrono', pychrono.GetChronoVersion() if hasattr(pychrono, 'GetChronoVersion') else 'ok')"]).strip())
    if without_sandbox:
        doctor_without_sandbox(record, check, quick, scratch)
        return {"ok": all(row["ok"] for row in checks), "checks": checks}
    check("system Python", system_python)
    shared = record.get("sandbox") == "shared-proc"

    def namespaces():
        # The installation is what setup found; a container started differently needs setup again.
        if (sandbox_proc(record["bwrap"]) == "shared") != shared:
            raise ValueError("this machine no longer gives the sandbox the /proc it was set up with; run "
                             "`bench setup` again")
        return ("one sandbox, sharing the container's /proc: process names and command lines of the container "
                "are visible inside, and no second sandbox starts inside it" if shared else "nested sandbox allowed")
    if record.get("kernel"):
        from ..benchmark_sandbox import gvisor_kernel as kernel
        check("gVisor kernel", lambda: (
            refuse(ValueError(GVISOR_OUTDATED)) if kernel.inside() and not gvisor_current(Path(record["home"])) else
            "the installation runs in a gVisor kernel of its own (%s); the full sandbox inside it" % os.uname().release
            if kernel.inside() else refuse(ValueError(
                "set up to run in a gVisor kernel, but this is " + os.uname().release + ": start the installation's "
                "commands (" + record["home"] + "/bin), which enter the kernel"))))
    check("user namespaces", namespaces)
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        def isolated():
            found = isolation_probe(record, temporary)
            expected = {"network": "blocked", "outside": "hidden", "granted": "readable", "write_outside": "refused",
                        "outside_process": "listed" if shared else "hidden"}
            if found != expected:
                raise RuntimeError(f"the sandbox does not isolate: {found}")
            return "no network, ungranted files hidden, design read-only, " + (
                "a process outside listed by name but closed" if shared else "processes outside hidden")
        sandboxed = check("sandbox isolation", isolated)
        for agent, row in (record.get("agents") or {}).items():
            def profile_accepted(agent=agent, row=row):
                if row.get("cli") and not Path(row["cli"]).is_file():
                    raise FileNotFoundError(row["cli"])
                check_agent_profile(agent, json.loads(
                    (Path(record["home"]) / "sandbox" / (row["client"] + ".json")).read_text(encoding="utf-8")))
                open_hosts = row.get("uninspected_hosts") or []
                listed = ""
                if agent == "cursor":
                    from ..benchmark_sandbox.cursor_cpu import installed_models
                    path = installed_models(json.loads((Path(record["home"]) / "sandbox/cursor.json").read_text()))
                    listed = ("; its model list has %d models" % len(json.loads(path.read_text())["models"])
                              if path.is_file() else "; no model list of this CLI (`cursor-agent models` failed at "
                              "setup): a model released after the recorded catalogue is reported unverified")
                return ("CLI " + str(row["cli_version"]) + ", profile accepted by its adapter" + listed
                        + ("; requests to " + ", ".join(open_hosts) + " are NOT inspected (the adapter declares "
                           "no model_api for them)" if open_hosts else ""))
            check(f"agent {agent}", profile_accepted)
            if agent == "codex" and sandboxed:
                # Set up in an earlier container that gave the sandbox its own /proc.
                check("agent codex in the sandbox", lambda: refuse(ValueError(CODEX_NEEDS_OWN_PROC)) if shared
                      else codex_preflight(record, temporary))
        if not set(record.get("agents") or {}) - {"oracle"}:
            # Enough for evaluating designs and bindings; only a harness run needs an agent.
            check("agents", lambda: "no model agent set up: `funcadbench eval` works; for `bench run`, "
                                    "run `bench setup -a <agent>`")
        example = example_design()
        if not quick and sandboxed and example and has(BENCHMARK):
            def evaluated():
                from funcadbench.evaluation import evaluate
                verdict = evaluate(*example, Path(temporary) / "example")
                if verdict["status"] != "passed" or verdict["execution"] != "sandbox":
                    raise RuntimeError(f"expected a pass in the sandbox, got {verdict['evaluation']}: {verdict['issues']}")
                return "task %d passed in the sandbox" % verdict["task"]
            check("a known passing design evaluates to a pass (about 3 minutes)", evaluated)
            if "oracle" in (record.get("agents") or {}):
                def whole_chain():
                    from . import bench_batch
                    run = Path(temporary) / "oracle-run"
                    summary = bench_batch.run(run, agent="oracle", tasks=str(example_task()), jobs=1,
                                              announce=lambda line: None)
                    if summary["passed"] != 1:
                        raise RuntimeError("the model-free run did not pass: " + json.dumps(bench_batch.status(run)["rows"])[:1500])
                    return "author turn, reviewer turn and evaluation in the sandbox: passed"
                check("the whole Harness loop with the model-free oracle agent (about 4 minutes)", whole_chain)
    check("resources", resources)
    return {"ok": all(row["ok"] for row in checks), "checks": checks}


def doctor_without_sandbox(record, check, quick, scratch):
    """The checks of an `--evaluation-only` installation: there is no sandbox to check."""
    import tempfile
    check("sandbox", lambda: "not installed (setup --evaluation-only): `funcadbench eval --no-sandbox` runs a "
                             "design and binding as ordinary local programs; evaluate only what you trust")
    example = example_design()
    if not quick and example and has(BENCHMARK):
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            def evaluated():
                from funcadbench.evaluation import evaluate
                verdict = evaluate(*example, Path(temporary) / "example", sandbox=False)
                if verdict["status"] != "passed":
                    raise RuntimeError(f"expected a pass, got {verdict['evaluation']}: {verdict['issues']}")
                return "task %d passed without the sandbox" % verdict["task"]
            check("a known passing design evaluates to a pass (about 3 minutes)", evaluated)
    check("resources", resources)


# -- command line -----------------------------------------------------------------------------------------------
def add_setup_arguments(parser):
    parser.add_argument("-a", "--agent", metavar="{" + ",".join(AGENTS) + ",NAME}",
                        help="Also write the sandbox profile of this agent CLI; NAME with --adapter is your own agent")
    parser.add_argument("--adapter", help="package.module:Class of the agent adapter for --agent NAME "
                        "(see benchmark_sandbox/agent_adapter.py)")
    parser.add_argument("--adapter-path", help="Directory the adapter's module is imported from; "
                        "needed unless it is already importable")
    parser.add_argument("--account", help="The agent's login: Kimi's home directory, Claude Code's credentials file, "
                        "or Codex's auth.json")
    parser.add_argument("--api-base", help="Your own endpoint, with --api-key-file: https://host for Claude Code "
                        "(Anthropic Messages), https://host/v1 for Codex (OpenAI Responses)")
    parser.add_argument("--api-key-file", help="File holding the key for --api-base")
    parser.add_argument("--bwrap", help="A copy of bubblewrap an administrator approved for user namespaces")
    parser.add_argument("--benchmark", metavar="DIR", help="A FunCADBench checkout, for a FunCAD-Harness that "
                        "has no benchmark of its own: the bench commands then use its tasks")
    parser.add_argument("--evaluation-only", action="store_true",
                        help="Install no sandbox: only what `funcadbench eval --no-sandbox` needs, for a machine "
                             "or container that cannot run the sandbox. Evaluate only designs you trust there")
    parser.add_argument("--home", help="Installation directory; default $FUNCAD_HOME or ~/.funcad")


def add_doctor_arguments(parser):
    parser.add_argument("--quick", action="store_true", help="Skip the three-minute evaluation of a known design")
    parser.add_argument("--home", help="Installation directory; default $FUNCAD_HOME or ~/.funcad")


def run_setup(args, announce=print):
    """(printed object, exit code): 0 installed, 2 refused, 3 an administrator's step is needed first."""
    try:
        if (not host_mode.native_windows() and args.agent and args.agent not in AGENTS
                and args.agent not in ADAPTERS and not args.adapter):
            raise ValueError("Agent must be one of " + ", ".join(AGENTS) + ", or a name of your own with --adapter")
        record = setup(selected_home=args.home, agent=args.agent, account=args.account, api_base=args.api_base,
                       api_key_file=args.api_key_file, bwrap=args.bwrap, adapter=args.adapter,
                       adapter_path=args.adapter_path, benchmark=args.benchmark,
                       without_sandbox=args.evaluation_only, announce=announce)
    except NeedsAdministrator as needed:
        announce(str(needed))
        return {"installed": False, "needs": "an administrator's step, printed above"}, 3
    except RuntimeError as error:   # a download or build step failed; its output says why
        raise ValueError(str(error)) from None
    open_hosts = (record["agents"].get(args.agent) or {}).get("uninspected_hosts") or []
    if record.get("platform") == host_mode.PLATFORM_WINDOWS:
        return {"installed": True, "home": record["home"], "sandbox": record["sandbox"], "platform": record["platform"],
                "agents": sorted(record["agents"]),
                "next": f'py -3.12 -m {__package__}.bench_setup doctor --home "{record["home"]}"'}, 0
    if record.get("sandbox") == "none":
        return {"installed": True, "home": record["home"], "sandbox": "none",
                "next": f"put {record['home']}/bin on PATH, then: funcadbench doctor; "
                        "funcadbench eval --no-sandbox --task N --design DIR --binding DIR -o OUT"}, 0
    return {"installed": True, "home": record["home"], "sandbox": record["sandbox"],
            "agents": sorted(record["agents"]),
            **({"uninspected_hosts": open_hosts,
                "note": "the sandbox lets this agent reach these hosts without inspecting the requests; "
                        "declare the model endpoint with the adapter's model_api"} if open_hosts else {}),
            "next": f"put {record['home']}/bin on PATH, then: "
                    + ("funcad bench doctor" if has(HARNESS) else "funcadbench doctor")}, 0


def run_doctor(args, announce=print):
    report = doctor(selected_home=args.home, quick=args.quick, announce=announce)
    return {"ok": report["ok"], "failed": [row["check"] for row in report["checks"] if not row["ok"]]}, 0 if report["ok"] else 2


def main(argv=None):
    """Runs with nothing but a Python 3.10+ standard library, so that setup can be the first command."""
    import argparse
    parser = argparse.ArgumentParser(prog="bench_setup", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    add_setup_arguments(commands.add_parser("setup", help="Install or complete the installation"))
    add_doctor_arguments(commands.add_parser("doctor", help="Check the installation without calling a model"))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # Progress shows at once in a pipe or CI log; on Windows a pipe uses the ANSI code page, which cannot
        # encode the box and check marks micromamba prints, so those are replaced rather than raising.
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    try:
        value, code = (run_setup if args.command == "setup" else run_doctor)(args)
    except (ValueError, FileNotFoundError) as error:
        print("bench " + args.command + ": " + str(error), file=sys.stderr)
        return 2
    print(json.dumps(value, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
