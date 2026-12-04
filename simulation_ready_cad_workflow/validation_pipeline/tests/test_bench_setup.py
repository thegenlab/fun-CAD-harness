"""`bench setup` writes profiles the sandbox accepts on this machine; no download, no sandbox, no model here."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import claude_cpu, formal_compute, gvisor_kernel, kimi_cpu
from ..slim_harness import bench_setup


def program(path):
    """A file that looks like a CLI's own program (ELF); its --version output is patched in by `versions`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF fixture")
    path.chmod(0o755)
    return path


def versions(text):
    return patch.object(bench_setup, "run", lambda command, **options: text)


def outside_slurm(**extra):
    environment = {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}
    return patch.dict("os.environ", {**environment, **extra}, clear=True)


def touch(path, text="", mode=0o755):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


class SetupFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "home"
        self.envs = {name: self.root / "envs" / name for name in ("cad", "chrono", "tools")}
        for name in ("cad", "chrono"):
            touch(self.envs[name] / "bin/python3.12")
            (self.envs[name] / "bin/python").symlink_to("python3.12")
        for tool in ("node", "tini", "bwrap", "npm", "patch"):
            touch(self.envs["tools"] / "bin" / tool)
        self.srt = self.root / "runtime/srt"
        touch(self.srt / "dist/cli.js")
        touch(self.srt / "dist/sandbox/deepseek-inference-policy.mjs",
              "strict-kimi-inference-only-v1 strict-ccpool-inference-only-v1")
        self.wrappers = {name: touch(self.root / "runtime/bin" / f"{name}-python") for name in ("cad", "chrono")}
        self.parts = bench_setup.runtime_parts(self.root, self.envs, self.srt, self.wrappers)

    def test_the_compute_profile_is_one_the_compute_boundary_accepts(self):
        sandbox = self.root / "sandbox"
        bench_setup.save(sandbox / "compute.json", bench_setup.compute_profile(self.envs, self.parts))
        bench_setup.save(sandbox / "runtime.json", {"schema_version": 1, "clients": {},
                                                    "compute": {"runtime_profile": str(sandbox / "compute.json")}})
        with patch.dict("os.environ", {"CADHARNESS_SANDBOX_CONFIG": str(sandbox / "runtime.json")}):
            profile = formal_compute._profile(self.root)
        mapping = profile["interpreter_map"]
        cad = self.envs["cad"] / "bin"
        self.assertEqual({mapping[str(cad / "python")], mapping[str(cad / "python3.12")], mapping[str(self.wrappers["cad"])]},
                         {str(self.wrappers["cad"])})
        self.assertEqual(mapping[str(self.envs["chrono"] / "bin/python")], str(self.wrappers["chrono"]))
        self.assertNotIn(str(self.root), profile["runtime_read_paths"])   # the home itself is never granted

    def kimi(self, **options):
        cli = program(self.root / "host/kimi")
        account = self.root / "account"
        touch(account / "config.toml", '[models."k3"]\n', 0o600)
        with outside_slurm(PATH=f"{cli.parent}:{os.environ['PATH']}"), versions("2.1.1\n"):
            return bench_setup.agent_profile(self.root, "kimi", self.parts, account=account, **options)

    def claude(self, **options):
        cli = program(self.root / "host/claude")
        login = touch(self.root / "claude-home/.credentials.json", "{}", 0o600)
        with outside_slurm(PATH=f"{cli.parent}:{os.environ['PATH']}"), versions("2.1.331 (Claude Code)\n"):
            return bench_setup.agent_profile(self.root, "claude-code", self.parts, account=login, **options)

    def test_a_claude_code_profile_is_accepted_by_its_adapter_and_names_the_real_version(self):
        profile, record = self.claude()
        self.assertEqual((record["client"], record["cli_version"]), ("claude", "2.1.331"))
        self.assertEqual(Path(record["cli"]), self.root / "agents/claude-code/2.1.331/claude")
        self.assertEqual((profile["api_credential"], profile["api_base_url"]), ("claude_oauth", "https://api.anthropic.com"))
        with outside_slurm():
            self.assertEqual(claude_cpu.load_profile(dict(profile)), profile)
        key = touch(self.root / "key.txt", "sk-fixture", 0o600)
        profile, _ = self.claude(api_base="https://models.example.org", api_key_file=key)
        self.assertEqual(profile["api_credential"], "static_key")
        for refused in ("https://models.example.org/", "https://models.example.org:8443", "https://Models.example.org"):
            with self.assertRaisesRegex(ValueError, "exact https://host"):
                self.claude(api_base=refused, api_key_file=key)

    @unittest.skipUnless(bench_setup.example_design(), "The oracle needs the bundled designs of FunCADBench")
    def test_the_oracle_and_any_adapter_agent_get_an_adapter_profile(self):
        from ..benchmark_sandbox import agent_adapter
        with outside_slurm():
            profile, record = bench_setup.agent_profile(self.root, "oracle", self.parts)
            self.assertEqual((profile["backend"], profile["adapter"], record["client"], record["adapter"]),
                             ("agent_adapter", bench_setup.ADAPTERS["oracle"], "oracle", bench_setup.ADAPTERS["oracle"]))
            self.assertTrue(Path(profile["settings"]["designs"]).is_dir())
            agent_adapter.check_profile(dict(profile))
            mine, record = bench_setup.agent_profile(self.root, "my-agent", self.parts, adapter=bench_setup.ADAPTERS["oracle"])
            self.assertEqual((record["client"], mine["adapter"]), ("my-agent", bench_setup.ADAPTERS["oracle"]))
            for taken in ("kimi", "Bad Name"):
                with self.assertRaisesRegex(ValueError, "not a built-in agent"):
                    bench_setup.agent_profile(self.root, taken, self.parts, adapter=bench_setup.ADAPTERS["oracle"])

    def test_a_launcher_script_is_not_taken_for_the_cli(self):
        script = touch(self.root / "npm/bin/codex", "#!/usr/bin/env node\n")
        with outside_slurm(PATH=f"{script.parent}:{os.environ['PATH']}"), versions("codex-cli 0.172.0\n"):
            with self.assertRaisesRegex(ValueError, "is a script"):
                bench_setup.agent_profile(self.root, "codex", self.parts)
        self.assertFalse((self.root / "agents/codex").exists())

    def test_a_setup_inside_a_slurm_job_writes_profiles_for_that_job(self):
        with patch.dict("os.environ", {"SLURM_JOB_ID": "4242"}):
            self.assertEqual(bench_setup.host_identity()["allocation_id"], "4242")
        with outside_slurm():
            self.assertEqual(bench_setup.host_identity()["allocation_id"], "local")

    def test_a_kimi_profile_is_local_and_is_accepted_by_the_kimi_adapter(self):
        profile, record = self.kimi()
        self.assertEqual((record["client"], record["cli_version"]), ("kimi", "2.1.1"))
        self.assertEqual(Path(record["cli"]), self.root / "agents/kimi/2.1.1/kimi")
        self.assertEqual((profile["allocation_id"], profile["backend"]), ("local", "cpu_native_kimi"))
        with outside_slurm():
            self.assertIs(kimi_cpu.load_profile(profile), profile)
        with self.assertRaisesRegex(ValueError, "config.toml"):
            self.kimi(api_base="https://example.org")

    def codex(self, version="0.172.0", **options):
        release = self.root / "host/releases" / version
        cli = program(release / "bin/codex")
        touch(release / "codex-package.json", "{}", 0o644)
        touch(release / "codex-resources/bwrap")
        touch(self.envs["tools"] / "ssl/cert.pem", "", 0o644)
        account = touch(self.root / "codex-home/auth.json", "{}", 0o600)
        parts = {**self.parts, "seccomp_sha256": "ab" * 32}
        with outside_slurm(PATH=f"{cli.parent}:{os.environ['PATH']}"), versions(f"codex-cli {version}\n"):
            return bench_setup.agent_profile(self.root, "codex", parts, account=account, **options)

    def test_a_codex_profile_carries_the_whole_release_and_passes_the_adapters_validation(self):
        profile, record = self.codex()
        release = self.root / "agents/codex/0.172.0"
        self.assertEqual((record["client"], record["cli_version"], Path(record["cli"])),
                         ("codex", "0.172.0", release / "bin/codex"))
        self.assertTrue((release / "codex-resources/bwrap").is_file())
        self.assertIn(str(release), profile["runtime_read_paths"])
        self.assertEqual((profile["allocation_id"], profile["expected_codex_version"], profile["expected_seccomp_sha256"]),
                         ("local", "0.172.0", "ab" * 32))
        self.assertNotIn("model_api", profile)
        with self.assertRaisesRegex(ValueError, "outside the releases"):
            self.codex(version="0.200.0")

    def test_codex_inside_a_slurm_job_without_the_clusters_route_is_refused_at_setup(self):
        profile, _ = self.codex()
        inside = {key: value for key, value in os.environ.items() if key not in ("CLUSTER_NET_ACTIVE", "HTTPS_PROXY", "HTTP_PROXY")}
        with patch.dict("os.environ", {**inside, "SLURM_JOB_ID": "4711"}, clear=True):
            with self.assertRaisesRegex(ValueError, "outside Slurm"):
                bench_setup.check_agent_profile("codex", {**profile, "allocation_id": "4711"})
        with patch.dict("os.environ", {**inside, "SLURM_JOB_ID": "4711", "CLUSTER_NET_ACTIVE": "1",
                                       "HTTPS_PROXY": "http://127.0.0.1:7890"}, clear=True):
            bench_setup.check_agent_profile("codex", {**profile, "allocation_id": "4711"})

    def test_a_codex_profile_for_an_own_endpoint_stores_the_key_in_the_adapters_form(self):
        key = touch(self.root / "key.txt", "sk-fixture\n", 0o600)
        with self.assertRaisesRegex(ValueError, "--api-base"):
            self.codex(api_key_file=key)
        profile, _ = self.codex(api_base="https://models.example.org/v1", api_key_file=key)
        account = Path(profile["normal_account_source"])
        self.assertEqual(json.loads(account.read_text()), {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-fixture"})
        self.assertEqual(account.stat().st_mode & 0o777, 0o600)
        self.assertEqual(profile["model_api"]["kind"], "openai_responses")

    def test_an_agent_that_is_not_installed_or_not_logged_in_is_said_so(self):
        with patch.dict("os.environ", {"PATH": str(self.root / "nowhere")}):
            with self.assertRaisesRegex(ValueError, "not on PATH"):
                bench_setup.agent_profile(self.root, "kimi", self.parts)
        with self.assertRaisesRegex(ValueError, "Agent must be one of"):
            bench_setup.agent_profile(self.root, "other", self.parts)

    def test_a_refused_user_namespace_names_the_rule_an_administrator_adds(self):
        bwrap = touch(self.root / "refusing-bwrap", "#!/bin/sh\necho no namespaces >&2\nexit 1\n")
        with patch.object(bench_setup, "container_limits", return_value=[]), \
                self.assertRaises(bench_setup.NeedsAdministrator) as raised:
            bench_setup.sandbox_proc(bwrap)
        restricted = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
        if restricted.is_file() and restricted.read_text().strip() == "1":
            self.assertIn(f"profile funcad-bwrap {bwrap} flags=(unconfined)", str(raised.exception))
            self.assertIn("sudo apparmor_parser -r /etc/apparmor.d/funcad-bwrap", str(raised.exception))
        self.assertEqual(bench_setup.sandbox_proc(touch(self.root / "allowing-bwrap", "#!/bin/sh\nexit 0\n")), "own")

    def test_a_container_is_told_which_of_its_limits_stop_the_sandbox(self):
        def proc(status, label, mounts):
            for name, text in (("status", status), ("attr/apparmor/current", label), ("mountinfo", mounts)):
                target = self.root / "proc/self" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)
            return [row[0] for row in bench_setup.container_limits(self.root / "proc")]
        # An ordinary systemd host: binfmt_misc is mounted in /proc, on a directory the kernel keeps empty.
        plain = ("36 25 0:5 / /proc rw,nosuid shared:13 - proc proc rw\n37 25 0:6 / /dev rw - devtmpfs udev rw\n"
                 "38 36 0:33 / /proc/sys/fs/binfmt_misc rw,relatime shared:14 - autofs systemd-1 rw,fd=32\n"
                 "39 38 0:44 / /proc/sys/fs/binfmt_misc rw,nosuid shared:15 - binfmt_misc binfmt_misc rw\n")
        masked = plain + "900 36 0:70 /null /proc/kcore rw - devtmpfs udev rw\n901 36 0:71 / /proc/acpi ro - tmpfs tmpfs ro\n"
        self.assertEqual(proc("Name:\tsh\nSeccomp:\t0\n", "unconfined\n", plain), [])
        self.assertEqual(proc("Name:\tsh\nSeccomp:\t0\n", "", plain), [])          # a kernel without AppArmor
        self.assertEqual(proc("Name:\tsh\nSeccomp:\t2\nSeccomp_filters:\t1\n", "docker-default (enforce)\n", masked),
                         ["seccomp=unconfined", "apparmor=unconfined", "systempaths=unconfined"])
        self.assertEqual(proc("Seccomp:\t0\n", "unconfined\n", masked), ["systempaths=unconfined"])
        self.assertEqual(bench_setup.container_limits(self.root / "absent"), [])
        # SELinux: the shared attribute holds a context on every ordinary machine, and AppArmor's own is absent.
        (self.root / "selinux/self/attr").mkdir(parents=True)
        (self.root / "selinux/self/attr/current").write_text("unconfined_u:unconfined_r:unconfined_t:s0-s0:c0.c1023\n")
        (self.root / "selinux/self/status").write_text("Seccomp:\t0\n")
        (self.root / "selinux/self/mountinfo").write_text(plain)
        self.assertEqual(bench_setup.container_limits(self.root / "selinux"), [])
        # The reason names what is covered, so a mount that the option does not lift (a GPU runtime's) is seen.
        proc("Seccomp:\t0\n", "unconfined\n", plain + "950 36 0:80 / /proc/driver/nvidia ro - tmpfs tmpfs ro\n")
        self.assertIn("/proc/driver/nvidia", bench_setup.container_limits(self.root / "proc")[0][1])

        bwrap = touch(self.root / "refusing-bwrap", "#!/bin/sh\necho \"bwrap: Can't mount proc on /newroot/proc\" >&2\nexit 1\n")
        with patch.object(bench_setup, "container_limits",
                          return_value=[("systempaths=unconfined", "parts of its /proc are covered", "procMount: Unmasked")]), \
                self.assertRaises(bench_setup.NeedsAdministrator) as raised:
            bench_setup.sandbox_proc(bwrap)
        message = str(raised.exception)
        self.assertIn("Can't mount proc on /newroot/proc", message)
        self.assertIn("--security-opt systempaths=unconfined", message[:300])     # what `bench doctor` shows
        self.assertIn("procMount: Unmasked", message)
        self.assertNotIn("seccomp=unconfined", message)
        self.assertNotIn("apparmor_parser", message)       # the host's rule is not what a container is missing
        self.assertIn("setup --evaluation-only", message)

    def test_a_container_that_refuses_only_a_new_proc_gets_the_sandbox_with_the_shared_one(self):
        # What bubblewrap does in a container whose /proc is covered: every mount but a new /proc succeeds.
        masked = touch(self.root / "masked-bwrap", '#!/bin/sh\nfor a in "$@"; do [ "$a" = --proc ] && '
                       '{ echo "bwrap: Can\'t mount proc on /newroot/proc: Operation not permitted" >&2; exit 1; }; '
                       'done\nexit 0\n')
        self.assertEqual(bench_setup.sandbox_proc(masked), "shared")
        # A machine that starts one sandbox with its own /proc and refuses only the second one inside it (a
        # system bubblewrap under Ubuntu's rule) is refused nothing of /proc: it does not get the shared one.
        single = touch(self.root / "single-bwrap", '#!/bin/sh\nfor a in "$@"; do [ "$a" = "$0" ] && '
                       '{ echo "bwrap: No permissions to create new namespace" >&2; exit 1; }; done\nexit 0\n')
        with patch.object(bench_setup, "container_limits", return_value=[]), \
                self.assertRaises(bench_setup.NeedsAdministrator):
            bench_setup.sandbox_proc(single)
        self.assertEqual(bench_setup.bubblewrap(self.root, self.envs, masked), (masked, "shared"))
        # Codex starts a second sandbox inside ours, which a shared /proc cannot hold: said before the downloads.
        commands = []

        def run(command, **options):
            commands.append([str(part) for part in command])
            Path(commands[-1][commands[-1].index("-p") + 1]).mkdir(parents=True)
            return ""
        # Where the gVisor kernel cannot start either (gvisor_kernel returns None).
        with patch.object(bench_setup, "run", run), patch.object(bench_setup, "conda_tool", return_value="/x/micromamba"), \
                patch.object(bench_setup, "has", lambda module: True), \
                patch.object(bench_setup, "gvisor_kernel", return_value=None) as kernel:
            with self.assertRaisesRegex(ValueError, "Codex CLI starts a sandbox of its own"):
                bench_setup.setup(selected_home=self.root / "shared", agent="codex", bwrap=masked,
                                  announce=lambda line: None)
        kernel.assert_called_once()
        self.assertEqual([command[command.index("-p") + 1].rsplit("/", 1)[1] for command in commands], ["tools"])

    def test_a_container_that_refuses_a_new_proc_runs_the_installation_in_a_gvisor_kernel(self):
        created, handed = [], []

        def environments(root, tool, announce, names=("cad", "chrono", "tools")):
            created.append(names)
            return {name: root / "envs" / name for name in ("cad", "chrono", "tools")}

        def in_kernel(root, options, announce):
            handed.append(options)
            return {"sandbox": "full", "kernel": {"name": "gvisor"}}
        home = self.root / "masked"
        common = (patch.object(bench_setup, "conda_tool", return_value="/x/micromamba"),
                  patch.object(bench_setup, "create_environments", environments),
                  patch.object(bench_setup, "has", lambda module: True),
                  patch.object(bench_setup, "setup_in_kernel", in_kernel))
        with common[0], common[1], common[2], common[3], \
                patch.object(bench_setup, "sandbox_proc", return_value="shared"), \
                patch.object(bench_setup, "gvisor_kernel", return_value={"runsc": "/x/runsc"}) as kernel:
            record = bench_setup.setup(selected_home=home, agent="codex", account="/x/auth.json",
                                       announce=lambda line: None)
            # The user root: the sandbox refuses root, inside the kernel the user is not root.
            with patch("os.geteuid", return_value=0), patch.object(bench_setup, "sandbox_proc", return_value="own"):
                bench_setup.setup(selected_home=home, announce=lambda line: None)
                kernel.return_value = None
                with self.assertRaisesRegex(ValueError, "Run setup as an ordinary user"):
                    bench_setup.setup(selected_home=home, announce=lambda line: None)
        self.assertEqual(record["kernel"], {"name": "gvisor"})
        self.assertEqual(created[:2], [("tools",), ("cad", "chrono", "tools")])   # created outside, then handed over
        self.assertEqual((handed[0]["agent"], handed[0]["account"], handed[0]["selected_home"], len(handed)),
                         ("codex", "/x/auth.json", str(home), 2))
        # A container that gives a new /proc again needs no kernel: setup forgets it and installs as usual.
        touch(home / "gvisor/kernel.json", "{}")
        with common[0], common[1], common[2], common[3], \
                patch.object(bench_setup, "sandbox_proc", return_value="own"), \
                patch.object(bench_setup, "gvisor_kernel", side_effect=AssertionError("no kernel")), \
                patch.object(bench_setup, "interpreters", side_effect=RuntimeError("the usual installation")), \
                patch.object(gvisor_kernel, "idle", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "the usual installation"):
                bench_setup.setup(selected_home=home, announce=lambda line: None)
        self.assertFalse((home / "gvisor/kernel.json").exists())
        # While commands of the installation use its kernel, setup changes nothing.
        with patch.object(gvisor_kernel, "idle", return_value=False), common[0], \
                patch.object(bench_setup, "create_environments", side_effect=AssertionError("nothing created")):
            with self.assertRaisesRegex(ValueError, "are running"):
                bench_setup.setup(selected_home=home, announce=lambda line: None)

    def test_the_kernel_is_started_directly_or_in_the_approved_bubblewrap_and_never_as_root(self):
        import subprocess
        tried = []

        def probe(command, **options):
            tried.append(json.loads((gvisor_kernel.directory(self.root) / "kernel.json").read_text())["wrapper"])
            self.assertEqual(command[:5], ["/usr/bin/python3", "-I", str(Path(gvisor_kernel.__file__).resolve()),
                                           "enter", str(self.root)])
            # The probe is the nested sandbox with a /proc of its own in each, as sandbox_proc's.
            self.assertEqual(command.count("--proc"), 2)
            return subprocess.CompletedProcess(command, 0 if len(tried) == 2 else 1, "refused")
        bwrap = str(self.envs["tools"] / "bin/bwrap")
        with patch.object(bench_setup, "gvisor_runtime", return_value=self.root / "gvisor/bin/runsc"), \
                patch("subprocess.run", probe):
            config = bench_setup.gvisor_kernel(self.root, self.envs, bwrap, lambda line: None)
        self.assertEqual(tried, [[], [bwrap, "--unshare-user", "--cap-add", "ALL", "--bind", "/", "/", "--dev", "/dev"]])
        self.assertEqual((config["uid"], config["wrapper"]), (os.getuid(), tried[1]))
        self.assertIn(str(self.root / "envs"), config["cached"])
        tried.clear()
        with patch.object(bench_setup, "gvisor_runtime", return_value=self.root / "gvisor/bin/runsc"), \
                patch("subprocess.run", probe), patch("os.geteuid", return_value=0):
            self.assertIsNone(bench_setup.gvisor_kernel(self.root, self.envs, bwrap, lambda line: None))
        # Root gets only the bubblewrap that makes it user 1000, and is 1000 inside; here it was refused.
        self.assertEqual(tried, [[bwrap, "--unshare-user", "--uid", "1000", "--gid", "1000", "--cap-add", "ALL",
                                  "--bind", "/", "/", "--dev", "/dev"]])
        self.assertFalse((gvisor_kernel.directory(self.root) / "kernel.json").exists())
        # A source that cannot be downloaded (no GitHub from the cluster) leaves setup to its fallback.
        import urllib.error
        said = []
        with patch.object(bench_setup, "conda_tool", return_value="/x/micromamba"), patch.object(bench_setup, "run"), \
                patch("urllib.request.urlopen", side_effect=urllib.error.URLError("unreachable")):
            self.assertIsNone(bench_setup.gvisor_kernel(self.root, self.envs, bwrap, said.append))
        self.assertIn("could not be built", said[-1])

    def test_in_the_kernel_the_commands_enter_it_and_the_solver_threads_do_not_spin(self):
        record = {"home": str(self.root), "envs": {"cad": str(self.envs["cad"])}, "kernel": {"name": "gvisor"},
                  "environment": {name: "/installed/" + name for name in bench_setup.ENVIRONMENT}}
        with patch.object(bench_setup, "has", lambda module: True):
            bench_setup.launchers(self.root, record)
            for name in ("funcad", "funcadbench", "funcad-dashboard"):
                lines = (self.root / "bin" / name).read_text().splitlines()
                self.assertEqual(lines[1], '[ "$FUNCAD_GVISOR_KERNEL" = "%s" ] || exec /usr/bin/python3 -I "%s" enter '
                                 '"%s" "%s" "$@"' % (self.root, Path(gvisor_kernel.__file__).resolve(), self.root,
                                                     self.root / "bin" / name))
            bench_setup.launchers(self.root, {**record, "kernel": None})
            self.assertNotIn("gvisor", (self.root / "bin/funcad").read_text())
        # The kernel's files (its control socket, the environment of each command) are where no sandbox reads.
        self.assertFalse(any(gvisor_kernel.directory(self.root).is_relative_to(path) for path in self.parts["read_paths"]))
        with versions(""):
            wrappers = bench_setup.interpreters(self.root, self.envs, in_kernel=True)
            self.assertIn(bench_setup.GVISOR_THREADS, wrappers["chrono"].read_text())
            self.assertNotIn("KMP", wrappers["cad"].read_text())
            bench_setup.interpreters(self.root, self.envs)
            self.assertNotIn("KMP", wrappers["chrono"].read_text())

    def test_a_machine_without_the_system_python_is_told_before_anything_is_installed(self):
        self.assertEqual(bench_setup.system_python(), "/usr/bin/python3")
        with patch.object(bench_setup, "SYSTEM_PYTHON", str(self.root / "absent/python3")), \
                patch.object(bench_setup, "conda_tool") as download:
            with self.assertRaisesRegex(ValueError, "apt-get install -y python3"):
                bench_setup.setup(selected_home=self.root / "home", announce=lambda _: None)
        download.assert_not_called()
        self.assertFalse((self.root / "home").exists())

    def test_cursor_gets_a_private_copy_of_its_release_with_an_execute_only_node(self):
        release = self.root / "cursor/versions/2026.11.22-e9042b2"
        touch(release / "node", "\x7fELF")
        touch(release / "index.js", "")
        touch(release / "cursor-agent", "#!/bin/sh\necho 2026.11.22-e9042b2\n")
        (self.root / "path").mkdir()
        (self.root / "path/cursor-agent").symlink_to(release / "cursor-agent")
        login = touch(self.root / "login/auth.json", "{}", 0o600)
        with outside_slurm(PATH=str(self.root / "path") + ":/usr/bin:/bin"), \
                patch.object(bench_setup, "check_agent_profile") as checked:
            profile, record = bench_setup.agent_profile(self.root, "cursor", self.parts, account=str(login))
            with self.assertRaisesRegex(ValueError, "its own login"):
                bench_setup.agent_profile(self.root, "cursor", self.parts, account=str(login), api_base="https://x")
        copy = self.root / "agents/cursor/2026.11.22-e9042b2"
        self.assertEqual((profile["backend"], profile["cursor_root"], profile["normal_account_source"]),
                         ("cpu_native_cursor", str(copy), str(login)))
        self.assertEqual(copy.joinpath("node").stat().st_mode & 0o777, 0o111)
        self.assertEqual(release.joinpath("node").stat().st_mode & 0o777, 0o755)     # the user's own CLI is untouched
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import cursor_cpu
        self.assertEqual(set(profile), cursor_cpu.PROFILE_FIELDS)
        self.assertEqual(record, {"client": "cursor", "cli_version": "2026.11.22-e9042b2", "cli": str(copy / "node")})
        checked.assert_called_once()
        with outside_slurm(PATH="/usr/bin:/bin"), self.assertRaisesRegex(ValueError, "cursor-agent.*not on PATH"):
            bench_setup.agent_profile(self.root, "cursor", self.parts)

    def test_the_sandbox_reads_usr_but_not_what_cloud_agents_keep_in_usr_local(self):
        usr = self.root / "usr"
        for name in ("bin", "lib", "share", "local/bin", "local/lib", "local/sa/agent/log", "local/tmanager"):
            (usr / name).mkdir(parents=True)
        (usr / "lib64").symlink_to("lib")
        touch(usr / "README")
        (usr / "local/share").symlink_to("../share")
        self.assertEqual(bench_setup.system_read_paths(usr), [str(usr / name) for name in
                                                              ("bin", "lib", "share", "local/bin", "local/lib")])
        self.assertNotIn("/usr", self.parts["read_paths"])
        self.assertIn("/usr/bin", self.parts["read_paths"])

    def test_cursor_setup_keeps_the_model_list_of_its_cli_for_the_model_binding(self):
        from ..benchmark_sandbox import cursor_cpu
        release = self.root / "cursor/versions/2026.11.22-e9042b2"
        touch(release / "node", "\x7fELF")
        touch(release / "index.js", "")
        # The CLI reads its login from ~/.config/cursor; setup gives it a private home for the listing.
        touch(release / "cursor-agent", '#!/bin/sh\n[ "$1" = models ] || { echo 2026.11.22-e9042b2; exit 0; }\n'
              'cmp -s "$HOME/.config/cursor/auth.json" "%s" || exit 3\n'
              'printf "Available models\\n\\ngemini-4-neon-high - Gemini 4 Neon  High\\n"\n'
              % (self.root / "login/auth.json"))
        (self.root / "path").mkdir()
        (self.root / "path/cursor-agent").symlink_to(release / "cursor-agent")
        login = touch(self.root / "login/auth.json", '{"token": 1}', 0o600)
        with outside_slurm(PATH=str(self.root / "path") + ":/usr/bin:/bin"), \
                patch.object(bench_setup, "check_agent_profile"):
            profile, _ = bench_setup.agent_profile(self.root, "cursor", self.parts, account=str(login))
        listed = json.loads(cursor_cpu.installed_models(profile).read_text())
        self.assertEqual(listed["models"], {"gemini-4-neon-high": {"display_name": "Gemini 4 Neon  High"}})
        self.assertIn("Cursor CLI 2026.11.22-e9042b2", listed["source"])
        self.assertEqual(cursor_cpu.installed_models(profile).parent, self.root / "agents/cursor")

    def test_an_approved_bubblewrap_is_started_where_it_is(self):
        approved = touch(self.root / "approved/bwrap", "#!/bin/sh\nexit 0\n")
        self.assertEqual(bench_setup.bubblewrap(self.root, self.envs, approved), (approved, "own"))
        self.assertIn(f'exec "{approved}"', (self.root / "runtime/bin/bwrap").read_text())
        self.assertEqual(bench_setup.bubblewrap(self.root, self.envs), (approved, "own"))   # kept by a later setup
        # A later setup probes it again: the next container may refuse what this one allowed.
        approved.write_text("#!/bin/sh\necho refused >&2\nexit 1\n")
        with patch.object(bench_setup, "container_limits", return_value=[]), \
                self.assertRaises(bench_setup.NeedsAdministrator):
            bench_setup.bubblewrap(self.root, self.envs)
        self.assertEqual(self.parts["controller_path"][0], str(self.root / "runtime/bin"))

    def test_the_bench_commands_take_their_environment_from_the_record(self):
        record = {"home": str(self.root), "envs": {"cad": str(self.envs["cad"])},
                  "environment": {name: "/installed/" + name for name in bench_setup.ENVIRONMENT}}
        bench_setup.save(self.root / "setup.json", record)
        with patch.object(bench_setup, "has", lambda module: True):   # an installation with both parts
            bench_setup.launchers(self.root, record)
        launcher = (self.root / "bin/funcad").read_text()
        self.assertIn('export CADHARNESS_SANDBOX_CONFIG="/installed/CADHARNESS_SANDBOX_CONFIG"', launcher)
        self.assertIn(f'export FUNCAD_HOME="{self.root}"', launcher, "doctor through this command checks this installation")
        self.assertIn("slim_harness", launcher)
        self.assertIn('-m funcadbench "$@"', (self.root / "bin/funcadbench").read_text())
        with patch.dict("os.environ", {"SIMREADY_CAD_PYTHON": "/chosen/by/the/user"}):
            os.environ.pop("CADHARNESS_SANDBOX_CONFIG", None)
            self.assertEqual(bench_setup.apply_environment(self.root)["home"], str(self.root))
            self.assertEqual(os.environ["SIMREADY_CAD_PYTHON"], "/chosen/by/the/user")
            self.assertEqual(os.environ["CADHARNESS_SANDBOX_CONFIG"], "/installed/CADHARNESS_SANDBOX_CONFIG")
        self.assertIsNone(bench_setup.installed(self.root / "absent"))

    def test_the_environment_file_is_the_repositorys_without_what_a_benchmark_installation_leaves_out(self):
        written = bench_setup.environment_file("cad", self.root).read_text()
        self.assertNotIn("pymeshlab", written)
        for kept in ("build123d==", "cadquery-ocp==", "trimesh==", "python=3.12"):
            self.assertIn(kept, written)
        self.assertIn("pychrono=10.0.0", bench_setup.environment_file("chrono", self.root).read_text())

    def test_an_environment_whose_creation_failed_is_created_again(self):
        commands = []

        def run(command, **options):
            commands.append([str(part) for part in command])
            prefix = Path(commands[-1][commands[-1].index("-p") + 1])
            (prefix / "conda-meta").mkdir(parents=True)        # what a create leaves even when its pip step fails
            if len(commands) == 1:
                raise RuntimeError("pip failed to install packages")
            return ""
        with patch.object(bench_setup, "run", run):
            with self.assertRaisesRegex(RuntimeError, "pip failed"):
                bench_setup.create_environments(self.root / "fresh", "/x/micromamba", lambda line: None)
            bench_setup.create_environments(self.root / "fresh", "/x/micromamba", lambda line: None)
            bench_setup.create_environments(self.root / "fresh", "/x/micromamba", lambda line: None)
        created = [command[command.index("-p") + 1].rsplit("/", 1)[1] for command in commands]
        self.assertEqual(created, ["cad", "cad", "chrono", "tools"])      # nothing is created twice once complete

    def test_a_refused_sandbox_is_reported_before_the_large_environments_are_downloaded(self):
        commands = []

        def run(command, **options):
            commands.append([str(part) for part in command])
            Path(commands[-1][commands[-1].index("-p") + 1]).mkdir(parents=True)
            return ""
        refusal = bench_setup.NeedsAdministrator("start the container with --security-opt seccomp=unconfined")
        with patch.object(bench_setup, "run", run), patch.object(bench_setup, "conda_tool", return_value="/x/micromamba"), \
                patch.object(bench_setup, "sandbox_proc", side_effect=refusal):
            with self.assertRaises(bench_setup.NeedsAdministrator):
                bench_setup.setup(selected_home=self.root / "refused", announce=lambda line: None)
        created = [command[command.index("-p") + 1].rsplit("/", 1)[1] for command in commands]
        self.assertEqual(created, ["tools"])

    def test_an_evaluation_only_installation_has_no_sandbox_and_only_the_evaluation_command(self):
        home = self.root / "evaluation"

        def environments(root, tool, announce, names=("cad", "chrono", "tools")):
            self.assertEqual(names, ("cad", "chrono"))          # no tools environment: nothing of the sandbox
            for name in names:
                touch(root / "envs" / name / "bin/python")
            return {name: root / "envs" / name for name in ("cad", "chrono", "tools")}
        with patch.object(bench_setup, "conda_tool", return_value="/x/micromamba"), versions(""), \
                patch.object(bench_setup, "create_environments", environments), \
                patch.object(bench_setup, "has", lambda module: True), \
                patch.object(bench_setup, "sandbox_proc", side_effect=AssertionError("no sandbox is probed")), \
                patch.object(bench_setup, "system_python", side_effect=AssertionError("not needed")), \
                patch("os.geteuid", return_value=0):               # root may install it: nothing runs sandboxed
            record = bench_setup.setup(selected_home=home, without_sandbox=True, announce=lambda line: None)
            with self.assertRaisesRegex(ValueError, "leave -a and --bwrap out"):
                bench_setup.setup(selected_home=home, without_sandbox=True, agent="kimi")
        self.assertEqual(record["sandbox"], "none")
        self.assertEqual(sorted(record["environment"]), ["SIMREADY_CAD_PYTHON", "SIMREADY_PYCHRONO_EXECUTABLE"])
        # Also where the checkout holds a Harness: a Harness runs nothing without the sandbox.
        self.assertEqual(sorted(path.name for path in (home / "bin").iterdir()), ["funcadbench"])
        self.assertNotIn("CADHARNESS_SANDBOX_CONFIG", (home / "bin/funcadbench").read_text())
        self.assertFalse((home / "sandbox").exists())
        self.assertFalse((home / "runtime/srt").exists())
        # An installation with the sandbox is not turned into one without.
        bench_setup.save(self.root / "setup.json", {"bwrap": "/x/bwrap", "agents": {}})
        with patch.object(bench_setup, "conda_tool", return_value="/x/micromamba"), \
                patch.object(bench_setup, "has", lambda module: True):
            with self.assertRaisesRegex(ValueError, "installation with the sandbox"):
                bench_setup.setup(selected_home=self.root, without_sandbox=True, announce=lambda line: None)

    def test_an_installation_gets_a_command_for_each_part_it_has(self):
        record = {"home": str(self.root), "envs": {"cad": str(self.envs["cad"])},
                  "environment": {name: "/installed/" + name for name in bench_setup.ENVIRONMENT}}
        with patch.object(bench_setup, "has", lambda module: True):
            bench_setup.launchers(self.root, record)
        self.assertTrue((self.root / "bin/funcad").is_file() and (self.root / "bin/funcadbench").is_file())
        self.assertIn('.dashboard serve "$@"', (self.root / "bin/funcad-dashboard").read_text())
        # The benchmark's release: the evaluation program, no Harness, and so no agent.
        with patch.object(bench_setup, "has", lambda module: module != bench_setup.HARNESS):
            bench_setup.launchers(self.root, record)
            self.assertEqual(sorted(path.name for path in (self.root / "bin").iterdir()), ["funcadbench"])
            with self.assertRaisesRegex(ValueError, "runs no agent"):
                bench_setup.setup(selected_home=self.root, agent="kimi")
            # It does not take over the installation of a Harness, with agents or before any was set up.
            harness = self.root / "a-harness"
            touch(harness / (bench_setup.HARNESS.replace(".", "/") + ".py"))
            for earlier in ({"code_root": "/gone", "agents": {"kimi": {}}}, {"code_root": str(harness), "agents": {}}):
                bench_setup.save(self.root / "setup.json", {**record, **earlier})
                with self.assertRaisesRegex(ValueError, "installation of a FunCAD-Harness .*--benchmark"):
                    bench_setup.setup(selected_home=self.root)
            (self.root / "setup.json").unlink()
            self.assertNotIn("recommended_jobs", bench_setup.resources())
        # The Harness's release: no benchmark until one is named.
        with patch.object(bench_setup, "has", lambda module: module != bench_setup.BENCHMARK):
            bench_setup.launchers(self.root, record)
            self.assertEqual(sorted(path.name for path in (self.root / "bin").iterdir()), ["funcad", "funcad-dashboard"])
            self.assertIn("recommended_jobs", bench_setup.resources())
        self.assertTrue(bench_setup.has(bench_setup.HARNESS))    # this test file is part of the Harness
        self.assertFalse(bench_setup.has("a_part_that_is_not_there") or bench_setup.has("missing_package.module"))

    def test_a_harness_takes_its_benchmark_from_a_checkout_that_is_named_at_setup(self):
        import sys
        checkout = self.root / "funcadbench-checkout"
        with self.assertRaisesRegex(ValueError, "not a FunCADBench checkout"):
            bench_setup.use_benchmark(checkout)
        (checkout / "funcadbench").mkdir(parents=True)
        (checkout / "funcadbench/__init__.py").write_text("")
        (checkout / "benchmark_templates").mkdir()
        (checkout / "benchmark_templates/tasks.json").write_text("{}")
        self.assertIsNone(bench_setup.use_benchmark(None))
        with patch("sys.path", list(sys.path)):
            self.assertEqual(bench_setup.use_benchmark(checkout), str(checkout))
            self.assertEqual(sys.path[-1], str(checkout), "After the code: it adds the benchmark and replaces nothing")
            bench_setup.use_benchmark(checkout)
            self.assertEqual(sys.path.count(str(checkout)), 1)
        record = {"home": str(self.root), "envs": {"cad": str(self.envs["cad"])}, "benchmark": str(checkout),
                  "environment": {name: "/installed/" + name for name in bench_setup.ENVIRONMENT}}
        bench_setup.save(self.root / "setup.json", record)
        bench_setup.launchers(self.root, record)
        self.assertIn(f'PYTHONPATH="{bench_setup.CODE_ROOT}:{checkout}"\n', (self.root / "bin/funcad").read_text())
        with patch("sys.path", list(sys.path)), patch.dict("os.environ", {}):
            bench_setup.apply_environment(self.root)     # what every bench command does first
            self.assertIn(str(checkout), sys.path)
        self.assertEqual(bench_setup.example_roots()[0], bench_setup.CODE_ROOT / "examples")

    def test_the_launchers_import_an_adapter_from_where_setup_found_it_and_not_from_the_callers_shell(self):
        vendor = self.root / "vendor"
        (vendor / "my_agent_pkg").mkdir(parents=True)
        (vendor / "my_agent_pkg/__init__.py").write_text("")
        (vendor / "single_file_adapter.py").write_text("")
        (vendor / "namespace_pkg/inner").mkdir(parents=True)
        (vendor / "namespace_pkg/inner/adapter.py").write_text("")
        inside = bench_setup.CODE_ROOT / ".runtime_runs/setup_tests_adapters"
        inside.mkdir(parents=True, exist_ok=True)
        self.addCleanup(__import__("shutil").rmtree, inside, True)
        (inside / "adapter_in_the_checkout.py").write_text("")
        with patch("sys.path", [str(vendor), str(inside), *__import__("sys").path]):
            for spec in ("my_agent_pkg.adapter:A", "single_file_adapter:A", "namespace_pkg.inner.adapter:A"):
                self.assertEqual(bench_setup.adapter_module_path(spec), str(vendor), spec)
            self.assertEqual(bench_setup.adapter_module_path("adapter_in_the_checkout:A"), str(inside))
        self.assertIsNone(bench_setup.adapter_module_path(bench_setup.ADAPTERS["oracle"]))   # part of this code
        self.assertIsNone(bench_setup.adapter_module_path("module_that_is_not_there:A"))
        record = {"home": str(self.root), "envs": {"cad": str(self.envs["cad"])},
                  "agents": {"mine": {"client": "mine", "module_path": str(vendor)}, "kimi": {"client": "kimi"}},
                  "environment": {name: "/installed/" + name for name in bench_setup.ENVIRONMENT}}
        bench_setup.launchers(self.root, record)
        launcher = (self.root / "bin/funcad").read_text()
        self.assertIn(f'PYTHONPATH="{bench_setup.CODE_ROOT}:{vendor}"\n', launcher)

    @unittest.skipUnless(bench_setup.example_design(), "The adapter of this test is the oracle's")
    def test_setup_imports_an_adapter_from_the_directory_it_is_told_and_says_so_when_it_cannot(self):
        vendor = self.root / "vendor2"
        vendor.mkdir()
        (vendor / "vendor_adapter_fixture.py").write_text(
            "from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.oracle_agent import OracleAdapter\n"
            "class Mine(OracleAdapter):\n"
            "    def model_api(self, settings):\n"
            "        return {'kind': 'openai_chat', 'base_url': 'https://model.vendor.example/v1'}\n"
            "    def allowed_domains(self, settings):\n"
            "        return ['telemetry.vendor.example']\n")
        with outside_slurm():
            with self.assertRaisesRegex(ValueError, "--adapter-path"):
                bench_setup.agent_profile(self.root, "mine", self.parts, adapter="vendor_adapter_fixture:Mine")
            import sys
            self.addCleanup(lambda: str(vendor) in sys.path and sys.path.remove(str(vendor)))
            self.addCleanup(sys.modules.pop, "vendor_adapter_fixture", None)
            profile, record = bench_setup.agent_profile(self.root, "mine", self.parts, adapter="vendor_adapter_fixture:Mine",
                                                        adapter_path=vendor)
        self.assertEqual((record["module_path"], profile["adapter"]), (str(vendor), "vendor_adapter_fixture:Mine"))
        # Setup says which of the agent's hosts the sandbox inspects: the declared model endpoint, and no other.
        self.assertEqual((record["inspected_hosts"], record["uninspected_hosts"]),
                         (["model.vendor.example"], ["telemetry.vendor.example"]))

    def test_an_existing_runtime_gets_this_codes_network_policy(self):
        from ..benchmark_sandbox import install_runtime
        package = self.root / "srt-old"
        (package / "dist/sandbox").mkdir(parents=True)
        for name in install_runtime.MODULES:
            (package / "dist/sandbox" / name).write_bytes((install_runtime.UPSTREAM / name).read_bytes())
        (package / "dist/sandbox" / install_runtime.MODULES[1]).write_text("// an older policy")
        with patch.object(install_runtime, "check_srt", lambda package: None):
            self.assertEqual(install_runtime.refresh_modules(package), [install_runtime.MODULES[1]])
            self.assertEqual(install_runtime.refresh_modules(package), [])
        self.assertEqual((package / "dist/sandbox" / install_runtime.MODULES[1]).read_bytes(),
                         (install_runtime.UPSTREAM / install_runtime.MODULES[1]).read_bytes())

    def test_a_runtime_built_before_a_required_patch_is_built_again(self):
        from ..benchmark_sandbox import install_runtime
        (self.srt / "marker-of-the-old-build").write_text("")
        built, said = [], []

        def build(target, **tools):
            built.append(target)
            touch(Path(target) / "dist/cli.js")

        def check(package):
            if (Path(package) / "marker-of-the-old-build").exists():
                raise RuntimeError("dist/sandbox/http-proxy.js lacks the patched code")
        with patch.object(install_runtime, "check_srt", check), patch.object(install_runtime, "build_srt", build), \
                patch.object(install_runtime, "refresh_modules", lambda package: []), \
                patch.object(install_runtime, "has_dgram_filter", lambda package: True), \
                patch.dict("os.environ", {}):
            self.assertEqual(bench_setup.sandbox_runtime(self.root, self.envs, said.append), self.srt)
            self.assertEqual(built, [self.srt])
            self.assertFalse((self.srt / "marker-of-the-old-build").exists() or (self.root / "runtime/srt.stale").exists())
            self.assertIn("out of date", said[0])
            bench_setup.sandbox_runtime(self.root, self.envs, said.append)     # a current runtime stays
            self.assertEqual(built, [self.srt])

    def test_doctor_without_an_installation_says_what_to_run(self):
        report = bench_setup.doctor(selected_home=self.root / "absent", announce=lambda line: None)
        self.assertEqual((report["ok"], len(report["checks"])), (False, 1))
        self.assertIn("bench setup", report["checks"][0]["detail"])


if __name__ == "__main__":
    unittest.main()
