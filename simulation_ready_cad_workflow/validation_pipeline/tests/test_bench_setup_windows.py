"""Native Windows installation and WSL preflight, without a download, real agent or model."""
from contextlib import redirect_stderr, redirect_stdout
import io
import sys
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..slim_harness import bench_setup as setup, host_mode


class WindowsSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "FunCAD Home"
        self.bin = self.root.parent / "Programs"
        self.bin.mkdir()
        for name in ("micromamba.exe", "codex.cmd", "claude.cmd", "kimi.exe"):
            (self.bin / name).touch()
        self.enterContext(patch("sys.platform", "win32"))
        self.enterContext(patch("platform.machine", return_value="AMD64"))
        self.enterContext(patch.object(setup.shutil, "which", self.which))
        self.calls = self.enterContext(patch.object(setup, "run", side_effect=self.run_command))
        self.said = []

    def which(self, name):
        path = self.bin / name
        return str(path) if path.exists() else None

    def run_command(self, command, **options):
        if command[0] == str(self.bin / "micromamba.exe"):
            self.assertEqual(command[1], "create")
            prefix = Path(command[command.index("-p") + 1])
            spec = Path(command[command.index("-f") + 1])
            self.assertEqual(spec.name, f"environment-{prefix.name}-windows.yml")
            self.assertEqual(options["env"]["MAMBA_ROOT_PREFIX"], str(self.root / "mamba"))
            (prefix / "Lib/site-packages").mkdir(parents=True)
            (prefix / "python.exe").touch()
        else:
            self.assertTrue(Path(command[0]).is_file(), command)
        return "2.1.3\n"

    def install(self, **options):
        return setup.setup(selected_home=self.root, announce=self.said.append, **options)

    def test_environment_only_installation_launchers_and_command_environment(self):
        record = self.install()
        self.assertEqual(setup.installed(self.root), record)
        self.assertEqual((record["platform"], record["sandbox"], record["agents"]), ("windows", "none", {}))
        self.assertEqual(self.said[-1], host_mode.UNSANDBOXED_NOTE)
        self.assertEqual(set(record["envs"]), {"cad", "chrono"})
        self.assertFalse(any((self.root / subdir).exists() for subdir in ("envs/tools", "sandbox", "runtime/srt", "gvisor")))
        for name in ("cad", "chrono"):
            prefix = self.root / "envs" / name
            self.assertEqual(record["envs"][name], str(prefix))
            self.assertTrue((prefix / setup.COMPLETE).is_file())
            self.assertIn("add_dll_directory", (prefix / "Lib/site-packages/funcad_dlls.pth").read_text())
        env = record["environment"]
        self.assertEqual(env, {"SIMREADY_CAD_PYTHON": str(self.root / "envs/cad/python.exe"),
                               "SIMREADY_PYCHRONO_EXECUTABLE": str(self.root / "envs/chrono/python.exe")})
        self.assertEqual({p.name for p in (self.root / "bin").iterdir()}, {"funcad.cmd", "funcad-dashboard.cmd"})
        for name, module in (("funcad", setup.__package__), ("funcad-dashboard", setup.__package__.rsplit(".", 1)[0] + ".dashboard serve")):
            launcher = (self.root / "bin" / (name + ".cmd")).read_text(encoding="utf-8")
            for key, value in {**env, "FUNCAD_HOME": str(self.root), "PYTHONPATH": str(setup.CODE_ROOT)}.items():
                self.assertIn(f'set "{key}={value}"', launcher)
            self.assertIn('"%SIMREADY_CAD_PYTHON%"', launcher)
            self.assertIn(f"-m {module} %*", launcher)
            self.assertNotIn("CADHARNESS_SANDBOX_CONFIG", launcher)
        with patch.dict(os.environ, {"FUNCAD_HOME": str(self.root)}, clear=True):
            self.assertEqual(setup.apply_environment(), record)
            self.assertEqual(os.environ["SIMREADY_PYCHRONO_EXECUTABLE"], env["SIMREADY_PYCHRONO_EXECUTABLE"])
            self.assertNotIn("CADHARNESS_SANDBOX_CONFIG", os.environ)
        self.assertNotIn("*_677", (self.root / "envs/environment-chrono-windows.yml").read_text())
        self.assertIn("pychrono=10.0.0", (self.root / "envs/environment-chrono-windows.yml").read_text())
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(setup.main(["setup", "--home", str(self.root)]), 0)
            self.assertIn(".bench_setup doctor", output.getvalue())
            self.assertNotIn("funcadbench eval", output.getvalue())

    def test_setup_keeps_the_users_cli_and_preserves_configured_agents_on_rerun(self):
        for agent, client, filename in (("codex", "codex", "codex.cmd"), ("claude-code", "claude", "claude.cmd"),
                                        ("kimi", "kimi", "kimi.exe")):
            record = self.install(agent=agent)
            self.assertEqual(record["agents"][agent], {"client": client, "cli_version": "2.1.3",
                                                       "cli": str(self.bin / filename)})
        self.assertEqual(set(self.install()["agents"]), {"codex", "claude-code", "kimi"})
        self.assertEqual(sum(call.args[0][1] == "create" for call in self.calls.call_args_list), 2)
        self.assertFalse((self.root / "agents").exists())
        (self.bin / "kimi.exe").unlink()
        with self.assertRaisesRegex(ValueError, "not on PATH"):
            self.install(agent="kimi")

    def test_refusals_precede_install_even_with_an_explicit_sandbox_configuration(self):
        with patch.dict(os.environ, {"CADHARNESS_SANDBOX_CONFIG": "dev-runtime.json"}):
            for options in (["--benchmark", "missing"], ["--evaluation-only", "-a", "codex"]):
                with self.subTest(options=options), redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(setup.main(["setup", "--home", str(self.root), *options]), 2)
                    self.assertIn(host_mode.BENCHMARK_REFUSAL, err.getvalue())
        with self.assertRaisesRegex(ValueError, "not supported on native Windows yet; use WSL2"):
            self.install(agent="cursor")
        with self.assertRaisesRegex(ValueError, "not supported"):
            self.install(agent="oracle")
        with patch("platform.machine", return_value="ARM64"), self.assertRaisesRegex(ValueError, "x86-64"):
            self.install()
        self.calls.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_downloader_installs_a_reusable_windows_executable(self):
        with patch.object(setup.shutil, "which", return_value=None), \
                patch.object(setup.urllib.request, "urlopen", return_value=io.BytesIO(b"MZfixture")) as download:
            tool = setup.conda_tool(self.root, self.said.append)
            self.assertEqual(tool, str(self.root / "bin/micromamba.exe"))
            self.assertEqual(Path(tool).read_bytes(), b"MZfixture")
            self.assertEqual(setup.conda_tool(self.root, self.said.append), tool)
            download.assert_called_once()
            self.assertIn("/micromamba-releases/releases/latest/download/micromamba-win-64", download.call_args.args[0])

    def test_windows_ignores_a_conda_on_path_and_uses_micromamba(self):
        found = {"conda.exe": r"C:\Miniconda\condabin\conda.exe", "conda.bat": r"C:\Miniconda\condabin\conda.bat",
                 "mamba.exe": r"C:\Miniconda\Scripts\mamba.exe"}
        with patch.object(setup.shutil, "which", side_effect=found.get), \
                patch.object(setup.urllib.request, "urlopen", return_value=io.BytesIO(b"MZfixture")):
            self.assertEqual(setup.conda_tool(self.root, self.said.append), str(self.root / "bin/micromamba.exe"))

    def test_doctor_runs_both_smokes_and_checks_the_recorded_agents_without_evaluation(self):
        for agent in ("codex", "claude-code", "kimi"):
            self.install(agent=agent)
        config = self.root / "kimi-config"
        config.mkdir()
        (config / "config.toml").write_text('[providers.test]\napi_key = "fixture"\n')
        with patch.dict(os.environ, {"KIMI_CODE_HOME": str(config), "KIMI_SHARE_DIR": str(config), "KIMI_API_KEY": ""}), \
                patch.object(setup, "example_design", side_effect=AssertionError("benchmark check")):
            self.calls.reset_mock()
            report = setup.doctor(selected_home=self.root, announce=self.said.append)
            self.assertTrue(report["ok"], report)
            checks = {row["check"]: row for row in report["checks"]}
            self.assertEqual(checks["sandbox"]["detail"], host_mode.UNSANDBOXED_NOTE)
            self.assertFalse({"user namespaces", "sandbox isolation", "system Python"} & checks.keys())
            self.assertIn("Platform: Windows", self.said)
            commands = [c.args[0] for c in self.calls.call_args_list]
            self.assertTrue(any("build123d.Box(" in cmd[-1] and Path(cmd[0]).parent.name == "cad" for cmd in commands))
            self.assertTrue(any("DoStepDynamics(" in cmd[-1] and Path(cmd[0]).parent.name == "chrono" for cmd in commands))
            self.assertIn([str(self.bin / "codex.cmd"), "login", "status"], commands)
            self.assertIn([str(self.bin / "claude.cmd"), "auth", "status"], commands)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(setup.main(["doctor", "--home", str(self.root)]), 0)
            (config / "config.toml").write_text("")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(setup.main(["doctor", "--home", str(self.root)]), 2)
                self.assertIn("agent kimi login", output.getvalue())
            (config / "config.toml").write_text('[providers."managed:kimi-code"]\ntype = "kimi"\n')
            (config / "credentials").mkdir()
            (config / "credentials/kimi-code.json").write_text('{"access_token":"fixture"}')
            self.assertIn("login file", setup.windows_agent_login("kimi", self.bin / "kimi.exe"))

    def test_doctor_resources_without_linux_os_functions(self):
        with patch.object(setup, "os", spec=["cpu_count"]) as native_os:
            native_os.cpu_count.return_value = 8
            found = setup.resources()
        self.assertEqual(found["cpus"], 8)
        self.assertNotIn("memory_gib", found)
        self.assertNotIn("recommended_jobs", found)

    def test_an_existing_linux_installation_is_preserved(self):
        record = {"home": str(self.root), "bwrap": "/bin/bwrap", "sandbox": "full"}
        setup.save(self.root / "setup.json", record)
        with self.assertRaisesRegex(ValueError, "Linux installation"):
            self.install()
        self.assertFalse(setup.doctor(selected_home=self.root, announce=self.said.append)["ok"])
        self.calls.assert_not_called()
        self.assertEqual(setup.installed(self.root), record)


@unittest.skipUnless(os.name == "posix", "WSL uses the Linux setup path")
class WSLSetup(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("sys.platform", "linux"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.said = []

    def test_wsl1_setup_and_doctor_explain_how_to_convert_before_installation(self):
        release = "4.4.0-19041-Microsoft"
        with patch.object(Path, "read_text", return_value=release), patch("platform.release", return_value=release), \
                patch.object(setup, "conda_tool") as tool, \
                self.assertRaisesRegex(ValueError, "wsl --set-version <distro> 2"):
            setup.setup(selected_home=self.root, announce=self.said.append)
        tool.assert_not_called()
        with patch.object(Path, "read_text", return_value=release), patch("platform.release", return_value=release):
            result = setup.doctor(selected_home=self.root, announce=self.said.append)
        self.assertFalse(result["ok"])
        self.assertIn("WSL1 lacks", result["checks"][0]["detail"])

    def test_wsl2_warns_about_drive_mounts_and_enters_normal_sandbox_setup(self):
        with patch.object(setup, "home", return_value=Path("/mnt/d/funcad")), \
                patch.object(setup, "CODE_ROOT", Path("/mnt/c/source")), \
                patch("platform.machine", return_value="x86_64"), \
                patch.object(setup, "system_python", side_effect=ValueError("Linux sandbox Python required")):
            for release in ("5.15.90-microsoft-standard", "6.6.36-Microsoft-WSL2"):
                with self.subTest(release=release), patch("platform.release", return_value=release), \
                        patch.object(Path, "read_text", return_value=release), \
                        self.assertRaisesRegex(ValueError, "Linux sandbox Python required"):
                    setup.setup(announce=self.said.append)
            self.assertTrue(any("installation home" in line and "/mnt/d/" in line for line in self.said))
            self.assertTrue(any("code root" in line and "/mnt/c/" in line for line in self.said))
            self.said.clear()
            with patch("platform.release", return_value="6.6.36-microsoft-standard-WSL2"), \
                    patch.object(Path, "read_text", return_value="6.6.36-microsoft-standard-WSL2"), \
                    patch.object(setup, "apply_environment", return_value=None):
                setup.doctor(announce=self.said.append)
            self.assertIn("Platform: WSL2", self.said)
            self.assertEqual(sum("Warning:" in line for line in self.said), 2)


class ShownCommand(unittest.TestCase):
    def test_shown_command_writes_through_and_reports_failure(self):
        with self.assertRaisesRegex(RuntimeError, r"failed \(exit 3\); its output is above"):
            setup.run([sys.executable, "-c", "import sys; sys.exit(3)"], show=True)
        self.assertEqual(setup.run([sys.executable, "-c", "print('ok')"], show=True), "")
        self.assertEqual(setup.run([sys.executable, "-c", "print('ok')"]), "ok\n")

    def test_a_command_that_hangs_is_named(self):
        with self.assertRaisesRegex(RuntimeError, "did not finish in 1 seconds"):
            setup.run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)


class HeadlessPychrono(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prefix = Path(tmp.name)
        self.package = self.prefix / "Lib/site-packages/pychrono"
        self.package.mkdir(parents=True)
        for name in ("core", "fea", "irrlicht", "vsg3d"):
            (self.package / f"_{name}.pyd").touch()
            (self.package / f"{name}.py").touch()

    def loads(self, hanging):
        def run(command, **options):
            self.assertEqual(options["timeout"], 60)
            if Path(command[-1]).name.split(".")[0][1:] in hanging:
                raise RuntimeError("did not finish in 60 seconds")
            return ""
        return run

    def test_modules_that_hang_are_set_aside_and_the_rest_kept(self):
        said = []
        with patch.object(setup, "run", side_effect=self.loads({"irrlicht", "vsg3d"})):
            self.assertEqual(setup.headless_pychrono(self.prefix, said.append), ["irrlicht", "vsg3d"])
        self.assertEqual(sorted(p.name for p in self.package.iterdir()),
                         ["_core.pyd", "_fea.pyd", "_irrlicht.pyd.disabled", "_vsg3d.pyd.disabled", "core.py",
                          "fea.py", "irrlicht.py.disabled", "vsg3d.py.disabled"])
        self.assertIn("irrlicht, vsg3d", said[0])
        with patch.object(setup, "run", side_effect=self.loads(set())):
            self.assertEqual(setup.headless_pychrono(self.prefix, said.append), [])   # a second setup keeps them aside

    def test_a_core_that_does_not_load_stops_setup(self):
        with patch.object(setup, "run", side_effect=self.loads({"core"})), \
                self.assertRaisesRegex(ValueError, "core module does not load"):
            setup.headless_pychrono(self.prefix, print)

