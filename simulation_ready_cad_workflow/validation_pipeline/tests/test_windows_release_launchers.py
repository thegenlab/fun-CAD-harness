"""Exercise the release's PowerShell entry points with local stand-ins for the installed launchers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")


@unittest.skipUnless(POWERSHELL, "requires PowerShell")
class WindowsReleaseLaunchers(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.install = self.root / "test installation"
        (self.install / "bin").mkdir(parents=True)

    def run_script(self, wrapper, command, **variables):
        env = dict(os.environ, FUNCAD_HOME=str(self.install), LAUNCHER=str(SCRIPTS / wrapper))
        return subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", command],
                              env={**env, **variables}, cwd=self.root, capture_output=True, text=True, timeout=30)

    @unittest.skipUnless(os.name == "nt", "uses native cmd launchers")
    def test_native_prefers_the_installation_and_opens_the_ready_dashboard(self):
        (self.install / "setup.json").write_text('{"platform":"windows", "sandbox":"none"}')
        probe = self.root / "capture.py"
        probe.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(23)\n")
        (self.install / "bin/funcad.cmd").write_text(f'@echo off\n"{sys.executable}" "{probe}" %*\nexit /b %errorlevel%\n')
        arguments = ["--brief", 'lift "A" & turn 50% with %USERPROFILE%', "", "A|B", "end\\", '!phase!']
        result = self.run_script("funcad.ps1", "$items = $env:ITEMS | ConvertFrom-Json; & $env:LAUNCHER @items; exit $LASTEXITCODE",
                                 ITEMS=json.dumps(arguments))
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(json.loads(result.stdout), arguments)
        (self.install / "bin/funcad-dashboard.cmd").write_text(
            "@echo off\necho arguments=%~1 %~2 %~3 %~4 %~5\necho New task: http://127.0.0.1:8768/base/launch#human=test\n")
        command = """
function Invoke-WebRequest($Uri, [switch]$UseBasicParsing, $TimeoutSec) {
    $env:CHECKED_URL = $Uri.AbsoluteUri
}
function Start-Process($url) {
    if ($url -ne $env:CHECKED_URL) { throw 'Browser opened before the server answered' }
    Write-Output "opened=$url"
}
& $env:LAUNCHER --port 8768 --base-path /base
exit $LASTEXITCODE
"""
        result = self.run_script("funcad-gui.ps1", command)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("arguments=--enable-launch --port 8768 --base-path /base", result.stdout)
        self.assertIn("opened=http://localhost:8768/base/launch#human=test", result.stdout)

    @unittest.skipIf(os.name == "nt", "uses a local bash in place of WSL")
    def test_wsl_forwards_literal_arguments_and_the_exit_code(self):
        wsl = self.root / "wsl.exe"
        wsl.write_text('#!/bin/sh\n[ "$#" = 4 ] && [ "$1 $2 $3" = "-e bash -lc" ] || exit 125\n'
                       'export HOME="$TEST_LINUX_HOME"\nexec bash -c "$4"\n')
        wsl.chmod(0o755)
        launch = self.root / ".funcad/bin/funcad"
        launch.parent.mkdir(parents=True)
        launch.write_text('#!/bin/sh\nprintf "%s\\0" "$@" >"$OUTPUT"\nexit 23\n')
        launch.chmod(0o755)
        arguments = ["--brief", """rotate "A" & lift B's arm; $HOME""", "", "two\nlines", "a\\b", "$(exit 19)"]
        output = self.root / "arguments"
        result = self.run_script("funcad.ps1", "$items = $env:ITEMS | ConvertFrom-Json; & $env:LAUNCHER @items; exit $LASTEXITCODE",
                                 PATH=str(self.root) + os.pathsep + os.environ["PATH"], ITEMS=json.dumps(arguments),
                                 TEST_LINUX_HOME=str(self.root), OUTPUT=str(output))
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(output.read_bytes().split(b"\0"), [value.encode() for value in arguments] + [b""])
