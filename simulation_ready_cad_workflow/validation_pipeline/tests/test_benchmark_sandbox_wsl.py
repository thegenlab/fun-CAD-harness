"""WSL transport contract tests; no WSL guest or external process is launched."""

import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox import wsl


def archive_bytes(files, extra=None):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        if extra is not None:
            archive.addfile(extra, io.BytesIO(b""))
    return output.getvalue()


def passing_report(guest_evidence):
    return {"schema_version": 1, "backend": "namespace", "status": "passed", "passed": True,
            "output_dir": guest_evidence,
            "checks": [{"name": name, "passed": True} for name in sorted(wsl._REQUIRED_CHECKS)]}


class EvidenceTransportTests(unittest.TestCase):
    def test_exact_report_bytes_preserved(self):
        data = b'{"status": "failed", "extra": "medium"}\n'
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "evidence"
            files = wsl._extract_evidence(archive_bytes({"verification.json": data}), destination)
            self.assertEqual(files["verification.json"], data)
            self.assertEqual((destination / "verification.json").read_bytes(), data)

    def test_unsafe_members_are_rejected_before_any_extraction(self):
        for name, kind in (("../outside", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE),
                           ("attempts\\alpha\\stdout.log", tarfile.REGTYPE),
                           ("fixtures/work-alpha/manifest.json", tarfile.REGTYPE),
                           ("verification.json", tarfile.SYMTYPE),
                           ("verification.json", tarfile.LNKTYPE),
                           ("verification.json", tarfile.FIFOTYPE),
                           ("verification.json", tarfile.CHRTYPE)):
            with self.subTest(name=name, kind=kind), tempfile.TemporaryDirectory() as directory:
                member = tarfile.TarInfo(name)
                member.type, member.linkname = kind, "../../outside"
                destination = Path(directory) / "evidence"
                with self.assertRaises(ValueError):
                    wsl._extract_evidence(archive_bytes({}, member), destination)
                self.assertFalse(destination.exists())

    def test_duplicate_member_rejected(self):
        duplicate = tarfile.TarInfo("verification.json")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                wsl._extract_evidence(archive_bytes({"verification.json": b"{}"}, duplicate),
                                      Path(directory) / "evidence")

    def test_declared_transfer_size_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(wsl, "_MAX_TRANSFER_BYTES", 4):
            with self.assertRaises(ValueError):
                wsl._extract_evidence(archive_bytes({"verification.json": b"12345"}),
                                      Path(directory) / "evidence")

    def test_incomplete_or_forged_summary_never_passes(self):
        report = passing_report("/guest/evidence")
        self.assertTrue(wsl._report_passes(report, "/guest/evidence"))
        report["checks"].pop()
        self.assertFalse(wsl._report_passes(report, "/guest/evidence"))
        report = passing_report("/guest/evidence")
        report["checks"][0]["passed"] = 1
        self.assertFalse(wsl._report_passes(report, "/guest/evidence"))
        report = passing_report("/guest/evidence")
        report["backend"] = "snapshot"
        self.assertFalse(wsl._report_passes(report, "/guest/evidence"))
        self.assertFalse(wsl._report_passes(passing_report("/other/evidence"), "/guest/evidence"))

    def test_staged_source_contains_only_current_python_package(self):
        with tarfile.open(fileobj=io.BytesIO(wsl._stage_archive()), mode="r:") as archive:
            names = archive.getnames()
            self.assertTrue(names)
            self.assertTrue(all(name.startswith(wsl._PACKAGE + "/") and name.endswith(".py")
                                and len(Path(name).parts) == 4 for name in names))
            self.assertIn(wsl._PACKAGE + "/verify.py", names)
            self.assertFalse(any("auth" in Path(name).name for name in names))
            self.assertFalse({"launch.py", "srt.py", "nsjail.py"} &
                             {Path(name).name for name in names})


class WslAdapterTests(unittest.TestCase):
    def _invoke(self, root, responder):
        with patch.object(wsl, "_runtime_root", return_value=root), \
                patch.object(wsl.sys, "platform", "win32"), \
                patch.object(wsl.shutil, "which", return_value="wsl.exe"), \
                patch.object(wsl.subprocess, "run", side_effect=responder):
            return wsl.verify_wsl(root / "attempt", distribution="Named-Isolation")

    def test_named_distro_success_requires_full_report_and_evidence(self):
        commands = []

        def respond(command, **kwargs):
            commands.append(command)
            self.assertEqual(command[:7], ["wsl.exe", "--distribution", "Named-Isolation", "--cd", "/", "--exec", "/usr/bin/python3"])
            guest = command[-1]
            script = command[8]
            if script == wsl._STAGE_SCRIPT:
                self.assertIsInstance(kwargs["input"], bytes)
                return subprocess.CompletedProcess(command, 0, b"STAGED\n", b"")
            if script == wsl._DRIVER_SCRIPT:
                return subprocess.CompletedProcess(command, 0, b"{}", b"")
            report = json.dumps(passing_report(guest + "/evidence")).encode()
            files = {name: b"" for name in wsl._REQUIRED_ARTIFACTS}
            files["verification.json"] = report
            files["driver-result.json"] = b'{"returncode":0,"timed_out":false,"backend":"namespace"}'
            return subprocess.CompletedProcess(command, 0, archive_bytes(files), b"")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self._invoke(root, respond)
            self.assertTrue(result["passed"])
            self.assertTrue(result["report_transport_verified"])
            self.assertTrue((root / "attempt" / "wsl-verification.json").is_file())
            self.assertEqual(len(commands), 3)
            self.assertFalse(any("--mount" in command or "--install" in command for command in commands))

    def test_absent_distro_does_not_fallback(self):
        calls = []

        def respond(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 1, b"", b"Named distribution does not exist")

        with tempfile.TemporaryDirectory() as directory:
            result = self._invoke(Path(directory), respond)
            self.assertFalse(result["passed"])
            self.assertFalse(result["report_transport_verified"])
            self.assertEqual(len(calls), 1)

    def test_timeout_preserves_failure_and_does_not_pass(self):
        def respond(command, **kwargs):
            raise subprocess.TimeoutExpired(command, kwargs["timeout"], output=b"partial", stderr=b"timeout")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self._invoke(root, respond)
            self.assertFalse(result["passed"])
            self.assertEqual((root / "attempt" / "stage.stdout.log").read_bytes(), b"partial")

    def test_output_outside_runtime_rejected_without_launch(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(wsl.subprocess, "run") as process:
            with patch.object(wsl, "_runtime_root", return_value=Path(directory) / "runtime"):
                with self.assertRaises(ValueError):
                    wsl.verify_wsl(Path(directory) / "outside")
            process.assert_not_called()

    def test_existing_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(wsl.subprocess, "run") as process:
            root = Path(directory)
            output = root / "attempt"
            output.mkdir()
            (output / "canary").write_bytes(b"preserve")
            with patch.object(wsl, "_runtime_root", return_value=root):
                with self.assertRaises(FileExistsError):
                    wsl.verify_wsl(output)
            self.assertEqual((output / "canary").read_bytes(), b"preserve")
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
