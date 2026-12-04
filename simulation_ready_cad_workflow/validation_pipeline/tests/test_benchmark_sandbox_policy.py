"""Policy boundaries exercised with real temporary filesystem layouts."""
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest

from ..benchmark_sandbox.policy import load_policy, parse_policy, validate_mount_contents


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        for name in ("work", "reference", "runtime"):
            (self.root / name).mkdir()

    def data(self):
        return {"schema_version": 1, "mounts": [
            {"source": "work", "target": "/work", "access": "write"},
            {"source": "reference", "target": "/reference", "access": "read"},
        ], "cwd": "/work"}

    def parse(self, data=None):
        return parse_policy(self.data() if data is None else data, self.root)

    def test_relative_sources_defaults_and_immutable_policy(self):
        data = self.data()
        data["env"] = {"TASK_NAME": "original"}
        policy = self.parse(data)
        self.assertEqual(policy.mounts[0].source, self.root / "work")
        self.assertEqual(policy.timeout_seconds, 300)
        data["env"]["TASK_NAME"] = "changed"
        self.assertEqual(policy.env["TASK_NAME"], "original")
        with self.assertRaises(TypeError):
            policy.env["X"] = "changed"
        with self.assertRaises(FrozenInstanceError):
            policy.cwd = "/reference"
        with self.assertRaises(FrozenInstanceError):
            policy.mounts[0].access = "read"

    def test_readonly_cwd_and_explicit_runtime_layout(self):
        (self.root / "runtime/bin").mkdir()
        data = self.data()
        data["cwd"] = "/reference"
        data["mounts"].extend([
            {"source": "runtime", "target": "/usr", "access": "read"},
            {"source": "runtime/bin", "target": "/bin", "access": "read"},
        ])
        policy = self.parse(data)
        self.assertEqual(policy.cwd, "/reference")
        self.assertEqual([m.target for m in policy.mounts], ["/work", "/reference", "/usr", "/bin"])
        self.assertEqual(dict(policy.env), {})
        validate_mount_contents(policy)

    def test_rejects_unknown_fields_and_schema_versions(self):
        for version in (None, "1", True, 1.0, 2):
            data = self.data()
            data["schema_version"] = version
            with self.subTest(version=version), self.assertRaises(ValueError):
                self.parse(data)
        for scope in ("policy", "mount"):
            data = self.data()
            (data if scope == "policy" else data["mounts"][0])["unknown"] = 1
            with self.subTest(scope=scope), self.assertRaisesRegex(ValueError, "Unknown"):
                self.parse(data)

    def test_rejects_unmounted_cwd_and_unsafe_targets(self):
        for target in ("/", "relative", "/work/../outside", "/work/.", "/work//sub", "/work/", "//work", "/work\\sub", "/work\0x"):
            data = self.data()
            data["mounts"][0]["target"] = target
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.parse(data)
        for cwd in ("/outside", "/work2", "/tmp", "/", "/work/../reference"):
            data = self.data()
            data["cwd"] = cwd
            with self.subTest(cwd=cwd), self.assertRaises(ValueError):
                self.parse(data)
        data = self.data()
        data["cwd"] = "/work/subdirectory"
        self.assertEqual(self.parse(data).cwd, "/work/subdirectory")

    def test_rejects_reserved_targets_and_target_overlap(self):
        for target in ("/proc", "/dev", "/tmp/x", "/home/user", "/run/state", "/work", "/work/nested"):
            data = self.data()
            data["mounts"][1]["target"] = target
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.parse(data)
        data = self.data()
        data["mounts"][0]["target"] = "/reference/nested"
        with self.assertRaisesRegex(ValueError, "targets overlap"):
            self.parse(data)

    def test_rejects_missing_file_root_and_invalid_access_sources(self):
        (self.root / "file").write_text("file", encoding="utf-8")
        for source in ("missing", "file", str(Path(self.root.anchor)), "", None):
            data = self.data()
            data["mounts"][0]["source"] = source
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.parse(data)
        for access in ("rw", "readonly", None, [], 1):
            data = self.data()
            data["mounts"][0]["access"] = access
            with self.subTest(access=access), self.assertRaises(ValueError):
                self.parse(data)

    def test_rejects_writable_source_alias_and_parent_child_overlap(self):
        (self.root / "work/nested").mkdir()
        for source in ("work", "work/nested", "."):
            data = self.data()
            data["mounts"][1]["source"] = source
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "sources overlap"):
                self.parse(data)

    def test_source_symlink_is_resolved_before_overlap_check(self):
        alias = self.root / "alias"
        try:
            alias.symlink_to(self.root / "work", target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory symlinks unavailable: {exc}")
        data = self.data()
        data["mounts"][1]["source"] = "alias"
        with self.assertRaisesRegex(ValueError, "sources overlap"):
            self.parse(data)
        data["mounts"][0]["access"] = "read"
        self.assertEqual(self.parse(data).mounts[1].source, self.root / "work")

    def test_environment_and_timeout_validation(self):
        for env in ([], {"NAME": 1}, {"": "x"}, {"A=B": "x"}, {"N\0": "x"}, {"NAME": "x\0"}):
            data = self.data()
            data["env"] = env
            with self.subTest(env=env), self.assertRaises(ValueError):
                self.parse(data)
        for timeout in (True, False, "300", 0, -1, 604800.25, 604801,
                        float("nan"), float("inf"), float("-inf"), 10 ** 1000):
            data = self.data()
            data["timeout_seconds"] = timeout
            with self.subTest(timeout=str(timeout)[:40]), self.assertRaisesRegex(
                    ValueError, "finite positive number at most 604800"):
                self.parse(data)
        data = self.data()
        data["timeout_seconds"] = 0.25
        self.assertEqual(self.parse(data).timeout_seconds, 0.25)

    def test_explicit_multiday_budget_round_trips_without_changing_default(self):
        path = self.root / "policy.json"
        for duration in (86401, 172800.25, 604800):
            with self.subTest(duration=duration):
                data = self.data()
                data["timeout_seconds"] = duration
                path.write_text(json.dumps(data), encoding="utf-8")
                self.assertEqual(load_policy(path).timeout_seconds, duration)
        path.write_text(json.dumps(self.data()), encoding="utf-8")
        self.assertEqual(load_policy(path).timeout_seconds, 300)

    def test_only_explicit_null_removes_the_command_deadline(self):
        data = self.data()
        data["timeout_seconds"] = None
        path = self.root / "offline-policy.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(load_policy(path).timeout_seconds)
        del data["timeout_seconds"]
        self.assertEqual(self.parse(data).timeout_seconds, 300)
        for invalid in ("null", "none", "unlimited", 0, False):
            data["timeout_seconds"] = invalid
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.parse(data)

    def test_load_policy_resolves_config_relative_folders_and_protects_itself(self):
        path = self.root / "policy.json"
        path.write_text(json.dumps(self.data()), encoding="utf-8")
        self.assertEqual(load_policy(path).mounts[0].source, self.root / "work")
        data = self.data()
        data["mounts"] = [{"source": ".", "target": "/work", "access": "write"}]
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "contain the policy"):
            load_policy(path)

    def test_writable_external_hardlink_is_rejected_but_readonly_alias_is_allowed(self):
        outside = self.root / "outside.txt"
        outside.write_text("original", encoding="utf-8")
        try:
            os.link(outside, self.root / "work/alias.txt")
        except OSError as exc:
            self.skipTest(f"Hardlinks unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "hardlink aliases"):
            validate_mount_contents(self.parse())
        data = self.data()
        data["mounts"][0]["access"] = "read"
        validate_mount_contents(self.parse(data))
        self.assertEqual(outside.read_text(encoding="utf-8"), "original")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO required")
    def test_fifo_in_readonly_mount_is_rejected(self):
        os.mkfifo(self.root / "reference/pipe")
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            validate_mount_contents(self.parse())

    @unittest.skipUnless(os.name == "posix", "POSIX Unix socket required")
    def test_socket_in_readonly_mount_is_rejected(self):
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(self.root / "reference/socket"))
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                validate_mount_contents(self.parse())

    def test_mount_content_scan_does_not_follow_directory_symlinks(self):
        outside = self.root / "outside"
        outside.mkdir()
        original = outside / "original.txt"
        original.write_text("original", encoding="utf-8")
        try:
            os.link(original, outside / "alias.txt")
            (self.root / "work/external").symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Link fixtures unavailable: {exc}")
        validate_mount_contents(self.parse())


if __name__ == "__main__":
    unittest.main()
