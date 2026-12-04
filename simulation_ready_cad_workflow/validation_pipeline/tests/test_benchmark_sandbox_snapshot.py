"""Snapshot controller tests; real namespaces require separate Linux checks."""
import json
from dataclasses import replace
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..benchmark_sandbox.policy import parse_policy
from ..benchmark_sandbox import snapshot
from ..benchmark_sandbox import runner


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.work = self.root / "work"
        self.reference = self.root / "reference"
        self.work.mkdir()
        self.reference.mkdir()
        (self.work / "input.txt").write_text("original work", encoding="utf-8")
        (self.reference / "guide.txt").write_text("public guide", encoding="utf-8")
        self.policy = parse_policy({"schema_version": 1, "mounts": [
            {"source": str(self.work), "target": "/work", "access": "write"},
            {"source": str(self.reference), "target": "/reference", "access": "read"},
        ], "cwd": "/work"}, self.root)

    def test_native_host_failure_never_runs_a_command_or_copies_sources(self):
        with patch.object(snapshot.platform, "system", return_value="Windows"), \
                patch.object(snapshot, "_prepare_snapshot") as prepare, \
                patch.object(snapshot.subprocess, "Popen") as start:
            result = snapshot.run_snapshot(self.policy, ["/bin/true"], self.root / "result")
        self.assertEqual(result["status"], "launch_failed")
        self.assertFalse(result["source_writeback"])
        self.assertFalse(result["kernel_attestation_valid"])
        self.assertTrue(result["cleanup_confirmed"])
        self.assertEqual(result["procfs"], "absent")
        prepare.assert_not_called()
        start.assert_not_called()
        persisted = json.loads((self.root / "result/result.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted, result)

    def test_evidence_cannot_be_inside_a_source(self):
        for source in (self.work, self.reference):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "outside all"):
                snapshot.run_snapshot(self.policy, ["/bin/true"], source / "evidence")
            self.assertFalse((source / "evidence").exists())

    def test_prototype_null_is_rejected_before_output_or_process_creation(self):
        output = self.root / "no-deadline"
        with patch.object(snapshot.subprocess, "Popen") as process, \
                self.assertRaisesRegex(ValueError, "Prototype backends require a finite"):
            snapshot.run_snapshot(replace(self.policy, timeout_seconds=None), ["/bin/true"], output)
        process.assert_not_called()
        self.assertFalse(output.exists())

    def test_command_and_stdin_validation_happen_before_output_creation(self):
        for command in ("echo hello", [], [None], ["a\0b"]):
            with self.subTest(command=command), self.assertRaises(ValueError):
                snapshot.run_snapshot(self.policy, command, self.root / "result")
        with self.assertRaises(TypeError):
            snapshot.run_snapshot(self.policy, ["/bin/true"], self.root / "result", input_data="text")
        self.assertFalse((self.root / "result").exists())

    def test_changed_source_is_rejected_before_copying(self):
        original = Path.resolve
        def resolve(path, *arguments, **kwargs):
            return self.reference if path == self.work else original(path, *arguments, **kwargs)
        with patch.object(Path, "resolve", resolve), patch.object(snapshot.shutil, "copytree") as copy:
            with self.assertRaisesRegex(ValueError, "changed after policy"):
                snapshot._prepare_snapshot(self.policy, self.root / "rootfs")
        copy.assert_not_called()
        self.assertFalse((self.root / "rootfs").exists())

    def test_copies_do_not_alias_original_files(self):
        rootfs = self.root / "rootfs"
        with patch.object(snapshot, "_normalize_tree"), \
                patch.object(snapshot.os, "chown", create=True), \
                patch.object(snapshot.os, "chmod"), \
                patch.object(snapshot.os, "mknod", create=True), \
                patch.object(snapshot.os, "makedev", create=True, return_value=1):
            snapshot._prepare_snapshot(self.policy, rootfs)
        (rootfs / "work/input.txt").write_text("changed snapshot", encoding="utf-8")
        self.assertEqual((self.work / "input.txt").read_text(encoding="utf-8"), "original work")
        self.assertEqual((rootfs / "reference/guide.txt").read_text(encoding="utf-8"), "public guide")
        self.assertFalse((rootfs / "proc").exists())
        self.assertTrue((rootfs / "home/agent").is_dir())
        self.assertTrue((rootfs / "dev/shm").is_dir())

    def test_ownership_normalization_never_targets_originals(self):
        rootfs = self.root / "rootfs"
        with patch.object(snapshot, "_normalize_tree") as normalize, \
                patch.object(snapshot.os, "chown", create=True) as chown, \
                patch.object(snapshot.os, "chmod"), \
                patch.object(snapshot.os, "mknod", create=True), \
                patch.object(snapshot.os, "makedev", create=True, return_value=1):
            snapshot._prepare_snapshot(self.policy, rootfs)
        self.assertEqual(normalize.call_args_list[0].args, (rootfs,))
        self.assertEqual(normalize.call_args_list[0].kwargs, {"writable": False})
        self.assertEqual(normalize.call_args_list[1].args, (rootfs / "work",))
        self.assertEqual(normalize.call_args_list[1].kwargs, {"writable": True})
        self.assertTrue(all(snapshot._inside(call.args[0], rootfs) for call in chown.call_args_list))

    def attestation(self):
        names = ("user", "pid", "net", "ipc", "uts")
        expected = {name: name + ":[1]" for name in names}
        observed = {"uid": 1000, "euid": 1000, "gid": 1000, "egid": 1000,
            "groups": [], "caps": {name: [0, 0] for name in ("effective", "permitted", "inheritable")},
            "bounding_caps_empty": True, "ambient_caps_empty": True,
            "mount_owners_verified": True,
            "host_uids": [65534] * 4, "host_gids": [65534] * 4,
            "uid_map": [[0, 0, 1], [1000, 65534, 1]], "gid_map": [[0, 0, 1], [1000, 65534, 1]],
            "namespace_host_pid": 1234, "namespace_starttime": "5678",
            "no_new_privs": 1, "seccomp": 2, "proc_present": False,
            "namespaces": {name: name + ":[2]" for name in names}}
        return observed, expected

    def test_kernel_attestation_requires_all_boundaries(self):
        observed, expected = self.attestation()
        self.assertTrue(snapshot._valid_attestation(observed, expected))
        changes = {"uid": 0, "euid": 0, "gid": 0, "groups": [0], "no_new_privs": 0,
            "seccomp": 0, "proc_present": True, "bounding_caps_empty": False,
            "mount_owners_verified": False,
            "namespace_host_pid": 0, "namespace_starttime": "bad",
            "host_uids": [0] * 4, "host_gids": [0] * 4,
            "uid_map": [[1000, 0, 1]], "gid_map": [[1000, 0, 1]],
            "ambient_caps_empty": False, "caps": {}, "namespaces": expected}
        for key, value in changes.items():
            altered = {**observed, key: value}
            with self.subTest(key=key):
                self.assertFalse(snapshot._valid_attestation(altered, expected))
        observed["caps"]["permitted"] = [1, 0]
        self.assertFalse(snapshot._valid_attestation(observed, expected))

    def test_attestation_is_persisted_only_after_validation(self):
        observed, expected = self.attestation()
        snapshot._persist_attestation(self.root, observed, expected)
        path = self.root / "kernel-attestation.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), observed)
        self.assertFalse((self.root / "kernel-attestation.pending.json").exists())
        with self.assertRaisesRegex(ValueError, "attestation is invalid"):
            snapshot._persist_attestation(self.root, {**observed, "uid": 0}, expected)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), observed)

    def test_workload_acknowledgement_follows_persisted_valid_attestation(self):
        observed, expected = self.attestation()
        def write(descriptor, value):
            self.assertEqual((descriptor, value), (99, b"1"))
            self.assertEqual(json.loads((self.root / "kernel-attestation.json").read_text(encoding="utf-8")), observed)
            return 1
        with patch.object(snapshot.os, "write", side_effect=write), patch.object(snapshot.os, "close") as close:
            snapshot._authorize_attestation(self.root, observed, expected, 99)
        close.assert_called_once_with(99)
        with patch.object(snapshot.os, "write") as write, patch.object(snapshot.os, "close"):
            with self.assertRaises(ValueError):
                snapshot._authorize_attestation(self.root, {**observed, "seccomp": 0}, expected, 99)
        write.assert_not_called()

    def test_reaped_helper_does_not_prove_namespace_cleanup(self):
        info, identity = {"child-pid": 1234}, ("S", "5678")
        with patch.object(runner, "_namespace_finished", return_value=False) as stopped:
            self.assertFalse(snapshot._confirmed_namespace_exit(info, identity, 0))
        stopped.assert_called_once_with(info, identity)
        with patch.object(runner, "_namespace_finished", return_value=True):
            self.assertTrue(snapshot._confirmed_namespace_exit(info, identity, -9))
        self.assertFalse(snapshot._confirmed_namespace_exit(None, None, -9))
        self.assertFalse(snapshot._confirmed_namespace_exit(None, None, 0))
        self.assertTrue(snapshot._confirmed_namespace_exit(None, None, 125))

    def test_private_executable_mode_becomes_executable_by_mapped_guest(self):
        path = self.root / "tool"
        for writable, source_mode, expected in ((False, 0o700, 0o555), (True, 0o700, 0o700),
                                                (False, 0o600, 0o444), (True, 0o644, 0o600)):
            with self.subTest(writable=writable, source_mode=source_mode), \
                    patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=stat.S_IFREG | source_mode)), \
                    patch.object(snapshot.os, "chown", create=True) as chown, patch.object(snapshot.os, "walk", return_value=[]), \
                    patch.object(snapshot.os, "chmod") as chmod:
                snapshot._normalize_tree(path, writable=writable)
            chmod.assert_called_once_with(path, expected)
            owner = 65534 if writable else 0
            chown.assert_called_once_with(path, owner, owner, follow_symlinks=False)

    def test_controller_installs_separate_setup_and_workload_identity_maps(self):
        writes = []
        with patch.object(Path, "write_text", lambda path, text: writes.append((str(path).replace("\\", "/"), text))):
            snapshot._install_id_maps(1234)
        self.assertEqual(writes, [
            ("/proc/1234/uid_map", "0 0 1\n1000 65534 1\n"),
            ("/proc/1234/setgroups", "deny\n"),
            ("/proc/1234/gid_map", "0 0 1\n1000 65534 1\n"),
        ])

    def test_outer_credentials_include_fsuid_and_real_mapping(self):
        def read(path):
            if path.name == "status":
                return "Name:\tpython\nUid:\t65534\t65534\t65534\t65534\nGid:\t65534\t65534\t65534\t65534\n"
            return "         0          0          1\n      1000      65534          1\n"
        with patch.object(Path, "read_text", read):
            self.assertEqual(snapshot._host_credentials(1234), {"host_uids": [65534] * 4,
                "host_gids": [65534] * 4, "uid_map": [[0, 0, 1], [1000, 65534, 1]],
                "gid_map": [[0, 0, 1], [1000, 65534, 1]]})
        observed, expected = self.attestation()
        observed["host_uids"][-1] = 0
        self.assertFalse(snapshot._valid_attestation(observed, expected))

    def test_host_identity_uses_existing_proc_mount_pid_and_starttime(self):
        fields = ["S"] + ["0"] * 18 + ["91234"] + ["0"] * 4
        with patch.object(Path, "read_text", return_value="456 (python worker) " + " ".join(fields)):
            self.assertEqual(snapshot._host_identity(), {"namespace_host_pid": 456,
                "namespace_starttime": "91234", "namespace_process_state": "S"})

    @unittest.skipUnless(os.name == "posix", "POSIX file modes required")
    def test_normalization_strips_setuid_and_enforces_separate_owners(self):
        rootfs = self.root / "staged"
        rootfs.mkdir()
        executable = rootfs / "tool"
        executable.write_text("tool", encoding="utf-8")
        executable.chmod(0o4755)
        with patch.object(snapshot.os, "chown") as chown:
            snapshot._normalize_tree(rootfs, writable=False)
        self.assertEqual(executable.stat().st_mode & 0o7777, 0o555)
        self.assertEqual(rootfs.stat().st_mode & 0o7777, 0o555)
        self.assertTrue(all(call.args[1:3] == (0, 0) for call in chown.call_args_list))
        # Restore only this fixture so its temporary directory can be removed.
        rootfs.chmod(0o700)
        executable.chmod(0o600)


if __name__ == "__main__":
    unittest.main()
