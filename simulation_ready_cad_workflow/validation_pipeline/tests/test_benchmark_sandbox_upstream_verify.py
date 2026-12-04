"""Incomplete probe or lifecycle evidence must never certify an upstream run."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import upstream_verify as verify
from ..benchmark_sandbox.attack_probe import expected_check_names
from ..benchmark_sandbox.nsjail import NSJAIL_COMMIT


class UpstreamEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.attempt = Path(temporary.name).resolve()
        self.result = {"schema_version": 1, "backend": "srt", "boundary": "anthropic_sandbox_runtime",
            "upstream_version": "0.0.77", "allowed_domains": [], "status": "completed", "returncode": 0,
            "launch_barrier_confirmed": True, "cleanup_confirmed": True, "supervisor_pid": 12001,
            "supervisor_identity": ("S", "456"),
            "namespace_inits": [{"pid": 12002, "starttime": "457", "pid_namespace": "pid:[42]"}]}

    def save(self, result=None, launch_changes=None):
        result = self.result if result is None else result
        (self.attempt / "result.json").write_text(json.dumps(result))
        launch = {"schema_version": 1, "backend": result["backend"], "supervisor_pid": result["supervisor_pid"],
                  "namespace_inits": result["namespace_inits"]}
        launch.update(launch_changes or {})
        (self.attempt / "launch.json").write_text(json.dumps(launch))

    def valid(self, result=None, backend="srt", stopped=True):
        with patch.object(verify, "_inits_finished", return_value=stopped):
            return verify._execution_evidence(self.result if result is None else result, self.attempt, backend)[0]

    def test_complete_evidence_accepts_normal_json_tuple_serialization(self):
        self.save()
        self.assertTrue(self.valid())

    def test_missing_controller_files_and_changed_result_are_rejected(self):
        for name in ("result.json", "launch.json"):
            with self.subTest(name=name):
                self.save()
                (self.attempt / name).unlink()
                self.assertFalse(self.valid())
        self.save()
        (self.attempt / "result.json").write_text('{"status":"completed"}')
        self.assertFalse(self.valid())

    def test_success_label_cannot_replace_barrier_pin_or_cleanup(self):
        mutations = {"launch_barrier_confirmed": False, "cleanup_confirmed": False, "returncode": 1,
                     "status": "timeout", "upstream_version": "0.0.76", "allowed_domains": ["example.invalid"],
                     "namespace_inits": [], "supervisor_pid": True, "error": {"message": "failed"}}
        for key, value in mutations.items():
            result = copy.deepcopy(self.result); result[key] = value
            with self.subTest(key=key):
                self.save(result)
                self.assertFalse(self.valid(result))

    def test_launch_identity_must_match_the_result(self):
        for changes in ({"schema_version": True}, {"backend": "nsjail"}, {"supervisor_pid": 555},
                        {"namespace_inits": [{"pid": 12002, "starttime": "different"}]}):
            with self.subTest(changes=changes):
                self.save(launch_changes=changes)
                self.assertFalse(self.valid())

    def test_live_namespace_and_duplicated_namespace_records_cannot_pass(self):
        self.save()
        self.assertFalse(self.valid(stopped=False))
        result = copy.deepcopy(self.result)
        result["namespace_inits"] *= 2
        self.save(result)
        self.assertFalse(self.valid(result))

    def test_nsjail_requires_its_pin_and_existing_snapshot_without_writeback(self):
        result = copy.deepcopy(self.result)
        result.update(backend="nsjail", boundary="upstream_nsjail_snapshot", network="none", procfs="absent",
            source_writeback=False, snapshot_root=str(self.attempt / "rootfs"),
            native_version_pins={"nsjail_version": "3.6", "nsjail_source_commit": NSJAIL_COMMIT})
        self.save(result)
        self.assertFalse(self.valid(result, "nsjail"))
        (self.attempt / "rootfs").mkdir()
        self.assertTrue(self.valid(result, "nsjail"))
        for changes in ({"source_writeback": True}, {"procfs": "present"}, {"native_version_pins": {}},
                        {"snapshot_root": str(self.attempt / "other")}):
            changed = dict(result, **changes); self.save(changed)
            with self.subTest(changes=changes): self.assertFalse(self.valid(changed, "nsjail"))

    def test_probe_requires_the_exact_complete_check_set(self):
        names = expected_check_names({"hidden_paths": {"private": "/fixture/private"}})
        probe = {"schema_version": 1, "passed": True,
                 "checks": [{"name": name, "passed": True} for name in sorted(names)]}
        path = self.attempt / "stdout.log"
        path.write_text(json.dumps(probe))
        self.assertTrue(verify._probe_result(path, names)[1])
        for kind in ("missing", "duplicate", "extra", "false", "integer_true", "non_json"):
            changed = copy.deepcopy(probe)
            if kind == "missing": changed["checks"].pop()
            elif kind == "duplicate": changed["checks"].append(changed["checks"][0])
            elif kind == "extra": changed["checks"].append({"name": "fabricated", "passed": True})
            elif kind == "false": changed["checks"][0]["passed"] = False
            elif kind == "integer_true": changed["checks"][0]["passed"] = 1
            path.write_text("success" if kind == "non_json" else json.dumps(changed))
            with self.subTest(kind=kind): self.assertFalse(verify._probe_result(path, names)[1])

    def heartbeat(self, samples, now=103, stopped=True):
        with patch.object(verify, "_heartbeat_snapshot", side_effect=samples), \
                patch.object(verify, "_inits_finished", return_value=stopped), \
                patch.object(verify.time, "sleep"), patch.object(verify.time, "monotonic", return_value=now):
            return verify._heartbeat_evidence(self.attempt / "heartbeat", self.result["namespace_inits"])

    def test_natural_child_expiry_missing_heartbeat_and_continued_writes_fail(self):
        sample = {"exists": True, "bytes": "100.0\n100.1\n", "mtime_ns": 10}
        self.assertTrue(self.heartbeat([sample] * 3)["passed"])
        self.assertFalse(self.heartbeat([sample] * 3, now=112.1)["passed"])
        self.assertFalse(self.heartbeat([sample] * 3, stopped=False)["passed"])
        self.assertFalse(self.heartbeat([{"exists": False}] * 3)["passed"])
        changed = dict(sample, bytes="100.0\n100.1\n102.0\n", mtime_ns=20)
        self.assertFalse(self.heartbeat([sample, sample, changed])["passed"])

    def test_unknown_runtime_arguments_and_implicit_large_snapshot_are_rejected(self):
        runtime = {"node_executable": "/node", "srt_entrypoint": "/srt/cli.js", "tini_executable": "/tini"}
        self.assertEqual(verify._runtime("srt", runtime), runtime)
        for changed in ({}, dict(runtime, allowed_domains=["example.invalid"]), dict(runtime, controller_path="/bin")):
            with self.subTest(runtime=changed), self.assertRaises(ValueError): verify._runtime("srt", changed)
        with self.assertRaisesRegex(ValueError, "explicit small"):
            verify._mounts("nsjail", {}, None)
        with self.assertRaisesRegex(ValueError, "read-only"):
            verify._mounts("nsjail", {}, [{"source": "/runtime", "target": "/usr", "access": "write"}])

    def test_srt_redundant_runtime_ancestors_do_not_create_overlapping_targets(self):
        runtime_root = self.attempt / "runtime"
        binaries = runtime_root / "bin"
        binaries.mkdir(parents=True)
        mounts = verify._mounts("srt", {"node_executable": str(binaries / "node"),
            "controller_path": [str(binaries), str(binaries)]},
            [{"source": str(runtime_root), "target": str(runtime_root), "access": "read"}])
        self.assertEqual(mounts, [{"source": str(runtime_root), "target": str(runtime_root), "access": "read"}])


if __name__ == "__main__":
    unittest.main()
