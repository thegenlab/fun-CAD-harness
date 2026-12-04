"""The agent adapter interface and its reference adapter (oracle); no sandbox, no model here.

The adapter's turn inside the real sandbox is exercised by `bench doctor` (the whole loop with the oracle)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
from unittest.mock import patch

from ..benchmark_sandbox import agent_adapter, formal_state, formal_transport, oracle_agent
from ..cold_start import worker_factory
from ..cold_start.provider_workers import AdapterCliWorker

ORACLE = oracle_agent.OracleAdapter.__module__ + ":OracleAdapter"
SID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def host():
    return {"allocation_id": "local", "node": os.uname().nodename.split(".")[0], "uid": os.geteuid()}


def outside_slurm(**extra):
    environment = {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}
    return patch.dict("os.environ", {**environment, **extra}, clear=True)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(agent_adapter._registered.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.config = self.root / "runtime.json"
        self.config.write_text(json.dumps({"schema_version": 1, "clients": {
            "kimi": {"runtime_profile": "/x/kimi.json"},
            "oracle": {"runtime_profile": "/x/oracle.json", "adapter": ORACLE},
            "Bad Name": {"runtime_profile": "/x/b.json", "adapter": ORACLE},
            "codex": {"runtime_profile": "/x/codex.json", "adapter": ORACLE}}}))

    def test_an_adapter_is_named_by_module_and_class_and_cannot_take_a_built_in_name(self):
        self.assertIsInstance(agent_adapter.register("oracle", ORACLE), oracle_agent.OracleAdapter)
        self.assertIs(agent_adapter.get("oracle"), agent_adapter.register("oracle", ORACLE))
        self.assertIsNone(agent_adapter.get("kimi"))
        for name in ("kimi", "codex", "Oracle", "", "a" * 40):
            with self.assertRaises(ValueError):
                agent_adapter.register(name, ORACLE)
        for spec in ("os.path", "os:path;x", "json:loads"):
            with self.assertRaises((ValueError, TypeError)):
                agent_adapter.load(spec)

    def test_the_configuration_names_the_adapters_and_only_valid_ones_count(self):
        self.assertEqual(agent_adapter.configured(self.config), {"oracle": ORACLE})
        self.assertEqual(agent_adapter.configured(self.root / "absent.json"), {})
        with patch.dict("os.environ", {"CADHARNESS_SANDBOX_CONFIG": str(self.config)}):
            self.assertEqual(agent_adapter.register_configured(), ["oracle"])
            worker = worker_factory.create_worker("oracle", reasoning_effort="high")
            self.assertIsInstance(worker, AdapterCliWorker)
            self.assertEqual((worker.provider, worker.model, worker.reasoning_effort, worker.requested_reasoning_effort),
                             ("oracle", "oracle", None, "high"))
            self.assertEqual(worker_factory.default_worker_model("oracle"), "oracle")
            self.assertEqual(worker_factory.worker_provider("oracle"), "oracle")
            self.assertEqual(worker_factory.worker_provider("kimi"), "kimi")
            for unknown in ("nobody", "Bad Name"):
                with self.assertRaises(ValueError):
                    worker_factory.worker_provider(unknown)
                with self.assertRaisesRegex(ValueError, "Unknown worker provider"):
                    worker_factory.create_worker(unknown)

    def test_a_worker_of_an_adapter_is_bound_to_its_own_client_and_never_runs_outside_the_sandbox(self):
        from ..slim_harness import sandbox_binding
        worker = AdapterCliWorker("oracle", model="oracle")
        with patch.dict("os.environ", {"CADHARNESS_SANDBOX_CONFIG": str(self.config)}):
            sandbox_binding.bind_worker(worker, self.root, self.root / "p", "author")
        self.assertEqual(worker.benchmark_sandbox_context["client"], "oracle")
        with self.assertRaisesRegex(RuntimeError, "only inside the installed sandbox"):
            worker._command()
        with self.assertRaisesRegex(ValueError, "no default model"):
            AdapterCliWorker("other")


class TurnEventTests(unittest.TestCase):
    EVENTS = [{"type": "session", "session_id": SID}, {"type": "message", "text": "thinking"},
              {"type": "tool", "name": "shell"}, {"type": "message", "text": '{"status": "ready"}'},
              {"type": "completed", "model": "m1", "reasoning_effort": "high", "usage": {"input_tokens": 3}}]

    def setUp(self):
        self.addCleanup(agent_adapter._registered.clear)
        self.adapter = agent_adapter.register("oracle", ORACLE)

    def test_the_four_event_kinds_carry_session_answer_model_and_usage(self):
        self.assertEqual(agent_adapter.observed_session(self.EVENTS), SID)
        self.assertEqual(agent_adapter.terminal_response(self.EVENTS), '{"status": "ready"}')
        self.assertIsNone(agent_adapter.terminal_response(self.EVENTS[:-1]))        # not completed: no answer
        binding = agent_adapter.model_binding(self.adapter, self.EVENTS, {"reasoning_effort": None})
        self.assertEqual((binding["verified"], binding["model"]), (True, "m1"))
        self.assertFalse(agent_adapter.model_binding(self.adapter, self.EVENTS[:-1], {})["verified"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in self.EVENTS) + "\nnot json\n")
            self.assertEqual(agent_adapter.turn_outcome(path), (SID, {"input_tokens": 3}, True))
        for events in ([], [{"type": "session", "session_id": SID}, {"type": "session", "session_id": str(uuid.uuid4())}],
                       [{"type": "session", "session_id": "not-a-uuid"}]):
            with self.assertRaises(ValueError):
                agent_adapter.observed_session(events)

    def test_the_shared_transport_reads_an_adapter_clients_turn_through_the_interface(self):
        self.assertEqual(formal_state.observed_session("oracle", self.EVENTS), SID)
        self.assertEqual(formal_transport._terminal_response("oracle", self.EVENTS), '{"status": "ready"}')
        request = formal_transport.normalize_request({"client": "oracle", "model": "m1", "reasoning_effort": "high"})
        self.assertIsNone(request["reasoning_effort"])          # the oracle has no effort setting of its own
        binding = formal_transport.observed_model_binding(request, None, self.EVENTS)
        self.assertEqual((binding["verified"], binding["session_id"]), (True, SID))
        self.assertIsNone(formal_transport.model_binding_error(request, binding))
        self.assertEqual(formal_transport.model_binding_error({**request, "model": "m2"}, binding)["code"],
                         "FORMAL_MODEL_BINDING_MISMATCH")
        with self.assertRaisesRegex(ValueError, "supported original client"):
            formal_transport.normalize_request({"client": "nobody"})
        fresh = {"client": "later", "adapter": ORACLE}           # the transport process learns it from the request
        self.assertEqual(formal_transport.normalize_request(fresh)["client"], "later")

    def test_a_saved_session_of_an_adapter_holds_only_its_own_files(self):
        with tempfile.TemporaryDirectory() as directory:
            seed = Path(directory)
            (seed / "adapter").mkdir()
            (seed / "adapter/state.json").write_text("{}")
            (seed / "session.json").write_text(json.dumps({"client": "oracle", "session_id": SID}))
            self.assertEqual(formal_state.load_seed(seed, "oracle", SID)["session_id"], SID)
            (seed / "kimi").mkdir()
            (seed / "kimi/x").write_text("x")
            with self.assertRaisesRegex(ValueError, "outside its one native session"):
                formal_state.load_seed(seed, "oracle", SID)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "designs").mkdir()
        self.profile = {"schema_version": 1, "backend": "agent_adapter", **host(), "srt_node": "/x/node",
                        "srt_entrypoint": "/x/cli.js", "tini": "/x/tini", "controller_path": ["/usr/bin"],
                        "runtime_read_paths": ["/usr"], "cad_python": "/x/cad-python", "chrono_python": "/x/chrono-python",
                        "adapter": ORACLE, "settings": {"designs": str(self.root / "designs")}}

    def test_a_profile_is_checked_for_its_fields_its_host_and_its_adapters_settings(self):
        with outside_slurm():
            profile, adapter = agent_adapter.check_profile(dict(self.profile))
            self.assertIsInstance(adapter, oracle_agent.OracleAdapter)
            for broken in ({**self.profile, "extra": 1}, {**self.profile, "node": "elsewhere"},
                           {**self.profile, "settings": {"designs": str(self.root / "absent")}},
                           {key: value for key, value in self.profile.items() if key != "tini"}):
                with self.assertRaises(ValueError):
                    agent_adapter.check_profile(broken)
            layout = formal_transport.describe_layout(self.profile, self.root / "out", "oracle", readonly=True)
            self.assertEqual((layout["cwd"], layout["cad_python"]),
                             (str(self.root / "out/backend-run/response-work"), "/x/cad-python"))

    def test_a_login_inside_a_read_grant_is_refused(self):
        class WithLogin(oracle_agent.OracleAdapter):
            def secret_paths(self, settings):
                return ["/usr/share/login.json"]
        with outside_slurm(), self.assertRaisesRegex(ValueError, "cannot expose the agent's login"):
            agent_adapter.check_profile(dict(self.profile), WithLogin())


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(agent_adapter._registered.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_names_the_harness_already_uses_cannot_be_taken_by_an_adapter(self):
        for name in ("kimi_cli", "cursor_cli", "cursor_agent", "claude_code", "claude-code", "codex_app", "anthropic",
                     *agent_adapter.BUILT_IN):
            self.assertFalse(agent_adapter.valid_name(name), name)
            with self.assertRaises(ValueError):
                agent_adapter.register(name, ORACLE)
        self.assertTrue(agent_adapter.valid_name("my-agent"))

    def test_an_adapter_whose_module_is_gone_does_not_break_the_others_and_is_named_when_asked_for(self):
        config = self.root / "runtime.json"
        config.write_text(json.dumps({"schema_version": 1, "clients": {
            "oracle": {"runtime_profile": "/x/o.json", "adapter": ORACLE},
            "gone": {"runtime_profile": "/x/g.json", "adapter": "module_that_is_not_there:Adapter"}}}))
        with patch.dict("os.environ", {"CADHARNESS_SANDBOX_CONFIG": str(config)}):
            self.assertEqual(agent_adapter.register_configured(), ["oracle"])
            self.assertIsInstance(agent_adapter.require("oracle"), oracle_agent.OracleAdapter)
            with self.assertRaisesRegex(ValueError, "cannot be imported"):
                agent_adapter.require("gone")
            with self.assertRaisesRegex(ValueError, "No agent adapter named other is set up"):
                agent_adapter.require("other")
            from ..slim_harness import bench_batch
            self.assertEqual(bench_batch.provider_of("oracle"), "oracle")
            self.assertEqual(bench_batch.provider_of("kimi"), "kimi")
            for agent in ("gone", "other", "kimi_cli"):
                with self.assertRaises(ValueError):
                    bench_batch.provider_of(agent)
            with self.assertRaises(ValueError):
                worker_factory.worker_provider("gone")

    def test_a_session_file_is_copied_only_when_it_is_an_ordinary_file_inside_the_agents_home(self):
        home, outside = self.root / "home", self.root / "host-secret.txt"
        (home / "sessions/deep").mkdir(parents=True)
        outside.write_text("host data")
        (home / "sessions/a.json").write_text("{}")
        (home / "sessions/deep/b.json").write_text("[]")
        agent_adapter.private_copy(home / "sessions/a.json", self.root / "state/a.json", home)
        self.assertEqual((self.root / "state/a.json").read_text(), "{}")
        (home / "sessions/link.json").symlink_to(outside)
        (home / "linked-dir").symlink_to(self.root)
        for source in (home / "sessions/link.json", home / "linked-dir/host-secret.txt", outside):
            with self.assertRaisesRegex(ValueError, "ordinary file"):
                agent_adapter.private_copy(source, self.root / "state/stolen.json", home)
        self.assertFalse((self.root / "state/stolen.json").exists())
        os.mkfifo(home / "sessions/pipe.json")
        with self.assertRaisesRegex(ValueError, "ordinary file"):
            agent_adapter.private_copy(home / "sessions/pipe.json", self.root / "state/pipe.json", home)   # does not block
        os.unlink(home / "sessions/pipe.json")
        with self.assertRaisesRegex(ValueError, "cannot contain links"):
            agent_adapter.private_tree(home / "sessions", self.root / "state/tree", home)
        (home / "sessions/link.json").unlink()
        agent_adapter.private_tree(home / "sessions", self.root / "state/tree2", home)
        self.assertEqual(sorted(p.name for p in (self.root / "state/tree2").rglob("*.json")), ["a.json", "b.json"])

    def test_the_oracle_does_not_follow_a_link_its_cli_left_as_its_session_record(self):
        from types import SimpleNamespace
        home, state = self.root / "home", self.root / "state"
        (home / "sessions").mkdir(parents=True)
        state.mkdir()
        (self.root / "host.txt").write_text("host data")
        (home / "sessions" / (SID + ".json")).symlink_to(self.root / "host.txt")
        with self.assertRaises(ValueError):
            oracle_agent.OracleAdapter().capture_session(SimpleNamespace(home=home, session_state=state), SID)
        self.assertEqual(list(state.iterdir()), [])


class ShownErrorTests(unittest.TestCase):
    """What an adapter gets wrong is told to the user, not only its exception type."""

    def setUp(self):
        self.addCleanup(agent_adapter._registered.clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_an_adapter_that_sets_the_sandboxs_own_directories_is_refused_with_its_reason(self):
        class SetsHome(oracle_agent.OracleAdapter):
            def command(self, turn):
                return ["true"], {"HOME": str(turn.home)}
        (self.root / "designs").mkdir()
        for name in ("work", "reference"):
            (self.root / name).mkdir()
        for name in ("prompt.txt", "schema.json"):
            (self.root / name).write_text("{}")
        profile = {"schema_version": 1, "backend": "agent_adapter", **host(), "srt_node": "/x/node",
                   "srt_entrypoint": "/x/cli.js", "tini": "/x/tini", "controller_path": ["/usr/bin"],
                   "runtime_read_paths": ["/usr"], "cad_python": "/x/cad-python", "chrono_python": "/x/chrono-python",
                   "adapter": ORACLE, "settings": {"designs": str(self.root / "designs")}}
        request = {"client": "oracle", "work_source": str(self.root / "work"), "reference_source": str(self.root / "reference"),
                   "response_schema_file": str(self.root / "schema.json"), "prompt_file": str(self.root / "prompt.txt")}
        agent_adapter.register("oracle", ORACLE)
        with outside_slurm(), self.assertRaisesRegex(agent_adapter.AdapterError, "cannot set HOME"):
            SetsHome().run(request, profile, self.root / "out", None, lambda row: None)
        with outside_slurm(), self.assertRaisesRegex(agent_adapter.AdapterError, "profile is not usable"):
            SetsHome().run(request, {**profile, "node": "elsewhere"}, self.root / "out2", None, lambda row: None)

    def test_a_declared_model_api_is_what_the_sandbox_inspects_and_other_hosts_are_only_allowed(self):
        class WithModel(oracle_agent.OracleAdapter):
            api = {"kind": "openai_chat", "base_url": "https://Model.vendor.example/v1"}

            def model_api(self, settings):
                return self.api

            def allowed_domains(self, settings):
                return ["telemetry.vendor.example", "model.vendor.example"]

            def command(self, turn):
                return ["true"], {}
        declared = {"kind": "openai_chat", "host": "model.vendor.example", "port": "", "prefix": "/v1"}
        self.assertEqual(WithModel().network({}), (["model.vendor.example", "telemetry.vendor.example"], [declared]))
        self.assertEqual(oracle_agent.OracleAdapter().network({}), ([], []))
        for wrong in ("https://model.vendor.example/v1", {"kind": "openai_chat"},
                      {"kind": "grpc", "base_url": "https://model.vendor.example"},
                      {"kind": "openai_chat", "base_url": "http://model.vendor.example/v1"}):
            adapter = WithModel()
            adapter.api = wrong
            with self.assertRaisesRegex(agent_adapter.AdapterError, "model_api"):
                adapter.network({})
        (self.root / "designs").mkdir()
        for name in ("work", "reference"):
            (self.root / name).mkdir()
        for name in ("prompt.txt", "schema.json"):
            (self.root / name).write_text("{}")
        profile = {"schema_version": 1, "backend": "agent_adapter", **host(), "srt_node": "/x/node",
                   "srt_entrypoint": "/x/cli.js", "tini": "/x/tini", "controller_path": ["/usr/bin"],
                   "runtime_read_paths": ["/usr"], "cad_python": "/x/cad-python", "chrono_python": "/x/chrono-python",
                   "adapter": ORACLE, "settings": {"designs": str(self.root / "designs")}}
        request = {"client": "oracle", "work_source": str(self.root / "work"), "reference_source": str(self.root / "reference"),
                   "response_schema_file": str(self.root / "schema.json"), "prompt_file": str(self.root / "prompt.txt")}
        agent_adapter.register("oracle", ORACLE)
        asked = {}

        def sandbox(policy, command, output, **options):
            asked.update(options)
            raise RuntimeError("stop here")
        from ..benchmark_sandbox import srt
        with outside_slurm(), patch.object(srt, "run_srt", sandbox), self.assertRaises(Exception):
            WithModel().run(request, profile, self.root / "out", threading.Event(), lambda row: None)
        self.assertEqual(asked["allowed_domains"], ["model.vendor.example", "telemetry.vendor.example"])
        self.assertEqual(asked["model_endpoints"], [declared])

    def test_a_logins_secret_values_are_found_by_their_names_and_withheld(self):
        from ..benchmark_sandbox import login_values
        account = self.root / "account"
        (account / "credentials").mkdir(parents=True)
        (account / "credentials/login.json").write_text(json.dumps({
            "access_token": "ACCESS-0123456789abcdef", "nested": {"refresh_token": "REFRESH-0123456789abcdef"},
            "expires_at": 1795845266, "scope": "inference:all-of-it-here", "token_type": "Bearer"}))
        (account / "config.toml").write_text('base_url = "https://api.vendor.example/v1/chat"\n'
                                             '[provider]\napi_key = "synthetic-login-key-0123456789"\nmodel = "a-long-model-name-here"\n')
        values = login_values.values_of([account])
        self.assertEqual(sorted(values), ["ACCESS-0123456789abcdef", "REFRESH-0123456789abcdef", "synthetic-login-key-0123456789"])
        text, leaked = login_values.withhold('{"content": "token ACCESS-0123456789abcdef and synthetic-login-key-0123456789"}', values)
        self.assertTrue(leaked)
        self.assertEqual(json.loads(text)["content"], "token %s and %s" % (login_values.MARK, login_values.MARK))
        self.assertEqual(login_values.withhold("https://api.vendor.example/v1/chat Bearer", values), ("https://api.vendor.example/v1/chat Bearer", False))
        self.assertEqual(login_values.values_of([self.root / "absent"]), [])

    def test_a_turn_whose_output_holds_the_login_is_stopped_and_the_value_is_not_recorded(self):
        secret = "synthetic-login-key-0123456789abcdef"
        login = self.root / "login.json"
        login.write_text(json.dumps({"api_key": secret}))

        class WithLogin(oracle_agent.OracleAdapter):
            def secret_paths(self, settings):
                return [login]

            def command(self, turn):
                return ["true"], {}

            def events(self, line, turn):
                return [{"type": "message", "text": line}]
        (self.root / "designs").mkdir()
        for name in ("work", "reference"):
            (self.root / name).mkdir()
        for name in ("prompt.txt", "schema.json"):
            (self.root / name).write_text("{}")
        profile = {"schema_version": 1, "backend": "agent_adapter", **host(), "srt_node": "/x/node",
                   "srt_entrypoint": "/x/cli.js", "tini": "/x/tini", "controller_path": ["/usr/bin"],
                   "runtime_read_paths": ["/usr"], "cad_python": "/x/cad-python", "chrono_python": "/x/chrono-python",
                   "adapter": ORACLE, "settings": {"designs": str(self.root / "designs")}}
        request = {"client": "oracle", "work_source": str(self.root / "work"), "reference_source": str(self.root / "reference"),
                   "response_schema_file": str(self.root / "schema.json"), "prompt_file": str(self.root / "prompt.txt")}
        agent_adapter.register("oracle", ORACLE)

        def sandbox(policy, command, output, **options):       # the CLI prints what the model asked it to read
            Path(output).mkdir(parents=True)
            (Path(output) / "stdout.log").write_text("the key is " + secret + "\n")
            return {"cleanup_confirmed": True, "returncode": 0}
        from ..benchmark_sandbox import srt
        seen = []
        with outside_slurm(), patch.object(srt, "run_srt", sandbox), \
                self.assertRaisesRegex(agent_adapter.AdapterError, "login appeared in the turn output"):
            WithLogin().run(request, profile, self.root / "out", threading.Event(), seen.append)
        recorded = next((self.root / "out").rglob("events.jsonl")).read_text()
        self.assertNotIn(secret, recorded + json.dumps(seen))
        self.assertIn("[login value withheld]", recorded)

    def test_the_transport_writes_an_adapters_refusal_where_the_harness_reads_it(self):
        import io
        from contextlib import redirect_stderr
        request = self.root / "request.json"
        request.write_text(json.dumps({"client": "oracle", "model": "oracle"}))
        output = self.root / "out"
        output.mkdir()
        with patch.object(formal_transport, "run_turn", side_effect=agent_adapter.AdapterError("An adapter cannot set HOME")), \
                patch("sys.argv", ["formal_transport", "--request", str(request), "--output", str(output)]), \
                redirect_stderr(io.StringIO()) as shown:
            self.assertEqual(formal_transport.main(), 1)
        receipt = json.loads((output / "formal-receipt.json").read_text())
        self.assertEqual(receipt["backend_receipt"], {"error_type": "AdapterError", "adapter_error": "An adapter cannot set HOME"})
        self.assertIn("An adapter cannot set HOME", shown.getvalue())
        with patch.object(formal_transport, "run_turn", side_effect=ValueError("holds a secret")), \
                patch("sys.argv", ["formal_transport", "--request", str(request), "--output", str(self.root / "out3")]), \
                redirect_stderr(io.StringIO()) as shown:
            (self.root / "out3").mkdir()
            formal_transport.main()
        self.assertNotIn("holds a secret", shown.getvalue() + (self.root / "out3/formal-receipt.json").read_text())


class OracleCliTests(unittest.TestCase):
    """The oracle's own program, run directly: what it does in a turn."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        example = self.root / "designs/EX01"
        for name, text in (("task.md", "Build a fixture mechanism.\n"), ("design/scene.json", "{}"),
                           ("reviewer_binding/binding.py", "# binding")):
            (example / name).parent.mkdir(parents=True, exist_ok=True)
            (example / name).write_text(text)
        (self.root / "designs/README.md").write_text("not a design")
        (self.root / "cli.py").write_text(oracle_agent.CLI)

    def turn(self, role, prompt, session="-"):
        work = self.root / ("work-" + role + "-" + uuid.uuid4().hex[:6])
        work.mkdir()
        (self.root / "prompt.txt").write_text(prompt)
        done = subprocess.run([sys.executable, "-I", str(self.root / "cli.py"), role, str(self.root / "home"),
                               str(self.root / "prompt.txt"), str(self.root / "designs"), session],
                              cwd=work, capture_output=True, text=True)
        return work, [json.loads(line) for line in done.stdout.splitlines()], done.returncode

    def test_it_delivers_the_design_then_the_binding_of_the_task_in_its_prompt(self):
        work, events, code = self.turn("author", "Build a fixture mechanism.\n\nDeliver CAD.")
        self.assertEqual((code, (work / "scene.json").read_text()), (0, "{}"))
        self.assertEqual(json.loads(agent_adapter.terminal_response(events))["status"], "ready")
        sid = agent_adapter.observed_session(events)
        _, again, _ = self.turn("author", "Build a fixture mechanism.", session=sid)
        self.assertEqual(agent_adapter.observed_session(again), sid)
        self.assertIn("turn 2 of this session", json.loads(agent_adapter.terminal_response(again))["summary"])
        review, events, _ = self.turn("reviewer", "Task: Build a fixture mechanism.\nWrite binding.py")
        self.assertEqual((review / "binding.py").read_text(), "# binding")
        self.assertNotEqual(agent_adapter.observed_session(events), sid)

    def test_it_says_so_when_it_has_no_design_for_the_task_or_is_given_an_unknown_session(self):
        work, events, _ = self.turn("author", "Build something else.")
        self.assertEqual(json.loads(agent_adapter.terminal_response(events))["status"], "unsupported")
        self.assertEqual(list(work.iterdir()), [])
        _, events, code = self.turn("author", "Build a fixture mechanism.", session=SID)
        self.assertEqual((code, events[-1]["type"]), (1, "error"))


if __name__ == "__main__":
    unittest.main()
