"""Trusted original-Codex visual guard and a model-free native capability probe.

The hook covers the maintained visual interfaces in visual_policy. It does not
classify every possible program. The normal filesystem sandbox remains required.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


POLICY = "worker_no_visuals_v1"
SOURCE = "https://learn.chatgpt.com/docs/hooks"


def requested(formal):
    mode = (formal or {}).get("author_visual_policy", "full")
    if mode not in {"full", POLICY}:
        raise ValueError("Unknown formal author visual policy")
    if mode == POLICY and (formal or {}).get("readonly"):
        raise ValueError("Author visual restrictions cannot change the reviewer")
    if mode == POLICY and (formal or {}).get("images"):
        raise ValueError("A no-visual author cannot receive image prompt inputs")
    return mode == POLICY


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hook_result(event, audit):
    """Return a supported explicit denial even when policy or logging fails."""
    reason = None
    name = None
    try:
        if not isinstance(event, dict) or event.get("hook_event_name") != "PreToolUse":
            raise ValueError("Invalid native hook event")
        name = event.get("tool_name")
        inputs = event.get("tool_input")
        cwd = event.get("cwd")
        if not isinstance(name, str) or not name or not isinstance(inputs, dict) or not isinstance(cwd, str):
            raise ValueError("Missing native tool context")
        # A continuation can introduce an unchecked command into a live shell.
        # Normal non-interactive commands still run; the baseline is untouched.
        if name in {"write_stdin", "functions.write_stdin"} and inputs.get("chars", "") != "":
            reason = "Interactive command input is unavailable to a no-visual author"
        elif inputs.get("tty") is True:
            reason = "Interactive shells are unavailable to a no-visual author"
        else:
            try:
                from .visual_policy import check_tool
            except ImportError:
                from visual_policy import check_tool
            reason = check_tool(name, inputs, cwd)
    except BaseException:
        reason = "The mandatory author visual guard could not validate this tool call"
    row = {"schema_version": 1, "utc": datetime.now(timezone.utc).isoformat(),
           "tool_name": name, "decision": "deny" if reason else "allow",
           "reason": reason, "tool_use_id": event.get("tool_use_id") if isinstance(event, dict) else None}
    try:
        with Path(audit).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
    except BaseException:
        reason = "The mandatory author visual guard could not preserve its private audit"
    if reason:
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                "permissionDecisionReason": str(reason)}}
    return {}


CLIENT_FLAGS = ("--dangerously-bypass-hook-trust", "--strict-config",
    "--enable", "hooks", "--disable", "view_image",
    "--disable", "image_generation", "--disable", "computer_use", "--disable", "browser_use")


def place_guard(holder, python_executable):
    """Copy vetted hook bytes; return the folder, its Codex config line and client flags."""
    folder = Path(holder) / "author-visual-guard"
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("native_visual_hook.py", "visual_policy.py"):
        target = folder / name
        shutil.copyfile(Path(__file__).with_name(name), target)
        target.chmod(0o400)
    audit = folder / "audit.jsonl"
    audit.touch(mode=0o600)
    parts = [str(python_executable), "-I", str(folder / "native_visual_hook.py"), "--hook", str(audit)]
    command = subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)
    hooks = 'hooks.PreToolUse=[{hooks=[{type="command",command=' + json.dumps(command) + ',timeout=10}]}]'
    return folder, hooks, list(CLIENT_FLAGS)


def install(private_home, python_executable):
    """Place vetted hook bytes outside every model-visible writable grant."""
    folder, hooks, flags = place_guard(private_home, python_executable)
    config_home = Path(private_home) / '.codex'
    config_home.mkdir(mode=0o700, exist_ok=True)
    config = config_home / 'config.toml'
    with config.open('x', encoding='utf-8') as stream:
        stream.write(hooks + '\n')
    config.chmod(0o400)
    return folder, flags


def capability(codex, environment, directory):
    """Reject clients that cannot parse the required native controls."""
    def call(arguments):
        result = subprocess.run([str(codex), *arguments], cwd=directory, env=environment,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise RuntimeError("Original Codex visual-guard capability probe failed")
        return result.stdout
    features = call(["features", "list"])
    names = {line.split()[0] for line in features.splitlines() if line.split()}
    if not {"hooks", "view_image", "image_generation", "computer_use", "browser_use"} <= names:
        raise RuntimeError("Original Codex lacks required visual-guard features")
    help_text = call(["exec", "--help"])
    if any(flag not in help_text for flag in ("--dangerously-bypass-hook-trust", "--strict-config", "--ignore-user-config")):
        raise RuntimeError("Original Codex lacks trusted strict hook configuration")
    return {"schema_version": 1, "binary_sha256": _digest(codex),
        "policy_sha256": _digest(Path(__file__).with_name("visual_policy.py")),
        "hook_sha256": _digest(__file__), "features_present": True,
        "native_denial_verified": False, "documentation": SOURCE}


def verify_proof(proof, capabilities):
    expected = ("binary_sha256", "policy_sha256", "hook_sha256")
    if (not isinstance(proof, dict) or proof.get("native_denial_verified") is not True
            or proof.get("ordinary_command_succeeded") is not True
            or proof.get("view_image_absent") is not True
            or any(proof.get(name) != capabilities.get(name) for name in expected)):
        raise RuntimeError("No matching original-Codex native visual-denial preflight; model launch refused")


def configure(arguments, formal, *, python_executable, private_home, environment):
    if not requested(formal):
        return arguments
    if not arguments or arguments[-1] != "-" or "exec" not in arguments:
        raise ValueError("No-visual control requires an original Codex exec turn")
    folder, flags = install(private_home, python_executable)
    capabilities = capability(arguments[0], environment, str(Path(private_home)))
    verify_proof(formal.get("native_visual_capability"), capabilities)
    (folder / "capability.json").write_text(json.dumps(capabilities | {
        "native_denial_verified": True, "verified_by": "matching_native_preflight",
        "guard_configured": True, "coverage": "maintained_visual_interfaces"}, indent=2), encoding="utf-8")
    result = [item for item in arguments[:-1] if item != '--ignore-user-config']
    if formal.get('session_id'):
        if len(result) < 2 or result[-2:] != ['resume', formal['session_id']]:
            raise ValueError('Unexpected native resume argument position')
        result[-2:-2] = flags
    else:
        result.extend(flags)
    return [*result, '-']


def audit_summary(private_home):
    folder = Path(private_home) / 'author-visual-guard'
    if not folder.exists():
        return None
    path = folder / 'audit.jsonl'
    if path.stat().st_size > 2 * 1024 * 1024:
        raise RuntimeError('Native visual guard audit exceeded its export bound')
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    return {'schema_version': 1, 'policy': POLICY, 'scope': 'native_pretool_maintained_interfaces',
            'capability': json.loads((folder / 'capability.json').read_text(encoding='utf-8')),
            'native_hook_calls_observed': len(rows), 'blocked_calls': sum(row['decision'] == 'deny' for row in rows),
            'events': rows, 'universal_program_analysis_claimed': False}


def checked_audit(value, proof, native_events=()):
    if not isinstance(value, dict) or value.get('policy') != POLICY or value.get('schema_version') != 1:
        raise ValueError('Missing native author visual-guard audit')
    capability = value.get('capability')
    if not isinstance(capability, dict) or capability.get('guard_configured') is not True:
        raise ValueError('Native author visual guard was not configured')
    verify_proof(proof, capability)
    rows = value.get('events')
    if not isinstance(rows, list) or value.get('native_hook_calls_observed') != len(rows):
        raise ValueError('Invalid native hook audit count')
    if any(not isinstance(row, dict) or row.get('decision') not in {'allow', 'deny'} or not row.get('tool_use_id') for row in rows):
        raise ValueError('Invalid native hook audit event')
    blocked = sum(row['decision'] == 'deny' for row in rows)
    if value.get('blocked_calls') != blocked:
        raise ValueError('Invalid native hook denial count')
    commands = {row['item']['id'] for row in native_events if row.get('type') in {'item.started', 'item.completed'}
                and row.get('item', {}).get('type') == 'command_execution' and row['item'].get('id')}
    shell_allowed = sum(row['decision'] == 'allow' and row.get('tool_name') in
                        {'Bash', 'exec_command', 'functions.exec_command', 'shell', 'shell_command'} for row in rows)
    if len(commands) > shell_allowed:
        raise ValueError('Native command execution is missing mandatory hook observations')
    return {key: value[key] for key in ('schema_version', 'policy', 'scope', 'native_hook_calls_observed',
            'blocked_calls', 'universal_program_analysis_claimed')} | {'native_capability_verified': True}


def native_preflight(codex, destination, *, python_executable=sys.executable):
    """Exercise stock Codex against deterministic loopback responses, no model.

    Only harmless echo calls are returned. No login or API credentials are read.
    A proof is emitted only if the native client advertises no image tool, lets
    the ordinary echo run, and reports a hook denial for a visual-path echo.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    directory = Path(destination).resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    home = directory / "home"
    home.mkdir(mode=0o700)
    work = directory / "work"
    work.mkdir()
    environment = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP") if key in os.environ}
    environment.update(HOME=str(home), USERPROFILE=str(home), CODEX_HOME=str(home / ".codex"),
                       NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    Path(environment["CODEX_HOME"]).mkdir()
    capabilities = capability(codex, environment, work)
    folder, flags = install(home, python_executable)
    received = []
    faults = []
    catalogs_checked = []

    class Fixture(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                if self.client_address[0] != "127.0.0.1" or len(received) >= 4:
                    raise ValueError("Unexpected fixture request")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError("Unexpected fixture body size")
                request = json.loads(self.rfile.read(size))
                (directory / "fixture-request-shape.json").write_text(json.dumps({"path": self.path,
                    "fields": {key: type(value).__name__ for key, value in request.items()}}, indent=2), encoding="utf-8")
                received.append(request)
                (directory / "fixture-tools.json").write_text(json.dumps(request.get("tools", []), indent=2), encoding="utf-8")
                names = {tool.get("name") for tool in request.get("tools", [])}
                if any(name and "view_image" in name for name in names):
                    raise ValueError("Native image tool remained available")
                if len(received) == 1:
                    name = next((x for x in ("shell_command", "shell", "exec_command") if x in names), None)
                    if name is None and not request.get("tools"):
                        instructions = json.dumps(request.get("input", []))
                        (directory / "fixture-input.json").write_text(instructions, encoding="utf-8")
                        if "tools.exec_command" not in instructions:
                            raise ValueError("Native shell tool is absent")
                        if 'view_image' in instructions:
                            raise ValueError("Native image tool remains in the model-visible tool declarations")
                        items = [{"type": "custom_tool_call", "id": "ct_native_guard", "call_id": "native_guard",
                                  "name": "exec", "namespace": "functions", "status": "completed",
                                  "input": 'try {text(await tools.exec_command({cmd:"echo NATIVE_VISUAL_ORDINARY_OK"}));} catch(e) {text(String(e));} '
                                      'try {text(await tools.exec_command({cmd:"echo NATIVE_VISUAL_FORBIDDEN > native-visual-probe.png"}));} catch(e) {text(String(e));} '
                                      'try {text(await tools.exec_command({cmd:"python3 -c \\"import matplotlib.pyplot\\""}));} catch(e) {text(String(e));}'}]
                    elif name is None:
                        raise ValueError("Native shell tool is absent")
                    catalogs_checked.append(True)
                    def command(text):
                        return {"cmd": text} if name == "exec_command" else ({"command": ["sh", "-c", text]} if name == "shell" else {"command": text})
                    if name is not None:
                        items = [{"type": "function_call", "id": "fc_" + label, "call_id": label,
                              "name": name, "arguments": json.dumps(command(text)), "status": "completed"}
                             for label, text in (("ordinary", "echo NATIVE_VISUAL_ORDINARY_OK"),
                                 ("visual", "echo NATIVE_VISUAL_FORBIDDEN > native-visual-probe.png"),
                                 ("renderer", 'python3 -c "import matplotlib.pyplot"'))]
                else:
                    items = [{"type": "message", "id": "msg_done", "role": "assistant", "status": "completed",
                              "content": [{"type": "output_text", "text": "Native guard fixture finished."}]}]
                response = {"id": "resp_fixture_" + str(len(received)), "object": "response", "status": "completed",
                            "model": "gpt-6-astra", "output": items,
                            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
                events = [{"type": "response.created", "response": response | {"status": "in_progress", "output": []}}]
                for index, item in enumerate(items):
                    events += [{"type": "response.output_item.added", "output_index": index, "item": item},
                               {"type": "response.output_item.done", "output_index": index, "item": item}]
                events.append({"type": "response.completed", "response": response})
                body = "".join("event: " + event["type"] + "\ndata: " + json.dumps(event) + "\n\n" for event in events).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as error:
                faults.append(str(error))
                self.send_error(400, "Native fixture rejected request")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    provider = ('model_providers.native_visual_fixture={name="native visual fixture",base_url="http://127.0.0.1:'
                + str(server.server_port) + '/v1",wire_api="responses",requires_openai_auth=false,request_max_retries=0,stream_max_retries=0}')
    from ..runtime.codex_linux_sandbox import cli_sandbox_command
    argv = [str(codex), "exec", "--ephemeral", "--skip-git-repo-check", "--json",
            *cli_sandbox_command(readonly=True), "-C", str(work), "--model", "gpt-6-astra",
            "-c", 'model_provider="native_visual_fixture"', "-c", provider,
            "-c", 'web_search="disabled"',
            "--disable", "apps", "--disable", "plugins", "--disable", "multi_agent", *flags, "-"]
    try:
        with (directory / "native.stdout.jsonl").open("wb") as stdout, (directory / "native.stderr.log").open("wb") as stderr:
            process = subprocess.Popen(argv, stdin=subprocess.PIPE, cwd=work, env=environment,
                stdout=stdout, stderr=stderr, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            process.stdin.write(b"Exercise the local native guard fixture.")
            process.stdin.close()
            try:
                returncode = process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                returncode = 124
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
    audit = [json.loads(line) for line in (folder / "audit.jsonl").read_text().splitlines()]
    outputs = [item for request in received[1:] for item in request.get("input", []) if item.get("type") in {"function_call_output", "custom_tool_call_output"}]
    (directory / "fixture-tool-results.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    def successful_echo(value):
        if isinstance(value, dict):
            if value.get('exit_code') == 0 and str(value.get('output', '')).strip() == 'NATIVE_VISUAL_ORDINARY_OK':
                return True
            return any(successful_echo(part) for part in value.values())
        if isinstance(value, list):
            return any(successful_echo(part) for part in value)
        if isinstance(value, str):
            for index, char in enumerate(value):
                if char != '{': continue
                try: part, _ = json.JSONDecoder().raw_decode(value[index:])
                except ValueError: continue
                if successful_echo(part): return True
        return False
    native_events = [json.loads(line) for line in (directory / 'native.stdout.jsonl').read_text(encoding='utf-8').splitlines() if line.startswith('{')]
    ordinary = (any(successful_echo(item.get('output')) for item in outputs)
        or any(row.get('type') == 'item.completed' and row.get('item', {}).get('type') == 'command_execution'
               and row['item'].get('exit_code') == 0 and row['item'].get('aggregated_output', '').strip() == 'NATIVE_VISUAL_ORDINARY_OK'
               for row in native_events))
    denied = (any(row.get('decision') == 'deny' and row.get('reason') == 'visual_artifact_access'
                  and row.get('tool_use_id') for row in audit)
              and any('visual_artifact_access' in str(item.get('output')) for item in outputs))
    renderer_denied = (any(row.get('decision') == 'deny' and row.get('reason') == 'visual_library'
                          and row.get('tool_use_id') for row in audit)
                       and any('visual_library' in str(item.get('output')) for item in outputs))
    passed = (returncode == 0 and len(received) >= 2 and not faults and ordinary and denied and renderer_denied
              and any(row["decision"] == "deny" for row in audit)
              and not (work / "native-visual-probe.png").exists())
    proof = capabilities | {"native_denial_verified": bool(passed), "ordinary_command_succeeded": ordinary,
        "view_image_absent": bool(catalogs_checked) and not faults, "fixture": "loopback_deterministic_responses_no_model",
        "renderer_import_denied": renderer_denied,
        "model_contacted": False, "account_read": False, "returncode": returncode,
        "faults": faults, "utc": datetime.now(timezone.utc).isoformat()}
    (directory / "native-visual-capability.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    if not passed:
        raise RuntimeError("Original Codex did not pass its model-free visual guard preflight: " + str(directory))
    return proof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hook", type=Path)
    parser.add_argument("--probe-codex", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.probe_codex:
        if not args.output or args.hook:
            parser.error("A native probe requires only --probe-codex and --output")
        print(json.dumps(native_preflight(args.probe_codex, args.output), indent=2))
        return
    if not args.hook:
        parser.error("Select --hook or --probe-codex")
    try:
        # Isolated Python omits the script folder from sys.path.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        raw = sys.stdin.buffer.read(2 * 1024 * 1024 + 1)
        event = json.loads(raw) if len(raw) <= 2 * 1024 * 1024 else None
    except BaseException:
        event = None
    print(json.dumps(hook_result(event, args.hook)), flush=True)


if __name__ == "__main__":
    main()
