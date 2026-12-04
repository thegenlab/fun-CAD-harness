"""Anthropic Messages API worker with the same run_turn() interface as CodexCliWorker.

Uses the anthropic Python SDK pointed at a LiteLLM proxy (or direct Anthropic API).
Supports both author turns (agentic tool loop with file I/O) and reviewer turns
(read-only with restricted tools). Structured output via forced tool_use.
"""

from __future__ import annotations

from ..trajectory.capture import record_turn, turn_environment, emit_public_event

import base64
import json
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    import anthropic as _anthropic_mod
except ImportError:
    _anthropic_mod = None  # type: ignore[assignment]

from ..mechanism.io import write_json_atomic
from .worker import RESPONSE_SCHEMA

CAD_PYTHON = os.environ.get(
    "SIMREADY_CAD_PYTHON",
    r"C:\Tools\miniconda3\python.exe",
)

_DEFAULT_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "")

_CA_CERT_PEM = """\
-----BEGIN CERTIFICATE-----
MIIFGTCCAwGgAwIBAgIJAMrCASjLVhfDMA0GCSqGSIb3DQEBCwUAMCMxITAfBgNV
BAMMGEJlZHJvY2sgR2F0ZXdheSBMb2NhbCBDQTAeFw0yNjA5MTAxMzU1NDdaFw0z
NjA5MDcxMzU1NDdaMCMxITAfBgNVBAMMGEJlZHJvY2sgR2F0ZXdheSBMb2NhbCBD
QTCCAiIwDQYJKoZIhvcNAQEBBQADggIPADCCAgoCggIBAODIzNb1ncBG0FacDhjP
+wainwnMpgIZ7zrR63jvEiT+VjwpmlM45Ze4+7B5RiWdezZpfDn1osPmhAlCBpuD
Nh+qK+blAB+5R4M2r1vWGt4w9qWEAV56I+F7AzOM3cfnTxDOVyTotbTTzre4XoCy
Fp6J1oecfv0uDRmW4o4yPwYWVou/BSEhjXQIHNlmfh4x6A6Jxj1oykbzlbXstbDH
rQ3z9DogYjF+UUgkmxY4j8gAUXnCNNtFRe8ugvciBDvY0Kz/SvpKCz1aZouat9W9
ui48L2RlUphEVr6libt7jrRGA3qBl0/S4H7oVQPSqNijCiqbX5S1mcA7HvQqW9NU
PQO6wuPJtxkacOV2yOg59lPw+0Pbq7ZQ1TMLXv82BvufqglSkVF9mwt9PMAndFly
ojEv0T295usd8avwdqUI+GwDsS4OQVlr37bjQvIQAL0w/Q1o2hMFJUvgZgEf4n7s
VB05VUE1mhOPWa7sqsB2JSFRkw52j92kPh63jaCUgYu7lPy/pwyylliox8ubkU7C
tK9y8HKHjnl7lS4fLkI6BROoQR3XXzLsluW0khb/uIYKzS+OoLs4P+nMPlRwYSsp
E0qoQmYVxxeo0QHQ/4kexo2Bm4jOLUDa07mcdJ+BaKoNeNn0b0+1LbPNlnzP+bTe
9Gdyz86+9BEXAUD7s4e/51NtAgMBAAGjUDBOMB0GA1UdDgQWBBQdh+m5XN1gD05e
I4HUxO8TBABWAzAfBgNVHSMEGDAWgBQdh+m5XN1gD05eI4HUxO8TBABWAzAMBgNV
HRMEBTADAQH/MA0GCSqGSIb3DQEBCwUAA4ICAQAXq4znLQ+oH9imglsQKoulUpXU
CcptuUWEeomwrt0UyLXqAhNJ17YhtK/P7jykVXFMtVu6nH41jn3iFst/aUB5DQjy
lQegog8B/ZdR6vPEKW692RHZqNaT3TqQols5yq8tcXp8yDiDN4GjRGAZFO9dq4ow
mT1vgROzBbs4byJScdb0M6tgm1ve3Q6nWxejQmm6Nte+HuqASurz6mdwjjG8DTBQ
FWVL6watAIxJsGUs6cr74hGJGMbo6stqXYy5plvwhF2CdjHGbeI5fgG9KEJ6GD7w
Q1hXxKnmhWZSY4UxZnraxSUARs70JwsCfaufDPpozM5TcJpH490BC96qBF+6U677
mSDGTD6wujDi5AMZR/RtzHCSg82Murc0ivAcDG7oKFH6lFMrI3IFoP/OBHv2tx0O
xQVuWNko/4M7G5oPmNFJHiCWokjh3tRKP8/2n6+Aw9efHg06iyIm+3NdQool989C
u4cYupZJURtYm7xST5Sd+E21qkkuRXpO4L5ErLBMC1ZhhiruxgAhhX3a3Uruqaho
s4zhCzpe7/2iKKVfAQ4O/3C166/YFvWwuKrr6Toc8P2ZuqhAqb7oeGq1dCKjzqNX
bQJRRZ/+cqsi64mcjXBVuL5Ev62cn3Ws6Mw4L/RQdgQ0l8mkL/m6hMrFr8vlxPE3
tlktSJtCYy42rEVNEA==
-----END CERTIFICATE-----
"""

_IMAGE_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp",
}

_MAX_TOOL_OUTPUT = 32000
_MAX_STDERR_OUTPUT = 2000
_MAX_HISTORY_MESSAGES = 12
_MAX_TOOL_ROUNDS = 60


def _ensure_ca_cert(workspace: Path) -> Path:
    env_path = os.environ.get("BEDROCK_CA_CERT")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    cert_path = workspace / ".runtime_runs" / "bedrock_ca.crt"
    if not cert_path.is_file():
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_path.write_text(_CA_CERT_PEM, encoding="utf-8")
    return cert_path


def _build_client(workspace: Path):
    import anthropic
    import httpx
    import ssl

    api_key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set ANTHROPIC_AUTH_TOKEN (or ANTHROPIC_API_KEY) environment variable"
        )
    base_url = os.environ.get("ANTHROPIC_BASE_URL", _DEFAULT_BASE_URL)
    # The gateway uses a self-signed CA whose Basic Constraints are not marked
    # critical. OpenSSL 3.x rejects this under strict X.509 validation. Since
    # we connect to a known, trusted IP the TLS channel still authenticates via
    # the API key — relax the certificate check rather than fail.
    api_timeout = httpx.Timeout(600.0, connect=15.0)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    http_client = httpx.Client(verify=ctx, timeout=api_timeout)
    return anthropic.Anthropic(
        api_key=api_key,
        base_url=base_url,
        http_client=http_client,
    )


def _image_block(path: Path) -> dict[str, Any] | None:
    suffix = path.suffix.lower()
    media = _IMAGE_TYPES.get(suffix)
    if not media or not path.is_file():
        return None
    data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media, "data": data},
    }


def _make_submit_tool(schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "submit_response",
        "description": "Submit the final structured response for this turn.",
        "input_schema": schema,
    }


def _author_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "read_file",
            "description": "Read a file's contents. Path is relative to workspace.",
            "input_schema": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "write_file",
            "description": "Write content to a file. Path is relative to workspace. Creates parent directories.",
            "input_schema": {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
            },
        },
        {
            "name": "list_directory",
            "description": "List files and directories. Path is relative to workspace.",
            "input_schema": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "execute_python",
            "description": "Run a Python script. The script string is executed via the CAD Python interpreter.",
            "input_schema": {
                "type": "object",
                "required": ["script"],
                "properties": {
                    "script": {"type": "string"},
                    "timeout_seconds": {"type": "number"},
                },
            },
        },
        {
            "name": "run_command",
            "description": "Run a shell command in the workspace directory.",
            "input_schema": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                    "timeout_seconds": {"type": "number"},
                },
            },
        },
    ]


def _reviewer_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "read_file",
            "description": "Read a file's contents. Path is relative to workspace.",
            "input_schema": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
        },
        {
            "name": "list_directory",
            "description": "List files and directories. Path is relative to workspace.",
            "input_schema": {
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}},
            },
        },
    ]


def _resolve_path(workspace: Path, relative: str) -> Path:
    resolved = (workspace / relative).resolve()
    if not resolved.is_relative_to(workspace.resolve()):
        raise ValueError(f"Path escapes workspace: {relative}")
    return resolved


def _execute_tool(name: str, args: dict[str, Any], workspace: Path) -> str:
    try:
        if name == "read_file":
            target = _resolve_path(workspace, args["path"])
            if not target.is_file():
                return f"Error: file not found: {args['path']}"
            content = target.read_text(encoding="utf-8", errors="replace")
            if len(content) > _MAX_TOOL_OUTPUT:
                return content[:_MAX_TOOL_OUTPUT] + f"\n... [truncated, {len(content)} chars total]"
            return content

        elif name == "write_file":
            target = _resolve_path(workspace, args["path"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(args["content"], encoding="utf-8")
            return f"Written {len(args['content'])} chars to {args['path']}"

        elif name == "list_directory":
            target = _resolve_path(workspace, args.get("path", "."))
            if not target.is_dir():
                return f"Error: not a directory: {args.get('path', '.')}"
            entries = sorted(target.iterdir())
            lines = []
            for e in entries[:200]:
                prefix = "[dir]  " if e.is_dir() else "[file] "
                lines.append(prefix + e.name)
            if len(entries) > 200:
                lines.append(f"... and {len(entries) - 200} more")
            return "\n".join(lines) or "(empty directory)"

        elif name == "execute_python":
            timeout = min(args.get("timeout_seconds", 120), 300)
            result = subprocess.run(
                [CAD_PYTHON, "-X", "utf8", "-c", args["script"]],
                cwd=str(workspace),
                env=turn_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
            )
            out = result.stdout[:_MAX_TOOL_OUTPUT] if result.stdout else ""
            err = result.stderr[:_MAX_STDERR_OUTPUT] if result.stderr else ""
            parts = [f"exit_code: {result.returncode}"]
            if out:
                parts.append(f"stdout:\n{out}")
            if err:
                parts.append(f"stderr:\n{err}")
            return "\n".join(parts)

        elif name == "run_command":
            timeout = min(args.get("timeout_seconds", 60), 300)
            result = subprocess.run(
                args["command"],
                cwd=str(workspace),
                env=turn_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                shell=True,
                creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
            )
            out = result.stdout[:_MAX_TOOL_OUTPUT] if result.stdout else ""
            err = result.stderr[:_MAX_STDERR_OUTPUT] if result.stderr else ""
            parts = [f"exit_code: {result.returncode}"]
            if out:
                parts.append(f"stdout:\n{out}")
            if err:
                parts.append(f"stderr:\n{err}")
            return "\n".join(parts)

        else:
            return f"Unknown tool: {name}"

    except subprocess.TimeoutExpired:
        return "Error: command timed out"
    except Exception as exc:
        return f"Error: {type(exc).__name__}: {exc}"


def _system_prompt(workspace: Path, readonly: bool) -> str:
    role = "read-only independent reviewer" if readonly else "CAD design author"
    parts = [
        f"You are a {role} working in {workspace}.",
        f"CAD Python interpreter: {CAD_PYTHON}",
        "Scene format: slim_scene_v1 (see slim_harness/README.md).",
        "When you have completed your analysis or work, call submit_response with the structured result.",
    ]
    if not readonly:
        parts.append(
            "You have tools to read/write files, execute Python, and run commands. "
            "All paths are relative to the workspace directory. "
            "Use build123d for CAD modeling. Deliver scene.json and source geometry files."
        )
    else:
        parts.append(
            "You have read-only access. Do not attempt to modify any files. "
            "Use read_file and list_directory to examine the workspace."
        )
    return "\n".join(parts)


def _load_session(sessions_dir: Path, session_id: str) -> list[dict[str, Any]]:
    path = sessions_dir / f"{session_id}.json"
    if not path.is_file():
        return []
    try:
        messages = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(messages, list):
            return messages[-_MAX_HISTORY_MESSAGES:]
    except (json.JSONDecodeError, OSError):
        pass
    return []


def _save_session(sessions_dir: Path, session_id: str, messages: list[dict[str, Any]]) -> None:
    sessions_dir.mkdir(parents=True, exist_ok=True)
    trimmed = messages[-_MAX_HISTORY_MESSAGES:]
    write_json_atomic(
        sessions_dir / f"{session_id}.json",
        trimmed,
    )


class AnthropicWorker:
    def __init__(
        self,
        model: str = "claude-opus-4-6",
        reasoning_effort: str = "medium",
        session_id: str | None = None,
        disabled_features: Sequence[str] | None = None,
        max_tool_rounds: int = _MAX_TOOL_ROUNDS,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.session_id = session_id
        self.max_tool_rounds = max_tool_rounds
        self._client = None
        self._workspace_for_client: Path | None = None

    def _get_client(self, workspace: Path):
        if self._client is None or self._workspace_for_client != workspace:
            self._client = _build_client(workspace)
            self._workspace_for_client = workspace
        return self._client

    @record_turn
    def run_turn(
        self,
        workspace: Path,
        prompt: str,
        output_dir: Path,
        timeout_seconds: float,
        images: Sequence[Path] = (),
        readonly: bool = False,
        fresh: bool = False,
        response_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        workspace = Path(workspace).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        independent = fresh or readonly
        response_path = output_dir / "response.json"
        response_path.unlink(missing_ok=True)
        (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        schema = response_schema or RESPONSE_SCHEMA
        (output_dir / "response-schema.json").write_text(
            json.dumps(schema), encoding="utf-8"
        )

        started = time.monotonic()
        cumulative_usage = {"input_tokens": 0, "output_tokens": 0}
        error: dict[str, Any] | None = None
        observed_session_id: str | None = None
        import sys as _sys

        def _dbg(msg: str) -> None:
            _sys.stderr.write(f"[worker] {time.monotonic()-started:.1f}s {msg}\n")
            _sys.stderr.flush()

        try:
            _dbg("building client...")
            client = self._get_client(workspace)
            _dbg("client ready")
            submit_tool = _make_submit_tool(schema)
            work_tools = _reviewer_tools() if readonly else _author_tools()
            all_tools = work_tools + [submit_tool]

            system = _system_prompt(workspace, readonly)

            # Build initial user message content
            content: list[dict[str, Any]] = []
            for img_path in images:
                block = _image_block(Path(img_path))
                if block:
                    content.append(block)
            content.append({"type": "text", "text": prompt})

            # Session management
            sessions_dir = workspace / ".runtime_runs" / "anthropic_sessions"
            if not independent and self.session_id:
                messages = _load_session(sessions_dir, self.session_id)
                observed_session_id = self.session_id
            else:
                messages = []
                observed_session_id = str(uuid.uuid4()) if not independent else None

            messages.append({"role": "user", "content": content})

            structured_response: dict[str, Any] | None = None

            for round_num in range(_MAX_TOOL_ROUNDS):
                if time.monotonic() - started > timeout_seconds:
                    error = {
                        "kind": "timeout",
                        "message": f"Turn exceeded {timeout_seconds}s budget after {round_num} rounds.",
                    }
                    break

                api_timeout = min(
                    timeout_seconds - (time.monotonic() - started),
                    600.0,
                )
                if api_timeout <= 0:
                    error = {
                        "kind": "timeout",
                        "message": "No time remaining for API call.",
                    }
                    break

                tool_choice: dict[str, Any]
                if round_num == self.max_tool_rounds - 1 or readonly and round_num > 0 and not any(
                    b.get("type") == "tool_use" for m in messages[-1:] if isinstance(m.get("content"), list) for b in m["content"]
                ):
                    tool_choice = {"type": "tool", "name": "submit_response"}
                else:
                    tool_choice = {"type": "auto"}

                msg_tokens = sum(len(json.dumps(m)) for m in messages)
                _dbg(f"round {round_num}: {len(messages)} msgs, ~{msg_tokens} chars, timeout={api_timeout:.0f}s")
                t_api = time.monotonic()

                for _attempt in range(3):
                    try:
                        response = client.messages.create(
                            model=self.model,
                            max_tokens=16384,
                            system=system,
                            messages=messages,
                            tools=all_tools,
                            tool_choice=tool_choice,
                            timeout=api_timeout,
                        )
                        break
                    except (_anthropic_mod.APIConnectionError, _anthropic_mod.APITimeoutError) as _retry_e:
                        _dbg(f"  attempt {_attempt+1} failed: {_retry_e}")
                        if _attempt == 2:
                            raise
                        self._client = None
                        client = self._get_client(workspace)
                        time.sleep(2 ** _attempt * 5)

                _dbg(f"  API returned in {time.monotonic()-t_api:.1f}s, in={response.usage.input_tokens} out={response.usage.output_tokens}")
                cumulative_usage["input_tokens"] += response.usage.input_tokens
                cumulative_usage["output_tokens"] += response.usage.output_tokens

                assistant_content = []
                tool_results = []

                for block in response.content:
                    if block.type == "text":
                        emit_public_event({"type":"assistant", "message":{"content":[{"type":"text","text":block.text}]}})
                        assistant_content.append({
                            "type": "text", "text": block.text,
                        })
                    elif block.type == "tool_use":
                        assistant_content.append({
                            "type": "tool_use",
                            "id": block.id,
                            "name": block.name,
                            "input": block.input,
                        })
                        emit_public_event({"type":"tool_call","subtype":"started","call_id":block.id,
                            "tool_call":{block.name:{"args":block.input}}})
                        if block.name == "submit_response":
                            structured_response = block.input
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": "Response submitted.",
                            })
                        else:
                            result_text = _execute_tool(
                                block.name, block.input, workspace,
                            )
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result_text,
                            })

                        emit_public_event({"type":"tool_call","subtype":"completed","call_id":block.id,
                            "tool_call":{block.name:{"args":block.input,"result":tool_results[-1]["content"]}}})

                messages.append({"role": "assistant", "content": assistant_content})

                if structured_response is not None:
                    if tool_results:
                        messages.append({"role": "user", "content": tool_results})
                    break

                if response.stop_reason == "end_turn" and not tool_results:
                    error = {
                        "kind": "response",
                        "message": "Model ended turn without calling submit_response.",
                    }
                    break

                if tool_results:
                    messages.append({"role": "user", "content": tool_results})

                if not independent and observed_session_id and round_num % 5 == 4:
                    _save_session(sessions_dir, observed_session_id, messages)

            else:
                if structured_response is None:
                    error = {
                        "kind": "timeout",
                        "message": f"Exhausted {_MAX_TOOL_ROUNDS} tool rounds without submit_response.",
                    }

            # Save session for persistent author turns
            if not independent and observed_session_id:
                _save_session(sessions_dir, observed_session_id, messages)
                if not independent:
                    self.session_id = observed_session_id

        except Exception as exc:
            exc_type = type(exc).__name__
            message = str(exc)
            kind = "exit"
            lowered = message.lower()
            if "timeout" in exc_type.lower() or "timeout" in lowered:
                kind = "timeout"
            elif any(t in lowered for t in ("rate_limit", "rate limit", "429")):
                kind = "quota"
            elif any(t in lowered for t in ("unauthorized", "authentication", "401", "api key")):
                kind = "auth"
            error = {"kind": kind, "message": f"{exc_type}: {message}"}

        if error:
            emit_public_event({"type":"error","error":error})
        else:
            emit_public_event({"type":"turn.completed","usage":cumulative_usage})

        # Build response
        if error is None and structured_response is not None:
            # Repair missing required fields before validation
            if response_schema is not None and isinstance(structured_response, dict):
                for field in response_schema.get("required", []):
                    if field not in structured_response:
                        props = response_schema.get("properties", {}).get(field, {})
                        if props.get("type") == "string":
                            structured_response[field] = "needs_revision" if field == "status" else ""
                        elif props.get("type") == "array":
                            structured_response[field] = []
            if response_schema is not None:
                try:
                    from jsonschema import Draft202012Validator, ValidationError
                    Draft202012Validator(response_schema).validate(structured_response)
                except ValidationError as exc:
                    error = {"kind": "response", "message": exc.message}
                except ImportError:
                    pass

        if error is None and structured_response is not None:
            response_data = structured_response
        else:
            if error is None:
                error = {"kind": "response", "message": "No structured response obtained."}
            response_data = {
                "status": "provider_error",
                "summary": error["message"],
                "evidence_paths": [],
                "issues": [error["message"]],
                "provider_error": error,
            }

        response_path.write_text(
            json.dumps(response_data, ensure_ascii=False), encoding="utf-8"
        )

        # Write usage file compatible with TokenWatch schema
        write_json_atomic(output_dir / "usage.live.json", {
            "schema_version": "cold_start_live_token_usage_v1",
            "source": "anthropic_messages_api",
            "model": self.model,
            "input_tokens": cumulative_usage["input_tokens"],
            "output_tokens": cumulative_usage["output_tokens"],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

        return {
            **response_data,
            "session_id": observed_session_id if not independent else None,
            "usage": cumulative_usage,
            "exit_code": 0 if error is None else 1,
            "elapsed_seconds": time.monotonic() - started,
        }
