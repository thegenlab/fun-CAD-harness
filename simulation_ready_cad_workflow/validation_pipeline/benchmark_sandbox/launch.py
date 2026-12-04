"""One explicit profile entry point for the maintained upstream backends."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from .policy import parse_policy, reject_credential_sources


_POLICY_FIELDS = {"schema_version", "mounts", "cwd", "env", "timeout_seconds"}
_PROFILE_FIELDS = _POLICY_FIELDS | {"backend", "runtime", "network", "credentials", "provider_auth"}
_RUNTIME_FIELDS = {
    "srt": {"node_executable", "srt_entrypoint", "tini_executable", "controller_path"},
    "nsjail": {"nsjail_executable", "tini_executable", "proxy_runtime"},
}


def load_profile(path):
    """Load trusted configuration; credential values are never profile fields."""
    path = Path(path).expanduser().resolve(strict=True)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - _PROFILE_FIELDS:
        raise ValueError("Profile must be an object containing only documented fields")
    backend = data.get("backend")
    if not isinstance(backend, str) or backend not in _RUNTIME_FIELDS:
        raise ValueError("Select backend srt or nsjail explicitly")
    runtime = data.get("runtime")
    if not isinstance(runtime, dict) or set(runtime) - _RUNTIME_FIELDS[backend]:
        raise ValueError("Profile runtime fields do not match the selected backend")
    required = _RUNTIME_FIELDS[backend] - {"controller_path", "proxy_runtime"}
    if required - set(runtime):
        raise ValueError("Profile is missing explicit upstream executable paths")
    resolved_runtime = {}
    for key, value in runtime.items():
        if key == "proxy_runtime":
            names = {"node_executable", "srt_entrypoint", "proxy_bridge_script", "socat_executable"}
            if not isinstance(value, dict) or set(value) != names:
                raise ValueError("proxy_runtime requires the complete explicit broker runtime")
            proxy = {}
            for name, raw in value.items():
                if not isinstance(raw, str) or not raw or "\0" in raw:
                    raise ValueError("Proxy runtime paths must be nonempty strings")
                target = Path(raw).expanduser()
                proxy[name] = str((target if target.is_absolute() else path.parent / target).resolve(strict=True))
            resolved_runtime[key] = proxy
            continue
        if key == "controller_path":
            if not isinstance(value, list) or not value:
                raise ValueError("controller_path must be a nonempty list of trusted directories")
            values = value
        else:
            values = [value]
        resolved = []
        for item in values:
            if not isinstance(item, str) or not item or "\0" in item:
                raise ValueError("Runtime paths must be nonempty strings")
            target = Path(item).expanduser()
            if not target.is_absolute():
                target = path.parent / target
            resolved.append(str(target.resolve(strict=True)))
        resolved_runtime[key] = resolved if key == "controller_path" else resolved[0]
    reserved = (("/proc", "/dev", "/sys") if backend == "srt"
                else ("/proc", "/dev", "/sys", "/tmp", "/run", "/home/agent", "/__sandbox"))
    policy = parse_policy({key: value for key, value in data.items() if key in _POLICY_FIELDS},
                          path.parent, reserved_targets=reserved)
    if any(name.startswith("__CADHARNESS_") for name in policy.env):
        raise ValueError("Profile environment cannot supply trusted bootstrap fields")
    for mount in policy.mounts:
        if mount.access == "write":
            try:
                path.relative_to(mount.source)
            except ValueError:
                continue
            raise ValueError("The profile must remain outside every writable source")
    network = data.get("network", {})
    if not isinstance(network, dict) or set(network) - {"allowed_domains", "inherit_parent_proxy"}:
        raise ValueError("network accepts allowed_domains and explicit inherit_parent_proxy")
    if type(network.get("inherit_parent_proxy", False)) is not bool:
        raise ValueError("inherit_parent_proxy must be a boolean")
    domains = network.get("allowed_domains", [])
    if not isinstance(domains, list) or any(not isinstance(value, str) or not value for value in domains):
        raise ValueError("allowed_domains must be a list of domain strings")
    credentials = data.get("credentials", {})
    if not isinstance(credentials, dict) or set(credentials) - {"envVars", "files"}:
        raise ValueError("credentials accepts upstream envVars and files rules only")
    provider_auth = data.get("provider_auth")
    if policy.timeout_seconds is None and (domains or credentials or provider_auth is not None
                                           or network.get("inherit_parent_proxy", False)
                                           or "proxy_runtime" in resolved_runtime):
        raise ValueError("timeout_seconds null is supported only for offline commands without credentials or proxies")
    if provider_auth is not None:
        if (not isinstance(provider_auth, dict) or set(provider_auth) != {"kind", "source_file"}
                or provider_auth["kind"] != "codex_chatgpt" or credentials):
            raise ValueError("provider_auth selects codex_chatgpt with an explicit source_file and cannot mix credential rules")
        raw_source = provider_auth["source_file"]
        if not isinstance(raw_source, str) or not raw_source or "\0" in raw_source:
            raise ValueError("provider_auth source_file must be a nonempty path string")
        source = Path(raw_source).expanduser()
        source = (source if source.is_absolute() else path.parent / source).resolve(strict=True)
        provider_auth = {"kind": "codex_chatgpt", "source_file": source}
        reject_credential_sources(policy, [source], allow_unreadable_readonly=backend == "srt")
    if backend == "nsjail" and (domains or credentials or provider_auth) and "proxy_runtime" not in resolved_runtime:
        raise ValueError("Online NsJail requires the explicitly configured trusted proxy runtime")
    return {"path": path, "backend": backend, "policy": policy, "runtime": resolved_runtime,
            "allowed_domains": domains, "credentials": credentials, "provider_auth": provider_auth,
            "inherit_parent_proxy": network.get("inherit_parent_proxy", False)}


def launch_profile(profile_path, command, output_dir, *, input_data=None, cancel_event=None,
                   input_release_event=None):
    """Launch the complete specified process tree without a host fallback."""
    profile = load_profile(profile_path)
    parent_proxy = {}
    if profile["inherit_parent_proxy"]:
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
            value = os.environ.get(name) or os.environ.get(name.lower())
            if value:
                parent_proxy[name] = value
        if not (parent_proxy.get("HTTP_PROXY") or parent_proxy.get("HTTPS_PROXY")):
            raise ValueError("The selected trusted parent proxy is not present in the launcher environment")
    rules = profile["credentials"]
    values = None
    if profile["provider_auth"] is not None:
        from .provider_auth import BOOTSTRAP_KEY, prepare_codex_chatgpt_auth
        prepared = prepare_codex_chatgpt_auth(profile["provider_auth"]["source_file"],
                                            profile["allowed_domains"], profile["policy"].timeout_seconds)
        rules, values = prepared.credential_rules, prepared.credential_environment
        environment = dict(profile["policy"].env)
        environment[BOOTSTRAP_KEY] = json.dumps(prepared.bootstrap_descriptor)
        profile["policy"] = replace(profile["policy"], env=MappingProxyType(environment))
    else:
        entries = rules.get("envVars", [])
        if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
            raise ValueError("Credential envVars must be rule objects")
        names = [entry.get("name") for entry in entries]
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("Credential rules must declare environment variable names")
        values = {name: os.environ[name] for name in names if name in os.environ}
    if profile["backend"] == "srt":
        from .srt import run_srt
        return run_srt(profile["policy"], command, output_dir, input_data=input_data,
                       cancel_event=cancel_event, input_release_event=input_release_event,
                       allowed_domains=profile["allowed_domains"], credential_rules=rules,
                       parent_proxy_environment=parent_proxy,
                       credential_environment=values, **profile["runtime"])
    from .nsjail import run_nsjail
    return run_nsjail(profile["policy"], command, output_dir, input_data=input_data,
                      cancel_event=cancel_event, input_release_event=input_release_event,
                      allowed_domains=profile["allowed_domains"], credential_rules=rules,
                      credential_environment=values,
                      parent_proxy_environment=parent_proxy,
                      **profile["runtime"])
