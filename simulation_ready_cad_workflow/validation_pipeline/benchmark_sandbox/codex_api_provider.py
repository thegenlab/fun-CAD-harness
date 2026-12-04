"""Explicit Responses provider settings and original API-key file validation.

Only the trusted runtime profile selects this route. Account tokens are never
converted or accepted as credentials for a custom provider.
"""
from __future__ import annotations

import json
from urllib.parse import urlsplit, urlunsplit


PROVIDER_ID = "benchmark_api"


def normalize_api_provider(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {"kind", "base_url"}:
        raise ValueError("model_api requires only kind and base_url in the trusted runtime profile")
    if value["kind"] != "openai_responses":
        raise ValueError("Only the original Codex Responses provider interface is supported")
    from .model_endpoints import parse_base_url
    hostname, port, path = parse_base_url(value["base_url"])
    authority = hostname + (":" + str(port) if port is not None else "")
    normalized = urlunsplit(("https", authority, path, "", ""))
    return {"kind": "openai_responses", "base_url": normalized}


def api_provider_domains(provider):
    normalized = normalize_api_provider(provider)
    if normalized is None:
        return ["chatgpt.com", "api.openai.com", "auth.openai.com"]
    return [urlsplit(normalized["base_url"]).hostname]


def api_client_environment(environment, provider):
    """Keep a selected API on the existing filtered proxy, including loopback APIs."""
    result = dict(environment)
    if normalize_api_provider(provider) is not None:
        result["NO_PROXY"] = ""
        result["no_proxy"] = ""
    return result


def api_provider_overrides(provider):
    normalized = normalize_api_provider(provider)
    if normalized is None:
        return []
    table = "{" + ",".join((
        'name="Selected Responses service"',
        "base_url=" + json.dumps(normalized["base_url"]),
        'wire_api="responses"',
        "requires_openai_auth=true",
    )) + "}"
    return ["model_provider=" + json.dumps(PROVIDER_ID), 'forced_login_method="api"',
            'cli_auth_credentials_store="file"', "model_providers." + PROVIDER_ID + "=" + table]


def validate_original_api_key_file(raw):
    """Accept the observed pinned CLI file shape, without returning its key."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 256 * 1024:
        raise ValueError("The original API-key file has an unsupported size")
    try:
        value = json.loads(raw)
    except (UnicodeError, ValueError):
        raise ValueError("The original API-key file is not valid JSON") from None
    if (not isinstance(value, dict) or set(value) != {"auth_mode", "OPENAI_API_KEY"}
            or value.get("auth_mode") != "apikey"):
        raise ValueError("Custom API routing requires an API-only original login file; ChatGPT credentials are rejected")
    key = value["OPENAI_API_KEY"]
    if not isinstance(key, str) or not key or len(key) > 65536 or any(ord(c) <= 32 for c in key):
        raise ValueError("The original API-key value is invalid")
    return {"auth_mode": "apikey", "original_file_shape_verified": True,
            "chatgpt_tokens_present": False, "credential_value_returned": False}
