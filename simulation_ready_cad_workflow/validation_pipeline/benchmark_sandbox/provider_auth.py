"""Prepare explicit provider credentials in trusted controller memory only."""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time


TOKEN_ENV = {
    "id_token": "BENCHMARK_CODEX_ID_TOKEN",
    "access_token": "BENCHMARK_CODEX_ACCESS_TOKEN",
    "refresh_token": "BENCHMARK_CODEX_REFRESH_TOKEN",
}
BOOTSTRAP_KEY = "__CADHARNESS_CODEX_AUTH_TEMPLATE"


@dataclass(frozen=True, repr=False)
class PreparedCodexChatGPTAuth:
    credential_rules: dict
    credential_environment: dict
    bootstrap_descriptor: dict

    def __repr__(self):
        return "PreparedCodexChatGPTAuth(<private controller values>)"


def _jwt_payload(token, field):
    try:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError()
        header = json.loads(base64.urlsafe_b64decode(parts[0] + "=" * (-len(parts[0]) % 4)))
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
        if not isinstance(header, dict) or not header.get("alg") or not isinstance(payload, dict):
            raise ValueError()
        if not isinstance(payload.get("sub"), str) or not payload["sub"]:
            raise ValueError()
        return payload
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("Codex " + field + " does not have the required JWT structure") from None


def prepare_codex_chatgpt_auth(path, allowed_domains, min_valid_seconds=0):
    """Split JWT and opaque tokens so no mixed-format credential stays raw.

    The identity token is cached client metadata and may already be expired;
    only the actual access token must outlive the requested execution bound.
    No token refresh, login change or source-file write is performed.
    """
    if (not isinstance(allowed_domains, (list, tuple)) or "chatgpt.com" not in allowed_domains
            or any(not isinstance(host, str) or not re.fullmatch(r"[a-z0-9.-]+", host)
                   or host.startswith(".") for host in allowed_domains)):
        raise ValueError("ChatGPT credentials require an explicit exact chatgpt.com allowlist entry")
    if isinstance(min_valid_seconds, bool) or not isinstance(min_valid_seconds, (int, float)):
        raise ValueError("min_valid_seconds must be a nonnegative finite duration")
    if not math.isfinite(min_valid_seconds) or min_valid_seconds < 0:
        raise ValueError("min_valid_seconds must be a nonnegative finite duration")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("auth_mode") != "chatgpt" or not isinstance(data.get("tokens"), dict):
        raise ValueError("The selected file must contain Codex ChatGPT authentication")
    tokens = data["tokens"]
    for field in TOKEN_ENV:
        if not isinstance(tokens.get(field), str) or not tokens[field] or "\0" in tokens[field]:
            raise ValueError("Codex credential field is missing or malformed: " + field)
    _jwt_payload(tokens["id_token"], "id_token")
    access = _jwt_payload(tokens["access_token"], "access_token")
    expiry = access.get("exp")
    if (isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or not math.isfinite(expiry)
            or expiry <= time.time() + min_valid_seconds):
        raise ValueError("The access token cannot cover this run; refresh authentication outside the sandbox")
    account = tokens.get("account_id")
    refreshed = data.get("last_refresh")
    if account is not None and not isinstance(account, str):
        raise ValueError("Codex account_id must be a string or null")
    if refreshed is not None and not isinstance(refreshed, str):
        raise ValueError("Codex last_refresh must be a string or null")
    rules = []
    for field, name in TOKEN_ENV.items():
        # Only the access token is an API authentication credential. Identity
        # metadata and refresh tokens must never be substituted on API egress.
        rule = {"name": name, "mode": "mask", "injectHosts": ["chatgpt.com"] if field == "access_token" else []}
        if field != "refresh_token":
            rule.update(decode="jwt", maskClaims=["sub"], onExtractNoMatch="error")
        rules.append(rule)
    return PreparedCodexChatGPTAuth(
        {"envVars": rules}, {name: tokens[field] for field, name in TOKEN_ENV.items()},
        {"auth_mode": "chatgpt", "account_id": account, "last_refresh": refreshed,
         "token_env": dict(TOKEN_ENV)},
    )
