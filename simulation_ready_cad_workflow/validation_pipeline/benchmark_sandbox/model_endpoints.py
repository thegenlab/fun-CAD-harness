"""Model endpoints the owner of an installation names, declared to the proxy so that it inspects them.

The proxy has a fixed rule for each model service the Harness has a login adapter for. An endpoint named
with `bench setup --api-base`, or by an agent adapter's `model_api`, has none. It is declared with the
interface it speaks, and the proxy then lets through only inference in that interface: no other path of the
host, no provider-executed tool, no remote or account media (`upstream_srt/deepseek-inference-policy.mjs`,
`declaredEndpointDecision`). A host that has a fixed rule keeps it.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlsplit

KINDS = ("anthropic_messages", "openai_responses", "openai_chat")
VARIABLE = "FUNCAD_MODEL_ENDPOINTS"


def parse_base_url(address):
    """The (host, port or None, path without its last slash) of an exact HTTPS base URL."""
    if not isinstance(address, str) or not address or len(address) > 2048 or any(ord(c) <= 32 for c in address):
        raise ValueError("API base_url must be an explicit HTTPS URL without whitespace")
    try:
        parsed = urlsplit(address)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid API base_url") from None
    if (parsed.scheme != "https" or not hostname or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or "*" in hostname or ":" in hostname):
        raise ValueError("API base_url requires an exact HTTPS DNS/IPv4 host, with no credentials, query or fragment")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Invalid API endpoint port")
    return hostname.encode("idna").decode("ascii").lower(), port, parsed.path.rstrip("/")


def declare(kind, base_url):
    """One declaration: the interface `kind` is spoken under `base_url`."""
    if kind not in KINDS:
        raise ValueError("A model endpoint speaks one of: " + ", ".join(KINDS))
    host, port, prefix = parse_base_url(base_url)
    if not re.fullmatch(r"[0-9a-z.-]+", host) or not re.fullmatch(r"(/[A-Za-z0-9._~-]+)*", prefix):
        raise ValueError("A model endpoint needs a plain host name and a plain path: " + str(base_url))
    return {"kind": kind, "host": host, "port": "" if port in (None, 443) else str(port), "prefix": prefix}


def declared(endpoints, allowed_domains):
    """Check declarations made with `declare`: each names a host the turn may reach, and a host has one."""
    rows = list(endpoints or ())
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"kind", "host", "port", "prefix"}
                or row != declare(row["kind"], "https://" + str(row["host"]) + (":" + row["port"] if row["port"] else "")
                                  + str(row["prefix"]))):
            raise ValueError("model_endpoints takes declarations made with model_endpoints.declare")
        if row["host"] not in allowed_domains:
            raise ValueError("A declared model endpoint must be one of the turn's allowed domains")
    if len({row["host"] for row in rows}) != len(rows):
        raise ValueError("A host can be declared as one model endpoint only")
    return rows


def environment(rows):
    """What the proxy process reads the declarations from."""
    return {VARIABLE: json.dumps(rows)} if rows else {}
