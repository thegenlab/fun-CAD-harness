"""Preserve the runtime proxy endpoint while avoiding localhost lookup."""
from urllib.parse import urlsplit


def normalize_runtime_proxies(environment):
    result = dict(environment)
    for key, value in environment.items():
        if key.lower() not in {'http_proxy', 'https_proxy', 'all_proxy'}:
            continue
        try:
            parsed = urlsplit(value)
        except ValueError:
            continue
        if parsed.hostname != 'localhost' or not parsed.netloc:
            continue
        authority = value.find('://') + 3
        if authority < 3 or value[authority:authority + len(parsed.netloc)] != parsed.netloc:
            continue
        userinfo_length = parsed.netloc.rfind('@') + 1
        host_start = authority + userinfo_length
        # Keep original credentials, port, scheme spelling, path and query.
        result[key] = value[:host_start] + '127.0.0.1' + value[host_start + len('localhost'):]
    return result
