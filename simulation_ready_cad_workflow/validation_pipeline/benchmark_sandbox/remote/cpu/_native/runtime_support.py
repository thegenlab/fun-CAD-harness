"""The existing CPU allocation's explicit loopback proxy route."""
import os
from urllib.parse import urlsplit


def parent_proxy_environment(local=False):
    values = {name: os.environ[name] for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY') if name in os.environ}
    if local:
        # An ordinary machine reaches the model endpoint directly, or through the proxy its environment names.
        return values
    if os.environ.get('CLUSTER_NET_ACTIVE') != '1' or not any(name in values for name in ('HTTP_PROXY', 'HTTPS_PROXY')):
        raise RuntimeError('The explicit existing cluster-net route is required')
    for name, value in values.items():
        if name == 'NO_PROXY':
            continue
        proxy = urlsplit(value)
        if (proxy.scheme != 'http' or proxy.hostname != '127.0.0.1' or not proxy.port
                or proxy.username is not None or proxy.password is not None):
            raise RuntimeError('Only the existing cluster-net HTTP loopback proxy is supported')
    return values
