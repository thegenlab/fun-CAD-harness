"""In-sandbox adapter between original Cursor CLI local mode and an Anthropic Messages gateway.

Cursor's local provider mode (cursor-agent-local --authless --base-url) has no
effort/thinking entry for Claude Fable, so it would send neither and cap output
at 4096 tokens. This adapter, started by the in-sandbox launcher on a loopback
port, makes each Messages request run the experiment's configuration:
adaptive thinking, output_config.effort, and an output-token floor. It also
repairs the doubled '/messages/messages' path Cursor builds from a '/messages'
base URL, and answers the model listing locally (the SRT policy admits only
Messages inference upstream).

Upstream goes through SRT's HTTP proxy with SRT's CA (SRT terminates TLS and
applies strict-ccpool-inference-only-v1, which independently refuses any other
model or effort). The key is SRT's masked placeholder; SRT injects the real
key only for the gateway host. The adapter never sees the real key.
"""
import base64
import http.client
import http.server
import json
import os
import socketserver
import ssl
import threading
import time
from urllib.parse import urlsplit

SAMPLING_FIELDS = ('temperature', 'top_k', 'top_p')  # incompatible with extended thinking
RETRY_STATUSES = {502, 503, 504, 520, 522, 524, 529}
RETRY_DELAYS = (2, 4, 8, 16, 30, 30)


def rewrite(body, config):
    """The request Cursor sent, set to the experiment's model configuration."""
    value = json.loads(body)
    if value.get('model') != config['model']:
        raise ValueError('Only the experiment model is served')
    value['thinking'] = {'type': 'adaptive'}
    value.setdefault('output_config', {})['effort'] = config['effort']
    value['max_tokens'] = max(int(value.get('max_tokens') or 0), config['min_max_tokens'])
    for name in SAMPLING_FIELDS:
        value.pop(name, None)
    # Session affinity: the gateway pins a conversation to one upstream account by the
    # session in metadata.user_id (Claude Code's JSON form). Without it each request may
    # land on another account (or an account pool that injects its own system text), so the
    # prompt cache is rebuilt from scratch; measured 4-5 misses per 13 turns without, 0/39 with.
    value['metadata'] = {'user_id': json.dumps({'device_id': config['device_id'], 'account_uuid': '',
                                                'session_id': config['session_id']})}
    return value


def models_document(config):
    return {'data': [{'id': config['model'], 'type': 'model', 'display_name': config['model'],
                      'api_types': ['anthropic_messages'],
                      'capabilities': {'context_length': config['context_length'],
                                       'max_output_tokens': config['max_output_tokens'],
                                       'supports_tool_use': True, 'supports_vision': True}}]}


def upstream_path(path):
    while '/messages/messages' in path:
        path = path.replace('/messages/messages', '/messages')
    return path


def _proxy():
    raw = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')
    if not raw:
        raise RuntimeError('SRT proxy environment is missing')
    parts = urlsplit(raw)
    headers = {}
    if parts.username is not None:
        token = base64.b64encode(('%s:%s' % (parts.username, parts.password or '')).encode()).decode()
        headers['Proxy-Authorization'] = 'Basic ' + token
    return parts.hostname, parts.port or 80, headers


def serve(config):
    """Start the adapter; returns (server, base_url)."""
    host = config['upstream_host']
    key = os.environ[config['key_env']]  # SRT's masked placeholder, never the real key
    proxy_host, proxy_port, proxy_headers = _proxy()
    context = ssl.create_default_context(cafile=os.environ.get('SSL_CERT_FILE'))
    log_lock = threading.Lock()

    def log(row):
        with log_lock, open(config['log'], 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(row) + '\n')

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def _reply(self, status, document):
            data = json.dumps(document).encode()
            self.send_response(status)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.split('?')[0].rstrip('/').endswith('/models'):
                return self._reply(200, models_document(config))
            self._reply(404, {'type': 'error', 'error': {'type': 'not_found_error', 'message': 'not served'}})

        def do_POST(self):
            started = time.time()
            row = {'t': round(started, 1), 'path': upstream_path(self.path.split('?')[0])}
            body = self.rfile.read(int(self.headers.get('content-length') or 0))
            if row['path'] == '/v1/messages':
                try:
                    value = rewrite(body, config)
                except (ValueError, TypeError) as error:
                    row.update(status=400, error=str(error)); log(row)
                    return self._reply(400, {'type': 'error', 'error': {'type': 'invalid_request_error',
                                                                        'message': str(error)}})
                row.update(model=value['model'], effort=value['output_config']['effort'],
                           thinking=value['thinking']['type'], max_tokens=value['max_tokens'],
                           messages=len(value.get('messages') or []))
                body = json.dumps(value).encode()
            headers = {name: value for name, value in self.headers.items()
                       if name.lower() not in ('host', 'content-length', 'authorization', 'x-api-key',
                                               'accept-encoding', 'connection', 'proxy-authorization')}
            headers.update({'host': host, 'x-api-key': key, 'content-length': str(len(body)),
                            'accept-encoding': 'identity'})
            # Transient gateway failures (relay.example.com 502 bursts) are retried here, before any byte reaches
            # Cursor, so the client's own small retry budget is not exhausted and the turn survives.
            retries = []
            for attempt, delay in enumerate((0,) + RETRY_DELAYS):
                if delay:
                    time.sleep(delay)
                connection = None
                try:
                    connection = http.client.HTTPSConnection(proxy_host, proxy_port, timeout=config['timeout_seconds'],
                                                             context=context)
                    connection.set_tunnel(host, 443, headers=proxy_headers)
                    connection.request('POST', row['path'], body=body, headers=headers)
                    response = connection.getresponse()
                except OSError as error:
                    if connection is not None:
                        connection.close()
                    retries.append('%s: %s' % (type(error).__name__, str(error)[:120]))
                    if attempt < len(RETRY_DELAYS):
                        continue
                    row.update(status=502, error=retries[-1], retries=retries); log(row)
                    return self._reply(502, {'type': 'error', 'error': {'type': 'api_error',
                                                                        'message': 'gateway unreachable: %s' % error}})
                if response.status in RETRY_STATUSES and attempt < len(RETRY_DELAYS):
                    retries.append('%d %s' % (response.status, response.read(300)[:120].decode('utf-8', 'replace')))
                    connection.close()
                    continue
                break
            if retries:
                row['retries'] = retries
            row['status'] = response.status
            self.send_response(response.status)
            for name, value in response.getheaders():
                if name.lower() not in ('transfer-encoding', 'connection', 'content-length', 'content-encoding'):
                    self.send_header(name, value)
            self.send_header('transfer-encoding', 'chunked')
            self.end_headers()
            head, tail = b'', b''
            try:
                while True:
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    if len(head) < 2000:
                        head += chunk[:2000 - len(head)]
                    tail = (tail + chunk)[-4000:]
                    self.wfile.write(b'%x\r\n%s\r\n' % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b'0\r\n\r\n')
                self.wfile.flush()
            except OSError as error:
                row['stream_error'] = '%s: %s' % (type(error).__name__, error)
            finally:
                connection.close()
            if response.status != 200:
                row['error'] = head.decode('utf-8', 'replace')[:1000]
            else:
                text = tail.decode('utf-8', 'replace')
                marker = text.rfind('"usage"')
                row['usage_tail'] = text[marker:marker + 400] if marker >= 0 else None
            row['seconds'] = round(time.time() - started, 1)
            log(row)

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = Server(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, 'http://127.0.0.1:%d/v1/messages' % server.server_address[1]
