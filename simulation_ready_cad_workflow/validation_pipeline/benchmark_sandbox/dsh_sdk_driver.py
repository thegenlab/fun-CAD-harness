"""Trusted stdio driver for the unmodified official DSH SDK profile.

Executed inside SRT. It forwards original notifications, never implements the
model loop, and persists only this sandbox's native DSH state.
"""
import base64
import json
import mimetypes
import os
import select
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
from urllib.parse import urlsplit, urlunsplit


def emit(value, fd=None):
    # SRT's Node launcher can leave inherited stdout nonblocking. A native
    # tool-result frame can exceed pipe capacity; retain its exact JSON framing.
    fd = sys.stdout.fileno() if fd is None else fd
    payload = (json.dumps(value, ensure_ascii=False) + '\n').encode('utf-8')
    offset = 0
    while offset < len(payload):
        try:
            offset += os.write(fd, payload[offset:])
        except BlockingIOError:
            select.select([], [fd], [])


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    home = Path(os.environ['HOME']) / '.dsh'
    home.mkdir()
    seed = config.get('session_seed')
    if seed:
        for name in ('sessions', 'storages', 'attachments'):
            source = Path(seed) / 'dsh' / name
            if source.is_dir():
                shutil.copytree(source, home / name)
    environment = dict(os.environ, DSH_HOME=str(home), DSH_PERMISSION_MODE='danger-full-access',
                       DSH_TELEMETRY_MODE='DISABLED', DSH_MAX_TOKENS_AS_SUCCESS='false',
                       DSH_PRIMARY_RUNTIME='')
    for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        if name in environment:
            proxy = urlsplit(environment[name])
            if proxy.hostname == 'localhost':
                environment[name] = urlunsplit(proxy._replace(netloc=proxy.netloc.replace('localhost', '127.0.0.1')))
    sid = config.get('session_id') or str(uuid.uuid4())
    emit({'type': 'dsh.session', 'session_id': sid})
    process = subprocess.Popen([config['node'], config['dsh'], '--profile', 'sdk',
                                '--patch', config['profile_patch']],
                               cwd=config['cwd'], env=environment, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1)
    sequence = 0

    def request(method, params=None):
        nonlocal sequence
        sequence += 1
        process.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': sequence,
                                       'method': method, 'params': params}) + '\n')
        process.stdin.flush()
        for line in process.stdout:
            message = json.loads(line)
            if 'method' in message:
                emit(message)
            elif message.get('id') == sequence:
                if 'error' in message:
                    raise RuntimeError(json.dumps(message['error']))
                return message.get('result')
        raise RuntimeError('DSH SDK closed stdout before answering ' + method)

    try:
        request('initialize', {'cwd': config['cwd'], 'provider': 'deepseek-official',
                              'model': config['model'], 'reasoningEffort': config['reasoning_effort']})
        if config.get('session_id'):
            request('session/resume', {'sessionId': sid})
            request('session/working-directory/set', {'sessionId': sid, 'path': config['cwd']})
        content = [{'type': 'text', 'text': Path(config['prompt']).read_text()}]
        for image in config.get('images', []):
            content.append({'type': 'image', 'data': base64.b64encode(Path(image).read_bytes()).decode(),
                            'mimeType': mimetypes.guess_type(image)[0]})
        request('session/prompt', {'sessionId': sid, 'contentBlocks': content})
        request('session/wait', {'sessionId': sid})
        request('shutdown')
        process.stdin.close()
        process.wait(timeout=15)
        return process.returncode
    except Exception as error:
        emit({'type': 'dsh.error', 'error': {'kind': 'provider', 'code': 'DSH_SDK_ERROR',
                                          'message': str(error)}})
        return 1
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == '__main__':
    raise SystemExit(main())
