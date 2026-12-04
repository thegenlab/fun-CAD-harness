"""Compile public tasks and explicit trusted local runtime settings without execution."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from ..agent_spec import AgentSpec
from ..codex_api_provider import normalize_api_provider
from ..policy import _keys, _overlap, _posix_path, _within

DGRAM_SHA256 = '9360f130079358efc93086308a221ceb47a0346710fe605f416335041943f36e'
SUPPORTED_DISTRIBUTION = 'CADHarness-Isolation'
RUNTIME_FIELDS = {'schema_version', 'backend', 'distribution', 'staging_root', 'run_user',
    'python_executable', 'node_executable', 'tini_executable', 'srt_entrypoint', 'srt_wrapper_sha256',
    'runtime_read_paths', 'ssl_cert_file', 'normal_account_source', 'codex_executable', 'codex_default_model',
    'cursor_public_root', 'cursor_candidate_root', 'model_api'}
PUBLIC_ENV_DENY = frozenset({
    'HOME', 'PATH', 'SHELL', 'TMPDIR', 'TMP', 'TEMP', 'CLAUDE_CODE_TMPDIR',
    'XDG_CONFIG_HOME', 'XDG_CACHE_HOME', 'XDG_DATA_HOME', 'XDG_STATE_HOME',
    'CODEX_HOME', 'CURSOR_CONFIG_DIR', 'CURSOR_DATA_DIR', 'CURSOR_SANDBOX_POLICY_DIR',
    'OPENAI_API_KEY', 'CURSOR_API_KEY', 'ANTHROPIC_API_KEY', 'OPENAI_BASE_URL',
    'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'NODE_OPTIONS', 'NODE_PATH',
    'NODE_COMPILE_CACHE', 'NODE_USE_ENV_PROXY', 'NODE_EXTRA_CA_CERTS', 'NODE_TLS_REJECT_UNAUTHORIZED',
    'LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONHOME', 'PYTHONPATH', 'BASH_ENV', 'ENV',
    'SSL_CERT_FILE', 'SSL_CERT_DIR', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE',
})


def validate_public_environment(environment):
    reserved = sorted(name for name in environment if name.upper() in PUBLIC_ENV_DENY
                      or name.startswith('__CADHARNESS_'))
    if reserved:
        raise ValueError('Task environment contains runtime/account control names: ' + ', '.join(reserved))


def load_runtime_profile(path, client=None):
    source = Path(path).expanduser().resolve(strict=True)
    value = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Runtime profile must be an object')
    _keys(value, RUNTIME_FIELDS, {'schema_version', 'backend'}, 'agent runtime')
    if type(value['schema_version']) is not int or value['schema_version'] != 1:
        raise ValueError('Agent runtime schema_version must be 1')
    if value['backend'] != 'local_wsl':
        raise ValueError('Full-agent backend unavailable: only the reviewed local_wsl composition is registered')
    provider = normalize_api_provider(value.get('model_api'))
    if provider is not None:
        if client == 'cursor':
            raise ValueError('A custom Responses provider is supported only by original Codex, not Cursor')
        value['model_api'] = provider
    required = {'distribution', 'staging_root', 'run_user', 'python_executable', 'node_executable',
        'tini_executable', 'srt_entrypoint', 'srt_wrapper_sha256', 'runtime_read_paths', 'normal_account_source'}
    if client == 'codex':
        required |= {'codex_executable', 'codex_default_model', 'ssl_cert_file'}
    elif client == 'cursor':
        required |= {'cursor_public_root', 'cursor_candidate_root'}
    missing = sorted(required - set(value))
    if missing:
        raise ValueError('Missing explicit runtime settings: ' + ', '.join(missing))
    if value['distribution'] != SUPPORTED_DISTRIBUTION or value['run_user'] != 'harness':
        raise ValueError('This local composition requires CADHarness-Isolation and its existing harness user')
    if client == 'cursor' and any(value[key] != expected for key, expected in {
            'python_executable': '/usr/bin/python3', 'node_executable': '/usr/bin/node',
            'tini_executable': '/sbin/tini-static'}.items()):
        raise ValueError('The reviewed Cursor ABI view requires its declared /usr/bin Python/Node and /sbin/tini-static paths')
    if value['srt_wrapper_sha256'] != DGRAM_SHA256:
        raise ValueError('Only the independently reviewed private SRT datagram candidate is supported')
    for key in ('staging_root', 'python_executable', 'node_executable', 'tini_executable', 'srt_entrypoint',
                'codex_executable', 'ssl_cert_file', 'cursor_public_root', 'cursor_candidate_root'):
        if value.get(key) is not None:
            _posix_path(value[key], key)
    root = PurePosixPath(value['staging_root'])
    prefix = PurePosixPath('/cadharness-benchmark-sandbox')
    if root == prefix or not _within(root, prefix):
        raise ValueError('staging_root must be a fresh child under the existing benchmark runtime root')
    for key in ('python_executable', 'node_executable', 'tini_executable', 'srt_entrypoint',
                'codex_executable', 'ssl_cert_file', 'cursor_public_root', 'cursor_candidate_root'):
        if value.get(key) is not None and _overlap(PurePosixPath(value[key]), root):
            raise ValueError('Trusted runtime path cannot overlap task staging_root: ' + key)
    reads = value['runtime_read_paths']
    if not isinstance(reads, list) or not reads:
        raise ValueError('runtime_read_paths must explicitly name readonly installed runtime directories')
    for item in reads:
        _posix_path(item, 'runtime_read_path')
        if _overlap(PurePosixPath(item), root):
            raise ValueError('Installed runtime grants cannot overlap the new task staging root')
    auth = value['normal_account_source']
    if not isinstance(auth, str) or not auth or '\0' in auth:
        raise ValueError('normal_account_source must be one explicit trusted account path')
    auth = Path(auth).expanduser()
    value['normal_account_source'] = str((auth if auth.is_absolute() else source.parent / auth).resolve())
    if client == 'codex' and (not isinstance(value['codex_default_model'], str) or not value['codex_default_model'] or value['codex_default_model'].startswith('-')):
        raise ValueError('Codex runtime needs an explicit supported default model identifier')
    value['profile_source'] = str(source)
    if client == 'cursor' and value['srt_entrypoint'] != value['cursor_candidate_root'] + '/node_modules/@anthropic-ai/sandbox-runtime/dist/cli.js':
        raise ValueError('Cursor ABI view and SRT entrypoint must select the same private runtime')
    return value


def compile_job(spec: AgentSpec, runtime, output, *, preflight_only=False, harness_control=None, cancel_event=None):
    if spec.policy.timeout_seconds is None:
        from ..execution import validate_harness_control
        validate_harness_control(harness_control, cancel_event)
    validate_public_environment(spec.policy.env)
    account = Path(runtime['normal_account_source'])
    if spec.source == account or spec.prompt_file == account:
        raise ValueError('Task configuration and prompt must not be the configured normal account file')
    root = PurePosixPath(runtime['staging_root'])
    control = root / '__controller'
    mounts = []
    for mount in spec.policy.mounts:
        target = PurePosixPath(mount.target)
        if target == root or not _within(target, root):
            raise ValueError('Every requested Linux target must remain unchanged inside the fresh staging_root')
        if _overlap(target, control):
            raise ValueError('Task grants overlap reserved immutable/private controller paths')
        if any(_overlap(mount.source, Path(item)) for item in (runtime['normal_account_source'], runtime['profile_source'])):
            raise ValueError('Task sources must exclude the trusted account source and runtime profile')
        mounts.append({'source': mount.target, 'target': mount.target, 'access': mount.access})
    model = spec.model if spec.model is not None else runtime.get('codex_default_model') if spec.client == 'codex' else None
    if model is not None and model.startswith('-'):
        raise ValueError('model must be a supported identifier, not a client option')
    work = PurePosixPath(spec.policy.cwd)
    owner = next(m for m in spec.policy.mounts if m.access == 'write' and _within(work, PurePosixPath(m.target)))
    local_cwd = owner.source.joinpath(*work.relative_to(PurePosixPath(owner.target)).parts)
    if not local_cwd.is_dir():
        raise ValueError('Declared cwd must exist in its source folder before staging')
    for name in ('.cursor', '.claude', '.git', '.mcp.json'):
        if (local_cwd / name).exists():
            raise ValueError('Fresh agent cwd must not already contain managed client controls: ' + name)
    public = str(control / 'policy' / spec.client)
    runtime_guest = {k: v for k, v in runtime.items() if k not in ('normal_account_source', 'profile_source')}
    timeout = spec.policy.timeout_seconds
    config = {'pair_root': str(root), 'controller_parent': str(control), 'controller_root': str(control / 'evidence' / spec.client),
        'trusted_public': public, 'public_code': str(control / 'public-code'), 'work': str(work),
        'input': str(control / 'public-input'), 'reference': str(control / 'public-input'), 'reference_control': 'public.txt',
        'srt_output': str(control / 'srt'), 'private_auth_root': str(control / 'private-auth'),
        'client_state': str(control / 'client-state'), 'etc_root': str(control / 'private-etc'),
        'controls': str(control / 'controls'), 'prompt_file': str(control / 'public-input/PROMPT.md'),
        'runtime_read_paths': list(runtime['runtime_read_paths']) + [public, str(control / 'public-input')],
        'srt_entrypoint': runtime['srt_entrypoint'], 'ssl_cert_file': runtime.get('ssl_cert_file'),
        'task_policy': {'schema_version': 1, 'mounts': mounts, 'cwd': str(work), 'env': dict(spec.policy.env), 'timeout_seconds': timeout},
        'model': model, 'model_api': runtime.get('model_api'),
        'reasoning_effort': spec.reasoning_effort or 'low', 'authoring_timeout_seconds': timeout,
        'startup_timeout_seconds': 120, 'outer_timeout_seconds': None if timeout is None else timeout + 210,
        'controller_timeout_seconds': None if timeout is None else timeout + 330,
        'timer_owner': 'harness' if timeout is None else 'sandbox_smoke',
        'validation_only': False, 'runtime': runtime_guest,
        'case_file': public + '/case.json', 'preflight_launcher': public + '/codex_preflight.py',
        'inner_launcher': public + '/codex_inner.py', 'ordinary_command': public + '/codex_validation_command.py',
        'export_roots': [{'path': mount.target, 'name': 'mount-' + str(i)} for i, mount in enumerate(spec.policy.mounts) if mount.access == 'write']}
    config['cursor_native_policies'] = {
        'preflight': cursor_native_policy(config, config['controller_root'] + '/preflight-srt/private-home'),
        'run': cursor_native_policy(config, config['srt_output'] + '/private-home')}
    return {'backend': spec.client, 'run_root': str(output), 'config': config, 'runtime_profile': runtime,
            'preflight_only': bool(preflight_only), 'staging_mounts': [
                {'source': str(m.source), 'target': m.target, 'access': m.access} for m in spec.policy.mounts],
            'prompt_file': str(spec.prompt_file)}


def cursor_native_policy(config, home):
    """Stock 2026.09.18 field names, from its original public policy parser."""
    mounts = config['task_policy']['mounts']
    return {'type': 'workspace_readwrite', 'readBoundary': 'workspace',
        'additionalReadPaths': [m['target'] for m in mounts] + [config['input'], config['trusted_public'], *config['runtime_read_paths']],
        'additionalReadwritePaths': [m['target'] for m in mounts if m['access'] == 'write'],
        'additionalReadonlyPaths': [m['target'] for m in mounts if m['access'] == 'read'] + [config['input'], config['client_state'], home],
        'networkPolicy': {'default': 'deny'}}
