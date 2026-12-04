"""Attach trusted API settings without changing accepted original sources."""
import shlex

from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_api_provider import (
    api_provider_domains, api_provider_overrides,
)


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Accepted API attachment point changed')
    return source.replace(before, after, 1)


def guest_with_api(guest, settings):
    provider = settings['model_api']
    if provider is None:
        return guest
    arguments = ''.join('    -c ' + shlex.quote(value) + ' \\\n' for value in api_provider_overrides(provider))
    guest = replace_once(guest, '    --disable apps --disable plugins --disable multi_agent --disable multi_agent_v2 \\\n',
        arguments + '    --disable apps --disable plugins --disable multi_agent --disable multi_agent_v2 \\\n')
    guest = replace_once(guest, 'https://api.openai.com/v1/models 2>/tmp/allowed.error',
        shlex.quote(provider['base_url']) + ' 2>/tmp/allowed.error')
    denied = 'benchmark-denied.invalid'
    if api_provider_domains(provider) == [denied]:
        denied = 'benchmark-other-denied.invalid'
    guest = replace_once(guest, 'https://example.com/ 2>/tmp/denied.error',
        'https://' + denied + '/ 2>/tmp/denied.error')
    guest = replace_once(guest, 'if [ "$allowed" = 401 ] && [ "$allowed_rc" = 0 ]',
        'allowed_tls=false\ncase "$allowed" in [1-5][0-9][0-9]) allowed_tls=true ;; esac\n'
        'if [ "$allowed_tls" = true ] && [ "$allowed_rc" = 0 ]')
    guest = replace_once(guest, '[ -s /net/proxy-url ] && [ -s /certs/ca.crt ] || setup_failed 109',
        '[ -s /net/proxy-url ] && [ -s /certs/ca.crt ] || setup_failed 109\n'
        '/bin/busybox mount --bind /certs /certs || setup_failed 134\n'
        '/bin/busybox mount -o remount,bind,ro /certs || setup_failed 135')
    return guest


def remote_with_api(remote, settings):
    if settings['model_api'] is None:
        return remote
    remote = replace_once(remote, "if not 0<len(original)<=524288:raise RuntimeError('Invalid original login length')",
        'api_auth_validation_started=True\n'
        'api_auth_validation=PAIR_VALIDATE_API_ACCOUNT(original,PAIR_API_SETTINGS)\n'
        'api_auth_validation_completed=True')
    remote = replace_once(remote,
        "allowed_domains=['api.openai.com','chatgpt.com','auth.openai.com','ab.chatgpt.com']",
        'allowed_domains=' + repr(api_provider_domains(settings['model_api'])))
    if settings['ssl_cert_file'] is not None:
        remote = replace_once(remote, "'/certs/ca.crt':qemu/'etc/ssl/certs/ca-certificates.crt'",
            "'/certs/ca.crt':Path(PAIR_RUNTIME_PROFILE['ssl_cert_file'])")
    begin = remote.index('def credential_strings(value):\n')
    end = remote.index('secret_free=', begin)
    remote = remote[:begin] + ("def credential_strings(value):\n"
        " # API-only shape was validated before the adapter; include even short supplied keys.\n"
        " if isinstance(value,dict) and isinstance(value.get('OPENAI_API_KEY'),str):yield value['OPENAI_API_KEY']\n") + remote[end:]
    remote = replace_once(remote, "'schema_version':1,'case':case,'outer_status'",
        "'schema_version':1,'case':case,'model_api':PAIR_API_SETTINGS['model_api'],"
        "'api_auth_validation':api_auth_validation,'outer_status'")
    return remote
