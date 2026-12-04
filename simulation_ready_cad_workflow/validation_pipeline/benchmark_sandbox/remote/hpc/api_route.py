"""Trusted public configuration for the original Codex Responses route."""
from pathlib import Path, PurePosixPath
import re
import ssl

from ...codex_api_provider import normalize_api_provider, validate_original_api_key_file


def route_settings(descriptor, client):
    provider = normalize_api_provider(descriptor.get('model_api'))
    certificate = descriptor.get('ssl_cert_file')
    if client != 'codex' and (provider is not None or certificate is not None):
        raise ValueError('Custom Responses and CA settings are supported only for original Codex')
    if certificate is not None:
        if provider is None:
            raise ValueError('ssl_cert_file requires an explicit custom Responses route')
        if (not isinstance(certificate, str) or not certificate.startswith('/') or certificate == '/'
                or str(PurePosixPath(certificate)) != certificate or '..' in PurePosixPath(certificate).parts
                or '\\' in certificate or any(ord(c) < 32 for c in certificate)):
            raise ValueError('ssl_cert_file must be a normalized absolute Linux public CA path')
    return {'model_api': provider, 'ssl_cert_file': certificate}


def verify_frozen_route(planned, actual, client):
    expected = route_settings(planned, client)
    if route_settings(actual, client) != expected:
        raise ValueError('Runtime model API/CA settings differ from the prepared package; prepare a fresh package')
    return expected


def validate_public_ca_file(path):
    """Read only an explicitly selected public certificate bundle, never keys."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 2 * 1024 * 1024:
        raise ValueError('Public CA must be a bounded ordinary PEM certificate file')
    data = path.read_bytes()
    pattern = rb'-----BEGIN CERTIFICATE-----\s+[A-Za-z0-9+/=\s]+?-----END CERTIFICATE-----'
    certificates = re.findall(pattern, data)
    if not certificates or re.sub(pattern, b'', data).strip():
        raise ValueError('ssl_cert_file accepts public PEM certificates only; private keys and other data are rejected')
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_verify_locations(cadata=data.decode('ascii'))
    except (UnicodeError, ssl.SSLError):
        raise ValueError('Public CA certificate parsing failed') from None
    return {'certificate_count': len(certificates), 'bytes': len(data), 'tls_verification_enabled': True}


def validate_account_for_route(raw, settings):
    if settings['model_api'] is not None:
        return validate_original_api_key_file(raw)
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 524288:
        raise ValueError('Invalid original login length')
    return {'auth_mode': 'unchanged_normal_account', 'custom_api_validation_applied': False}
