"""Path relocation and verified copied-source cache identities, without execution."""
import hashlib
import json
from pathlib import Path, PureWindowsPath
import stat


def _inside(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def map_paths(value, mappings):
    """Map complete declared path values and binding keys; leave hashes unchanged."""
    if isinstance(value, dict):
        return {map_paths(key, mappings): map_paths(child, mappings) for key, child in value.items()}
    if isinstance(value, list):
        return [map_paths(child, mappings) for child in value]
    if not isinstance(value, str):
        return value
    normalized = value.replace('\\', '/')
    for before, after in sorted(mappings, key=lambda pair: len(pair[0]), reverse=True):
        prefix = before.replace('\\', '/')
        windows = PureWindowsPath(before).is_absolute()
        candidate, expected = (normalized.casefold(), prefix.casefold()) if windows else (normalized, prefix)
        if candidate == expected or candidate.startswith(expected.rstrip('/') + '/'):
            suffix = normalized[len(prefix):]
            if PureWindowsPath(after).is_absolute():
                suffix = suffix.replace('/', '\\')
            return after + suffix
    return value


def map_review_document(value, mappings):
    """Relocate trusted review copies without invalidating signed geometry scope.

    Only an already valid host scope may be rebuilt for its relocated path
    labels. Source digests, physical parameters and declared limits are retained.
    """
    if isinstance(value, list):
        return [map_review_document(child, mappings) for child in value]
    if not isinstance(value, dict):
        return map_paths(value, mappings)
    from ..slim_harness.validation_scope import SCHEMA, make_validation_scope, validate_validation_scope
    if value.get('schema_version') == SCHEMA:
        validate_validation_scope(value)
        mapped = map_paths(value, mappings)
        bodies = [dict(id=key, **body) for key, body in mapped['body_inventory'].items()]
        return make_validation_scope(bodies,
            elastic_reference_body_ids=mapped['elastic_reference_body_ids'],
            flexible_contact_regions=mapped['flexible_contact_regions'],
            source_bindings=mapped['source_bindings'], model_binding=mapped['model_binding'])
    if value.get('validation_scope') is not None and isinstance(value.get('bodies'), list):
        validate_validation_scope(value['validation_scope'], value['bodies'])
    result = {map_paths(key, mappings): map_review_document(child, mappings) for key, child in value.items()}
    if result.get('validation_scope') is not None and isinstance(result.get('bodies'), list):
        validate_validation_scope(result['validation_scope'], result['bodies'])
    return result


def rebind_source_stats(value, *, allowed_roots, records, location=''):
    """Update relocated stat caches only after the existing source SHA matches."""
    if isinstance(value, list):
        return [rebind_source_stats(child, allowed_roots=allowed_roots, records=records, location=location)
                for child in value]
    if not isinstance(value, dict):
        return value
    result = {key: rebind_source_stats(child, allowed_roots=allowed_roots, records=records, location=location)
              for key, child in value.items()}
    if {'source_file', 'source_sha256', 'source_stat'} <= set(result):
        path = Path(result['source_file']).resolve()
        if not any(_inside(path, Path(root).resolve()) for root in allowed_roots):
            raise ValueError('Relocated source identity leaves the declared input/output view')
        path = path.resolve(strict=True)
        if not path.is_file() or file_sha256(path) != result['source_sha256']:
            raise ValueError('Source bytes differ from the unchanged source_sha256')
        info = path.stat()
        actual = [info.st_size, info.st_mtime_ns, info.st_ino]
        if result['source_stat'] != actual:
            records.append({'document': location, 'source_file': str(path), 'source_sha256': result['source_sha256'],
                            'original_stat': result['source_stat'], 'mapped_stat': actual})
            result['source_stat'] = actual
    return result


def relocate_draft_inputs(work, *, mappings=(), originals, report_path, rebind=False, install=None):
    """Relocate a copied public draft view using controller-declared roots only.

    Source bytes and stored source/mesh hashes remain unchanged. Originals and
    the view transformation are retained outside the agent's public workspace.
    """
    work, originals = Path(work).resolve(), Path(originals)
    mappings = [(str(before), str(after)) for before, after in mappings]
    report = {'passed': False, 'scope': 'retained public draft JSON copies',
              'mappings': mappings, 'documents': [], 'records': [], 'not_rebound': []}
    pending = []
    try:
        for path in sorted(work.rglob('*.json')):
            relative = path.relative_to(work)
            if '.cadharness-draft' not in relative.parts:
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError('Draft inputs must be ordinary files')
            original = path.read_bytes()
            try:
                value = json.loads(original)
            except (ValueError, UnicodeError):
                # Console captures and interrupted draft writes are evidence,
                # not valid contracts; preserve them for the actual reader.
                continue
            mapped = map_paths(value, mappings)
            if rebind:
                records = []
                try:
                    rebound = rebind_source_stats(mapped, allowed_roots=[work],
                        records=records, location=relative.as_posix())
                except (OSError, ValueError, TypeError) as error:
                    # A failed/obsolete own draft remains evidence. Do not
                    # refresh any of its stat caches or block a new turn.
                    report['not_rebound'].append({'document': relative.as_posix(),
                        'reason': str(error), 'error_type': type(error).__name__})
                else:
                    mapped = rebound
                    report['records'].extend(records)
            if mapped == value:
                continue
            saved = originals / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            if not saved.exists():
                saved.write_bytes(original)
            updated = (json.dumps(mapped, indent=2) + '\n').encode('utf-8')
            pending.append((path, updated))
            report['documents'].append({'document': relative.as_posix(),
                'original_sha256': hashlib.sha256(original).hexdigest(),
                'view_sha256': hashlib.sha256(updated).hexdigest()})
        # Mapping a path never changes its expected hash. Failed documents keep
        # every original stat cache so their actual readers still reject them.
        for path, data in pending:
            if install is not None:
                install(path, data)
                continue
            mode = stat.S_IMODE(path.stat().st_mode)
            path.chmod(mode | stat.S_IWUSR)
            try:
                path.write_bytes(data)
            finally:
                path.chmod(mode)
        report['passed'] = True
    except Exception as error:
        report['error_type'] = type(error).__name__
        raise
    finally:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report
