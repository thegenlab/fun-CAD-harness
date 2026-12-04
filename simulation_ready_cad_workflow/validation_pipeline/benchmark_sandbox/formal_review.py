"""Rebind prepared review cache identities after the final public input copy."""
import hashlib
import json
from pathlib import Path
import stat

from .formal_relocation import rebind_source_stats


def rebind_review_inputs(reference, private):
    review = Path(reference) / 'review'
    prepared = review / 'prepared'
    if not prepared.is_dir():
        return {'passed': True, 'documents': [], 'records': []}
    roots = [review / name for name in ('design', 'prepared', 'template')]
    if any(path.is_symlink() or not path.is_dir() for path in roots):
        raise ValueError('Review inputs require ordinary design, prepared and template directories')
    evidence = Path(private) / 'review-source-identity'
    evidence.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {'passed': False, 'scope': 'review/prepared/**/*.json', 'documents': [], 'records': []}
    pending = []
    try:
        for path in sorted(prepared.rglob('*')):
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                raise ValueError('Prepared review inputs must contain ordinary files and directories')
            if not stat.S_ISREG(mode) or path.suffix != '.json':
                continue
            relative = path.relative_to(review)
            original = path.read_bytes()
            saved = evidence / 'originals' / relative
            saved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            saved.write_bytes(original)
            saved.chmod(0o600)
            value = json.loads(original)
            mapped = rebind_source_stats(value, allowed_roots=roots, records=report['records'],
                                         location=relative.as_posix())
            updated = (json.dumps(mapped, indent=2) + '\n').encode() if mapped != value else original
            pending.append((path, updated, mode))
            report['documents'].append({'document': relative.as_posix(),
                'original_sha256': hashlib.sha256(original).hexdigest(),
                'executed_sha256': hashlib.sha256(updated).hexdigest(), 'changed': updated != original})
        # Verify every source first. A stale or changed source leaves all prepared bytes unchanged.
        for path, data, mode in pending:
            if path.read_bytes() != data:
                path.chmod(stat.S_IMODE(mode) | stat.S_IWUSR)
                try:
                    path.write_bytes(data)
                finally:
                    path.chmod(stat.S_IMODE(mode))
        report['passed'] = True
    except Exception as error:
        report['error_type'] = type(error).__name__
        raise
    finally:
        manifest = evidence / 'manifest.json'
        manifest.write_text(json.dumps(report, indent=2) + '\n')
        manifest.chmod(0o600)
    return report
