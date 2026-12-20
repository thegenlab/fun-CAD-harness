"""Release byte-identical private copies after a formal sandbox turn stopped.

Staging, mounts, network policy and publication are unchanged. Everything here
runs on the host after the controller confirmed cleanup, and only inside that
one turn's private directory. A file is removed only when another ordinary
file with the same bytes remains at the location named in the manifest. The
one exception is a cached draft mesh that the turn itself deleted: it can be
derived again from that attempt's retained source snapshot.

The trees walked here were writable by the agent, so nothing is trusted:
links are never followed, only ordinary files are opened or removed, and no
path outside the turn's private directory is ever written or removed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat

MANIFEST_NAME = 'storage-release.json'
PRIVATE_NAME = '.benchmark-sandbox'
_CHUNK = 1024 * 1024
_NOFOLLOW = getattr(os, 'O_NOFOLLOW', 0)
_NONBLOCK = getattr(os, 'O_NONBLOCK', 0)
_BINARY = getattr(os, 'O_BINARY', 0)


def _lstat(path):
    try:
        return os.lstat(path)
    except OSError:
        return None


def _real_directory(path):
    info = _lstat(path)
    return info is not None and stat.S_ISDIR(info.st_mode)


def _ordinary_file(path):
    info = _lstat(path)
    return info if info is not None and stat.S_ISREG(info.st_mode) else None


def _contained(path, parent):
    """True for a real directory that resolves inside the real parent."""
    if not _real_directory(path):
        return False
    try:
        actual, boundary = os.path.realpath(path), os.path.realpath(parent)
        return os.path.commonpath([actual, boundary]) == boundary and actual != boundary
    except (OSError, ValueError):
        return False


def _same_bytes(left, right):
    """Compare two ordinary files without following a final link."""
    first, second = _ordinary_file(left), _ordinary_file(right)
    if first is None or second is None or first.st_size != second.st_size:
        return False
    flags = os.O_RDONLY | _NOFOLLOW | _NONBLOCK | _BINARY
    try:
        a = os.open(left, flags)
    except OSError:
        return False
    try:
        try:
            b = os.open(right, flags)
        except OSError:
            return False
        try:
            # The descriptor, not the name, is what gets read: re-check it.
            if not stat.S_ISREG(os.fstat(a).st_mode) or not stat.S_ISREG(os.fstat(b).st_mode):
                return False
            while True:
                block = os.read(a, _CHUNK)
                other = os.read(b, len(block)) if block else os.read(b, 1)
                if block != other:
                    return False
                if not block:
                    return True
        finally:
            os.close(b)
    except OSError:
        return False
    finally:
        os.close(a)


def _unlink(path, root):
    """Remove one ordinary file below root; never a link, never outside."""
    if _ordinary_file(path) is None:
        return False
    parent = os.path.dirname(path)
    boundary = os.path.realpath(root)
    try:
        if os.path.commonpath([os.path.realpath(parent), boundary]) != boundary:
            return False
    except (OSError, ValueError):
        return False
    try:
        os.unlink(path)
        return True
    except PermissionError:
        # Staged reference directories may be read-only for the sandbox.
        info = _lstat(parent)
        if info is None or not stat.S_ISDIR(info.st_mode):
            return False
        mode = stat.S_IMODE(info.st_mode)
        try:
            os.chmod(parent, mode | stat.S_IWUSR | stat.S_IXUSR)
            os.unlink(path)
            return True
        except OSError:
            return False
        finally:
            try:
                os.chmod(parent, mode)
            except OSError:
                pass
    except OSError:
        return False


def _files(root):
    """Yield (relative directory, [ordinary file names]) without following links."""
    for current, directories, names in os.walk(root, topdown=True, followlinks=False):
        directories[:] = sorted(name for name in directories if _real_directory(os.path.join(current, name)))
        relative = os.path.relpath(current, root)
        yield ('' if relative == '.' else relative), sorted(
            name for name in names if _ordinary_file(os.path.join(current, name)) is not None)


def _peer_directory(root, relative, cache):
    """A matching directory in another tree, reachable through real directories only."""
    if root is None:
        return None
    if relative not in cache:
        if relative == '':
            cache[relative] = root if _real_directory(root) else None
        else:
            parent = _peer_directory(root, os.path.dirname(relative), cache)
            path = os.path.join(parent, os.path.basename(relative)) if parent else None
            cache[relative] = path if path and _real_directory(path) else None
    return cache[relative]


def _remove_empty_directories(root):
    for current, directories, names in os.walk(root, topdown=False, followlinks=False):
        if current == root or names:
            continue
        try:
            os.rmdir(current)
        except OSError:
            pass


def _tally(report, key, size):
    row = report['removed'].setdefault(key, {'files': 0, 'bytes': 0})
    row['files'] += 1
    row['bytes'] += size


def _release_work(private, exported, seed, live, design, report):
    """After publication keep only what this turn changed.

    exported: bytes the sandbox returned. seed: the staged input. live: the
    sandbox's own directory that exported was copied from. design: the host
    design that publication has just written. Unchanged files stay in design,
    and so do the cached meshes a draft command derived: design is their home,
    so a cached mesh the turn deleted from it is not retained anywhere.
    """
    from ..slim_harness.draft_meshes import is_derived_mesh
    caches = {'seed': {}, 'live': {}, 'design': {}}
    roots = {'seed': seed, 'live': live, 'design': design}
    for relative, names in _files(exported):
        peers = {key: _peer_directory(roots[key], relative, caches[key]) for key in roots}
        for name in names:
            path = os.path.join(exported, relative, name)
            size = os.lstat(path).st_size
            public = os.path.join(relative, name).replace(os.sep, '/')
            unchanged = bool(peers['seed']) and _same_bytes(path, os.path.join(peers['seed'], name))
            if peers['live'] and _same_bytes(path, os.path.join(peers['live'], name)):
                if _unlink(os.path.join(peers['live'], name), live):
                    _tally(report, 'sandbox_work', size)
            if unchanged and _unlink(os.path.join(peers['seed'], name), seed):
                _tally(report, 'staged_work', size)
            if ((unchanged or is_derived_mesh(public)) and peers['design']
                    and _same_bytes(path, os.path.join(peers['design'], name)) and _unlink(path, exported)):
                _tally(report, 'exported_work', size)
                report['published_files'].append(public)
            else:
                report['kept_exported_files'] += 1
    if seed is not None:
        # What is left of the staged input is what the turn replaced or deleted. A cached
        # mesh the turn deleted, and publication removed from the design, is not evidence.
        present = {'exported': {}, 'design': {}}
        for relative, names in _files(seed):
            for name in names:
                public = os.path.join(relative, name).replace(os.sep, '/')
                if not is_derived_mesh(public):
                    continue
                if any(folder and os.path.lexists(os.path.join(folder, name)) for folder in (
                        _peer_directory(exported, relative, present['exported']),
                        _peer_directory(design, relative, present['design']))):
                    continue
                path = os.path.join(seed, relative, name)
                size = os.lstat(path).st_size
                if _unlink(path, seed):
                    _tally(report, 'deleted_cached_meshes', size)
                    report['deleted_cached_meshes'].append(public)
    for root in (exported, seed, live):
        if root is not None and _contained(root, private):
            _remove_empty_directories(root)


def _release_duplicates(private, keep, copies, report, key):
    """Remove files in each copy that are byte-identical to the retained tree."""
    for copy in copies:
        if copy is None or not _contained(copy, private) or os.path.realpath(copy) == os.path.realpath(keep):
            continue
        cache = {}
        for relative, names in _files(copy):
            peer = _peer_directory(keep, relative, cache)
            if not peer:
                continue
            for name in names:
                path = os.path.join(copy, relative, name)
                size = os.lstat(path).st_size
                if _same_bytes(path, os.path.join(peer, name)) and _unlink(path, copy):
                    _tally(report, key, size)
        _remove_empty_directories(copy)


def release_turn_copies(private, *, transport_output, stage, design=None, exported=None,
                        guest_work=None, guest_reference=None, published=False, readonly=False):
    """Remove repeated copies inside one stopped turn's private directory.

    Call only after the controller confirmed cleanup. Never raises: storage
    release is bookkeeping and must not change the outcome of a turn.
    """
    private = Path(private)
    report = {'schema_version': 1, 'passed': False,
              'scope': 'Byte-identical copies inside this turn only; unique files, events, receipts and session state are retained',
              'retained': {}, 'removed': {}, 'kept_exported_files': 0, 'published_files': [],
              'deleted_cached_meshes': [], 'errors': []}
    if private.name != PRIVATE_NAME or not _real_directory(private):
        # Not a turn's own private folder: nothing is removed and nothing is written.
        report['errors'].append({'error_type': 'ValueError', 'message': 'Not a private turn directory'})
        return report
    try:
        output, stage = Path(transport_output), Path(stage)

        def inside(value):
            # Guest backends report paths that exist only inside their guest.
            if not value:
                return None
            path = Path(value)
            return str(path) if path.is_absolute() and _contained(path, private) else None

        seed, live = inside(stage / 'work'), inside(guest_work)
        reference = inside(guest_reference)
        exported = inside(exported)
        if published and not readonly and exported and design is not None and _real_directory(design):
            report['retained']['unchanged_work'] = str(design)
            report['retained']['changed_work'] = exported
            # Native Codex restores a separate public tree before the transport copies it.
            # Compare it before _release_work removes the host's unchanged exports.
            public = inside(output / 'backend-run' / 'public' / 'work')
            _release_duplicates(str(private), exported, [public], report, 'public_work')
            _release_work(str(private), exported, seed, live, str(design), report)
        elif readonly and seed and live:
            # A read-only review cannot change its input: keep the staged copy.
            report['retained']['work'] = seed
            _release_duplicates(str(private), seed, [live], report, 'sandbox_work')
        state = inside(output / 'session-state')
        if state and live:
            # The session record names this exported state; the sandbox's own copy repeats it.
            report['retained']['session_state'] = state
            _release_duplicates(str(private), state, [inside(Path(live).parent / 'session-state')],
                                report, 'session_state_copies')
        if reference:
            report['retained']['reference'] = reference
            _release_duplicates(str(private), reference, [inside(stage / 'reference'),
                inside(output / 'sources' / 'reference'), inside(output / 'bundle' / 'reference')],
                report, 'reference_copies')
        report['passed'] = True
    except Exception as error:  # Bookkeeping only; the turn result is already final.
        report['errors'].append({'error_type': type(error).__name__, 'message': str(error)})
    try:
        (private / MANIFEST_NAME).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except OSError:
        pass
    return report
