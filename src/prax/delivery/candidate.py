"""Freeze tracked sources, review an in-memory candidate and apply an approved digest.

The content digest is portable for independent replay. The caller must also bind
approval to the original local checkout and the successful verification record.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import os
import secrets
import stat
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..harness_contract import _git
from ..investigation.runner import DATA_SUFFIXES
from .journal import digest as _digest
from .journal import location, locked

_MAX_FILE = 1024 * 1024
_MAX_FILES = 8192
_MAX_TOTAL = 32 * 1024 * 1024
_MAX_CHANGES = 6
_SKIP = {"__pycache__", "venv", "node_modules", "vendor", "build", "dist",
         "private", "secret", "secrets", "credentials", "passwords", "keys"}
_READ_ONLY = {"test", "tests", "__tests__", "testing", "fixtures", "config", "settings"}


@dataclass(frozen=True)
class Snapshot:
    root: Path
    head: str
    digest: str
    files: Mapping[str, str]
    allowed: tuple[str, ...]
    dirty: tuple[str, ...]
    auto: bool
    _repository: str
    _location: str
    _stamps: Mapping[str, os.stat_result]
    data: Mapping[str, str]
    omitted: tuple[str, ...]


def _eligible(path: str, *, data=False) -> bool:
    return ((path.casefold().endswith(DATA_SUFFIXES) if data else path.endswith((".py", ".md")))
            and path.isprintable() and len(path) <= 512
            and "\\" not in path and ":" not in path
            and all(p and not p.startswith(".") and p.casefold() not in _SKIP for p in path.split("/"))
            and Path(path).stem.casefold() not in _SKIP)


def _implementation(path: str) -> bool:
    *dirs, name = path.casefold().split("/")
    return (name.endswith(".py") and not _READ_ONLY.intersection(dirs)
            and name[:-3] not in _READ_ONLY | {"conftest", "setup", "noxfile", "conf", "sitecustomize", "usercustomize"}
            and not name.startswith(("test_", "tests_"))
            and not name.endswith(("_test.py", "_tests.py", "_config.py", "_settings.py")))


@contextmanager
def _parent(root: Path, path: str):
    """Walk only validated index names, without following any directory link."""
    *parts, name = path.split("/")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            try:
                os.stat(".git", dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise ValueError("Nested Git checkout in tracked source path.")
        yield fd, name
    finally:
        os.close(fd)


def _same(a: os.stat_result, b: os.stat_result) -> bool:
    return (os.path.samestat(a, b) and a.st_ctime_ns == b.st_ctime_ns
            and a.st_mtime_ns == b.st_mtime_ns and a.st_mode == b.st_mode
            and a.st_size == b.st_size and a.st_nlink == b.st_nlink == 1)


def _read(fd: int, name: str):
    before = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_mode & 0o7000:
        return None
    if before.st_size > _MAX_FILE:
        raise ValueError("Tracked source exceeds the 1 MiB file limit.")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as stream:
        if not _same(before, os.fstat(stream.fileno())):
            raise ValueError("File changed while taking the snapshot.")
        data = stream.read(before.st_size + 1)
        if len(data) != before.st_size or not _same(before, os.fstat(stream.fileno())):
            raise ValueError("File changed while taking the snapshot.")
    if b"\0" not in data:
        return data, before
    return None


def snapshot(root: Path, allowed: Sequence[str] | None = None, fixtures: Sequence[str] = ()) -> Snapshot:
    """Capture a local Git root. Never invoke project code or Git clean filters."""
    if (not isinstance(fixtures, (list, tuple)) or len(fixtures) > 32
            or any(not isinstance(p, str) or not _eligible(p, data=True) for p in fixtures)
            or len(set(fixtures)) != len(fixtures)):
        raise ValueError("Select at most 32 distinct tracked data files with --fixture.")
    requested = set(fixtures)
    local, omitted = {}, []
    root = Path(root)
    if os.name != "posix" or root.is_symlink() or not root.is_dir():
        raise ValueError("Select a local Git project directory on macOS or Linux.")
    root = root.resolve()
    checkout = location(root)
    git = root / ".git"
    if git.is_symlink() or not git.is_dir() or _git(root, "rev-parse", "--show-toplevel") != os.fsencode(root) + b"\n":
        raise ValueError("Select the root of a local Git checkout.")
    head = _git(root, "rev-parse", "--verify", "HEAD").decode().strip()
    index = _git(root, "ls-files", "--stage", "-v", "-z")
    ignored = set(_git(root, "ls-files", "--cached", "--ignored", "--exclude-standard", "-z").split(b"\0"))
    staged = set(_git(root, "diff-index", "--cached", "--name-only", "--no-renames", "-z", head, "--").split(b"\0"))
    files, stamps, dirty = {}, {}, set()
    total = 0
    for item in index.split(b"\0"):
        if not item:
            continue
        entry, raw = item.split(b"\t", 1)
        tag, mode, oid, stage = entry.split()
        path = os.fsdecode(raw)
        if stage != b"0" or mode not in (b"100644", b"100755") or raw in ignored:
            continue
        if _eligible(path, data=True):
            if path not in requested:
                omitted.append(path)
                continue
        elif not _eligible(path):
            continue
        try:
            with _parent(root, path) as (fd, name):
                read = _read(fd, name)
            if read is None:
                continue
            data, info = read
            source = data.decode("utf-8")
        except (FileNotFoundError, NotADirectoryError, UnicodeDecodeError):
            continue
        total += len(data)
        if total > _MAX_TOTAL or len(files) + len(local) >= _MAX_FILES:
            raise ValueError("Select a smaller project (8192 files, 32 MiB total).")
        stamps[path] = info
        if path in requested:
            local[path] = source
            continue
        files[path] = source
        # Compare the exact Git blob even for assume-unchanged paths. Git status
        # could read private files or run filters and cannot replace this check.
        blob = b"blob %d\0" % len(data) + data
        digest = hashlib.new("sha1" if len(oid) == 40 else "sha256", blob).hexdigest().encode()
        if (tag != b"H" or raw in staged or oid != digest
                or bool(info.st_mode & stat.S_IXUSR) != (mode == b"100755")):
            dirty.add(path)
    if requested != local.keys():
        raise ValueError("Each --fixture must be a tracked regular UTF-8 data file in this checkout.")
    available = {p for p in files.keys() - dirty if _implementation(p)}
    if allowed is not None:
        if (not isinstance(allowed, (tuple, list)) or not 1 <= len(allowed) <= _MAX_CHANGES
                or any(not isinstance(p, str) or p not in available for p in allowed)
                or len(allowed) != len(set(allowed))):
            raise ValueError("Choose 1..6 distinct, clean, tracked Python implementation files.")
        available = set(allowed)
    modes = {p: s.st_mode & 0o111 for p, s in stamps.items()}
    identity = [head, hashlib.sha256(index).hexdigest(), modes]
    if local:
        identity.append(_digest(local))
    if omitted:
        identity.append({"omitted": _digest(sorted(omitted))})
    repository = _digest(identity)
    scope = tuple(sorted(available))
    key = _digest([repository, files, scope, allowed is None])
    return Snapshot(root, head, key, MappingProxyType(files), scope, tuple(sorted(dirty)),
                    allowed is None, repository, checkout, MappingProxyType(stamps),
                    MappingProxyType(local), tuple(sorted(omitted)))


def _check_text(text: str) -> None:
    if not isinstance(text, str) or "\0" in text or len(text.encode()) > _MAX_FILE:
        raise ValueError("Expected UTF-8 text of at most 1 MiB.")


def replace_text(snap: Snapshot, files: dict[str, str], path: str, old: str, new: str) -> None:
    """Apply one exact replacement to the caller's working copy only."""
    if not isinstance(files, dict) or path not in snap.allowed or files.keys() != snap.files.keys():
        raise ValueError("Only allowed implementation files in a working copy can be edited.")
    _check_text(old)
    _check_text(new)
    original = files[path]
    start = original.find(old)
    if not old or old == new or start < 0 or original.find(old, start + 1) >= 0:
        raise ValueError("Provide a nonempty, unique exact match and a different replacement.")
    updated = original.replace(old, new, 1)
    _check_text(updated)
    if (updated != snap.files[path]
            and sum(files[p] != snap.files[p] for p in snap.allowed if p != path) >= _MAX_CHANGES):
        raise ValueError("A candidate can change at most six files.")
    files[path] = updated


def _diff(path: str, before: str, after: str) -> str:
    lines = difflib.unified_diff(io.StringIO(before).readlines(), io.StringIO(after).readlines(),
                                 "a/" + path, "b/" + path)
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in lines)


def build_candidate(snap: Snapshot, files: Mapping[str, str]) -> dict:
    if not isinstance(files, Mapping) or files.keys() != snap.files.keys():
        raise ValueError("Candidates cannot add, delete or rename files.")
    changes = {p: files[p] for p in sorted(files) if files[p] != snap.files[p]}
    if not 1 <= len(changes) <= _MAX_CHANGES or not changes.keys() <= set(snap.allowed):
        raise ValueError("Change 1..6 allowed files only.")
    for text in changes.values():
        _check_text(text)
    if sum(len(text.encode()) for source in (files, snap.data) for text in source.values()) > _MAX_TOTAL:
        raise ValueError("Candidate would exceed the 32 MiB project limit.")
    candidate = {
        "schema": "prax.delivery.candidate.v1", "snapshot": snap.digest, "head": snap.head,
        "allowed": list(snap.allowed), "changes": changes,
        "diff": "".join(_diff(p, snap.files[p], text) for p, text in changes.items()),
    }
    return {**candidate, "digest": _digest(candidate)}


def verify_candidate(snap: Snapshot, candidate: dict, approved_digest: str) -> dict[str, str]:
    """Reconstruct the exact tree for offline verification without trusting the supplied diff."""
    if (not isinstance(candidate, dict) or not isinstance(candidate.get("changes"), dict)
            or not approved_digest or candidate.get("digest") != approved_digest):
        raise ValueError("Explicit approval of the exact candidate digest is required.")
    files = {**snap.files, **candidate["changes"]}
    if build_candidate(snap, files) != candidate:
        raise ValueError("Candidate does not match the project snapshot, scope or diff.")
    return files


def _replace(root: Path, path: str, before: os.stat_result, text: str) -> os.stat_result:
    with _parent(root, path) as (fd, name):
        temp = ".prax-" + secrets.token_hex(16)
        output = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
        try:
            with os.fdopen(output, "wb") as stream:
                stream.write(text.encode())
                stream.flush()
                os.fchmod(output, stat.S_IMODE(before.st_mode))
                os.fsync(output)
                written = os.fstat(output)
            if (not _same(written, os.stat(temp, dir_fd=fd, follow_symlinks=False))
                    or not _same(before, os.stat(name, dir_fd=fd, follow_symlinks=False))):
                raise ValueError("Target changed during write-back.")
            os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
            return written
        finally:
            try:
                os.unlink(temp, dir_fd=fd)
            except FileNotFoundError:
                pass


def apply_candidate(snap: Snapshot, candidate: dict, approved_digest: str) -> list[str]:
    """Recheck disk under a cooperative lock, then replace each file atomically."""
    files = verify_candidate(snap, candidate, approved_digest)
    changed = sorted(p for p in files if files[p] != snap.files[p])
    with locked(snap.root):
        fresh = snapshot(snap.root, None if snap.auto else snap.allowed, tuple(snap.data))
        if fresh._location != snap._location or fresh.digest != snap.digest:
            raise ValueError("Project changed since verification.")
        return _apply(fresh, files, changed)


def _apply(snap: Snapshot, files: dict[str, str], changed: list[str]) -> list[str]:
    written = {}
    try:
        for path in changed:
            written[path] = _replace(snap.root, path, snap._stamps[path], files[path])
        after = snapshot(snap.root, fixtures=tuple(snap.data))
        if (after._location != snap._location or after._repository != snap._repository
                or after.files != files or any(not os.path.samestat(s, after._stamps[p]) for p, s in written.items())):
            raise ValueError("Project changed during write-back.")
        return changed
    except BaseException as exc:
        failed = []
        for path, info in reversed(written.items()):
            try:
                with _parent(snap.root, path) as (fd, name):
                    current = _read(fd, name)
                if (not current or current[0] != files[path].encode()
                        or info.st_mode != current[1].st_mode or not os.path.samestat(info, current[1])):
                    failed.append(path)
                    continue
                _replace(snap.root, path, current[1], snap.files[path])
            except (OSError, ValueError):
                failed.append(path)
        if failed:
            raise ValueError(f"Write-back interrupted. Check these files manually: {failed}") from exc
        raise
