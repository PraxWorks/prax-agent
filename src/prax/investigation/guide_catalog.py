"""Discover explicitly indexed project guides. Only paths leave this module."""

from __future__ import annotations

import os
import posixpath
import re
import stat
import subprocess
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote

from ..core.console_progress import _PRIVATE as _PRIVATE_PATH
from .evidence import _PRIVATE

_RULES = (".ai", "rules")
_SKIP = {"logs", "node_modules", "build", "target", "vendor"}
_CONFIG = re.compile(r"(?:^|[/._ -])(?:configs?|configuration|settings|env|keystore|passwd)(?:[/._ -]|$)", re.I)
# Consume the whole link so a code-formatted label on an external URL isn't an entry.
_ENTRY = re.compile(
    r'\[[^\]\r\n]{0,512}\]\(([^)\r\n]{1,1024})\)'
    r'|`([^`\r\n]{1,512})`'
)


def _tracked(root: Path) -> set[Path]:
    """Query only possible indexes and hidden rules. Ignore links and unresolved entries."""
    try:
        raw = subprocess.check_output(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "ls-files", "--stage", "-z",
             "--", ":(glob)*/AGENTS.md", ":(glob).ai/rules/**/*.md"],
            cwd=root, timeout=3, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env={**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                 "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if len(raw) > 1_048_576:
        return set()
    tracked = set()
    for entry in raw.split(b"\0"):
        header, _, name = entry.partition(b"\t")
        if header.startswith((b"100644 ", b"100755 ")) and header.endswith(b" 0"):
            tracked.add(Path(os.fsdecode(name)))
    return tracked


def _eligible(path: Path) -> bool:
    name = path.as_posix()
    parts = path.parts[2:] if path.parts[:2] == _RULES else path.parts
    if path.is_absolute() or len(name) > 300 or not re.fullmatch(r"[\w./ -]+\.md", name):
        return False
    return not (_PRIVATE_PATH.search(name) or _PRIVATE.search(name) or _CONFIG.search(name)
                or any(p.startswith(".") or p in _SKIP for p in parts))


@contextmanager
def _open_regular(root: Path, path: Path):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(root, flags)
    try:
        for part in path.parts[:-1]:
            child = os.open(part, flags, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
    finally:
        os.close(parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 2_000_000:
            raise ValueError("Unsupported guide")
        yield stream


def _indexed(root: Path):
    if os.name != "posix" or root.is_symlink() or not root.is_dir():
        return
    tracked = _tracked(root)
    children = sorted(p for p in tracked if len(p.parts) == 2 and p.name == "AGENTS.md" and _eligible(p))
    seen = set()
    for index in [Path("AGENTS.md"), *children[:32]]:
        try:
            with _open_regular(root, index) as stream:
                raw = stream.read(65537)
            if len(raw) > 65536 or b"\0" in raw:
                continue
            text = raw.decode("utf-8")
        except (OSError, ValueError):
            continue
        for match in _ENTRY.finditer(text):
            target = match[2] or unquote(match[1].strip().partition(' "')[0].strip("<>"))
            target = target.partition("#")[0]
            if (not target.endswith(".md") or not re.fullmatch(r"[\w./ -]+", target)
                    or any(p.startswith(".") and p not in {".", "..", ".ai"} for p in target.split("/"))):
                continue
            path = Path(posixpath.normpath(index.parent / target))
            if path in seen or not _eligible(path) or (path.parts[:2] == _RULES and path not in tracked):
                continue
            seen.add(path)
            yield path
            if len(seen) >= 128:
                return


def _readable(root: Path, path: Path) -> bool:
    try:
        with _open_regular(root, path):
            return True
    except (OSError, ValueError):
        return False


def guide_paths(root: Path) -> tuple[str, ...]:
    """Return project-relative Markdown paths in index order, without reading their contents."""
    return tuple(p.as_posix() for p in _indexed(root) if _readable(root, p))


def is_registered_guide(root: Path, path: Path) -> bool:
    """Recheck the narrow hidden-path exception against the current worktree and index."""
    return path.parts[:2] == _RULES and _eligible(path) and path in _indexed(root) and _readable(root, path)
