"""Read-only, per-user local conversation sources. Nothing is indexed persistently."""

from __future__ import annotations

import asyncio
import math
import os
import stat
from contextlib import contextmanager
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path


def timestamp(value) -> float:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (OSError, OverflowError, ValueError):
            return 0.0
    if type(value) in (int, float) and 0 < value < 1e15 and math.isfinite(value):
        return float(value / 1000 if value > 1e11 else value)
    return 0.0


def turn(user: str, reply: str, at: float, *, model="", status="completed"):
    """Only public text. Redaction is applied uniformly before ranking or journaling."""
    items = [{"type": "userMessage", "content": [{"type": "text", "text": user[:16000]}]}]
    if reply:
        items.append({"type": "agentMessage", "text": reply[:16000], "phase": "final_answer"})
    return {"startedAt": timestamp(at), "status": status, "items": items, "model": model}


def _owned(info):
    return info.st_uid == os.getuid() and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


class LocalHistory:
    """Adapters yield (project-local key, chronological public turns, busy)."""

    def __init__(self, root: Path, *, home: Path | None = None):
        self.root = Path(root).resolve(strict=True)
        self.home = Path(home or Path.home()).absolute()
        self._open = False
        self._rows = {}
        self._budget = 64 << 20

    async def __aenter__(self):
        if self._open:
            raise RuntimeError("Already reading local history")
        self._open = True
        self._budget = 64 << 20
        return self

    async def __aexit__(self, *_):
        self._open = False
        self._rows.clear()

    @contextmanager
    def _dir(self, directory):
        relative = directory.relative_to(self.home)
        if ".." in relative.parts:
            raise ValueError("Invalid history path")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self.home, flags)
        try:
            for name in relative.parts:
                child = os.open(name, flags, dir_fd=fd)
                os.close(fd)
                fd = child
                if not _owned(os.fstat(fd)):
                    raise ValueError("Unsafe history directory")
            yield fd
        finally:
            os.close(fd)

    def files(self, directory: Path, pattern: str = "*", *, limit=100):
        matches = []
        try:
            with self._dir(directory) as fd, os.scandir(fd) as entries:
                for n, entry in enumerate(entries):
                    if n >= 20000:
                        raise ValueError("Too many history entries")
                    if not fnmatchcase(entry.name, pattern):
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if _owned(info) and (stat.S_ISDIR(info.st_mode) or
                                         (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
                        matches.append((info.st_mtime_ns, directory / entry.name))
        except FileNotFoundError:
            return []
        return [path for _, path in sorted(matches, reverse=True)[:limit]]

    def read(self, path: Path, *, limit=16 << 20) -> bytes:
        with self._dir(path.parent) as parent:
            flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
            with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb") as handle:
                before = os.fstat(handle.fileno())
                if (not _owned(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                        or before.st_size > min(self._budget, limit)):
                    raise ValueError("Unsafe or oversized conversation")
                self._budget -= before.st_size
                data = handle.read(before.st_size + 1)
                after = os.fstat(handle.fileno())
                if (len(data) != before.st_size or before.st_mtime_ns != after.st_mtime_ns
                        or before.st_ctime_ns != after.st_ctime_ns):
                    raise ValueError("Conversation changed while reading")
                return data

    def scan(self):
        raise NotImplementedError

    def _snapshot(self):
        rows = {}
        for key, turns, busy in self.scan():
            if not turns:
                continue
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError("Ambiguous conversation identity")
            rows[key] = (turns[-48:][::-1], busy)
            if len(rows) >= 48:
                break
        return rows

    async def list_threads(self, archived=False):
        if not self._open:
            raise RuntimeError("History is not open")
        self._rows = {} if archived else await asyncio.to_thread(self._snapshot)
        return [{"id": key, "updatedAt": turns[0]["startedAt"],
                 "status": {"type": "active" if busy else "idle"}}
                for key, (turns, busy) in self._rows.items()]

    async def turns(self, thread_id, *, limit=12, summary=False):
        if not self._open or thread_id not in self._rows or type(limit) is not int or limit < 1:
            raise ValueError("Unknown local thread or invalid limit")
        return self._rows[thread_id][0][:min(limit, 48 if summary else 32)]
