"""Persist a dispatch before running it. An unknown outcome is never replayed."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path


def digest(value) -> str:
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def location(root: Path) -> str:
    info = root.stat()
    return digest([str(root.resolve()), info.st_dev, info.st_ino])


def write(path: Path, value) -> None:
    """A reader sees the previous complete checkpoint or the next complete one."""
    data = json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2).encode()
    if len(data) > 32 * 1024 * 1024:
        raise ValueError("Delivery checkpoint is too large.")
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Missing or invalid delivery record.")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("Invalid delivery record.")  # noqa: TRY004
    return data


@contextmanager
def locked(folder: Path, *, create=False):
    if os.name != "posix" or folder.is_symlink():
        raise ValueError("Use a local POSIX output directory.")
    import fcntl
    if create:
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This delivery has an active owner.") from None
        yield
    finally:
        os.close(fd)


class Stopped(Exception):
    """Stop at an explicit checkpoint without treating a partial result as success."""


class Journal:
    def __init__(self, folder: Path, contract: dict, *, resume: bool):
        self.folder = folder
        self.path = folder / "state.json"
        self.index = 0
        if resume:
            self.state = self.load(folder)
            if self.state["contract"] != contract:
                raise ValueError("Goal, project, test scope, provider or budget changed. Start a new delivery.")
        else:
            self.state = {"contract": contract, "events": [], "pending": None, "spent_ms": 0}
            self.save()
        self.start = time.monotonic()
        self.previous = self.state["spent_ms"]

    @staticmethod
    def load(folder: Path) -> dict:
        data = read(folder / "state.json")
        if data.keys() != {"state", "sha256"} or digest(data["state"]) != data["sha256"]:
            raise ValueError("The saved checkpoint is inconsistent.")
        return data["state"]

    def save(self):
        write(self.path, {"state": self.state, "sha256": digest(self.state)})

    @property
    def elapsed(self):
        return self.previous + round((time.monotonic() - self.start) * 1000)

    def remaining(self) -> float:
        return self.state["contract"]["timeout"] - self.elapsed / 1000

    def guard(self):
        if self.state["pending"]:
            raise Stopped("awaiting_receipt")
        if (self.folder / "cancel").exists():
            raise Stopped("cancelled")
        if self.remaining() <= 0:
            raise Stopped("deadline")

    async def step(self, name: str, inputs, execute):
        self.guard()
        request = {"number": self.index + 1, "operation": name, "inputs": digest(inputs)}
        events = self.state["events"]
        if self.index < len(events):
            event = events[self.index]
            if event["request"] != request:
                raise ValueError("Checkpoint order or execution inputs changed.")
            self.index += 1
            return event["result"]
        self.state.update(pending=request, spent_ms=self.elapsed)
        self.save()
        try:
            value = await asyncio.wait_for(execute(), max(0.001, self.remaining()))
        except asyncio.TimeoutError:
            # An accepted operation without a terminal receipt must be reconciled.
            self.state.update(spent_ms=self.elapsed)
            self.save()
            raise Stopped("awaiting_receipt") from None
        events.append({"request": request, "result": value})
        self.state.pop("active", None)
        self.index += 1
        self.state.update(pending=None, spent_ms=self.elapsed)
        self.save()
        self.guard()
        return value
