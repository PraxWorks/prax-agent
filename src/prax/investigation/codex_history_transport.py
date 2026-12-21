"""Local, read-only Codex history for one project. Never start or resume a thread.

Results are untrusted local protocol data. Callers must select and redact fields
before display or use as context. Never log response bodies, stderr or RPC errors.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import suppress
from pathlib import Path

from .codex import _json

_SOURCES = ("cli", "vscode", "appServer")
_MAX_REPLY = 16 << 20
_TIMEOUT = 8
_THREADS = 100
_ERROR = "Codex history unavailable."


async def _drain(proc):
    # A paused, full stdout pipe can keep Process.wait() pending after exit.
    while await proc.stdout.read(65536):
        pass
    await proc.wait()


class CodexHistory:
    """One sequential stdio connection. Listed IDs are valid only inside this scope."""

    def __init__(self, root: Path):
        self._cwd = str(root.resolve(strict=True))
        self._proc = None
        self._ids: set[str] = set()
        self._seq = 0

    async def __aenter__(self):
        if self._proc is not None:
            raise RuntimeError("Codex history already open.")
        try:
            self._proc = await asyncio.wait_for(asyncio.create_subprocess_exec(
                "codex", "app-server", "--listen", "stdio://", cwd=self._cwd,
                start_new_session=os.name == "posix", limit=_MAX_REPLY,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            ), _TIMEOUT)
        except (OSError, asyncio.TimeoutError):
            raise RuntimeError(_ERROR) from None
        try:
            await self._request("initialize", {"clientInfo": {"name": "prax_history", "version": "1.0"}})
            self._proc.stdin.write(b'{"method":"initialized"}\n')
            return self
        except BaseException:
            await self._close()
            raise

    async def __aexit__(self, *_):
        await self._close()

    async def _close(self):
        self._ids.clear()
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.stdin.close()
        try:
            await asyncio.wait_for(_drain(proc), 0.5)
        except (OSError, asyncio.TimeoutError, asyncio.CancelledError) as exc:
            with suppress(ProcessLookupError):
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                elif proc.returncode is None:
                    proc.kill()
            with suppress(OSError, asyncio.TimeoutError):
                await asyncio.wait_for(_drain(proc), 1)
            if isinstance(exc, asyncio.CancelledError):
                raise

    async def _exchange(self, method, params):
        proc = self._proc
        self._seq += 1
        request = {"id": self._seq, "method": method, "params": params}
        proc.stdin.write(json.dumps(request).encode() + b"\n")
        await proc.stdin.drain()
        budget = _MAX_REPLY
        for _ in range(64):
            line = await proc.stdout.readline()
            budget -= len(line)
            if budget < 0 or not line.endswith(b"\n"):
                raise ValueError
            response = _json(line.decode("utf-8"))
            if not isinstance(response, dict):
                raise TypeError
            if "method" in response and "id" not in response:
                continue  # Notifications cannot trigger callbacks or approvals.
            if ("method" in response or type(response.get("id")) is not int
                    or response["id"] != request["id"]):
                raise ValueError
            if "error" in response:
                raise RuntimeError(_ERROR)
            if not isinstance(response.get("result"), dict):
                raise TypeError
            return response["result"]
        raise ValueError

    async def _request(self, method, params):
        if self._proc is None or method not in ("initialize", "thread/list", "thread/turns/list"):
            raise RuntimeError(_ERROR)
        try:
            return await asyncio.wait_for(self._exchange(method, params), _TIMEOUT)
        except (asyncio.TimeoutError, OSError, ValueError, TypeError, RecursionError, asyncio.CancelledError) as exc:
            await self._close()  # Never reuse a stream with a missing or partial response.
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise RuntimeError(_ERROR) from None

    async def _page(self, method, params):
        result = await self._request(method, params)
        rows = result.get("data")
        if not isinstance(rows, list) or len(rows) > params["limit"] or not all(isinstance(r, dict) for r in rows):
            raise RuntimeError(_ERROR)
        return rows

    async def list_threads(self, archived=False) -> list[dict]:
        """Latest 100 indexed threads for this project and account, per archive state."""
        rows = await self._page("thread/list", {
            "cwd": self._cwd, "currentAccountOnly": True, "useStateDbOnly": True,
            "sourceKinds": list(_SOURCES), "archived": bool(archived), "limit": _THREADS,
            "sortKey": "updated_at", "sortDirection": "desc",
        })
        threads = []
        for row in rows:
            key = row.get("id")
            if (isinstance(key, str) and 0 < len(key) <= 128 and key.isprintable()
                    and row.get("cwd") == self._cwd and row.get("source") in _SOURCES
                    and row.get("ephemeral") is False and row.get("parentThreadId") is None
                    and row.get("agentRole") is None and row.get("agentNickname") is None):
                threads.append(row)
                self._ids.add(key)
        return threads

    async def turns(self, thread_id, *, limit=12, summary=False) -> list[dict]:
        """Latest page, newest first. Capped at 48 summaries or 32 full turns."""
        if not isinstance(thread_id, str) or thread_id not in self._ids:
            raise ValueError("Thread was not listed in this project.")
        if type(limit) is not int or limit < 1:
            raise ValueError("Positive turn limit required.")
        return await self._page("thread/turns/list", {
            "threadId": thread_id, "limit": min(limit, 48 if summary else 32),
            "itemsView": "summary" if summary else "full", "sortDirection": "desc",
        })
