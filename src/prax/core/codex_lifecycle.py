"""Bound the teardown of an isolated, read-only Codex turn after its terminal event."""

from __future__ import annotations

import asyncio
import os
import signal

# Drain late errors and prefer a normal exit. None of these budgets apply
# while a turn is working, or to a worker allowed to launch local services.
_DRAIN_SECONDS = 0.5


async def finish_read_only(proc, tasks) -> bool:
    """Drain all readers, even after the direct child exits with inherited pipes.

    Call only for a dedicated read-only session. Return true for a cleanup
    initiated here. A naturally failing process, a reader error or an unclosed
    channel is never converted into a successful result.
    """
    pending = set(tasks)
    expected = {0}
    cleaned = False
    for action, seconds in ((None, _DRAIN_SECONDS), ("terminate", 0.3), ("kill", 1.0)):
        if not pending:
            break
        if action:
            live = proc.returncode is None
            try:
                if os.name == "posix":
                    sig = signal.SIGTERM if action == "terminate" else signal.SIGKILL
                    os.killpg(proc.pid, sig)
                    if live:
                        expected.add(-sig)
                elif live:
                    getattr(proc, action)()
                    expected.add(1)  # TerminateProcess exit code on Windows.
                cleaned = True
            except ProcessLookupError:
                pass
        done, pending = await asyncio.wait(pending, timeout=seconds, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            task.result()
    if pending:
        raise RuntimeError("Incomplete Codex transcript at shutdown")
    if proc.returncode not in expected:
        raise RuntimeError(f"Codex CLI failed to complete the turn (exit {proc.returncode})")
    return cleaned
