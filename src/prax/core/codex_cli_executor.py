"""Codex CLI executor — runs ``codex exec`` as a subprocess.

Prax owns the durable loop, verification, budgets, and approval boundaries.
Codex is deliberately treated as a replaceable black-box worker.  The adapter
uses Codex's non-interactive JSONL protocol and defaults to the
``workspace-write`` sandbox; it never opts into ``--yolo``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from .codex_lifecycle import finish_read_only
from .orchestrator_loop import ReviewHandoff, StepInterrupted
from .subprocess_env import child_env

_NESTED_CODEX_ENV = (
    "CODEX_THREAD_ID",
    "CODEX_CI",
    "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
    "CODEX_PERMISSION_PROFILE",
)

_IDLE_SECONDS = 90
_TOTAL_SECONDS = 240
_EXIT_SECONDS = 8
_RECONNECT_SECONDS = 90
_TOOLS = {"command_execution", "file_change", "mcp_tool_call", "web_search", "collab_tool_call"}


def reconnect_attempt(event: dict) -> str | None:
    """Parse the CLI's transport notice. Never forward its diagnostic suffix."""
    if event.get("type") == "error":
        message = event.get("error") or event.get("message")
        if isinstance(message, str):
            match = re.fullmatch(r"Reconnecting\.\.\. ([1-9]\d{0,5}/[1-9]\d{0,5})(?: \([^\r\n]*\))?", message)
            if match:
                return match[1]
    return None


def transport_fallback(event: dict) -> bool:
    item = event.get("item")
    return (event.get("type") == "item.completed" and isinstance(item, dict)
            and item.get("type") == "error" and isinstance(item.get("message"), str)
            and item["message"].startswith("Falling back from WebSockets to HTTPS transport."))


def stream_resumed(event: dict) -> bool:
    # A command already running locally can finish even when the link is down.
    kind = event.get("type")
    item = event.get("item")
    return kind == "turn.completed" or (
        isinstance(item, dict) and (
            (kind == "item.started" and isinstance(item.get("type"), str) and item["type"] in _TOOLS)
            or (kind == "item.completed" and item.get("type") == "agent_message")
        )
    )


class CollectionTimeout(TimeoutError):
    """Only the read-only path may recover a completed message from an interrupted turn."""

    def __init__(self, draft: str, *, completed=False):
        super().__init__("Read-only collection timed out")
        self.draft = draft
        self.completed = completed


@dataclass
class CodexExecutionResult:
    text: str
    usage: dict[str, Any] | None = None
    session_id: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float | None = None


def is_available() -> bool:
    return shutil.which("codex") is not None


class CodexCliExecutor:
    def __init__(self, *, on_event: Callable[[dict], None] | None = None,
                 network_access: bool | None = None, evidence_schema: str | None = None,
                 offline_remaining: Callable[[], float] | None = None,
                 handoff_due: Callable[[], bool] | None = None):
        if offline_remaining is not None and network_access is not False:
            raise ValueError("Only scoped offline tasks can have an execution deadline")
        if handoff_due is not None and offline_remaining is None:
            raise ValueError("A scheduled handoff requires an offline deadline")
        self._handoff_due = handoff_due
        self._offline_remaining = offline_remaining
        self._on_event = on_event
        self._network_access = network_access
        self._evidence_schema = evidence_schema

    async def run(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        model: str | None = None,
        sandbox: str = "workspace-write",
        cwd: str | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> CodexExecutionResult:
        if sandbox not in {"read-only", "workspace-write", "danger-full-access"}:
            raise ValueError(f"Unsupported Codex sandbox: {sandbox!r}")

        if self._evidence_schema and (session_id or sandbox != "read-only"):
            raise ValueError("Evidence gathering requires a fresh read-only session")
        if self._network_access and (sandbox != "workspace-write" or session_id):
            raise ValueError("Service access requires a fresh workspace-write session")
        if session_id:
            # ``exec resume`` has no --sandbox flag, so use the documented
            # config override while keeping the follow-up prompt on stdin.
            cmd = [
                "codex",
                "exec",
                "resume",
                "--json",
                "--skip-git-repo-check",
                "-c",
                f'sandbox_mode="{sandbox}"',
            ]
            if sandbox == "workspace-write" and self._network_access is False:
                cmd += ["-c", "sandbox_workspace_write.network_access=false"]
            if model:
                cmd += ["--model", model]
            cmd += [session_id, "-"]
        else:
            cmd = [
                "codex",
                "exec",
                "--json",
                "--color",
                "never",
                "--sandbox",
                sandbox,
                "--skip-git-repo-check",
            ]
            if self._evidence_schema:
                cmd += ["--output-schema", self._evidence_schema,
                        "--disable", "multi_agent", "--disable", "multi_agent_v2",
                        "-c", 'model_reasoning_effort="medium"']
            if sandbox == "workspace-write" and self._network_access is not None:
                enabled = "true" if self._network_access else "false"
                cmd += ["-c", f"sandbox_workspace_write.network_access={enabled}"]
            if cwd:
                cmd += ["--cd", cwd]
            if model:
                cmd += ["--model", model]
            cmd += ["-"]

        # A Prax run may itself be started from Codex.  Remove only the
        # per-thread markers that would make the child look recursively nested;
        # authentication remains available through Codex's normal local cache.
        env = child_env(extra_pop=_NESTED_CODEX_ENV)
        if self._offline_remaining is not None and sandbox == "workspace-write":
            # Generated bytecode is an opaque workspace change. Prevent it at
            # source, including on resume, without exempting any files from review.
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self._offline_remaining is not None and self._offline_remaining() <= 0:
            raise StepInterrupted("Offline task budget exhausted")
        own_group = bool((self._evidence_schema or self._offline_remaining is not None) and os.name == "posix")
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=env,
            start_new_session=own_group,
            limit=16 * 1024 * 1024,  # JSONL records can contain whole command results.
        )
        assert proc.stdin and proc.stdout and proc.stderr
        stderr_tail = bytearray()

        async def write_prompt():
            try:
                proc.stdin.write(prompt.encode("utf-8"))
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass  # Preserve the CLI exit status and diagnostic below.
            finally:
                proc.stdin.close()

        async def read_errors():
            while chunk := await proc.stderr.read(65536):
                stderr_tail.extend(chunk)
                del stderr_tail[:-4000]

        collected_text: list[str] = []
        usage: dict[str, Any] | None = None
        result_session_id = session_id
        tool_calls: list[dict[str, Any]] = []

        reconnect: str | None = None
        disconnected_at = None
        active = set()
        stopped_after_completion = False
        handoff = False
        edited = set()
        completed = False
        terminal = asyncio.get_running_loop().create_future() if self._evidence_schema else None
        clock = asyncio.get_running_loop().time
        started = last_active = clock()
        draft = ""

        async def read_events():
            nonlocal reconnect, result_session_id, usage, completed, last_active, draft
            nonlocal disconnected_at
            started_turn = False
            async for raw_line in proc.stdout:
                if terminal is not None and completed and raw_line.strip():
                    raise StepInterrupted("Unexpected data after completed evidence turn")
                try:
                    event = json.loads(raw_line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    if terminal is not None and raw_line.strip():
                        raise StepInterrupted("Malformed evidence event") from None
                    continue
                if not isinstance(event, dict):
                    if terminal is not None:
                        raise StepInterrupted("Invalid evidence event")
                    continue
                event_type = event.get("type")
                attempt = reconnect_attempt(event)
                fallback = transport_fallback(event)
                if reconnect and event_type in {"thread.started", "turn.started"}:
                    raise StepInterrupted(reconnect)
                if terminal is not None:
                    if event_type in {"thread.started", "turn.started"} and (started_turn or draft or active):
                        raise StepInterrupted("Unexpected new evidence turn")
                    if event_type == "turn.started":
                        started_turn = True
                    if event_type == "turn.completed" and (active or not draft or event.get("error")):
                        raise StepInterrupted("Incomplete evidence at turn completion")
                if self._on_event:
                    if fallback:
                        self._on_event({"type": "connection.fallback"})
                    elif attempt:
                        self._on_event({"type": "error", "message": f"Reconnecting... {attempt}"})
                    else:
                        self._on_event(event)
                if fallback or attempt:
                    # Retry counters and transport changes aren't fresh model progress.
                    reconnect = f"Reconnecting... {attempt}" if attempt else "HTTPS fallback"
                    if disconnected_at is None:
                        disconnected_at = clock()
                    continue
                if event_type in {"turn.started", "turn.completed", "item.started", "item.completed"}:
                    last_active = clock()
                item = event.get("item") or {}
                if event_type in {"item.started", "item.completed"} and item.get("type") in _TOOLS:
                    ident = item.get("id")
                    key = (item["type"], ident if isinstance(ident, str) else None)
                    if event_type == "item.started":
                        if terminal is not None and key in active:
                            raise StepInterrupted("Ambiguous evidence tool events")
                        active.add(key)
                    else:
                        active.discard(key)
                        if disconnected_at is not None and not active:
                            disconnected_at = clock()
                if stream_resumed(event):
                    disconnected_at = None
                if event_type in {"turn.failed", "error"}:
                    detail = event.get("error") or event.get("message") or event
                    # The CLI reports transport retries as error events even if this
                    # turn later completes. Require explicit recovery in the same turn.
                    if reconnect:
                        # Only the stable interruption code reaches the journal.
                        raise StepInterrupted(f"codex exec reported {event_type}: {str(detail)[-4000:]}")
                    raise RuntimeError(f"codex exec reported {event_type}: {str(detail)[-4000:]}")
                if event_type == "thread.started":
                    result_session_id = event.get("thread_id", result_session_id)
                    continue
                if event_type == "turn.completed":
                    completed = True
                    reconnect = None
                    active.clear()
                    usage = event.get("usage")
                    if terminal is not None:
                        terminal.set_result(None)
                    continue
                if event_type != "item.completed":
                    continue

                item_type = item.get("type")
                if item_type == "agent_message":
                    text = item.get("text", "")
                    if text:
                        collected_text.append(text)
                        if self._evidence_schema and item.get("phase") != "commentary" and isinstance(text, str):
                            draft = text
                        if on_text:
                            on_text(text)
                elif item_type in {
                    "command_execution",
                    "mcp_tool_call",
                    "web_search",
                    "file_change",
                }:
                    tool_calls.append(dict(item))
                    if (self._handoff_due and item_type == "file_change"
                            and item.get("status") == "completed"):
                        for change in item.get("changes") or ():
                            path = change.get("path") if isinstance(change, dict) else None
                            if isinstance(path, str) and path:
                                edited.add(path)

        events = asyncio.create_task(read_events())
        tasks = [asyncio.create_task(fn()) for fn in (write_prompt, read_errors, proc.wait)] + [events]
        try:
            if terminal is not None:
                pending = set(tasks)
                while pending:
                    deadline = min(started + _TOTAL_SECONDS, last_active + _IDLE_SECONDS)
                    if deadline <= clock():
                        raise CollectionTimeout(draft)
                    # A terminal event wakes us even if neither the process nor
                    # its inherited pipes have closed. Keep draining concurrently.
                    done, _ = await asyncio.wait(pending | {terminal}, timeout=deadline - clock(),
                                                 return_when=asyncio.FIRST_COMPLETED)
                    pending -= done
                    for task in done:
                        task.result()
                    if terminal.done():
                        cleaned = await finish_read_only(proc, pending)
                        if cleaned and self._on_event:
                            self._on_event({"type": "connection.cleanup", "scope": "evidence"})
                        break
                if not completed:
                    if reconnect:
                        raise ConnectionError("Read-only stream ended during reconnection")
                    raise StepInterrupted("Incomplete Codex evidence stream")
            else:
                # Do not impose an investigation timeout on edits or long-running
                # tests. Bound the drain after exit, without killing launched services.
                pending = set(tasks)
                exited_at = None
                while pending:
                    limit = min(2, _EXIT_SECONDS, _RECONNECT_SECONDS)
                    if self._offline_remaining is not None:
                        limit = min(limit, self._offline_remaining())
                        if limit <= 0:
                            raise StepInterrupted("Offline task budget exhausted")
                    # Yield only between tools. Never treat a stalled transport,
                    # process exit or the overall timeout as a scheduled handoff.
                    if (self._handoff_due and own_group and sandbox == "workspace-write"
                            and result_session_id and edited and not active and not reconnect
                            and not completed and proc.returncode is None and not events.done()
                            and self._handoff_due()):
                        handoff = True
                        raise StepInterrupted("Offline execution window ended")
                    done, pending = await asyncio.wait(pending, timeout=limit,
                                                       return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                    # Retry counters are not progress. Give the existing CLI a
                    # single recovery window per outage, never replay its input.
                    if (reconnect and not active
                            and clock() - (disconnected_at if disconnected_at is not None else last_active)
                            >= _RECONNECT_SECONDS):
                        raise StepInterrupted("Reconnecting timed out")
                    if (completed and not reconnect and not active and proc.returncode is None
                            and clock() - last_active >= _EXIT_SECONDS and not stopped_after_completion):
                        # A terminal event was received. Reap only the idle CLI,
                        # never its process group (which may include a service).
                        with suppress(ProcessLookupError):
                            proc.kill()
                            stopped_after_completion = True
                            if self._on_event:
                                self._on_event({"type": "connection.cleanup"})
                    if proc.returncode is not None:
                        if exited_at is None:
                            exited_at = clock()
                        elif clock() - exited_at >= _EXIT_SECONDS and pending:
                            for task in pending:
                                task.cancel()
                            await asyncio.gather(*pending, return_exceptions=True)
                            if not completed:
                                raise StepInterrupted("Incomplete Codex event stream after process exit")
                            break
        except BaseException:
            # A descendant may still own a pipe even after the CLI itself exited.
            with suppress(ProcessLookupError):
                if own_group and isinstance(getattr(proc, "pid", None), int):
                    os.killpg(proc.pid, signal.SIGKILL)
                elif proc.returncode is None:
                    proc.kill()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            with suppress(asyncio.TimeoutError, OSError):
                await asyncio.wait_for(proc.communicate(), timeout=2)
                if handoff and proc.returncode == -signal.SIGKILL:
                    try:
                        os.killpg(proc.pid, 0)
                    except ProcessLookupError:
                        raise ReviewHandoff(result_session_id, edited) from None
            raise
        finally:
            if reconnect and self._on_event:
                self._on_event({"type": "connection.ended"})

        if reconnect:
            raise StepInterrupted(reconnect)

        # finish_read_only already checked the exact exit status, including
        # which signals Prax sent while releasing its dedicated process group.
        if terminal is None and proc.returncode and not (stopped_after_completion and proc.returncode == -signal.SIGKILL):
            detail = stderr_tail.decode("utf-8", errors="replace").strip() or "no subprocess output"
            raise RuntimeError(f"codex exec exited {proc.returncode}: {detail}")

        if self._on_event and not completed:
            raise StepInterrupted("Incomplete Codex event stream")

        return CodexExecutionResult(
            text=draft if self._evidence_schema else "\n".join(collected_text),
            usage=usage,
            session_id=result_session_id,
            tool_calls=tool_calls,
            # Codex JSONL currently reports tokens, not a stable USD total.
            cost_usd=None,
        )
