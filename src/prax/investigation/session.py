"""Scoped Prax agent loop shared by read-only investigation and candidate delivery."""
from __future__ import annotations

import asyncio
import json
import time
from collections import Counter

import httpx

from ..core.agent_loop import run_agent_loop
from ..core.context import Context
from ..core.governance import GovernanceConfig
from ..core.llm_client import LLMResponse
from .codex import CodexReplyError, CodexTurnError


class _Context(Context):
    """No implicit project instructions, skills, personal memory or system paths."""

    def build_system_prompt(self, task_type="general"):
        return self.agent_system_prompt


class Session:
    """All provider calls, including optional recovery, share one deadline and turn budget."""

    def __init__(self, client, turns, retry_model=False, *, tool_limit=24):
        self.client = client
        self.turns = turns
        self.calls = self.actions = 0
        self.tool_limit = tool_limit
        self.usage = Counter()
        self.stop = ""
        self.ids = set()
        self.retry_model = retry_model
        self.attempts = []
        self.phase = "investigate"
        self.progress = None
        self.unavailable = False

    def _record_usage(self, usage):
        if not isinstance(usage, dict):
            return None
        counts = {k: v for k, v in usage.items() if isinstance(k, str) and type(v) is int and v >= 0}
        self.usage.update(counts)
        return counts or None

    async def _request(self, request):
        while self.calls < self.turns:
            if self.progress and not self.progress(self, "before"):
                raise CodexTurnError("Delivery cancelled.")
            self.calls += 1
            attempt = {"stage": self.phase, "turn": self.calls}
            self.attempts.append(attempt)
            start = time.monotonic()
            usage = None
            try:
                if self.progress:
                    self.progress(self, "dispatched")
                if self.retry_model:
                    response = await asyncio.wait_for(self.client.complete(**request), 45)
                else:
                    response = await self.client.complete(**request)
                usage = response.usage
                attempt["result"] = "received"
                return response
            except (asyncio.TimeoutError, CodexReplyError) as exc:
                if isinstance(exc, CodexReplyError):
                    usage = exc.usage
                    attempt["result"] = "malformed_reply"
                else:
                    attempt["result"] = "timeout"
                if not self.retry_model or self.calls >= self.turns:
                    raise
                # No Prax action was dispatched. Reuse the identical model request only.
                self.retry_model = False
                attempt["retry"] = True
            except CodexTurnError as exc:
                usage = exc.usage
                attempt["result"] = "rejected"
                raise
            finally:
                attempt.setdefault("result", "interrupted")
                attempt["elapsed_ms"] = round((time.monotonic() - start) * 1000)
                attempt["usage"] = self._record_usage(usage)
                if self.progress:
                    self.progress(self, "recorded")
        raise CodexTurnError("Model call limit reached.")

    async def complete(self, **request):
        try:
            response = await self._request(request)
            calls = response.tool_calls
            self.actions += len(calls)
            if self.actions > self.tool_limit:
                self.stop = "Tool budget exhausted."
            allowed = {tool.name for tool in request["tools"]}
            for call in calls:
                if not call.id or call.id in self.ids or call.name not in allowed:
                    self.stop = "Unexpected tool or duplicate call identifier."
                self.ids.add(call.id)
            reasons = {None, "completed", "stop", "end_turn"}
            if calls:
                reasons.update(("tool_calls", "tool_use"))
            if response.stop_reason not in reasons:
                self.stop = "Incomplete model response."
            if not self.stop:
                return response
            self.attempts[-1]["result"] = "rejected"
        except asyncio.TimeoutError:
            self.unavailable = True
            self.stop = "Model call timed out."
        except CodexTurnError as exc:
            self.stop = str(exc)
            self.unavailable = self.stop == "Unable to start Codex CLI."
        except Exception as exc:  # noqa: BLE001 - isolate provider failures
            # Do not leak upstream exception text into the loop's diagnostics.
            self.unavailable = isinstance(exc, (OSError, httpx.NetworkError, httpx.TimeoutException)) or (
                isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {429, 502, 503, 504}
            )
            self.stop = "Model connection or response failed."
        return LLMResponse([{"type": "text", "text": "{}"}], stop_reason="error")


async def turn(goal, inventory, instructions, session, config, tools):
    session.ids.clear()
    return await run_agent_loop(
        json.dumps({"request": goal, "project": inventory}, ensure_ascii=False),
        context=_Context(agent_system_prompt=instructions), llm_client=session,
        model_config=config, tools=tools, save_trajectory=False,
        governance=GovernanceConfig(max_iterations=session.turns - session.calls, permission_mode="read_only"),
    )
