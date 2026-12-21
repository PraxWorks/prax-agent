"""Current user's Claude Code project transcripts, excluding subagents and tool traffic."""

from __future__ import annotations

import re

from .codex import _json
from .local_history import LocalHistory, timestamp, turn


def _visible_text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(p["text"] for p in content if isinstance(p, dict)
                     and p.get("type") == "text" and isinstance(p.get("text"), str)).strip()


def _conversation(data, root, key):
    turns, user, started = [], "", 0.0
    for line in data.splitlines():
        if not line.strip():
            continue
        row = _json(line)
        if not isinstance(row, dict) or row.get("isSidechain"):
            continue
        role = row.get("type")
        if row.get("isCompactSummary") or row.get("subtype") == "compact_boundary":
            user = ""
            continue
        if role not in ("user", "assistant"):
            continue
        msg = row.get("message")
        if not isinstance(msg, dict) or msg.get("role") != role:
            user = ""
            continue
        parts = msg.get("content")
        blocks = [p for p in parts if isinstance(p, dict)] if isinstance(parts, list) else []
        # A tool response is part of the same request even when marked as metadata.
        result = role == "user" and (row.get("toolUseResult") is not None or
                                     any(p.get("type") == "tool_result" for p in blocks))
        if row.get("isMeta") and not result:
            user = ""
            continue
        # Encoded directory names collide. Only exact, recorded working directories count.
        if row.get("cwd") != root or row.get("sessionId", key) != key:
            return [], False
        if result:
            if user:
                turns[-1] = turn(user, "", started, status="inProgress")
            continue
        text = _visible_text(msg)
        if role == "user":
            # Local commands and synthetic prompts own any reply that follows.
            if not text or text.startswith("<") or re.match(r"^/[\w:-]+(?:\s|$)", text):
                user = ""
                continue
            if turns and turns[-1]["status"] == "inProgress":
                turns[-1]["status"] = "interrupted"
            user, started = text, timestamp(row.get("timestamp"))
            turns.append(turn(user, "", started, status="inProgress"))
        elif user:
            stop = msg.get("stop_reason", "end_turn")
            invoking = any(p.get("type") in {"tool_use", "server_tool_use"} for p in blocks)
            if row.get("isApiErrorMessage"):
                turns[-1] = turn(user, "", started, status="failed")
            elif text and not invoking and stop in ("end_turn", "stop_sequence", "max_tokens"):
                state = "interrupted" if stop == "max_tokens" else "completed"
                turns[-1] = turn(user, text, started, model=msg.get("model"), status=state)
            else:
                # A later tool invocation invalidates a provisional text block.
                turns[-1] = turn(user, "", started, status="inProgress")
    return turns, bool(turns) and turns[-1]["status"] == "inProgress"


class ClaudeHistory(LocalHistory):
    def scan(self):
        slug = re.sub(r"[^a-zA-Z0-9]", "-", str(self.root))
        folder = self.home / ".claude" / "projects" / slug
        for path in self.files(folder, "*.jsonl", limit=48):
            turns, busy = _conversation(self.read(path), str(self.root), path.stem)
            if turns:
                yield path.stem, turns, busy
