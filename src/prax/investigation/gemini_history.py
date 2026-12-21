"""Read project-bound Gemini CLI session recordings, never shell or prompt logs."""

from __future__ import annotations

import hashlib
import re
from itertools import chain

from .codex import _json
from .local_history import LocalHistory, timestamp, turn


def _messages(raw, project_hash, *, legacy):
    # Gemini CLI appends revisions. A rewind removes the target itself as well.
    if raw.count(b"\n") > 50_000:
        raise ValueError("Too many Gemini records")
    records = iter([raw] if legacy else raw.splitlines())
    meta = _json(next(records, b"{}"))
    if (not isinstance(meta, dict) or meta.get("projectHash") != project_hash
            or meta.get("kind") not in (None, "main") or meta.get("subagentMetadata")
            or not isinstance(meta.get("sessionId"), str) or not meta["sessionId"]):
        return []
    messages = {}
    for entry in chain([meta], (_json(line) for line in records if line.strip())):
        if not isinstance(entry, dict):
            raise TypeError("Invalid Gemini record")
        if "$rewindTo" in entry:
            while messages and messages.popitem()[0] != entry["$rewindTo"]:
                pass
        elif "$patch" in entry:
            patch = entry["$patch"]
            for change in [patch, *patch.get("updates", [])]:
                if "content" in change and change["id"] in messages:
                    messages[change["id"]]["content"] = change["content"]
            for key in patch.get("removeIds", []):
                messages.pop(key, None)
            for key in patch.get("orderIds", []):
                if key in messages:
                    messages[key] = messages.pop(key)
        elif "id" in entry:
            messages[entry["id"]] = entry
        else:
            update = entry.get("$set", entry)
            if any(update.get(k, meta.get(k)) != meta.get(k) for k in ("sessionId", "projectHash", "kind")):
                return []
            if "messages" in update:
                messages = {m["id"]: m for m in update["messages"]}
    return messages.values()


def _text(content):
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        content = [content]
    return "\n".join(part if isinstance(part, str) else part["text"] for part in content
                     if isinstance(part, str) or (isinstance(part, dict) and set(part) == {"text"}
                                                  and isinstance(part["text"], str))).strip()


def _turns(messages):
    turns = []
    user = ""
    for message in messages:
        role = message.get("type")
        hidden = message.get("hidden") or message.get("thought")
        content = message.get("content")
        if role == "user":
            # The CLI also records function results as user messages.
            parts = content if isinstance(content, list) else [content]
            if any(isinstance(part, dict) and "functionResponse" in part for part in parts):
                continue
            user = "" if hidden else _text(message.get("displayContent", content))
            if not user or user.startswith(("<", "/", "?")):
                user = ""
                continue
            if turns and turns[-1]["status"] == "inProgress":
                turns[-1]["status"] = "interrupted"
            at = timestamp(message.get("timestamp"))
            turns.append(turn(user, "", at, status="inProgress"))
        elif role == "gemini" and user:
            reply = "" if hidden or message.get("toolCalls") else _text(content)
            model = message.get("model")
            if not isinstance(model, str) or not re.fullmatch(r"[\w.:-]{1,100}", model):
                model = ""
            turns[-1] = turn(user, reply, at, model=model,
                             status="completed" if reply else "inProgress")
    return turns


class GeminiHistory(LocalHistory):
    def _directory(self, digest):
        base = self.home / ".gemini"
        project = str(self.root)
        try:
            registry = _json(self.read(base / "projects.json", limit=1 << 20))
            slug = registry["projects"].get(project)
        except FileNotFoundError:
            slug = None
        # Older releases used the SHA-256 of the absolute root as the directory.
        # Never use a basename guess. Every file must also match projectHash.
        if slug is None:
            slug = digest
        if not isinstance(slug, str) or not re.fullmatch(r"[\w-][\w.-]{0,254}", slug):
            return None
        directory = base / "tmp" / slug
        try:
            marker = self.read(directory / ".project_root", limit=4096).decode().rstrip("\r\n")
        except FileNotFoundError:
            return directory if slug == digest else None
        return directory if marker == project else None

    def scan(self):
        digest = hashlib.sha256(str(self.root).encode()).hexdigest()
        directory = self._directory(digest)
        if directory is None:
            return
        paths = self.files(directory / "chats", "session-*.json*", limit=100)
        migrated = {path.stem for path in paths if path.suffix == ".jsonl"}
        for path in paths:
            if path.suffix != ".jsonl" and (path.suffix != ".json" or path.stem in migrated):
                continue
            turns = _turns(_messages(self.read(path), digest, legacy=path.suffix == ".json"))
            if turns:
                yield path.stem, turns, turns[-1]["status"] == "inProgress"
