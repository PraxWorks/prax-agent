"""Visible CodeBuddy CN IDE messages. No account settings, unindexed chats or backups."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3

from .codex import _json
from .local_history import LocalHistory, timestamp, turn

_USER = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
_ID = re.compile(r"[0-9a-f]{32}")
_DB = "codebuddy-sessions.vscdb"
_ERROR = "CodeBuddy project history unavailable."
_INVALID = (OSError, ValueError, TypeError, RecursionError, AttributeError, KeyError)
_UNAVAILABLE = _INVALID + (sqlite3.Error,)


def _sessions(raw, root):
    # Only deserialize a bounded, privately opened snapshot. Never open the
    # live SQLite file, create sidecars or query other folders' message text.
    if not raw.startswith(b"SQLite format 3\0") or not hasattr(sqlite3.Connection, "deserialize"):
        raise ValueError
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1 << 20)
        db.set_progress_handler(lambda: 1, 2_000_000)
        if db.execute("SELECT type FROM pragma_table_list WHERE name='ItemTable'").fetchall() != [('table',)]:
            raise ValueError
        users = db.execute("""SELECT DISTINCT json_extract(value,'$.userId')
                              FROM ItemTable WHERE key GLOB 'session:*' LIMIT 2""").fetchall()
        if not users:
            return None, []
        user = users[0][0]
        if len(users) != 1 or not isinstance(user, str) or not _USER.fullmatch(user):
            raise ValueError
        rows = db.execute("""
            SELECT key,json_extract(value,'$.conversationId'),json_extract(value,'$.status')
            FROM ItemTable WHERE key GLOB 'session:*' AND json_extract(value,'$.cwd')=?
            ORDER BY json_extract(value,'$.updatedAt') DESC LIMIT 48""", (str(root),)).fetchall()
        return user, [(cid, state) for key, cid, state in rows
                      if isinstance(cid, str) and _ID.fullmatch(cid) and key == "session:" + cid]
    finally:
        db.close()


def _visible(row):
    return (isinstance(row, dict) and not any(row.get(k) for k in
            ("hidden", "isHidden", "isInternal", "isSystem", "isSummary", "deleted", "moderation",
             "parentConversationId", "agentId", "toolCallId", "tool_calls", "toolCalls")))


def _text(record, role):
    if not _visible(record) or record.get("role") != role or record.get("phase") not in (None, "final_answer"):
        return ""
    message = _json(record["message"])
    if (not _visible(message) or message.get("role", role) != role
            or message.get("phase") not in (None, "final_answer")):
        return ""
    content = message.get("content")
    if isinstance(content, list):
        if any(not _visible(p) or p.get("type") in ("tool-call", "tool-result") for p in content):
            return ""
        content = "\n".join(p["text"] for p in content if p.get("type") == "text")
    if not isinstance(content, str):
        return ""
    if re.search(r"<\s*/?(?:system|tool|reason|think|instructions?)", content, re.IGNORECASE):
        return ""
    if role == "user" and "<user_query>" in content:
        # IDE prompts may include file context before the visible question.
        queries = re.findall(r"<user_query>(.*?)</user_query>", content, flags=re.DOTALL)
        if len(queries) != 1:
            return ""
        content = queries[0]
    if re.search(r"<\s*/?(?:environment|assistant|context|additional_data|user_query)", content, re.IGNORECASE):
        return ""
    return content.strip()


def _present(source, directory, names):
    with source._dir(directory) as fd:
        for name in names:
            try:
                os.stat(name, dir_fd=fd, follow_symlinks=False)
                return True
            except FileNotFoundError:
                pass
    return False


class CodeBuddyHistory(LocalHistory):
    def _conversation(self, directory, state):
        if _present(self, directory, (".hidden",)):
            return [], False
        index = self.read(directory / "index.json", limit=2 << 20)
        info = _json(index)
        if not _visible(info) or info.get("conversationId", directory.name) != directory.name:
            return [], False
        messages = {}
        for item in info["messages"]:
            key = item["id"]
            if key in messages:
                raise ValueError
            messages[key] = item
        turns = []
        requests = info["requests"]
        busy = state not in ("Completed", "Canceled", "Failed")
        for request in requests[-48:]:
            step = request.get("state")
            finished = step in ("completed", "finished", "success", "done")
            running = not finished and step not in ("failed", "canceled", "interrupted")
            busy |= running
            ids = request["messages"]
            if not _visible(request) or not isinstance(ids, list) or not ids:
                continue
            first, last = messages[ids[0]], messages[ids[-1]]
            if not _visible(first) or first.get("role") != "user" or not _ID.fullmatch(ids[0]):
                continue
            if first.get("type") != "text" or first.get("isComplete") is not True:
                continue
            record = _json(self.read(directory / "messages" / (ids[0] + ".json"), limit=512 << 10))
            if record.get("id") != ids[0] or record.get("conversationId", directory.name) != directory.name:
                continue
            user, at = _text(record, "user"), timestamp(record.get("createTime"))
            if not user or not at:
                continue
            reply = ""
            if (finished and _visible(last) and last.get("role") == "assistant"
                    and last.get("type") == "text" and last.get("isComplete") is True
                    and _ID.fullmatch(ids[-1])):
                answer = _json(self.read(directory / "messages" / (ids[-1] + ".json"), limit=1 << 20))
                if answer.get("id") == ids[-1] and answer.get("conversationId", directory.name) == directory.name:
                    reply = _text(answer, "assistant")
            status = "inProgress" if running else "completed" if reply else "interrupted"
            turns.append(turn(user, reply, at, status=status))
        if self.read(directory / "index.json", limit=2 << 20) != index or _present(self, directory, (".hidden",)):
            return [], False
        return sorted(turns, key=lambda t: t["startedAt"]), busy

    def scan(self):
        support = self.home / "Library/Application Support"
        db = support / "CodeBuddy CN" / _DB
        data = support / "CodeBuddyExtension/Data"
        try:
            if not self.files(db.parent, _DB):
                return
            sidecars = (_DB + "-wal", _DB + "-journal")
            if _present(self, db.parent, sidecars):
                raise ValueError
            snapshot = self.read(db, limit=4 << 20)
            user, rows = _sessions(snapshot, self.root)
            if not rows:
                return
            owners = [p.name for p in self.files(data, limit=20000) if _USER.fullmatch(p.name)]
            if owners != [user]:
                raise ValueError
            # CodeBuddy's bucket name is a lookup hint only. The exact cwd
            # and conversation ID above are required even if the hash matches.
            bucket = hashlib.md5(os.fsencode(self.root), usedforsecurity=False).hexdigest()
            project = data / user / "CodeBuddyIDE" / user / "history" / bucket
            listing = self.read(project / "index.json", limit=2 << 20)
            visible = {c["id"] for c in _json(listing)["conversations"]
                       if _visible(c) and c.get("type") == "chat"}
            result = []
            for cid, state in rows:
                if cid not in visible:
                    continue
                try:
                    turns, busy = self._conversation(project / cid, state)
                except _INVALID:
                    continue
                if turns:
                    result.append((cid, turns, busy))
            if (self.read(db, limit=4 << 20) != snapshot or _present(self, db.parent, sidecars)
                    or self.read(project / "index.json", limit=2 << 20) != listing):
                raise ValueError
            yield from result
        except _UNAVAILABLE:
            raise RuntimeError(_ERROR) from None
