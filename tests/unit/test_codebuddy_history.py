"""Offline CodeBuddy IDE fixtures. No live application or account required."""

import asyncio
import hashlib
import json
import os
import sqlite3
from types import SimpleNamespace

import pytest

from prax.investigation.codebuddy_history import CodeBuddyHistory
from prax.investigation.conversation_handoff import _messages

pytestmark = pytest.mark.skipif(not hasattr(sqlite3.Connection, "deserialize"), reason="SQLite snapshot API required")
OWNER = "12345678-1234-1234-1234-123456789012"
OTHER = "12345678-1234-1234-1234-123456789013"
CHAT, ASK, REPLY, TOOL = ("a" * 32, "b" * 32, "c" * 32, "d" * 32)


def put(path, data):
    path.write_text(json.dumps(data))


def session(f, key=CHAT, *, user=OWNER, cwd=None, status="Completed"):
    with sqlite3.connect(f.db) as db:
        db.execute("CREATE TABLE IF NOT EXISTS ItemTable(key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT OR REPLACE INTO ItemTable VALUES (?,?)", ("session:" + key, json.dumps({
            "conversationId": key, "userId": user, "cwd": str(cwd or f.root),
            "status": status, "updatedAt": 1753000000000, "title": "PRIVATE_TITLE"})))


@pytest.fixture()
def f(tmp_path):
    root = (tmp_path / "root").resolve()
    root.mkdir()
    base = tmp_path / "Library/Application Support"
    db = base / "CodeBuddy CN/codebuddy-sessions.vscdb"
    db.parent.mkdir(parents=True)
    data = base / "CodeBuddyExtension/Data"
    project = data / OWNER / "CodeBuddyIDE" / OWNER / "history" / hashlib.md5(os.fsencode(root)).hexdigest()
    folder = project / CHAT
    files = folder / "messages"
    files.mkdir(parents=True)
    listing = {"conversations": [{"id": CHAT, "type": "chat", "name": "PRIVATE_NAME"}]}
    put(project / "index.json", listing)
    index = {"conversationId": CHAT, "requests": [{"messages": [ASK, TOOL, REPLY], "state": "completed"}],
             "messages": [{"id": key, "role": role, "type": "text", "isComplete": True}
                          for key, role in [(ASK, "user"), (TOOL, "tool"), (REPLY, "assistant")]]}
    put(folder / "index.json", index)
    for key, role, content in [(ASK, "user", "<context>PRIVATE</context><user_query>题目</user_query>"),
                               (REPLY, "assistant", [{"type": "reasoning", "text": "PRIVATE"},
                                                     {"type": "text", "text": "公开回答"}])]:
        put(files / (key + ".json"), {"id": key, "role": role, "createTime": 1753000000000,
            "message": json.dumps({"role": role, "content": content})})
    result = SimpleNamespace(root=root, db=db, data=data, project=project, folder=folder, listing=listing, index=index,
                             files=files, reader=CodeBuddyHistory(root, home=tmp_path))
    session(result)
    return result


async def read(f):
    async with f.reader as h:
        rows = await h.list_threads()
        if not rows:
            return [], []
        assert len(rows) == 1
        return rows, await h.turns(rows[0]["id"], summary=True, limit=48)


def test_public_display_only(f, monkeypatch):
    before = f.reader.read
    def guarded(path, **kwargs):
        assert path.name != TOOL + ".json"
        return before(path, **kwargs)
    monkeypatch.setattr(f.reader, "read", guarded)
    rows, turns = asyncio.run(read(f))
    assert _messages(turns[0]) == ("题目", "公开回答")
    assert rows[0]["status"]["type"] == "idle" and turns[0]["startedAt"] == 1753000000
    assert "PRIVATE" not in str((rows, turns))
    with pytest.raises(ValueError):
        asyncio.run(f.reader.turns(CHAT))


@pytest.mark.parametrize("bad", ["sibling", "subfolder", "alias", "hidden", "marker", "unknown", "invalid_range"])
def test_exact_project_and_visible_chat_only(f, bad):
    if bad in ("sibling", "subfolder", "alias"):
        cwd = {"sibling": f.root.with_name("root2"), "subfolder": f.root / "src",
               "alias": str(f.root) + "/../root"}[bad]
        session(f, cwd=cwd)
    elif bad == "hidden":
        f.listing["conversations"][0]["hidden"] = True
        put(f.project / "index.json", f.listing)
    elif bad == "marker":
        (f.folder / ".hidden").touch()
    elif bad == "unknown":
        session(f, key="../" + CHAT)
        session(f, cwd=f.root.parent)
    else:
        f.index["requests"][0]["messages"][0] = "../../x"
        put(f.folder / "index.json", f.index)
    assert asyncio.run(read(f)) == ([], [])


@pytest.mark.parametrize("unsafe", ["link", "hardlink", "oversize", "writable", "directory", "wrong_role"])
def test_reject_unsafe_message(f, unsafe):
    path = f.files / (ASK + ".json")
    if unsafe in {"link", "hardlink"}:
        other = path.rename(f.files / "other.json")
        (os.link if unsafe == "hardlink" else os.symlink)(other, path)
    elif unsafe == "oversize":
        path.write_bytes(b"x" * 524289)
    elif unsafe == "writable":
        path.chmod(0o666)
    elif unsafe == "directory":
        parent = f.files.rename(f.folder / "old")
        f.files.symlink_to(parent)
    else:
        record = json.loads(path.read_text())
        record["role"] = "system"
        put(path, record)
    assert asyncio.run(read(f)) == ([], [])


@pytest.mark.parametrize("risk", ["user", "owner", "sqlite", "wal"])
def test_ambiguous_or_unstable_source(f, risk):
    if risk == "user":
        session(f, key="e" * 32, user=OTHER, cwd=f.root.parent)
    elif risk == "owner":
        (f.data / OTHER).mkdir()
    elif risk == "sqlite":
        f.db.write_bytes(b"invalid")
    else:
        f.db.with_name(f.db.name + "-wal").touch()
    with pytest.raises(RuntimeError) as err:
        asyncio.run(read(f))
    assert OWNER not in str(err.value) and OTHER not in str(err.value)


@pytest.mark.parametrize("source", ["session", "request"])
def test_activity(f, source):
    if source == "session":
        session(f, status="Running")
    else:
        f.index["requests"][0]["state"] = "running"
        put(f.folder / "index.json", f.index)
    rows, turns = asyncio.run(read(f))
    assert rows[0]["status"]["type"] == "active"
    if source == "request":
        assert turns[0]["status"] == "inProgress" and _messages(turns[0]) == ("题目", "")


def test_tool_intermediate_cannot_be_a_final_answer(f):
    path = f.files / (REPLY + ".json")
    item = json.loads(path.read_text())
    item["message"] = json.dumps({"role": "assistant", "content": [
        {"type": "text", "text": "PRIVATE"}, {"type": "tool-call", "args": {"text": "PRIVATE"}}]})
    put(path, item)
    _, turns = asyncio.run(read(f))
    assert _messages(turns[0]) == ("题目", "")


@pytest.mark.parametrize("field, value", [
    ("phase", "commentary"), ("hidden", True), ("conversationId", "e" * 32),
])
def test_nonpublic_or_unrelated_reply_is_ignored(f, field, value):
    path = f.files / (REPLY + ".json")
    item = json.loads(path.read_text())
    item[field] = value
    put(path, item)
    _, turns = asyncio.run(read(f))
    assert _messages(turns[0]) == ("题目", "")


def test_not_a_user_prompt(f):
    path = f.files / (ASK + ".json")
    item = json.loads(path.read_text())
    item["message"] = json.dumps({"role": "user", "content": "<system><user_query>question</user_query></system>"})
    put(path, item)
    assert asyncio.run(read(f)) == ([], [])
