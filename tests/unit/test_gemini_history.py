"""Offline Gemini CLI fixtures. Never inspect a developer's sessions."""

import hashlib
import json

import pytest

from prax.investigation.conversation_handoff import _messages
from prax.investigation.gemini_history import GeminiHistory


@pytest.fixture
def session(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    home = tmp_path / "home"
    project = home / ".gemini" / "tmp" / "repo"
    chats = project / "chats"
    chats.mkdir(parents=True)
    (home / ".gemini/projects.json").write_text(json.dumps({"projects": {str(root.resolve()): "repo"}}))
    (project / ".project_root").write_text(str(root.resolve()))
    header = {"sessionId": "abcd1234", "projectHash": hashlib.sha256(str(root.resolve()).encode()).hexdigest()}
    return GeminiHistory(root, home=home), chats / "session-2026-12-17T09-15-abcd1234.jsonl", header


def write(path, *events):
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


USER = {"id": "u", "type": "user", "content": [{"text": "question"}], "timestamp": "2026-01-01T00:00:00Z"}
ANSWER = {"id": "a", "type": "gemini", "content": "reply", "model": "gemini-3-pro-preview"}


@pytest.mark.asyncio
async def test_public_text_only_and_most_recent_first(session):
    source, path, header = session
    write(path, header, {"id": "s", "type": "system", "content": "PRIVATE"},
          dict(USER, displayContent=[{"text": "shown"}], content="PRIVATE"),
          dict(ANSWER, id="tool", toolCalls=[{"result": "PRIVATE"}], content="PRIVATE"),
          dict(USER, id="response", content=[{"functionResponse": {"text": "PRIVATE"}}]),
          dict(ANSWER, thoughts=[{"subject": "PRIVATE"}],
               content=[{"text": "reply"}, {"thought": True, "text": "PRIVATE"}]),
          dict(USER, id="last", timestamp=1799900000), dict(ANSWER, id="last-reply", content="latest"))
    async with source:
        assert await source.list_threads(archived=True) == []
        [thread] = await source.list_threads()
        assert thread["status"]["type"] == "idle"
        latest, first = await source.turns(thread["id"], summary=True)
        assert _messages(latest) == ("question", "latest")
        assert _messages(first) == ("shown", "reply")
        assert first["model"] == ANSWER["model"] and first["startedAt"] == 1767225600
        assert "PRIVATE" not in str([latest, first])
        with pytest.raises(ValueError):
            await source.turns("unknown")


@pytest.mark.parametrize("scenario", ["marker", "registry", "hash", "subagent", "link", "writable"])
def test_requires_project_binding_and_safe_file(session, scenario):
    source, path, header = session
    if scenario == "marker":
        (path.parent.parent / ".project_root").write_text(str(source.root) + "-other")
    if scenario == "registry":
        (source.home / ".gemini/projects.json").write_text('{"projects":{}}')
    if scenario == "hash":
        header["projectHash"] = "wrong"
    if scenario == "subagent":
        header["kind"] = "subagent"
    if scenario == "link":
        path.symlink_to(source.home / "elsewhere")
    write(path, header, USER, ANSWER)
    if scenario in ("marker", "registry"):
        path.write_text("must not even parse")
    if scenario == "writable":
        path.chmod(0o666)
    assert not list(source.scan())


def test_replay_patches_and_rewind_without_claiming_completion(session):
    source, path, header = session
    write(path, header, USER, ANSWER, {"$patch": {"id": "u", "content": "updated"}},
          {"$rewindTo": "a"}, dict(ANSWER, id="new", toolCalls=[{"id": "unfinished"}]))
    [(_, turns, busy)] = source.scan()
    assert busy and turns[0]["status"] == "inProgress"
    assert _messages(turns[0]) == ("updated", "")


def test_snapshot_migration_and_partial_line(session):
    source, path, header = session
    path.with_suffix(".json").write_text(json.dumps(dict(header, messages=[USER, ANSWER])))
    [(_, turns, busy)] = source.scan()
    assert not busy and _messages(turns[0]) == ("question", "reply")
    write(path, header, {"$set": {"messages": [USER, ANSWER]}},
          {"$patch": {"removeIds": ["a"]}})
    [(_, turns, busy)] = source.scan()
    assert busy and _messages(turns[0]) == ("question", "")
    path.write_text(path.read_text() + '{"id":')
    with pytest.raises(ValueError):
        list(source.scan())


def test_legacy_digest_directory_and_metadata_both_required(session):
    source, path, header = session
    (source.home / ".gemini/projects.json").unlink()
    path.write_text("must not inspect a slug without a mapping")
    chats = source.home / ".gemini/tmp" / header["projectHash"] / "chats"
    chats.mkdir(parents=True)
    legacy = chats / "session-old.json"
    legacy.write_text(json.dumps(dict(header, messages=[USER, ANSWER]), indent=2))
    [(_, turns, busy)] = source.scan()
    assert not busy and _messages(turns[0]) == ("question", "reply")
    legacy.write_text(json.dumps(dict(header, projectHash="other", messages=[USER, ANSWER])))
    assert not list(source.scan())


def test_batch_patch_order(session):
    source, path, header = session
    write(path, header, ANSWER, USER,
          {"$patch": {"updates": [{"id": "a", "content": "edited"}], "orderIds": ["u", "a"]}})
    [(_, turns, busy)] = source.scan()
    assert not busy and _messages(turns[0]) == ("question", "edited")


def test_hidden_and_non_task_prompts_cannot_replace_a_public_answer(session):
    source, path, header = session
    write(path, header, USER, ANSWER, dict(USER, id="slash", content="/help"),
          dict(ANSWER, id="ignored", content="PRIVATE"))
    [(_, turns, busy)] = source.scan()
    assert not busy and _messages(turns[0]) == ("question", "reply")
    write(path, header, USER, dict(ANSWER, hidden=True, content="PRIVATE"))
    [(_, turns, busy)] = source.scan()
    assert busy and "PRIVATE" not in str(turns)
