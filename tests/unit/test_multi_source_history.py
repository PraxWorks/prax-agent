"""Verify cross-source selection, not a prompt keyword matcher or an id chosen by the operator."""

from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prax.investigation.claude_history import ClaudeHistory
from prax.investigation.conversation_handoff import (
    _messages,
    recover_conversation,
    saved_handoff,
)
from prax.investigation.local_history import LocalHistory, timestamp, turn


class Other(LocalHistory):
    def scan(self):
        yield "collision", [turn("fix icons", "unrelated answer", 1738888888)], False


class Offline(LocalHistory):
    def scan(self):
        raise OSError("private fault")


def client(*answers):
    calls = []
    queue = iter(answers)

    async def complete(*, messages, tools, **kw):
        assert tools == []
        calls.append(messages[0])
        return SimpleNamespace(stop_reason="end_turn", text=json.dumps(next(queue)))

    return SimpleNamespace(factory=lambda **kw: SimpleNamespace(complete=complete), calls=calls)


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "demo project"
    root.mkdir()
    home = tmp_path / "home"
    directory = home / ".claude/projects" / re.sub(r"[^a-zA-Z0-9]", "-", str(root.resolve()))
    directory.mkdir(parents=True)
    path = directory / "collision.jsonl"
    rows = []

    def add(role, text, **flags):
        rows.append(dict(type=role, message={"role": role, "content": text}, cwd=str(root.resolve()),
                         sessionId=path.stem, timestamp=1700000000 + len(rows), **flags))
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    add("user", "offline edits vanish\napi_key=PRIVATE")
    add("assistant", [{"type": "thinking", "thinking": "PRIVATE"},
                      {"type": "tool_use", "input": "PRIVATE"}])
    add("user", [{"type": "tool_result", "content": "PRIVATE"}])
    add("assistant", [{"type": "text", "text": "local cache added"}])
    add("user", "PRIVATE", isMeta=True)
    add("user", "PRIVATE", isSidechain=True)
    add("user", "also test after restart")
    add("assistant", "test pending")
    return SimpleNamespace(root=root.resolve(), home=home, path=path, add=add, rows=rows)


def sources(fixture):
    return {"gemini": Other, "claude": lambda root: ClaudeHistory(root, home=fixture.home)}


def pick(*indices):
    return {"status": "found", "turns": list(indices)}


BRIEF = {"same_task": True, "objective": "retain offline edits", "decisions": ["test after restart"],
             "reported_done": ["local cache added"], "remaining": ["restart test"], "checks": []}


async def recover(fixture, model, providers=None, **kw):
    return await recover_conversation(
        root=fixture.root, goal="continue offline persistence", journal=Mock(), progress=Mock(),
        transports=providers or sources(fixture), factory=model.factory, **kw)


@pytest.mark.asyncio
async def test_blind_cross_tool_choice_then_same_thread_followup(fixture):
    model = client(pick(3), BRIEF)
    result = await recover(fixture, model)
    assert result["provider"] == "claude" and result["turn_count"] == 2
    menu, handoff = model.calls
    assert [row["request"] for row in menu["index"]] == [
        "fix icons", "also test after restart", "offline edits vanish"]
    assert "claude" not in str(menu) and "gemini" not in str(menu)
    assert menu["index"][0]["thread"] != menu["index"][1]["thread"]
    assert "test pending" in str(handoff) and "local cache added" in str(handoff)
    assert "unrelated answer" not in str(handoff)
    for fragment in ("collision", "PRIVATE", str(fixture.root)):
        assert fragment not in str((result, model.calls))


@pytest.mark.asyncio
async def test_cross_provider_ids_never_merge(fixture):
    model = client(pick(1, 3))
    result = await recover(fixture, model)
    assert result["status"] == "ambiguous" and len(model.calls) == 1


@pytest.mark.asyncio
async def test_explicit_source_is_restrictive(fixture):
    never = Mock(side_effect=AssertionError)
    result = await recover(fixture, client(pick(2), BRIEF), dict(sources(fixture), gemini=never),
                           source="claude")
    assert result["provider"] == "claude"
    never.assert_not_called()
    with pytest.raises(ValueError):
        await recover(fixture, client(), source="../other")


@pytest.mark.asyncio
async def test_unreadable_source_prevents_automatic_writes(fixture):
    providers = dict(sources(fixture), gemini=Offline)
    blocked = await recover(fixture, client(), providers)
    assert blocked == {"status": "unavailable", "unavailable": ["gemini"]}
    result = await recover(fixture, client(pick(2), BRIEF), providers, read_only=True)
    assert result["unavailable"] == ["gemini"] and result["status"] == "found"


@pytest.mark.asyncio
async def test_busy_conversation_never_replayed(fixture):
    fixture.add("user", "please run one last test")
    result = await recover(fixture, client(pick(2)))
    assert result["status"] == "active"


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["wrong_root", "wrong_id", "symlink", "hardlink", "writable"])
async def test_project_and_file_isolation(fixture, change):
    path = fixture.path
    if change in ("wrong_root", "wrong_id"):
        row = fixture.rows[0]
        row["cwd" if change == "wrong_root" else "sessionId"] = "another"
        path.write_text("\n".join(map(json.dumps, fixture.rows)))
    elif change == "symlink":
        path.symlink_to(path.rename(fixture.home / "other"))
    elif change == "hardlink":
        os.link(path, fixture.home / "other")
    else:
        path.chmod(0o666)
    async with ClaudeHistory(fixture.root, home=fixture.home) as history:
        assert await history.list_threads() == []


@pytest.mark.asyncio
async def test_no_access_outside_lifetime_or_to_other_folders(fixture):
    source = ClaudeHistory(fixture.root, home=fixture.home)
    with pytest.raises(RuntimeError):
        await source.list_threads()
    async with source:
        [thread] = await source.list_threads()
        [latest] = await source.turns(thread["id"], limit=1, summary=True)
        assert _messages(latest) == ("also test after restart", "test pending")
        with pytest.raises(ValueError):
            source.read(fixture.home / ".." / "anything")
        with pytest.raises(ValueError):
            source.read(fixture.path, limit=2)
    with pytest.raises(ValueError):
        await source.turns(thread["id"])


def test_timestamp_formats():
    assert timestamp("2026-01-01T00:00:00Z") == timestamp(1767225600000) == 1767225600
    assert timestamp("invalid") == timestamp(float("inf")) == timestamp(True) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("change,status", [("disappear", "changed"), ("resume", "active"), ("finish", "changed")])
async def test_revalidate_after_handoff_for_writes(fixture, change, status):
    model = client(pick(3), BRIEF)
    original = model.factory

    def respond(**kwargs):
        if model.calls:
            if change == "disappear":
                fixture.path.unlink()
            else:
                fixture.add("user", "wait, scope changed")
                if change == "finish":
                    fixture.add("assistant", "updated")
        return original(**kwargs)

    model.factory = respond
    assert await recover(fixture, model) == {"status": status, "provider": "claude"}


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [0, 1])
async def test_only_interrupted_decision_is_retried(fixture, interrupted):
    model = client(pick(3), BRIEF)
    original = model.factory
    calls = []

    def unreliable(**kwargs):
        calls.append(kwargs)
        if len(calls) == interrupted + 1:
            raise TimeoutError
        return original(**kwargs)

    model.factory = unreliable
    assert (await recover(fixture, model))["status"] == "found"
    assert len(calls) == 3 and calls[interrupted] == calls[interrupted + 1]


def test_restore_only_validated_summary_fields():
    prior = dict(BRIEF, status="found", provider="claude", network=True, request_excerpt="unrelated")
    restored = saved_handoff(prior)
    assert restored["provider"] == "claude" and restored["objective"] == BRIEF["objective"]
    assert "network" not in restored and "unrelated" not in str(restored)
    for change in ({"status": "missing"}, {"remaining": "wrong type"}, {"provider": "unknown"}):
        assert saved_handoff(dict(prior, **change)) is None
