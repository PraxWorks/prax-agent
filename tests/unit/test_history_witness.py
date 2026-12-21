"""Synthetic, process-local evidence. Never open a real provider or call a model."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from prax.investigation.conversation_handoff import recover_conversation
from prax.investigation.local_history import turn

_ID = "provider-private-thread"
_AT = 1700000000
_BRIEF = {"same_task": True, "objective": "保留离线修改", "decisions": ["本地保存"],
          "reported_done": [], "remaining": [], "checks": []}


class Provider:
    def __init__(self, f, root):
        self.f = f
        self.root = root

    async def __aenter__(self):
        self.f.opened.append(self.root)
        return self

    async def __aexit__(self, *_):
        self.f.closed += 1

    async def list_threads(self, archived=False):
        f = self.f
        f.listed.append(archived)
        if f.unavailable:
            raise OSError("private-provider-detail")
        return deepcopy(f.threads) if archived == f.archive else []

    async def turns(self, thread_id, *, limit, summary):
        assert (limit, summary) == (48, True)
        self.f.requested.append(thread_id)
        rows = self.f.rows[thread_id]
        if isinstance(rows, Exception):
            raise rows
        return deepcopy(rows)


@pytest.fixture
def f(tmp_path):
    root = (tmp_path / "example-project").resolve()
    root.mkdir()
    anchor = turn("保留离线修改", "修改保存在本地", _AT)
    anchor["id"] = "private-anchor-id"
    anchor["items"].extend([
        {"type": "commandExecution", "aggregatedOutput": "private-log"},
        {"type": "reasoning", "text": "private-thinking"},
        {"type": "agentMessage", "phase": "commentary", "text": "private-progress"},
        {"type": "agentMessage", "text": "private-hidden", "moderation": {"display": {"mode": "hide"}}},
    ])
    return SimpleNamespace(
        root=root, archive=False, opened=[], closed=0, listed=[], requested=[],
        keys=[], events=[], progress=[], calls=[], unavailable=False,
        threads=[{"id": _ID, "cwd": str(root), "status": {"type": "idle"}, "updatedAt": _AT+5}],
        rows={_ID: [turn("换一种字体", "unrelated reply", _AT+5),
                    turn("更正，仅存本机", "取消同步", _AT+2), anchor]},
    )


async def locate(f, *, selected=(3, 2), valid=True, transports=None, read_only=True):
    answers = iter([{"status": "found", "turns": list(selected)}, dict(_BRIEF, same_task=valid)])

    async def complete(*, messages, tools, **kwargs):
        f.calls.append(messages[0])
        assert not tools
        return SimpleNamespace(stop_reason="end_turn", text=json.dumps(next(answers)))

    return await recover_conversation(
        root=f.root, goal="找一下之前的离线修改", read_only=read_only,
        transports=transports or {"codex": lambda root: Provider(f, root)},
        journal=SimpleNamespace(record=lambda step, output: f.events.append((step, output))),
        progress=SimpleNamespace(phase=f.progress.append),
        factory=lambda **kw: SimpleNamespace(complete=complete),
        on_history_check=f.keys.append,
    )


@pytest.mark.parametrize("archive", [True, False])
def test_fresh_check_bound_to_project_and_exact_selection(f, archive):
    f.archive = archive
    result = asyncio.run(locate(f))
    assert result["status"] == "found" and result["turn_count"] == 2
    assert "request_excerpt" not in result
    assert f.root.name in " ".join(f.progress)
    assert len(f.keys) == 1
    check, = f.keys
    before = deepcopy(f.events)
    first = check()
    assert first == {"at": result["at"], "kind": "historical_conversation", "turns": [
        {"at": result["turn_times"][0], "user": "保留离线修改", "reply": "修改保存在本地"},
        {"at": result["turn_times"][1], "user": "更正，仅存本机", "reply": "取消同步"},
    ]}
    other = check()
    assert first == other and first is not other
    first["turns"][0]["user"] = "mutated"
    assert check() == other
    assert f.listed == ([False] if archive else []) + [archive] * 4
    assert f.opened == [f.root] * len(f.listed) and f.closed == len(f.opened)
    assert f.events == before and len(f.calls) == 2
    assert "修改保存在本地" not in str(f.events)
    for forbidden in ("private", str(f.root.parent), "unrelated reply"):
        assert forbidden not in str((f.calls, result, other, f.events, f.progress))


@pytest.mark.asyncio
async def test_synchronous_check_inside_running_loop_reads_original_transport_only(f):
    alternate = deepcopy(f)
    alternate.rows[_ID] = [turn("other project concern", "wrong source", _AT-1)]
    transports = {"claude": lambda root: Provider(f, root), "gemini": lambda root: Provider(alternate, root)}
    result = await locate(f, selected=[3], transports=transports)
    assert result["provider"] == "claude"
    transports["claude"] = transports["gemini"]
    before = len(alternate.opened)
    reply = f.keys[0]()
    assert len(reply["turns"]) == 1 and reply["turns"][0]["user"] == "保留离线修改"
    assert len(alternate.opened) == before and len(f.opened) == 2


@pytest.mark.parametrize("change", ["user", "reply", "unselected", "added", "removed", "missing",
                                     "offline", "failed", "active", "new_tool", "changed_project",
                                     "updated", "archive", "renamed", "duplicate"])
def test_any_stale_or_ambiguous_witness_fails_closed(f, change):
    assert asyncio.run(locate(f))["status"] == "found"
    check = f.keys[0]
    assert check()["turns"]
    rows = f.rows[_ID]
    thread = f.threads[0]
    if change == "user":
        rows[-1]["items"][0]["content"][0]["text"] = "new"
    elif change == "reply":
        rows[-1]["items"][1]["text"] = "new"
    elif change == "unselected":
        rows[0]["items"][1]["text"] = "unrelated changed"
    elif change == "added":
        rows.insert(0, turn("later", "answer", _AT+9))
    elif change == "removed":
        rows.pop()
    elif change == "missing":
        f.threads.clear()
    elif change == "offline":
        f.unavailable = True
    elif change == "failed":
        f.rows[_ID] = OSError("private-transport-detail")
    elif change == "active":
        thread["status"]["type"] = "active"
    elif change == "new_tool":
        rows.insert(0, {"items": [], "status": "inProgress"})
    elif change == "changed_project":
        thread["cwd"] = str(f.root.parent)
    elif change == "updated":
        thread["updatedAt"] += 1
    elif change == "archive":
        f.archive = True
    elif change == "renamed":
        f.root.rename(f.root.with_name("moved"))
        f.root.mkdir()
    else:
        f.threads.append(deepcopy(thread))
    with pytest.raises(RuntimeError) as exc:
        check()
    assert "private" not in str(exc.value) and str(f.root) not in str(exc.value)
    assert f.closed == len(f.opened)


def test_redaction_and_change_beyond_visible_limit(f):
    anchor = f.rows[_ID][-1]
    anchor["items"][1]["text"] = ("回答 " + _ID + " private-anchor-id /tmp/private-path src/private-path.py"
                                   "\ntoken=private-secret\n" + "z" * 2000)
    result = asyncio.run(locate(f, selected=[3, 3]))
    assert result["turn_count"] == 1
    check = f.keys[0]
    reply = check()["turns"][0]["reply"]
    assert "回答" in reply and "private" not in reply and len(reply) <= 900
    anchor["items"][1]["text"] += "new ending"
    with pytest.raises(RuntimeError):
        check()


def test_equal_seconds_use_chosen_position_not_timestamp(f):
    f.rows[_ID][1]["startedAt"] = _AT
    asyncio.run(locate(f, selected=[3]))
    assert [r["user"] for r in f.keys[0]()["turns"]] == ["保留离线修改"]


@pytest.mark.parametrize("condition", ["busy", "unavailable", "rejected"])
def test_no_check_registered_for_unavailable_or_unconfirmed_matches(f, condition):
    if condition == "busy":
        f.threads[0]["status"]["type"] = "active"
    if condition == "unavailable":
        f.unavailable = True
    result = asyncio.run(locate(f, valid=condition != "rejected"))
    assert result["status"] != "found" and not f.keys


def test_witness_requires_a_valid_anchor_time(f):
    f.threads[0].pop("updatedAt")
    f.rows[_ID][-1].pop("startedAt")
    assert asyncio.run(locate(f))["status"] == "unavailable"
    assert f.keys == []


def test_existing_execution_gate_and_later_check_use_separate_reads(f):
    brief = asyncio.run(locate(f, read_only=False))
    assert brief["status"] == "found" and len(f.listed) == 2
    assert len(f.keys[0]()["turns"]) == 2 and len(f.listed) == 3
