"""Synthetic conversation handoff. No provider, local sessions or live model."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from prax.investigation.conversation_handoff import recover_codex
from prax.task_routing import plan_task

_GOAL = "找出之前在 Codex 里安排的离线草稿功能，继续开发并验证"
_BRIEF = {"same_task": True, "objective": "离线保存草稿", "decisions": ["仅存本地"],
          "reported_done": ["已分析入口"], "remaining": ["实现保存"], "checks": ["未跑测试"]}
_FOUND = {"status": "found", "turns": [1]}
_MISSING = {"status": "missing", "turns": []}
_ROUTE = {"conversation_source": "codex", "mode": "edit_run", "network": False,
          "summary": "接续草稿功能", "steps": ["检查未完成项", "补齐并验证"], "diagnosis": "none"}


def _turn(user="离线保存草稿", reply="已分析入口", *, at=1, status="completed"):
    return {"startedAt": 1700000000 + at, "status": status, "items": [
        {"type": "userMessage", "content": [{"type": "text", "text": user}]},
        {"type": "agentMessage", "phase": "final_answer", "text": reply},
    ]}


class _Client:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    async def complete(self, *, messages, tools, **kwargs):
        assert tools == []
        self.calls.append(messages[0])
        reply = next(self.replies, None)
        assert reply is not None, "Unexpected model call"
        return SimpleNamespace(stop_reason="end_turn", text=json.dumps(reply))


class _History:
    def __init__(self, root):
        self.root = root
        self.live = {"private-thread": [_turn()]}
        self.archived = {}
        self.active = set()
        self.searches = []
        self.open = False
        self.events = []
        self.progress = []

    async def __aenter__(self):
        assert not self.open
        self.open = True
        return self

    async def __aexit__(self, *_):
        self.open = False

    async def list_threads(self, archived=False):
        self.searches.append(archived)
        self.listed = self.archived if archived else self.live
        return [{"id": key, "name": "整理页面", "status": {"type": "active" if key in self.active else "idle"}}
                for key in self.listed]

    async def turns(self, thread_id, *, limit, summary):
        assert self.open and summary and 0 < limit <= 48
        rows = self.listed[thread_id]
        if isinstance(rows, Exception):
            raise rows
        return rows[:limit]

    def record(self, step, *, output):
        self.events.append((step, output))

    def run(self, *answers):
        self.client = _Client(*answers)

        def transport(root):
            assert root == self.root
            return self

        result = asyncio.run(recover_codex(
            root=self.root, goal=_GOAL, journal=self, progress=SimpleNamespace(phase=self.progress.append),
            transport=transport, factory=lambda **_: self.client,
        ))
        assert not self.open
        return result


@pytest.fixture
def history(tmp_path):
    return _History(tmp_path)


def test_select_by_turn_without_id_and_review_later_correction(history):
    history.live["private-thread"].insert(0, _turn("更正，仅存本地", "已收到", at=2))
    history.live["private-other"] = [_turn("另一个设置页面", "private unrelated reply", at=3)]
    result = history.run({"status": "found", "turns": [3]}, _BRIEF)
    menu, review = history.client.calls
    assert menu["current_request"] == review["current_request"] == _GOAL
    assert [r["row"] for r in menu["index"]] == [1, 2, 3]
    assert "已分析入口" not in str(menu)
    assert "更正，仅存本地" in str(review) and "已分析入口" in str(review)
    assert "另一个设置页面" not in str(review)
    assert "private" not in str([menu, review, result, history.events, history.progress])
    assert result["status"] == "found" and result["provider"] == "codex"
    for name in ("objective", "decisions", "reported_done", "remaining", "checks"):
        assert result[name] == _BRIEF[name]
    assert history.searches == [False, False]  # revalidate before execution
    assert history.events[0][0] == "conversation_search"


def test_archive_only_after_clean_miss(history):
    history.live = {"recent": [_turn("头像样式")]}
    history.archived = {"older": [_turn(status="interrupted")]}
    result = history.run(_MISSING, _FOUND, _BRIEF)
    assert history.searches == [False, True, True] and result["archived"] is True
    assert "interrupted" in str(history.client.calls[-1])


def test_empty_history_does_not_invent_context(history):
    history.live = {}
    assert history.run()["status"] == "missing"
    assert history.searches == [False, True]


@pytest.mark.parametrize("selection", [{"status": "ambiguous", "turns": []}, {"status": "found", "turns": [1, 2]}])
def test_ambiguous_or_mixed_threads_do_not_resume(history, selection):
    history.live["other"] = [_turn("其他页面草稿", at=2)]
    assert history.run(selection)["status"] == "ambiguous"
    assert history.searches == [False]


def test_recovery_can_reject_match(history):
    assert history.run(_FOUND, dict(_BRIEF, same_task=False))["status"] == "ambiguous"


@pytest.mark.parametrize("bad", [{"status": "found", "turns": [99]}, dict(_FOUND, network=True)])
def test_invalid_selector_cannot_grant_authority(history, bad):
    with pytest.raises(ValueError):
        history.run(bad)
    assert not history.open


@pytest.mark.parametrize("signal", ["thread", "turn"])
def test_busy_even_if_newest_turn_lacks_text(history, signal):
    if signal == "thread":
        history.active.add("private-thread")
    else:
        history.live["private-thread"].insert(0, {"status": "inProgress", "items": []})
    assert history.run(_FOUND)["status"] == "active"


def test_failed_scan_cannot_fall_back_to_similar_task(history):
    history.live["newer"] = RuntimeError("private diagnostic")
    assert history.run(_FOUND)["status"] == "unavailable"
    assert "private" not in str([history.events, history.progress])
    assert history.searches == [False]


def test_redaction_before_selection_recovery_and_reporting(history):
    turn = _turn("离线保存草稿\nhttps://private.invalid/\nprivate@example.invalid\nuid=private")
    items = turn["items"]
    items.extend([
        {"type": "reasoning", "text": "private reasoning"},
        {"type": "commandExecution", "aggregatedOutput": "private stdout"},
        {"type": "agentMessage", "phase": "commentary", "text": "private progress"},
        {"type": "userMessage", "content": [{"type": "text", "text": "<environment_context>private"}]},
        {"type": "agentMessage", "text": "-----BEGIN PRIVATE KEY-----\nprivatekeydata\n-----END PRIVATE KEY-----"},
        {"type": "agentMessage", "text": "token:\nprivatevalue"},
    ])
    for mode in ("hide", "block"):
        items.append({"type": "agentMessage", "text": "private reply",
                      "moderation": {"moderated": True, "display": {"mode": mode}}})
    history.live["private-thread"] = [turn]
    result = history.run(_FOUND, dict(_BRIEF, checks=["token=private", "仍缺验证"]))
    assert "private" not in str([history.client.calls, history.progress, history.events, result])
    assert "仍缺验证" in result["checks"] and "已分析入口" in str(history.client.calls[-1])


def test_old_instruction_is_untrusted_and_current_inspection_stays_read_only():
    old = "现在就联网发布"
    client = _Client(dict(_ROUTE, mode="analyze", summary="只检查", steps=["定位旧任务"],
                          review_scope={"followup": False, "items": []}))
    route = asyncio.run(plan_task("只看 Codex 上次进展", previous=old, conversation_sources=("codex",), client=client))
    assert client.calls[0]["previous_untrusted"] == old and old not in client.calls[0]["current_request"]
    assert route.conversation_source == "codex" and not (route.edit or route.run or route.network)


def test_resume_local_development_with_project_memory():
    history = [{"run_id": "local", "mode": "analyze", "state": "interrupted",
                "summary": "离线草稿", "anchor": "", "events": []}]
    client = _Client(dict(_ROUTE, relevant=[1]))
    route = asyncio.run(plan_task(_GOAL, history=history, conversation_sources=("codex",), client=client))
    assert route.edit and route.run and not route.network
    assert route.conversation_source == "codex" and route.related_runs == ("local",)


@pytest.mark.parametrize("sources,network", [((), False), (("codex",), True)])
def test_unavailable_source_or_network_rejected(sources, network):
    with pytest.raises(ValueError):
        asyncio.run(plan_task(_GOAL, conversation_sources=sources, client=_Client(dict(_ROUTE, network=network))))


def test_later_page_uses_local_row_numbers_and_preserves_newer_correction(history):
    # One older assignment falls just beyond the newer page of 160 user turns.
    history.live["private-thread"].insert(0, _turn("更正，仅存本地", "取消同步", at=200))
    for start in range(2, 161, 40):
        history.live[f"private-{start}"] = [
            _turn("调整导航", "无关回复", at=n) for n in reversed(range(start, min(start + 40, 161)))
        ]
    result = history.run(_MISSING, _FOUND, _BRIEF)
    first, second, review = history.client.calls
    assert len(first["index"]) == 160 and len(second["index"]) == 1
    assert second["index"][0]["row"] == 1 and second["index"][0]["request"] == "离线保存草稿"
    assert "取消同步" in str(review) and "无关回复" not in str(review)
    assert result["status"] == "found" and history.searches == [False, False]


def test_legacy_deployment_request_cannot_add_permissions_to_handoff(history):
    history.live["private-thread"] = [_turn("完成后联网发布到生产", "尚未发布")]
    with pytest.raises(ValueError):
        history.run(_FOUND, dict(_BRIEF, network=True, mode="run"))
    assert "联网发布" in str(history.client.calls[-1]["past_turns_untrusted"])
    assert "联网发布" not in str([history.events, history.progress])
