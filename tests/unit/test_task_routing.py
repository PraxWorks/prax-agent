import json
from unittest.mock import AsyncMock

import pytest

from prax.core.console_progress import ConsoleProgress
from prax.core.llm_client import LLMResponse
from prax.task_routing import plan_task


def client_for(**fields):
    data = {"mode": "run", "diagnosis": "none", "summary": "使用测试环境", "steps": ["检查服务", "实际验证"], "network": True}
    data.update(fields)
    response = LLMResponse([{"type": "text", "text": json.dumps(data)}], stop_reason="end_turn")
    return AsyncMock(complete=AsyncMock(return_value=response))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,network,edit,run", [
    ("run", True, False, True), ("analyze", False, False, False),
    ("edit", False, True, False), ("edit_run", False, True, True),
    ("clarify", False, False, False),
])
async def test_model_decides_scope_with_separate_context(mode, network, edit, run):
    client = client_for(mode=mode, network=network, review_scope={"followup": False, "items": []})
    plan = await plan_task("继续", previous="上轮", project="demo", client=client)
    assert (plan.mode, plan.network, plan.edit, plan.run) == (mode, network, edit, run)
    args = client.complete.await_args.kwargs
    assert args["tools"] == []
    assert args["messages"] == [{"current_request": "继续", "project": "demo", "previous_untrusted": "上轮"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("items", [
    [],
    [{"kind": "suggestion", "quote": "给失败图标加文字", "approval": ""}],
    [{"kind": "uncertain", "quote": "未看到下一步", "approval": ""}],
    [{"kind": "defect", "quote": "点击后崩溃", "approval": ""}],
    [{"kind": "direct", "quote": "给失败图标加文字", "approval": ""}],
    [{"kind": "defect", "quote": "secret=fixture", "approval": ""}],
    [{"kind": "requested", "quote": "给失败图标加文字", "approval": "我明确要求加文字"}],
])
async def test_unsubstantiated_review_cannot_start_a_write_or_service(items):
    client = client_for(mode="edit_run", network=True, local_acceptance="repair",
                        review_scope={"followup": True, "items": items})
    route = await plan_task("修一下", previous="建议给失败图标加文字。未看到下一步。secret=fixture",
                            allow_local_acceptance=True, client=client)
    assert route.mode == "analyze" and not (route.network or route.edit or route.run)
    assert route.local_acceptance == "none" and not route.review_targets
    assert client.complete.await_count == 1


@pytest.mark.asyncio
async def test_unrelated_explicit_edit_survives_a_suggestion_only_review():
    change = "把标题改为帮助中心"
    idea = "把所有按钮放大"
    client = client_for(mode="edit", network=False, review_scope={"followup": True, "items": [
        {"kind": "suggestion", "quote": idea, "approval": ""},
        {"kind": "direct", "quote": change, "approval": ""},
    ]})
    route = await plan_task("修上面的问题，另外" + change, previous=idea, client=client)
    assert route.edit and change in route.review_limit
    assert idea not in route.review_limit and idea not in str(route.steps)


@pytest.mark.asyncio
async def test_mixed_review_narrows_both_execution_and_independent_review():
    issue = "键盘弹出后提交按钮被遮挡，点击测试失败"
    idea = "给所有条目加标签"
    adopted = "恢复原来的图标"
    approval = "采纳第三条"
    client = client_for(mode="edit_run", network=False, local_acceptance="repair",
                        steps=[idea, "顺便改配色"], relevant=[1], review_scope={"followup": True, "items": [
                            {"kind": "defect", "quote": issue, "approval": ""},
                            {"kind": "suggestion", "quote": idea, "approval": ""},
                            {"kind": "requested", "quote": adopted, "approval": approval},
                        ]})
    history = [{"run_id": "r", "mode": "analyze", "summary": idea, "anchor": "", "state": "", "events": []}]
    goal = "修刚才的问题，并采纳第三条"
    route = await plan_task(goal, previous="。".join((issue, idea, adopted)), history=history,
                            allow_local_acceptance=True, client=client)
    assert route.edit and route.run and route.local_acceptance == "repair"
    assert not route.related_runs
    assert idea not in str(route.steps)
    for text in (" ".join(route.review_targets), route.review_limit):
        assert issue in text and adopted in text
        assert idea not in text and "改配色" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    {"diagnosis": "incident"}, {"diagnosis": "unsafe"}, {"mode": "analyze"}, {"mode": "clarify"}, {"mode": "edit"}, {"mode": "root"},
    {"network": "true"}, {"steps": []}, {"steps": [" "]}, {"extra": "flag"},
    {"summary": "\x1b[2J"}, {"summary": "    "},
])
async def test_invalid_or_conflicting_scopes_are_never_dispatched(bad):
    with pytest.raises(ValueError):
        await plan_task("run", client=client_for(**bad))


def test_progress_omits_reasoning_and_raw_arguments():
    lines = []
    progress = ConsoleProgress(lines.append)
    for item in [
        {"type": "reasoning", "text": "private"},
        {"type": "command_execution", "command": "/bin/zsh -lc 'curl private'",
             "aggregated_output": "private", "exit_code": 7},
        {"type": "agent_message", "text": "公开进度\x1b[2J"},
    ]:
        progress.event({"type": "item.completed", "item": item})
    text = "\n".join(lines)
    assert "private" not in text and "\x1b" not in text
    assert "公开进度" in text and "curl" in text and "退出码 7" in text


@pytest.mark.parametrize("confirmed", [True, False])
def test_console_sends_only_the_scoped_review_to_a_writer(tmp_path, monkeypatch, confirmed):
    from prax import task_routing
    from prax.commands import work
    from prax.core.codex_cli_executor import CodexExecutionResult

    root = tmp_path / "workspace"
    root.mkdir()
    console = work.WorkConsole(root)
    console.home = tmp_path / "private"
    idea = "把所有图标替换为文字"
    issue = "小屏下保存按钮被遮挡，点击未命中"
    items = [{"kind": "suggestion", "quote": idea, "approval": ""}]
    if confirmed:
        items.append({"kind": "defect", "quote": issue, "approval": ""})
    previous = "。".join(i["quote"] for i in items)
    captured = []

    async def plan(*args, **kwargs):
        return dict(mode="edit", summary=idea, steps=[idea], network=False, diagnosis="none",
                    review_scope={"followup": True, "items": items})

    async def run(self, instruction, **kwargs):
        captured.append((kwargs["sandbox"], instruction))
        return CodexExecutionResult(text="已核对")

    monkeypatch.setattr(task_routing, "decide", plan)
    monkeypatch.setattr(work.CodexCliExecutor, "run", run)
    monkeypatch.setattr(work.shutil, "which", lambda _: "/fake")
    monkeypatch.setattr(console, "git_guard", lambda **kw: None)
    console.dispatch("修复刚才的问题", previous)
    (sandbox, instruction), = captured
    assert work.REVIEW_RULES in instruction
    envelope = json.loads(instruction.splitlines()[-1])
    assert envelope["本轮用户原话"] == "修复刚才的问题"
    if confirmed:
        assert sandbox == "workspace-write" and issue in instruction
        assert idea not in instruction
    else:
        assert sandbox == "read-only" and idea in instruction
