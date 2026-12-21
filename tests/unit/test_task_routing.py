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
    client = client_for(mode=mode, network=network)
    plan = await plan_task("继续", previous="上轮", project="demo", client=client)
    assert (plan.mode, plan.network, plan.edit, plan.run) == (mode, network, edit, run)
    args = client.complete.await_args.kwargs
    assert args["tools"] == []
    assert args["messages"] == [{"current_request": "继续", "project": "demo", "previous_untrusted": "上轮"}]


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
