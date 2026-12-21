"""Codex transport tests using synthetic JSONL. No CLI account or model required."""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from prax.core.llm_client import ModelConfig
from prax.investigation.codex import (
    _HOST_DISABLED,
    CodexClient,
    CodexReplyError,
    CodexTurnError,
)
from prax.tools.base import Tool


class Read(Tool):
    name = "read"
    description = "Read a project file"
    input_schema = {"type": "object", "properties": {"path": {"type": "string"}}}  # noqa: RUF012

    async def execute(self, params):
        pytest.fail("The client is not the tool dispatcher")


def _reply(calls=(), final=""):
    content = json.dumps({"requests": calls, "final": final})
    return {"type": "item.completed", "item": {"type": "agent_message", "text": content}}


_START = {"type": "turn.started"}
_END = {"type": "turn.completed", "usage": {"input_tokens": 120, "output_tokens": 18}}
_ANSWER = _reply(final='{"ok":true}')
_CALL = {"name": "read", "arguments": '{"path":"rules.md"}'}


@pytest.mark.asyncio
async def test_literal_patches_are_structured_and_cannot_hide_tools(monkeypatch):
    from prax.delivery.worker import _DECISION
    client = CodexClient(decision_schema=_DECISION)
    edit = {"path": "a.py", "old": '    """文档"""\n', "new": '    """Read a \\n."""\n'}
    value = {"decision": "repair", "reason": "quote", "preserve": "text",
             "source": "a.py", "quote": edit["old"], "edits": [edit]}
    config = ModelConfig("codex", "default", "", "", "openai")

    async def complete():
        return await client.complete(messages=[], tools=[Read()], model_config=config)

    _fake(monkeypatch, _START, _reply(final=value), _END)
    assert json.loads((await complete()).text) == value
    _fake(monkeypatch, _START, _reply([_CALL], final=None), _END)
    assert (await complete()).tool_calls[0].input == {"path": "rules.md"}
    for content in (_reply([_CALL], final=value), _reply(final=json.dumps(value)),
                    _reply(final={**value, "extra": 1}), _reply(final=None)):
        _fake(monkeypatch, _START, content, _END)
        with pytest.raises(CodexTurnError):
            await complete()
    activity = {"type": "item.started", "item": {"type": "tool_call", "tool": "exec"}}
    _fake(monkeypatch, _START, activity, _reply(final=value), _END)
    with pytest.raises(CodexTurnError, match="Rejected unexpected"):
        await complete()


def _complete(tools=(), model="default"):
    return CodexClient().complete(
        messages=[{"role": "user", "content": "private task"}], tools=tools,
        model_config=ModelConfig("codex", model, "", "private key", "openai"),
        system_prompt="Use the evidence",
    )


def _fake(monkeypatch, *events, code=0):
    async def start(*argv, **kwargs):
        directory = Path(kwargs["cwd"])
        schema = json.loads((directory / "reply.json").read_text())
        assert set(schema["required"]) == {"requests", "final"}
        for item in events:
            kwargs["stdout"].write((json.dumps(item) + "\n").encode())
        proc = AsyncMock()
        proc.returncode = code
        details.update(argv=argv, directory=directory, env=kwargs["env"], send=proc.communicate)
        return proc

    details = {}
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    return details


@pytest.mark.asyncio
async def test_prompt_only_codex_turn(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "private key")
    monkeypatch.setenv("CODEX_THREAD_ID", "parent")
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:1234")
    details = _fake(monkeypatch, {"type": "thread.started"}, _START,
                    {"type": "item.completed", "item": {"type": "reasoning"}},
                    _reply([_CALL, _CALL]), _END)
    result = await _complete([Read()])
    argv = details["argv"]
    assert argv[:3] == ("codex", "exec", "--json") and argv[-1] == "-"
    assert "private task" not in str(argv) and "--model" not in argv
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    role = next(v for v in argv if v.startswith("developer_instructions="))
    assert "Never invoke native tools" in json.loads(role.split("=", 1)[1])
    assert "--ephemeral" in argv and "--ignore-user-config" in argv
    assert {"shell_tool", "unified_exec", "code_mode_host", "code_mode", "code_mode_only",
            "hooks", "plugins", "apps", "multi_agent"} <= {
        argv[i + 1] for i, arg in enumerate(argv) if arg == "--disable"}
    assert not details["directory"].exists()
    assert not {"OPENAI_API_KEY", "CODEX_THREAD_ID"} & details["env"].keys()
    assert details["env"]["HTTPS_PROXY"] == "http://localhost:1234"
    payload = json.loads(details["send"].await_args.args[0])
    assert payload["history"][0]["content"] == "private task"
    assert payload["options"] == [Read().to_claude_format()] and "private key" not in str(payload)
    first, second = result.tool_calls
    assert first.id != second.id and first.input == {"path": "rules.md"}
    assert result.usage == _END["usage"] and result.stop_reason == "tool_use"


@pytest.mark.asyncio
async def test_independent_review_has_no_tools(monkeypatch):
    details = _fake(monkeypatch, _START, _ANSWER, _END)
    response = await _complete(model="example")
    argv = details["argv"]
    assert argv[argv.index("--model") + 1] == "example"
    assert json.loads(details["send"].await_args.args[0])["options"] == []
    assert response.stop_reason == "end_turn" and json.loads(response.text) == {"ok": True}
    _fake(monkeypatch, _START, _reply([_CALL]), _END)
    with pytest.raises(RuntimeError):
        await _complete()


@pytest.mark.asyncio
@pytest.mark.parametrize("events", [
    [_ANSWER, _END], [_START, _ANSWER], [_START, _ANSWER, _END, _END],
    [_START, _ANSWER, _ANSWER, _END],
    [_START, {"type": "turn.failed", "message": "private task"}, _ANSWER, _END],
    [_START, {"type": "item.started", "item": {"type": "mcp_tool_call"}}, _ANSWER, _END],
    [_START, {"type": "item.started", "item": {"type": "tool_call"}},
     {"type": "item.completed", "item": {"type": "tool_call"}}, _ANSWER, _END],
    [_START, {"type": "item.completed", "item": {"type": "command_execution"}}, _ANSWER, _END],
    [_START, _reply(final="private task"), _END],
    [_START, _reply([_CALL], final="{}"), _END],
    [_START, _reply([_CALL, dict(_CALL, name="shell")]), _END],
    [_START, _reply([dict(_CALL, arguments="[]")]), _END],
    [_START, _reply([dict(_CALL, arguments='{"path":"a","path":"b"}')]), _END],
    [_START, _reply(final='{"price":NaN}'), _END],
    [_START, _ANSWER, dict(_END, usage={"input_tokens": -1})],
    [_START, _reply(), _END],
])
async def test_untrusted_events_never_leak_or_dispatch(monkeypatch, events):
    _fake(monkeypatch, *events)
    with pytest.raises(RuntimeError, match="^(Invalid or incomplete Codex investigation turn|"
                                           "Rejected unexpected Codex activity)\\.$"):
        await _complete([Read()])


@pytest.mark.asyncio
async def test_only_exact_disabled_host_notice_accepted_before_turn(monkeypatch):
    notice = {"type": "item.completed", "item": {"type": "error", "message": _HOST_DISABLED}}
    _fake(monkeypatch, notice, _START, _ANSWER, _END)
    assert json.loads((await _complete()).text) == {"ok": True}
    activity = {"type": "item.completed", "item": {"type": "tool_call", "tool": "exec"}}
    _fake(monkeypatch, notice, _START, activity, _ANSWER, _END)
    with pytest.raises(CodexTurnError, match="Rejected unexpected"):
        await _complete()
    _fake(monkeypatch, dict(notice, item={"type": "error", "message": _HOST_DISABLED + " extra"}),
          _START, _ANSWER, _END)
    with pytest.raises(CodexTurnError):
        await _complete()


@pytest.mark.asyncio
async def test_unsuccessful_exit_overrides_valid_turn(monkeypatch):
    _fake(monkeypatch, _START, _ANSWER, _END, code=1)
    with pytest.raises(RuntimeError, match="^Codex CLI failed"):
        await _complete()


@pytest.mark.asyncio
async def test_recoverable_message_requires_complete_inactive_envelope(monkeypatch):
    malformed = dict(_CALL, arguments='{"unfinished":')
    broken = {"type": "item.completed", "item": {"type": "agent_message", "text": "{"}}
    for reply in (broken, _reply([malformed]), _reply(final='{"unfinished":')):
        _fake(monkeypatch, _START, reply, dict(_END, usage={**_END["usage"], "unknown": 5}))
        with pytest.raises(CodexReplyError) as caught:
            await _complete([Read()])
        assert caught.value.usage == _END["usage"]
    activity = {"type": "item.started", "item": {"type": "tool_call"}}
    for events, usage in (
        ([_START, _reply([malformed, dict(_CALL, name="unapproved")]), _END], _END["usage"]),
        ([_START, activity, _reply([malformed]), _END], None),
        ([_START, _reply([malformed]), dict(_END, usage={"input_tokens": -1})], None),
    ):
        _fake(monkeypatch, *events)
        with pytest.raises(CodexTurnError) as caught:
            await _complete([Read()])
        assert not isinstance(caught.value, CodexReplyError)
        assert caught.value.usage == usage


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="POSIX process group")
async def test_cancel_reaps_cli_and_removes_temp_directory(monkeypatch, tmp_path):
    marker = tmp_path / "started"
    fake = tmp_path / "codex"
    (tmp_path / "python").symlink_to(sys.executable)
    fake.write_text("#!/usr/bin/env python\nimport os,time,pathlib\n"
                    f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()) + ':' + os.getcwd())\n"
                    "time.sleep(10)\n")
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    task = asyncio.create_task(_complete())
    try:
        for _ in range(200):
            if marker.exists() and marker.stat().st_size:
                break
            await asyncio.sleep(0.01)
        pid, directory = marker.read_text().split(":", 1)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)
    assert not Path(directory).exists()
