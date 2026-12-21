"""Tests for the non-interactive Codex CLI adapter."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prax.core.codex_cli_executor import CodexCliExecutor, is_available


def _process(*events: dict, returncode: int = 0, stderr: str = "") -> MagicMock:
    process = MagicMock()
    process.returncode = returncode
    stdout = "\n".join(json.dumps(event) for event in events)
    process.stdin.drain = AsyncMock()
    process.stdout = asyncio.StreamReader()
    process.stdout.feed_data(stdout.encode())
    process.stdout.feed_eof()
    process.stderr = asyncio.StreamReader()
    process.stderr.feed_data(stderr.encode())
    process.stderr.feed_eof()
    process.wait = AsyncMock(return_value=returncode)
    process.communicate = AsyncMock()
    return process


def test_is_available_uses_path_lookup():
    with patch("prax.core.codex_cli_executor.shutil.which", return_value="/bin/codex"):
        assert is_available() is True
    with patch("prax.core.codex_cli_executor.shutil.which", return_value=None):
        assert is_available() is False


@pytest.mark.asyncio
async def test_run_parses_real_codex_jsonl_protocol():
    process = _process(
        {"type": "thread.started", "thread_id": "thread-1"},
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "done"},
        },
        {
            "type": "item.completed",
            "item": {"type": "command_execution", "command": "pytest -q"},
        },
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 12, "output_tokens": 3},
        },
    )
    callback = MagicMock()

    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        result = await CodexCliExecutor().run(
            "make it pass",
            model="gpt-5.6-codex",
            cwd="/tmp/project",
            on_text=callback,
        )

    command = spawn.call_args.args
    assert command[:3] == ("codex", "exec", "--json")
    assert "--sandbox" in command
    assert "workspace-write" in command
    assert "--yolo" not in command
    assert ("--cd", "/tmp/project") == (
        command[command.index("--cd")],
        command[command.index("--cd") + 1],
    )
    process.stdin.write.assert_called_once_with(b"make it pass")
    process.stdin.close.assert_called_once_with()
    assert result.text == "done"
    assert result.session_id == "thread-1"
    assert result.usage == {"input_tokens": 12, "output_tokens": 3}
    assert result.tool_calls[0]["type"] == "command_execution"
    callback.assert_called_once_with("done")


@pytest.mark.asyncio
async def test_run_removes_nested_codex_and_proxy_environment(monkeypatch):
    for key in (
        "CODEX_THREAD_ID",
        "CODEX_CI",
        "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
        "CODEX_PERMISSION_PROFILE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
    ):
        monkeypatch.setenv(key, "inherited")
    process = _process()

    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        await CodexCliExecutor().run("inspect")

    child = spawn.call_args.kwargs["env"]
    assert "CODEX_THREAD_ID" not in child
    assert "CODEX_CI" not in child
    assert "CODEX_INTERNAL_ORIGINATOR_OVERRIDE" not in child
    assert "CODEX_PERMISSION_PROFILE" not in child
    assert "HTTP_PROXY" not in child
    assert "HTTPS_PROXY" not in child
    assert child["NO_PROXY"] == "*"


@pytest.mark.asyncio
async def test_resume_uses_documented_resume_form_and_sandbox_override():
    process = _process(
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "continued"},
        }
    )

    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        result = await CodexCliExecutor().run(
            "continue",
            session_id="thread-1",
            sandbox="read-only",
            cwd="/tmp/project",
        )

    command = spawn.call_args.args
    assert command[:4] == ("codex", "exec", "resume", "--json")
    assert 'sandbox_mode="read-only"' in command
    assert command[-2:] == ("thread-1", "-")
    assert result.session_id == "thread-1"
    assert result.text == "continued"


@pytest.mark.asyncio
async def test_nonzero_exit_raises_with_stderr():
    process = _process(returncode=7, stderr="authentication required")
    with (
        patch("asyncio.create_subprocess_exec", return_value=process),
        pytest.raises(RuntimeError, match="authentication required"),
    ):
        await CodexCliExecutor().run("work")


@pytest.mark.asyncio
async def test_rejects_unknown_sandbox():
    with pytest.raises(ValueError, match="Unsupported Codex sandbox"):
        await CodexCliExecutor().run("work", sandbox="yolo")


@pytest.mark.asyncio
@pytest.mark.parametrize("event", [
    {"type": "turn.failed", "error": {"message": "usage limit reached"}},
    {"type": "error", "message": "usage limit reached"},
])
async def test_protocol_error_is_not_success_even_with_zero_exit(event):
    with (
        patch("asyncio.create_subprocess_exec", return_value=_process(event)),
        pytest.raises(RuntimeError, match="usage limit reached"),
    ):
        await CodexCliExecutor().run("work")


_RECONNECT = {"type": "error", "message": "Reconnecting... 2/5 (request timed out)"}
_DONE = {"type": "turn.completed", "usage": {"output_tokens": 18}}


@pytest.mark.asyncio
async def test_transient_reconnection_requires_explicit_same_turn_completion():
    process = _process(
        {"type": "turn.started"},
        _RECONNECT,
        {"type": "error", "message": "Reconnecting... 3/5"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "fixed"}},
        _DONE,
    )
    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        result = await CodexCliExecutor().run("work")
    spawn.assert_awaited_once()
    assert result.text == "fixed"
    assert result.usage == {"output_tokens": 18}


@pytest.mark.asyncio
@pytest.mark.parametrize(("events", "message"), [
    ([_RECONNECT], "Reconnecting"),
    ([_DONE, _RECONNECT], "Reconnecting"),
    ([_RECONNECT, {"type": "turn.started"}, _DONE], "Reconnecting"),
    ([_RECONNECT, {"type": "thread.started"}, _DONE], "Reconnecting"),
    ([_RECONNECT, {"type": "turn.failed", "error": "unavailable"}, _DONE], "unavailable"),
    ([_RECONNECT, {"type": "error", "message": "quota exhausted"}, _DONE], "quota exhausted"),
    ([{"type": "turn.failed", "error": _RECONNECT["message"]}, _DONE], "turn.failed"),
])
async def test_only_confirmed_reconnected_turns_can_finish(events, message):
    with (
        patch("asyncio.create_subprocess_exec", return_value=_process(*events)),
        pytest.raises(RuntimeError, match=message),
    ):
        await CodexCliExecutor().run("work")


@pytest.mark.asyncio
async def test_progress_precedes_child_exit_and_drains_both_pipes(tmp_path, monkeypatch):
    """The child cannot finish until the callback acknowledges its first event."""
    import os
    import sys

    executable = tmp_path / "codex"
    executable.write_text(f"#!{sys.executable}\n" + """
import json, pathlib, sys, time
assert sys.stdin.read() == 'operate'
print(json.dumps({'type': 'turn.started'}), flush=True)
sys.stderr.write('a' * 1000000)
sys.stderr.flush()
for _ in range(250):
    if pathlib.Path('observed').exists():
        break
    time.sleep(0.01)
else:
    sys.exit(3)
cmd = dict(type='command_execution', command='echo', aggregated_output='z'*300000)
print(json.dumps(dict(type='item.completed',item=cmd)), flush=True)
print(json.dumps(dict(type='item.completed',item=dict(type='agent_message',text='finished'))))
print(json.dumps({'type':'turn.completed'}))
""")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    events = []

    def notify(event):
        events.append(event["type"])
        if event["type"] == "turn.started":
            (tmp_path / "observed").touch()

    result = await asyncio.wait_for(
        CodexCliExecutor(on_event=notify).run("operate", cwd=str(tmp_path)), 8)
    assert events == ["turn.started", "item.completed", "item.completed", "turn.completed"]
    assert result.text == "finished"
    assert len(result.tool_calls[0]["aggregated_output"]) == 300000


@pytest.mark.asyncio
async def test_network_requires_explicit_fresh_workspace_session():
    cli = CodexCliExecutor(network_access=True)
    with pytest.raises(ValueError):
        await cli.run("x", sandbox="read-only")
    with pytest.raises(ValueError):
        await cli.run("x", session_id="old")
    with patch("asyncio.create_subprocess_exec", return_value=_process(_DONE)) as spawn:
        await cli.run("x")
        assert "sandbox_workspace_write.network_access=true" in spawn.call_args.args
        assert "danger-full-access" not in spawn.call_args.args
        await CodexCliExecutor().run("x")
        assert "sandbox_workspace_write.network_access=true" not in spawn.call_args.args
        await CodexCliExecutor(network_access=False).run("x")
        assert "sandbox_workspace_write.network_access=false" in spawn.call_args.args


@pytest.mark.asyncio
async def test_truncated_live_stream_does_not_announce_success():
    with (
        patch("asyncio.create_subprocess_exec", return_value=_process({"type": "turn.started"})),
        pytest.raises(RuntimeError, match="Incomplete"),
    ):
        await CodexCliExecutor(on_event=lambda e: None).run("x")


@pytest.mark.asyncio
async def test_evidence_mode_collects_only_last_message_and_forbids_mutation():
    cli = CodexCliExecutor(evidence_schema="sources.json")
    process = _process(
        {"type": "item.completed", "item": {"type": "agent_message", "text": "looking"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
        _DONE,
    )
    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        with pytest.raises(ValueError):
            await cli.run("inspect", sandbox="workspace-write")
        with pytest.raises(ValueError):
            await cli.run("inspect", sandbox="read-only", session_id="prior")
        spawn.assert_not_called()
        result = await cli.run("inspect", sandbox="read-only")
        assert result.text == "{}"
        cmd = spawn.call_args.args
        assert cmd[cmd.index("--output-schema") + 1] == "sources.json"
        assert cmd[cmd.index("--sandbox") + 1] == "read-only"


@pytest.mark.asyncio
@pytest.mark.skipif(__import__("os").name != "posix", reason="Tests POSIX process group cleanup")
async def test_evidence_idle_timeout_recovers_draft_and_closes_inherited_pipes(tmp_path, monkeypatch):
    import os
    import sys

    from prax.core import codex_cli_executor as module

    executable = tmp_path / "codex"
    executable.write_text(f"#!{sys.executable}\n" + """
import json, subprocess, sys, time
sys.stdin.read()
subprocess.Popen([sys.executable,"-c","import time; time.sleep(15)"])
print(json.dumps({"type":"item.completed", "item":{"type":"agent_message","text":"draft"}}),flush=True)
time.sleep(15)
""")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setattr(module, "_IDLE_SECONDS", .45)
    with pytest.raises(module.CollectionTimeout) as exc:
        await asyncio.wait_for(CodexCliExecutor(evidence_schema="test.json").run(
            "inspect", cwd=str(tmp_path), sandbox="read-only"), 4)
    assert exc.value.draft == "draft"


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [False, True])
async def test_post_exit_open_pipe_cannot_block_or_relaunch_work(monkeypatch, completed):
    from prax.core import codex_cli_executor as module

    proc = _process(_DONE) if completed else _process()
    proc.stderr = asyncio.StreamReader()  # A service inherited the pipe.
    monkeypatch.setattr(module, "_EXIT_SECONDS", .02)
    with patch("asyncio.create_subprocess_exec", return_value=proc) as spawn:
        turn = CodexCliExecutor(on_event=lambda event: None).run("start", sandbox="workspace-write")
        if completed:
            await asyncio.wait_for(turn, 1)
        else:
            with pytest.raises(RuntimeError, match="Incomplete"):
                await asyncio.wait_for(turn, 1)
    spawn.assert_awaited_once()
    proc.kill.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "thread-1"])
async def test_offline_worker_does_not_generate_opaque_python_artifacts(tmp_path, monkeypatch, session_id):
    import os
    import subprocess
    import sys

    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    worker = CodexCliExecutor(network_access=False, offline_remaining=lambda: 180)
    process = _process({"type": "turn.completed"})
    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        await worker.run("run offline checks", session_id=session_id)
    env = spawn.call_args.kwargs["env"]
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "PYTHONDONTWRITEBYTECODE" not in os.environ
    (tmp_path / "sample.py").write_text("value = 7\n")
    subprocess.run([sys.executable, "-c", "import sample; assert sample.value == 7"],
                   cwd=tmp_path, env=env, check=True)
    assert not list(tmp_path.rglob("*.pyc"))


@pytest.mark.asyncio
async def test_only_disconnected_read_only_evidence_has_transport_status():
    with patch("asyncio.create_subprocess_exec", return_value=_process(_RECONNECT)):
        with pytest.raises(ConnectionError):
            await CodexCliExecutor(evidence_schema="reply.json").run("check", sandbox="read-only")
    with patch("asyncio.create_subprocess_exec", return_value=_process({"type": "turn.started"})):
        with pytest.raises(RuntimeError):
            await CodexCliExecutor(evidence_schema="reply.json").run("check", sandbox="read-only")
