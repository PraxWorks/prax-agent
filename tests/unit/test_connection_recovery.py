"""Recovery is live, scoped to one invocation, and never authorizes a replay."""

import asyncio
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryFile
from unittest.mock import Mock

import pytest

from prax.core import codex_cli_executor as cli
from prax.core.console_progress import ConsoleProgress
from prax.core.orchestrator_loop import (
    OrchestratorLoop,
    StepInterrupted,
    StepResult,
    VerifyResult,
)
from prax.core.run_journal import RunJournal
from prax.investigation.codex import _communicate, connection_events

_RETRY = {"type": "error", "message": "Reconnecting... 1/5 (private diagnostic)"}
_FALLBACK = {"type": "item.completed", "item": {"type": "error",
             "message": "Falling back from WebSockets to HTTPS transport. private diagnostic"}}
_MESSAGE = {"type": "item.completed", "item": {"type": "agent_message", "text": "draft"}}
_DONE = {"type": "turn.completed"}


def test_background_check_is_independent_of_retry_count_and_stream(tmp_path):
    log = []
    printed = []
    release = threading.Event()
    entered = threading.Event()

    def check():
        entered.set()
        release.wait(2)
        return "文件状态已核对"

    with ConsoleProgress(printed.append, root=tmp_path, on_activity=log.append) as view:
        view.local_check = Mock(side_effect=check)
        view.event(_RETRY)
        assert entered.wait(1)
        view.event({"type": "error", "message": "Reconnecting... 2/5"})
        view.event({"type": "item.completed", "item": {"type": "command_execution", "id": "1"}})
        assert not any("已恢复" in x for x in log)
        view.event(_MESSAGE)
        view.event(_DONE)
        assert any("已恢复" in x for x in log)
        assert view.last_message == "draft"
        assert view.local_check.call_count == 1
        release.set()
    assert "本地复核" in log[-1]
    assert "1/5" in log[0] and "2/5" in log[1] and "private" not in str(printed + log)


def test_all_changes_tracked_even_when_console_hides_private_names(tmp_path):
    output = []
    view = ConsoleProgress(output.append, root=tmp_path)
    paths = [f"lib/file{i}.py" for i in range(18)] + ["private.json", str(tmp_path / "extra")]
    view.event({"type": "item.completed", "item": {"type": "file_change",
                "changes": [{"path": p} for p in paths + ["../ignored", "/outside"]]}})
    assert view.touched == {*paths[:-1], "extra"}
    assert "private" not in str(output)


def test_silence_triggers_one_read_only_checkpoint_without_fake_transport_error():
    checked = threading.Event()
    logs = []
    with ConsoleProgress(logs.append, interval=0.05) as view:
        view.local_check = Mock(side_effect=lambda: checked.set() or "snapshot")
        assert checked.wait(2)
    view.local_check.assert_called_once()
    assert "重连" not in str(logs) and "snapshot" in str(logs)


@pytest.mark.parametrize("stop", ["review_required", "connection_interrupted"])
def test_incomplete_operation_cannot_be_automatically_retried_or_replayed(tmp_path, stop):
    journal = RunJournal(str(tmp_path), "one")
    worker = Mock()
    worker.run.return_value = StepResult(text="useful")
    check = Mock(return_value=VerifyResult(False, "overlap", "REVIEW-REQUIRED"))
    if stop == "connection_interrupted":
        worker.run.side_effect = StepInterrupted("private diagnostic")
    for _ in range(2):
        result = OrchestratorLoop(journal=journal, executor=worker, verifier=check,
                                  error_limit=3, max_iterations=4).run("edit")
        assert not result.verified and result.stop_reason == stop
    worker.run.assert_called_once()
    assert check.call_count == int(stop == "review_required")
    assert "private diagnostic" not in journal.path.read_text()


def test_concurrent_activity_has_unique_order(tmp_path):
    journal = RunJournal(str(tmp_path), "one")
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda i: journal.record("activity", output=i), range(30)))
    events = journal.events()
    assert [r["seq"] for r in events] == list(range(30))
    assert {r["output"] for r in events} == set(range(30))


@pytest.mark.skipif(not hasattr(os, "pread"), reason="positional monitoring requires pread")
@pytest.mark.asyncio
async def test_planner_retries_live_without_leaking_decisions_or_moving_write_offset():
    observed = asyncio.Event()
    notices = []

    def callback(data):
        notices.append(data)
        observed.set()

    with TemporaryFile() as out, connection_events(callback):
        async def communicate(_payload):
            out.write(json.dumps(_RETRY).encode() + b"\n")
            out.flush()
            await asyncio.wait_for(observed.wait(), 2)
            out.write(json.dumps(_MESSAGE).encode() + b"\n")
            out.flush()

        await _communicate(Mock(communicate=communicate), b"prompt", out)
        out.seek(0)
        assert list(map(json.loads, out)) == [_RETRY, _MESSAGE]
    assert notices == [{"type": "error", "message": "Reconnecting... 1/5"},
                       {"type": "connection.restored"}]


def _script(tmp_path, monkeypatch, *events):
    path = tmp_path / "codex"
    lines = [f"#!{sys.executable}", "import sys, time", "sys.stdin.read()"]
    for e in events:
        lines.append(f"time.sleep({e})" if isinstance(e, float) else f"print({json.dumps(e)!r}, flush=True)")
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(cli, "_RECONNECT_SECONDS", 0.12)
    monkeypatch.setattr(cli, "_EXIT_SECONDS", 0.04)


@pytest.mark.asyncio
async def test_repeated_error_not_new_deadline(tmp_path, monkeypatch):
    _script(tmp_path, monkeypatch, _RETRY, 0.09, _RETRY, 0.09, _MESSAGE, _DONE)
    with pytest.raises(StepInterrupted, match="timed out"):
        await asyncio.wait_for(cli.CodexCliExecutor().run("edit", cwd=str(tmp_path)), 3)


@pytest.mark.asyncio
async def test_long_running_command_survives_and_lingering_cli_is_reaped(tmp_path, monkeypatch):
    command = {"id": "1", "type": "command_execution"}
    _script(tmp_path, monkeypatch, {"type": "item.started", "item": command}, _RETRY, 0.3,
            {"type": "item.completed", "item": command}, _MESSAGE, _DONE, 10.0)
    logs = []
    with ConsoleProgress(logs.append) as view:
        agent = cli.CodexCliExecutor(on_event=view.event)
        result = await asyncio.wait_for(agent.run("edit", cwd=str(tmp_path)), 3)
    assert result.text == "draft" and len(result.tool_calls) == 1
    assert "已恢复" in str(logs) and "退出超时" in str(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [True, False])
async def test_https_fallback_is_visible_and_still_requires_completion(tmp_path, monkeypatch, completed):
    _script(tmp_path, monkeypatch, _FALLBACK, _MESSAGE, *([_DONE] if completed else []))
    logs = []
    with ConsoleProgress(logs.append) as view:
        turn = cli.CodexCliExecutor(on_event=view.event).run("edit", cwd=str(tmp_path))
        if completed:
            assert (await turn).text == "draft"
        else:
            with pytest.raises(StepInterrupted):
                await turn
    assert "HTTPS" in str(logs) and "private" not in str(logs)
