"""Terminal protocol events, process cleanup and independent adjudication are separate."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.codex_cli_executor import CodexCliExecutor, CollectionTimeout
from prax.core.llm_client import ModelConfig
from prax.core.run_journal import RunJournal
from prax.investigation.codex import CodexClient, connection_events
from prax.investigation.diagnosis import Diagnosis
from prax.task_routing import TaskRoute

_ANSWER = json.dumps({"findings": "Worker hypothesis", "missing": "",
                      "references": [{"path": "one.py", "start": 1, "end": 1}]})
_OK = {"conclusion": "Review result", "verdict": "supported", "sources": ["S1"],
       "addressed": [1], "limit": "", "next_check": "", "next_scope": "none"}


@pytest.mark.parametrize("fallback", [False, True])
def test_confirmed_legacy_cleanup_is_reviewed_once(tmp_path, fallback):
    (tmp_path / "one.py").write_text("value = 42\n")
    task = Diagnosis(root=tmp_path, journal=RunJournal(str(tmp_path), "one"),
                     question="What value?", plan=TaskRoute("analyze", "read", ("inspect",), diagnosis="source"),
                     progress=Mock(), reviewer=AsyncMock(return_value=_OK),
                     fallback=AsyncMock() if fallback else None)
    worker = Mock()
    worker.run.side_effect = CollectionTimeout(_ANSWER, completed=True)
    result, answer = task.run("one", worker)
    assert result.verified and "Review result" in answer
    worker.run.assert_called_once()
    task.reviewer.assert_awaited_once()
    assert task.reviewer.await_args.args[0]["evidence"]["S1"]["lines"] == ["value = 42"]
    if fallback:
        task.fallback.assert_not_awaited()
    assert not task.interrupted and not task.journal.result_for("collection_interrupted")


def test_draft_without_completion_cannot_skip_to_review(tmp_path):
    (tmp_path / "one.py").write_text("value = 42\n")
    task = Diagnosis(root=tmp_path, journal=RunJournal(str(tmp_path), "one"),
                     question="What value?", plan=TaskRoute("analyze", "read", ("inspect",), diagnosis="source"),
                     progress=Mock(), reviewer=AsyncMock(return_value=_OK), fallback=AsyncMock())
    worker = Mock()
    worker.run.side_effect = CollectionTimeout(_ANSWER)
    result, answer = task.run("one", worker)
    assert not result.verified and "Worker hypothesis" in answer
    worker.run.assert_called_once()
    task.reviewer.assert_not_awaited()


@pytest.fixture
def make_cli(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("process group fixtures require POSIX")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setattr("prax.core.codex_lifecycle._DRAIN_SECONDS", 0.20)

    def write(mode):
        executable = tmp_path / "codex"
        executable.write_text(f"#!{sys.executable}\nmode={mode!r}\nanswer={_ANSWER!r}\n" + """
import sys, time, json, os, signal, subprocess
sys.stdin.read()
def emit(kind, **kwargs):
    print(json.dumps({"type": kind, **kwargs}), flush=True)
emit("turn.started")
if mode == "open_tool":
    emit("item.started",item={"id": "x", "type":"command_execution"})
if "--ephemeral" in sys.argv:
    answer=json.dumps({"requests": [], "final": json.dumps({"ok": True})})
emit("item.completed", item={"type":"agent_message","text":answer})
if mode == "truncated":
    sys.exit(0)
if mode == "ignore":
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
emit("turn.completed", usage={"output_tokens": 7}, **({"error": "failed"} if mode == "embedded" else {}))
if mode in ("pipe","nonzero_pipe"):
    subprocess.Popen([sys.executable,"-c","import time; time.sleep(12)"])
    sys.exit(9 if mode == "nonzero_pipe" else 0)
if mode == "external_kill":
    os.kill(os.getpid(),signal.SIGKILL)
if mode == "nonzero":
    sys.exit(7)
if mode == "late_error":
    time.sleep(.05)
    emit("turn.failed",error={"message":"late"})
if mode == "trailing":
    emit("turn.completed")
if mode == "late_retry":
    emit("error",message="Reconnecting... 1/5")
if mode == "late_item":
    emit("item.completed",item={"type":"error","message":"failed"})
if mode in ("hang","ignore","late_error","trailing","late_retry","late_item"):
    time.sleep(12)
""")
        executable.chmod(0o700)

    return write


def collect(root, callback=None):
    cli = CodexCliExecutor(on_event=callback, evidence_schema="evidence.json")
    return asyncio.wait_for(cli.run("work", sandbox="read-only", cwd=str(root)), 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["hang", "ignore", "pipe"])
async def test_read_only_result_survives_stalled_teardown(tmp_path, make_cli, mode):
    make_cli(mode)
    events = []
    result = await collect(tmp_path, events.append)
    assert result.text == _ANSWER and result.usage == {"output_tokens": 7}
    assert events[-1] == {"type": "connection.cleanup", "scope": "evidence"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["truncated", "open_tool", "nonzero_pipe", "external_kill",
                                  "late_error", "late_item", "late_retry", "trailing", "embedded"])
async def test_bad_evidence_is_not_a_cleanup_success_without_callback(tmp_path, make_cli, mode):
    make_cli(mode)
    with pytest.raises(RuntimeError):
        await collect(tmp_path)


def review():
    return asyncio.wait_for(CodexClient().complete(messages=[], tools=[],
                            model_config=ModelConfig("codex", "default", "", "", "openai")), 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [True, False])
async def test_reviewer_hangs_after_a_complete_answer(make_cli, with_progress):
    make_cli("hang")
    notices = []
    with connection_events(notices.append) if with_progress else nullcontext():
        assert json.loads((await review()).text) == {"ok": True}
    if with_progress:
        assert notices == [{"type": "connection.cleanup", "scope": "decision"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["truncated", "late_error", "late_item", "nonzero", "trailing", "embedded"])
async def test_reviewer_still_validates_whole_envelope(make_cli, mode):
    make_cli(mode)
    with pytest.raises(RuntimeError):
        await review()
