"""Exercise the real decision and verification paths with offline HTTP fixtures."""
import asyncio
import json
import subprocess
import sys
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from prax import decisions
from prax.core.llm_client import LLMResponse
from prax.core.local_acceptance import LocalAcceptance
from prax.core.orchestrator_loop import VERIFY_HARNESS_ERROR, VerifyResult
from prax.core.run_journal import RunJournal
from prax.investigation import codex
from prax.investigation.conversation_handoff import _MATCH, _ask
from prax.investigation.diagnosis import infer
from prax.investigation.evidence_search import _choose
from prax.task_routing import plan_task


@pytest.fixture
def offline(monkeypatch, tmp_path):
    # No project alias, real account or worker can participate.
    monkeypatch.setenv("PRAX_PLANNER_MODEL", "analyst")
    monkeypatch.setenv("PRAX_REVIEW_MODEL", "auditor")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(codex, "CodexClient", lambda **kw: pytest.fail("unexpected planning CLI"))
    monkeypatch.setattr(codex, "review_checkout", lambda *a, **kw: pytest.fail("unexpected checkout review"))

    def config(*, include_project):
        assert include_project is False
        return {"providers": {"test": {"base_url": "https://offline.invalid", "format": "openai",
                                       "models": [{"name": name, "supports_tools": False}
                                                  for name in ("analyst", "auditor")]}}}

    monkeypatch.setattr(decisions, "load_models_config", config)
    calls, queue = [], []

    async def post(self, url, *, json, headers):
        assert url == "https://offline.invalid/chat/completions"
        assert "tools" not in json
        system, message = json["messages"]
        assert system["role"] == "system" and "schema" in system["content"]
        assert message["role"] == "user"
        calls.append((json["model"], message["content"]))
        return queue.pop(0)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    return queue, calls


def response(data, stop="stop", **fields):
    return httpx.Response(200, request=httpx.Request("POST", "https://offline.invalid"),
                          json={"choices": [{"message": {"content": data if isinstance(data, str)
                                                        else json.dumps(data), **fields},
                                             "finish_reason": stop}]})


PLAN = dict(mode="edit_run", summary="回归", steps=["改动", "测试"], network=False,
            diagnosis="none", local_acceptance="repair")
TARGETS = [dict(quote="实现 twice", expect="零值保持为零",
                checks=[dict(path="test_zero.py", test="test_zero", assertion=1)])]
REVIEW = dict(targets=TARGETS, status="ready", findings=[], assessment="验证公开接口", criterion="原行为保持",
              evidence=["calc.py"], tests=["test_calc.py"], strategy="",
              probe_path="test_zero.py", probe_source="from calc import twice\ndef test_zero(): assert twice(0)==0\n")


def test_distinct_models_for_planning_history_evidence_and_inference(offline):
    queue, calls = offline
    queue.extend(map(response, [
        PLAN, dict(status="missing", turns=[]),
        dict(scope="none", kinds=[], since="", until="", use="comparison"),
        dict(findings="已提供的资料", missing="无现场记录", summary="概述",
             highlights=["现象"], recommendation="检查请求"),
    ]))
    route = asyncio.run(plan_task("接续", allow_local_acceptance=True))
    assert route.local_acceptance == "repair"
    assert asyncio.run(_ask(_MATCH, "policy", {}, None, Mock()))["status"] == "missing"
    assert asyncio.run(_choose(None, {"inventory": {}}))["scope"] == "none"
    assert "资料" in asyncio.run(infer({}))["text"]
    assert [name for name, _ in calls] == ["analyst"] * 3 + ["auditor"]
    assert json.loads(calls[0][1])["current_request"] == "接续"


@pytest.mark.parametrize("bad", [
    response(PLAN, "length"), response({**PLAN, "network": "yes"}),
    response('{"mode":"analyze","mode":"edit_run"}'), response("not json"),
    response(PLAN, tool_calls=[{"id": "1", "function": {"name": "write", "arguments": "{}"}}]),
    httpx.Response(503, request=httpx.Request("POST", "https://offline.invalid")),
])
def test_bad_planner_response_never_falls_back_or_grants_access(offline, bad):
    queue, calls = offline
    queue.append(bad)
    with pytest.raises(ValueError):
        asyncio.run(plan_task("请求", allow_local_acceptance=True))
    assert len(calls) == 1


def test_bad_model_never_uses_a_checkout_alias_or_default(offline, monkeypatch):
    monkeypatch.setenv("PRAX_PLANNER_MODEL", "unknown")
    with pytest.raises(ValueError):
        asyncio.run(plan_task("请求"))
    assert not offline[1]


def gate(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "calc.py").write_text("def twice(x): return 0\n")
    (root / "AGENTS.md").write_text("Use pytest.")
    (root / "test_calc.py").write_text("from calc import twice\ndef test_double(): assert twice(4)==8\n")
    (root / "secrets.py").write_text("PRIVATE_MARKER")
    (root / "not_supplied.txt").write_text("UNKNOWN_MARKER")
    journal = RunJournal(str(tmp_path), "demo")
    journal.record("step", output={"text": "WORKER_MARKER"})
    verifier = LocalAcceptance(root, "实现 twice", "repair", journal, Mock(), lambda: VerifyResult(True))
    (root / "calc.py").write_text("def twice(x): return x*2\n")
    return verifier


@pytest.mark.skipif(sys.platform != "darwin", reason="requires offline system sandbox")
def test_api_review_and_real_replay_do_not_use_a_cli(offline, tmp_path):
    queue, calls = offline
    queue.append(response(REVIEW))
    verifier = gate(tmp_path)
    verdict = verifier()
    assert verdict.passed, verdict.output
    assert len(calls) == 1
    name, content = calls[0]
    assert name == "auditor"
    assert "return x*2" in content and "assert twice(4)" in content and "Use pytest." in content
    assert "MARKER" not in content
    assert verifier.journal.result_for("acceptance")["verified"]
    assert not (verifier.root / REVIEW["probe_path"]).exists()


@pytest.mark.parametrize("bad", [
    {**REVIEW, "evidence": ["not_supplied.txt"]}, {k: v for k, v in REVIEW.items() if k != "targets"},
    {**REVIEW, "tests": ["../outside.py"]}, {"verified": True},
])
def test_api_review_cannot_assert_unread_evidence_or_certify_its_own_result(offline, tmp_path, bad):
    queue, calls = offline
    queue.append(response(bad))
    verifier = gate(tmp_path)
    verifier.runner = Mock(side_effect=AssertionError("unapproved tests"))
    result = verifier()
    assert result.status == VERIFY_HARNESS_ERROR and not result.passed
    verifier.runner.assert_not_called()
    assert len(calls) == 1


def test_default_keeps_existing_codex_contract_without_using_real_cli(tmp_path, monkeypatch):
    monkeypatch.delenv("PRAX_PLANNER_MODEL", raising=False)
    monkeypatch.delenv("PRAX_REVIEW_MODEL", raising=False)
    planner = AsyncMock(return_value=LLMResponse(
        [{"type": "text", "text": json.dumps(PLAN)}], stop_reason="end_turn"))
    monkeypatch.setattr(codex, "CodexClient", Mock(return_value=Mock(complete=planner)))
    assert asyncio.run(plan_task("请求", allow_local_acceptance=True)).edit
    assert planner.await_args.kwargs["model_config"].provider == "codex"
    verifier = gate(tmp_path)
    checkout = AsyncMock(return_value=LLMResponse(
        [{"type": "text", "text": json.dumps(REVIEW)}], stop_reason="end_turn"))
    monkeypatch.setattr(codex, "review_checkout", checkout)
    result = verifier._review(verifier.root, {"request": "实现 twice", "prior_targets": []}, verifier.progress)
    assert result == REVIEW and checkout.await_args.args[0] == verifier.root


@pytest.mark.parametrize("status", [200, 403])
def test_messages_transport_and_errors_are_isolated(offline, monkeypatch, status):
    monkeypatch.setattr(decisions, "load_models_config", lambda **kw: {
        "providers": {"test": {"base_url": "https://other.invalid", "format": "anthropic",
                              "models": [{"name": "analyst"}]}}})

    async def post(self, url, *, json, headers):
        assert url == "https://other.invalid/v1/messages" and "tools" not in json
        assert "schema" in json["system"] and json["messages"][0]["role"] == "user"
        return httpx.Response(status, json={"content": [{"type": "text", "text": json_plan}],
                                            "stop_reason": "end_turn", "error": "PRIVATE_MARKER"})

    json_plan = json.dumps(PLAN)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    if status == 200:
        assert asyncio.run(plan_task("修复", allow_local_acceptance=True)).edit
    else:
        with pytest.raises(ValueError) as error:
            asyncio.run(plan_task("修复", allow_local_acceptance=True))
        assert "PRIVATE_MARKER" not in str(error.value)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires offline system sandbox")
def test_reviewer_cannot_waive_a_failing_independent_probe(offline, tmp_path):
    queue, _ = offline
    queue.append(response({**REVIEW, "probe_source":
                           "from calc import twice\ndef test_zero(): assert twice(0)==0\n"}))
    verifier = gate(tmp_path)
    (verifier.root / "calc.py").write_text("def twice(x): return 8\n")
    verdict = verifier()
    assert not verdict.passed and verdict.status == "FEATURE-FAIL"
    assert verifier.journal.result_for("acceptance")["verified"] is False


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError])
def test_connection_error_keeps_type_without_sensitive_values(offline, monkeypatch, error):
    async def broken(*args, **kwargs):
        raise error("PRIVATE_MARKER")
    monkeypatch.setattr(httpx.AsyncClient, "post", broken)
    with pytest.raises(decisions.DecisionTransportError) as caught:
        asyncio.run(decisions.decide("review", {}, "plan", {}, timeout=5))
    assert "PRIVATE_MARKER" not in str(caught.value)
