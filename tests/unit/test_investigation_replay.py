"""Use the real Prax loop. Only the model and OS process are replaced here."""
import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from prax.core.llm_client import LLMResponse, ModelConfig
from prax.investigation import cli, replay
from prax.investigation.codex import CodexReplyError, CodexTurnError
from prax.investigation.evidence import Evidence, ReadProject
from prax.investigation.runtime import investigate

GOAL = "设备重启后，进度应该还在吗？帮我复现，先别改。"
RULE = "重启应恢复最近一次存档。"
FINDING = {"path": "resume.py", "lines": [1, 2], "source": "guide.md", "quote": RULE,
           "explanation": "重启后进度丢失。"}


def call(name, ident, **params):
    return LLMResponse([{"id": ident, "type": "tool_use", "name": name, "input": params}], "tool_use")


def assessment(status="failed", gaps=None, *, usage=None, **changes):
    data = {"status": status, "finding": FINDING | changes, "gaps": gaps or []}
    return LLMResponse([{"type": "text", "text": json.dumps(data)}], "end_turn", usage=usage)


READ = call("read_project", "one", paths=["guide.md", "resume.py"])
EXECUTE = call("run_python", "two", path="resume.py")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "guide.md").write_text("# 保存\n" + RULE)
    (tmp_path / "resume.py").write_text("print(15); print(0)")
    run = AsyncMock(return_value=(0, "15\n0\n"))
    monkeypatch.setattr(replay, "run_python", run)
    return tmp_path, run


def trial(project, *replies, **config):
    client = AsyncMock()
    client.complete.side_effect = replies
    result = asyncio.run(investigate(
        project[0], GOAL, client=client, model_config=ModelConfig("test", "test", "", "", "openai"),
        **({"allow_python": True} | config)))
    return result, client


def test_review_has_original_output_but_not_first_judgment(project):
    report, client = trial(project, READ, EXECUTE, assessment(), EXECUTE, assessment(lines=[2]))
    assert report["status"] == "failed"
    assert report["finding"] == FINDING | {"run_id": "r1", "line": 2, "output": ["15", "0"]}
    assert project[1].await_count == 1
    review = json.loads(client.complete.await_args.kwargs["messages"][0]["content"])
    assert review["request"] == GOAL and review["project"]["runs"][0]["stdout"] == "15\n0\n"
    assert "explanation" not in str(review)


def test_report_attributes_different_gaps_to_their_source(project, capsys):
    report, _ = trial(project, READ, EXECUTE,
                      assessment("unverified", gaps=["缺少规则", "未提供版本"]),
                      assessment("unverified", gaps=["没有适用细则", "未提供版本"]))
    cli._render(report)
    rendered = capsys.readouterr().out
    assert "初查缺口  缺少规则" in rendered
    assert "复核缺口  没有适用细则" in rendered
    assert rendered.count("未提供版本") == 1


def test_trace_source_labels_do_not_modify_receipts_or_rule_text():
    files = {"calc.py": "def quantity():\r\n    return 4\r\n", "rules.md": "First\r\nSecond",
             "blank.py": "\n" * 1024}
    evidence = Evidence(files)
    numbered = ReadProject(evidence, number_source=True)
    response = asyncio.run(numbered.execute({"paths": list(files)}))
    expected = {**files, "calc.py": "1|def quantity():\n2|    return 4\n3|"}
    assert json.loads(response.content) == numbered.view(evidence.read) == expected
    assert ReadProject(evidence).view(evidence.read) == evidence.read == files


def test_limitations_keep_measurements(project):
    partial = assessment("unverified", ["没有明确规定存档时间。"])
    report, _ = trial(project, READ, EXECUTE, partial, partial)
    assert report["status"] == "unverified"
    assert report["gaps"] == ["没有明确规定存档时间。"]
    assert report["finding"]["output"] == ["15", "0"]


@pytest.mark.parametrize("changes", [
    {"lines": []}, {"lines": [3]}, {"lines": [0]}, {"lines": [True]}, {"lines": [1, 1]},
    {"path": "../other.py"}, {"quote": "虚构规则"}, {"source": "resume.py"}, {"source": "fake.md"},
    {"output": ["15"]}, {"explanation": ""}, {"status": "passed", "gaps": ["missing"]},
    {"status": "unverified"}, {"status": "incorrect"},
])
def test_refuses_unsubstantiated_finding(project, changes):
    report, _ = trial(project, READ, EXECUTE, assessment(**changes))
    assert report["status"] == "unverified" and not report["finding"]


def test_disagreement_preserves_both_reports(project):
    report, _ = trial(project, READ, EXECUTE, assessment(), assessment("passed"))
    assert report["status"] == "unverified" and not report["finding"]
    assert [r["assessment"]["status"] for r in report["trace"] if "assessment" in r] == ["failed", "passed"]


def test_receipt_id_resolves_the_path_without_accepting_an_invented_path(project):
    claim = {k: v for k, v in FINDING.items() if k != "path"}
    claim["run_id"] = "r1"

    def response(finding):
        data = {"status": "failed", "finding": finding, "gaps": []}
        return LLMResponse([{"type": "text", "text": json.dumps(data)}], "end_turn")

    report, _ = trial(project, READ, EXECUTE, response(claim), response(claim))
    assert report["finding"]["path"] == "resume.py"
    assert report["finding"]["run_id"] == "r1"
    for bad in (claim | {"path": "resume.py:read"}, claim | {"run_id": "r2"},
                {k: v for k, v in claim.items() if k != "run_id"}):
        report, _ = trial(project, READ, EXECUTE, response(bad))
        assert report["status"] == "unverified" and report["finding"] is None


def test_disagreement_displays_only_shared_facts(project, capsys):
    report, _ = trial(project, READ, EXECUTE, assessment(), assessment("passed", lines=[2]))
    cli._render(report)
    text = capsys.readouterr().out
    assert "stdout #2  0" in text and "stdout #1" not in text
    assert "初查与复核结论不一致" in text and FINDING["explanation"] not in text
    report, _ = trial(project, READ, EXECUTE, assessment(lines=[1]), assessment(lines=[2]))
    assert report["status"] == "unverified"


@pytest.mark.parametrize("reverse", [False, True])
def test_keep_shared_measurements_without_publishing_a_disputed_conclusion(project, reverse):
    uncertain = assessment("unverified", ["不知道存档时间。"], explanation="只确认了两次进度。")
    claims = [assessment("passed"), uncertain]
    if reverse:
        claims.reverse()
    report, _ = trial(project, READ, EXECUTE, *claims)
    assert report["status"] == "unverified"
    assert report["finding"]["output"] == ["15", "0"]
    assert report["finding"]["explanation"] == "只确认了两次进度。"
    assert report["gaps"] == ["不知道存档时间。"]


def test_codex_protocol_failure_is_distinguishable_from_connection_failure(project):
    report, _ = trial(project, CodexTurnError("Invalid or incomplete Codex investigation turn."))
    assert report["status"] == "error"
    assert report["gaps"] == ["Invalid or incomplete Codex investigation turn."]


def test_script_not_available_without_explicit_permission(project):
    report, _ = trial(project, READ, EXECUTE, allow_python=False)
    assert report["status"] == "error" and "finding" not in report
    with pytest.raises(ValueError):
        trial(project, allow_python="no")
    trial(project, EXECUTE, assessment())
    project[1].assert_not_called()


@pytest.mark.parametrize("returned", [(1, "not OK"), (0, "token=private"), (0, "bad\x1b[31m")])
def test_failed_or_filtered_receipt_cannot_be_used(project, returned):
    project[1].return_value = returned
    report, _ = trial(project, READ, EXECUTE, assessment())
    assert report["status"] == "unverified" and report["finding"] is None
    assert "private" not in str(report)


def test_no_sandbox_does_not_fall_back(project):
    project[1].side_effect = ValueError("Unavailable")
    incomplete = LLMResponse([{"type": "text", "text": json.dumps({
        "status": "unverified", "finding": None, "gaps": ["No sandbox."]})}], "end_turn")
    report, _ = trial(project, READ, EXECUTE, incomplete)
    assert report["status"] == "blocked" and report["finding"] is None


def test_script_limit_counts_failures_and_caches_repeats(project):
    data = Evidence({f"{n}.py": "pass" for n in range(5)})
    data.read.update(data.files)
    scripts = replay.RunPython(replay.Replay(data, scripts=True, api=False))
    project[1].return_value = (1, "")
    for key in ("0", "0", "1", "2", "3", "4"):
        result = asyncio.run(scripts.execute({"path": f"{key}.py"}))
        assert result.is_error
    assert project[1].await_count == 4


def test_project_change_disqualifies_receipts(project):
    def change(*args):
        (project[0] / "guide.md").write_text("Changed")
        return 0, "15\n0\n"
    project[1].side_effect = change
    report, _ = trial(project, READ, EXECUTE, assessment(), assessment())
    assert report["status"] == "unverified"
    assert not report["trace"] and not report["finding"]


def test_cli_reproduction(project, monkeypatch, capsys):
    client = AsyncMock()
    client.complete.side_effect = [READ, EXECUTE, assessment(), assessment()]
    monkeypatch.setattr(cli, "CodexClient", lambda: client)
    assert cli.main(["investigate", GOAL, "--root", str(project[0]), "--allow-python", "--codex"]) == 1
    output = capsys.readouterr().out
    assert "guide.md#2" in output and "stdout #2  0" in output


@pytest.mark.parametrize("issue", [asyncio.TimeoutError(), CodexReplyError("bad reply")])
def test_one_budgeted_model_retry_does_not_repeat_execution(project, issue):
    report, client = trial(project, READ, EXECUTE, issue, assessment(), assessment(), retry_model=True)
    assert report["status"] == "failed" and report["metrics"]["iterations"] == 5
    assert [r["turn"] for r in report["metrics"]["attempts"] if r.get("retry")] == [3]
    assert report["metrics"]["usage"] is None
    assert all(r["usage"] is None for r in report["metrics"]["attempts"])
    assert client.complete.await_args_list[2].kwargs["messages"] == client.complete.await_args_list[3].kwargs["messages"]
    project[1].assert_awaited_once()


def test_reported_usage_is_counted_once_per_attempt_across_retry_and_review(project):
    usage = {"input_tokens": 120, "output_tokens": 18}
    review = {"input_tokens": 7, "cached_input_tokens": 0}
    issue = CodexReplyError("incomplete", usage=usage)
    report, _ = trial(project, READ, EXECUTE, issue, assessment(usage=usage), assessment(usage=review),
                      retry_model=True)
    metrics = report["metrics"]
    assert report["status"] == "failed" and metrics["iterations"] == 5
    assert [r["usage"] for r in metrics["attempts"]] == [None, None, usage, usage, review]
    assert metrics["attempts"][2]["result"] == "malformed_reply"
    assert metrics["usage"] == {"input_tokens": 247, "output_tokens": 36, "cached_input_tokens": 0}


@pytest.mark.parametrize(("error", "result"), [(CodexTurnError, "rejected"), (CodexReplyError, "malformed_reply")])
def test_terminal_reply_keeps_reported_usage(project, error, result):
    usage = {"input_tokens": 42}
    report, _ = trial(project, error("invalid", usage=usage))
    attempt, = report["metrics"]["attempts"]
    assert report["status"] == "error" and attempt["result"] == result
    assert report["metrics"]["usage"] == attempt["usage"] == usage


def test_retry_never_extends_budget_or_retries_unknown_activity(project):
    report, client = trial(project, READ, asyncio.TimeoutError(), EXECUTE, assessment(), assessment(),
                           retry_model=True, max_turns=4)
    assert report["status"] == "unverified" and client.complete.await_count == 4
    report, client = trial(project, CodexTurnError("rejected activity"), READ, EXECUTE, retry_model=True)
    assert report["status"] == "error" and client.complete.await_count == 1
    report, client = trial(project, asyncio.TimeoutError(), asyncio.TimeoutError(), READ, retry_model=True)
    assert report["status"] == "error" and client.complete.await_count == 2
    assert [(a["result"], a["usage"]) for a in report["metrics"]["attempts"]] == [("timeout", None)] * 2


def test_invalid_finding_correction_is_tools_off_and_uses_same_budget(project):
    report, client = trial(project, READ, EXECUTE, assessment(lines=[99]), assessment(), assessment(),
                           retry_model=True)
    assert report["status"] == "failed" and report["metrics"]["iterations"] == 5
    assert not client.complete.await_args_list[3].kwargs["tools"]
    assert {"correction": "invalid_finding"} in report["trace"]
    assert report["metrics"]["attempts"][2]["result"] == "invalid_finding"
    project[1].assert_awaited_once()


def test_api_is_optional_and_different_calls_cannot_share_a_receipt(project, monkeypatch):
    response = '{"method":"value","result":0}\n'
    runner = AsyncMock(return_value=(0, response))
    monkeypatch.setattr(replay, "run_scenario", runner)
    def action(ident, value):
        return call("run_scenario", ident, path="resume.py", class_name="Save", args=[],
                    steps=[{"method": "value", "args": [value]}])
    denied, _ = trial(project, READ, action("a", False))
    assert denied["status"] == "error" and not runner.await_count
    denied, _ = trial(project, READ, EXECUTE, allow_python=False, allow_api=True)
    assert denied["status"] == "error" and not project[1].await_count
    r1 = assessment(lines=[1], run_id="r1")
    r2 = assessment(lines=[1], run_id="r2")
    result, _ = trial(project, READ, action("a", False), r1, action("b", 0), r2, allow_api=True)
    assert result["status"] == "unverified" and not result["finding"]
    assert runner.await_count == 2


def test_api_cache_is_independent_of_protocol_key_order(project, monkeypatch, capsys):
    runner = AsyncMock(return_value=(0, '{"method":"load","result":0}\n'))
    monkeypatch.setattr(replay, "run_scenario", runner)
    step = {"method": "load", "args": [3]}
    params = {"path": "resume.py", "class_name": "Save", "args": [100]}
    a = call("run_scenario", "a", **params, steps=[step])
    b = call("run_scenario", "b", **params, steps=[dict(reversed(list(step.items())))])
    finding = assessment(lines=[1], run_id="r1")
    result, _ = trial(project, READ, a, finding, b, finding, allow_python=False, allow_api=True)
    assert result["status"] == "failed" and result["finding"]["run_id"] == "r1"
    runner.assert_awaited_once()
    cli._render(result)
    output = capsys.readouterr().out
    assert "Save  [100]" in output and "load  [3]" in output and "r1" in output


def test_verify_cli_never_calls_model(project, tmp_path, monkeypatch, capsys):
    report, _ = trial(project, READ, EXECUTE, assessment(), assessment())
    path = tmp_path / "result.json"
    path.write_text(json.dumps(report))
    monkeypatch.setattr(cli, "CodexClient", lambda: pytest.fail("provider used for verification"))
    monkeypatch.setattr(cli, "LLMClient", lambda: pytest.fail("provider used for verification"))
    args = ["investigate", "--root", str(project[0]), "--verify-report", str(path)]
    assert cli.main(args) == 2
    assert cli.main([*args, "--allow-python"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    assert project[1].await_count == 2
