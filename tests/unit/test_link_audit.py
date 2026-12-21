"""Exercise the full second review with injected verdicts and replay reports."""

from copy import deepcopy

import pytest

from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL, VERIFY_REVIEW, VerifyResult

from .test_findings import gate as gate


OLD = "test_sign.test_sign#1"
ZERO = "test_control.test_zero#1"
SCALE = "test_scale.test_scale#1"


def target(quote, expect, method):
    path = "test_control.py" if method == "test_zero" else method + ".py"
    return dict(quote=quote, expect=expect, checks=[dict(path=path, test=method, assertion=1)])


@pytest.fixture
def recheck(gate):
    # Simulate a first review which accepted an irrelevant check on the first goal.
    gate.goal = "修复换算，保留零值"
    (gate.root / "test_scale.py").write_text("from core import units\ndef test_scale(): assert units == 2\n")
    (gate.root / "test_sign.py").write_text("from core import units\ndef test_sign(): assert units > 0\n")
    gate.judge.return_value.update(
        tests=["test_sign.py"], findings=[], probe_source="from core import units\ndef test_zero(): assert 0 * units == 0",
        targets=[target("修复换算", "单位为二", "test_sign"), target("保留零值", "零保持不变", "test_zero")],
    )
    gate.runner.return_value = (VerifyResult(True), {
        "cases": [[OLD, "pass"], [ZERO, "pass"]],
        "case_files": {OLD: "test_sign.py", ZERO: "test_control.py"},
    })
    assert gate().passed
    gate.judge.return_value.update(
        tests=["test_scale.py"], probe_path="", probe_source="",
        targets=[target("修复换算", "单位为二", "test_scale")],
        link_audit=[dict(id=2, action="keep", assertion=1, reason="零输入转换后仍为零"),
                    dict(id=1, action="remove", assertion=0, reason="只验证正数，不能证明换算单位")],
    )
    gate.runner.return_value = (VerifyResult(True), {
        "cases": [[OLD, "pass"], [ZERO, "pass"], [SCALE, "pass"]],
        "case_files": {OLD: "test_sign.py", ZERO: "test_control.py", SCALE: "test_scale.py"},
    })
    return gate


def test_second_review_replaces_a_link_without_losing_the_original_suite(recheck):
    prior = deepcopy(recheck.targets)
    assert recheck().passed
    payload = recheck.judge.call_args.args[1]
    assert payload["prior_targets"] == prior
    assert [(r["id"], r["goal"], r["test"]) for r in payload["link_candidates"]] == [
        (1, 1, "test_sign"), (2, 2, "test_zero")]
    assert payload["link_candidates"][0]["sites"] == [[1, 2, "assert units > 0"]]
    assert recheck.runner.call_args.args[2] == ["test_sign.py", "test_scale.py"]
    assert set(recheck.runner.call_args.args[3]) == {"test_control.py"}
    assert recheck.targets == [target("修复换算", "单位为二", "test_scale"), prior[1]]
    log = recheck.journal.result_for("link_audit")
    receipt = recheck.journal.result_for("acceptance")
    assert log["attempt"] == receipt["attempt"] == 2
    assert log["candidate"] == receipt["candidate"]
    assert [(r["quote"], r["action"]) for r in log["items"]] == [("修复换算", "remove"), ("保留零值", "keep")]
    assert receipt["corrections"] == [log["items"][0]]
    assert receipt["targets"][0]["cases"] == [[SCALE, "pass"]]


@pytest.mark.parametrize("problem", ["missing", "different_path", "failed"])
def test_retired_link_cannot_hide_a_lost_or_failing_test(recheck, problem):
    report = recheck.runner.return_value[1]
    if problem == "missing":
        report["cases"].pop(0)
    elif problem == "different_path":
        report["case_files"][OLD] = "test_scale.py"
    else:
        report["cases"][0][1] = "failure"
        recheck.runner.return_value = (VerifyResult(False, "原测试失败", VERIFY_FEATURE_FAIL), report)
    assert recheck().status == VERIFY_REVIEW
    receipt = recheck.journal.result_for("acceptance")
    assert receipt["unassigned" if problem == "failed" else "lost_cases"] == [OLD]
    assert all(not row["failed"] for row in receipt["targets"])
    assert not recheck.last_failure


@pytest.mark.parametrize("problem", ["missing_audit", "incomplete", "duplicate", "unknown", "blank",
                                     "uncertain", "uncovered", "weakened", "readded", "alias"])
def test_invalid_correction_cannot_rewrite_goals_or_authorize_delivery(recheck, problem):
    prior = deepcopy(recheck.targets)
    answer = recheck.judge.return_value
    rows = answer["link_audit"]
    if problem == "missing_audit":
        del answer["link_audit"]
    elif problem == "incomplete":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "unknown":
        rows[0]["id"] = 3
    elif problem == "blank":
        rows[1]["reason"] = " "
    elif problem == "uncertain":
        rows[1].update(action="uncertain", reason="无法确认单位")
    elif problem == "uncovered":
        answer["targets"] = []
    elif problem == "weakened":
        answer["targets"][0]["expect"] = "非负单位"
    else:
        revoked = deepcopy(prior[0])
        if problem == "alias":
            revoked["checks"][0]["test"] = "Other.test_sign"
        answer["targets"].append(revoked)
    verdict = recheck()
    assert not verdict.passed and verdict.status != VERIFY_FEATURE_FAIL
    assert recheck.targets == prior
    assert recheck.runner.call_count == 1
    assert not recheck.journal.result_for("acceptance")["verified"]
    if problem == "uncertain":
        assert recheck.journal.result_for("link_audit")["items"][0]["action"] == "uncertain"
        assert "无法确认单位" in verdict.output
