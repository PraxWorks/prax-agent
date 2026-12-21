"""The model identifies causality. Only real checks may change the verdict."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core import findings
from prax.core.local_acceptance import LocalAcceptance
from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL, VERIFY_REVIEW, VerifyResult
from prax.core.review_context import bind_references
from prax.core.run_journal import RunJournal


def item(kind="independent", **kwargs):
    return {"kind": kind, "path": "other.py", "line": 2, "summary": "另一入口忽略单位",
            "reason": "该入口不参与当前换算", "impact": "旧导出可能展示错误单位",
            "next_step": "单独检查导出值", **kwargs}


@pytest.fixture
def gate(tmp_path):
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "core.py").write_text("units = 1\n")
    (root / "other.py").write_text("def export():\n    return 1\n\n")
    (root / "test_units.py").write_text("def test_units(): assert True\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Test",
                    "-c", "user.email=test@example.invalid", "commit", "-qm", "init"], cwd=root, check=True)
    judge = Mock(return_value=dict(status="ready", tests=["test_units.py"], findings=[item()],
                 assessment="核对换算", criterion="换算正确", evidence=["core.py", "other.py"],
                 probe_path="test_control.py", probe_source="def test_c(): assert True"))
    v = LocalAcceptance(root, "修复换算", "repair", RunJournal(str(tmp_path), "task"),
                        Mock(), lambda: VerifyResult(True), judge=judge,
                        runner=Mock(return_value=(VerifyResult(True), {"cases": [["one", "pass"]]})))
    (root / "core.py").write_text("units = 2\n")
    return v


@pytest.mark.parametrize("kind", list(findings.SIDE))
def test_linked_issue_is_local_only_and_does_not_change_test_scope(gate, kind):
    gate.judge.return_value["findings"] = [item(kind), item(kind)]
    assert gate().passed
    assert gate.runner.call_args.args[2] == ["test_units.py"]
    assert len(gate.runner.call_args.args[3]) == 1
    rows = findings.latest(gate.journal.events())
    assert len(rows) == 1 and next(iter(rows.values()))["parent"] == "task"
    assert "other.py:2" in "\n".join(findings.render(gate.journal.events()))
    assert "单独检查导出值" not in gate.compose("修复", "失败", 1)
    assert gate.judge.call_count == 1


@pytest.mark.parametrize("kind", list(findings.CORE))
def test_contradiction_keeps_checks_and_never_claims_delivery(gate, kind):
    gate.judge.return_value["findings"] = [item(kind)]
    assert gate().status == VERIFY_REVIEW and gate.runner.called
    assert not findings.latest(gate.journal.events())


def test_same_cause_stays_in_repair_and_old_probe_survives(gate):
    gate.judge.return_value.update(status="defect", findings=[item("same_cause"), item()])
    gate.runner.return_value = (VerifyResult(False, "反例失败", VERIFY_FEATURE_FAIL),
                                {"cases": [["edge", "failure"]]})
    assert gate().status == VERIFY_FEATURE_FAIL and gate.last_failure == ["edge"]
    assert "单独检查导出值" not in gate.compose("修复", "失败", 1)
    gate.judge.return_value.update(status="ready", findings=[], probe_path="", probe_source="")
    gate.runner.return_value = (VerifyResult(True), {"cases": [["edge", "pass"]]})
    (gate.root / "core.py").write_text("units = 3\n")
    assert gate().passed and set(gate.runner.call_args.args[3]) == {"test_control.py"}


@pytest.mark.parametrize("path,line", [("../other.py", 2), ("/tmp/outside", 1), (".env", 1),
                                      ("core.py", 1), ("other.py", 99), ("other.py", 3)])
def test_unsubstantiated_independent_defect_cannot_bypass_acceptance(gate, path, line):
    gate.judge.return_value["findings"] = [item(path=path, line=line)]
    assert not gate().passed
    assert not findings.latest(gate.journal.events())


def test_review_block_and_failed_required_tests_survive_side_findings(gate):
    gate.judge.return_value.update(status="blocked")
    assert gate().status == VERIFY_REVIEW and not gate.runner.called
    assert len(findings.latest(gate.journal.events())) == 1


def test_alias_and_shifted_line_bind_to_baseline_and_become_stale(gate):
    path = gate.root / "other.py"
    path.write_text("# heading\n" + path.read_text())
    gate.judge.return_value = bind_references(
        {**gate.judge.return_value, "findings": [item(path="@2", line=3)]},
        {"@2": "other.py"}, gate.original)
    assert gate().passed
    saved = gate.journal.result_for("finding")
    assert saved["before_line"] == 2 and saved["line"] == 3
    path.write_text("other = 1\n")
    gate.judge.return_value.update(findings=[], probe_path="", probe_source="")
    assert gate().passed
    assert gate.journal.result_for("finding")["state"] == "needs_review"


def test_baseline_is_a_blocking_report_not_a_scope_decision(gate):
    findings.record_prior(gate.journal, {"case_files": {"red": "test_units.py"}}, {"red"}, 1, "c")
    assert "阻塞原任务" in "\n".join(findings.render(gate.journal.events()))
    assert gate.journal.result_for("finding")["kind"] == "baseline"



LEAD = "附带线索｜other.py｜2｜导出值没有单位｜可能误读｜另一条既有入口｜补导出验证"


def test_worker_lead_is_preserved_but_not_used_to_accept_or_repair(gate):
    gate.judge.return_value.update(findings=[])
    gate.journal.record("step", output={"text": "执行报告\n" + LEAD + "\n" + LEAD})
    gate.runner.return_value = (VerifyResult(False, "实际失败", VERIFY_FEATURE_FAIL),
                                {"cases": [["edge", "failure"]]})
    assert gate().status == VERIFY_FEATURE_FAIL
    events = gate.journal.events()
    assert not findings.latest(events)
    note, = [e["output"] for e in events if e["step"] == "worker_note"]
    assert note["before_line"] == 2 and note["parent"] == "task"
    output = "\n".join(findings.render(events))
    assert "未经独立核实" in output and "补导出验证" in output
    assert "补导出验证" not in str(gate.judge.call_args.args[1])
    assert "补导出验证" not in gate.compose("修复", "失败", 1)
    (gate.root / "other.py").write_text("def export():\n    return 0\n")
    gate()
    assert "源码已变" in "\n".join(findings.render(gate.journal.events()))


@pytest.mark.parametrize("line", [
    "旧入口有问题，要修复", LEAD.replace("other.py", "../other.py"),
    LEAD.replace("other.py｜2", "core.py｜1"), LEAD.replace("｜2｜", "｜0｜"),
    LEAD.replace("｜2｜", "｜3｜"), LEAD.replace("｜2｜", "｜x｜"),
    LEAD.replace("补导出验证", ""), LEAD + "｜多余字段",
])
def test_worker_leads_require_declared_fields_and_original_location(gate, line):
    gate.judge.return_value.update(findings=[])
    gate.journal.record("step", output={"text": line})
    assert gate().passed
    assert not findings.render(gate.journal.events())


def test_worker_and_verifier_same_item_displays_once_preserving_provenance(gate):
    gate.journal.record("step", output={"text": LEAD.replace("导出值没有单位", item()["summary"])})
    assert gate().passed
    events = gate.journal.events()
    assert len(findings.latest(events)) == 1
    assert len([e for e in events if e["step"] == "worker_note"]) == 1
    assert "\n".join(findings.render(events)).count(item()["summary"]) == 1


def linked(gate, *, issues=(), red=False, names=("test_control.test_c#1",)):
    gate.judge.return_value.update(
        targets=[dict(quote="修复换算", expect="换算后单位正确",
                      checks=[dict(path="test_control.py", test="test_c")])],
        findings=list(issues))
    gate.runner.return_value = (
        VerifyResult(False, "反例失败", VERIFY_FEATURE_FAIL) if red else VerifyResult(True),
        {"cases": [[name, "failure" if red else "pass"] for name in names],
         "case_files": {name: "test_control.py" for name in names}})


@pytest.mark.parametrize("kind", ["independent", "decision", "suggestion"])
def test_related_issue_cannot_be_deferred_or_trigger_edits(gate, kind):
    linked(gate, issues=[item(kind, target="修复换算")], red=True)
    result = gate()
    assert not result.passed and result.status != VERIFY_FEATURE_FAIL
    assert "单独检查导出值" in result.output and "修复换算" in result.output
    assert not gate.runner.called and not gate.last_failure
    assert gate.journal.result_for("scope_check")["action"] == "hold"
    assert not findings.latest(gate.journal.events())


@pytest.mark.parametrize("kind", ["goal", "same_cause", "regression"])
def test_boundaries_require_actual_failures_and_scoped_feedback(gate, kind):
    linked(gate, issues=[item(kind, path="core.py", target="修复换算"), item(target="")],
           red=True, names=("test_control.test_c#1", "test_control.test_c#2"))
    gate.judge.return_value.update(assessment="无关处另修导出", strategy="另修导出")
    assert gate().status == VERIFY_FEATURE_FAIL
    receipt = gate.journal.result_for("acceptance")
    assert len(receipt["targets"][0]["failed"]) == 2
    assert "按原授权" in receipt["handling"]
    prompt = gate.compose("修复", receipt["summary"], 1)
    assert "修复换算" in prompt and "单独检查导出值" not in prompt and "另修导出" not in prompt
    assert len(findings.latest(gate.journal.events())) == 1
    (gate.root / "core.py").write_text("units = 3\n")
    linked(gate, names=("test_control.test_c#1", "test_control.test_c#2"))
    gate.judge.return_value.update(probe_path="", probe_source="", targets=[])
    assert gate().passed
    assert gate.judge.call_args.args[1]["prior_targets"] == gate.targets
    assert "通过 2/2" in "\n".join(findings.render_targets(gate.journal.result_for("acceptance")))


@pytest.mark.parametrize("error", ["invented", "blank", "unknown", "ambiguous", "no_probe",
                                   "unmapped_failure", "unrun", "no_target", "conflict"])
def test_no_green_receipt_or_write_on_missing_or_conflicting_proof(gate, error):
    names = ("test_control.test_c#1",)
    if error == "ambiguous":
        names = ("test_control.A.test_c#1", "test_control.B.test_c#2")
    if error == "unmapped_failure":
        names += ("test_control.test_export#2",)
    linked(gate, red=error == "unmapped_failure", names=names)
    review = gate.judge.return_value
    target = review["targets"][0]
    if error == "invented":
        target["quote"] = "重做导出"
    if error == "blank":
        target["quote"] = " "
    if error == "unknown":
        target["checks"][0]["test"] = "test_missing"
    if error == "no_probe":
        target["checks"][0]["path"] = "test_units.py"
        gate.runner.return_value[1]["case_files"][names[0]] = "test_units.py"
    if error == "unrun":
        gate.runner.return_value[1]["cases"] = []
    if error == "no_target":
        review["targets"] = []
    if error == "conflict":
        review["findings"] = [item("goal", target="修复换算"), item(target="")]
    verdict = gate()
    assert not verdict.passed and verdict.status != VERIFY_FEATURE_FAIL
    assert not gate.last_failure and not gate.journal.result_for("repair_decision")
    assert not findings.latest(gate.journal.events())


def test_earlier_green_variants_and_goal_cannot_disappear(gate):
    linked(gate, names=("test_control.test_c#1", "test_control.test_c#2"))
    assert gate().passed
    linked(gate)
    gate.judge.return_value.update(probe_path="", probe_source="", targets=[])
    assert gate().status == VERIFY_REVIEW
    assert gate.journal.result_for("acceptance")["targets"][0]["missing"]
    linked(gate)
    gate.judge.return_value["targets"][0]["expect"] = "换算不再有要求"
    assert "发生变化" in gate().output


def test_unassigned_red_needs_verified_regression_to_stay_actionable(gate):
    linked(gate, names=("test_control.test_c#1", "test_control.other#2"), red=True)
    gate._attribute = Mock(side_effect=lambda *_: setattr(
        gate, "attribution", {"examples": [{"case": "test_control.other#2", "kind": "regression"}]}))
    assert gate().status == VERIFY_FEATURE_FAIL
    assert gate.journal.result_for("acceptance")["regressions"] == ["test_control.other#2"]
    assert sorted(gate.last_failure) == ["test_control.other#2", "test_control.test_c#1"]


def test_separate_findings_and_target_checks_can_share_file_aliases(gate):
    linked(gate, issues=[item(target=""), item(target="", summary="另一独立问题")])
    review = gate.judge.return_value
    review["targets"][0]["checks"].append({"path": "@1", "test": "test_units"})
    gate.judge.return_value = bind_references(review, {"@1": "test_units.py"}, gate.original)
    data = gate.runner.return_value[1]
    data["cases"].append(["test_units.test_units#3", "pass"])
    data["case_files"]["test_units.test_units#3"] = "test_units.py"
    assert gate().passed and len(findings.latest(gate.journal.events())) == 2
    assert gate.journal.result_for("acceptance")["targets"][0]["passed"] == 2
