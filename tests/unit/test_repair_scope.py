"""Keep repair authorization narrower than the complete set of mandatory rechecks."""
from __future__ import annotations

import sys
from unittest.mock import Mock

import pytest

from prax.core.baseline_diagnosis import compare_observations
from prax.core.local_replay import replay
from prax.core.orchestrator_loop import (
    VERIFY_FEATURE_FAIL,
    VERIFY_HARNESS_ERROR,
    VERIFY_REVIEW,
    OrchestratorLoop,
    StepResult,
    VerifyResult,
)

from .test_findings import gate as gate  # noqa: PLC0414
from .test_findings import item

PROBE = "test_control.py"
CASE = "test_control.test_pair#variant"


def paired(gate):
    gate.goal = "修复换算，保留零值"
    gate.judge.return_value.update(
        status="defect", findings=[item("goal", path="core.py", line=1, target="修复换算")],
        probe_source="from core import units\ndef test_pair():\n    assert (units, 0 * units) == (3, 0)\n",
        targets=[{"quote": q, "expect": e,
                  "checks": [{"path": PROBE, "test": "test_pair", "assertion": 1}]}
                 for q, e in (("修复换算", "乘三"), ("保留零值", "零不变"))],
    )
    proof = {"runner": "pytest", "reports": ["digest"], "phase": "assertion", "exit": 1,
             "cases": [[CASE, "failure"]], "case_files": {CASE: PROBE},
             "diagnostics": [{"case": CASE, "exception": "AssertionError", "phase": "assertion", "test_line": 3}]}
    gate.runner.return_value = (VerifyResult(False, "共同检查失败"), proof)
    return proof


@pytest.mark.parametrize("gap", [
    "no_objection", "no_evidence", "other_line", "wrong_phase", "repeat", "skip",
    "truncated", "lost", "non_probe", "unknown", "missing_ordinal", "other_goal",
])
def test_shared_failure_needs_independent_scope_and_complete_proof(gate, gap):
    proof = paired(gate)
    plan = gate.judge.return_value
    if gap == "no_objection":
        plan.update(status="ready", findings=[])
    elif gap == "no_evidence":
        plan.update(evidence=["other.py"])
    elif gap == "other_line":
        proof["diagnostics"][0]["test_line"] = 2
    elif gap == "wrong_phase":
        proof["diagnostics"][0]["phase"] = "test_exception"
    elif gap == "repeat":
        proof["cases"].append([CASE, "pass"])
    elif gap == "skip":
        proof["skipped"] = 1
    elif gap == "truncated":
        proof["diagnostics"].clear()
    elif gap == "lost":
        gate.required_cases[PROBE] = {"test_pair": {"old": 1}}
    elif gap == "non_probe":
        proof["case_files"][CASE] = "test_units.py"
    elif gap == "unknown":
        proof["cases"].append(["unrelated", "failure"])
    elif gap == "missing_ordinal":
        plan["targets"][0]["checks"][0]["assertion"] = 7
    elif gap == "other_goal":
        plan["findings"][0]["target"] = "未提出的目标"
    assert gate().status == VERIFY_REVIEW
    assert not gate.last_failure and not gate.journal.result_for("repair_decision")


def test_same_probe_different_failed_line_is_recorded(gate):
    proof = paired(gate)
    old = {**proof, "diagnostics": [{**proof["diagnostics"][0], "test_line": 4}]}
    assert compare_observations(proof, old, {PROBE})[0]["kind"] == "changed_failure"
    assert compare_observations(proof, proof, {PROBE})[0]["kind"] == "paired_red"


def test_green_namesakes_hold_acceptance_but_not_a_proven_regression(gate):
    proof = paired(gate)
    plan = gate.judge.return_value
    for owner in ("A", "B"):
        case = f"test_control.{owner}.test_zero#1"
        proof["cases"].append([case, "pass"])
        proof["case_files"][case] = PROBE
    plan["targets"][1]["checks"].append({"path": PROBE, "test": "test_zero", "assertion": 1})
    gate._attribute = Mock(side_effect=lambda *_: setattr(
        gate, "attribution", {"examples": [{"case": CASE, "kind": "regression"}]}))
    assert gate().status == VERIFY_FEATURE_FAIL and gate.last_failure == [CASE]
    assert gate.journal.result_for("acceptance")["targets"][1]["missing"][0]["ambiguous_green"]
    plan.update(status="ready", findings=[], targets=[], probe_source="", probe_path="",
                link_audit=[{"id": i, "action": "keep", "reason": "保留复测", "assertion": 1} for i in (1, 2, 3)])
    proof.update(phase="pass", exit=0, diagnostics=[])
    proof["cases"][0][1] = "pass"
    gate.runner.return_value = VerifyResult(True), proof
    assert gate().status == VERIFY_REVIEW
    assert not gate.journal.result_for("acceptance")["verified"]


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the native offline sandbox")
@pytest.mark.parametrize("fixed", [True, False])
def test_real_loop_rechecks_all_cases_after_worker_receives_shared_failure(gate, fixed):
    paired(gate)
    gate.runner, gate.diagnose = replay, True
    worker = Mock()
    commands = []

    def execute(task, **kwargs):
        commands.append(task)
        if len(commands) == 2:
            (gate.root / "core.py").write_text(f"units = {3 if fixed else 4}\n")
            gate.judge.return_value.update(
                status="ready", findings=[], targets=[], probe_path="", probe_source="",
                link_audit=[{"id": i, "action": "keep", "assertion": 1, "reason": "核对两个输出"}
                            for i in (1, 2)])
        return StepResult("执行器声称已完成")

    worker.run.side_effect = execute
    outcome = OrchestratorLoop(journal=gate.journal, executor=worker, verifier=gate,
                               compose=gate.compose, max_iterations=2).run(gate.goal)
    assert len(commands) == 2 and "共同检查失败" in commands[1] and "test_pair" in commands[1]
    reports = [e["output"] for e in gate.journal.events() if e["step"] == "acceptance_tests"]
    assert len(reports) == 2
    assert reports[0]["case_files"] == reports[1]["case_files"]
    assert reports[0]["failure"] == 1 and reports[1]["failure"] == int(not fixed)
    assert reports[0]["probes"] == reports[1]["probes"]
    assert outcome.verified is fixed
    first = next(e["output"] for e in gate.journal.events() if e["step"] == "acceptance")
    assert first["shared_failures"] and all(not t["failed"] for t in first["targets"])


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the native offline sandbox")
def test_mixed_call_exception_is_visible_and_never_authorizes_repair(gate):
    paired(gate)
    gate.runner, gate.diagnose = replay, True
    gate.judge.return_value["probe_source"] += "def test_other(): raise ValueError('private')\n"
    result = gate()
    assert result.status == VERIFY_HARNESS_ERROR and not gate.last_failure
    assert "断言失败与测试调用异常并存" in result.output and "private" not in result.output


@pytest.mark.parametrize("ordinal", [None, 0])
def test_setup_failure_cannot_turn_helper_into_permission(gate, ordinal):
    proof = paired(gate)
    plan = gate.judge.return_value
    plan["probe_source"] = ("def test_pair():\n    setup()\n    check_both()\n"
                            "def test_first(): assert n == 3\ndef test_second(): assert z == 0\n")
    proof["diagnostics"][0]["test_line"] = 2
    for target, method in zip(plan["targets"], ("test_first", "test_second")):
        link = target["checks"][0]
        if ordinal is None:
            del link["assertion"]
        else:
            link["assertion"] = ordinal
        target["checks"].append({"path": PROBE, "test": method, "assertion": 1})
        case = f"test_control.{method}#variant"
        proof["case_files"][case] = PROBE
        proof["cases"].append([case, "pass"])
    assert gate().status == VERIFY_REVIEW
    assert not gate.last_failure
    assert gate.journal.result_for("acceptance")["unassigned"] == [CASE]


def test_legacy_multi_assertion_methods_cannot_infer_an_ordinal(gate):
    paired(gate)
    plan = gate.judge.return_value
    plan["probe_source"] += "    assert units > 0\n"
    for target in plan["targets"]:
        del target["checks"][0]["assertion"]
    assert gate().status == VERIFY_REVIEW
    assert not gate.last_failure


def test_duplicate_assertions_do_not_overwrite_their_origin(gate):
    proof = paired(gate)
    proof["cases"].append([CASE, "failure"])
    proof["diagnostics"].append({**proof["diagnostics"][0], "test_line": 4})
    assert not compare_observations(proof, proof, {PROBE})


@pytest.mark.parametrize("change", ["target", "unrelated", "omitted", "gone", "lost"])
def test_green_namesakes_do_not_waive_any_other_blocker(gate, change):
    proof = paired(gate)
    for owner in ("X", "Y"):
        name = f"test_control.{owner}.test_zero#1"
        proof["cases"].append([name, "pass"])
        proof["case_files"][name] = PROBE
    gate.judge.return_value["targets"][1]["checks"].append(
        {"path": PROBE, "test": "test_zero", "assertion": 1})
    if change != "target":
        gate._attribute = Mock(side_effect=lambda *_: setattr(
            gate, "attribution", {"examples": [{"case": CASE, "kind": "regression"}]}))
    if change == "unrelated":
        proof["cases"].append(["other", "failure"])
    if change == "omitted":
        proof.update(skipped=1)
    if change == "gone":
        proof["cases"] = proof["cases"][:1]
        proof["case_files"] = {CASE: PROBE}
    if change == "lost":
        gate.required_cases[PROBE] = {"test_zero": {"earlier": 1}}
    assert gate().status == VERIFY_REVIEW
    assert not gate.last_failure


def mixed_failures(gate):
    plan = gate.judge.return_value
    plan.update(findings=[], strategy="change unrelated behavior", probe_source=(
        "from core import units\n"
        "def test_units(): assert units == 3\n"
        "def test_unassigned(): assert units > 2\n"
    ), targets=[{"quote": gate.goal, "expect": "乘三",
                 "checks": [{"path": PROBE, "test": "test_units", "assertion": 1}]}])
    known, other = "test_control.test_units#1", "test_control.test_unassigned#2"
    proof = {"reports": ["digest"], "phase": "assertion", "exit": 1,
             "cases": [[known, "failure"], [other, "failure"]], "case_files": {known: PROBE, other: PROBE},
             "diagnostics": [{"case": key, "test_line": line, "phase": "assertion", "exception": "AssertionError"}
                             for key, line in [(known, 2), (other, 3)]]}
    gate.runner.return_value = VerifyResult(False, "failed " + other), proof
    return proof, known, other


@pytest.mark.parametrize("next_state", ["pass", "failure", "missing"])
def test_partial_repair_preserves_full_recheck_and_limits_feedback(gate, next_state):
    proof, known, other = mixed_failures(gate)
    result = gate()
    assert result.status == VERIFY_FEATURE_FAIL and not result.passed
    receipt = gate.journal.result_for("acceptance")
    assert receipt["unassigned"] == [other] and receipt["repair_cases"] == [known]
    assert set(gate.policy.pending) == set(gate.previous) == {known, other}
    command = gate.compose(gate.goal, result.output, 1)
    assert known in command and "乘三" in command and "test_unassigned" not in command
    assert "change unrelated behavior" not in command and "assert units" not in command
    gate.judge.return_value.update(probe_path="", probe_source="", targets=[], findings=[],
                                  link_audit=[{"id": 1, "action": "keep", "assertion": 1, "reason": "保留"}])
    (gate.root / "core.py").write_text("units = 3\n")
    cases = [[known, "pass"]] + ([] if next_state == "missing" else [[other, next_state]])
    red = next_state == "failure"
    gate.runner.return_value = VerifyResult(not red), dict(
        proof, cases=cases, case_files={k: PROBE for k, _ in cases}, exit=int(red),
        phase="assertion" if red else "pass", diagnostics=proof["diagnostics"][1:] if red else [])
    check = gate()
    assert check.passed is (next_state == "pass")
    if next_state != "pass":
        assert check.status == VERIFY_REVIEW


@pytest.mark.parametrize("gap", ["mixed", "skip", "duplicate", "diagnosis", "older", "lost"])
def test_partial_repair_does_not_expand_authority(gate, gap):
    proof, known, _ = mixed_failures(gate)
    if gap == "mixed":
        proof["diagnostics"][1]["phase"] = "test_exception"
    elif gap == "skip":
        proof["skipped"] = 1
    elif gap == "duplicate":
        proof["cases"].append([known, "pass"])
    elif gap == "diagnosis":
        proof["diagnostics"].pop()
    elif gap == "older":
        gate._attribute = Mock(side_effect=lambda *_: setattr(gate, "_prior_failures", {known}))
    else:
        gate.required_cases[PROBE] = {"test_units": {"disappeared": 1}}
    assert gate().status == VERIFY_REVIEW
    assert not gate.last_failure and not gate.journal.result_for("repair_decision")


def missing_green_reference(gate, *, mixed):
    proof, known, other = mixed_failures(gate)
    if not mixed:
        proof["cases"][1][1] = "pass"
        proof["diagnostics"].pop()
    # A different method in the same target ran, but has one assertion, not two.
    plan = gate.judge.return_value
    plan["probe_source"] += "def test_zero(): assert units * 0 == 0\n"
    plan["targets"][0]["checks"].append(
        {"path": PROBE, "test": "test_zero", "assertion": 2})
    for case in ("test_control.test_zero#1", "test_control.test_zero#2"):
        proof["cases"].append([case, "pass"])
        proof["case_files"][case] = PROBE
    return proof, known, other


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("follow", ["correct", "unresolved", "drop_variant", "remove_and_drop"])
def test_repair_is_scoped_but_delivery_requires_all_evidence(gate, mixed, follow):
    proof, known, other = missing_green_reference(gate, mixed=mixed)
    verdict = gate()
    assert verdict.status == VERIFY_FEATURE_FAIL and gate.last_failure == [known]
    receipt = gate.journal.result_for("acceptance")
    assert receipt["repair_cases"] == [known] and not receipt["verified"]
    assert receipt["targets"][0]["missing"][0]["test"] == "test_zero"
    assert set(gate.policy.pending) == ({known, other} if mixed else {known})
    prompt = gate.compose(gate.goal, verdict.output, 1)
    assert known in prompt and other not in prompt
    assert "change unrelated behavior" not in prompt and "assert units" not in prompt
    assert "test_zero" not in prompt

    gate.judge.return_value.update(
        probe_path="", probe_source="", targets=[], findings=[],
        link_audit=[{"id": 1, "action": "keep", "assertion": 1, "reason": "复测"},
                    {"id": 2, "action": "remove" if follow == "remove_and_drop" else "keep",
                     "assertion": 2 if follow == "unresolved" else 1, "reason": "核对原引用"}])
    (gate.root / "core.py").write_text("units = 3\n")
    cases = [[key, "pass"] for key, _ in proof["cases"]]
    if follow in ("drop_variant", "remove_and_drop"):
        cases.pop()
    gate.runner.return_value = VerifyResult(True), dict(
        proof, cases=cases, case_files={k: proof["case_files"][k] for k, _ in cases},
        exit=0, phase="pass", diagnostics=[])
    check = gate()
    assert check.passed is (follow == "correct")
    if not check.passed:
        assert check.status == VERIFY_REVIEW


@pytest.mark.parametrize("gap", ["same_failed_method", "missing", "unqualified", "different_class",
                                 "inactive", "unknown_file", "prior", "incomplete", "skipped", "no_anchor"])
def test_evidence_gap_cannot_supply_its_own_authority(gate, gap):
    proof, known, _ = missing_green_reference(gate, mixed=True)
    checks = gate.judge.return_value["targets"][0]["checks"]
    if gap == "same_failed_method":
        checks[-1] = {**checks[0], "assertion": 7}
    elif gap == "missing":
        checks[-1]["test"] = "test_absent"
    elif gap == "unqualified":
        proof["cases"].append(["test_control.Other.test_zero#3", "pass"])
        proof["case_files"]["test_control.Other.test_zero#3"] = PROBE
    elif gap == "different_class":
        checks[-1]["test"] = "Other.test_zero"
    elif gap == "inactive":
        gate.judge.return_value["probe_source"] += "def test_unused(): assert True\n"
        checks[-1]["test"] = "test_unused"
        checks[-1]["assertion"] = 1
        proof["cases"].append(["test_control.test_unused#1", "pass"])
        proof["case_files"]["test_control.test_unused#1"] = PROBE
    elif gap == "unknown_file":
        proof["case_files"].pop(known)
    elif gap == "prior":
        gate._attribute = Mock(side_effect=lambda *_: setattr(gate, "_prior_failures", {known}))
    elif gap == "incomplete":
        proof["diagnostics"].pop()
    elif gap == "skipped":
        proof["skipped"] = 1
    else:
        checks[0]["assertion"] = 8
    assert gate().status == VERIFY_REVIEW
    assert not gate.last_failure and not gate.journal.result_for("repair_decision")
