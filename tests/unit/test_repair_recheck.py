"""Authorization needs a real failure. An early test report never certifies delivery."""

import pytest

from prax.core.orchestrator_loop import (
    VERIFY_FEATURE_FAIL,
    VERIFY_HARNESS_ERROR,
    VERIFY_REVIEW,
    VerifyResult,
)

from .test_findings import gate as gate  # noqa: PLC0414

CASE = "test_control.TestScale.test_result#row"
PROBE = "test_control.py"
SOURCE = """class TestScale:
    def test_result(self):
        reference = standard(data)
        try:
            measured = convert(data)
        except ValueError:
            self.fail("valid input rejected")
        self.assertEqual(len(measured), len(data))
        self.assertEqual(measured[0], reference)
"""


@pytest.mark.parametrize("variant", [
    "bound", "setup", "other_input", "swallowed", "broad", "reassigned", "wrong_line",
    "other_ordinal", "error", "skipped", "ambiguous", "no_report", "incomplete", "qualified_broad",
])
def test_only_an_explicit_failure_producing_the_bound_result_can_trigger_repair(gate, variant):
    source = SOURCE
    if variant == "setup":
        source = source.replace("measured = convert", "connection = prepare")
    if variant == "other_input":
        source = source.replace("measured[0]", "other[0]")
    if variant == "swallowed":
        source = source.replace('self.fail("valid input rejected")', "pass")
    if variant == "broad":
        source = source.replace("ValueError", "Exception")
    if variant == "qualified_broad":
        source = source.replace("ValueError", "builtins.Exception")
    if variant == "reassigned":
        source = source.replace("        self.assertEqual(len", "        measured = other(data)\n        self.assertEqual(len")
    check = {"test": "TestScale.test_result", "path": PROBE, "assertion": 1 if variant == "other_ordinal" else 2}
    gate.judge.return_value.update(status="defect", probe_source=source, findings=[],
                                  targets=[{"quote": gate.goal, "expect": "换算与参照一致", "checks": [check]}])
    diagnostic = {"case": CASE, "test_line": 3 if variant == "wrong_line" else 5,
                  "phase": "test_exception" if variant == "error" else "assertion", "exception": "AssertionError"}
    copies = 2 if variant == "ambiguous" else 1
    report = {"cases": [[CASE, "failure"]] * copies, "case_files": {CASE: PROBE}, "exit": 1,
              "phase": "assertion", "reports": [] if variant == "no_report" else ["report"],
              "diagnostics": [diagnostic] * copies, "skipped": int(variant == "skipped")}
    if variant == "incomplete":
        report["cases"].append(["orphan", "pass"])
    gate.runner.return_value = (VerifyResult(False, "failed"), report)
    verdict = gate()
    assert not verdict.passed
    if variant == "bound":
        assert verdict.status == VERIFY_FEATURE_FAIL and gate.last_failure == [CASE]
        assert gate.links["targets"][0]["anchors"][0]["guard_line"] == 5
        assert gate.repair_locations[0]["line"] == 5
    else:
        assert verdict.status == VERIFY_REVIEW and not gate.last_failure


@pytest.mark.parametrize("mode", ["unchanged", "expanded", "disappeared", "lost_green", "blocked", "drift", "timeout"])
def test_run_previous_checks_before_review_and_keep_all_gates(gate, mode):
    gate.tests = ["test_units.py"]
    gate.probes[PROBE] = SOURCE
    gate.previous = (CASE,)
    gate.last_failure = [CASE]
    gate.attempt = 1
    calls = []
    def run(root, files, tests, probes):
        calls.append(tuple(probes))
        if mode == "drift":
            (root / "core.py").write_text("units = 4")
        passed = mode != "disappeared" or len(calls) > 1
        cases = [[CASE, "pass" if passed else "failure"]]
        if mode == "lost_green" and len(calls) == 1:
            cases.append(["other", "pass"])
        return VerifyResult(passed, "old checks"), {"cases": cases}
    def review(*args):
        assert gate.journal.result_for("repair_replay")["attempt"] == 2
        calls.append("review")
        if mode == "timeout":
            raise TimeoutError
        add = mode in {"expanded", "disappeared", "lost_green"}
        return {**gate.judge.return_value, "findings": [], "status": "blocked" if mode == "blocked" else "ready",
                "probe_path": "test_new.py" if add else "",
                "probe_source": "def test_two(): assert 2 > 1" if add else ""}
    gate.runner.side_effect = run
    gate.judge.side_effect = review
    verdict = gate()
    assert calls[0] == (PROBE,)
    if mode == "drift":
        assert len(calls) == 1 and verdict.status == VERIFY_REVIEW
        return
    assert calls[1] == "review"
    if mode in {"expanded", "disappeared", "lost_green"}:
        assert calls[2:] == [(PROBE, "test_new.py")]
    else:
        assert len(calls) == 2
    assert verdict.passed == (mode in {"unchanged", "expanded"})
    if mode == "timeout":
        assert verdict.status == VERIFY_HARNESS_ERROR and not gate.journal.result_for("acceptance_tests")


@pytest.mark.parametrize(("states", "fixed", "missing"), [
    (["pass", "pass"], 1, 0), (["pass", "failure"], 0, 0), (["pass"], 0, 1),
    (["pass", "skipped"], 0, 1), (["error", "pass"], 0, 0), ([], 0, 2),
])
def test_pending_review_keeps_recheck_without_credit_or_waiver(gate, states, fixed, missing):
    gate.tests, gate.previous, gate.last_failure = ["test_units.py"], (CASE,), [CASE]
    gate.probes[PROBE] = SOURCE
    gate.policy.pending[CASE], gate.policy.required_counts[CASE] = 1, 2
    gate.runner.return_value = VerifyResult(all(s == "pass" for s in states)), {
        "cases": [(CASE, s) for s in states] + [("unrelated", "pass")]}
    gate.judge.side_effect = TimeoutError()
    result = gate()
    assert not result.passed and "独立验收未完成" in result.output
    receipt = gate.journal.result_for("acceptance")
    check = gate.judge.call_args.args[1]["prior_suite_recheck"]
    assert check["resolved"] == fixed and check["missing"] == missing
    assert receipt["recheck"]["resolved"] == fixed
    assert receipt["candidate"] == gate.journal.result_for("repair_replay")["candidate"]
    assert gate.policy.pending == {CASE: 1} and gate.policy.required_counts == {CASE: 2}
    assert not gate.journal.result_for("repair_decision")
    gate.structural = lambda: VerifyResult(False, "drift", VERIFY_REVIEW)
    assert "返修复测" not in gate().output and "recheck" not in gate.journal.result_for("acceptance")
