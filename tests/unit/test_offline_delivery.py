"""Task-scoped retry and contract controls. No model or network required."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core import contract_review as migration
from prax.core.delivery_checkpoint import deliver, read_checkpoint
from prax.core.local_acceptance import LocalAcceptance
from prax.core.local_replay import replay
from prax.core.orchestrator_loop import (
    VERIFY_FEATURE_FAIL,
    VERIFY_HARNESS_ERROR,
    VERIFY_REVIEW,
    StepResult,
    VerifyResult,
)
from prax.core.run_journal import RunJournal


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
                        "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        *args], cwd=root, check=True)
    git("init", "-q")
    (root / "receipt.py").write_text("def label(text): return text or 'default'")
    (root / "test_label.py").write_text(
        "from receipt import label\ndef test_label(): assert label('') == 'default'\n")
    git("add", ".")
    git("commit", "-qm", "baseline")
    return root


def initial():
    return {"status": "ready", "assessment": "验证公开接口", "criterion": "检查样本",
                "evidence": ["receipt.py"], "tests": ["test_label.py"], "probe_path": "test_edge.py",
                "probe_source": "from receipt import label\ndef test_valid(): assert label('ok') == 'ok'"}


def old_records():
    return {"case_files": {"x": "test_label.py"}, "cases": [("x", "failure")], "failure": 1}


def decision(keys):
    return {"decision": "migration", "scope_quote": "空输入应拒绝", "assessment": "旧样本不再合法",
                "evidence": ["test_label.py"], "failures": keys, "probe_path": "test_control.py",
                "probe_source": ("from receipt import label\n"
                              "def test_rejected(): assert label('') is None\n"
                              "def test_preserved(): assert label('other') == 'other'\n")}


def accept(project, judge, **kwargs):
    return LocalAcceptance(project, "修改接口，空输入应拒绝", "repair",
                           RunJournal(str(project.parent), "contract"), Mock(),
                           lambda: VerifyResult(True), judge=judge, **kwargs)


@pytest.mark.parametrize("issue", ["missing", "vague", "skipped", "unrelated", "duplicate"])
def test_migration_must_explain_all_and_only_existing_failures(issue):
    prior = old_records()
    result = decision(["x"])
    if issue == "missing":
        result["failures"] = []
    if issue == "duplicate":
        result["failures"].append("x")
    if issue == "skipped":
        prior["skipped"] = 1
    if issue == "vague":
        result["scope_quote"] = "没有授权"
    if issue == "unrelated":
        prior["case_files"]["x"] = "test_other.py"
    assert not migration.consistent(result, "空输入应拒绝", prior, {"test_label.py"})


@pytest.mark.parametrize("missing", ["old", "control", "source", "failure", "none"])
def test_all_old_case_ids_and_two_distinct_controls_must_pass(missing):
    cases = {"x": "test_label.py", "control1": "test_control.py", "control2": "test_control.py"}
    if missing == "old":
        del cases["x"]
    if missing == "source":
        cases["x"] = "test_other.py"
    if missing == "control":
        del cases["control2"]
    current = {"case_files": cases, "cases": [(case, "pass") for case in cases]}
    if missing == "failure":
        current["cases"][0] = ("x", "failure")
    assert migration.replay_covers(old_records(), current, "test_control.py") == (missing == "none")


@pytest.mark.parametrize("state", ["migration", "uncertain", "regression", "not_in_request", "linked"])
def test_contract_conflict_needs_executable_proof(project, state):
    def judge(root, request, progress):
        if "old_test_conflict" not in request:
            if state == "linked":
                return dict(initial(), targets=[{"quote": "空输入应拒绝", "expect": "保留正常行为",
                                                      "checks": [{"path": "test_edge.py", "test": "test_valid"}]}])
            return initial()
        answer = decision(request["old_test_conflict"])
        if state == "linked":
            return answer
        if state == "not_in_request":
            answer["scope_quote"] = "随意变更"
        else:
            answer["decision"] = state
        return answer
    verifier = accept(project, judge)
    (project / "receipt.py").write_text("def label(text): return text or None")
    (project / "test_label.py").write_text(
        "from receipt import label\ndef test_label(): assert label('default') == 'default'\n")
    verdict = verifier()
    if state in ("migration", "linked"):
        assert verdict.passed, verdict.output
        if state == "linked":
            assert [t["passed"] for t in verifier.journal.result_for("acceptance")["targets"]] == [1, 2]
        assert verifier.journal.result_for("original_tests")["failure"] == 1
        assert verifier.journal.result_for("acceptance_tests")["pass"] == 4
    elif state == "regression":
        assert verdict.status == VERIFY_FEATURE_FAIL
    else:
        assert verdict.status == VERIFY_REVIEW
    assert not (project / "test_control.py").exists()


@pytest.mark.parametrize("state", ["skipped", "different_path", "renamed", "duplicate", "same"])
def test_contract_comparison_requires_identity_count_and_origin(state):
    original = old_records()
    original.update(diagnostics=[{"case": "x", "test_line": 3, "message": "private"}])
    if state == "duplicate":
        original["cases"].append(("x", "failure"))
    key = "z" if state == "renamed" else "x"
    current = {"case_files": {key: "test_other.py" if state == "different_path" else "test_label.py"},
               "cases": [(key, "skipped" if state == "skipped" else "pass")], "pass": int(state != "skipped"),
               "skipped": int(state == "skipped"), "error": 0, "failure": 0}
    info = migration.comparison(original, current)
    assert info["original_missing"] == int(state != "same")
    assert info["cases"][0]["line"] == 3 and "private" not in str(info)


def test_missing_opinion_keeps_real_current_results_but_never_waives_original(project):
    def judge(root, request, progress):
        if "old_test_conflict" not in request:
            return initial()
        info = request["comparison"]
        assert info["cases"][0]["case"] == request["old_test_conflict"][0]
        assert info["cases"][0]["current_pass"] == 1 and info["original_missing"] == 0
        assert info["current_pass"] == 2 and info["current_failed"] == 0
        raise TimeoutError("private")

    verifier = accept(project, judge)
    (project / "receipt.py").write_text("def label(text): return text or None")
    (project / "test_label.py").write_text("from receipt import label\ndef test_label(): assert label('') is None\n")
    verdict = verifier()
    assert verdict.status == VERIFY_HARNESS_ERROR and "2/2" in verdict.output and "private" not in verdict.output
    pending = verifier.journal.result_for("contract_pending")
    comparison = verifier.journal.result_for("contract_comparison")
    assert pending["candidate"] == comparison["candidate"] and comparison["proof"]["pass"] == 2
    assert not verifier.journal.result_for("acceptance_tests") and not verifier.last_failure


@pytest.mark.parametrize("change", ["none", "tampered_report", "bad_control", "uncertain"])
def test_resume_contract_uses_verified_evidence_but_never_waives_controls(project, change):
    def write(*args, **kwargs):
        (project / "receipt.py").write_text("def label(text): return text or None")
        (project / "test_label.py").write_text(
            "from receipt import label\ndef test_label(): assert label('default') == 'default'\n")
        return StepResult("done")

    def judge(root, request, progress):
        if "old_test_conflict" not in request:
            return initial()
        if not decisions:
            decisions.append(request)
            raise KeyboardInterrupt
        assert request == decisions[0]
        answer = decision(request["old_test_conflict"])
        if change == "bad_control":
            answer["probe_source"] = answer["probe_source"].split("def test_preserved")[0]
        if change == "uncertain":
            answer["decision"] = "uncertain"
        return answer

    decisions = []
    worker = Mock(run=Mock(side_effect=write))
    gate = accept(project, judge)
    journal = gate.journal
    journal.record("route", output={"mode": "edit_run", "network": False, "local_acceptance": "repair"})
    with pytest.raises(KeyboardInterrupt):
        deliver(gate, worker, "instruction")
    saved = read_checkpoint(journal, project)
    assert saved["comparison_sha256"]
    if change == "tampered_report":
        journal.record("contract_comparison", output={"proof": {"pass": 999}})
    outcome = deliver(accept(project, judge), worker, "instruction", resume=saved)
    assert worker.run.call_count == 1
    assert outcome.verified == (change in ("none", "tampered_report"))
    assert bool(journal.result_for("comparison_restored")) == (change != "tampered_report")
    for name in ("original_tests", "failure_origin", "contract_comparison"):
        count = sum(e["step"] == name for e in journal.events())
        assert count == (2 + int(name == "contract_comparison") if change == "tampered_report" else 1)
    if change == "uncertain":
        assert journal.result_for("acceptance_tests") is None
    else:
        assert journal.result_for("acceptance_tests")["pass"] == (3 if change == "bad_control" else 4)


@pytest.mark.parametrize("omit_on_recheck", [True, False])
def test_repair_after_module_failure_needs_a_new_full_run(project, omit_on_recheck):
    (project / "pom.xml").write_text("<project/>")
    tests = ["a/src/test/java/pkg/PriceTest.java", "b/src/test/java/pkg/DisplayTest.java"]
    for name in tests:
        path = project / name
        path.parent.mkdir(parents=True)
        path.write_text(f"package pkg; class {path.stem} {{}}")
    plan = {**initial(), "tests": tests, "probe_path": "a/src/test/java/pkg/BoundaryTest.java",
            "probe_source": "package pkg; class BoundaryTest {}"}
    judge = Mock(side_effect=[plan, {**plan, "probe_path": "", "probe_source": ""}])
    calls = []

    def simulate(suite, timeout):
        calls.append(suite.argv[suite.argv.index("-pl") + 1])
        for directory in suite.reports:
            second = directory.parents[1].name == "b"
            if second and (len(calls) == 1 or omit_on_recheck and len(calls) == 3):
                continue
            directory.mkdir(parents=True)
            for name in (["DisplayTest"] if second else ["PriceTest", "BoundaryTest"]):
                bad = len(calls) == 1 and name == "BoundaryTest"
                failure = '<failure type="java.lang.AssertionError"/>' if bad else ""
                (directory / f"TEST-{name}.xml").write_text(
                    f'<testsuite><testcase classname="pkg.{name}" name="check">{failure}</testcase></testsuite>')
        return int(len(calls) == 1)

    def runner(root, snapshot, tests, probes, *, timeout):
        return replay(root, snapshot, tests, probes, run=simulate, timeout=timeout)

    verifier = accept(project, judge, runner=runner)
    assert verifier().status == VERIFY_FEATURE_FAIL
    assert verifier.next_action == "repair" and len(verifier.last_failure) == 1
    assert verifier.journal.result_for("acceptance_tests")["repair_only"]
    (project / "receipt.py").write_text("def label(text): return text")
    assert verifier().passed == (not omit_on_recheck)
    assert calls == ["a,b", "b", "a,b"]


@pytest.mark.parametrize("cause", ["confirmed", "unrelated", "flaky", "build", "skipped"])
def test_only_reproduced_in_scope_product_exception_returns_to_worker(project, cause):
    def run(*args, changed_sources=()):
        assert "receipt.py" in changed_sources
        return VerifyResult(False, "发生异常", VERIFY_HARNESS_ERROR), {
            "error": 1, "phase": "compile" if cause == "build" else "test_exception",
            "cases": [("check", "error")], "repairable_exception": cause != "flaky",
            "skipped": int(cause == "skipped"),
            "diagnostics": [{"case": "check", "phase": "test_exception", "exception": "ValueError",
                             "source": "other.py" if cause == "unrelated" else "receipt.py"}],
        }
    verifier = accept(project, lambda *args: initial(), runner=run)
    (project / "receipt.py").write_text("def label(text): raise ValueError()")
    assert verifier().status == (VERIFY_FEATURE_FAIL if cause == "confirmed" else VERIFY_HARNESS_ERROR)
