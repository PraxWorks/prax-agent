"""Task-scoped retry and contract controls. No model or network required."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core import contract_review as migration
from prax.core.local_acceptance import LocalAcceptance
from prax.core.orchestrator_loop import (
    VERIFY_FEATURE_FAIL, VERIFY_HARNESS_ERROR, VERIFY_REVIEW, VerifyResult,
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
    return dict(status="ready", assessment="验证公开接口", criterion="检查样本",
                evidence=["receipt.py"], tests=["test_label.py"], probe_path="test_edge.py",
                probe_source="from receipt import label\ndef test_valid(): assert label('ok') == 'ok'")


def old_records():
    return {"case_files": {"x": "test_label.py"}, "cases": [("x", "failure")], "failure": 1}


def decision(keys):
    return dict(decision="migration", scope_quote="空输入应拒绝", assessment="旧样本不再合法",
                evidence=["test_label.py"], failures=keys, probe_path="test_control.py",
                probe_source=("from receipt import label\n"
                              "def test_rejected(): assert label('') is None\n"
                              "def test_preserved(): assert label('other') == 'other'\n"))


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
                return dict(initial(), targets=[dict(quote="空输入应拒绝", expect="保留正常行为",
                                                      checks=[dict(path="test_edge.py", test="test_valid")])])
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
