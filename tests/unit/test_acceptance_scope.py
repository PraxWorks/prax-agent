"""Authorization and preservation of pre-edit tests, independent of application logic."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core.local_acceptance import LocalAcceptance
from prax.core.orchestrator_loop import (
    VERIFY_FEATURE_FAIL, VERIFY_HARNESS_ERROR, VERIFY_REVIEW, VerifyResult,
)
from prax.core.run_journal import RunJournal


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "core.py").write_text("n = 1")
    for name in ["test_a.py", "test_b.py"]:
        (root / name).write_text("def test_n(): assert 1")
    return root


def gate(project, *, mode="replay", edit=True, pick="test_a.py"):
    def plan(root, payload, progress):
        new = payload["challenge"]
        return dict(status="ready", evidence=["core.py"], criterion="核对断言", assessment="检查输入",
                    tests=[pick], probe_path="test_probe.py" if new else "",
                    probe_source="def test_edge(): assert 1" if new else "")
    return LocalAcceptance(project, "run", mode, RunJournal(str(project.parent), "scope"),
                           Mock(), lambda: VerifyResult(True), allow_edits=edit,
                           judge=plan, runner=Mock(return_value=(VerifyResult(True), {})))


@pytest.mark.parametrize("edit", [False, True])
def test_replaying_existing_tests_respects_separate_write_consent(project, edit):
    verify = gate(project, edit=edit)
    (project / "core.py").write_text("n = 2")
    assert verify().passed is edit
    assert verify.runner.call_count == int(edit)


def test_replay_cannot_substitute_a_new_test(project):
    verify = gate(project, pick="test_new.py")
    (project / "test_new.py").write_text("def test_new(): assert True")
    assert verify().status == VERIFY_HARNESS_ERROR
    verify.runner.assert_not_called()


def test_changed_assertions_outside_selected_scope_block_instead_of_broadening(project):
    verify = gate(project)
    (project / "test_b.py").write_text("def test_n(): pass")
    assert verify().status == VERIFY_REVIEW
    verify.runner.assert_not_called()


@pytest.mark.parametrize("status", [VERIFY_FEATURE_FAIL, VERIFY_HARNESS_ERROR])
def test_existing_assertion_failure_and_harness_error_are_distinct(project, status):
    verify = gate(project, mode="repair")
    original = (project / "test_a.py").read_bytes()
    (project / "test_a.py").write_text("def test_n(): pass")
    verify.runner.side_effect = [
        (VerifyResult(False, "failed", status), {"failure": 1, "cases": [["test_n", "failure"]]}),
        (VerifyResult(True), {"cases": [["test_n", "pass"]]}),
        (VerifyResult(True), {"cases": [["test_n", "pass"], ["test_edge", "pass"]]}),
    ]
    assert verify().status == status
    assert verify.runner.call_args.kwargs["originals"] == {"test_a.py": original}
    if status == VERIFY_FEATURE_FAIL:
        (project / "core.py").write_text("n = 3")
        assert verify().passed
        assert verify.runner.call_count == 3
        assert verify.runner.call_args.args[3]["test_probe.py"]



def test_maven_mirror_is_host_only_and_offline(project):
    from prax.core.local_replay import capture, replay, EvidenceError

    (project / "pom.xml").write_text("<project/>")
    test = project / "src/test/java/com/example/ValueTest.java"
    test.parent.mkdir(parents=True)
    test.write_text("package com.example; class ValueTest {}")
    args = [project, None, [test.relative_to(project).as_posix()], {}]
    outside = project.parent / "mirror with spaces.xml"
    outside.write_text("<settings/>")
    inside = project / "settings.xml"
    inside.write_text("<settings/>")
    args[1] = capture(project)

    def offline(plan, timeout):
        assert plan.argv[:4] == ["mvn", "-s", str(outside), "-o"]
        plan.reports[0].mkdir(parents=True)
        (plan.reports[0] / "TEST-com.example.ValueTest.xml").write_text(
            '<testsuite tests="1"><testcase name="edge" classname="com.example.ValueTest"/></testsuite>')
        return 0

    with pytest.raises(EvidenceError):
        replay(*args, run=offline, maven_settings=inside)
    assert replay(*args, run=offline, maven_settings=outside)[0].passed


@pytest.mark.parametrize("result", ["failure", "pass", "blocked"])
def test_disagreement_is_reproduced_once_and_only_evidence_can_trigger_repair(project, result):
    verify = gate(project, mode="repair")
    verify.probes["test_boundary.py"] = "def test_first(): assert True"
    first = dict(status="defect", evidence=["core.py"], criterion="保留约定值", tests=["test_a.py"],
                 assessment="可能违反约定", probe_path="", probe_source="")
    second = {**first, "status": "blocked" if result == "blocked" else "ready",
              "probe_path": "test_contract.py", "probe_source": "def test_check(): assert True"}
    verify.judge = Mock(side_effect=[first, second])
    if result == "failure":
        verify.runner.return_value = (VerifyResult(False, "failed", VERIFY_FEATURE_FAIL),
                                      {"failure": 1, "cases": [["test_check", "failure"]]})
    status = verify().status
    assert status == (VERIFY_FEATURE_FAIL if result == "failure" else VERIFY_REVIEW)
    assert verify.judge.call_count == 2
    request = verify.judge.call_args.args[1]
    assert request["reproduce"]["criterion"] == first["criterion"]
    assert request["existing_probe_paths"] == ["test_boundary.py"]
    if result == "blocked":
        verify.runner.assert_not_called()
    else:
        assert set(verify.runner.call_args.args[3]) == {"test_boundary.py", "test_contract.py"}


def test_verification_only_cannot_request_new_examples(project):
    verify = gate(project, edit=False)
    verify.judge = Mock(return_value=dict(status="defect", evidence=["core.py"], criterion="核对输入",
                                        tests=["test_a.py"], assessment="需核对", probe_path="", probe_source=""))
    assert verify().status == VERIFY_REVIEW
    verify.judge.assert_called_once()
    assert verify.runner.call_args.args[3] == {}


def test_missing_report_keeps_planned_files_and_exit_without_logs(project):
    from prax.core.local_replay import replay

    verify = gate(project, mode="repair")
    verify.runner = lambda *a, **kw: replay(*a, run=lambda plan, timeout: 17, **kw)
    receipt = verify()
    assert receipt.status == VERIFY_HARNESS_ERROR
    assert "pytest" in receipt.output and "17" in receipt.output
    planned = verify.journal.result_for("replay_start")
    assert planned["files"] == ["test_a.py"]
    assert set(planned["probes"]) == {"test_probe.py"}
    assert "def test_edge" not in str(planned)


@pytest.mark.parametrize("current", ["pass", "failure", "missing", "blocked"])
def test_original_regression_keeps_outstanding_probe_visible(project, current):
    verify = gate(project, mode="repair")
    first = (VerifyResult(False, "edge", VERIFY_FEATURE_FAIL),
             {"cases": [("n", "pass"), ("edge", "failure")]})
    prior = (VerifyResult(False, "regression", VERIFY_FEATURE_FAIL),
             {"cases": [("n", "failure")]})
    status = {"failure": VERIFY_FEATURE_FAIL, "blocked": VERIFY_HARNESS_ERROR}.get(current)
    extra = [] if current in ("missing", "blocked") else [("edge", current)]
    latest = (VerifyResult(False, "now", status) if status else VerifyResult(True),
              {"cases": [("n", "pass"), *extra]})
    verify.runner.side_effect = [first, prior, latest]
    assert verify().status == VERIFY_FEATURE_FAIL
    (project / "test_a.py").write_text("def test_n(): pass")
    result = verify()
    assert not result.passed
    assert verify.runner.call_count == 3
    assert "originals" in verify.runner.call_args_list[1].kwargs
    assert verify.runner.call_args.args[3]["test_probe.py"]
    if current == "blocked":
        assert result.status == VERIFY_HARNESS_ERROR
    elif current == "missing":
        assert result.status == VERIFY_REVIEW
    else:
        assert result.status == VERIFY_FEATURE_FAIL
        assert set(verify.last_failure) == ({"n"} if current == "pass" else {"n", "edge"})
