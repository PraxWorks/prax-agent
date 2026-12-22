"""Crash points in offline repair must not authorize a second write."""
import json
import subprocess
from unittest.mock import Mock

import pytest

from prax.core.delivery_checkpoint import deliver, read_checkpoint
from prax.core.local_acceptance import LocalAcceptance
from prax.core.local_replay import EvidenceError
from prax.core.orchestrator_loop import StepResult, VerifyResult
from prax.core.run_journal import RunJournal


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    def git(*cmd):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Tester",
                        "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *cmd],
                       cwd=root, check=True)
    git("init", "-q", "-b", "main")
    (root / "limit.py").write_text("v = 0")
    (root / "test_limit.py").write_text("def test_ok(): assert True\n")
    git("add", ".")
    git("commit", "-qm", "base")
    journal = RunJournal(str(tmp_path), "run1")
    journal.record("route", output=dict(mode="edit_run", network=False, local_acceptance="repair"))
    judge = Mock(return_value=dict(status="ready", assessment="核对", criterion="上限", evidence=["limit.py"],
                                   tests=["test_limit.py"], probe_path="test_edge.py",
                                   probe_source="from limit import v\ndef test_edge(): assert v == 5\n"))
    run = Mock(side_effect=KeyboardInterrupt)
    def gate():
        return LocalAcceptance(root, "limit", "repair", journal, Mock(), lambda: VerifyResult(True),
                               judge=judge, runner=run)
    return root, git, journal, judge, run, gate


def park(setup):
    root, git, journal, judge, run, gate = setup
    def work(*args, **kwargs):
        (root / "limit.py").write_text("v = 5")
        return StepResult("done")
    with pytest.raises(KeyboardInterrupt):
        deliver(gate(), Mock(run=work), "instruction")
    assert judge.call_count == 1
    assert run.call_count == 1


def test_interrupted_replay_resumes_with_same_probe_and_no_write(prepared):
    park(prepared)
    root, git, j, judge, run, gate = prepared
    prior = run.call_args.args[3].copy()
    run.side_effect = None
    run.return_value = VerifyResult(True), {"cases": [("edge", "pass")]}
    worker = Mock()
    restored = gate()
    result = deliver(restored, worker, "instruction", resume=read_checkpoint(j, root))
    assert result.verified and result.iterations == 1
    worker.run.assert_not_called()
    assert judge.call_count == 1
    assert run.call_count == 2 and run.call_args.args[3] == prior
    with pytest.raises(ValueError):
        read_checkpoint(j, root)


@pytest.mark.parametrize("drift", ["file", "branch", "index", "prompt", "mode", "network", "damaged"])
def test_stale_or_unbound_candidate_refused(prepared, drift):
    park(prepared)
    root, git, j, judge, run, gate = prepared
    if drift == "file":
        (root / "limit.py").write_text("v=6")
    elif drift == "branch":
        git("checkout", "-qb", "another")
    elif drift == "index":
        git("add", "limit.py")
    elif drift == "damaged":
        (j.path.parent / "local-delivery.json").write_text("{}")
    elif drift != "prompt":
        j.record("route", output={**j.result_for("route"), drift: "other"})
    worker = Mock()
    with pytest.raises(ValueError):
        deliver(gate(), worker, "other" if drift == "prompt" else "instruction",
                resume=read_checkpoint(j, root))
    worker.run.assert_not_called()
    assert run.call_count == 1 and judge.call_count == 1


def test_interrupted_review_must_still_repair_a_reproduced_failure(prepared):
    park(prepared)
    root, git, j, judge, run, gate = prepared
    judge.return_value = {**judge.return_value, "probe_path": "", "probe_source": ""}
    run.side_effect = [
        (VerifyResult(False, "boundary"), {"cases": [("edge", "failure")]}),
        (VerifyResult(True), {"cases": [("edge", "pass")]}),
    ]
    def fix(instruction, **kwargs):
        assert "test_edge.py" in instruction and "edge" in instruction
        (root / "limit.py").write_text("v = 5\n")
        return StepResult("fixed")
    worker = Mock(run=Mock(side_effect=fix))
    result = deliver(gate(), worker, "instruction", resume=read_checkpoint(j, root))
    assert result.verified and result.iterations == 2 and worker.run.call_count == 1
    assert judge.call_count == 2 and run.call_count == 3


def test_interrupted_worker_has_no_assumed_success(prepared):
    root, git, j, judge, run, gate = prepared
    def stop(*args, **kwargs):
        (root / "limit.py").write_text("v = 5")
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        deliver(gate(), Mock(run=stop), "instruction")
    assert not j.result_for("acceptance")
    run.side_effect = EvidenceError("blocked", phase="report")
    worker = Mock()
    outcome = deliver(gate(), worker, "instruction", resume=read_checkpoint(j, root))
    assert not outcome.verified and outcome.stop_reason == "harness_error"
    worker.run.assert_not_called()
    assert run.call_count == 1


def test_checkpoint_does_not_reset_time_or_failure_budget(prepared):
    root, git, j, judge, run, gate = prepared
    obj = gate()
    obj.policy.deadline = obj.policy.clock() + 80
    run.side_effect = [(VerifyResult(False, "failed"), {"cases": [("same", "failure")]})]
    worker = Mock()
    worker.run.side_effect = [StepResult("first"), KeyboardInterrupt]
    with pytest.raises(KeyboardInterrupt):
        deliver(obj, worker, "instruction")
    saved = read_checkpoint(j, root)
    assert saved["stage"] == "verify" and saved["attempt"] == 1
    assert saved["policy"]["pending"] == {"same": 1}
    assert saved["policy"]["remaining"] <= 80



def test_transport_interruption_reverified_before_any_repair(prepared):
    from prax.core.orchestrator_loop import StepInterrupted
    root, git, j, judge, run, gate = prepared

    def partial(*args, **kwargs):
        (root / "limit.py").write_text("v = 7")
        raise StepInterrupted("transport")

    assert deliver(gate(), Mock(run=partial), "instruction").stop_reason == "connection_interrupted"
    old = judge.return_value
    judge.side_effect = [old, {**old, "probe_path": "", "probe_source": ""}]
    run.side_effect = [
        (VerifyResult(False, "boundary"), {"cases": [("edge", "failure")]}),
        (VerifyResult(True), {"cases": [("edge", "pass")]}),
    ]

    def repair(instruction, **kwargs):
        assert run.call_count == 1 and "boundary" in instruction
        (root / "limit.py").write_text("v = 5")
        return StepResult("repaired")

    worker = Mock(run=Mock(side_effect=repair))
    result = deliver(gate(), worker, "instruction", resume=read_checkpoint(j, root))
    assert result.verified and result.iterations == 2
    assert worker.run.call_count == 1 and run.call_count == 2


def test_conflicting_saved_probe_is_not_accepted(prepared):
    park(prepared)
    root, git, j, judge, run, gate = prepared
    next((j.path.parent / 'probes').glob('*.txt')).write_text('changed')
    worker = Mock()
    result = deliver(gate(), worker, "instruction", resume=read_checkpoint(j, root))
    assert not result.verified and not worker.run.called
    assert run.call_count == 1



@pytest.mark.parametrize("dirty", [False, True])
def test_resume_preserves_worktree_ownership(prepared, dirty):
    from prax.core.workspace_guard import WorkspaceGuard
    root, git, j, judge, run, make = prepared
    f = root / "limit.py"
    if dirty:
        f.write_text("v = 11\n")
        (root / "another.py").write_text("original\n\n")
    initial = WorkspaceGuard(root)
    saved = json.loads(json.dumps(initial.export_baseline()))
    f.write_text("v = 21\n")
    rebuilt = WorkspaceGuard(root)
    rebuilt.restore_baseline(saved)
    f.write_text("v = 31\n")
    assert initial.check().passed == rebuilt.check().passed == (not dirty)



def test_automatic_review_recovery_has_one_writer_and_one_verified_run(prepared):
    root, git, j, judge, run, gate = prepared
    obj = gate()
    initial = obj.policy.deadline
    judge.side_effect = [ConnectionResetError(), judge.return_value]
    run.side_effect = [(VerifyResult(True), {"cases": [("edge", "pass")]})]
    worker = Mock()
    worker.run.return_value = StepResult("done")
    result = deliver(obj, worker, "instruction")
    assert obj.policy.deadline == initial and result.verified and result.iterations == 1
    assert judge.call_count == 2 and judge.call_args_list[0] == judge.call_args_list[1]
    assert worker.run.call_count == run.call_count == 1
    assert j.result_for("review_recovery")["action"] == "retry"


def test_double_interruption_preserves_checkpoint_without_new_auto_credit(prepared):
    root, git, j, judge, run, gate = prepared
    judge.side_effect = TimeoutError("do not log private draft")
    worker = Mock()
    worker.run.return_value = StepResult("done")
    assert not deliver(gate(), worker, "instruction").verified
    saved = read_checkpoint(j, root)
    assert saved["review_retry_used"] and saved["stage"] == "verify"
    assert judge.call_count == 2 and not run.called
    assert not deliver(gate(), worker, "instruction", resume=saved).verified
    assert judge.call_count == 3 and not run.called and worker.run.call_count == 1
    assert "private draft" not in j.path.read_text()
    judge.side_effect = None
    run.side_effect = [(VerifyResult(True), {"cases": [("edge", "pass")]})]
    assert deliver(gate(), worker, "instruction", resume=read_checkpoint(j, root)).verified
    assert worker.run.call_count == run.call_count == 1


@pytest.mark.parametrize("drift", ["file", "branch", "index", "intent", "route", "corrupt", "time"])
def test_automatic_recovery_refuses_drift_or_depleted_budget(prepared, drift):
    root, git, j, judge, run, gate = prepared
    obj = gate()
    tick = [0]
    obj.policy.clock = lambda: tick[0]
    obj.policy.deadline = 600

    def fail(*args):
        if drift == "file":
            (root / "limit.py").write_text("v=90")
        elif drift == "branch":
            git("checkout", "-qb", "other")
        elif drift == "index":
            git("rm", "--cached", "-q", "limit.py")
        elif drift == "route":
            j.record("route", output={**j.result_for("route"), "network": True})
        elif drift == "intent":
            j.record("intent", output={"goal": "another"})
        elif drift == "corrupt":
            (j.path.parent / "local-delivery.json").write_text("{}")
        else:
            tick[0] = 550
        raise TimeoutError()

    judge.side_effect = fail
    worker = Mock()
    worker.run.return_value = StepResult("done")
    assert not deliver(obj, worker, "instruction").verified
    assert judge.call_count == worker.run.call_count == 1 and not run.called
    assert obj.policy.deadline == 600


@pytest.mark.parametrize("issue", [PermissionError(), ValueError(), RuntimeError(), KeyboardInterrupt()])
def test_manual_interrupt_and_non_transport_failures_are_never_retried(prepared, issue):
    root, git, j, judge, run, gate = prepared
    worker = Mock()
    worker.run.return_value = StepResult("done")
    judge.side_effect = issue
    if isinstance(issue, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            deliver(gate(), worker, "instruction")
    else:
        assert not deliver(gate(), worker, "instruction").verified
    assert judge.call_count == worker.run.call_count == 1 and not run.called


def test_sandbox_timeout_does_not_trigger_review_retry(prepared):
    root, git, j, judge, run, gate = prepared
    worker = Mock()
    worker.run.return_value = StepResult("done")
    run.side_effect = TimeoutError()
    assert not deliver(gate(), worker, "instruction").verified
    assert judge.call_count == run.call_count == worker.run.call_count == 1
    assert not j.result_for("review_recovery")


def test_recovered_plan_still_needs_independent_tests(prepared):
    root, git, j, judge, run, gate = prepared
    worker = Mock()
    worker.run.return_value = StepResult("done")
    judge.side_effect = [TimeoutError(), judge.return_value]
    run.side_effect = EvidenceError("incomplete test report")
    assert not deliver(gate(), worker, "instruction").verified
    assert judge.call_count == 2 and run.call_count == worker.run.call_count == 1
    assert j.result_for("acceptance")["verified"] is False



@pytest.mark.parametrize("tamper", ["checkpoint", "edit", "authorization"])
def test_role_and_candidate_must_still_match_after_retry(prepared, tamper):
    root, git, j, judge, run, gate = prepared
    worker = Mock()
    worker.run.return_value = StepResult("done")

    def review(*args):
        if judge.call_count == 1:
            raise TimeoutError()
        if tamper == "checkpoint":
            (j.path.parent / "local-delivery.json").write_text("{}")
        elif tamper == "edit":
            (root / "limit.py").write_text("v=25")
        else:
            j.record("route", output={**j.result_for("route"), "network": True})
        return judge.return_value

    judge.side_effect = review
    assert not deliver(gate(), worker, "instruction").verified
    assert judge.call_count == 2 and worker.run.call_count == 1 and not run.called
    if tamper == "checkpoint":
        with pytest.raises(ValueError):
            read_checkpoint(j, root)


def test_linked_review_resumes_with_original_expectation_and_no_repeat_writer(prepared):
    root, git, j, judge, run, gate = prepared
    judge.return_value["targets"] = [dict(quote="limit", expect="上限正常",
                                          checks=[dict(path="test_edge.py", test="test_edge")])]
    park(prepared)
    run.side_effect = None
    run.return_value = VerifyResult(True), {"cases": [("edge.test_edge#1", "pass")],
                                          "case_files": {"edge.test_edge#1": "test_edge.py"}}
    worker = Mock()
    result = deliver(gate(), worker, "instruction", resume=read_checkpoint(j, root))
    assert result.verified and judge.call_count == 1 and not worker.run.called
    assert j.result_for("acceptance")["targets"][0]["expect"] == "上限正常"


@pytest.mark.parametrize("state", ["pass", "fail", "no_change", "unsafe", "late", "disconnect", "unrelated"])
def test_handoff_is_only_a_candidate_never_a_verdict(prepared, state):
    from prax.core.orchestrator_loop import ReviewHandoff, StepInterrupted
    from prax.core.repair_policy import RepairPolicy
    root, _, j, judge, run, make = prepared
    gate = make()
    t = [0.]
    gate.policy = RepairPolicy(initial=1, ceiling=1, seconds=100, clock=lambda: t[0])
    def writer(instruction, **kwargs):
        assert gate.policy.handoff_at == 60
        if state != "no_change":
            (root / "limit.py").write_text("v = 5")
        if state == "unsafe":
            gate.structural = lambda: VerifyResult(False, "unsafe")
        t[0] = 100 if state == "late" else 60
        if state == "disconnect":
            raise StepInterrupted("transport")
        raise ReviewHandoff("own", {"other.py" if state == "unrelated" else str(root / "limit.py")})
    run.side_effect = [(VerifyResult(state == "pass", "check"),
                        {"cases": [("edge", "pass" if state == "pass" else "failure")]})]
    outcome = deliver(gate, Mock(run=writer), "instruction")
    assert gate.policy.handoff_at is None and gate.policy.deadline == 100
    assert outcome.verified == (state == "pass")
    if state in ("pass", "fail"):
        assert j.result_for("review_handoff")["remaining"] == 40
        assert j.result_for("step")["session_id"] == "own"
        assert judge.call_count == run.call_count == 1
        assert "test_edge.py" in run.call_args.args[3]
    else:
        assert not j.result_for("review_handoff")
        assert not judge.called and not run.called


def test_handoff_requires_fresh_changes_after_failed_review(prepared):
    from prax.core.orchestrator_loop import ReviewHandoff
    from prax.core.repair_policy import RepairPolicy
    root, _, j, judge, run, make = prepared
    gate = make()
    t = [0.]
    gate.policy = RepairPolicy(seconds=100, clock=lambda: t[0])
    def worker(instruction, **kwargs):
        if gate.attempt == 0:
            (root / "limit.py").write_text("v = 4")
            t[0] = 50
            return StepResult("written")
        assert gate.policy.handoff_at == 89
        t[0] = 89
        raise ReviewHandoff("own", {"limit.py"})
    def replay(*args, **kwargs):
        assert gate.policy.handoff_at is None
        t[0] += 10
        return VerifyResult(False, "boundary"), {"cases": [("edge", "failure")]}
    run.side_effect = replay
    outcome = deliver(gate, Mock(run=worker), "instruction")
    assert not outcome.verified and not j.result_for("review_handoff")
    assert j.result_for("execution_budget")["previous_review"] == 10
    assert run.call_count == judge.call_count == 1
