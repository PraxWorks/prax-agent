from unittest.mock import Mock

import pytest

from prax.core.repair_policy import RepairPolicy
from prax.core.replay_recovery import recover_suites
from prax.core.orchestrator_loop import VerifyResult
from prax.core.local_replay import EvidenceError


def cases(failing, passing=""):
    return [(k, "pass") for k in passing] + [(k, "failure") for k in failing]


def test_budget_earned_with_concrete_progress():
    p = RepairPolicy()
    assert p.decide(1, "v1", cases("ab")).action == "repair"
    assert p.decide(2, "v2", cases("bc", "a")).action == "replan"
    d = p.decide(3, "v3", cases("d", "abc"))
    assert d.action == "replan" and d.allowance == 4 and d.resolved == 2
    assert p.decide(4, "v4", cases("", "abcd")).action == "finish"


@pytest.mark.parametrize("reason", ["unchanged", "more_green", "regression", "stale", "budget", "missing"])
def test_no_false_progress(reason):
    now = [0]
    p = RepairPolicy(clock=lambda: now[0])
    p.decide(1, "v1", cases("a"))
    if reason == "unchanged":
        d = p.decide(2, "v1", cases("a"))
    elif reason == "more_green":
        assert p.decide(2, "v2", cases("a", "xyz")).action == "replan"
        d = p.decide(3, "v3", cases("a", "xyzbcdef"))
    elif reason == "regression":
        p.decide(2, "v2", cases("b", "a"))
        d = p.decide(3, "v3", cases("a", "b"))
    elif reason == "stale":
        now[0] = 1801
        d = p.decide(2, "v2", cases("z", "a"))
    elif reason == "budget":
        for i in range(2,7):
            d = p.decide(i, str(i), cases("abcdef"[i-1], "abcdef"[:i-1]))
    else:
        d = p.decide(2, "v2", cases("", "xyz"))
    assert d.action in {"stop", "review"}


def recover(run, record, *, why="import", old=None, limit=5):
    return recover_suites(run, None, {}, ["test_a.py", "test_b.py"],
                          {"test_x.py":"x"}, originals=old, changes=[], limit=limit,
                          failure=EvidenceError("fixture", phase=why), report=Mock(),
                          record=record, remaining=15)


@pytest.mark.parametrize("phase", ["import", "collection", "compile", "dependency"])
def test_blocked_group_cannot_hide_remaining_results_or_grant_pass(phase):
    log=[]
    def run(root, files, tests, extra):
        if "test_a.py" in tests:
            raise EvidenceError("broken", phase=phase)
        return VerifyResult(True), {"pass":1}
    with pytest.raises(EvidenceError, match="完整验收仍受阻"):
        recover(run,log.append,why=phase)
    assert [e["state"] for e in log] == ["blocked","pass","pass"]
    assert log[-1]["files"] == ["test_x.py"]


def test_subset_success_requires_full_identical_retest():
    run=Mock(return_value=(VerifyResult(True),{"pass":1}))
    assert recover(run,Mock())[0].passed
    assert run.call_count==4
    assert run.call_args.args[2:]==(["test_a.py","test_b.py"],{"test_x.py":"x"})
    with pytest.raises(EvidenceError):
        recover(run,Mock(),limit=2)


def test_preserve_unavailable_original_even_when_current_passes():
    def run(root, files, tests, extra, originals=None):
        if originals:
            raise EvidenceError("missing import",phase="import")
        return VerifyResult(True),{"pass":4}
    log=[]
    with pytest.raises(EvidenceError):
        recover(run, log.append, old={"test_a.py":b"original"})
    assert log[0]["files"]==["test_a.py","test_b.py","test_x.py"]
    assert log[-1]["baseline"] and log[-1]["state"]=="blocked"


@pytest.mark.parametrize("phase",["timeout","report","limit","skipped","assertion"])
def test_no_retry_unauthorized_error(phase):
    run=Mock()
    with pytest.raises(EvidenceError):
        recover(run,Mock(),why=phase)
    run.assert_not_called()
