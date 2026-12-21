"""Boundary checks for bounded, authorized recovery of an offline suite."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prax.core import replay_recovery
from prax.core.local_replay import EvidenceError
from prax.core.orchestrator_loop import VerifyResult


def recover(run, tests, probes, *, old=None, records=None, **options):
    return replay_recovery.recover_suites(
        run, "root", {"src/service.py": "stamp"}, tests, probes,
        originals=old, changes=["src/service.py"],
        failure=EvidenceError("unavailable", phase="collection"),
        report=Mock(), record=records.append if records is not None else Mock(),
        remaining=options.pop("remaining", 120), **options,
    )


def passed():
    return VerifyResult(True), {"pass": 1}


@pytest.mark.parametrize("tests, probes", [
    (["test_one.py"], {}),
    ([], {"test_probe.py": "probe"}),
    (["src/test/java/p/OneTest.java", "src/test/java/q/TwoTest.java"], {}),
    (["app/src/test/java/p/OneTest.java"], {"app/src/test/java/p/ProbeTest.java": "probe"}),
])
def test_one_unit_retries_the_exact_request_once(tests, probes):
    log = []
    answer = passed()
    run = Mock(return_value=answer)
    assert recover(run, tests, probes, records=log) is answer
    run.assert_called_once_with("root", {"src/service.py": "stamp"}, tests, probes)
    assert [(e["state"], e["files"]) for e in log] == [("retried", tests + list(probes))]


@pytest.mark.parametrize("phase", ["dependency", "compile", "report", "timeout"])
def test_single_retry_cannot_loop_or_convert_a_blocker_to_success(phase):
    run = Mock(side_effect=[EvidenceError("again", phase=phase), passed()])
    with pytest.raises(EvidenceError):
        recover(run, ["test_one.py"], {})
    assert run.call_count == 1


@pytest.mark.parametrize("tests, probes", [
    (["test_only.py"], {}),
    (["m/src/test/java/p/ATest.java", "m/src/test/java/q/BTest.java"],
     {"m/src/test/java/r/ProbeTest.java": "probe"}),
])
def test_single_unit_with_originals_retries_the_blocked_version_only(tests, probes):
    old = {tests[0]: b"original bytes"}
    run = Mock(return_value=passed())
    recover(run, tests, probes, old=old)
    run.assert_called_once_with("root", {"src/service.py": "stamp"}, list(old), {}, originals=old)


def test_small_budget_preserves_the_complete_baseline_retry():
    old = {f"test_{i}.py": bytes([i]) for i in range(5)}
    run = Mock(return_value=passed())
    recover(run, list(old), {}, old=old, limit=3)
    assert run.call_count == 3
    assert all(call.kwargs["originals"] for call in run.call_args_list)
    assert run.call_args.args[2:] == (list(old), {})
    assert run.call_args.kwargs["originals"] == old


def test_one_slot_for_originals_only_runs_the_exact_old_scope():
    old = {"test_old.py": b"before"}
    run = Mock(return_value=passed())
    recover(run, ["test_old.py", "test_current.py"], {"test_new.py": "new"}, old=old, limit=1)
    run.assert_called_once_with("root", {"src/service.py": "stamp"}, list(old), {}, originals=old)


@pytest.mark.parametrize("size, limit, expected", [(5, 5, 5), (14, 20, 5), (8, 3, 3)])
def test_batches_cover_the_requested_files_once_before_full_replay(size, limit, expected):
    tests = [f"test_{i}.py" for i in range(size - 2)]
    probes = {"test_x.py": "x", "test_y.py": "y"}
    run = Mock(return_value=passed())
    assert recover(run, tests, probes, limit=limit)[0].passed
    assert run.call_count == expected
    assert run.call_args.args[2:] == (tests, probes)
    covered = []
    for call in run.call_args_list[:-1]:
        selected, extra = call.args[2:]
        assert set(selected) <= set(tests)
        assert extra == {path: probes[path] for path in extra}
        assert 0 < len(selected) + len(extra) < size
        covered.extend([*selected, *extra])
    assert Counter(covered) == Counter(tests + list(probes))


def test_java_module_cannot_be_split_when_diagnostic_batches_are_merged():
    tests = [f"app/mod{i}/src/test/java/p/OneTest.java" for i in range(5)]
    probes = {f"app/mod{i}/src/test/java/q/ProbeTest.java": str(i) for i in range(5)}
    run = Mock(return_value=passed())
    recover(run, tests, probes)
    assert run.call_count == 5
    assert run.call_args.args[2:] == (tests, probes)
    seen = []
    for call in run.call_args_list[:-1]:
        selected, extra = call.args[2:]
        assert [p.split("/src/")[0] for p in selected] == [p.split("/src/")[0] for p in extra]
        seen.extend(selected)
    assert Counter(seen) == Counter(tests)


def test_current_diagnostics_leave_room_for_full_originals_with_bytes_restored():
    old = {f"test_{i}.py": bytes([i]) for i in range(5)}
    tests = list(old) + ["test_current.py"]
    probes = {"test_extra.py": "independent"}
    run = Mock(return_value=passed())
    recover(run, tests, probes, old=old)
    assert run.call_count == 5
    assert run.call_args_list[0].args[2:] == (tests, probes)
    assert not run.call_args_list[0].kwargs
    seen = []
    for call in run.call_args_list[1:-1]:
        selected, extra = call.args[2:]
        assert extra == {}
        assert call.kwargs["originals"] == {p: old[p] for p in selected}
        seen.extend(selected)
    assert Counter(seen) == Counter(list(old))
    assert run.call_args.args[2:] == (list(old), {})
    assert run.call_args.kwargs == {"originals": old}


@pytest.mark.parametrize("blocked", [True, False])
def test_non_green_batch_cannot_be_certified_by_other_batches(blocked):
    bad = EvidenceError("missing", phase="import") if blocked else (VerifyResult(False), {})
    run = Mock(side_effect=[bad, passed(), passed(), passed(), passed()])
    with pytest.raises(EvidenceError):
        recover(run, [f"test_{i}.py" for i in range(5)], {})
    assert run.call_count == 4


@pytest.mark.parametrize("size", [1, 5])
def test_full_failure_is_returned_without_substitution(size):
    failed = VerifyResult(False, "assertion"), {"failure": 1}
    run = Mock(side_effect=[passed()] * (size - 1) + [failed])
    assert recover(run, [f"test_{i}.py" for i in range(size)], {}) is failed
    assert run.call_count == size


@pytest.mark.parametrize("remaining, cap", [(120, 90), (10, 10)])
def test_timeout_is_shared_by_batches_and_full_run(monkeypatch, remaining, cap):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(replay_recovery, "time", SimpleNamespace(monotonic=lambda: clock.now))
    budgets = []

    def run(root, snapshot, tests, probes, *, timeout, changed_sources):
        assert changed_sources == ["src/service.py"]
        budgets.append(timeout)
        clock.now += 1
        return passed()

    recover(run, [f"test_{i}.py" for i in range(5)], {}, remaining=remaining)
    assert budgets == [cap - i for i in range(5)]


def test_late_result_cannot_certify_the_suite(monkeypatch):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(replay_recovery, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def run(root, snapshot, tests, probes, *, timeout):
        clock.now += timeout + 1
        return passed()

    with pytest.raises(EvidenceError) as error:
        recover(run, ["test_one.py"], {})
    assert error.value.phase == "timeout"


@pytest.mark.parametrize("tests, options", [([], {}), (["test_a.py"], {"remaining": 0}),
                                           (["test_a.py"], {"limit": 0})])
def test_no_retry_without_scope_or_budget(tests, options):
    run = Mock(return_value=passed())
    with pytest.raises(EvidenceError):
        recover(run, tests, {}, **options)
    run.assert_not_called()
