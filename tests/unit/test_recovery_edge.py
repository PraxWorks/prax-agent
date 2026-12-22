"""Boundary checks for bounded, authorized recovery of an offline suite."""
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prax.core import replay_recovery
from prax.core.local_replay import EvidenceError
from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL, VerifyResult


def recover(run, tests, probes, *, old=None, records=None, **options):
    return replay_recovery.recover_suites(
        run, "root", {"src/service.py": "stamp"}, tests, probes,
        originals=old, changes=["src/service.py"],
        failure=options.pop("failure", EvidenceError("unavailable", phase="collection")),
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


def test_missing_module_run_cannot_clear_earlier_assertions():
    tests = ["one/src/test/java/foo/ATest.java", "two/src/test/java/bar/BTest.java"]
    proof = {"case_files": {"red": tests[0]}, "failure": 1}
    run, records = Mock(return_value=passed()), []
    with pytest.raises(EvidenceError, match="原失败保留"):
        recover(run, tests, {}, failure=EvidenceError("missing", partial=proof), records=records)
    assert run.call_count == 1 and run.call_args.args[2:] == (tests[1:], {})
    assert records[0]["proof"] == proof and records[1]["state"] == "pass"


@pytest.mark.parametrize("green", [False, True])
def test_stale_original_retries_first_then_runs_current_single_module_only_for_diagnosis(green):
    path = "one/src/test/java/foo/ATest.java"
    probe = {"one/src/test/java/foo/ProbeTest.java": "probe"}
    old, records = {path: b"unchanged original"}, []
    run = Mock(side_effect=[EvidenceError("old", phase="compile"), (VerifyResult(green), {"pass": int(green)})])
    with pytest.raises(EvidenceError):
        recover(run, [path], probe, old=old, records=records)
    assert run.call_count == 2 and run.call_args_list[0].kwargs == {"originals": old}
    assert run.call_args.args[2:] == ([path], probe) and not run.call_args.kwargs
    assert records[0]["state"] == "blocked" and not records[1]["baseline"]


def test_offline_dependency_reuses_last_slot_only_for_buildable_modules():
    tests = [f"{name}/src/test/java/p/ATest.java" for name in ("core", "app")]
    probe = {"core/src/test/java/p/ProbeTest.java": "probe"}
    blocked = EvidenceError("missing jar", phase="dependency")
    run = Mock(side_effect=[blocked, passed(), blocked, passed()])
    with pytest.raises(EvidenceError, match="改前通过 1 项，当前通过 1 项") as exc:
        recover(run, tests, probe, old=dict.fromkeys(tests, b"before"), limit=4, failure=blocked)
    assert "ProbeTest.java" not in str(exc.value)
    assert run.call_count == 4 and run.call_args.args[2:] == (tests[:1], probe)


@pytest.mark.parametrize("variant", [
    "complete", "unauthorized", "missing", "skipped", "foreign", "collision", "wrong_exit",
    "missing_report", "lost_diagnostic", "originals", "green_status_only", "wrong_runner",
])
def test_split_only_proves_red_with_complete_disjoint_evidence(variant):
    tests = ["engine/src/test/java/x/PriceTest.java", "ui/src/test/java/y/RenderTest.java"]
    bad = {"runner": "maven", "phase": "assertion", "reports": ["red-xml"], "exit": 1,
           "cases": [("price", "failure")], "case_files": {"price": tests[0]},
           "pass": 0, "failure": 1, "diagnostics": [{"case": "price", "phase": "assertion",
                                                     "exception": "AssertionError", "test_line": 7}]}
    good = {"runner": "maven", "phase": "pass", "reports": ["green-xml"], "exit": 0,
            "cases": [("label", "pass")], "case_files": {"label": tests[1]}, "pass": 1, "failure": 0}
    if variant == "missing":
        good["cases"] = []
    if variant == "skipped":
        good["cases"] = [("label", "skipped")]
    if variant == "foreign":
        good["case_files"]["label"] = "unrelated.java"
    if variant == "collision":
        good.update(cases=[("price", "pass")], case_files={"price": tests[1]})
    if variant == "wrong_exit":
        bad["exit"] = 2
    if variant == "missing_report":
        good["reports"] = []
    if variant == "lost_diagnostic":
        bad["diagnostics"] = []
    if variant == "green_status_only":
        good["exit"] = 1
    if variant == "wrong_runner":
        bad["runner"] = "pytest"
    opts = {"allow_repair": variant != "unauthorized", "failure": EvidenceError("missing", partial=bad),
            "old": dict.fromkeys(tests, b"baseline") if variant == "originals" else None}
    run = Mock(return_value=(VerifyResult(True), good))
    if variant != "complete":
        with pytest.raises(EvidenceError):
            recover(run, tests, {}, **opts)
    else:
        result, proof = recover(run, tests, {}, **opts)
        assert not result.passed and result.status == VERIFY_FEATURE_FAIL
        assert proof["repair_only"] and proof["reports"] == ["red-xml", "green-xml"]
        assert proof["cases"] == [("price", "failure"), ("label", "pass")]
        assert proof["diagnostics"][0]["test_line"] == 7
        assert bad["cases"] == [("price", "failure")]
    assert run.call_count == 1 and run.call_args.args[2] == tests[1:]
