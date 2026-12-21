"""One task clock for dispatch, evidence collection, and repair."""
import asyncio
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from prax.core.codex_cli_executor import CodexCliExecutor
from prax.core.local_acceptance import LocalAcceptance
from prax.core.local_replay import EvidenceError, capture, replay
from prax.core.orchestrator_loop import StepInterrupted, VERIFY_HARNESS_ERROR, VerifyResult
from prax.core.repair_policy import RepairPolicy
from prax.core.run_journal import RunJournal


def test_planning_spends_original_task_budget(monkeypatch):
    now = [123.0]
    monkeypatch.setattr("prax.core.repair_policy.time.time", lambda: 1020)
    policy = RepairPolicy.from_task(1000, 600, clock=lambda: now[0])
    assert policy.remaining() == 580
    now[0] += 575
    assert policy.remaining() == 5
    policy.review_seconds = 18
    assert policy.decide(1, "v1", [("case", "failure")]).action == "stop"
    assert not policy.pending
    with pytest.raises(ValueError):
        RepairPolicy.from_task(1000, 20)


@pytest.mark.parametrize("seconds", [0, -1, 1801, float("inf"), float("nan")])
def test_invalid_budgets_cannot_extend_default(seconds):
    with pytest.raises(ValueError):
        RepairPolicy.from_task(1, seconds)


def test_full_review_retains_deadline_and_does_not_certify_late_success(tmp_path):
    now = [0.0]
    clock = RepairPolicy(seconds=30, clock=lambda: now[0])
    root = tmp_path / "project"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "test_a.py").write_text("def test_a(): assert True\n")
    def judge(*args):
        now[0] += 19
        return dict(status="ready", assessment="existing", criterion="check", evidence=["test_a.py"],
                    tests=["test_a.py"], probe_path="", probe_source="")
    def test_runner(*args, timeout=180):
        assert timeout == 11
        now[0] += 12
        return VerifyResult(True, "green"), {"cases": [("x", "pass")]}
    gate = LocalAcceptance(root, "run", "replay", RunJournal(str(tmp_path), "clock"),
                           Mock(), lambda: VerifyResult(True), judge=judge, runner=test_runner, policy=clock)
    assert gate().status == VERIFY_HARNESS_ERROR
    assert gate.journal.result_for("acceptance")["verified"] is False
    with pytest.raises(EvidenceError, match="整单"):
        gate._timed_run()


def test_expired_worker_never_reaches_subprocess(monkeypatch):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *_a, **_k: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError):
        CodexCliExecutor(network_access=True, offline_remaining=lambda: 1)
    cli = CodexCliExecutor(network_access=False, offline_remaining=lambda: 0)
    with pytest.raises(StepInterrupted):
        asyncio.run(cli.run("do not launch"))


@pytest.mark.skipif(os.name != "posix", reason="POSIX worker process group")
def test_running_offline_worker_is_reaped_at_deadline(tmp_path, monkeypatch):
    stub = tmp_path / "codex"
    stub.write_text("#!/bin/sh\necho $$ > worker.pid\nexec /bin/sleep 30\n")
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    marker = tmp_path / "worker.pid"
    cli = CodexCliExecutor(network_access=False, offline_remaining=lambda: 0 if marker.exists() else .05)

    async def run():
        await asyncio.wait_for(cli.run("local fixture", cwd=str(tmp_path)), timeout=5)

    with pytest.raises(StepInterrupted, match="budget exhausted"):
        asyncio.run(run())
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline replay")
def test_actual_failure_location_is_bound_without_forwarding_assertion_text(tmp_path):
    root = tmp_path / "project"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    test = "test_failure.py"
    (root / test).write_text("def test_wrong():\n    assert False, 'private raw value'\n")
    result, record = replay(root, capture(root), [test], {})
    assert not result.passed
    issue = record["diagnostics"][0]
    assert record["case_files"][issue["case"]] == test
    assert issue["test_line"] == 2
    assert "private raw value" not in str(record) + result.output


def test_repair_review_only_receives_complete_failed_independent_checks():
    from prax.core.review_context import failing_probes

    sample = "def test_contract(): assert False"
    paths = ["test_fail.py", "test_ok.py", "test_old.py", "test_long.py"]
    probes = dict.fromkeys(paths, sample)
    probes["test_long.py"] = "x" * 8192
    locations = [
        {"case": "old", "test": "test_old.py", "original": True},
        {"case": "passed", "test": "test_ok.py"},
        {"case": "red", "test": "test_long.py"},
        {"case": "red", "test": "test_fail.py"},
        {"case": "red", "test": "unrelated.py"},
    ]
    assert failing_probes(probes, locations, ["old", "red"]) == {"test_fail.py": sample}
    assert failing_probes(probes, locations, ["red"], limit=2) == {}
    assert failing_probes(probes, locations, []) == {}
