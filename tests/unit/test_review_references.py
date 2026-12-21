from pathlib import Path
import subprocess
from unittest.mock import Mock
import pytest

from prax.core.local_acceptance import LocalAcceptance
from prax.core.run_journal import RunJournal
from prax.core.orchestrator_loop import VerifyResult


def verifier(tmp_path, correction, *, defect=False):
    root = tmp_path / "tree"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for name in ("test_units.py", "sensors.py", "units.py"):
        (root / name).write_text("pass")
    plan = dict(status="defect" if defect else "ready", criterion="保留小数",
                assessment="检查单位转换路径", tests=["test_units.py"],
                evidence=["sensors.py", "old_path.py"],
                probe_path="test_negative.py", probe_source="def test_below_zero(): assert True")
    return LocalAcceptance(root, "转换温度", "repair", RunJournal(str(tmp_path), "check"),
                           Mock(), lambda: VerifyResult(True), judge=Mock(side_effect=[plan, correction]),
                           runner=Mock(return_value=(VerifyResult(True), {})))


def test_approved_reference_requires_actual_replay_of_unchanged_plan(tmp_path):
    v = verifier(tmp_path, {"paths": ["units.py"]})
    assert v().passed
    assert v.judge.call_count == 2
    assert v.judge.call_args.args[1]["unresolved_citations"] == ["old_path.py"]
    assert v.journal.result_for("acceptance_plan")["evidence"] == ["sensors.py", "units.py"]
    assert v.runner.call_args.args[2] == ["test_units.py"]
    assert list(v.runner.call_args.args[3]) == ["test_negative.py"]


@pytest.mark.parametrize("reply", [
    {"paths": []}, {"paths": ["unrelated.py"]}, {"paths": ["../units.py"]},
    {"paths": ["units.py", "test_units.py"]}, {"paths": ["sensors.py"]},
    {"paths": ["units.py"], "tests": []}, {"paths": ["units.py"], "status": "ready"},
])
def test_unresolved_or_scope_changing_references_never_approve(tmp_path, reply):
    v = verifier(tmp_path, reply)
    assert not v().passed
    assert v.judge.call_count == 2
    v.runner.assert_not_called()


def test_correcting_a_file_cannot_waive_an_objection(tmp_path):
    v = verifier(tmp_path, {"paths": ["units.py"]}, defect=True)
    assert not v().passed
    v.runner.assert_called_once()


def test_retries_are_bounded_across_the_whole_task(tmp_path):
    v = verifier(tmp_path, {"paths": ["units.py"]})
    assert v().passed
    assert v._references({"assessment": "再试一次", "evidence": ["missing.py"]}, v.original) == []
    assert v.judge.call_count == 2


@pytest.mark.parametrize("correction,expected", [("test_units.py", True), ("units.py", False)])
def test_contract_change_still_requires_the_original_test_file(tmp_path, correction, expected):
    v = verifier(tmp_path, {})
    v.judge = Mock(return_value={"paths": [correction]})
    paths = v._references({"assessment": "变更", "evidence": ["sensors.py"]}, v.original, ["test_units.py"])
    assert bool(paths) is expected
