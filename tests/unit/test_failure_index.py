"""The diagnostic preview is not the acceptance criteria."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core.baseline_diagnosis import diagnostic_report
from prax.core.local_acceptance import LocalAcceptance
from prax.core.local_replay import capture, replay
from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL, VERIFY_HARNESS_ERROR, VerifyResult
from prax.core.run_journal import RunJournal


@pytest.fixture
def many(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Test",
                        "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
                       cwd=root, check=True)
    git("init", "-q")
    (root / "values.py").write_text("value = 10\n")
    (root / "test_many.py").write_text(
        "import pytest\nfrom values import value\n"
        "@pytest.mark.parametrize('key',range(27))\n"
        "def test_old(key): assert value == -1\n"
        "def test_changed(): assert value == 10\n")
    git("add", ".")
    git("commit", "-qm", "baseline")
    return root


def test_large_assertion_set_keeps_actual_regression_outside_preview(many, tmp_path):
    plan = dict(status="ready", assessment="数值", criterion="正值", evidence=["values.py"],
                tests=["test_many.py"], probe_path="test_control.py",
                probe_source="from values import value\ndef test_control(): assert value > 0\n")
    j = RunJournal(str(tmp_path), "many")
    gate = LocalAcceptance(many, "调整", "repair", j, Mock(), lambda: VerifyResult(True),
                           judge=Mock(return_value=plan))
    (many / "values.py").write_text("value = 5\n")
    answer = gate()
    assert answer.status == VERIFY_FEATURE_FAIL and not answer.passed
    proof = j.result_for("acceptance_tests")
    assert len(proof["diagnostics"]) == 8
    assert len(proof["failure_index"]) == proof["failure"] == 28
    assert diagnostic_report(proof) and not proof["repairable_exception"]
    assert gate.attribution["both_failed"] == 27 and gate.attribution["regression"] == 1
    assert len(gate.last_failure) == 1 and "test_changed" in gate.last_failure[0]
    assert len(gate.attribution["examples"]) == 20


@pytest.mark.parametrize("tail", ["pytest.skip()", "raise AttributeError()", "raise ValueError()"])
def test_mixed_tail_never_authorizes_a_write(many, tail):
    with (many / "test_many.py").open("a") as test:
        test.write(f"def test_last(): {tail}\n")
    verdict, report = replay(many, capture(many), ["test_many.py"], {})
    assert verdict.status == VERIFY_HARNESS_ERROR and not verdict.passed
    assert len(report["diagnostics"]) == 8 and len(report["failure_index"]) == 28
    assert not report["repairable_exception"]
    assert report["phase"] == "harness"
    assert report["failure_index"][-1][1] != "assertion"
