"""Coverage for failed execution reports, ignored inputs and review navigation."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core.baseline_diagnosis import classify, diagnostic_report
from prax.core.local_acceptance import LocalAcceptance
from prax.core.local_replay import capture
from prax.core.orchestrator_loop import VERIFY_HARNESS_ERROR, VerifyResult
from prax.core.review_context import bind_references, citation_candidates, project_guide
from prax.core.run_journal import RunJournal


def sample(name="AttributeError"):
    return dict(phase="harness", reports=["hash"], exit=1, failure=1,
                case_files={"A": "test_a.py"}, cases=[("A", "failure")],
                diagnostics=[dict(case="A", phase="harness", exception=name)])


@pytest.mark.parametrize("change", [
    {"skipped": 1}, {"exit": 0}, {"exit": -1}, {"reports": []},
    {"diagnostics": []}, {"phase": "import"}, {"case_files": {}},
    {"cases": [("A", "failure"), ("A", "failure")]},
])
def test_incomplete_execution_not_diagnosed(change):
    assert diagnostic_report(sample())
    assert not diagnostic_report({**sample(), **change})


def test_exception_class_changes_are_not_preexisting():
    assert classify(sample(), sample("RuntimeError"), {"test_a.py"})["unknown"] == 1


def test_longer_label_requires_explicit_review():
    paths = {"config/STRUCTURE.md", "tests/test_u.py", "old/test_u.py", "keys/secret.py"}
    values = ["config/STRUCTURE.md replaced", "test_u.py", "keys/secret.py note"]
    assert set(citation_candidates(paths, values)) == paths - {"keys/secret.py"}
    answer = {"evidence": values}
    assert bind_references(answer, {}, paths) == answer


def test_guide_is_bounded_and_uses_only_public_names():
    files = [f"m{i}/pom.xml" for i in range(400)] + [
        "lib/Funds.java", "AGENTS.md", "lib/SecretKey.java", "tests/test_users.py", ".local/AGENTS.md"]
    guide = project_guide(files, "检查 Funds 和 SecretKey")
    assert guide["named_files"] == ["lib/Funds.java"]
    assert guide["rules"] == ["AGENTS.md"] and len(guide["build"]) == 24
    assert guide["test_roots"] == ["tests"]


@pytest.mark.parametrize("edit_test", [True, False])
def test_real_ignored_input_and_original_exception_never_release(tmp_path, edit_test):
    root = tmp_path / "repo"
    root.mkdir()
    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Test",
                        "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
                       cwd=root, check=True)
    git("init", "-q")
    (root / ".gitignore").write_text("values.py\n")
    (root / "values.py").write_text("value=1\n")
    test = root / "test_a.py"
    test.write_text("import values\ndef test_a(): assert values.missing == 1\n")
    git("add", "-f", ".")
    git("commit", "-qm", "base")
    journal = RunJournal(str(tmp_path), "check")
    plan = dict(status="ready", assessment="核对", criterion="正数", evidence=["values.py"],
                tests=["test_a.py"], probe_path="test_extra.py",
                probe_source="from values import value\ndef test_ok(): assert value>0\n")
    gate = LocalAcceptance(root, "调整数值", "repair", journal, Mock(), lambda: VerifyResult(True),
                           judge=Mock(return_value=plan))
    (root / "values.py").write_text("value=2\n")
    if edit_test:
        test.write_text(test.read_text() + "\ndef test_positive(): assert values.value>0\n")
    start = capture(root)
    verdict = gate()
    assert verdict.status == VERIFY_HARNESS_ERROR and not verdict.passed
    origin = journal.result_for("failure_origin")
    assert origin["both_failed"] == 1 and origin["state"] == "compared"
    assert not gate.last_failure and capture(root) == start
    assert not subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=root)



def test_mixed_duplicate_status_cannot_prove_original_blocker():
    old = sample()
    old["cases"].append(("A", "pass"))
    result = classify(old, old, {"test_a.py"})
    assert result["unknown"] == 1 and not result["existing"]


@pytest.fixture
def paired_gate(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "numbers_local.py").write_text("v = 1\n")
    (root / "test_first.py").write_text(
        "import numbers_local as m\ndef test_change_state(): m.seen = True\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=QA",
                    "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "base"], cwd=root, check=True)
    j = RunJournal(str(tmp_path), "paired")
    form = dict(status="ready", assessment="检查数值", criterion="行为一致", evidence=["numbers_local.py"],
                tests=["test_first.py", "test_new.py"], probe_path="test_probe.py",
                probe_source="from numbers_local import v\ndef test_regression(): assert v == 1\n")
    g = LocalAcceptance(root, "修复计算", "repair", j, Mock(), lambda: VerifyResult(True),
                        judge=Mock(return_value=form))
    (root / "numbers_local.py").write_text("v = 2\n")
    (root / "test_new.py").write_text(
        "import numbers_local as m\n"
        "def test_order(): assert not getattr(m, 'seen', False)\n"
        "def test_values(): assert m.v == 3\n")
    return g


def test_new_assertions_compare_same_suite_without_becoming_old_exemptions(paired_gate):
    from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL
    gate = paired_gate
    current = capture(gate.root)
    result = gate()
    assert not result.passed and result.status == VERIFY_FEATURE_FAIL
    origin = gate.journal.result_for("failure_origin")
    assert origin["paired_red"] == 2 and origin["regression"] == 1 and not origin["unknown"]
    assert not gate._prior_failures and len(gate.last_failure) == 3
    assert not gate.journal.result_for("finding")
    reverse = gate.journal.result_for("baseline_observations")
    assert reverse["files"] == ["test_first.py", "test_new.py", "test_probe.py"]
    assert {e["kind"] for e in reverse["pairs"]} == {"paired_red", "regression"}
    assert capture(gate.root) == current
    assert not (gate.root / "test_probe.py").exists()


@pytest.mark.parametrize("issue", ["timeout", "skip", "missing", "order", "no_report", "id", "mixed"])
def test_additional_comparison_never_discards_failed_evidence(paired_gate, issue):
    from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL
    gate = paired_gate
    calls = []

    def run(root, files, tests, extra, *, timeout, changed_sources=()):
        calls.append(timeout)
        r = sample("AssertionError")
        r.update(phase="assertion", case_files={"A": "test_probe.py", "B": "test_first.py"})
        r["cases"].append(("B", "pass"))
        if issue == "mixed":
            r["cases"].append(("A", "pass"))
        if root != gate.root:
            if issue == "timeout":
                raise TimeoutError
            if issue == "skip":
                r["skipped"] = 1
            if issue == "missing":
                r["cases"].pop()
            if issue == "order":
                r["cases"].reverse()
            if issue == "no_report":
                r["reports"] = []
            if issue == "id":
                r["cases"][-1] = ("other", "pass")
        return VerifyResult(False, "assertion", VERIFY_FEATURE_FAIL), r

    gate.runner = run
    gate.policy.deadline = gate.policy.clock() + 120
    assert gate().status == VERIFY_FEATURE_FAIL and gate.last_failure == ["A"]
    assert gate.attribution["unknown"] == 1 and not gate._prior_failures
    assert len(calls) == 2 and calls[1] <= 30


def test_edited_original_and_new_checks_are_not_silently_combined(paired_gate):
    from prax.core.baseline_diagnosis import OriginalInputs
    gate = paired_gate
    (gate.root / "test_first.py").write_text("def test_changed(): pass")
    src = gate.root / "test_new.py"
    report = sample()
    report["case_files"]["A"] = src.name
    runner = Mock()
    assert isinstance(gate.inputs, OriginalInputs)
    result = gate.inputs.compare_additions(capture(gate.root), report, ["test_first.py", src.name], {}, runner)
    assert result["state"] == "unavailable" and not runner.called
