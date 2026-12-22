"""Counterfactual comparisons use the original bytes and never certify a red result."""
import subprocess
from unittest.mock import Mock

import pytest

from prax.core.baseline_diagnosis import OriginalInputs, classify
from prax.core.local_replay import capture, replay
from prax.core.review_context import bind_references, packet


def case(*states):
    return {"cases": [("x", s) for s in states], "case_files": {"x": "test_f.py"}}


@pytest.mark.parametrize("old,new,kind", [
    (["failure"], ["failure"], "both_failed"),
    (["pass"], ["failure"], "regression"),
    (["skipped"], ["failure"], "unknown"),
    (["error"], ["failure"], "unknown"),
    (["pass", "failure"], ["failure"], "unknown"),
    # Mixed duplicates cannot establish which invocation failed in each run.
    (["failure", "pass"], ["failure", "pass"], "unknown"),
    (["failure", "pass"], ["pass", "failure"], "unknown"),
    (["failure", "failure"], ["pass", "failure"], "unknown"),
])
def test_counterfactual_identity(old, new, kind):
    result = classify(case(*new), case(*old), {"test_f.py"})
    assert result[kind] == 1
    assert result["existing"] == (["x"] if kind == "both_failed" else [])
    assert classify(case(*new), case(*old), set())["unknown"] == 1


def test_mixed_observations_with_distinct_ids_can_be_matched():
    report = {"cases": [("x", "failure"), ("y", "pass")],
              "case_files": {"x": "test_f.py", "y": "test_f.py"}}
    result = classify(report, report, {"test_f.py"})
    assert result["both_failed"] == 1 and result["existing"] == ["x"]
    assert result["regression"] == result["unknown"] == 0


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Tester",
                        "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
                       cwd=root, check=True)
    git("init", "-q")
    (root / "scale.py").write_text("k=7\n")
    (root / "test_f.py").write_text("from scale import k\ndef test_scale(): assert k==7\n")
    git("add", ".")
    git("commit", "-qm", "baseline")
    return root


@pytest.mark.parametrize("dirty", [True, False])
def test_same_real_pytest_at_both_versions(project, dirty):
    if dirty:
        (project / "scale.py").write_text("k=9\n")
    (project / "build.sh").write_text("#!/bin/sh\n")
    (project / "build.sh").chmod(0o755)
    base = capture(project)
    origin = OriginalInputs(project, base)
    (project / "scale.py").write_text("k=12\n")
    (project / "new.py").write_text("x=1\n")
    files = capture(project)
    verdict, record = replay(project, files, ["test_f.py"], {})
    assert not verdict.passed
    details = origin.compare(files, record, {"test_f.py"}, replay)
    assert details["state"] == "compared"
    assert details["both_failed" if dirty else "regression"] == 1
    assert files == capture(project)
    if dirty:
        cold = OriginalInputs(project, base, head=origin.head)
        assert cold.compare(files, record, {"test_f.py"}, replay)["state"] == "unavailable"


def test_modified_test_not_used_as_an_identical_control(project):
    start = OriginalInputs(project, capture(project))
    (project / "test_f.py").write_text("def test_f(): assert False")
    run = Mock()
    result = start.compare(capture(project), case("failure"), {"test_f.py"}, run)
    assert result["unknown"] == 1 and result["state"] == "no_identical_test"
    run.assert_not_called()


def test_review_packet_is_bound_and_limited(project):
    origin = OriginalInputs(project, capture(project))
    (project / "scale.py").write_text("k=42")
    (project / "credentials.py").write_text("private_value=7")
    current = capture(project)
    data = packet(project, current, {"changed": ["scale.py", "credentials.py"]}, origin)
    assert data["file_index"]["@1"] == "scale.py"
    assert data["source_excerpts"]["@1"] == "k=42"
    assert "private_value" not in str(data)
    (project / "scale.py").write_text("k=3")
    assert "@1" not in packet(project, current, {"changed": ["scale.py"]}, origin)["source_excerpts"]


def test_contract_review_receives_current_production_and_old_and_new_test(project):
    origin = OriginalInputs(project, capture(project))
    original_test = (project / "test_f.py").read_text()
    (project / "scale.py").write_text("k=42")
    (project / "test_f.py").write_text(original_test.replace("==7", "==42"))
    (project / "credentials.py").write_text("private_value=7")
    current = capture(project)
    request = {"old_test_conflict": ["case"], "original_tests_in_HEAD": ["test_f.py"]}
    data = packet(project, current, request, origin)
    excerpts = {data["file_index"][k]: v for k, v in data["source_excerpts"].items()}
    assert data["original_test_contents"] == {"test_f.py": original_test}
    assert "==42" in excerpts["test_f.py"] and excerpts["scale.py"] == "k=42"
    assert "private_value" not in str(data)
    (project / "scale.py").write_text("k=99")
    assert "k=99" not in str(packet(project, current, request, origin))


def test_only_exact_citation_anchors_resolve():
    valid = {"core/x.py", "tests/z.py", "other/x.py"}
    raw = {"evidence": ["@1", "x.py", "../core/x.py", "core/x.py:32", "other/x.py#L5"],
           "tests": ["@2", "missing.py", "./tests/z.py"], "probe_path": "@2"}
    result = bind_references(raw, {"@1": "core/x.py", "@2": "tests/z.py"}, valid)
    assert result["evidence"] == ["core/x.py", "x.py", "../core/x.py", "core/x.py", "other/x.py"]
    assert result["tests"] == ["tests/z.py", "missing.py", "tests/z.py"]
    assert result["probe_path"] == "@2"
