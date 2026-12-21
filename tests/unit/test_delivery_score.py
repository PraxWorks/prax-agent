"""Independent replay uses generated fixtures, never a developer checkout or model."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from prax.core.llm_client import ModelConfig
from prax.delivery import runtime, score, suites
from prax.delivery.checks import Case, CheckRun
from prax.delivery.journal import digest, read, write
from prax.delivery.worker import Access

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX candidate snapshots")

_SOURCE = "src/step.py"
_OLD = "n + int(n > 0)"
_REGRESSION = "n + int(n < 1)"
_PARTIAL = "n + int(n >= 0)"
_FIXED = "n + 1"
_GOAL = "Increment every integer by one."
_SETTINGS = {"max_turns": 12, "max_tools": 24, "max_candidates": 3, "timeout": 300, "model": "test"}
_RUN = {"id": "step", "repeat": 1, "dir": "test-1", "unchanged": True, "interventions": 0}


def _git(root, *args):
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Tester", "-c",
                    "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false", *args],
                   cwd=root, check=True, env={"PATH": os.environ["PATH"], "GIT_CONFIG_GLOBAL": os.devnull,
                                             "GIT_CONFIG_NOSYSTEM": "1"})


def _plan(batch, **extra):
    plan = {"version": 1, "label": "before", "repeat": 1, "settings": _SETTINGS, "runs": [_RUN]}
    write(batch / "submissions.json", {**plan, **extra})


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    suite, batch = tmp_path / "suite", tmp_path / "batch"
    original = suite / "projects/step"
    (original / "src").mkdir(parents=True)
    write(suite / "inputs.json", [{"id": "step", "goal": _GOAL}])
    (original / _SOURCE).write_text(f"def step(n):\n    return {_OLD}\n")
    for name, n in [("projects", 5), ("checks", 0), ("holdout", -1)]:
        folder = suite / name / "step"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"test_{name}.py").write_text(
            f"from step import step\n\ndef test_increment():\n    assert step({n}) == {n + 1}\n")
    root, output = batch / "test-1/project", batch / "test-1/run"
    shutil.copytree(original, root)
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "fixture")
    _plan(batch)

    def submit(*versions):
        changes = iter(zip((_OLD, *versions), versions))

        async def decision(*args, reviewing, **kwargs):
            if reviewing:
                value = {"approved": True, "reason": "fixture"}
            else:
                old, new = next(changes)
                value = {"decision": "repair", "edits": [{"path": _SOURCE, "old": old, "new": new}]}
            return {"decision": value, "access": access.label,
                    "metrics": {"calls": 1, "tools": 1, "attempts": [],
                                                   "usage": {"input_tokens": 15}}}

        monkeypatch.setattr(runtime, "decide", decision)
        access = Access(None, ModelConfig("fixture", "test", "", "", "openai"))
        return asyncio.run(runtime.deliver(root, _GOAL, output, access,
                                           acceptance=suite / "checks/step", allow_tests=True))

    return suite, batch, submit


@pytest.fixture
def fast(experiment, monkeypatch):
    async def check(files, tests):
        name, = tests
        source = files[_SOURCE].split("return ")[1].strip()
        failures = {_OLD: {"checks", "holdout"}, _REGRESSION: {"projects"}, _PARTIAL: {"holdout"}, _FIXED: set()}
        bad = Path(name).stem[5:] in failures[source]
        return CheckRun((Case(name + "::test_increment", "failed" if bad else "passed"),), "", 10)

    monkeypatch.setattr(suites, "run_checks", check)
    return experiment


def _score(batch, suite):
    return asyncio.run(score.score(batch, suite))


@pytest.mark.skipif(sys.platform != "darwin", reason="Exercises macOS sandbox-exec")
def test_real_sandbox_rechecks_immutable_project(experiment, tmp_path):
    suite, batch, submit = experiment
    assert submit(_REGRESSION, _FIXED)["status"] == "ready_for_review"
    report = tmp_path / "grade.json"
    args = [str(batch), "--suite", str(suite), "--output", str(report), "--allow-tests"]
    assert score.main(args) == 0
    result = read(report)
    summary = result["summary"]
    assert summary["independent"] == summary["final_pass"] == 1
    assert summary["first_pass"] == summary["overclaims"] == 0
    assert summary["calls"] == 3 and summary["usage"] == {"input_tokens": 45}
    row, = result["rows"]
    assert "public.regression" in row["first"]["issues"]
    assert row["baseline"]["holdout"]["cases"][0]["status"] == "failed"
    assert row["final"]["checks"]["holdout"]["cases"][0]["status"] == "passed"
    assert _OLD in (batch / "test-1/project" / _SOURCE).read_text()
    assert score.main(["--compare", str(report), str(report), "--output", str(tmp_path / "delta.json")]) == 0
    assert read(tmp_path / "delta.json")["changes"] == {"unchanged": 1}


def test_external_only_no_public_suite(fast):
    suite, batch, submit = fast
    for folder in (suite / "projects/step", batch / "test-1/project"):
        (folder / "test_projects.py").unlink()
    _git(batch / "test-1/project", "commit", "-qam", "no public test")
    submit(_FIXED)
    assert _score(batch, suite)["summary"]["independent"] == 1


def test_hidden_failure_and_missing_answers_remain_in_denominator(fast):
    suite, batch, submit = fast
    submit(_PARTIAL)
    _plan(batch, repeat=2)
    result = _score(batch, suite)
    failed, missing = result["rows"]
    assert failed["overclaim"] and "holdout.unfixed" in failed["final"]["issues"]
    assert missing["status"] == "missing" and not missing["independent"]
    assert result["summary"]["planned"] == 2
    assert result["summary"]["independent"] == 0 and result["summary"]["ungraded"] == 1
    assert result["summary"]["missing_metrics"] == 1


def test_assisted_result_cannot_count_as_independent(fast):
    suite, batch, submit = fast
    submit(_FIXED)
    _plan(batch, runs=[{**_RUN, "interventions": 1}])
    summary = _score(batch, suite)["summary"]
    assert summary["assisted"] == summary["final_pass"] == 1
    assert summary["independent"] == summary["overclaims"] == 0


@pytest.mark.parametrize("change", ["report", "receipt", "goal", "untracked", "tests", "payload", "hash",
                                    "budget", "project", "suite", "dirlink", "unchanged"])
def test_reject_stale_or_inconsistent_inputs(fast, change):
    suite, batch, submit = fast
    report = submit(_FIXED)
    folder, output = batch / "test-1", batch / "test-1/run"
    if change == "goal":
        write(suite / "inputs.json", [{"id": "step", "goal": "A different task."}])
    elif change == "report":
        write(output / "report.json", {**report, "status": "unresolved"})
    elif change == "receipt":
        write(output / "state.json", {})
    elif change == "tests":
        (suite / "checks/step/test_checks.py").write_text("# changed")
    elif change == "payload":
        write(output / "candidate.json", {})
    elif change == "hash":
        _plan(batch, runs=[{**_RUN, "report_sha256": "altered"}])
    elif change == "budget":
        _plan(batch, settings={**_SETTINGS, "timeout": 99})
    elif change == "suite":
        (suite / "projects/step" / _SOURCE).write_text("changed")
    elif change == "dirlink":
        folder.rename(batch / "real")
        folder.symlink_to(batch / "real")
    elif change == "unchanged":
        _plan(batch, runs=[{**_RUN, "unchanged": False}])
    else:
        (folder / "project" / ("unexpected.py" if change == "untracked" else _SOURCE)).write_text("changed")
    summary = _score(batch, suite)["summary"]
    assert summary["independent"] == 0 and summary["ungraded"] == 1


def test_invalid_first_candidate_and_blocked_checks(fast, monkeypatch):
    suite, batch, submit = fast
    submit(_OLD, _FIXED)  # First proposed replacement is a no-op.
    row, = _score(batch, suite)["rows"]
    assert row["independent"] and row["first"]["result"] == "no_candidate"
    real_checks = suites.run_checks

    async def skipped(files, tests):
        if "test_holdout" in tests[0]:
            return CheckRun((Case("case", "skipped"),), "", 3)
        return await real_checks(files, tests)

    monkeypatch.setattr(suites, "run_checks", skipped)
    row, = _score(batch, suite)["rows"]
    assert row["final"]["result"] == "holdout_blocked" and not row["independent"]


@pytest.mark.parametrize("name", ["../outside", "./a", ".git", "a/b", "/tmp", ""])
def test_submission_must_be_a_single_component(fast, name):
    suite, batch, _ = fast
    _plan(batch, runs=[{**_RUN, "dir": name}])
    with pytest.raises(ValueError):
        _score(batch, suite)


def test_duplicate_and_out_of_range_slots_are_rejected(fast):
    suite, batch, _ = fast
    for rows in ([_RUN, _RUN], [{**_RUN, "repeat": 2}], [{**_RUN, "id": "unexpected"}]):
        _plan(batch, runs=rows)
        with pytest.raises(ValueError):
            _score(batch, suite)


def test_reusing_a_saved_answer_cannot_score_twice(fast):
    suite, batch, submit = fast
    submit(_FIXED)
    shutil.copytree(batch / "test-1", batch / "test-2")
    copy = batch / "test-2/run/report.json"
    copy.write_text(json.dumps(read(copy)))
    _plan(batch, repeat=2, runs=[_RUN, {**_RUN, "repeat": 2, "dir": "test-2"}])
    result = _score(batch, suite)
    assert result["summary"]["independent"] == 1
    assert result["rows"][1]["final"]["result"] == "duplicate_submission"


@pytest.mark.parametrize("key, value", [("model", "different"), ("effort", "high"), ("retry", False)])
def test_settings_match_actual_experiment(fast, key, value):
    suite, batch, submit = fast
    submit(_FIXED)
    _plan(batch, settings={**_SETTINGS, key: value})
    row, = _score(batch, suite)["rows"]
    assert row["used_routes"] == row["routes"]
    assert not row["independent"] and row["final"]["result"] == "contract_mismatch"


def test_same_answer_is_rechecked_and_inconsistent_passes_are_rejected(fast, monkeypatch):
    suite, batch, submit = fast
    submit(_FIXED)
    original, calls = suites.run_checks, []

    async def flaky(files, tests):
        if "holdout" in tests[0]:
            calls.append(1)
            if len(calls) == 2:
                return CheckRun((Case(tests[0] + "::test_increment", "failed"),), "", 7)
        return await original(files, tests)

    monkeypatch.setattr(suites, "run_checks", flaky)
    row, = _score(batch, suite)["rows"]
    assert len(calls) == 3 and row["final"]["result"] == "unstable" and not row["independent"]


def test_scoring_refuses_a_moving_target(fast, monkeypatch):
    suite, batch, submit = fast
    submit(_FIXED)
    original = suites.run_checks

    async def interrupted(files, tests):
        (suite / "holdout/step/test_holdout.py").write_text("# externally changed")
        return await original(files, tests)

    monkeypatch.setattr(suites, "run_checks", interrupted)
    with pytest.raises(ValueError, match="changed"):
        _score(batch, suite)


def test_cli_checks_authorization_before_execution(fast, tmp_path):
    suite, batch, _ = fast
    with pytest.raises(SystemExit):
        score.main([str(batch), "--suite", str(suite), "--output", str(tmp_path / "no.json")])
    with pytest.raises(SystemExit):
        score.main([str(batch), "--suite", str(suite), "--output", str(batch / "no.json"), "--allow-tests"])
    assert not (batch / "no.json").exists() and not (tmp_path / "no.json").exists()


def _seal(value):
    value.pop("sha256")
    value["sha256"] = digest(value)
    return value


def test_comparison_keeps_regressions_even_when_total_unchanged(fast):
    suite, batch, submit = fast
    submit(_FIXED)
    _plan(batch, repeat=2)
    before = _score(batch, suite)
    after = deepcopy(before)
    after["settings"]["model"] = "v2"
    after["rows"][0]["repeat"], after["rows"][1]["repeat"] = 2, 1
    result = score.compare_scores(before, _seal(after))
    assert result["changes"] == {"improved": 1, "regressed": 1}
    assert result["settings_diff"] == {"model": ["test", "v2"]}
    assert result["pairs"][0]["after"]["status"] == "missing"
    after["summary"]["independent"] += 1
    with pytest.raises(ValueError, match="corrupt"):
        score.compare_scores(before, after)


@pytest.mark.parametrize("field", ["repeat", "goal", "source", "holdout", "checks", "timeout", "scope"])
def test_refuse_incomparable_reports(fast, field):
    suite, batch, submit = fast
    submit(_FIXED)
    before = _score(batch, suite)
    after = json.loads(json.dumps(before))
    row = after["rows"][0]
    if field in ("repeat", "scope"):
        row[field] = "different"
    elif field == "timeout":
        after["settings"][field] += 1
    else:
        row["identity"][field] = "different"
    with pytest.raises(ValueError):
        score.compare_scores(before, _seal(after))
