import json
from unittest.mock import AsyncMock

import pytest

from prax.investigation import cli
from prax.investigation.batch import collect
from prax.investigation.evidence import snapshot
from prax.investigation.submission import submission


@pytest.fixture
def cases(tmp_path):
    suite = tmp_path / "exam"
    inputs = [{"id": "a", "goal": "核对顺序"}, {"id": "b", "goal": "Is this correct?"}]
    for row in inputs:
        folder = suite / "projects" / row["id"]
        folder.mkdir(parents=True)
        (folder / "spec.md").write_text(row["id"])
        (folder / "nested").mkdir()
        (folder / "nested" / "check.py").write_text("print(42)")
        (folder / ".ignored.md").write_text("hidden")
    (suite / "inputs.json").write_text(json.dumps(inputs))
    (suite / "grader.py").write_text("raise RuntimeError")
    return suite, tmp_path / "answers"


def answer(root, goal):
    return {"goal": goal, "status": "failed", "snapshot": snapshot(root)[1],
            "metrics": {"elapsed_ms": 100, "iterations": 4}}


@pytest.mark.asyncio
async def test_collect_separates_fresh_projects_from_grader_and_other_samples(cases):
    suite, output = cases
    roots = []

    async def run(root, goal):
        roots.append(root)
        assert sorted(p.name for p in root.iterdir()) == ["nested", "spec.md"]
        assert (root / "spec.md").read_text() == ("a" if goal == "核对顺序" else "b")
        return answer(root, goal)

    report = await collect(run, suite, output, repeat=3, label="round", settings={"model": "dummy"})
    assert report["planned"] == 6 and report["statuses"] == {"failed": 6}
    assert report["model_calls"] == 24 and report["elapsed_ms"] == 600
    assert not report["graded"] and not report["changed"]
    assert len(set(roots)) == 6 and not any(root.exists() for root in roots)
    assert len(list(output.glob("run-*/*.json"))) == 6
    for sample in output.glob("run-*/*.json"):
        exported = output / "submissions" / sample.relative_to(output)
        assert json.loads(exported.read_text()) == submission(json.loads(sample.read_text()))
    assert json.loads((output / "summary.json").read_text()) == report
    with pytest.raises(FileExistsError):
        await collect(run, suite, output, repeat=1, label="again", settings={})
    assert len(roots) == 6


def test_submission_preserves_all_tool_evidence_and_does_not_edit_the_audit():
    first = {"status": "passed", "finding": {"lines": [2]}, "gaps": []}
    final = {"status": "unverified", "finding": None, "gaps": ["Missing rule"]}
    read = {"tool": "read_project", "paths": ["rules.md", "lib.py"]}
    failure = {"tool": "run_python", "run_id": "r1", "exit_code": 1, "stdout": ""}
    success = {"tool": "run_scenario", "run_id": "r2", "exit_code": 0, "stdout": "actual"}
    original = {**final, "schema": "prax-investigation-v1", "unchanged": False,
                "trace": [{"stage": "investigate"}, read, failure, success, {"assessment": first},
                          {"stage": "review"}, {"correction": "invalid_finding"}, {"assessment": final}]}
    before = json.dumps(original)
    assert submission(original) == {**original, "schema": "prax-submission-v1",
                                     "trace": [read, failure, success]}
    assert json.dumps(original) == before


@pytest.mark.parametrize("row", [
    {"stage": "review", "exit_code": 1}, {"stage": "unknown"}, {"correction": "other"},
    {"assessment": {"tool": "run_python"}}, {"tool": ""}, None,
])
def test_unknown_receipts_are_never_silently_dropped(row):
    assert submission({"trace": [row]})["trace"] == [row]


@pytest.mark.asyncio
async def test_errors_and_changes_cannot_disappear(cases):
    suite, output = cases

    async def run(root, goal):
        if goal == "核对顺序":
            raise RuntimeError("do not disclose this")
        record = answer(root, goal)
        (root / "nested" / "check.py").write_text("print(42)")
        (root / "new.txt").write_text("added")
        return record

    report = await collect(run, suite, output, repeat=1, label="round", settings={})
    assert report["changed"] == 1 and report["statuses"] == {"error": 1, "failed": 1}
    assert "do not disclose" not in (output / "run-1/a.json").read_text()
    assert not json.loads((output / "run-1/b.json").read_text())["unchanged"]
    assert not (suite / "projects/b/new.txt").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["", ".", "..", "/tmp", "../a", "a/b", "a", "A", "a b"])
async def test_preflight_rejects_ambiguous_ids_without_contacting_model(cases, name):
    suite, output = cases
    run = AsyncMock()
    (suite / "inputs.json").write_text(json.dumps([{"id": "a", "goal": "first"}, {"id": name, "goal": "next"}]))
    with pytest.raises(ValueError):
        await collect(run, suite, output, repeat=1, label="round", settings={})
    run.assert_not_called()
    assert not output.exists()


@pytest.mark.asyncio
async def test_collection_never_writes_into_project_or_reads_linked_case(cases):
    suite, output = cases
    run = AsyncMock()
    with pytest.raises(ValueError):
        await collect(run, suite, suite / "answers", repeat=1, label="round", settings={})
    folder = suite / "projects" / "b"
    folder.rename(suite / "other")
    folder.symlink_to(suite / "other")
    with pytest.raises(ValueError):
        await collect(run, suite, output, repeat=1, label="round", settings={})
    run.assert_not_called()


def test_cli_collect_records_settings_and_permissions(cases, monkeypatch, capsys):
    suite, output = cases
    responses = []

    async def run(root, goal, **options):
        responses.append(options)
        return answer(root, goal)

    monkeypatch.setattr(cli, "investigate", run)
    assert cli.main(["evaluate", "--codex", "--codex-effort", "low", "--allow-api", "--retry-model",
                     "--projects", str(suite), "--output", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["repeat"] == 1 and result["settings"]["effort"] == "low"
    assert all(x["allow_api"] and x["retry_model"] and not x["allow_python"] for x in responses)
    assert len(responses) == 2


@pytest.mark.parametrize("args", [
    ["evaluate", "--repeat", "3", "--codex"],
    ["evaluate", "--allow-api", "--codex"],
    ["investigate", "goal", "--root", ".", "--codex", "--trace-api"],
    ["evaluate", "--projects", "dir", "--output", "out", "--codex", "--trace-api", "--allow-python"],
    ["evaluate", "--projects", "dir", "--codex"],
    ["investigate", "--root", ".", "--codex"],
    ["investigate", "a goal", "--root", ".", "--verify-report", "report.json"],
])
def test_rejects_ignored_execution_options(args):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def test_local_preview_reports_only_eligible_paths_and_counts(tmp_path, monkeypatch, capsys):
    for name in ("LLMClient", "CodexClient"):
        monkeypatch.setattr(cli, name, lambda: pytest.fail("preview contacted a provider"))
    (tmp_path / "rules.md").write_text("Do not print source text.")
    (tmp_path / "skipped.py").write_text("token = 'hidden'")
    (tmp_path / "check.py").write_text("raise AssertionError('do not run')")
    (tmp_path / "link.py").symlink_to(tmp_path / "check.py")
    args = ["investigate", "--root", str(tmp_path), "--preview-input"]
    assert cli.main(args) == 0
    raw = capsys.readouterr().out
    assert not any(value in raw for value in ("skipped.py", "hidden", "Do not print", "link.py", "AssertionError"))
    info = json.loads(raw)
    assert info["files"] == ["check.py", "rules.md"]
    assert info["snapshot"] == snapshot(tmp_path)[1]
    assert info["skipped"]["possible_credentials"] == info["skipped"]["linked_or_special"] == 1
    assert info["has_markdown"] and info["has_python"]
    (tmp_path / "check.py").unlink()
    (tmp_path / "rules.md").unlink()
    assert cli.main(args) == 2
    empty = json.loads(capsys.readouterr().out)
    assert empty["snapshot"] is None and not empty["files"] and not empty["has_python"]


@pytest.mark.parametrize("extra", [["goal"], ["--allow-api"], ["--codex"], ["--retry-model"]])
def test_local_preview_rejects_active_options(extra):
    with pytest.raises(SystemExit) as error:
        cli.main(["investigate", "--root", ".", "--preview-input", *extra])
    assert error.value.code == 2


def test_filtered_file_does_not_change_the_provider_snapshot(tmp_path):
    (tmp_path / "rule.md").write_text("Keep this file.")
    original = snapshot(tmp_path)
    (tmp_path / "lexer.py").write_text("self.token = ''")
    assert snapshot(tmp_path) == original
    (tmp_path / "lexer.py").write_text("token = 'excluded content'")
    assert snapshot(tmp_path) == original
