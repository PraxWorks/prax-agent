"""Offline checks for sibling-project citations and private, re-read history."""

from __future__ import annotations

import json
import os
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.orchestrator_loop import StepResult
from prax.core.run_journal import RunJournal
from prax.investigation.diagnosis import Diagnosis, _read_source
from prax.task_routing import TaskRoute


def history():
    at = "2026-01-01T10:00:00+08:00"
    return {"kind": "historical_conversation", "at": at, "turns": [
        {"at": at, "user": "PRIVATE USER REQUEST", "reply": "PRIVATE REPORTED WORK"},
    ]}


@pytest.mark.parametrize("name", ["build.gradle", "build.gradle.kts"])
def test_gradle_declarations_allow_only_nonsensitive_ranges(tmp_path, name):
    ref = {"path": name, "start": 1, "end": 1}
    (tmp_path / name).write_text('minSdkVersion 23\nstorePassword "example"\n')
    assert _read_source(tmp_path, ref)["lines"] == ["minSdkVersion 23"]
    with pytest.raises(ValueError):
        _read_source(tmp_path, {**ref, "end": 2})
    for bad in ("config.gradle", "settings.gradle.kts", "gradle.properties"):
        (tmp_path / bad).write_text("minSdkVersion 23")
        with pytest.raises(ValueError):
            _read_source(tmp_path, {**ref, "path": bad})


def test_partial_history_verdict_visible_without_being_promoted(tmp_path):
    task, worker = setup_case(tmp_path, check=Mock(return_value=history()), fallback=AsyncMock())
    task.reviewer.return_value = {**verdict("S1", "H1", supported=False), "next_scope": "events"}
    result, text = task.run("inspect", worker)
    assert not result.verified and "Incomplete evidence" in text
    assert "H1  other" in text and "S1  ../other/" in text and "Worker draft" not in text
    assert task.journal.result_for("conclusion")["origin"] == "review"


def test_manifest_support_is_limited_to_public_declarations(tmp_path):
    name = "AndroidManifest.xml"
    ref = {"path": name, "start": 1, "end": 1}
    (tmp_path / name).write_text('<activity android:name=".Home" />\n<meta-data android:value="private" />')
    assert "Home" in _read_source(tmp_path, ref)["lines"][0]
    with pytest.raises(ValueError):
        _read_source(tmp_path, {**ref, "end": 2})


@pytest.mark.parametrize("again", [True, False])
def test_interrupted_review_reuses_read_only_evidence_once(tmp_path, again):
    check = Mock(return_value=history())
    task, worker = setup_case(tmp_path, check=check, fallback=AsyncMock())
    task.reviewer.side_effect = [PermissionError(), PermissionError() if again else verdict("S1", "H1")]
    outcome, _ = task.run("inspect", worker)
    assert task.reviewer.await_count == 2 and worker.run.call_count == 1
    assert outcome.verified is not again
    assert task.reviewer.await_args_list[0] == task.reviewer.await_args_list[1]


def test_changed_witness_stops_review_retry(tmp_path):
    check = Mock(side_effect=[history(), RuntimeError()])
    task, worker = setup_case(tmp_path, check=check, fallback=AsyncMock())
    task.reviewer.side_effect = [PermissionError(), verdict("S1", "H1")]
    outcome, _ = task.run("inspect", worker)
    assert task.reviewer.await_count == 1 and worker.run.call_count == 1
    assert not outcome.verified


@pytest.mark.parametrize("progress", [True, False])
def test_follow_up_only_when_new_source_was_found(tmp_path, progress):
    task, worker = setup_case(tmp_path, check=Mock(return_value=history()), fallback=AsyncMock())
    original = worker.run.return_value
    other = StepResult(original.text.replace("main.py", "store.py"))
    (task.reference_root / "src/store.py").write_text("save()")
    worker.run.side_effect = [original, other if progress else original, original]
    part = verdict("S1", "H1", supported=False)
    task.reviewer.side_effect = [part, part, verdict("S1", "S2", "H1")]
    result, _ = task.run("inspect", worker)
    assert result.verified is progress and worker.run.call_count == (3 if progress else 2)


def verdict(*sources, supported=True):
    return {"verdict": "supported" if supported else "partial", "sources": list(sources),
            "addressed": [1], "conclusion": "The current source implements the requested behavior.",
            "limit": "" if supported else "Incomplete evidence", "next_scope": "source",
            "next_check": "Check the branch"}


def setup_case(tmp_path, *, ref="src/main.py", external=True, check=None, fallback=None):
    local, sibling = tmp_path / "local", tmp_path / "other"
    for directory, value in ((local, "LOCAL"), (sibling, "SIBLING")):
        (directory / "src").mkdir(parents=True)
        (directory / "src/main.py").write_text(value)
    reviewer = AsyncMock(return_value=verdict("S1", "H1") if check else verdict("S1"))
    task = Diagnosis(root=local, reference_root=sibling if external else None,
                     journal=RunJournal(str(tmp_path), "run"), history_check=check,
                     progress=Mock(), question="What changed?", reviewer=reviewer, fallback=fallback,
                     plan=TaskRoute("analyze", "compare", ("trace",), diagnosis="source"))
    worker = Mock()
    worker.run.return_value = StepResult(json.dumps({
        "references": [{"path": ref, "start": 1, "end": 1}], "findings": "Worker draft", "missing": "",
    }))
    return task, worker


@pytest.mark.parametrize("path", ["src/main.py", "../other/src/main.py"])
def test_same_named_file_is_always_bound_to_sibling(tmp_path, path):
    check = Mock(return_value=history())
    task, worker = setup_case(tmp_path, ref=path, check=check)
    task.follow_leads([{"sources": [{"path": "src/main.py", "start": 1, "end": 1}]}])
    task.restore_sources(Mock(side_effect=AssertionError))
    assert not task.check_local_changes() and not task._current_excerpts()
    outcome, text = task.run("inspect", worker)
    assert outcome.verified and check.call_count == 2
    seen = task.reviewer.await_args.args[0]["evidence"]
    assert seen["H1"] == history()
    assert seen["S1"]["lines"] == ["SIBLING"] and seen["S1"]["project"] == "other"
    assert "H1" not in task.evidence and "../other/src/main.py:1-1" in text
    assert "H1  other" in text and history()["at"] in text
    row = next(e for e in task.journal.events() if e["step"] == "review")
    assert row["sources"]["H1"] == {"at": history()["at"], "project": "other"}
    assert row["sources"]["S1"]["path"] == "../other/src/main.py"
    assert "../other/src/main.py" in task.journal.result_for("step")["text"]
    assert "PRIVATE" not in task.journal.path.read_text() + str(worker.mock_calls) + str(task.progress.mock_calls)
    assert "../other/" in worker.run.call_args.args[0]


@pytest.mark.parametrize("path", [
    "../local/src/main.py", "../other/../local/src/main.py", "../../local/src/main.py",
    "../other//src/main.py", "/src/main.py", "src/../../local/src/main.py", r"..\local\src\main.py",
    "absolute", "link", "directory_link", "hardlink",
])
def test_external_citations_cannot_escape(tmp_path, path):
    if path == "absolute":
        path = str(tmp_path / "other/src/main.py")
    if path in {"link", "hardlink", "directory_link"}:
        local, target = tmp_path / "local/src/main.py", tmp_path / "other/src"
        # Both projects are created by setup_case.
        task, worker = setup_case(tmp_path, ref="src/alias.py" if path != "directory_link" else "alias/main.py")
        if path == "directory_link":
            (target.parent / "alias").symlink_to(local.parent, target_is_directory=True)
        elif path == "link":
            (target / "alias.py").symlink_to(local)
        else:
            os.link(local, target / "alias.py")
    else:
        task, worker = setup_case(tmp_path, ref=path)
    outcome, _ = task.run("inspect", worker)
    assert not outcome.verified
    task.reviewer.assert_not_awaited()
    with pytest.raises(ValueError):
        _read_source(task.root, {"path": "../other/src/main.py", "start": 1, "end": 1})


def test_only_separate_real_sibling_is_allowed(tmp_path):
    task, _ = setup_case(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(task.reference_root, target_is_directory=True)
    for ref in (task.root, alias, task.root / "src"):
        with pytest.raises(ValueError):
            Diagnosis(root=task.root, reference_root=ref, journal=task.journal, plan=task.plan,
                      progress=task.progress, question=task.question)


@pytest.mark.parametrize("swap", ["symlink", "same_contents", "file_change"])
def test_recheck_rejects_root_replacement_even_with_identical_files(tmp_path, swap):
    task, worker = setup_case(tmp_path)

    async def change(_):
        root = task.reference_root
        if swap == "file_change":
            source = root / "src/main.py"
            source.write_text(source.read_text() + " changed")
        else:
            saved = root.rename(tmp_path / "saved")
            if swap == "symlink":
                root.symlink_to(saved, target_is_directory=True)
            else:
                (root / "src").mkdir(parents=True)
                (root / "src/main.py").write_text("SIBLING")
        return verdict("S1")

    task.reviewer.side_effect = change
    outcome, _ = task.run("inspect", worker)
    assert not outcome.verified and not task.journal.result_for("review")


def test_parent_directory_swapped_during_open(tmp_path, monkeypatch):
    task, worker = setup_case(tmp_path)
    original = os.open
    sub = task.reference_root / "src"
    saved = tmp_path / "saved"

    def replace(path, *args, **kwargs):
        if path == "src" and kwargs.get("dir_fd") is not None and not saved.exists():
            sub.rename(saved)
            sub.symlink_to(task.root / "src", target_is_directory=True)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace)
    outcome, _ = task.run("inspect", worker)
    assert saved.exists() and not outcome.verified
    task.reviewer.assert_not_awaited()


@pytest.mark.parametrize("ids", [("H1",), ("S1",), ("H1", "S1", "H2")])
def test_history_and_current_source_both_required(tmp_path, ids):
    task, worker = setup_case(tmp_path, check=history, fallback=AsyncMock())
    task.reviewer.return_value = verdict(*ids)
    result, answer = task.run("inspect", worker)
    assert not result.verified and "Worker draft" in answer
    assert "PRIVATE" not in task.journal.path.read_text()
    task.fallback.assert_not_awaited()


@pytest.mark.parametrize("failure", ["before", "after", "mutated", "invalid", "next_review"])
def test_unreadable_or_changed_history_cannot_be_certified(tmp_path, failure):
    original = history()
    changed = history()
    changed["turns"][0]["reply"] = "PRIVATE changed"
    error = LookupError("PRIVATE exception")
    check = Mock(side_effect={
        "before": [error], "after": [original, error], "mutated": [original, original],
        "invalid": [{"kind": "historical_conversation", "turns": []}],
        "next_review": [original, original, changed, changed],
    }[failure])
    task, worker = setup_case(tmp_path, check=check)

    async def inspect(payload):
        if failure == "mutated":
            original["turns"][0]["user"] = "PRIVATE new request"
        return verdict("S1", "H1", supported=failure != "next_review" or check.call_count > 2)

    task.reviewer.side_effect = inspect
    result, answer = task.run("inspect", worker)
    assert not result.verified and result.stop_reason == "harness_error"
    assert "PRIVATE" not in task.journal.path.read_text() + answer + str(worker.mock_calls)
    assert task.reviewer.await_count == int(failure not in {"before", "invalid"})


@pytest.mark.parametrize("field", ["next_check", "summary", "highlights", "recommendation", "answer", "boundary"])
def test_reviewer_cannot_forward_history_to_worker_or_journal(tmp_path, field):
    task, worker = setup_case(tmp_path, check=history)
    copied = "Repeat PRIVATE REPORTED WORK"
    if field in {"answer", "boundary"}:
        closing = {"answer": copied if field == "answer" else "Valid only for the old version.",
                   "boundaries": [{"kind": "history", "detail": copied}] if field == "boundary" else []}
        extra = {"closing": closing}
    else:
        extra = {field: [copied] if field == "highlights" else copied}
    task.reviewer.return_value = {**verdict("S1", "H1"), **extra}
    outcome, text = task.run("inspect", worker)
    assert not outcome.verified and worker.run.call_count > 1
    assert "PRIVATE" not in task.journal.path.read_text() + text + str(worker.mock_calls)


def test_history_is_optional_and_scoped_to_the_selected_project(tmp_path):
    local, worker = setup_case(tmp_path, external=False, check=history)
    result, text = local.run("inspect", worker)
    assert result.verified and "H1  local" in text
    assert local.evidence["S1"]["lines"] == ["LOCAL"]
    other, worker = setup_case(tmp_path / "second")
    other.reviewer.return_value = verdict("H1", "S1")
    assert not other.run("inspect", worker)[0].verified
    assert "H1" not in other.reviewer.await_args.args[0]["evidence"]


@pytest.mark.parametrize(("external", "check"), [(True, None), (True, history), (False, history)])
def test_scoped_review_ignores_legacy_handoff(tmp_path, external, check):
    task, worker = setup_case(tmp_path, external=external, check=check)
    task.journal.record("handoff", output={"status": "found", "provider": "claude",
                        "objective": "obsolete", "decisions": [], "remaining": [],
                        "reported_done": [], "checks": [], "request_excerpt": "unrelated"})
    result, _ = task.run("inspect", worker)
    assert result.verified and "prior_requirements_untrusted" not in task.reviewer.await_args.args[0]


def test_history_callback_failure_preserves_only_unverified_draft(tmp_path):
    check = Mock(side_effect=[history(), OSError("PRIVATE source")])
    task, worker = setup_case(tmp_path, check=check, fallback=AsyncMock())
    result, answer = task.run("inspect", worker)
    assert not result.verified and result.stop_reason == "answered_unverified"
    assert "Worker draft" in answer and "../other/src/main.py" in answer
    assert "PRIVATE" not in task.journal.path.read_text() + str(worker.mock_calls)
    task.fallback.assert_not_awaited()
