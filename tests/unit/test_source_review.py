"""Source-review regressions independent of any particular product or codebase."""

import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.orchestrator_loop import StepResult
from prax.core.run_journal import RunJournal
from prax.investigation.diagnosis import Diagnosis, _read_source, comparison_text, review
from prax.investigation.source_pool import reference_budget
from prax.task_routing import TaskRoute, plan_task


def client(data):
    result = Mock(stop_reason="end_turn", text=json.dumps(data))
    return Mock(complete=AsyncMock(return_value=result))


def app(tmp_path):
    (tmp_path / "AGENTS.md").write_text("[Rules](rules.md)\n")
    (tmp_path / "rules.md").write_text("Retries are the responsibility of the scheduler.\n")
    (tmp_path / "queue.py").write_text("def run(job):\n    job.retry()\n")
    plan = TaskRoute("analyze", "Explain jobs", ("Explain retry", "Compare responsibilities"),
                     diagnosis="source", guides=("rules.md",))
    task = Diagnosis(root=tmp_path, journal=RunJournal(str(tmp_path), "live"), plan=plan,
                     question="How do retries work?", progress=Mock(), fallback=AsyncMock())
    return task


def response(relation="different"):
    return {"verdict": "supported", "addressed": [1, 2], "next_scope": "none", "limit": "",
            "next_check": "", "recommendation": "", "summary": "The job is retried.",
            "closing": {"intent": "explain", "answer": "The queue triggers retries.", "boundaries": []},
            "checks": {"P1": {"finding": "Retry call", "impact": "Handled locally.", "sources": ["S1"]},
                       "P2": {"finding": "Scheduler rules", "impact": "Ownership", "sources": ["S2"]}},
            "comparison": {"relation": relation, "observation": "Compare ownership.",
                           "consequence": "Two retry owners may repeat work.",
                           "guide": "S2", "implementation": "S1"}}


@pytest.mark.asyncio
async def test_router_selects_registered_documents_by_id():
    data = {"mode": "analyze", "summary": "Design", "steps": ["Read", "Compare"],
            "network": False, "diagnosis": "source", "guide_ids": [2, 2]}
    files = ("one.md", "two.md")
    route = await plan_task("Explain the pipeline", guides=files, client=client(data))
    assert route.guides == ("two.md",)
    with pytest.raises(ValueError):
        await plan_task("Explain the pipeline", guides=files, client=client(dict(data, guide_ids=[3])))
    other = {**data, "mode": "edit", "diagnosis": "none"}
    assert not (await plan_task("Edit tests", guides=files, client=client(other))).guides


@pytest.mark.parametrize("relation", ["different", "consistent"])
def test_independent_comparison_is_visible_and_bound_to_both_sources(tmp_path, relation):
    task = app(tmp_path)
    task.prepare_sources(tmp_path, [])
    worker = Mock()
    worker.run.return_value = StepResult(json.dumps({
        "findings": "WORKER DRAFT", "missing": "", "references": [{"path": "queue.py", "start": 1, "end": 2}]}))
    model = client(response(relation))
    task.reviewer = lambda data: review(data, client=model)
    result, report = task.run("Inspect", worker)
    assert result.verified and worker.run.call_count == 1
    sent = model.complete.await_args.kwargs
    assert sent["tools"] == [] and "WORKER DRAFT" not in str(sent)
    saved = task.journal.result_for("conclusion")["brief"]
    assert "queue.py:1–2" in saved and "rules.md:1–1" in saved
    assert ("设计偏差" in saved) == (relation == "different")
    assert "Compare ownership." in saved and "Two retry owners" in saved
    assert saved.endswith("The queue triggers retries.") and saved in report


@pytest.mark.parametrize("change", [{"guide": "S1"}, {"implementation": "S2"}, {"implementation": "S99"},
                                     {"relation": "unknown"}, {"consequence": ""}])
def test_unsupported_comparison_does_not_certify_the_draft(tmp_path, change):
    task = app(tmp_path)
    task.prepare_sources(tmp_path, [])
    worker = Mock()
    worker.run.return_value = StepResult(json.dumps({
        "findings": "DRAFT", "missing": "", "references": [{"path": "queue.py", "start": 1, "end": 2}]}))
    data = response()
    data["comparison"].update(change)
    task.reviewer = lambda payload: review(payload, client=client(data))
    result, report = task.run("Inspect", worker)
    assert not result.verified and not task.journal.result_for("review")
    assert "DRAFT" in report and "设计偏差" not in report


def test_existing_locations_survive_aggregate_limits_but_changed_files_and_prose_do_not(tmp_path):
    task = app(tmp_path)
    prior = RunJournal(str(tmp_path), "20261218-132140-aabbcc")
    prior.record("route", output={"mode": "analyze", "diagnosis": "source"})
    refs = {}
    for index in range(19):
        name = f"part{index}.py"
        (tmp_path / name).write_text(f"x={index}\n")
        ref = _read_source(tmp_path, {"path": name, "start": 1, "end": 1})
        refs["S" + str(index+1)] = {k: v for k, v in ref.items() if k != "lines"}
    prior.record("review", output={"conclusion": "DO NOT REUSE THIS CLAIM"}, sources=refs)
    (tmp_path / "part4.py").write_text("changed()\n")
    task.prepare_sources(tmp_path, [{"run_id": prior.run_id}])
    assert len(task.pool.current) == 18 and task.pool.changed == ["part4.py"]
    assert "DO NOT REUSE" not in task.compose("Inspect", None, 0)
    task.observe_command({"type": "item.completed", "item": {
        "type": "command_execution", "command": "cat queue.py", "exit_code": 0,
        "aggregated_output": "def run(job):\n    job.retry()\n"}})
    items = task.pool.collect([], [], True)
    assert any(entry["path"] == "queue.py" for entry in items)
    assert not any(entry["path"] == "part4.py" for entry in items)
    assert not task.pool.collect([items[0]], items, False)
    assert reference_budget(task.plan) > reference_budget(TaskRoute("analyze", "test", ("A",)))


def test_no_material_or_hidden_project_path_is_inferred(tmp_path):
    task = app(tmp_path)
    task.prepare_sources(tmp_path, [])
    assert not comparison_text({}, {})
    (tmp_path / ".private").mkdir()
    (tmp_path / ".private" / "guide.md").write_text("unrelated")
    with pytest.raises(ValueError):
        _read_source(tmp_path, {"path": ".private/guide.md", "start": 1, "end": 1})
    assert task.pool.guides == ("rules.md",)


def test_overflow_favors_direct_observations_over_history(tmp_path):
    task = app(tmp_path)
    task.prepare_sources(tmp_path, [])
    pool = task.pool
    def items(prefix):
        return [{"path": f"{prefix}{i}.py", "start": 1, "end": 1, "lines": ["a" * 2000]} for i in range(12)]
    pool.current = items("history")
    pool.observed = {"new": items("new")[0]}
    result = pool.collect(items("worker"), [], True)
    assert any(r["path"] == "new0.py" for r in result)
    assert sum(sum(map(len, r["lines"])) for r in result) <= pool.capacity


@pytest.mark.parametrize("changed", [False, True])
def test_tool_observation_available_during_timeout_only_while_fresh(tmp_path, changed):
    task = app(tmp_path)
    task.prepare_sources(tmp_path, [])
    task.observe_command({"type": "item.completed", "item": {
        "type": "command_execution", "command": "cat queue.py", "exit_code": 0,
        "aggregated_output": "def run(job):\n    job.retry()\n"}})
    if changed:
        (tmp_path / "queue.py").write_text("edited()\n")
    task.fallback.return_value = "Draft only"
    worker = Mock()
    worker.run.side_effect = TimeoutError()
    result, _ = task.run("inspect", worker)
    refs = task.fallback.await_args.args[0]["reread_excerpts_untrusted"]
    assert not result.verified and len(refs) == int(not changed)
    assert "job.retry()" not in task.journal.path.read_text()


@pytest.mark.asyncio
async def test_planner_can_only_start_with_a_verified_selected_source():
    history = [{"mode": "analyze", "diagnosis": "source", "summary": "Retry handling",
                "state": "verified", "events": [], "run_id": "A", "anchor": "", "sources": [{}],
                "verified": True}]
    data = {"mode": "analyze", "summary": "Review", "steps": ["Explain"], "network": False,
            "diagnosis": "source", "relevant": [1], "review_first": True}
    for selection, scope, expected in [([1], "source", True), ([], "source", False), ([1], "client", False)]:
        route = await plan_task("Retry behavior", history=history, allow_source_recheck=True,
                                client=client({**data, "diagnosis": scope, "relevant": selection}))
        assert route.review_first is expected


@pytest.mark.parametrize("case", ["same", "changed", "partial", "unverified", "unselected"])
def test_reopened_review_checks_files_and_recovers_coverage(tmp_path, case):
    task = app(tmp_path)
    prior = RunJournal(str(tmp_path), "20261218-155120-ddeeff")
    prior.record("route", output={"mode": "analyze", "diagnosis": "source"})
    source = _read_source(tmp_path, {"path": "queue.py", "start": 1, "end": 2})
    prior.record("review", output={"conclusion": "PRIOR CLAIM"}, sources={"S1": source})
    task.plan = replace(task.plan, review_first=True,
                        related_runs=(prior.run_id if case != "unselected" else "other",))
    if case == "changed":
        (tmp_path / "queue.py").write_text("def run(job):\n    scheduler.dispatch(job)\n")
    task.prepare_sources(tmp_path, [{"run_id": prior.run_id, "verified": case != "unverified",
                                     "diagnosis": "source"}])
    assert task.events_only is (case in {"same", "partial"})
    if not task.events_only:
        return
    task.set_schema = Mock()
    worker = Mock()
    (tmp_path / "worker.py").write_text("retry_if_late()")
    worker.run.return_value = StepResult(json.dumps({"references": [
        {"path": "worker.py", "start": 1, "end": 1}]}))
    base = {"verdict": "supported", "addressed": [1, 2], "conclusion": "Current behavior",
            "limit": "", "sources": ["S1", "S2"], "next_scope": "none", "next_check": ""}
    if case == "partial":
        task.reviewer = AsyncMock(side_effect=[
            {**base, "verdict": "partial", "next_scope": "source", "addressed": [1],
             "limit": "No worker", "next_check": "Examine worker"},
            {**base, "sources": ["S1", "S2", "S3"]}])
    else:
        task.reviewer = AsyncMock(return_value=base)
    outcome, result = task.run("Review", worker)
    assert outcome.verified and "Current behavior" in result and "PRIOR CLAIM" not in result
    assert worker.run.call_count == int(case == "partial")
    assert task.reviewer.await_count == 1 + int(case == "partial")
    if case == "partial":
        assert "Examine worker" in worker.run.call_args.args[0]
