"""Evidence, compact terminal feedback, and safe replay of public updates."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.console_progress import ConsoleProgress
from prax.core.orchestrator_loop import StepResult
from prax.core.run_journal import RunJournal
from prax.investigation.diagnosis import Diagnosis, infer, short_answer
from prax.investigation.project_memory import public_update
from prax.task_routing import TaskRoute


def test_compact_screen_retains_path_in_history_only(tmp_path):
    directory = tmp_path / "src" / "business" / "domain"
    directory.mkdir(parents=True)
    (directory / "record.py").write_text("return False\n")
    visible, saved = [], []
    view = ConsoleProgress(visible.append, root=tmp_path, compact=True, on_activity=saved.append)
    cmd = {"type": "command_execution", "id": "a", "command": "cat src/business/domain/record.py"}
    view.event({"type": "item.started", "item": cmd})
    view.last = 0
    view.event({"type": "item.completed", "item": {**cmd, "exit_code": 0, "aggregated_output": "PRIVATE"}})
    assert len(visible) == 1 and "record.py" in visible[0] and "business/" not in visible[0]
    assert "src/business/domain/record.py" in saved[0] and "完成" in saved[-1]
    assert view.last > 0 and view.commands == 1 and "PRIVATE" not in str(saved + visible)


@pytest.mark.parametrize("item", [
    {"phase": "final_answer"}, {"type": "reasoning"}, {"type": "command_execution"},
    {"moderation": {"display": "hide"}}, {"moderation": {"display": "block"}},
    {"text": "api_key=private"}, {"text": "cat /Users/me/notes.txt"}, {"text": "uid=23451"},
])
def test_only_explicit_public_commentary_is_replayed(item):
    base = {"type": "agent_message", "phase": "commentary", "text": "The record is reused."}
    assert public_update({"type": "item.completed", "item": base}) == base["text"]
    assert not public_update({"type": "item.completed", "item": {**base, **item}})


def check(step, source):
    return {"finding": f"Observed {step}.", "impact": f"Meaning of {step}.", "sources": [source]}


def decision(*, partial=False):
    return {"verdict": "partial" if partial else "supported", "addressed": [1] if partial else [1, 2],
            "limit": "Missing expiry" if partial else "", "next_check": "Read expiry." if partial else "",
            "next_scope": "source" if partial else "none", "sources": ["S1"] if partial else ["S1", "S2"],
            "checks": {"P1": check("lookup", "S1"), "P2": check("expiry", "S1" if partial else "S2")},
            "conclusion": "The entry is cached.", "summary": "Caching", "recommendation": "Test expiry.",
            "highlights": ["Fact"]}


def case(tmp_path):
    (tmp_path / "lookup.py").write_text("fetch()\nexpire()\n")
    first = decision(partial=True)
    final = decision()
    reviewer = AsyncMock(side_effect=[first, final])
    task = Diagnosis(root=tmp_path, journal=RunJournal(str(tmp_path), "demo"), progress=Mock(),
                     plan=TaskRoute("analyze", "lookup", ("Lookup", "Expiry"), diagnosis="source"),
                     question="How does this work?", reviewer=reviewer, fallback=AsyncMock())
    schemas = []
    task.set_schema = schemas.append
    ref = {"path": "lookup.py", "start": 1, "end": 1}
    worker = Mock()
    draft = StepResult(json.dumps({"findings": "First complete report", "references": [ref], "missing": ""}))
    return task, schemas, worker, draft, ref


def test_source_summary_ends_with_the_business_answer_even_without_advice(tmp_path):
    task, schemas, worker, draft, _ = case(tmp_path)
    bottom_line = "Finding the key does not mean the cached value is still usable."
    review = {**decision(), "sources": ["S1"], "recommendation": "",
              "checks": {"P1": check("lookup", "S1"), "P2": check("expiry", "S1")},
              "limit": "No live metrics were collected.",
              "closing": {"intent": "explain", "answer": bottom_line, "boundaries": []}}
    task.reviewer.side_effect = [review]
    worker.run.return_value = draft
    outcome, full = task.run("inspect", worker)
    saved = task.journal.result_for("conclusion")
    assert "closing" in schemas[0]["required"]
    assert outcome.verified and saved["scope"] == "source"
    assert saved["brief"].endswith(bottom_line)
    assert not any(label in saved["brief"] for label in ["未确认", "建议", review["limit"]])
    assert review["limit"] in full


def test_partial_answer_names_the_affected_claim_and_keeps_followup_in_the_process(tmp_path):
    task, _, worker, draft, _ = case(tmp_path)
    gap = "Only the expiry caller was read. The TTL is unknown."
    answer = "This call can reuse a cached value while the entry is valid."
    review = {**decision(partial=True), "closing": {
        "intent": "explain", "answer": answer, "boundaries": [{"kind": "source", "detail": gap}]}}
    task.reviewer.side_effect = [review]
    worker.run.side_effect = [draft, StepResult(json.dumps({"references": []}))]
    result, full = task.run("inspect", worker)
    saved = task.journal.result_for("conclusion")
    assert not result.verified and not saved["verified"] and saved["origin"] == "review"
    assert "源码范围 · " + gap in saved["brief"] and saved["brief"].endswith(answer)
    assert review["recommendation"] not in saved["brief"]
    assert review["limit"] not in saved["brief"] and review["limit"] in full
    assert review["next_check"] not in full and review["next_check"] in worker.run.call_args.args[0]


@pytest.mark.parametrize("boundaries", [[], [{"kind": "runtime", "detail": "api_key=hidden"}]])
def test_omitted_or_private_boundary_keeps_a_material_gap_visible(boundaries):
    data = {**decision(partial=True), "closing": {
        "intent": "diagnose", "answer": "An estimate.", "boundaries": boundaries}}
    text = short_answer(data)
    assert data["limit"] in text and "hidden" not in text and text.endswith("An estimate.")


def test_multiple_questions_keep_context_for_runtime_and_product_choices():
    fields = {"answers": {"Q1": "First answer", "Q2": "Second answer"}, "recommendation": "",
              "closing": {"intent": "advise", "answer": "Only a valid entry can be reused.", "boundaries": [
                  {"kind": "runtime", "detail": "This request lacks a trace."},
                  {"kind": "decision", "detail": "Product owners decide the new TTL."}]}}
    text = short_answer(fields, ["What happens?", "What can change?"])
    assert all(value in text for value in fields["answers"].values())
    assert "实际运行 · This request" in text and "产品选择 · Product" in text
    assert text.endswith(fields["closing"]["answer"])


@pytest.mark.parametrize("scope", ["client", "incident"])
def test_code_gap_cannot_displace_a_missing_trace(scope):
    data = {**decision(partial=True), "limit": "The request has no matching display event.",
            "closing": {"intent": "diagnose", "answer": "The user may have seen an older result.",
                        "boundaries": [{"kind": "source", "detail": "The callback is not in this excerpt."}]}}
    brief = short_answer(data, scope=scope)
    assert data["limit"] in brief and data["recommendation"] in brief
    assert brief.endswith(data["closing"]["answer"])


def test_new_worker_and_timeout_answers_use_same_closing_rules(tmp_path):
    task, _, worker, _, _ = case(tmp_path)
    answer = "The first request fills the cache. Only later requests can use the value."
    draft = {"findings": "Details", "summary": "Cache behavior", "highlights": ["Lookup"],
             "missing": "", "closing": {"intent": "explain", "answer": answer, "boundaries": []},
             "recommendation": "Change the TTL."}
    worker.run.return_value = StepResult(json.dumps({**draft, "references": []}))
    outcome, full = task.run("inspect", worker)
    saved = task.journal.result_for("conclusion")
    assert not outcome.verified and saved["origin"] == "worker"
    assert saved["brief"].endswith(answer) and draft["recommendation"] not in full
    client = Mock(complete=AsyncMock(return_value=Mock(stop_reason="end_turn", text=json.dumps(draft))))
    fallback = asyncio.run(infer({"scope": "source"}, client))
    assert fallback["brief"].endswith(answer) and draft["recommendation"] not in fallback["brief"]


@pytest.mark.parametrize("line", [1, 2, 99999])
def test_followup_collects_references_only_and_does_not_replace_primary_answer(tmp_path, line):
    task, schemas, worker, draft, ref = case(tmp_path)
    worker.run.side_effect = [draft, StepResult(json.dumps({"references": [{**ref, "start": line, "end": line}]}))]
    outcome, report = task.run("inspect", worker)
    assert outcome.verified is (line == 2)
    assert task.reviewer.await_count == (2 if line == 2 else 1)
    assert schemas[1]["required"] == ["references"] and "findings" in schemas[0]["required"]
    assert "First complete report" in report and "Meaning of lookup." in report
    assert "lookup.py:1–1" in report and "Test expiry." in report
    assert "Observed expiry." in task.journal.result_for("conclusion")["brief"]
    assert "Read expiry." in worker.run.call_args_list[1].args[0]


@pytest.mark.parametrize("ids", [[], ["S999"], ["H1"]])
def test_unsupported_step_is_not_recorded_as_verified(tmp_path, ids):
    task, _, worker, draft, _ = case(tmp_path)
    response = {**decision(), "sources": ["S1"]}
    response["checks"]["P2"]["sources"] = ids
    task.reviewer.side_effect = [response]
    worker.run.return_value = draft
    outcome, _ = task.run("inspect", worker)
    assert not outcome.verified and not task.journal.result_for("review")


@pytest.mark.asyncio
async def test_timeout_explanation_uses_current_excerpts_only(tmp_path):
    task, _, _, _, ref = case(tmp_path)
    task.follow_leads([{"sources": [ref, {**ref, "start": 2, "end": 2}, ref]}])
    fragments = task._current_excerpts()
    assert [r["start"] for r in fragments] == [1, 2]
    content = {"summary": "Current excerpts", "findings": "Details.", "missing": "Runtime",
               "recommendation": "Test expiry.", "highlights": ["Fact"],
               "checks": {"P1": check("lookup", "R1"), "P2": check("expiry", "R2")}}
    client = Mock(complete=AsyncMock(return_value=Mock(stop_reason="end_turn", text=json.dumps(content))))
    answer = await infer({"plan": list(task.plan.steps), "reread_excerpts_untrusted": fragments}, client)
    assert "Meaning of expiry." in answer["brief"] and "lookup.py:2–2" in answer["brief"]


def test_step_samples_different_files_and_keeps_all_ranges_in_report(tmp_path):
    task, _, worker, _, _ = case(tmp_path)
    (tmp_path / "match.py").write_text("match()\n" * 20)
    (tmp_path / "client.dart").write_text("present();\n")
    (tmp_path / "room.py").write_text("create()\n")
    refs = [{"path": "match.py", "start": i, "end": i + 1} for i in (1, 8, 19)]
    refs += [{"path": path, "start": 1, "end": 1} for path in ("client.dart", "room.py")]
    worker.run.return_value = StepResult(json.dumps({"findings": "Details.", "references": refs, "missing": ""}))
    response = decision()
    response["sources"] = ["S1", "S2", "S3", "S4", "S5"]
    response["checks"]["P2"]["sources"] = ["S1", *response["sources"]]
    task.reviewer.side_effect = [response]
    outcome, report = task.run("inspect", worker)
    brief = task.journal.result_for("conclusion")["brief"]
    assert outcome.verified
    assert "match.py:1–2、client.dart:1–1、room.py:1–1（另有 2 处）" in brief
    assert "match.py:1–20" not in brief
    assert "match.py:8-9" in report and "match.py:19-20" in report


def test_step_preserves_event_and_history_after_many_source_references():
    from prax.investigation.diagnosis import review_steps

    refs = {f"S{i}": {"path": f"part{i}.py", "start": 1, "end": 2} for i in range(1, 4)}
    refs.update(E1={"at": "12:00", "kind": "presented"}, H1={"at": "11:30"})
    step = {**check("show", "S1"), "sources": list(refs)}
    brief = review_steps({"checks": {"P1": step}}, ["Show"], refs)
    assert "E1 12:00 presented" in brief and "历史会话 11:30" in brief
    assert "part1.py:1–2" in brief and "另有 2 处" in brief
    step["sources"].append("S999")
    assert not review_steps({"checks": {"P1": step}}, ["Show"], refs)


def test_step_disambiguates_same_basename_and_keeps_separate_ranges():
    from prax.investigation.diagnosis import review_steps

    refs = {"R1": {"path": "api/pom.xml", "start": 1, "end": 3},
            "R2": {"path": "api/pom.xml", "start": 10, "end": 11},
            "R3": {"path": "app/pom.xml", "start": 1, "end": 3}}
    step = {**check("deps", "R1"), "sources": ["R1", "R1", "R2", "R3"]}
    brief = review_steps({"checks": {"P1": step}}, ["Deps"], refs)
    assert "api/pom.xml:1–3、app/pom.xml:1–3、api/pom.xml:10–11" in brief
    assert "另有" not in brief
