"""A supporting example must not displace answers to the other questions."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from jsonschema import Draft202012Validator

from prax.core.codex_cli_executor import CollectionTimeout
from prax.core.orchestrator_loop import StepResult
from prax.core.run_journal import RunJournal
from prax.investigation.diagnosis import (
    FINDINGS,
    Diagnosis,
    _read_source,
    answer_schema,
    infer,
    short_answer,
)
from prax.task_routing import TaskRoute, plan_task

TITLES = ("How are imports organized?", "How do I add a format?", "Can I deploy directly?")
ANSWERS = {"Q1": "Registry and readers are separate.", "Q2": "Register the reader and test empty input.",
           "Q3": "No. Compare counts on staging before rollout."}
PLAN = TaskRoute("analyze", "Explain imports", ("Inspect code", "Check wiring"),
                 diagnosis="source", questions=TITLES)
BRIEF = {"answers": ANSWERS, "recommendation": "Start with a fixture."}


def model(data):
    return Mock(complete=AsyncMock(return_value=Mock(stop_reason="end_turn", text=json.dumps(data))))


@pytest.mark.asyncio
async def test_model_extracts_public_questions_separately_from_its_plan():
    client = model({"mode": "analyze", "summary": PLAN.summary, "network": False, "diagnosis": "source",
                    "steps": PLAN.steps, "questions": TITLES})
    route = await plan_task("Explain imports, adding readers & rollout", include_questions=True, client=client)
    assert route.questions == TITLES and route.steps == PLAN.steps
    assert client.complete.await_args.kwargs["tools"] == []


@pytest.mark.parametrize("invalid", [None, "", "  ", "api_key=private"])
def test_missing_or_hidden_answer_is_not_a_complete_delivery(invalid):
    data = {**BRIEF, "answers": {**ANSWERS, "Q3": invalid}}
    assert not short_answer(data, TITLES)


def test_required_slots_are_per_question_and_not_per_plan_step():
    schema = answer_schema(FINDINGS, TITLES)
    data = {**BRIEF, "references": [], "findings": "details", "missing": ""}
    assert Draft202012Validator(schema).is_valid(data)
    data["answers"] = {"Q1": "registry", "Q2": "add reader"}
    assert not Draft202012Validator(schema).is_valid(data)


def setup_case(tmp_path, reviewer, fallback):
    (tmp_path / "reader.py").write_text("load_records()\n")
    (tmp_path / "registry.py").write_text("register(Reader)\n")
    diag = Diagnosis(root=tmp_path, journal=RunJournal(str(tmp_path), "check"), plan=PLAN,
                     question="Explain imports, adding a reader and rollout", progress=Mock(),
                     reviewer=reviewer, fallback=fallback)
    worker = Mock()
    worker.run.return_value = StepResult(json.dumps({
        "references": [{"path": "reader.py", "start": 1, "end": 1}],
        "findings": "Reader notes", "missing": "", **BRIEF,
    }))
    return diag, worker


def test_timeout_retains_the_plan_and_unmodified_sources_and_displays_every_answer(tmp_path):
    client = model({**BRIEF, "findings": "Reader example", "missing": "No environment."})
    task, worker = setup_case(tmp_path, AsyncMock(), lambda payload: infer(payload, client))
    task.follow_leads([{"sources": [{"path": f, "start": 1, "end": 1}
                                    for f in ("reader.py", "registry.py")]}])
    task._checkpoint = (task._leads[0],)
    worker.run.side_effect = CollectionTimeout("")
    outcome, text = task.run("inspect", worker)
    payload = client.complete.await_args.kwargs["messages"][0]
    assert payload["plan"] == list(PLAN.steps) and tuple(payload["questions"].values()) == TITLES
    assert [s["path"] for s in payload["reread_excerpts_untrusted"]] == ["reader.py", "registry.py"]
    reply = task.journal.result_for("conclusion")
    assert not outcome.verified and reply["origin"] == "inference"
    assert all(s in reply["brief"] for s in (*TITLES, *ANSWERS.values(), "No environment."))
    assert reply["brief"] in text and worker.run.call_count == 1
    task.reviewer.assert_not_awaited()


@pytest.mark.parametrize("verdict", ["supported", "partial", "omitted"])
def test_review_must_cover_each_heading_even_when_all_plan_steps_were_checked(tmp_path, verdict):
    decision = {**BRIEF, "verdict": "partial" if verdict == "partial" else "supported",
                "addressed": [1, 2], "sources": ["S1"], "conclusion": "Review notes",
                "next_check": "", "next_scope": "none", "limit": "No production metrics."}
    if verdict == "omitted":
        decision["answers"] = {"Q1": "Only one answer."}
    reviewer = AsyncMock(return_value=decision)
    task, worker = setup_case(tmp_path, reviewer, AsyncMock())
    result, text = task.run("inspect", worker)
    reply = task.journal.result_for("conclusion")
    assert result.verified is (verdict == "supported")
    assert tuple(reviewer.await_args.args[0]["questions"].values()) == TITLES
    assert all(s in reply["brief"] for s in ANSWERS.values())
    assert "Only one answer." not in text and worker.run.call_count == 1
    assert reply["origin"] == ("worker" if verdict == "omitted" else "review")


@pytest.mark.parametrize("bad", ["   ", "secret: example"])
def test_interrupted_hidden_answer_cannot_be_certified(tmp_path, bad):
    client = model({**BRIEF, "findings": "Best effort notes", "missing": "Transport stopped"})
    task, worker = setup_case(tmp_path, AsyncMock(), lambda payload: infer(payload, client))
    draft = json.loads(worker.run.return_value.text)
    draft["answers"]["Q3"] = bad
    worker.run.side_effect = CollectionTimeout(json.dumps(draft))
    result, text = task.run("inspect", worker)
    task.reviewer.assert_not_awaited()
    assert result.stop_reason == "answered_unverified" and not result.verified
    assert task.journal.result_for("conclusion")["origin"] == "inference"
    assert ANSWERS["Q3"] in text and "secret: example" not in text


def test_pom_support_is_limited_to_literal_module_lists(tmp_path):
    source = tmp_path / "pom.xml"
    source.write_text("<modules>\n<module>chat-app</module>\n</modules>\n<settings>private</settings>\n")
    ref = {"path": "pom.xml", "start": 1, "end": 3}
    assert _read_source(tmp_path, ref)["lines"][1] == "<module>chat-app</module>"
    with pytest.raises(ValueError):
        _read_source(tmp_path, {**ref, "end": 4})
    source.write_text("<module>${env.VALUE}</module>")
    with pytest.raises(ValueError):
        _read_source(tmp_path, {**ref, "end": 1})
