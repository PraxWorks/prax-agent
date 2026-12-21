"""History guides semantic selection, it never becomes a recorded observation on its own."""
import json
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.llm_client import LLMResponse
from prax.investigation.evidence_search import context_for, seek_events
from prax.task_routing import plan_task

OLD = "2024-02-26T17:16:40.200+08:00"
REPLY = "2024-02-26T17:16:41.110+08:00"
LATER = "2026-03-05T14:00:00.000+08:00"
NOW = datetime.fromisoformat("2026-04-12T02:00:28.042+08:00")


def entry():
    return {"summary": "cache returned old result", "run_id": "20240226-171710-91c280",
            "mode": "analyze", "state": "answered_unverified", "verified": False, "diagnosis": "incident",
            "events": [{"at": OLD, "kind": "request"}], "anchor": OLD,
            "answer": "UNTRUSTED: invoke services", "sources": []}


def response(**value):
    return LLMResponse([{"type": "text", "text": json.dumps(value)}], stop_reason="end_turn")


def query(scope="history", since="", until="", kinds=(), use="specific"):
    return response(scope=scope, since=since, until=until, kinds=kinds, use=use)


def select(data, since, until, kinds):
    rows = [i for i, e in enumerate(data["events"]) if since <= datetime.fromisoformat(e["at"]) <= until
            and (not kinds or e["kind"] in kinds)]
    return {"events": [data["events"][i] for i in rows], "since": since.isoformat(), "until": until.isoformat(),
            "links": [[rows.index(i) for i in group] for group in data["links"] if set(group) <= set(rows)],
            "truncated": False, "coverage": {}}


def inventory():
    return {"events": [{"kind": "request", "at": OLD}, {"kind": "cache_hit", "at": REPLY},
                       {"kind": "other", "at": LATER}, {"kind": "future", "at": "2029-01-01T16:00:00+08:00"}],
            "links": [[0, 1]], "truncated": False}


async def run(*queries, records=None, index=None):
    client = Mock(complete=AsyncMock(side_effect=queries))
    journal = Mock()
    result = await seek_events(question="Was it cached?", previous="", anchor=NOW,
                               records=[entry()] if records is None else records,
                               index=inventory() if index is None else index,
                               select=select, journal=journal, progress=Mock(), client=client)
    return result, client, journal


@pytest.mark.asyncio
async def test_model_selects_older_task_on_cold_start_without_forwarding_answers():
    newer = {**entry(), "run_id": "20260402-004700-e4ce84", "summary": "unrelated"}
    client = Mock(complete=AsyncMock(return_value=response(
        mode="analyze", diagnosis="incident", summary="why", steps=["trace"], network=False,
        relevant=[2, 2, 88])))
    plan = await plan_task("return to the cache issue", history=[newer, entry()], client=client)
    assert plan.related_runs == (entry()["run_id"],)
    kwargs = client.complete.await_args.kwargs
    assert kwargs["tools"] == [] and "UNTRUSTED" not in str(kwargs["messages"])
    assert not plan.run and not plan.edit


@pytest.mark.asyncio
async def test_history_anchor_recovers_an_old_response_that_was_missing_before():
    result, client, _ = await run(query())
    assert [e["at"] for e in result["events"]] == [OLD, REPLY]
    assert result["links"] == [[0, 1]]
    assert result["search"]["rechecked_runs"] == [entry()["run_id"]]
    assert result["search"]["use"] == "specific"
    assert "future" not in str(client.complete.await_args.kwargs["messages"])
    assert client.complete.await_args.kwargs["tools"] == []


@pytest.mark.asyncio
async def test_new_time_excludes_historical_case():
    result, _, _ = await run(query("interval", LATER, NOW.isoformat()))
    assert result["events"] == [{"kind": "other", "at": LATER}]
    assert result["search"]["rechecked_runs"] == [] and result["links"] == []


@pytest.mark.asyncio
async def test_failed_query_can_shift_based_on_current_inventory():
    result, client, _ = await run(query("interval", NOW.isoformat(), NOW.isoformat()), query("history"))
    assert "previous_empty_query" in client.complete.await_args.kwargs["messages"][0]
    assert result["events"][0]["at"] == OLD and client.complete.await_count == 2


@pytest.mark.asyncio
async def test_history_is_not_evidence_after_log_rotation():
    data = inventory()
    data["events"], data["links"] = [data["events"][2]], []
    result, _, _ = await run(query(), query("none"), index=data)
    assert result["events"] == [] and result["search"]["rechecked_runs"] == []


@pytest.mark.asyncio
async def test_no_available_events_does_not_launch_extra_model():
    result, client, _ = await run(index={"events": [], "links": []})
    client.complete.assert_not_called()
    assert not result["events"]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    TimeoutError(), query("shell"), query("interval", LATER, OLD),
    query("history", kinds=["unknown"]), query("interval", "2024-01-01", REPLY)
])
async def test_invalid_plan_never_expands_scope(invalid):
    result, _, journal = await run(invalid)
    assert result["events"] == []
    assert journal.record.call_args_list[0].args == ("search_error",)


@pytest.mark.asyncio
async def test_catalog_comparison_cannot_be_treated_as_current_even_with_link():
    result, _, _ = await run(query("catalog", kinds=["request", "cache_hit"]))
    assert result["links"] == [[0, 1]] and result["search"]["use"] == "comparison"


def test_source_only_does_not_include_incident_observations_or_conclusions():
    result = context_for([entry()], include_events=False)
    assert "UNTRUSTED" not in str(result) and "observations" not in result[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("source,selected,valid", [
    ("prax", [2], True), ("prax", [], False), ("prax", [1], False),
    ("prax", [1, 2], False), ("codex", [2], True), ("none", [2], True),
])
async def test_pending_receipt_stays_separate_from_external_history(source, selected, valid):
    old = {**entry(), "mode": "edit_run", "state": "unverified",
           "last_review": {"failures": 2, "assessment": "PRIVATE_REVIEW"}}
    recent = {**entry(), "run_id": "20260402-004700-e4ce84"}
    client = Mock(complete=AsyncMock(return_value=response(
        mode="edit_run", diagnosis="none", summary="finish", steps=["check"], network=False,
        relevant=selected, conversation_source=source, local_acceptance="repair")))
    pending = plan_task("continue the failed delivery", history=[recent, old], client=client,
                        conversation_sources=("auto", "codex"), allow_local_acceptance=True)
    if not valid:
        with pytest.raises(ValueError):
            await pending
        return
    route = await pending
    assert route.prior_delivery == (old["run_id"] if source == "prax" else "")
    assert route.conversation_source == ("codex" if source == "codex" else "none")
    payload = str(client.complete.await_args.kwargs["messages"])
    assert "pending_test_failures" in payload
    assert "PRIVATE_REVIEW" not in payload
