"""Synthetic Claude Code records. No home directory or model access."""

import json

import pytest

from prax.investigation.claude_history import _conversation
from prax.investigation.conversation_handoff import _messages


def row(role, content, **flags):
    return {"type": role, "message": {"role": role, "content": content}, "cwd": "/repo",
            "sessionId": "key", "timestamp": 1730000000, **flags}


def read(*rows):
    return _conversation(b"\n".join(json.dumps(r).encode() for r in rows), "/repo", "key")


QUESTION = row("user", "real question")
REPLY = row("assistant", "public reply")
BOUNDARIES = [
    row("user", "PRIVATE", isMeta=True),
    row("user", "PRIVATE", isCompactSummary=True),
    {"type": "system", "subtype": "compact_boundary"},
    row("user", "<command-name>/stats</command-name>"),
    row("user", "/help PRIVATE"),
    row("user", [{"type": "image", "data": "PRIVATE"}]),
]


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_synthetic_turn_cannot_replace_completed_reply(boundary):
    turns, busy = read(QUESTION, REPLY, boundary, row("assistant", "PRIVATE"))
    assert not busy and len(turns) == 1
    assert _messages(turns[0]) == ("real question", "public reply")
    assert "PRIVATE" not in str(turns)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_synthetic_reply_cannot_complete_unanswered_user(boundary):
    records = (QUESTION, boundary, row("assistant", "PRIVATE"))
    [pending], busy = read(*records)
    assert busy and pending["status"] == "inProgress"
    assert _messages(pending) == ("real question", "")
    (prior, last), busy = read(*records, row("user", "new question"), REPLY)
    assert not busy and prior["status"] == "interrupted"
    assert _messages(last) == ("new question", "public reply")
    assert "PRIVATE" not in str([prior, last])


@pytest.mark.parametrize("result", [
    row("user", [{"type": "tool_result", "content": "PRIVATE"}], isMeta=True),
    row("user", [{"type": "text", "text": "PRIVATE"}, {"type": "tool_result", "content": "PRIVATE"}]),
    row("user", "PRIVATE", toolUseResult={"text": "PRIVATE"}),
])
def test_tool_traffic_keeps_pairing_and_removes_provisional_reply(result):
    invoking = row("assistant", [{"type": "text", "text": "PRIVATE"}, {"type": "tool_use"}])
    for suffix in ((invoking,), (result,), (invoking, result)):
        [pending], busy = read(QUESTION, row("assistant", "provisional"), *suffix)
        assert busy and _messages(pending) == ("real question", "")
    [final], busy = read(QUESTION, invoking, result, REPLY)
    assert not busy and _messages(final) == ("real question", "public reply")
    assert "PRIVATE" not in str(final)


def test_sidechain_commands_and_compaction_never_break_main_turn():
    sidechain = [dict(event, isSidechain=True, cwd="/other") for event in
                 [*BOUNDARIES, row("assistant", "PRIVATE")]]
    [final], busy = read(QUESTION, *sidechain, REPLY, *sidechain)
    assert not busy and _messages(final) == ("real question", "public reply")


@pytest.mark.parametrize(("stop", "status"), [(None, "inProgress"), ("tool_use", "inProgress"),
                                               ("max_tokens", "interrupted"), ("end_turn", "completed")])
def test_partial_response_status(stop, status):
    reply = row("assistant", "partial")
    reply["message"]["stop_reason"] = stop
    [last], busy = read(QUESTION, reply)
    assert last["status"] == status and busy == (status == "inProgress")
    if busy:
        assert _messages(last) == ("real question", "")


def test_api_error_is_never_forwarded_as_a_public_answer():
    [last], _ = read(QUESTION, row("assistant", "PRIVATE", isApiErrorMessage=True))
    assert last["status"] == "failed" and "PRIVATE" not in str(last)
