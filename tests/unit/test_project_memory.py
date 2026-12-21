import json
import os
from datetime import datetime

import pytest

from prax.investigation.project_memory import load_history

_ID = "20261218-093001-abc123"
_OLD = "20261217-080001-123abc"
_AT = "2026-12-11T10:30:02.123000+08:00"
_SOURCE = {"path": "src/Match.java", "start": 1, "end": 9}
_ROUTE = {"step": "route", "output": {"mode": "analyze", "summary": "匹配", "diagnosis": "incident"}}


def _write(home, *rows, name=_ID):
    path = home / ".prax" / "runs" / name / "journal.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _row(step, **data):
    return {"step": step, "output": data}


def test_long_analysis_preserves_the_visible_conclusion_and_its_boundary(tmp_path):
    closing = "Only the request was observed. The screen result remains unknown."
    brief = "Source analysis. " + "a" * 7500 + closing
    _write(tmp_path, _ROUTE, _row("conclusion", text=brief + " Older draft.", brief=brief))
    item, = load_history(tmp_path)
    assert len(item["answer"]) <= 900 and item["answer"].startswith("Source analysis.")
    assert item["answer"].endswith(closing)


def test_history_snapshot(tmp_path):
    event = {"at": _AT, "kind": "new_hit"}
    path = _write(tmp_path, _ROUTE, _row("question", request="hidden", anchor=_AT, context="hidden"),
                  _row("observations", events=[dict(event, uid="hidden"), event, None]),
                  _row("step", text="hidden"), _row("observations", events=[event]),
                  dict(_row("review", sources=["S1"]), sources={"S1": dict(_SOURCE, lines=["hidden"])}),
                  _row("conclusion", text="已核实", verified=True, stop_reason="verified"))
    original = path.read_bytes()
    expected = [{"run_id": _ID, "mode": "analyze", "summary": "匹配", "diagnosis": "incident",
                 "anchor": _AT, "state": "verified", "verified": True, "answer": "已核实",
                 "events": [event], "sources": [_SOURCE]}]
    assert load_history(tmp_path) == expected
    assert path.read_bytes() == original


def test_legacy_order_partial_writes_and_reload(tmp_path):
    assert load_history(tmp_path) == [] and not (tmp_path / ".prax").exists()
    _write(tmp_path, _row("route", mode="analyze", summary="早期"), _row("step", text="旧分析"),
           _row("outcome", verified=False, stop_reason="completed_no_verify"), name=_OLD)
    old, = load_history(tmp_path)
    assert old["answer"] == "旧分析" and old["state"] == "completed_no_verify"
    assert old["anchor"] == datetime(2026, 12, 17, 8, 0, 1).astimezone().isoformat()
    step = json.dumps({"findings": "可能", "missing": "客户端", "references": [_SOURCE, _SOURCE]})
    path = _write(tmp_path, _ROUTE, _row("question", anchor="bad"), _row("step", text=step))
    with path.open("ab") as fh:
        fh.write(b'\xff\n{"step":"conclusion","output":{"verified":true')
    _write(tmp_path, _ROUTE, name="20261332-123456-aaaabc")
    _write(tmp_path, _ROUTE, name="other-project")
    new, previous = load_history(tmp_path)
    assert previous == old and new["run_id"] == _ID
    assert new["answer"] == "可能\n尚未核实 · 客户端" and new["sources"] == [_SOURCE]
    assert new["state"] == "interrupted" and not new["verified"]
    assert load_history(tmp_path, limit=1) == [new]
    assert load_history(tmp_path, limit=1, exclude=_ID) == [old]
    assert load_history(tmp_path, limit=0) == []


@pytest.mark.parametrize("mode", ["run", "edit", "edit_run", "clarify"])
def test_non_analysis_never_forwards_execution(tmp_path, mode):
    _write(tmp_path, _row("route", mode=mode, summary="任务"), _row("step", text="hidden"),
           _row("review", sources=[_SOURCE]), _row("observations", events=[{"at": _AT, "kind": "new_hit"}]),
           _row("outcome", verified=True, stop_reason="verified", output="hidden"),
           _row("conclusion", text="hidden", verified=True))
    item, = load_history(tmp_path)
    assert not item["answer"] and not item["sources"] and not item["events"] and not item["verified"]
    assert item["summary"] == "任务" and "hidden" not in json.dumps(item)


@pytest.mark.parametrize("secret", ["token=hidden", "Bearer hidden", "uid:hidden", "templateId=hidden",
                                    "Cookie: hidden", "/Users/hidden/file", "密码：hidden"])
def test_sensitive_and_malformed(tmp_path, secret):
    _write(tmp_path, None, [], {"step": "route", "output": "hidden"},
           _row("route", mode="analyze", summary=secret, diagnosis="hidden"),
           _row("step", text='{"findings": "hidden"'), _row("step", text=secret),
           _row("conclusion", text=secret, verified="true", stop_reason="hidden"))
    item, = load_history(tmp_path)
    assert not item["verified"] and "hidden" not in json.dumps(item)


def test_bounded_output(tmp_path):
    refs = [dict(_SOURCE, path=path) for path in ("../a.java", "/a.java", ".ai-local/a.java", "a.log")]
    refs += [dict(_SOURCE, start=True), dict(_SOURCE, end=80)]
    refs += [dict(_SOURCE, path=f"A{i}.java") for i in range(20)]
    events = [{"at": f"2026-01-01T10:20:{i:02}", "kind": "match_request"} for i in range(45)]
    _write(tmp_path, _ROUTE, _row("step", findings="a" * 2000, references=refs),
           _row("observations", events=[{"at": _AT, "kind": "hidden:123"}, *events]))
    item, = load_history(tmp_path)
    assert len(item["answer"]) == 900 and len(item["events"]) == 32
    assert item["sources"] == refs[6:18]


@pytest.mark.parametrize("part", [".", ".prax", ".prax/runs", ".prax/runs/" + _ID,
                                  ".prax/runs/" + _ID + "/journal.jsonl"])
def test_links(tmp_path, part):
    home = tmp_path / "home"
    _write(home, _ROUTE)
    link = home / part
    link.rename(tmp_path / "elsewhere")
    link.symlink_to(tmp_path / "elsewhere")
    assert load_history(home) == []


def test_oversize_hardlink_and_fifo(tmp_path):
    path = _write(tmp_path, _ROUTE)
    with path.open("ab") as file:
        file.truncate(3 << 20)
    assert load_history(tmp_path) == []
    path = _write(tmp_path, _ROUTE)
    (tmp_path / "copy").hardlink_to(path)
    assert load_history(tmp_path) == []
    path.unlink()
    os.mkfifo(path)
    assert load_history(tmp_path) == []


def test_filtered_conclusion_does_not_promote_unreviewed_step(tmp_path):
    _write(tmp_path, _ROUTE, _row("step", text="先前猜测"),
           _row("conclusion", verified=True, text="token：hidden"))
    item, = load_history(tmp_path)
    assert not item["answer"]


def test_acceptance_overrides_status(tmp_path):
    _write(tmp_path, _row("route", mode="run", summary="联调"),
           _row("outcome", stop_reason="completed_no_verify", verified=False),
           _row("acceptance", status="workspace_changed", verified=False))
    item, = load_history(tmp_path)
    assert item["state"] == "workspace_changed" and not item["verified"]


def test_explicit_old_id_ignores_catalog_limit_and_keeps_late_links(tmp_path):
    items = [{"at":f"2026-01-01T10:00:{i:02}+08:00", "kind":"cold"} for i in range(54)]
    _write(tmp_path, _ROUTE, _row("observations", events=items, links=[[48,49]]), name=_OLD)
    _write(tmp_path, _ROUTE)
    assert load_history(tmp_path, limit=1)[0]["run_id"] == _ID
    item, = load_history(tmp_path, limit=1, only=_OLD)
    assert items[48] in item["events"] and items[49] in item["events"]
    assert load_history(tmp_path, only="../../other") == []


@pytest.mark.parametrize("status,outcome,closing,expected", [
    ("PASS", "verified", True, True),
    ("workspace_changed", "verified", True, False),
    ("PASS", "review_required", True, False),
    ("PASS", "verified", False, False),
])
def test_delivery_receipt_survives_only_consistent_outcome_and_conclusion(
        tmp_path, status, outcome, closing, expected):
    _write(tmp_path, _row("route", mode="edit_run", summary="修复"),
           _row("acceptance", verified=True, status=status),
           _row("outcome", verified=True, stop_reason=outcome),
           _row("conclusion", verified=closing, origin="acceptance", text="private worker text"))
    memory, = load_history(tmp_path)
    assert memory["verified"] is expected
    assert not memory["answer"]


def test_read_only_failure_receipt_uses_matching_attempt_without_test_bodies():
    from prax.investigation.project_memory import _failed_review
    attempt = dict(attempt=2, candidate="7" * 64)
    plan = dict(**attempt, assessment="the boundary is wrong", source="PRIVATE_CODE")
    checks = dict(**attempt, cases=[["test_boundary", "failure"], ["test_regular", "pass"]], failure=1)
    decision = dict(attempt=2, verified=False, targets=[{"quote": "include both endpoints"}])
    receipt = _failed_review(plan, checks, decision)
    assert receipt == {"assessment": "the boundary is wrong", "goals": ["include both endpoints"],
                       "failures": 1, "failed_tests": ["test_boundary"]}
    assert _failed_review(plan, {**checks, "attempt": 1}, decision) is None
    assert _failed_review(plan, {**checks, "candidate": "3"*64}, decision) is None
    assert _failed_review(plan, checks, {**decision, "verified": True}) is None
    assert _failed_review(plan, {**checks, "failure": 2}, decision) is None
    assert _failed_review({**plan, "assessment": "password=example"}, checks, decision)["assessment"] == ""
