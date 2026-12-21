"""Weekly drafts use a controlled clock and no live providers or scheduling service."""

import asyncio
import json
import os
import shutil
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256

import pytest

from prax.core.llm_client import ModelConfig
from prax.delivery import brief
from prax.delivery.schedule import Request, grant, main, propose, revoke, run_due, show
from prax.delivery.worker import Access

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Local plan uses POSIX file locks")
FIRST = datetime(2027, 1, 1, 1, 0, tzinfo=timezone.utc)
SECOND = FIRST + timedelta(weeks=1)
BEFORE = FIRST - timedelta(minutes=1)
ACCESS = Access(None, ModelConfig("local", "sample", "http://example.invalid", "", "openai"))


@pytest.fixture
def inputs(tmp_path):
    template = tmp_path / "previous.md"
    report = tmp_path / "report.md"
    template.write_text("# 周会\n## 风险\n", encoding="utf-8")
    report.write_text("仍需复测", encoding="utf-8")
    return Request(template, (report,), tmp_path / "draft.md", "整理本周风险，先不发")


@pytest.fixture
def plan(tmp_path, inputs):
    folder = tmp_path / "plan"
    propose(folder, inputs, start="2027-01-01T09:00", until="2027-01-22T09:00", zone="Asia/Shanghai")
    return folder


async def draft(template, reports, output, *, goal, access, expected):
    assert expected == brief.source_hashes(template, reports)
    assert goal
    output.write_bytes(b"approved local draft")
    return {"status": "draft", "sent": False, "sha256": sha256(output.read_bytes()).hexdigest(),
            "model": access.label}


def run(folder, inputs, now=FIRST, callback=draft, access=ACCESS):
    return asyncio.run(run_due(folder, inputs, access, now=now, draft=callback))["status"]


def test_propose_without_reading_sources_or_authorizing_a_provider(tmp_path, inputs):
    folder = tmp_path / "todo"
    inputs.template.unlink()
    assert propose(folder, inputs, start="2027-01-01T09:00", until="2027-01-22T09:00",
                   zone="Asia/Shanghai")["status"] == "todo"
    assert run(folder, inputs) == run(folder, inputs, SECOND) == "todo"
    assert show(folder, now=SECOND)["approval"] is None
    assert not inputs.output.exists()


@pytest.mark.parametrize("mode, expected", [("once", "consumed"), ("every", "draft")])
def test_two_weeks_and_duplicate_calls(plan, inputs, mode, expected):
    grant(plan, inputs, ACCESS, mode, now=BEFORE)
    assert run(plan, inputs, BEFORE) == "not_due"
    assert run(plan, inputs) == "draft"
    assert run(plan, inputs) in ("consumed", "already_run")
    assert run(plan, inputs, SECOND) == expected
    receipts = [e for e in show(plan, now=SECOND)["history"] if e["event"] == "draft"]
    assert [r["slot"] for r in receipts] == ([0, 1] if mode == "every" else [0])
    assert receipts[0]["due"] == "2027-01-01T09:00+08:00"
    assert not any(r["sent"] for r in receipts)


def test_missed_once_expires_and_recurrent_run_skips_missed_occurrences(plan, inputs):
    grant(plan, inputs, ACCESS, "once", now=BEFORE)
    assert run(plan, inputs, SECOND) == "expired"
    grant(plan, inputs, ACCESS, "every", now=SECOND)
    assert run(plan, inputs, SECOND) == "draft"
    assert run(plan, inputs, FIRST) == "not_due"
    end = FIRST + timedelta(weeks=3)
    assert run(plan, inputs, end) == "expired"
    with pytest.raises(ValueError):
        grant(plan, inputs, ACCESS, "every", now=end)
    assert show(plan, now=end)["last"] == 1


@pytest.mark.parametrize("change", ["content", "template", "goal", "report", "output", "endpoint", "model"])
def test_scope_changes_invalidate_prior_approval_even_if_reverted(plan, inputs, change):
    original = grant(plan, inputs, ACCESS, "every", now=BEFORE)
    assert run(plan, inputs) == "draft"
    request, access = inputs, ACCESS
    if change == "content":
        inputs.reports[0].write_text("已解决", encoding="utf-8")
    elif change == "template":
        inputs.template.write_text("# 更新\n## 风险\n", encoding="utf-8")
    elif change == "goal":
        request = replace(inputs, goal="another goal")
    elif change == "report":
        request = replace(inputs, reports=(plan / "other.md",))
    elif change == "output":
        request = replace(inputs, output=plan / "other.md")
    elif change == "endpoint":
        access = Access(None, replace(ACCESS.config, base_url="https://other.invalid"))
    else:
        access = Access(None, replace(ACCESS.config, model="other"))
    assert run(plan, request, SECOND, access=access) == "review_required"
    assert run(plan, inputs, SECOND) == "review_required"
    assert grant(plan, inputs, ACCESS, "once", now=SECOND)["id"] == original["id"]
    assert run(plan, inputs, SECOND) == "draft"
    assert len(show(plan, now=SECOND)["history"]) == 5
    state = (plan / "plan.json").read_text()
    assert "仍需复测" not in state and "已解决" not in state and "approved local draft" not in state


def test_pending_dispatch_suppresses_duplicate_and_revoke_during_draft(plan, inputs):
    grant(plan, inputs, ACCESS, "every", now=BEFORE)

    async def interrupted(*args, **kwargs):
        assert (await run_due(plan, inputs, ACCESS, now=FIRST, draft=draft))["status"] == "awaiting_receipt"
        revoke(plan)
        return await draft(*args, **kwargs)

    assert run(plan, inputs, callback=interrupted) == "draft"
    assert run(plan, inputs, SECOND) == "revoked"
    assert revoke(plan)["status"] == "revoked"


@pytest.mark.parametrize("failure", ["lost", "forged", "changed"])
def test_unknown_receipt_cannot_be_retried_or_overridden(plan, inputs, failure, monkeypatch):
    grant(plan, inputs, ACCESS, "every", now=BEFORE)
    monkeypatch.setattr(brief, "_prepare", lambda *args: pytest.fail("Model must not receive new data"))

    async def disrupted(*args, **kwargs):
        if failure == "changed":
            inputs.reports[0].write_text("a late report")
            return await brief.generate_brief(*args, **kwargs)
        result = await draft(*args, **kwargs)
        if failure == "lost":
            raise OSError("interrupted")
        return {**result, "sha256": "0" * 64}

    with pytest.raises((ValueError, OSError)):
        run(plan, inputs, callback=disrupted)
    assert run(plan, inputs, SECOND) == "awaiting_receipt"
    with pytest.raises(ValueError):
        grant(plan, inputs, ACCESS, "every", now=SECOND)


def test_plan_is_local_and_detects_changed_records(plan, inputs):
    grant(plan, inputs, ACCESS, "once", now=BEFORE)
    copied = shutil.copytree(plan, plan.parent / "other")
    with pytest.raises(ValueError):
        run(copied, inputs)
    file = plan / "plan.json"
    file.write_text(file.read_text().replace("once", "every"))
    with pytest.raises(ValueError):
        run(plan, inputs)


def test_dst_keeps_local_hour_and_invalid_trigger_is_rejected(tmp_path, inputs):
    folder = tmp_path / "dst"
    for start in ("2027-03-14T02:30", "2027-03-14", "2027-03-07T09:00+00:00", "2027-04-03T10:00"):
        with pytest.raises(ValueError):
            propose(folder, inputs, start=start, until="2027-04-01T09:00", zone="America/New_York")
    propose(folder, inputs, start="2027-03-07T09:00", until="2027-04-01T09:00", zone="America/New_York")
    grant(folder, inputs, ACCESS, "every", now=FIRST)
    assert run(folder, inputs, datetime(2027, 3, 7, 14, tzinfo=timezone.utc)) == "draft"
    assert run(folder, inputs, datetime(2027, 3, 14, 13, tzinfo=timezone.utc)) == "draft"


def test_cli_manually_dispatches_real_brief_with_no_network(tmp_path, inputs, monkeypatch, capsys):
    calls = []

    async def prepare(access, goal, inventory, refs, latest):
        calls.append(access.label)
        return "# 周会\n## 风险\n本地草稿\n", {"risk": 1, "gap": 0}, {}

    monkeypatch.setattr(brief, "_prepare", prepare)
    now = datetime.now(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
    folder = str(tmp_path / "cli")
    files = ["--template", str(inputs.template), "--report", str(inputs.reports[0]),
             "--output", str(inputs.output)]
    model = ["--codex", "--codex-model", "sample"]
    assert main(["propose", folder, "--start", now.isoformat(timespec="minutes"),
                 "--until", (now + timedelta(weeks=3)).isoformat(timespec="minutes"),
                 "--timezone", "UTC", *files]) == 0
    assert main(["run", folder, *files, *model]) == 2
    assert main(["grant", folder, "--mode", "every", *files, *model]) == 0
    assert not calls
    assert main(["run", folder, *files, *model]) == 0
    assert main(["run", folder, *files, *model]) == 2
    assert len(calls) == 1 and "本地草稿" in inputs.output.read_text(encoding="utf-8")
    assert main(["revoke", folder]) == 0
    capsys.readouterr()
    assert main(["show", folder]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "revoked"
