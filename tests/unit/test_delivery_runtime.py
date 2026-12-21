"""Exercise the real agent loop, without any network or user's repository."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys

import pytest

from prax.core.llm_client import LLMResponse, ModelConfig
from prax.delivery import runtime
from prax.delivery.accept import cancel, status, verify
from prax.delivery.checks import Case, CheckRun
from prax.delivery.cli import main
from prax.delivery.journal import Journal, digest, locked, read, write
from prax.delivery.suites import Suites
from prax.delivery.worker import Access

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Needs POSIX locking")
native = pytest.mark.skipif(sys.platform != "darwin", reason="Check runner requires macOS")


class Replies:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.inputs = []

    async def complete(self, **kwargs):
        self.inputs.append(json.dumps(kwargs["messages"]))
        if not self.replies:
            pytest.fail("Unexpected model request")
        value = self.replies.pop(0)
        if isinstance(value, BaseException):
            raise value
        if isinstance(value, list):
            return LLMResponse(value, "tool_use", {"input_tokens": 4})
        return LLMResponse([{"type": "text", "text": json.dumps(value)}], "end_turn", {"output_tokens": 2})


def access(*replies, name="test"):
    return Access(Replies(*replies), ModelConfig("local", name, "local", "", "openai"))


def opening():
    return [{"id": "open", "type": "tool_use", "name": "read_project", "input": {"paths": ["stock.py"]}}]


def repair(old=">", new=">="):
    return {"decision": "repair", "reason": "Equality must count", "preserve": "Reject below",
            "source": "stock.py", "quote": "def available", "edits": [
                {"path": "stock.py", "old": "n " + old + " 3", "new": "n " + new + " 3"}]}


def reviewer(ok=True):
    return {"approved": ok, "reason": "Checked limits" if ok else "Concrete concern"}


def _stage(root, *names):
    subprocess.run(["git", "add", *names], cwd=root, check=True)
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                    "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "test inputs"], cwd=root, check=True)


@native
@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["confirmed", "different", "second_no", "scope", "budget"])
async def test_disputed_example_requires_reproduction_and_another_review(project, case, monkeypatch):
    root = project["root"]
    (root / "RULES.md").write_text("At least three units qualify.")
    _stage(root, "RULES.md")
    objection = {"approved": False, "reason": "With three units expected True, but trace returns True."}
    sample = {"path": "stock.py", "function": "available", "args": "[3]",
              "expected": "False" if case == "different" else "True",
              "source": "RULES.md", "quote": "At least three units qualify."}
    replies = [opening(), repair(), objection]
    if case != "budget":
        replies.append(dict.fromkeys(sample, "") if case == "scope" else sample)
    if case in ("confirmed", "second_no"):
        replies.append(reviewer(case == "confirmed"))
    model = access(*replies)
    report = await runtime.deliver(**project, access=model, max_candidates=1,
                                   max_turns=3 if case == "budget" else 6)
    assert not model.client.replies
    attempt = report["attempts"][0]
    assert "undisclosed" not in str(model.client.inputs)
    if case != "budget":
        assert "n >= 3" not in model.client.inputs[3]
        assert attempt["objection"] == objection
    if case == "different":
        assert attempt["reproduction"] == "mismatch"
    assert runtime.load_report(project["folder"])["status"] == report["status"]
    if case != "confirmed":
        assert report["status"] == "unresolved" and "approval" not in report
        return
    assert report["status"] == "ready_for_review" and attempt["reproduction"] == "match"
    assert (await verify(**verification(project)))["status"] == "verified"

    async def changed(*args):
        return "incomplete"
    monkeypatch.setattr(runtime.probes, "reproduce", changed)
    stale = await verify(**verification(project), approve=report["approval"])
    assert stale["status"] == "verification_failed" and "unconfirmed_objection" in stale["issues"]
    assert "n > 3" in (root / "stock.py").read_text()


@native
@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_documented_width_needs_explicit_quote_then_full_review(project, approved):
    root = project["root"]
    (root / "test_stock.py").write_text(
        "from stock import available\ndef test_normal(): assert available('07')\n")
    (root / "stock.py").write_text(
        '"""Inputs have exactly two digits."""\ndef available(n):\n    return n > "03"\n')
    _stage(root, "test_stock.py", "stock.py")
    (project["acceptance"] / "test_edge.py").write_text(
        "from stock import available\ndef test_edge(): assert available('03')\n")
    proposed = repair()
    proposed["edits"][0].update(old='n > "03"', new="int(n) >= 3")
    domain = {"excluded": True, "quote": "Inputs have exactly two digits.", "source": "stock.py",
              "reason": "The long decimal probe is outside the documented input range."}
    model = access(opening(), proposed, domain, reviewer(approved))
    report = await runtime.deliver(**project, access=model, max_candidates=1)
    entry = report["attempts"][0]
    assert entry["domain"] == domain and entry["boundaries"]["issue"] == "boundary_regression"
    assert "int(n)" not in model.client.inputs[2] and "int(n)" in model.client.inputs[3]
    if approved:
        assert (await verify(**verification(project)))["status"] == "verified"
    else:
        assert "approval" not in report


@native
@pytest.mark.asyncio
async def test_boundary_failure_overrides_green_checks_then_rechecks_before_write(project, monkeypatch):
    root = project["root"]
    (root / "test_stock.py").write_text(
        "from stock import available\ndef test_normal(): assert available('7')\n")
    # The original accepts arbitrary digit strings. An eager int cast introduces a new limit.
    (root / "stock.py").write_text("def available(n):\n    return n > 3 if isinstance(n,int) else bool(n)\n")
    _stage(root, "test_stock.py", "stock.py")
    first, second = repair(), repair()
    first["edits"][0].update(old="n > 3 if isinstance(n,int) else bool(n)", new="int(n) >= 3")
    second["edits"][0].update(old="int(n) >= 3", new="n >= 3 if isinstance(n,int) else bool(n)")
    domain = {"excluded": False, "source": "", "quote": "", "reason": "No documented width."}
    model = access(opening(), first, domain, opening(), second, reviewer())
    report = await runtime.deliver(**project, access=model)
    assert report["status"] == "ready_for_review"
    assert report["attempts"][0]["issues"] == ["boundary_regression"]
    assert report["attempts"][1]["boundaries"]["controls"] == 1
    assert "boundary_regression" in model.client.inputs[3]
    assert (await verify(**verification(project)))["status"] == "verified"

    async def lost(*args):
        return {"issue": "boundary_check_incomplete"}
    monkeypatch.setattr(runtime.probes, "boundaries", lost)
    result = await verify(**verification(project), approve=report["approval"])
    assert "boundary_check_incomplete" in result["issues"] and "changed_boundaries" in result["issues"]
    assert not (project["folder"] / "writeback.json").exists()


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "stock.py").write_text("def available(n):\n    return n > 3\n")
    (root / "test_stock.py").write_text(
        "from stock import available\ndef test_ok(): assert available(4) and not available(1)\n")
    for args in (("init", "-q"), ("add", "."), ("commit", "-qm", "base")):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                        "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                       cwd=root, check=True, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    suite = tmp_path / "private"
    suite.mkdir()
    (suite / "test_edge.py").write_text(
        "from stock import available\ndef test_undisclosed(): assert available(3)\n")
    return {"root": root, "goal": "修好缺货边界，不改原有测试", "folder": tmp_path / "review",
            "acceptance": suite, "allow_tests": True}


@pytest.fixture
def simulate(monkeypatch):
    # Control the outcomes to test loop decisions separately from macOS.
    async def run(self, files):
        works = "n >= 3" in files["stock.py"]
        outcome = "passed" if works else "failed"
        return {"acceptance": {"cases": [{"nodeid": "private", "status": outcome}],
                               "blocked": "", "elapsed_ms": 1}}
    monkeypatch.setattr(Suites, "run", run)


def verification(project):
    return {k: v for k, v in project.items() if k not in ("goal", "discover")}


@pytest.mark.asyncio
@native
async def test_real_rework_verification_and_approval(project, tmp_path):
    model = access(opening(), repair(new="<"), opening(), repair(old="<"), reviewer())
    report = await runtime.deliver(**project, access=model)
    folder = project["folder"]
    assert report["status"] == "ready_for_review"
    assert "public.regression" in report["attempts"][0]["issues"]
    assert report["metrics"]["calls"] == 5 and report["metrics"]["tools"] == 2
    assert report["metrics"]["usage"] == {"input_tokens": 8, "output_tokens": 6}
    assert "undisclosed" not in str(model.client.inputs) and "test_edge" not in str(model.client.inputs)
    assert "Equality must count" not in model.client.inputs[-1]
    assert "public.regression" in model.client.inputs[2]
    original = project["root"] / "stock.py"
    assert "n > 3" in original.read_text()
    restored = await runtime.deliver(**project, access=access(), resume=True)
    assert restored == runtime.load_report(folder)
    opts = verification(project)
    approval = report["approval"]
    assert (await verify(**opts))["status"] == "verified"
    with pytest.raises(ValueError):
        await verify(**opts, approve=report["attempts"][-1]["candidate"]["digest"])
    copy = shutil.copytree(project["root"], tmp_path / "copy")
    with pytest.raises(ValueError):
        await verify(**{**opts, "root": copy}, approve=approval)
    checks = project["acceptance"] / "test_edge.py"
    data = checks.read_bytes()
    checks.write_bytes(data + b"# changed\n")
    with pytest.raises(ValueError):
        await verify(**opts, approve=approval)
    checks.write_bytes(data)
    assert "n > 3" in original.read_text()
    assert (await verify(**opts, approve=approval))["files"] == ["stock.py"]
    assert "n >= 3" in original.read_text() and status(folder)["status"] == "applied"
    with pytest.raises(ValueError):
        await verify(**opts, approve=approval)


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_paused_replay_keeps_identity_and_recovers(project):
    paused = await runtime.deliver(**project, pause_after_baseline=True, access=access())
    assert paused["status"] == "paused" and paused["metrics"]["calls"] == 0
    with pytest.raises(ValueError):
        await runtime.deliver(**{**project, "goal": "different"}, resume=True, access=access())
    with pytest.raises(ValueError):
        await runtime.deliver(**project, resume=True, access=access(), timeout=301)
    with pytest.raises(ValueError):
        await runtime.deliver(**project, resume=True, access=access(name="changed"))
    result = await runtime.deliver(**project, resume=True, access=access(opening(), repair(), reviewer()))
    assert result["status"] == "ready_for_review"
    state = Journal.load(project["folder"])
    assert [e["request"]["operation"] for e in state["events"]] == ["baseline", "prepare", "checks", "review"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_unknown_receipt_never_reissues(project):
    await runtime.deliver(**project, pause_after_baseline=True, access=access())
    folder = project["folder"]
    (folder / "report.json").unlink()
    state = Journal.load(folder)
    state["pending"] = {"operation": "prepare", "number": 2, "inputs": "x"}
    write(folder / "state.json", {"state": state, "sha256": digest(state)})
    report = await runtime.deliver(**project, resume=True, access=access())
    assert report["status"] == "awaiting_receipt"
    assert status(folder)["pending"]["number"] == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_fallback_keeps_goal_limits_and_context(project):
    primary = access(OSError("not for output"))
    fallback = access(opening(), repair(), reviewer(), name="backup")
    report = await runtime.deliver(**project, access=primary, fallback=fallback, max_turns=4)
    assert report["status"] == "ready_for_review" and report["metrics"]["calls"] == 4
    assert primary.client.inputs[0] == fallback.client.inputs[0]
    assert "not for output" not in str(Journal.load(project["folder"]))
    assert [r["model"] for r in report["contract"]["routes"]] == ["test", "backup"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_rejected_tool_does_not_trigger_failover(project):
    bad = opening()
    bad[0]["name"] = "write"
    result = await runtime.deliver(**project, access=access(bad), fallback=access(name="backup"))
    assert result["status"] == "model_blocked"
    assert result["metrics"]["calls"] == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
@pytest.mark.parametrize("value", ["rejected", "invalid", "stopped", "unavailable", "limit", "report"])
async def test_no_false_success(project, value):
    replies, expected, settings = {
        "rejected": ([opening(), repair(), reviewer(False)], "unresolved", {"max_candidates": 1}),
        "invalid": ([opening(), repair(old="~")], "unresolved", {"max_candidates": 1}),
        "stopped": ([opening(), {}], "model_blocked", {"retry": False}),
        "unavailable": ([OSError()], "model_unavailable", {}),
        "limit": ([opening()], "model_blocked", {"max_turns": 2}),
        "report": ([{"decision": "report", "reason": "Read only", "edits": [], "preserve": "",
                     "source": "", "quote": ""}], "report", {}),
    }[value]
    result = await runtime.deliver(**project, access=access(*replies), **settings)
    assert result["status"] == expected
    assert "approval" not in result and not (project["folder"] / "candidate.json").exists()
    with pytest.raises(ValueError):
        await verify(**verification(project), approve="forged")


@pytest.mark.asyncio
@native
async def test_no_failing_evidence_never_sends_code(project, tmp_path):
    result = await runtime.deliver(**{**project, "acceptance": None}, access=access())
    assert result["status"] == "not_reproduced"
    (project["acceptance"] / "test_edge.py").write_text("import no_such_module\n")
    result = await runtime.deliver(**{**project, "folder": tmp_path / "again"},
                                   access=access(), fallback=access(name="backup"))
    assert result["status"] == "checks_blocked" and result["metrics"]["calls"] == 0


@pytest.mark.asyncio
@native
@pytest.mark.parametrize("code", ["ENODEV", "ENXIO"])
async def test_device_failure_does_not_trigger_model_or_fallback(project, code):
    (project["acceptance"] / "test_edge.py").write_text(
        f"import errno\ndef test_reader(): raise OSError(errno.{code}, 'arbitrary message')\n")
    result = await runtime.deliver(**project, access=access(), fallback=access(name="backup"))
    assert result["status"] == "waiting_for_device" and result["metrics"]["calls"] == 0
    assert len(result["baseline"]["acceptance"]["cases"]) == 1
    assert "approval" not in result


@pytest.mark.asyncio
@native
async def test_device_words_do_not_change_error_classification(project):
    (project["acceptance"] / "test_edge.py").write_text(
        "def test_reader(): raise AssertionError('device offline / ENODEV')\n")
    result = await runtime.deliver(**project, access=access(), pause_after_baseline=True)
    assert result["status"] == "paused"


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
@pytest.mark.parametrize("change", ["report", "state", "patch", "project", "cancel", "receipt"])
async def test_stale_or_cancelled_immutable(project, change):
    folder = project["folder"]
    result = await runtime.deliver(**project, access=access(opening(), repair(), reviewer()))
    assert result["status"] == "ready_for_review"
    if change in ("report", "state"):
        path = folder / (change + ".json")
        write(path, {**read(path), "extra": 1})
    elif change == "patch":
        (folder / "candidate.patch").write_text("edited")
    elif change == "project":
        (project["root"] / "README.md").write_text("new")
        (project["root"] / "test_stock.py").write_text("edited")
    elif change == "cancel":
        cancel(folder)
    else:
        write(folder / "writeback.json", {"status": "awaiting_receipt"})
    with pytest.raises(ValueError):
        await verify(**verification(project), approve=result["approval"])
    assert "n > 3" in (project["root"] / "stock.py").read_text()


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_fresh_failure_refuses_write(project, monkeypatch):
    result = await runtime.deliver(**project, access=access(opening(), repair(), reviewer()))

    async def changed(*_):
        return {"acceptance": {"cases": [{"nodeid": "private", "status": "passed"}],
                               "blocked": "", "elapsed_ms": 1}}
    monkeypatch.setattr(Suites, "run", changed)
    verified = await verify(**verification(project), approve=result["approval"])
    assert verified["status"] == "verification_failed"
    assert "changed_baseline" in verified["issues"]


@pytest.mark.asyncio
async def test_execution_requires_permission_and_out_of_tree_output(project):
    with pytest.raises(ValueError):
        await runtime.deliver(**{**project, "allow_tests": False}, access=access())
    with pytest.raises(ValueError):
        await runtime.deliver(**{**project, "folder": project["root"] / "reviews"}, access=access())
    with pytest.raises(ValueError):
        await runtime.deliver(**{**project, "acceptance": project["root"]}, access=access())
    assert not project["folder"].exists()
    with locked(project["folder"], create=True), pytest.raises(ValueError), locked(project["folder"]):
        pytest.fail("Unexpected second owner")


def test_cli_does_not_imply_permission(tmp_path):
    assert main(["goal", "--root", str(tmp_path), "--output", "run", "--codex"]) == 2
    assert main(["--apply", "run", "--root", str(tmp_path), "--allow-tests"]) == 2
    assert main(["--approve", "abc"]) == 2


def test_comparison_preserves_collection_and_skips():
    from dataclasses import asdict

    from prax.delivery.suites import compare
    before = {"public": asdict(CheckRun((Case("one", "failed"),), "", 1))}
    after = {"public": asdict(CheckRun((Case("one", "passed"), Case("two", "passed")), "", 1))}
    assert "public.changed_collection" in compare(before, after)
    after = {"public": asdict(CheckRun((Case("one", "skipped"),), "", 1))}
    assert compare(before, after)


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_cancel_in_current_call_prevents_future_model_dispatch(project):
    model = access()

    async def stop(**kwargs):
        model.client.inputs.append("called")
        cancel(project["folder"])
        return LLMResponse(opening(), "tool_use", {"input_tokens": 8})

    model.client.complete = stop
    result = await runtime.deliver(**project, access=model)
    assert result["status"] == "cancelled" and len(model.client.inputs) == 1
    assert result["metrics"]["calls"] == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_timeout_keeps_known_usage_and_dispatched_call(project):
    model = access()

    async def stall(**kwargs):
        if not model.client.inputs:
            model.client.inputs.append(1)
            return LLMResponse(opening(), "tool_use", {"input_tokens": 8})
        await asyncio.sleep(10)
        pytest.fail("Expected task cancellation")

    model.client.complete = stall
    result = await runtime.deliver(**project, access=model, timeout=1)
    assert result["status"] == "awaiting_receipt"
    assert result["metrics"]["calls"] == 2 and result["metrics"]["incomplete"]
    assert result["metrics"]["usage"] == {"input_tokens": 8}
    assert (await runtime.deliver(**project, access=access(), resume=True, timeout=1)) == result


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_cancel_during_last_snapshot_withholds_approval(project, monkeypatch):
    original = runtime.snapshot

    def capture(*args):
        snap = original(*args)
        if (project["folder"] / "state.json").exists():
            cancel(project["folder"])
        return snap

    monkeypatch.setattr(runtime, "snapshot", capture)
    result = await runtime.deliver(**project, access=access(opening(), repair(), reviewer()))
    assert result["status"] == "cancelled" and "approval" not in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
@pytest.mark.parametrize("event", ["cancel", "writeback.json", "candidate.patch"])
async def test_resume_must_not_resurrect_approval(project, event):
    result = await runtime.deliver(**project, access=access(opening(), repair(), reviewer()))
    assert result["status"] == "ready_for_review"
    write(project["folder"] / event, {"status": "awaiting_receipt"})
    with pytest.raises(ValueError):
        await runtime.deliver(**project, access=access(), resume=True)


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_bad_payload_never_fails_over(project):
    result = await runtime.deliver(**project, access=access(KeyError("bad")), fallback=access(name="backup"))
    assert result["status"] == "model_blocked"


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_incomplete_tool_request_cannot_run(project):
    model = access()

    async def broken(**kwargs):
        return LLMResponse(opening(), "length")

    model.client.complete = broken
    result = await runtime.deliver(**project, access=model)
    assert result["status"] == "model_blocked"
    assert Journal.load(project["folder"])["events"][-1]["result"]["reads"] == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_nonready_records_reconcile_against_journal(project):
    report = await runtime.deliver(**project, access=access(opening(), repair(), reviewer(False)), max_candidates=1)
    assert report["status"] == "unresolved"
    report["attempts"][0]["proposal"]["reason"] = "changed"
    report.pop("seal")
    report["seal"] = digest(report)
    write(project["folder"] / "report.json", report)
    with pytest.raises(ValueError):
        runtime.load_report(project["folder"])


@pytest.mark.asyncio
@native
async def test_syntax_error_becomes_precise_feedback(project):
    model = access(opening(), repair(new="> ?"), opening(), repair(old="> ?"), reviewer())
    result = await runtime.deliver(**project, access=model)
    assert result["status"] == "ready_for_review"
    diagnostic, = result["attempts"][0]["diagnostics"]
    assert diagnostic["path"] == "stock.py" and diagnostic["line"] == 2
    assert "parser_errors" in model.client.inputs[2] and "test_edge" not in model.client.inputs[2]
    assert runtime.load_report(project["folder"])["approval"] == result["approval"]


def discovery_plan(project):
    root = project["root"]
    (root / "rules.md").write_text("available(n) returns true when n is at least three.")
    for args in (("add", "rules.md"), ("commit", "-qm", "document rule")):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                        "-c", "user.name=Tester", "-c", "user.email=test@example.invalid", *args],
                       cwd=root, check=True, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    project.update(discover=True, acceptance=None)
    request = opening()
    request[0]["input"]["paths"].extend(["test_stock.py", "rules.md"])
    plan = {"path": "stock.py", "source": "rules.md", "quote": "when n is at least three",
            "function": "available", "cases": [{"args": [3], "expected": True}, {"args": [2], "expected": False}]}
    return request, plan


@pytest.mark.asyncio
@native
async def test_discover_missing_case_blind_prediction_then_approved_replay(project):
    request, plan = discovery_plan(project)
    model = access(request, plan, {"expected": [True, False]}, opening(), repair(), reviewer())
    report = await runtime.deliver(**project, access=model)
    assert report["status"] == "ready_for_review" and report["metrics"]["calls"] == 6
    assert "stock.py" not in model.client.inputs[2] and "expected" not in model.client.inputs[2]
    assert "at least three" in model.client.inputs[2]
    assert report["baseline"]["examples"]["observations"][0] == {"args": [3], "actual": False, "expected": True}
    assert report["attempts"][0]["checks"]["examples"]["observations"][0]["actual"] is True
    with pytest.raises(ValueError):
        await verify(**verification(project))
    assert (await verify(**verification(project), discover=True))["status"] == "verified"
    assert (await verify(**verification(project), discover=True, approve=report["approval"]))["status"] == "applied"


@pytest.mark.asyncio
@native
@pytest.mark.parametrize("reason", ["disagree", "missing", "no_basis", "green"])
async def test_unproven_examples_do_not_trigger_repair(project, reason):
    request, plan = discovery_plan(project)
    if reason == "green":
        plan["cases"][0]["args"] = [4]
    if reason == "missing":
        plan["function"] = "missing"
    model = access(request, plan if reason != "no_basis" else {"blocked": "rule incomplete"},
                   {"expected": [1 if reason == "disagree" else True, False]})
    report = await runtime.deliver(**project, access=model)
    assert report["status"] == {"green": "not_reproduced", "missing": "checks_blocked",
                                "no_basis": "insufficient_evidence", "disagree": "expectation_disputed"}[reason]
    assert "approval" not in report and not report["attempts"]
    assert runtime.load_report(project["folder"])["status"] == report["status"]


@pytest.mark.parametrize("update", [
    {"path": "../stock.py"}, {"function": "_private"}, {"function": "available;pass"},
    {"source": "else.md"}, {"quote": "unsupported rule"},
    {"cases": [{"args": [1], "expected": 1}] * 2}, {"cases": [{"args": [1], "expected": 1}] * 9},
])
def test_design_is_data_and_requires_verbatim_evidence(update):
    from prax.delivery.discovery import validate
    sample = {"path": "stock.py", "source": "rules.md", "quote": "documented", "function": "available",
              "cases": [{"args": [1], "expected": 1}, {"args": [0], "expected": 2}]}
    with pytest.raises(ValueError):
        validate({**sample, **update}, {"stock.py": "pass", "rules.md": "documented"}, "design")


def configure_stock(project, *, offset=0, extra=()):
    """Missing settings flip the outcome at n=3 in either direction."""
    root = project["root"]
    (root / "stock.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "def available(n):\n"
        "    path = Path(__file__).with_name('settings.json')\n"
        f"    n += json.loads(path.read_text())['offset'] if path.exists() else {1 - offset}\n"
        "    return n > 3\n")
    settings = root / "settings.json"
    settings.write_text(json.dumps({"offset": offset, "label": "local-only-pomelo"}))
    for name in extra:
        (root / name).write_text("other-local-data\n")
    for args in (("add", "."), ("commit", "-qm", "configure stock")):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                        "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                       cwd=root, check=True, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    return settings


@pytest.mark.asyncio
@native
@pytest.mark.parametrize("offset", [0, 1], ids=["missing-masks-failure", "missing-invents-failure"])
async def test_fixture_restores_real_baseline(project, tmp_path, offset):
    configure_stock(project, offset=offset)
    with pytest.raises(ValueError, match="--omit-other-data"):
        await runtime.deliver(**project, access=access(), pause_after_baseline=True)
    omitted = await runtime.deliver(**{**project, "folder": tmp_path / "omitted"}, access=access(),
                                    pause_after_baseline=True, omit_other_data=True)
    selected = await runtime.deliver(**project, access=access(), pause_after_baseline=True,
                                     fixtures=("settings.json",))
    assert selected["status"] == ("not_reproduced" if offset else "paused")
    assert omitted["status"] == ("paused" if offset else "not_reproduced")
    assert selected["baseline"]["acceptance"]["cases"][0]["status"] == ("passed" if offset else "failed")
    assert selected["metrics"]["calls"] == omitted["metrics"]["calls"] == 0


@pytest.mark.asyncio
@native
async def test_local_fixture_replay_and_approved_write(project):
    from prax.delivery.candidate import snapshot

    root = project["root"]
    settings = configure_stock(project, extra=("other.csv",))
    original = settings.read_bytes()
    # Exercise the data in both suites, including a failing assertion carrying its contents.
    (root / "test_stock.py").write_text(
        "from pathlib import Path\nfrom stock import available\n"
        "def test_configured():\n"
        "    data = Path('settings.json').read_text()\n"
        "    assert not Path('other.csv').exists()\n"
        "    assert available(3) and not available(2), data\n")
    (project["acceptance"] / "test_edge.py").write_text(
        "from stock import available\n"
        "def test_undisclosed(): assert available(3) and not available(2)\n")
    project.update(fixtures=("settings.json",))
    snap = snapshot(root, fixtures=project["fixtures"])
    assert not {"settings.json", "other.csv"}.intersection(snap.files)
    with pytest.raises(ValueError, match="--omit-other-data"):
        await runtime.deliver(**project, access=access())
    project.update(omit_other_data=True)
    model = access(opening(), repair(), reviewer())
    report = await runtime.deliver(**project, access=model)
    assert report["status"] == "ready_for_review"
    for suite in ("public", "acceptance"):
        assert report["baseline"][suite]["cases"][0]["status"] == "failed"
        assert report["attempts"][0]["checks"][suite]["cases"][0]["status"] == "passed"
    for marker in ("local-only-pomelo", "other-local-data"):
        assert marker not in str(model.client.inputs)
        assert marker not in str(report) and marker not in str(Journal.load(project["folder"]))

    opts = verification(project)
    with pytest.raises(ValueError, match="--omit-other-data"):
        await verify(**{**opts, "omit_other_data": False})
    with pytest.raises(ValueError):
        await verify(**{**opts, "fixtures": ()})
    settings.write_bytes(original + b"\n")  # Same behavior, different reviewed input.
    with pytest.raises(ValueError):
        await runtime.deliver(**project, access=access(), resume=True)
    with pytest.raises(ValueError):
        await verify(**opts, approve=report["approval"])
    assert "n > 3" in (root / "stock.py").read_text()
    settings.write_bytes(original)
    assert (await verify(**opts))["status"] == "verified"
    result = await verify(**opts, approve=report["approval"])
    assert result["status"] == "applied" and result["files"] == ["stock.py"]
    assert "n >= 3" in (root / "stock.py").read_text()
    assert settings.read_bytes() == original


@pytest.mark.asyncio
@native
async def test_discovery_measures_with_authorized_fixture(project):
    configure_stock(project)
    request, plan = discovery_plan(project)
    model = access(request, plan, {"expected": [True, False]}, opening(), repair(), reviewer())
    project.update(fixtures=("settings.json",))
    report = await runtime.deliver(**project, access=model)
    assert report["status"] == "ready_for_review"
    before = report["baseline"]["examples"]["observations"]
    after = report["attempts"][0]["checks"]["examples"]["observations"]
    assert [case["actual"] for case in before] == [False, False]
    assert [case["actual"] for case in after] == [True, False]
    assert "local-only-pomelo" not in str(model.client.inputs)
    assert (await verify(**verification(project), discover=True))["status"] == "verified"


@native
def test_cli_repeated_fixtures_pause_without_model(project, monkeypatch, capsys):
    from contextlib import nullcontext

    configure_stock(project, extra=("labels.tsv", "notes.txt"))
    model = access()
    monkeypatch.setattr("prax.delivery.cli.connect", lambda args: nullcontext(model))
    args = [project["goal"], "--root", str(project["root"]), "--output", str(project["folder"]),
            "--acceptance", str(project["acceptance"]), "--allow-tests", "--pause-after-baseline",
            "--fixture", "settings.json", "--fixture", "labels.tsv", "--json"]
    assert main(args) == 2
    assert "--omit-other-data" in capsys.readouterr().err
    assert main([*args, "--omit-other-data"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "paused" and model.client.inputs == []
    assert set(report["contract"]["fixtures"]) == {"settings.json", "labels.tsv"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("simulate")
async def test_fixture_data_unavailable_to_project_tools(project):
    configure_stock(project)
    locate = [{"id": "find", "type": "tool_use", "name": "locate", "input": {"text": "local-only-"}}]
    request = opening()
    request[0].update(id="data", input={"paths": ["settings.json"]})
    model = access(locate, request, opening(), repair(), reviewer())
    report = await runtime.deliver(**project, fixtures=("settings.json",), access=model)
    assert report["status"] == "ready_for_review"
    reads = Journal.load(project["folder"])["events"][1]["result"]["reads"]
    assert reads[0] == {"tool": "locate", "matches": {}}
    assert "settings.json" not in str(reads)
    assert "local-only-pomelo" not in str(model.client.inputs)


@native
def test_cli_failing_regression_baseline_blocks_repair(project, tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext

    suite = tmp_path / "preserve"
    suite.mkdir()
    (suite / "test_guard.py").write_text("from stock import available\ndef test_guard(): assert available(3)\n")
    model = access()
    monkeypatch.setattr("prax.delivery.cli.connect", lambda args: nullcontext(model))
    assert main([project["goal"], "--root", str(project["root"]), "--output", str(project["folder"]),
                 "--acceptance", str(project["acceptance"]), "--regression", str(suite),
                 "--allow-tests", "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "checks_blocked" and model.client.inputs == []
    assert report["baseline"]["regression"]["cases"][0]["status"] == "failed"
    assert not report["attempts"] and "approval" not in report


@pytest.mark.asyncio
@native
async def test_private_regression_forces_rework_and_binds_approval(project, tmp_path):
    suite = tmp_path / "orchard"
    suite.mkdir()
    guard = suite / "test_pomelo.py"
    guard.write_text(
        "from stock import available\n"
        "def test_underripe():\n"
        "    if available(2): raise ValueError('private citrus message')\n")
    # The first edit satisfies both public and acceptance tests but accepts two units.
    model = access(opening(), repair(new="+ 1 >="), opening(), repair(old="+ 1 >="), reviewer())
    report = await runtime.deliver(**project, regression=suite, access=model)
    assert report["status"] == "ready_for_review"
    assert report["baseline"]["regression"]["cases"][0]["status"] == "passed"
    first, final = report["attempts"]
    for name in ("public", "acceptance"):
        assert first["checks"][name]["cases"][0]["status"] == "passed"
    assert first["checks"]["regression"]["cases"][0]["status"] == "failed"
    assert first["issues"] and "review" not in first
    assert final["checks"]["regression"]["cases"][0]["status"] == "passed"
    assert "ValueError" in model.client.inputs[2]
    for marker in ("orchard", "test_pomelo", "test_underripe", "private citrus message"):
        assert marker not in str(model.client.inputs)

    opts = verification(project)
    approval = report["approval"]
    assert runtime.load_report(project["folder"])["approval"] == approval
    with pytest.raises(ValueError):
        await verify(**opts, approve=approval)
    original = guard.read_bytes()
    guard.write_bytes(original + b"# same behavior, different input\n")
    with pytest.raises(ValueError):
        await runtime.deliver(**project, regression=suite, access=access(), resume=True)
    with pytest.raises(ValueError):
        await verify(**opts, regression=suite, approve=approval)
    assert "n > 3" in (project["root"] / "stock.py").read_text()
    guard.write_bytes(original)
    result = await verify(**opts, regression=suite, approve=approval)
    assert result["status"] == "applied" and result["files"] == ["stock.py"]
    assert result["checks"]["regression"]["cases"][0]["status"] == "passed"
    assert "n >= 3" in (project["root"] / "stock.py").read_text()


def test_regression_feedback_only_counts_known_exception_types():
    from dataclasses import asdict

    from prax.delivery.suites import feedback

    cases = (Case("private_one", "failed", "call ValueError at private.py:8"),
             Case("private_two", "failed", "call ValueError at private.py:9"),
             Case("private_three", "failed", "call PrivateError at private.py:10"))
    summary = feedback({"regression": asdict(CheckRun(cases, "", 42))})
    assert summary["regression"] == {"passed": 0, "failed": 3, "skipped": 0, "blocked": "",
                                     "errors": {"ValueError": 2, "Exception": 1}}
