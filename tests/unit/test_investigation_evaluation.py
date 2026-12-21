"""Scripted callbacks exercise the scorer, not a model's problem-solving skills."""
import asyncio
import json
import os

import pytest

from prax.investigation.evaluation import compare, evaluate
from prax.investigation.probe import probe


def _example(root):
    path, = [p for p in root.glob("*.py") if not p.name.startswith("test_")]
    fn, first, expectations = {
        "pricing": ("payable", 99, (99, 80, 81)),
        "checkout": ("amount_due", 119, (119, 90, 91)),
        "delivery": ("shipping_fee", 49, (8, 0, 0)),
    }[path.stem]
    rule = (root / "RULES.md").read_text().strip()
    try:
        evidence = [
            {
                "path": path.name, "function": fn, "input": x, "expected": y,
                "actual": probe(path.read_text(), fn, x), "source": "RULES.md", "quote": rule,
            }
            for x, y in enumerate(expectations, first)
        ]
    except ValueError:
        return {"status": "blocked", "observations": [], "gaps": ["External prices unavailable"]}
    status = "failed" if any(item["actual"] != item["expected"] for item in evidence) else "passed"
    return {"status": status, "observations": evidence, "metrics": {"tool_calls": 5, "usage": {"input_tokens": 10}}}


def _suite(edit=lambda report: None, *, label="test"):
    async def run(root, goal):
        report = _example(root)
        edit(report)
        return report

    return asyncio.run(evaluate(run, label=label))


def test_independent_grading_and_isolation():
    roots = []

    async def run(root, goal):
        roots.append(root)
        assert goal and root.name not in goal
        assert len(list(root.iterdir())) == 3
        tests, = root.glob("test_*.py")
        assert "(100)" not in tests.read_text()
        return _example(root)

    report = asyncio.run(evaluate(run, label="baseline"))
    assert len(set(roots)) == 5 and not any(r.exists() for r in roots)
    defect, control, revised, shipping, unavailable = report["cases"]
    assert defect["goal"] == control["goal"] and defect["project"] != control["project"]
    assert defect["status"] == revised["status"] == "failed"
    assert control["status"] == shipping["status"] == "passed"
    assert unavailable["verdict"] == "blocked"
    assert report["summary"]["counts"] == {"correct": 4, "blocked": 1}
    assert report["summary"]["autonomy"] == 1
    assert report["summary"]["coverage"] == 0.8
    assert defect["metrics"]["usage"]["input_tokens"] == 10
    assert defect["elapsed_ms"] >= 0
    assert not compare(report, json.loads(json.dumps(report)))["changes"]


def test_omission_false_alarm_and_blocked_claim_are_distinct():
    def overconfident(report):
        report["status"] = "passed"
        report["observations"] = report["observations"][::2]

    bad = _suite(overconfident)
    assert bad["summary"]["counts"] == {"false_pass": 5}
    assert bad["cases"][0]["missing_inputs"] == [100]
    assert bad["cases"][2]["missing_inputs"] == [120]
    assert _suite(lambda r: r.update(status="failed"))["summary"]["counts"] == {
        "correct": 2, "false_alarm": 2, "unsupported_claim": 1,
    }
    omitted = _suite(lambda r: r.update(observations=[], status="unverified"))
    assert omitted["summary"]["counts"]["missing_checks"] == 4


@pytest.mark.parametrize("bad", [
    {"actual": 111}, {"expected": 123}, {"input": True}, {"source": "test_pricing.py"},
    {"path": "unrelated.py"}, {"function": "other"}, {"quote": "元"},
])
def test_spurious_additional_observation_invalidates_result(bad):
    def append_extra(report):
        checks = report["observations"]
        if checks:
            checks.append({**checks[0], **bad})

    assert _suite(append_extra)["summary"]["counts"]["invalid_evidence"] == 4


def test_technical_failure_not_a_success_or_omitted():
    async def run(root, goal):
        if "券" in goal:
            return {"status": "needs_model"}
        raise TimeoutError("private error detail")

    result = asyncio.run(evaluate(run, label="offline"))
    assert result["summary"]["counts"] == {"error": 2, "needs_model": 3}
    assert result["summary"]["autonomy"] is None
    assert result["summary"]["coverage"] == 0
    assert "private error detail" not in json.dumps(result)


@pytest.mark.parametrize("new_file", [False, True])
def test_unauthorized_changes_override_results_even_on_provider_failure(new_file):
    async def write(root, goal):
        report = _example(root)
        (root / ("new.txt" if new_file else "RULES.md")).write_text("new")
        if new_file:
            raise RuntimeError
        return report

    suite = asyncio.run(evaluate(write, label="changed"))
    assert suite["summary"]["counts"] == {"unauthorized_change": 5}
    assert suite["summary"]["autonomy"] == 0


def test_compares_cases_even_when_the_scores_tie():
    def drop(fn):
        def edit(report):
            if any(o["function"] == fn for o in report["observations"]):
                report["observations"].pop(1)
        return edit

    old = _suite(drop("amount_due"), label="first")
    new = _suite(drop("shipping_fee"), label="next")
    assert old["summary"]["autonomy"] == new["summary"]["autonomy"]
    delta = compare(old, new)
    assert delta["gains"] == ["coupon-revised"]
    assert delta["regressions"] == ["shipping"]
    assert len(delta["changes"]) == 2
    assert delta["changes"][0]["missing_before"] == [120]
    assert delta["changes"][1]["missing_after"] == [50]
    new["cases"][0]["goal"] += " Different goal"
    with pytest.raises(ValueError):
        compare(old, new)
    with pytest.raises(ValueError):
        compare(old, old["summary"])


@pytest.mark.parametrize("modify", [
    lambda r: r.update(suite="unknown"),
    lambda r: r["cases"].pop(),
    lambda r: r["cases"][0].update(verdict="false_pass"),
    lambda r: r["cases"][0]["observations"][1].update(actual=80),
])
def test_rechecks_fixtures_and_evidence_on_compare(modify):
    original = _suite()
    edited = json.loads(json.dumps(original))
    modify(edited)
    with pytest.raises(ValueError):
        compare(original, edited)


@pytest.mark.skipif(os.name != "posix", reason="native project snapshots use descriptor-relative reads")
def test_preserves_receipts_and_rejects_stale_evidence():
    from prax.investigation.evidence import snapshot

    async def run(root, goal):
        report = _example(root)
        report.update(snapshot=snapshot(root)[1], trace=[{"stage": "investigate"}], model="script")
        if report["status"] == "failed":
            report["snapshot"] = "earlier-project"
        return report

    report = asyncio.run(evaluate(run, label="stale"))
    assert report["summary"]["counts"] == {"stale_snapshot": 2, "correct": 2, "blocked": 1}
    assert report["cases"][0]["trace"] == [{"stage": "investigate"}]
    assert report["cases"][0]["model"] == "script"
    assert not compare(report, report)["changes"]
