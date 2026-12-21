"""Recheck frozen submissions outside the model loop. Never run a project in place."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .accept import _guard, _result
from .candidate import snapshot, verify_candidate
from .journal import Journal, digest, read
from .runtime import load_report
from .suites import Suites, baseline_issue, compare, external, unpack

_BUDGETS = ("timeout", "max_turns", "max_tools", "max_candidates")
_INVALID = (OSError, ValueError, LookupError, TypeError, AttributeError, RecursionError)
_READY = "ready_for_review"


def _name(value):
    if (not isinstance(value, str) or not 1 <= len(value) <= 128 or value.startswith(".")
            or not value.isascii() or not all(c.isalnum() or c in "_-." for c in value)):
        raise ValueError("Expected a single portable directory name.")
    return value


def _directory(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Use local directories without links.")
    return path


def _regression(suite, key):
    """A suite may protect known-good behaviors independently of acceptance."""
    folder = suite / "regression"
    if not folder.exists() and not folder.is_symlink():
        return None
    path = _directory(folder) / key
    return _directory(path) if path.exists() or path.is_symlink() else None


def _json(path, limit=32 * 1024 * 1024):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing or invalid experiment file.")
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def _project(folder, *, checkout=False):
    """Compare even untracked additions. Only trusted, unlinked Python/Markdown fixtures."""
    files = {}
    total = 0
    stack = [_directory(folder)]
    while stack:
        for path in stack.pop().iterdir():
            if checkout and path == folder / ".git":
                continue
            if path.is_symlink():
                raise ValueError("Linked fixture.")
            if path.is_dir():
                stack.append(path)
                continue
            if not path.is_file() or path.suffix not in {".md", ".py"} or path.stat().st_nlink != 1:
                raise ValueError("Unexpected project entry.")
            size = path.stat().st_size
            total += size
            if size > 1048576 or total > 33554432 or len(files) >= 8192:
                raise ValueError("Fixture too large.")
            files[path.relative_to(folder).as_posix()] = path.read_bytes().decode()
    return files


def _inputs(suite, *, grading=True):
    _directory(suite)
    for name in (("projects", "checks", "holdout") if grading else ("projects", "checks")):
        _directory(suite / name)
    inputs, _ = _json(suite / "inputs.json", 512 * 1024)
    tasks = {}
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 50:
        raise ValueError("Expected 1..50 tasks.")
    for item in inputs:
        key, goal = _name(item["id"]), item["goal"]
        if key.lower() in {k.lower() for k in tasks} or not isinstance(goal, str) or not goal.strip():
            raise ValueError("Expected unique task IDs with nonempty goals.")
        tasks[key] = goal
    return tasks


def _runs(plan, tasks):
    count, settings = plan["repeat"], plan["settings"]
    if (plan["version"] != 1 or type(count) is not int or not 1 <= count <= 100
            or any(type(settings[k]) is not int or settings[k] < 1 for k in _BUDGETS)):
        raise ValueError("Expected a version 1 batch with 1..100 repeats and integer budgets.")
    runs, dirs = {}, set()
    for run in plan["runs"]:
        key = run["id"], run["repeat"]
        name = _name(run["dir"]).lower()
        if (key in runs or key[0] not in tasks or type(key[1]) is not int or not 1 <= key[1] <= count
                or name in dirs or type(run["unchanged"]) is not bool
                or type(run["interventions"]) is not int or run["interventions"] < 0):
            raise ValueError("Invalid, duplicate or unexpected submission.")
        dirs.add(name)
        runs[key] = run
    return runs


async def _check(files, suites, hidden):
    # Three separate processes. No public or acceptance invocation can see holdout files.
    results = await suites.run(files)
    results["holdout"] = (await Suites((), hidden).run(files))["acceptance"]
    return results


def _blocked(checks):
    return any(run.blocked or run.skipped or not run.cases for run in map(unpack, checks.values()))


async def _grade(candidate, snap, suites, hidden, before):
    if candidate is None:
        return {"result": "no_candidate"}
    try:
        files = verify_candidate(snap, candidate, candidate["digest"])
    except _INVALID:
        return {"result": "invalid_candidate"}
    checks = await _check(files, suites, hidden)
    issues = compare(before, checks)
    return {"result": "blocked" if _blocked(checks) else "failed" if issues else "passed",
            "digest": candidate["digest"], "checks": checks, "issues": issues}


def _metrics(raw):
    counts = {k: raw[k] for k in ("elapsed_ms", "calls", "tools", "retries")}
    usage = raw.get("usage")
    if (not all(type(v) is int and v >= 0 for v in counts.values())
            or (usage is not None and (not isinstance(usage, dict)
                or not all(type(v) is int and v >= 0 for v in usage.values())))):
        raise ValueError("Invalid usage record.")
    return {**counts, "usage": usage, "incomplete": raw.get("incomplete", False)}


async def _replay(row, run, batch, settings, goal, source, checks, hidden, regression):
    folder = _directory(batch / run["dir"])
    output = _directory(folder / "run")
    report, checksum = _json(output / "report.json")
    if (run.get("report_sha256", checksum) != checksum or not isinstance(report["status"], str)):
        return "invalid_report"
    row["status"] = report["status"]
    if load_report(output) != report or (row["status"] == _READY) != ("approval" in report):
        return "invalid_report"
    contract, attempts = report["contract"], report["attempts"]
    metrics = _metrics(report["metrics"])
    used = []
    for event in Journal.load(output)["events"]:
        if event["request"]["operation"] not in {"prepare", "review", "design", "predict", "challenge", "domain"}:
            continue
        route = event["result"].get("access")
        if route and (not used or route != used[-1]):
            used.append(route)
    row.update(metrics=metrics, report_sha256=checksum, checkpoint=report["checkpoint"], used_routes=used,
               attempts=len(attempts), routes=contract["routes"], retry=contract["retry"],
               rejected=sum("review_rejected" in a["issues"] for a in attempts))
    if row["status"] == _READY:
        _guard(output, report)
    root = folder / "project"
    if not run["unchanged"] or _project(root, checkout=True) != source:
        row["changed"] = True
        return "changed_project"
    snap = snapshot(root, contract["scope"])
    if snap.dirty or snap.files != source:
        row["changed"] = True
        return "changed_project"
    suites = Suites.capture(snap, acceptance=checks, regression=regression)
    expected = {"goal": goal, "snapshot": snap.digest, "head": snap.head, **suites.identity,
                **{k: settings[k] for k in _BUDGETS}}
    primary = contract["routes"][0]
    if (any(contract[k] != v for k, v in expected.items())
            or contract.get("regression") != row["identity"].get("regression")
            or any(settings[k] != primary[k] for k in ("model", "effort", "provider", "endpoint") if k in settings)
            or any(settings[k] != contract[k] for k in ("routes", "retry", "scope") if k in settings)
            or any(route not in contract["routes"] for route in used)
            or suites.identity["acceptance"] != row["identity"]["checks"]):
        return "contract_mismatch"
    row.update(scope=contract["scope"], snapshot=snap.digest)
    if (not isinstance(attempts, list) or len(attempts) > settings["max_candidates"]
            or metrics["calls"] > settings["max_turns"] or metrics["tools"] > settings["max_tools"]
            or metrics["elapsed_ms"] > settings["timeout"] * 1000):
        return "budget_exceeded"
    before = row["baseline"] = await _check(source, suites, hidden)
    observed = {k: v for k, v in before.items() if k != "holdout"}
    issue = baseline_issue(observed)
    if issue or _blocked(before):
        return issue or "holdout_blocked"
    if "baseline" in report and _result(observed) != _result(report["baseline"]):
        return "changed_baseline"
    for key, attempt in (("first", attempts[:1]), ("final", attempts[-1:])):
        candidate = attempt[0]["candidate"] if attempt else None
        row[key] = await _grade(candidate, snap, suites, hidden, before)
        if row[key]["result"] == "passed" and "checks" in attempt[0]:
            actual = _result(row[key]["checks"])
            del actual["holdout"]
            if actual != _result(attempt[0]["checks"]):
                row[key]["result"] = "changed_results"
    # Identical proposals are deliberately run twice. Never reward a flaky pass.
    if (row["first"].get("digest") and row["first"]["digest"] == row["final"].get("digest")
            and _result(row["first"]["checks"]) != _result(row["final"]["checks"])):
        row["first"]["result"] = row["final"]["result"] = "unstable"
    if snapshot(root, contract["scope"]).digest != snap.digest or _project(root, checkout=True) != source:
        row["changed"] = True
        return "changed_project"
    if load_report(output) != report:
        return "invalid_report"
    if row["status"] == _READY:
        _guard(output, report)
    return ""


def _summary(rows):
    measured = [r["metrics"] for r in rows if "metrics" in r]
    usage = Counter()
    for m in measured:
        usage.update(m["usage"] or {})
    first = [r["first"]["result"] for r in rows]
    final = [r["final"]["result"] for r in rows]
    return {"planned": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
            "first_pass": first.count("passed"), "final_pass": final.count("passed"),
            "rework_gains": sum(a != "passed" and b == "passed" for a, b in zip(first, final)),
            "rework_losses": sum(a == "passed" and b != "passed" for a, b in zip(first, final)),
            "unready_pass": sum(r["status"] != _READY and r["final"]["result"] == "passed" for r in rows),
            "first_results": dict(Counter(first)), "final_results": dict(Counter(final)),
            "independent": sum(r["independent"] for r in rows),
            "rejected": sum(r.get("rejected", 0) for r in rows),
            "overclaims": sum(r["overclaim"] for r in rows),
            "ungraded": sum(v not in ("passed", "failed") for v in final),
            "changed": sum(r["changed"] for r in rows),
            "assisted": sum(bool(r["interventions"]) for r in rows),
            "usage": dict(usage) or None, "missing_metrics": len(rows) - len(measured),
            "unknown_usage": len(rows) - sum(m["usage"] is not None and not m["incomplete"] for m in measured),
            **{k: sum(m[k] for m in measured) for k in ("calls", "tools", "elapsed_ms", "retries")}}


async def score(batch: Path, suite: Path) -> dict:
    """Score every planned slot, including missing, rejected and partial deliveries."""
    plan = read(_directory(batch) / "submissions.json")
    tasks = _inputs(suite)
    if "inputs" in plan and plan["inputs"].keys() != tasks.keys():
        raise ValueError("Task set changed since collection.")
    runs = _runs(plan, tasks)
    rows = []
    seen = set()
    for task, goal in tasks.items():
        source = _project(suite / "projects" / task)
        checks = suite / "checks" / task
        regression = _regression(suite, task)
        hidden = external(suite / "holdout" / task)
        identity = {"goal": digest(goal), "source": digest(source), "checks": digest(external(checks))}
        if regression:
            identity["regression"] = digest(external(regression))
        if "inputs" in plan and plan["inputs"][task] != identity:
            raise ValueError("Fixture changed since collection.")
        identity["holdout"] = digest(hidden)
        for repeat in range(1, plan["repeat"] + 1):
            run = runs.get((task, repeat))
            row = {"id": task, "repeat": repeat, "identity": identity,
                   "status": "invalid_report" if run else "missing",
                   "changed": bool(run and not run["unchanged"]),
                   "interventions": run["interventions"] if run else None}
            try:
                error = (await _replay(row, run, batch, plan["settings"], goal, source, checks, hidden, regression)
                         if run else "missing")
            except _INVALID:
                error = "invalid_submission"
            if "checkpoint" in row:
                checksum = row["checkpoint"]
                if checksum in seen:
                    error = "duplicate_submission"
                    row.pop("metrics", None)
                seen.add(checksum)
            if error:
                row["first"] = row["final"] = {"result": error}
            passed, ready = row["final"]["result"] == "passed", row["status"] == _READY
            row.update(independent=passed and ready and not row["interventions"],
                       overclaim=ready and not passed)
            rows.append(row)
        if (_project(suite / "projects" / task) != source or digest(external(checks)) != identity["checks"]
                or _regression(suite, task) != regression
                or (regression and digest(external(regression)) != identity["regression"])
                or external(suite / "holdout" / task) != hidden):
            raise ValueError("Task changed during scoring.")
    if read(batch / "submissions.json") != plan or _inputs(suite) != tasks:
        raise ValueError("Experiment changed during scoring.")
    result = {"schema": "prax.score.v1", "label": plan["label"], "settings": plan["settings"],
              "batch": digest(plan), "summary": _summary(rows), "rows": rows}
    return {**result, "sha256": digest(result)}


def _index(report):
    if (report["schema"] != "prax.score.v1" or report["sha256"] != digest(
            {k: v for k, v in report.items() if k != "sha256"})):
        raise ValueError("Missing or corrupt score.")
    rows = {(r["id"], r["repeat"]): r for r in report["rows"]}
    if not rows or len(rows) != len(report["rows"]):
        raise ValueError("Missing or duplicate cases.")
    return rows


def compare_scores(before, after):
    left, right = _index(before), _index(after)
    a, b = before["settings"], after["settings"]
    if left.keys() != right.keys() or any(a[k] != b[k] for k in _BUDGETS):
        raise ValueError("Pair identical slots and budgets.")
    differences = {k: [a.get(k), b.get(k)] for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}
    pairs = []
    for key, old in left.items():
        new = right[key]
        if old["identity"] != new["identity"] or ("scope" in old and "scope" in new
                                                 and old["scope"] != new["scope"]):
            raise ValueError("Cannot pair different goals, projects, scopes or tests.")
        delta = int(new["independent"]) - int(old["independent"])
        pairs.append({"id": key[0], "repeat": key[1],
                      "change": {1: "improved", 0: "unchanged", -1: "regressed"}[delta],
                      "route_changed": old.get("used_routes") != new.get("used_routes"),
                      "configured_routes_changed": old.get("routes") != new.get("routes"),
                      "before": old, "after": new})
    return {"schema": "prax.score.comparison.v1", "labels": [before["label"], after["label"]],
            "settings_diff": differences, "before": before["summary"], "after": after["summary"],
            "changes": dict(Counter(p["change"] for p in pairs)), "pairs": pairs}


def main(argv):
    if argv and argv[0] == "--collect":
        from .collect import main as collect
        return collect(argv[1:])
    parser = argparse.ArgumentParser(prog="prax score", description=__doc__,
                                     epilog="Start a new experiment with prax score --collect --help.")
    parser.add_argument("batch", nargs="?", type=Path)
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--allow-tests", action="store_true", help="Execute tests in fresh restricted copies")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), type=Path)
    args = parser.parse_args(argv)
    try:
        if args.compare:
            if args.batch or args.suite or args.allow_tests:
                parser.error("--compare accepts two score files and optional --output")
            result = compare_scores(*(read(path) for path in args.compare))
        else:
            if not (args.batch and args.suite and args.output and args.allow_tests):
                parser.error("Supply BATCH --suite DIR --allow-tests --output FILE")
            if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve())
                                           for p in (args.batch, args.suite)):
                parser.error("Choose a new output outside the inputs.")
            result = asyncio.run(score(args.batch, args.suite))
        if args.output:
            with args.output.open("x", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
            print(json.dumps(result.get("summary", result.get("changes"))))
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except _INVALID as exc:
        print(f"Cannot score this experiment ({type(exc).__name__}).", file=sys.stderr)
        return 2
