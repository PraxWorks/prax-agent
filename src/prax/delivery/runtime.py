"""Run a bounded repair on a frozen Git snapshot. Never write to that checkout."""
from __future__ import annotations

from collections import Counter
from functools import partial
from pathlib import Path

from . import discovery, probes
from .candidate import build_candidate, replace_text, snapshot
from .diagnostics import diagnose
from .journal import Journal, Stopped, digest, location, locked, read, write
from .suites import Suites, baseline_issue, compare, feedback, unpack
from .worker import Access, _text, decide, visible


def metrics(state, count=None):
    usage = Counter()
    calls = tools = retried = 0
    entries = state["events"][:count]
    if count is None and state.get("active"):
        entries.append({"result": state["active"]})
    for event in entries:
        if not isinstance(event["result"], dict):
            continue
        consumption = event["result"].get("metrics")
        if consumption:
            calls += consumption["calls"]
            tools += consumption["tools"]
            retried += sum(t.get("retry", False) for t in consumption["attempts"])
            usage.update(consumption["usage"] or {})
    result = {"calls": calls, "tools": tools, "retries": retried,
              "usage": dict(usage) or None, "elapsed_ms": state["spent_ms"]}
    if state.get("pending"):
        result["incomplete"] = True
    return result


class Delivery:
    """One task budget for the author, rework, recovery and a fresh reviewer."""

    def __init__(self, journal, snap, suites, routes):
        self.log, self.snap, self.suites, self.routes = journal, snap, suites, routes
        self.spec = journal.state["contract"]
        self.route = 0
        self.report = {"schema": "prax.delivery.v1", "contract": self.spec, "attempts": []}

    def progress(self, session, phase):
        if phase == "before":
            return not (self.log.folder / "cancel").exists() and self.log.remaining() > 0
        self.log.state["active"] = {
            "access": self.routes[self.route].label, "stage": session.phase,
            "metrics": {"calls": session.calls, "tools": session.actions,
                        "usage": dict(session.usage), "attempts": session.attempts},
        }
        self.log.state["spent_ms"] = self.log.elapsed
        self.log.save()
        return True

    def review_files(self, files, candidate):
        """Supply small projects in full. Bound larger reviews to changed files,
        relevant regression tests, the stated evidence and inspected dependencies.
        """
        if sum(len(v.encode()) for v in files.values()) <= 65536:
            return files
        index = self.log.index
        paths = list(candidate["changes"])
        paths.append(self.report["attempts"][-1]["proposal"].get("source"))
        paths.extend(self.spec["tests"])
        for event in reversed(self.log.state["events"][:index]):
            if event["request"]["operation"] == "prepare":
                for record in event["result"].get("reads", []):
                    paths.extend(record.get("paths", []))
        selected = {}
        capacity = 65536
        for name in dict.fromkeys(paths):
            if name in files and (size := len(files[name].encode())) <= capacity:
                selected[name] = files[name]
                capacity -= size
        if not candidate["changes"].keys() <= selected.keys():
            raise Stopped("review_too_large")
        return selected

    async def model(self, files, context, *, reviewing=False, role=None):
        while True:
            # During recovery only account for events already replayed.
            used = metrics(self.log.state, self.log.index)
            turns = self.spec["max_turns"] - used["calls"] - int(not reviewing)
            tools = self.spec["max_tools"] - used["tools"]
            if turns <= 0 or tools < 0:
                raise Stopped("budget_exhausted")
            access = self.routes[self.route]
            settings = {"reviewing": reviewing, "max_turns": turns, "tool_limit": tools,
                        "retry": self.spec["retry"] and not used["retries"]}
            if role:
                settings["role"] = role
            inputs = [access.label, settings, context, digest(files)]
            result = await self.log.step(
                role or ("review" if reviewing else "prepare"), inputs,
                partial(decide, access, self.spec["goal"], files, self.snap.allowed,
                        context, progress=self.progress, **settings),
            )
            if result["decision"]:
                return result["decision"]
            error = result["error"]
            if not result.get("unavailable") or self.route + 1 >= len(self.routes):
                self.report["error"] = error
                raise Stopped("model_unavailable" if result.get("unavailable") else "model_blocked")
            self.route += 1

    async def discover(self, files, before):
        plan = await self.model(files, {"baseline": feedback(before)}, role="design")
        self.report["design"] = plan
        if "blocked" in plan:
            raise Stopped("insufficient_evidence")
        # The independent reader sees no proposed outputs, code or test results.
        inputs = {"function": plan["function"], "calls": [c["args"] for c in plan["cases"]]}
        source = plan["source"]
        prediction = await self.model({source: files[source]}, inputs, role="predict")
        self.report["prediction"] = prediction
        if not discovery.confirmed(plan, prediction, files):
            raise Stopped("expectation_disputed")
        examples = await self.log.step("examples", plan, partial(discovery.measure, files, plan, data=self.snap.data))
        self.report["baseline"] = {**before, "examples": examples}
        return plan

    async def assess(self, files, entry, evidence):
        candidate = entry["candidate"]
        opened = self.review_files(files, candidate)
        context = {**evidence, "patch": candidate["diff"]}
        review = await self.model(opened, context, reviewing=True)
        entry["review"] = review
        if (review["approved"] or not self.suites.tests or not any(p.endswith(".md") for p in opened)
                or self.spec["max_turns"] - metrics(self.log.state, self.log.index)["calls"] < 2):
            return review
        # Separate classification from execution. Neither the author nor a
        # passing example can reverse a rejection on their own.
        entry["objection"] = entry.pop("review")
        changes = candidate["changes"]
        dispute = {"objection": review, "changed": sorted(changes), "tests": self.spec["tests"]}
        reference = {p: text for p, text in opened.items() if p.endswith(".md") or p in self.suites.tests}
        reference.update(dict.fromkeys(changes, ""))
        case = await self.model(reference, dispute, role="challenge")
        entry["challenge"] = case
        if case["path"] not in changes:
            return review
        observed = await self.log.step(
            "reproduce", [candidate["digest"], case],
            partial(probes.reproduce, files, self.suites.tests, changes, self.snap.data, case),
        )
        entry["reproduction"] = observed
        if observed != "match":
            return review
        record = {**context, **dispute, "challenge": case, "reproduction": observed}
        entry["review"] = await self.model(opened, record, reviewing=True)
        return entry["review"]

    async def run(self, pause):
        before = await self.log.step("baseline", self.spec, lambda: self.suites.run(self.snap.files))
        self.report["baseline"] = before
        files = dict(self.snap.files)
        added = {}
        if self.spec["discover"] and baseline_issue(before) == "not_reproduced":
            added["plan"] = await self.discover(files, before)
            before = self.report["baseline"]
        if issue := baseline_issue(before):
            if issue == "checks_blocked" and "regression" in before and not unpack(before["regression"]).ok:
                self.report["error"] = ("Protection checks must pass on the original. "
                                        "Use --acceptance for known failures.")
            return issue
        if pause:
            return "paused"
        context = {"baseline": feedback(before), **added}
        seen = set()
        for _ in range(self.spec["max_candidates"]):
            proposal = await self.model(files, context)
            entry = {"proposal": proposal, "candidate": None, "issues": []}
            self.report["attempts"].append(entry)
            if proposal["decision"] != "repair":
                return proposal["decision"]
            trial = files.copy()
            try:
                for edit in proposal["edits"]:
                    replace_text(self.snap, trial, **edit)
                candidate = build_candidate(self.snap, trial)
                if candidate["digest"] in seen:
                    raise ValueError("Repeated candidate. Use a different repair.")
                if len(visible(candidate["changes"])) != len(candidate["changes"]):
                    raise ValueError("The proposed change failed content screening.")
            except ValueError as exc:
                entry["issues"] = ["invalid_edit"]
                entry["error"] = str(exc)
                context["rework"] = {"not_applied": str(exc)}
                continue
            files = trial
            entry["candidate"] = candidate
            seen.add(candidate["digest"])
            after = await self.log.step("checks", candidate["digest"], partial(self.suites.run, files, **added))
            entry.update(checks=after, issues=compare(before, after))
            if any(run["blocked"] == "device_unavailable" for run in after.values()):
                return "waiting_for_device"
            evidence = {"baseline": feedback(before), "current": feedback(after), **added}
            if any(record["blocked"] == "collection_failed" for record in after.values()):
                entry["diagnostics"] = await self.log.step(
                    "diagnose", candidate["digest"], partial(diagnose, candidate["changes"]),
                )
                evidence["parser_errors"] = entry["diagnostics"]
            if not entry["issues"] and "public" in after:
                bounds = await self.log.step(
                    "boundaries", candidate["digest"],
                    partial(probes.boundaries, self.snap.files, files, self.suites.tests,
                            candidate["changes"], self.snap.data),
                )
                entry["boundaries"] = evidence["boundaries"] = bounds
                if (bounds["issue"] == "boundary_regression"
                        and self.spec["max_turns"] - metrics(self.log.state, self.log.index)["calls"] >= 2):
                    original = self.review_files(dict(self.snap.files), candidate)
                    findings = [item for item in bounds["limits"] if item["previous"] == "ok"]
                    domain = await self.model(original, {"new_limits": findings}, role="domain")
                    entry["domain"] = evidence["domain"] = domain
                if bounds["issue"] and not probes.excluded(bounds, entry.get("domain", {})):
                    entry["issues"].append(bounds["issue"])
            if not entry["issues"]:
                review = await self.assess(files, entry, evidence)
                if review["approved"]:
                    return "ready_for_review"
                entry["issues"].append("review_rejected")
                evidence["review_feedback"] = review["reason"]
                if "reproduction" in entry:
                    evidence.update(challenge=entry["challenge"], reproduction=entry["reproduction"])
            context = {**evidence, "rework": {"issues": entry["issues"], "current_patch": candidate["diff"]}}
        return "unresolved"


def _check_paths(root, folder, acceptance, regression=None):
    if folder.is_symlink() or folder.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a new local output directory outside the checkout.")
    if any(path and folder.resolve().is_relative_to(path.resolve()) for path in (acceptance, regression)):
        raise ValueError("Keep output separate from acceptance and regression checks.")


def load_report(folder):
    report = read(folder / "report.json")
    state = Journal.load(folder)
    if (report["schema"] != "prax.delivery.v1" or report["contract"] != state["contract"]
            or report["checkpoint"] != digest(state) or report["metrics"] != metrics(state)):
        raise ValueError("Delivery report does not match the saved execution.")
    ready = report["status"] == "ready_for_review"
    if ready != ("approval" in report) or (ready and
            report["approval"] != digest({k: v for k, v in report.items() if k != "approval"})):
        raise ValueError("Approval record changed.")
    if state["contract"].get("protocol") in (2, 3):
        body = {k: v for k, v in report.items() if k not in ("seal", "approval")}
        if digest(body) != report.get("seal"):
            raise ValueError("Report changed.")
    _receipts(report, state, ready)
    return report


def _receipts(report, state, ready):
    """Match every reported decision and observation to a dispatched operation."""
    expected = []
    if "baseline" in report:
        baseline = report["baseline"].copy()
        examples = baseline.pop("examples", None)
        expected.append(("baseline", baseline, digest(report["contract"])))
        if "design" in report:
            expected.append(("design", report["design"], None))
        if "prediction" in report:
            expected.append(("predict", report["prediction"], None))
        if examples:
            expected.append(("examples", examples, digest(report["design"])))
    for attempt in report["attempts"]:
        expected.append(("prepare", attempt["proposal"], None))
        if "checks" in attempt:
            expected.append(("checks", attempt["checks"], digest(attempt["candidate"]["digest"])))
        if "diagnostics" in attempt:
            expected.append(("diagnose", attempt["diagnostics"], digest(attempt["candidate"]["digest"])))
        if "boundaries" in attempt:
            expected.append(("boundaries", attempt["boundaries"], digest(attempt["candidate"]["digest"])))
        if "domain" in attempt:
            expected.append(("domain", attempt["domain"], None))
        if "objection" in attempt:
            expected.append(("review", attempt["objection"], None))
        if "challenge" in attempt:
            expected.append(("challenge", attempt["challenge"], None))
        if "reproduction" in attempt:
            inputs = [attempt["candidate"]["digest"], attempt["challenge"]]
            expected.append(("reproduce", attempt["reproduction"], digest(inputs)))
        if "review" in attempt:
            expected.append(("review", attempt["review"], None))
    seen = []
    for event in state["events"]:
        name = event["request"]["operation"]
        value = event["result"]
        if name in ("prepare", "review", "design", "predict", "challenge", "domain"):
            if not value.get("decision"):
                continue
            seen.append((name, value["decision"], None))
        else:
            seen.append((name, value, event["request"]["inputs"]))
    if (seen[:len(expected)] != expected or (ready and (
            seen != expected or state["pending"] or not seen or seen[-1][0] != "review"
            or seen[-1][1].get("approved") is not True
            or not probes.accepted(report["attempts"][-1], report["contract"])))):
        raise ValueError("Missing or inconsistent delivery receipts.")


async def deliver(root: Path, goal: str, folder: Path, access: Access, *, allow_tests=False,
                  acceptance: Path | None = None, scope=None, tests=None, fallback=None,
                  max_turns=12, max_candidates=3, timeout=300, retry=True, resume=False,
                  pause_after_baseline=False, discover=False, fixtures=(), omit_other_data=False, regression=None):
    """Prepare a reviewable change in folder. No in-place writes or arbitrary commands."""
    if not allow_tests:
        raise ValueError("Explicit permission to run trusted tests is required.")
    if discover and acceptance:
        raise ValueError("Use either external acceptance tests or discovery.")
    _text(goal, 8192)
    _check_paths(root, folder, acceptance, regression)
    if any(type(value) is not int or not low <= value <= high for value, low, high in
           ((max_turns, 2, 24), (max_candidates, 1, 5), (timeout, 1, 1800))):
        raise ValueError("Select 2..24 turns, 1..5 candidates and 1..1800 seconds.")
    routes = [access] if fallback is None else [access, fallback]
    if (any(not r.config.supports_tools for r in routes)
            or len({digest(r.label) for r in routes}) != len(routes)):
        raise ValueError("Select distinct tool-capable models.")
    snap = snapshot(root, scope, fixtures)
    suite_options = {"omit_other_data": omit_other_data, "regression": regression}
    suites = Suites.capture(snap, tests, acceptance, **suite_options)
    contract = {"protocol": 3, "goal": goal, "snapshot": snap.digest, "project": location(snap.root),
                "head": snap.head, "scope": None if snap.auto else list(snap.allowed),
                "routes": [r.label for r in routes], **suites.identity,
                "max_turns": max_turns, "max_tools": 24, "max_candidates": max_candidates,
                "timeout": timeout, "retry": retry, "discover": discover}
    with locked(folder, create=not resume):
        journal = Journal(folder, contract, resume=resume)
        if resume and ((folder / "cancel").exists() or (folder / "writeback.json").exists()):
            raise ValueError("This run cannot resume. Inspect --status for the last receipt.")
        if resume and (folder / "report.json").exists():
            previous = load_report(folder)
            if previous["status"] == "ready_for_review":
                from .accept import _guard
                _guard(folder, previous)
            if previous["status"] != "paused":
                return previous
            (folder / "report.json").unlink()
        task = Delivery(journal, snap, suites, routes)
        try:
            status = await task.run(pause_after_baseline)
            journal.guard()
            fresh = snapshot(root, scope, fixtures)
            if (fresh.digest != snap.digest or location(root) != contract["project"]
                    or Suites.capture(fresh, tests, acceptance, **suite_options).identity != suites.identity):
                status = "stale_project"
            journal.guard()
        except Stopped as stop:
            status = str(stop)
        journal.state["spent_ms"] = journal.elapsed
        journal.save()
        report = task.report
        report.update(status=status, metrics=metrics(journal.state), checkpoint=digest(journal.state))
        report["seal"] = digest(report)
        if status == "ready_for_review":
            candidate = report["attempts"][-1]["candidate"]
            report["approval"] = digest(report)
            write(folder / "candidate.json", candidate)
            path = folder / "candidate.patch"
            if path.exists():
                if path.is_symlink() or path.read_bytes() != candidate["diff"].encode():
                    raise ValueError("Unexpected existing patch.")
            else:
                with path.open("x", encoding="utf-8", newline="") as out:
                    out.write(candidate["diff"])
        write(folder / "report.json", report)
        return report
