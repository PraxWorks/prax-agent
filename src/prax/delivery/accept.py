"""Fresh, model-free replay. The caller must approve the full review record to write."""
from pathlib import Path

from . import discovery, probes
from .candidate import apply_candidate, snapshot, verify_candidate
from .journal import Journal, location, locked, read, write
from .runtime import _check_paths, load_report, metrics
from .suites import Suites, compare, unpack
from .worker import _text


def status(folder: Path):
    state = Journal.load(folder)
    result = {"status": "in_progress", "completed": len(state["events"]),
              "pending": state["pending"], "metrics": metrics(state)}
    if (folder / "report.json").exists():
        report = load_report(folder)
        result["status"] = report["status"]
        if ("approval" in report and not (folder / "cancel").exists()
                and not (folder / "writeback.json").exists()):
            _guard(folder, report)
            result["approval"] = report["approval"]
    if (folder / "cancel").exists():
        result["status"] = "cancelled"
        result.pop("approval", None)
    if (folder / "writeback.json").exists():
        result.update(read(folder / "writeback.json"))
    return result


def cancel(folder: Path):
    Journal.load(folder)
    if (folder / "writeback.json").exists():
        raise ValueError("Write-back has already started. Inspect the receipt.")
    # Cooperative cancellation. The running owner checks this between actions.
    write(folder / "cancel", {"cancelled": True})
    return {"status": "cancellation_requested"}


def _result(records):
    return {name: {c.nodeid: c.status for c in unpack(record).cases}
            for name, record in records.items()}


def _guard(folder, report):
    if ((folder / "cancel").exists() or (folder / "writeback.json").exists()
            or report["status"] != "ready_for_review"):
        raise ValueError("This delivery is not available for acceptance.")
    entry = report["attempts"][-1]
    candidate = read(folder / "candidate.json")
    patch = folder / "candidate.patch"
    if (candidate != entry["candidate"] or entry["issues"] or entry["review"]["approved"] is not True
            or compare(report["baseline"], entry["checks"]) or patch.is_symlink() or not patch.is_file()
            or patch.stat().st_size != len(candidate["diff"].encode())
            or patch.read_bytes() != candidate["diff"].encode()):
        raise ValueError("The candidate, review, diff or test evidence is inconsistent.")
    return candidate


async def verify(root: Path, folder: Path, *, allow_tests=False, acceptance=None, approve=None, discover=False,
                 fixtures=(), omit_other_data=False, regression=None):
    """Verify in copies. An explicit digest is the only path to apply_candidate."""
    if not allow_tests:
        raise ValueError("Authorize the fresh test runs with --allow-tests.")
    _check_paths(root, folder, acceptance, regression)
    with locked(folder):
        report = load_report(folder)
        candidate = _guard(folder, report)
        spec = report["contract"]
        if spec.get("discover", False) != discover:
            raise ValueError("Repeat the original --discover permission for API calls.")
        if approve is not None and (approve != report["approval"] or location(root) != spec["project"]):
            raise ValueError("Approval must match the complete review and the original checkout.")
        snap = snapshot(root, spec["scope"], fixtures)
        suite_options = {"omit_other_data": omit_other_data, "regression": regression}
        suites = Suites.capture(snap, spec["tests"], acceptance, **suite_options)
        if (snap.digest != spec["snapshot"] or snap.head != spec["head"]
                or any(suites.identity.get(k) != spec.get(k)
                       for k in ("tests", "acceptance", "fixtures", "omitted_data", "regression"))):
            raise ValueError("Project or acceptance tests changed since review.")
        files = verify_candidate(snap, candidate, candidate["digest"])
        added = {}
        if "design" in report:
            if not discover or not discovery.confirmed(report["design"], report["prediction"], snap.files):
                raise ValueError("Missing consent or conflicting expected results.")
            added["plan"] = report["design"]
        before = await suites.run(snap.files, **added)
        after = await suites.run(files, **added)
        issues = compare(before, after)
        entry = report["attempts"][-1]
        if "public" in after:
            bounds = await probes.boundaries(snap.files, files, suites.tests, candidate["changes"], snap.data)
            if "domain" in entry:
                probes.validate_domain(entry["domain"], snap.files, _text)
            if bounds["issue"] and not probes.excluded(bounds, entry.get("domain", {})):
                issues.append(bounds["issue"])
            if "boundaries" in entry and bounds != entry["boundaries"]:
                issues.append("changed_boundaries")
        if "objection" in entry:
            observed = await probes.reproduce(files, suites.tests, candidate["changes"], snap.data, entry["challenge"])
            if observed != "match":
                issues.append("unconfirmed_objection")
        if _result(before) != _result(report["baseline"]):
            issues.append("changed_baseline")
        if _result(after) != _result(report["attempts"][-1]["checks"]):
            issues.append("changed_results")
        if added and (before["examples"]["observations"] != report["baseline"]["examples"]["observations"]
                      or after["examples"]["observations"] != report["attempts"][-1]["checks"]["examples"]["observations"]):
            issues.append("changed_observations")
        fresh = snapshot(root, spec["scope"], fixtures)
        if (fresh.digest != snap.digest
                or Suites.capture(fresh, spec["tests"], acceptance, **suite_options).identity != suites.identity
                or load_report(folder) != report or _guard(folder, report) != candidate):
            raise ValueError("Delivery inputs changed during verification.")
        result = {"status": "verification_failed" if issues else "verified",
                  "approval": report["approval"], "issues": issues, "baseline": before, "checks": after}
        if issues or approve is None:
            return result
        # A crash during replacement leaves an explicit, non-replayable receipt.
        receipt = folder / "writeback.json"
        write(receipt, {"status": "awaiting_receipt", "approval": approve})
        if (folder / "cancel").exists():
            raise ValueError("Cancellation received before write-back.")
        written = apply_candidate(snap, candidate, candidate["digest"])
        result.update(status="applied", files=written)
        write(receipt, result)
        return result
