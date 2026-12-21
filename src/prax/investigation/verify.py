"""Offline reproduction of report evidence. This does not judge the user's business rule."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .api_runner import encode_scenario
from .evidence import _PRIVATE, Evidence, ReadProject, snapshot
from .replay import (
    Replay,
    RunPython,
    RunScenario,
    inputs_digest,
    reconcile,
    request_key,
)
from .runner import _MAX_OUTPUT, validate_flow

_FIELDS = {"schema", "goal", "snapshot", "status", "gaps", "observations", "finding", "trace", "model", "metrics"}
_INVALID = "Invalid or unsupported investigation report."
_APPROVAL = "Explicit approval required for each reported execution mode."
_ERRORS = (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError)


def _receipt(replay, row):
    path, tool = row["path"], row["tool"]
    required = {"tool", "path", "run_id"}
    if (path not in replay.evidence.read or not path.endswith(".py")
            or len(replay.receipts) >= 4 or row["run_id"] != f"r{len(replay.receipts) + 1}"):
        raise ValueError
    if tool == RunScenario.name:
        required.add("scenario")
        if _PRIVATE.search(encode_scenario(row["scenario"]).decode()):
            raise ValueError
        if "flow" in row:
            if "error" in row:
                raise ValueError
            validate_flow(row["flow"], len(row["scenario"]["steps"]), replay.evidence.read[path])
            required.add("flow")
    elif tool != RunPython.name:
        raise ValueError
    if "error" in row:
        if row.keys() != required | {"error"} or not isinstance(row["error"], str) or not row["error"]:
            raise ValueError
    else:
        if (row.keys() != required | {"exit_code", "stdout"} or type(row["exit_code"]) is not int
                or not 0 <= row["exit_code"] <= 255 or not isinstance(row["stdout"], str)
                or len(row["stdout"].encode()) > _MAX_OUTPUT or _PRIVATE.search(row["stdout"])
                or any(not c.isprintable() and c not in "\r\n\t" for c in row["stdout"])):
            raise ValueError
    key = request_key(path, row.get("scenario"))
    if key in replay.receipts:
        raise ValueError
    replay.receipts[key] = row


def _draft(replay, assessment):
    """Strip host-derived fields only after checking the citation was available at that turn."""
    if (assessment.keys() != {"finding", "status", "gaps"}
            or assessment["status"] not in ("passed", "failed", "unverified")
            or not isinstance(assessment["gaps"], list)
            or any(not isinstance(g, str) or not g.strip() for g in assessment["gaps"])):
        raise ValueError
    finding = assessment["finding"]
    if finding is None:
        return assessment
    if (finding.keys() != {"run_id", "path", "source", "quote", "explanation", "lines", "line", "output"}
            or not isinstance(finding["quote"], str) or not isinstance(finding["explanation"], str)
            or type(finding["line"]) is not int or not isinstance(finding["output"], list)
            or any(not isinstance(v, str) for v in finding["output"])
            or not isinstance(finding["lines"], list) or any(type(n) is not int for n in finding["lines"])
            or finding["source"] not in replay.evidence.read or not finding["source"].endswith(".md")
            or not any(r["run_id"] == finding["run_id"] and r["path"] == finding["path"]
                       and r.get("exit_code") == 0 for r in replay.receipts.values())):
        raise ValueError
    return assessment | {"finding": {k: v for k, v in finding.items() if k not in ("line", "output")}}


async def _inspect(replay, report):
    """Validate both stages completely before starting any child process."""
    reader = ReadProject(replay.evidence)
    trace = iter(report["trace"])
    assessments = []
    actions = 0
    corrected = False
    for stage in ("investigate", "review"):
        if next(trace, None) != {"stage": stage}:
            raise ValueError
        for row in trace:
            if row == {"correction": "invalid_finding"} and not corrected:
                # The one correction turn has no tools and must end in an assessment.
                corrected = True
                row = next(trace, {})
                if row.keys() != {"assessment"}:
                    raise ValueError
            if row.keys() == {"assessment"}:
                if not any(r.get("exit_code") == 0 for r in replay.receipts.values()):
                    raise ValueError
                assessment = row["assessment"]
                assessments.append((assessment, _draft(replay, assessment)))
                break
            actions += 1
            if row.keys() == {"tool", "paths"} and row["tool"] == reader.name:
                params = {"paths": row["paths"]}
                reader.validate_params(params)
                if (await reader.execute(params)).is_error:
                    raise ValueError
            else:
                _receipt(replay, row)
        else:
            raise ValueError
    if list(trace) or actions > 24:
        raise ValueError
    final = {k: report[k] for k in ("status", "gaps", "finding")}
    _draft(replay, final)
    # Replay.assess derives line numbers and output from the frozen files and receipts.
    try:
        checked = [replay.assess(json.dumps(draft)) for _, draft in assessments]
    except (ValueError, KeyError, TypeError):
        return False
    if checked != [recorded for recorded, _ in assessments]:
        return False
    return reconcile(*checked) == (final["status"], final["gaps"], final["finding"])


async def verify_report(root: Path, report: dict, *, allow_python: bool = False,
                        allow_api: bool = False, trace_api: bool = False, match_stdlib: bool = False) -> dict:
    """Check an approved snapshot and reproduce only the successful run cited in the finding."""
    if (any(type(v) is not bool for v in (allow_python, allow_api, trace_api))
            or not (allow_python or allow_api) or (trace_api and not allow_api)):
        raise ValueError(_APPROVAL)
    try:
        # Detach the plan from caller-owned mutable containers before any await.
        data = json.loads(json.dumps(report, allow_nan=False))
        bound = data["schema"] == "prax-investigation-v2"
        required = _FIELDS | {"inputs_sha256"} if bound else _FIELDS
        if (data != report or data.keys() - {"unchanged"} != required
                or (not bound and data["schema"] != "prax-investigation-v1")
                or data.get("unchanged", True) is not True
                or not data["goal"].strip() or len(data["goal"]) > 8000
                or not isinstance(data["model"], str) or not isinstance(data["metrics"], dict)
                or not re.fullmatch("[0-9a-f]{64}", data["snapshot"])
                or not isinstance(data["finding"], dict) or data["observations"] != []
                or not isinstance(data["trace"], list) or not 6 <= len(data["trace"]) <= 29):
            raise ValueError
        modes = {row.get("tool") for row in data["trace"]}
        if bound and data["inputs_sha256"] != inputs_digest(data["trace"]):
            raise ValueError
    except _ERRORS:
        raise ValueError(_INVALID) from None
    if ((RunPython.name in modes and not allow_python) or (RunScenario.name in modes and not allow_api)
            or (not trace_api and any("flow" in r for r in data["trace"]))):
        raise ValueError(_APPROVAL)
    try:
        files, digest = snapshot(root, match_stdlib=match_stdlib)
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        raise ValueError("Cannot read the project snapshot.") from None

    checks = {"snapshot": digest == data["snapshot"], "evidence": False,
              "reproduced": False, "unchanged": False}
    if checks["snapshot"]:
        evidence = Evidence(files)
        recorded = Replay(evidence, scripts=False, api=False)
        try:
            checks["evidence"] = await _inspect(recorded, data)
        except _ERRORS:
            raise ValueError(_INVALID) from None
        if checks["evidence"]:
            cited, = [r for r in recorded.receipts.values() if r["run_id"] == data["finding"]["run_id"]]
            # A fresh cache ensures the comparison cannot reuse the submitted stdout.
            fresh = Replay(evidence, scripts=allow_python, api=allow_api, trace_api="flow" in cited)
            result = await fresh.measure(cited["path"], cited.get("scenario"))
            measured = json.loads(result.content)
            checks["reproduced"] = (
                not result.is_error and measured["stdout"] == cited["stdout"]
                and json.dumps(measured.get("flow"), sort_keys=True) == json.dumps(cited.get("flow"), sort_keys=True)
            )
        try:
            checks["unchanged"] = snapshot(root, match_stdlib=match_stdlib)[1] == digest
        except (OSError, ValueError, RecursionError):
            pass
    return {"verified": all(checks.values()), "checks": checks, "inputs_bound": bound}
