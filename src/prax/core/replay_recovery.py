"""Separate a broken test environment from the rest of an offline check."""
from __future__ import annotations

import inspect
import time
from pathlib import Path

from .baseline_diagnosis import diagnostic_report
from .local_replay import EvidenceError
from .orchestrator_loop import VERIFY_FEATURE_FAIL, VerifyResult

_SPLIT = {"collection", "import", "compile", "dependency"}


def _units(paths):
    """Keep tests and probes from the same Maven module together."""
    units = {}
    for path in paths:
        module, marker, _ = ("/" + path).partition("/src/test/java/")
        key = module if marker and path.endswith(".java") else path
        units.setdefault(key, []).append(path)
    return list(units.values())


def _diagnostic_groups(units, slots):
    if len(units) < 2:
        # A diagnostic over the only unit would duplicate the full retry.
        return []
    # Never collapse several units into a duplicate full run. With too few
    # slots the caller can still gather partial evidence, but cannot certify it.
    count = min(len(units), max(2, slots))
    batches = [[] for _ in range(count)]
    for index, unit in enumerate(units):
        batches[index * count // len(units)].extend(unit)
    return batches


def _repair_evidence(red, followup, planned):
    """Two disjoint reports can prove a failure, never successful delivery."""
    green = followup.get("proof", {})
    if (followup["state"] != "pass" or green.get("phase") != "pass" or green.get("exit") != 0
            or red.get("phase") != "assertion" or not diagnostic_report(red)):
        return None
    for part in (red, green):
        cases = part.get("cases", ())
        origins = part.get("case_files", {})
        if (part.get("runner") != "maven" or not part.get("reports") or part.get("baseline")
                or not cases or len(cases) != len(origins) or {k for k, _ in cases} != set(origins)
                or part.get("skipped") or part.get("error")
                or any(s not in ("pass", "failure") for _, s in cases)
                or sum(s == "pass" for _, s in cases) != part.get("pass")
                or sum(s == "failure" for _, s in cases) != part.get("failure")):
            return None
    a, b = red["case_files"], green["case_files"]
    if (green["failure"] or a.keys() & b.keys() or set(a.values()) & set(b.values())
            or set(b.values()) != set(followup["files"]) or set(a.values()) | set(b.values()) != set(planned)):
        return None
    return {**red, "cases": red["cases"] + green["cases"], "case_files": {**a, **b},
            "case_symbols": {**red.get("case_symbols", {}), **green.get("case_symbols", {})},
            "pass": red["pass"] + green["pass"], "reports": red["reports"] + green["reports"],
            "repair_only": True, "baseline": False}


def recover_suites(run, root, snapshot, tests, probes, *, originals, changes,
                   failure, report, record, remaining, limit=5, allow_repair=False):
    """Diagnose in fresh copies. Only a clean replay of the full request can certify it."""
    limit = min(5, limit)
    current = [*tests, *probes]
    planned = list(originals) if originals else current
    if (failure.phase not in _SPLIT and not failure.partial) or not planned or limit < 1 or remaining <= 0:
        raise failure
    end = time.monotonic() + min(90, remaining)
    params = inspect.signature(run).parameters
    entries = []
    calls = 0

    def execute(selected, independent, restore):
        nonlocal calls
        seconds = end - time.monotonic()
        if calls >= limit or seconds <= 0:
            return None
        calls += 1
        options = {}
        if "timeout" in params:
            options["timeout"] = seconds
        if "changed_sources" in params:
            options["changed_sources"] = changes
        if restore:
            options["originals"] = {k: originals[k] for k in selected}
        result = run(root, snapshot, selected, independent, **options)
        if time.monotonic() > end:
            raise EvidenceError("环境恢复验证超时", phase="timeout")
        return result

    def observe(selected, independent, restore):
        names = list(selected) + list(independent)
        group = {"files": names, "baseline": restore}
        try:
            pair = execute(selected, independent, restore)
            if pair is None:
                group["state"] = "deferred"
            else:
                verdict, proof = pair
                group.update(state="pass" if verdict.passed else "failed",
                             summary=verdict.output, proof=proof)
        except EvidenceError as exc:
            if exc.phase not in _SPLIT:
                raise
            group.update(state="blocked", phase=exc.phase, summary=str(exc))
        entries.append(group)
        record(group)
        labels = {"pass": "已通过", "failed": "未通过", "blocked": "仍受阻", "deferred": "预算内未运行"}
        report(("改前测试" if restore else "当前测试") + " · " + labels[group["state"]] +
               " · " + "、".join(Path(n).name for n in names)[:280])

    if failure.partial:
        # Never retry away a known red assertion, or treat the union as a full run.
        proof = failure.partial
        covered = set(proof["case_files"].values())
        record({"state": "failed", "baseline": bool(originals), "files": sorted(covered),
                "summary": str(failure), "proof": proof})
        report(f"保留 {proof['failure']} 项断言失败 · 单独检查尚未运行的模块")
        missing = [p for p in planned if p not in covered]
        observe([p for p in missing if p not in probes],
                {p: probes[p] for p in missing if p in probes}, bool(originals))
        if allow_repair and not originals:
            combined = _repair_evidence(proof, entries[-1], planned)
            if combined:
                detail = (f"补跑已覆盖全部 {len(planned)} 个文件，仍有 {proof['failure']} 项断言失败"
                          " · 仅作为返修证据，修后须完整复跑")
                report(detail)
                return VerifyResult(False, detail, VERIFY_FEATURE_FAIL), combined
        raise EvidenceError(f"{failure} · 补跑模块 · {entries[-1].get('summary', '预算内未运行')}"
                            " · 原失败保留，需复核")

    report("环境检查受阻 · 隔离受影响的测试，继续授权范围内的其余验证")
    # Current implementation and independent probes are still useful evidence
    # even if a pre-edit fixture cannot be collected. They never replace it.
    units = _units(planned)
    needed = 1 if len(units) == 1 else 3
    if originals and limit > needed and len(_units(current)) > 1:
        observe(tests, probes, False)

    groups = _diagnostic_groups(units, limit - calls - 1)
    for group in groups:
        if originals:
            observe(group, {}, True)
        else:
            observe([p for p in group if p not in probes],
                    {p: probes[p] for p in group if p in probes}, False)

    # A blocked baseline group already rules out certification. Spend the
    # unused full-retry slot on current checks in modules that did build.
    if (originals and groups and calls < limit and entries[0].get("phase") == "dependency"
            and not entries[0]["baseline"] and any(g["state"] == "blocked" for g in entries[1:])):
        built = {p for g in entries[1:] if g["state"] == "pass" for p in g["files"]}
        available = [p for unit in _units(current) if built.intersection(unit) for p in unit]
        if set(available) - built:
            observe([p for p in available if p not in probes],
                    {p: probes[p] for p in available if p in probes}, False)

    # Without distinct groups there is just one attempt, always at the
    # original scope. For multiple groups only a full retry can certify them.
    if calls < limit and all(g["state"] == "pass" for g in entries):
        report("分组检查通过 · 按原始范围重新验证，保留全部断言" if groups else
               "按原始范围重试一次，保留全部断言")
        try:
            result = execute(list(originals) if originals else tests, {} if originals else probes,
                             bool(originals))
            if result is not None:
                record({"state": "retried", "baseline": bool(originals), "files": planned,
                        "summary": result[0].output})
                return result
        except EvidenceError as exc:
            if exc.phase not in _SPLIT:
                raise
            record({"state": "blocked", "baseline": bool(originals), "files": planned,
                    "phase": exc.phase, "summary": str(exc)})
            # A second compile failure of the original fixture used to hide
            # all independent probes living in that very same module.
            if originals and not entries and probes and calls < limit and exc.phase == "compile":
                observe(tests, probes, False)
    counts = [sum(e.get("proof", {}).get("pass", 0) for e in entries
                  if e["state"] == "pass" and e["baseline"] == old) for old in (True, False)]
    failed = [e["summary"] for e in entries if e["state"] == "failed"]
    if failed:
        raise EvidenceError(f"{failure} · 分组检查另有失败 · {failed[0]} · 完整验收仍受阻",
                            phase=failure.phase)
    checked = {(e["baseline"], p) for e in entries if e["state"] == "pass" for p in e["files"]}
    blockers = list(dict.fromkeys(Path(p).name for e in entries for p in e["files"]
                                  if (e["baseline"], p) not in checked))
    detail = "、".join(blockers or [Path(p).name for p in planned])[:280]
    passed = "，".join(f"{label}通过 {n} 项" for label, n in zip(("改前", "当前"), counts) if n)
    raise EvidenceError((passed + " · " if passed else "") + f"{failure} · 完整验收仍受阻 · {detail}",
                        phase=failure.phase)
