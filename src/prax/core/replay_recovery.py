"""Separate a broken test environment from the rest of an offline check."""
from __future__ import annotations

import inspect
import time
from pathlib import Path

from .local_replay import EvidenceError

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


def recover_suites(run, root, snapshot, tests, probes, *, originals, changes,
                   failure, report, record, remaining, limit=5):
    """Diagnose in fresh copies. Only a clean replay of the full request can certify it."""
    limit = min(5, limit)
    current = [*tests, *probes]
    planned = list(originals) if originals else current
    if failure.phase not in _SPLIT or not planned or limit < 1 or remaining <= 0:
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
    count = sum(e.get("proof", {}).get("pass", 0) for e in entries if e["state"] == "pass")
    blockers = [Path(p).name for e in entries if e["state"] != "pass" for p in e["files"]]
    detail = "、".join(blockers or [Path(p).name for p in planned])[:280]
    raise EvidenceError(f"{failure} · 分组检查中通过 {count} 项，完整验收仍受阻 · {detail}",
                        phase=failure.phase)
