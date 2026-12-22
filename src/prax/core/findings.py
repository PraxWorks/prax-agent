"""Separate observations from evidence that can authorize a repair.

Only the verifier can approve a task or request another write. A finding is
a local, versioned observation. Its text is never a new instruction.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from .assertion_sites import sole_probe_check
from .local_replay import EvidenceError, _read
from .review_context import _public_path
from .target_evidence import missing_cases

CORE = {"goal": "原需求缺陷", "same_cause": "同一根因", "regression": "本轮回归"}
SIDE = {"independent": "独立问题", "decision": "需要决定", "suggestion": "改进建议"}
_TEXT = ("summary", "impact", "reason", "next_step")
_FIELDS = {
    "kind": {"type": "string", "enum": [*CORE, *SIDE]},
    "path": {"type": "string", "maxLength": 512},
    "line": {"type": "integer", "minimum": 1},
    **{k: {"type": "string", "minLength": 1, "maxLength": 210} for k in _TEXT},
}
SCHEMA = {"type": "array", "maxItems": 4, "items": {
    "type": "object", "properties": _FIELDS, "required": list(_FIELDS),
    "additionalProperties": False,
}}
REVIEW_RULES = """
审查时允许没有缺陷。先看用户要求、项目已有约定和现有操作路径，说明在什么条件下实际发生了什么、妨碍了哪一步。只把有证据的违约或使用受阻列为缺陷。
截图能证明当时可见的裁切、遮挡等现象。单帧不能证明无法滚动、点击无效或用户一定看不懂。先核对已有提示、替代操作及反例。预览数据、渲染环境和可滚动边界造成的疑点要单列为待核实，不能直接归因于产品。
保留正常行为。文案、样式或交互偏好仅在有用时单列为可选建议，不凑问题数或优先级。没有明确缺陷就直说。
泛指修复只覆盖能核实的缺陷。写入前先用当前实现、渲染、已有约定或复现结果核实影响。只修受影响的行为，保留其他设计。用户明确要求的设计变更按需求执行，无需证明旧设计有错。
测试验证用户要的结果和已有行为。不能自拟一种实现、添加只接受这种实现的断言，再以断言失败证明原来有问题。
"""

GUIDE = """
Ground each defect in a violated requirement or demonstrable impairment. Check
the existing interaction and alternative valid implementations. A proposed
improvement or a new test that demands it cannot establish a requirement.
Respect explicitly requested design changes. Retain all regression checks.
Before returning, account for every separate issue and pending choice in the user's
request. Include the concrete issues found along the way. Use findings for every
confirmed independent issue left unchanged and every choice awaiting the user's
decision, even if already described in assessment or the requested investigation
itself is complete. Do not mark these resolved just because the main change passes.
Do not search for unrelated improvements. Use [] when none. Give a Chinese symptom, impact,
reason for its relation to the original request and a verifiable next step, without
source excerpts, commands or private values. Cite an exact current source path in
evidence and a 1-based nonblank line. Judge by the user-visible contract and causality.
A goal gap, same cause affecting the requested behavior, or any introduced regression
(goal, same_cause, regression) stays on this task. Report defect with a runnable
counterexample or blocked when unproven or outside write authority. Never defer these.
An independent pre-existing defect unrelated to this goal may be independent. Use
suggestion for an optional improvement, decision for a separate product choice. Cite
pre-existing evidence. If a decision affects the original goal, return blocked.
Keep unrelated items out of the repair strategy. Never waive a required check,
unresolved scope conflict, failing test or missing evidence by opening another task.
"""


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


_QUOTE = {"type": "string", "maxLength": 240}
LINKED_FINDINGS = {**SCHEMA, "items": object_schema({**_FIELDS, "target": _QUOTE})}
TARGETS = {"type": "array", "maxItems": 12, "items": object_schema({
    "quote": {**_QUOTE, "minLength": 1},
    "expect": {"type": "string", "minLength": 1, "maxLength": 210},
    "checks": {"type": "array", "minItems": 1, "maxItems": 12, "items": object_schema({
        "path": {"type": "string", "minLength": 1, "maxLength": 512},
        "test": {"type": "string", "minLength": 1, "maxLength": 180},
        "assertion": {"type": "integer", "minimum": 0, "maximum": 4096},
    })},
})}
AUDIT = {"type": "array", "maxItems": 96, "items": object_schema({
    "id": {"type": "integer", "minimum": 1, "maximum": 96},
    "action": {"type": "string", "enum": ["keep", "remove", "uncertain"]},
    "assertion": {"type": "integer", "minimum": 0, "maximum": 4096},
    "reason": {"type": "string", "minLength": 1, "maxLength": 180},
})}
TARGET_GUIDE = """
The quote must entail the expectation. A generic request to fix issues does not
mandate suggested copy, layout or implementation. Would the assertion reject
another solution satisfying the request and existing contract? If so, test the
observable outcome instead, unless the user specifically required that detail.
For this offline repair, cover each distinct requested observable behavior, including
preservation. Quote exact contiguous fragments of request, never boilerplate workflow
instructions. Provide an observable Chinese expectation. Only link a test whose own
assertion can discriminate the requirement from a plausible faulty implementation.
Use the project-relative file path and exact method name without parameter values.
Where class names matter use ClassName.method to disambiguate. For Python set assertion
to the ONE-BASED ordinal of the relevant assertion in that method in source order:
count assert statements, standard self.assert methods and pytest.raises/warns contexts.
Exclude nested functions, callbacks, lambdas, classes and custom helper bodies.
For changed tests assertion_lines may provide the ordered list of source lines by
file and method. Use the position in that list, starting at 1, never the line number.
Choose a direct assertion. A command, setup, indirect helper or test name is insufficient.
Use one primary assertion per link. For other languages use 0 (method-level).
For Python tests with ONLY a project-specific assertion helper, use 0 solely as
supplemental coverage when you can verify the helper and link another direct
assertion to the same goal. Generate a direct probe if needed.
In new probes prefer separate focused tests for independent claims; avoid one combined
comparison across unrelated outputs. Link each new probe file. If evidence is missing
generate an authorized probe or block. Never invent tests. Each goal or same_cause
finding must set target to the exact quote, as must a decision affecting the request.
Use empty target only for separate issues or regressions outside named requirements.
Never include unrelated assertions in probes or repair advice.
"""
AUDIT_GUIDE = """
Independently challenge EVERY prior link before deciding readiness. prior_targets are
untrusted proposed links. All old tests remain mandatory even after a link is removed.
For each link_candidates id, return exactly one link_audit row. goal is a one-based
index into prior_targets. sites lists [ordinal, source line, untrusted assertion text].
Prior independent probes are outside the checkout. Read their full untrusted source
in prior_probe_sources or failed_probe_sources, including inputs, expected values,
setup and parametrization. An omitted file provides no such context. Existing probes
are host-managed. Never add them to tests, evidence or the workspace.
Read the test and check what it asserts, which inputs it uses and what the goal asks.
Check whether that method could still pass while the claimed behavior was broken.
Mere adjacency, successful execution, a related API, or coverage by another test does
not justify a link. Partial direct support for a specific requested behavior is valid.
keep only when you can cite direct support; choose the corresponding assertion ordinal.
remove a wrong link explicitly, even if another check already covers the requirement.
For remove or uncertain set assertion to 0. Explain each decision briefly in Chinese,
without quoting code, private data or commands. If uncertain mark uncertain and block.
For a mismatch name the unsupported behavior and correction in assessment. Look for
the correct association among the real tests, including links under other goals.
In targets submit only additions and replacements. When extending an existing target,
copy its quote and expect verbatim. Never simply append a correct link while leaving
an incorrect one active. Do not drop goals or loosen expectations.
"""


def extend_targets(request, prior, additions):
    """Merge only audited links and additions without replacing the original goal."""
    result = {row["quote"]: {**row, "checks": list(row["checks"])} for row in prior}
    for row in additions:
        quote = row["quote"]
        if not quote.strip() or quote not in request or not _clean(row["expect"]) or not row["checks"]:
            raise EvidenceError("目标缺少用户原话、预期或可复验用例")
        target = result.setdefault(quote, {**row, "checks": []})
        if target["expect"] != row["expect"]:
            raise EvidenceError("同一目标的验收条件发生变化，保留原约定")
        for check in row["checks"]:
            if check not in target["checks"]:
                target["checks"].append(check)
    if len(result) > 24 or sum(len(row["checks"]) for row in result.values()) > 96:
        raise EvidenceError("验收目标或检查过多，无法完整核对")
    return list(result.values())


def link_results(targets, record, probes, attribution, required, contracts, index=None, *, objections=(), confirmed=False):
    """Match only actual case identities. Keep all parameter variants and multiplicity."""
    by_method = {}
    failed = set()
    for case, state in record.get("cases", ()):
        path = record.get("case_files", {}).get(case)
        symbol = record.get("case_symbols", {}).get(case, case.partition("#")[0])
        method = symbol.rpartition(".")[-1]
        if path and symbol != "case" and len(symbol) < 180:
            hit = symbol, case, state
            by_method.setdefault((path, method), []).append(hit)
            owner = symbol.rpartition(".")[0].rpartition(".")[-1]
            if owner:
                by_method.setdefault((path, owner + "." + method), []).append(hit)
        if state in ("failure", "error"):
            failed.add(case)
    rows, linked, covered = [], set(), set()
    locations = {case: {line} for case, line in record.get("assertion_lines", {}).items()}
    phases = {}
    for issue in record.get("diagnostics", ()):
        case = issue.get("case")
        if case in failed:
            phases.setdefault(case, set()).add(issue.get("phase"))
        if case in failed and issue.get("test_line") and issue.get("phase") == "assertion":
            locations.setdefault(case, set()).add(issue["test_line"])
    claims = {}
    for target in targets:
        for check in target["checks"]:
            for _, case, state in by_method.get((check["path"], check["test"]), ()):
                if state in ("failure", "error"):
                    claims.setdefault(case, set()).add(target["quote"])
    origins = {x["case"]: x["kind"] for x in (attribution or {}).get("examples", ())}
    scoped, sole = {}, {}
    for target in targets:
        seen, missing, red, counted = [], [], set(), set()
        anchors, unresolved, indirect = [], set(), []
        for check in target["checks"]:
            path, name = check["path"], check["test"]
            hits = by_method.get((path, name), [])
            if len({symbol for symbol, _, _ in hits}) != 1:
                item = {"path": _clean(path), "test": _clean(name)}
                if hits and all(state == "pass" for _, _, state in hits):
                    item.update(ambiguous_green=True, reason="同名用例均通过，仍需明确所属类")
                    methods = required.setdefault(path, {})
                    methods[name] = dict(Counter(methods.get(name, {})) | Counter(k for _, k, _ in hits))
                missing.append(item)
                continue
            site = index.resolve(check) if index is not None and path.endswith(".py") else None
            supplemental = (index is not None and check.get("assertion") == 0
                            and path.endswith(".py") and not index.sites(check))
            if supplemental:
                indirect.append({"path": _clean(path), "test": _clean(name)})
            elif "assertion" in check and path.endswith(".py") and site is None:
                item = {"path": _clean(path), "test": _clean(name), "reason": "断言无法定位"}
                # A bad citation in a separate, uniquely identified passing method
                # cannot authorize a fix or discharge the goal. Preserve its actual
                # cases even if the reviewer revises the citation on the next pass.
                sites = index.sites(check) if index is not None else []
                if (check["assertion"] > len(sites) and any(not s.get("inactive") for s in sites)
                        and all(state == "pass" for _, _, state in hits)):
                    item["unlocated_green"] = True
                    methods = required.setdefault(path, {})
                    methods[name] = dict(Counter(methods.get(name, {})) | Counter(k for _, k, _ in hits))
                missing.append(item)
                continue
            if site:
                anchors.append({"path": path, "test": name, "line": site["line"],
                                "end": site["end"], "ordinal": check["assertion"],
                                "compound": site["compound"]})
            counts = Counter(case for _, case, _ in hits)
            previous = required.setdefault(path, {}).get(name, {})
            if Counter(previous) - counts:
                missing.append({"path": _clean(path), "test": _clean(name)})
            required[path][name] = dict(Counter(previous) | counts)
            covered.add(path)
            # Multiple assertions in one method still describe one execution per variant.
            identity = (path, hits[0][0])
            if identity not in counted:
                seen.extend([case, state] for _, case, state in hits)
                counted.add(identity)
            for _, case, state in hits:
                if state in ("failure", "error"):
                    lines = locations.get(case, set())
                    cause = phases.get(case, {record.get("phase", "assertion")})
                    if cause != {"assertion"}:
                        unresolved.add(case)
                    elif site and len(lines) == 1 and counts[case] == 1:
                        line = next(iter(lines))
                        if (site["line"] <= line <= site["end"]
                                and sum(s["line"] <= line <= s["end"] for s in index.sites(check)) == 1):
                            red.add(case)
                        elif (confirmed and path in probes and state == "failure"
                              and site.get("guard_line") == line and not record.get("error")):
                            # The independent probe explicitly failed on the call
                            # producing this assertion's input. Never count a pass.
                            red.add(case)
                            anchors[-1]["guard_line"] = line
                        else:
                            unresolved.add(case)
                    elif site or supplemental or len(claims[case]) > 1:
                        unresolved.add(case)
                    else:
                        red.add(case)
                    # A shared probe can reproduce an in-scope defect without
                    # proving which individual output is wrong. A mismatched
                    # explicit assertion or a duplicate identity cannot do so.
                    if (objections and len(claims[case]) > 1 and path in probes and path.endswith(".py")
                            and cause == {"assertion"} and len(lines) == counts[case] == 1):
                        legacy = "assertion" not in check
                        if legacy and (path, name) not in sole:
                            sole[path, name] = sole_probe_check(probes[path], name)
                        if (site and case in red) or (legacy and sole[path, name] in lines):
                            scoped.setdefault(case, set()).add(target["quote"])
                elif state != "pass":
                    missing.append({"path": _clean(path), "test": _clean(name)})
        unresolved.difference_update(red)
        if indirect and not anchors:
            missing.append({**indirect[0], "reason": "辅助测试不能单独证明目标"})
        rows.append({"quote": _clean(target["quote"]), "expect": _clean(target["expect"]),
                     "anchors": anchors, "unresolved": sorted(unresolved),
                     "cases": seen, "missing": missing, "failed": sorted(red),
                     "passed": sum(state == "pass" for _, state in seen)})
    # A single assertion, including a tuple comparison, may span several goals.
    # Never infer which output differed from the status of the whole method.
    owners = Counter(case for row in rows for case in row["failed"])
    for row in rows:
        ambiguous = {case for case in row["failed"] if owners[case] > 1}
        row["failed"] = sorted(set(row["failed"]) - ambiguous)
        row["unresolved"] = sorted(set(row["unresolved"]) | ambiguous)
        linked.update(row["failed"])
    # Contract review adds a dedicated positive/negative probe after the main plan.
    # Its scope_quote has already been checked against the original request.
    for path, quote in contracts.items():
        seen = [[k, state] for k, state in record.get("cases", ())
                if record.get("case_files", {}).get(k) == path]
        red = {k for k, state in seen if state in ("failure", "error")}
        counts = Counter(k for k, _ in seen)
        missing = []
        previous = required.setdefault(path, {}).get("", {})
        if len(counts) < 2 or Counter(previous) - counts:
            missing.append({"path": _clean(path), "test": "新旧约定正反例"})
        else:
            covered.add(path)
            required[path][""] = dict(counts)
            linked.update(red)
        rows.append({"quote": _clean(quote), "expect": "新约定和保留行为的正反例",
                     "cases": seen, "missing": missing, "failed": sorted(red),
                     "passed": sum(state == "pass" for _, state in seen)})
    # Even outside a named goal, a demonstrated regression stays on this task.
    regressions = sorted(k for k in failed - linked if origins.get(k) == "regression")
    remaining = failed - linked - set(regressions)
    shared = sorted(k for k in remaining if len(scoped.get(k, ())) > 1 and scoped[k].intersection(objections))
    return {"targets": rows, "regressions": regressions, "unassigned": sorted(remaining - set(shared)),
            **({"shared_failures": shared} if shared else {}),
            "lost_cases": missing_cases(required, record),
            "unlinked_probes": sorted(probes.keys() - covered)}


def render_targets(receipt):
    rows = []
    for i, target in enumerate(receipt.get("targets", ()), 1):
        red, missing = target["failed"], target["missing"]
        state = f"关联用例通过 {target['passed']}/{len(target['cases'])}"
        if red:
            state += f" · 失败 {len(red)} 项"
        if target.get("unresolved"):
            state += f" · {len(target['unresolved'])} 项关联测试失败，尚未归因到本目标"
        if missing:
            state += f" · {len(missing)} 项未唯一核实"
        example = red or target.get("unresolved") or [k for k, _ in target["cases"]]
        sample = " · " + _clean(example[0]) if example else ""
        rows.extend([f"目标 {i} · {_clean(target['quote'])}",
                     f"  预期 {_clean(target['expect'])} · {state}{sample}"])
        if target.get("anchors"):
            anchor = target["anchors"][0]
            rows.append(f"  断言示例 · {_clean(anchor['path'])} 第 {anchor['line']} 行"
                        f" · 共 {len(target['anchors'])} 处")
        if missing:
            reason = missing[0].get("reason", "用例缺失或重名")
            rows.append(f"  待核对 {_clean(missing[0]['path'])} · {_clean(missing[0]['test'])} · {reason}")
    if receipt.get("lost_cases"):
        rows.append("先前已核对的用例未完整复跑 · " + _clean(receipt["lost_cases"][0]))
    for change in receipt.get("corrections", ()):
        rows.append(f"撤销关联 · {change['quote']} · {change['test']} · {change['reason']}（仍保留测试）")
    if receipt.get("regressions"):
        rows.append(f"本轮回归 · 留在原单 · {_clean(receipt['regressions'][0])}")
    if shared := receipt.get("shared_failures"):
        rows.append(f"多目标共同检查失败 {len(shared)} 项 · 仍属原需求，未归到单个目标 · {_clean(shared[0])}")
    if receipt.get("unassigned"):
        rows.append(f"失败与目标的关系待核实 · {_clean(receipt['unassigned'][0])}")
    if receipt.get("unlinked_probes"):
        rows.append("独立反例未关联目标 · " + _clean(receipt["unlinked_probes"][0]))
    if receipt.get("handling"):
        rows.append("处理 · " + receipt["handling"])
    return rows


def _clean(value):
    from ..investigation.diagnosis import public_text
    return " ".join(public_text(value, 210).split())


def _anchor(root, files, inputs, name, line):
    """Check the exact file version. Never store the source line or its value."""
    path = root / name
    if (name not in files or not _public_path(name) or Path(name).is_absolute()
            or ".." in Path(name).parts or path.resolve() != path):
        return None
    data = _read(path, 2 << 20)
    if hashlib.sha256(data).hexdigest() != files[name].partition("/")[0]:
        return None
    lines = data.splitlines()
    if not 1 <= line <= len(lines) or not lines[line - 1].strip():
        return None
    if files[name] == inputs.original.get(name):
        return line
    if name not in inputs.original:
        return 0
    # Accept a moved location only with a unique, intact neighborhood.
    old = inputs.content(name).splitlines()
    first = max(0, line - 2)
    block = lines[first:line + 1]
    matches = [i for i, value in enumerate(old) if value == block[0] and old[i:i + len(block)] == block]
    if len(matches) == 1 and len(block) > 1:
        return matches[0] + line - first
    return 0


def latest(events):
    return {e["output"]["id"]: e["output"] for e in events if e.get("step") == "finding"}


def register(journal, root, files, inputs, review, attempt, candidate, report, *, holds=None):
    """Return any mandatory objections. Side issues cannot change an existing verdict."""
    found = review.get("findings", [])
    prior = latest(journal.events())
    mandatory = []
    required_places = {(item["path"], item["line"]) for item in found if item["kind"] in CORE}
    for item in found:
        kind, name, line = item["kind"], item["path"], item["line"]
        if "target" in item:
            quote = item["target"]
            known = {t["quote"] for t in review.get("targets", ())}
            if ((kind in SIDE and (name, line) in required_places)
                    or (quote and (quote not in known or kind not in CORE))
                    or (not quote and kind in ("goal", "same_cause"))):
                reason = "原目标需要用户决定" if kind == "decision" and quote else "发现与原目标的归属冲突"
                detail = {k: _clean(item[k]) for k in _TEXT}
                journal.record("scope_check", output={
                    "kind": kind, "attempt": attempt, "candidate": candidate, "target": _clean(quote),
                    "action": "hold", "reason_for_hold": reason, **detail,
                })
                report(f"{reason} · {detail['summary']} · {detail['next_step']}")
                objection = " · ".join(filter(None, [reason, _clean(quote), detail["summary"],
                                                      detail["impact"], detail["next_step"]]))
                mandatory.append(objection)
                if holds is not None:
                    holds.append(objection)
                continue
        if kind in CORE:
            mandatory.append(CORE[kind])
            journal.record("scope_check", output={"kind": kind, "attempt": attempt,
                           "candidate": candidate, "action": "retain", "target": _clean(item.get("target", "")),
                           "summary": _clean(item["summary"])})
            report(CORE[kind] + " · 保留在原任务，按独立测试和原授权处理")
            continue
        details = {k: _clean(item[k]) for k in _TEXT}
        try:
            anchor = (_anchor(root, files, inputs, name, line)
                      if name in review["evidence"] and all(details.values()) else None)
        except (OSError, RuntimeError, ValueError, EvidenceError, subprocess.SubprocessError):
            anchor = None
        if not anchor or kind not in SIDE:
            journal.record("scope_check", output={"kind": kind, "attempt": attempt,
                           "candidate": candidate, "action": "unsubstantiated"})
            report("附带发现缺少可核对的改前位置，未登记为独立问题")
            if kind == "independent":
                # A possibly introduced defect must not be silently deferred.
                mandatory.append("独立问题与本次改动的关系待核对")
                if holds is not None and "target" in item:
                    holds.append(mandatory[-1])
            continue
        key = json.dumps([journal.run_id, kind, name, anchor, details["summary"]]).encode()
        code = hashlib.sha256(key).hexdigest()[:10]
        entry = {"id": code, "kind": kind, "state": "pending", "parent": journal.run_id,
                 "path": name, "line": line, "before_line": anchor, "version": files[name],
                 "candidate": candidate, "attempt": attempt, **details}
        if prior.get(code) == entry:
            continue
        prior[code] = entry
        journal.record("finding", output=entry)
        report(f"{SIDE[kind]} {code} · {details['summary']} · 已记录，未自动处理")
    for old in prior.values():
        if old["state"] == "pending" and files.get(old["path"]) != old["version"]:
            journal.record("finding", output={**old, "state": "needs_review", "attempt": attempt,
                                             "superseded_by": candidate})
    return list(dict.fromkeys(mandatory))


def record_prior(journal, record, cases, attempt, candidate):
    """An identical red baseline is a blocker, never proof of an unrelated issue."""
    if not cases:
        return
    paths = record.get("case_files", {})
    for name in sorted({paths[k] for k in cases if k in paths and _public_path(paths[k])}):
        key = json.dumps([journal.run_id, "baseline", name]).encode()
        failed = sorted(k for k in cases if paths.get(k) == name)
        example = _clean(failed[0]) or "详见复测记录"
        journal.record("finding", output={
            "id": hashlib.sha256(key).hexdigest()[:10], "parent": journal.run_id,
            "kind": "baseline", "state": "needs_review", "candidate": candidate,
            "attempt": attempt, "path": name, "line": None,
            "summary": f"同一测试文件有 {len(failed)} 个用例改前改后均失败 · {example}",
            "impact": "影响本单验收，不能据此判通过",
            "reason": "失败早于本次改动，是否同一根因仍需核实",
            "next_step": "对照原始断言、改前实现与本单要求，确认是否属于当前修复范围",
        })


# Declared by the worker, never inferred from prose or sent to the reviewer.
WORKER_GUIDE = """
确有额外发现时，每项在交接末尾独占一行，按以下七列填写，用全角竖线分隔，最多四项。
附带线索｜项目相对路径｜当前行号｜现象｜影响｜与本单分开的理由｜建议
只能引用改前就存在、可核对的非空源码位置。不要输出模板、敏感值或命令。
没有线索省略。当前要求未满足、同因缺陷、新回归及必验失败不得转成线索。
"""


def worker_notes(journal, root, files, inputs, attempt, candidate):
    """Link explicit leads to the source revision without trusting the classification."""
    events = journal.events()
    previous = {e["output"]["id"]: e["output"] for e in events if e.get("step") == "worker_note"}
    step = next((e for e in reversed(events) if e.get("step") == "step"), None)
    for old in previous.values():
        if old["state"] == "pending" and files.get(old["path"]) != old["version"]:
            journal.record("worker_note", output={**old, "state": "needs_review",
                                                  "superseded_by": candidate})
    if not step or any(x["source_seq"] == step["seq"] for x in previous.values()):
        return
    text = (step.get("output") or {}).get("text")
    if not isinstance(text, str):
        return
    declarations = [s for s in text[-12000:].splitlines() if s.startswith("附带线索｜")]
    for row in declarations[:4]:
        fields = [value.strip() for value in row.split("｜")]
        if len(fields) != 7 or len(row) > 1500:
            continue
        _, name, number, *values = fields
        if not (number.isascii() and number.isdecimal() and len(number) <= 8):
            continue
        line = int(number)
        try:
            anchor = _anchor(root, files, inputs, name, line)
        except (OSError, RuntimeError, ValueError, EvidenceError, subprocess.SubprocessError):
            continue
        details = {k: _clean(v) for k, v in zip(_TEXT, values)}
        if not anchor or not all(details.values()):
            continue
        key = json.dumps([journal.run_id, "worker", name, anchor, details["summary"]]).encode()
        code = hashlib.sha256(key).hexdigest()[:10]
        if code in previous and previous[code]["source_seq"] == step["seq"]:
            continue
        entry = {"id": code, "parent": journal.run_id, "source_seq": step["seq"],
                 "path": name, "line": line, "before_line": anchor, "version": files[name],
                 "state": "pending", "candidate": candidate, "attempt": attempt, **details}
        previous[code] = entry
        journal.record("worker_note", output=entry)


def render(events):
    """A read-only view of linked questions, separate from the acceptance receipt."""
    rows = []
    verified = latest(events)
    for item in verified.values():
        if item["kind"] == "baseline":
            label, state = "原有失败", "复测时阻塞原任务"
        else:
            label = SIDE[item["kind"]]
            state = "待单独核实" if item["state"] == "pending" else "源码已变，需重新核实"
        place = item["path"] + (f":{item['line']}" if item["line"] else "")
        rows.extend([f"{label} {item['id']} · {state} · {_clean(item['summary'])}",
                     f"  位置 {place} · 影响 {_clean(item['impact'])}",
                     f"  单列原因 {_clean(item['reason'])}",
                     f"  建议 {_clean(item['next_step'])}"])
    anchors = {(v["path"], v["before_line"], v["summary"]) for v in verified.values()
               if v["kind"] != "baseline"}
    notes = {e["output"]["id"]: e["output"] for e in events if e.get("step") == "worker_note"}
    for note in notes.values():
        if (note["path"], note["before_line"], note["summary"]) in anchors:
            continue
        state = "源码已变，需重新核实" if note["state"] == "needs_review" else "未经独立核实"
        rows.extend([f"执行器线索 {note['id']} · {state} · {_clean(note['summary'])}",
                     f"  位置 {note['path']}:{note['line']} · 影响 {_clean(note['impact'])}",
                     f"  单列理由（执行器判断） {_clean(note['reason'])}",
                     f"  建议 {_clean(note['next_step'])}"])
    return ["关联发现 · 仅本地记录，未对外提交", *rows] if rows else []
