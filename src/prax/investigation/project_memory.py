"""Bounded read-only summaries from one project's Prax home. Never fresh evidence."""

from __future__ import annotations

import os
import re
import stat
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .codex import _json
from .evidence import _PRIVATE

_RUN = re.compile(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")
_MAX_BYTES = 2 << 20
_SENSITIVE = re.compile(
    r"Bearer\s+\S|(?:uid|user_?id|template_?id|chatroom_?id|cookie|session_?id|"
    r"chat|message|content|password|api[_ -]?key|authorization|token|secret|令牌|密钥|密码|聊天内容)[\"']?\s*[:=：]\s*\S|"
    r"eyJ[\w-]+\.[\w-]+\.|://[^\s/]+:[^\s/]+@|/(?:Users|home)/|\x60{3}", re.IGNORECASE,
)
_STATES = {
    "completed_no_verify", "executor_error", "harness_error", "max_iterations",
    "answered_unverified", "stuck_no_progress", "unverified", "workspace_changed",
    "acceptance_invalidated", "intent_changed", "approval_unconfigured",
    "pending_approval", "rejected", "unbound_legacy_evidence",
}


@contextmanager
def _directory(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _journal(runs, run_id):
    with _directory(run_id, runs) as folder:
        fd = os.open("journal.jsonl", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_BYTES:
                return
            raw = file.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        return
    for line in raw.splitlines():
        try:
            row = _json(line.decode("utf-8"))
        except (ValueError, RecursionError):
            continue  # A partial final write must not hide earlier steps.
        if isinstance(row, dict) and isinstance(row.get("output"), dict):
            yield row


def _text(value, size=900):
    if not isinstance(value, str) or len(value) > 32768:
        return ""
    clean = "".join(c for c in value if c.isprintable() or c in "\n\t").strip()
    if _PRIVATE.search(clean) or _SENSITIVE.search(clean):
        return ""
    return clean[:size]


def public_update(event):
    """Only retain safe, explicitly public commentary, never tool output or reasoning."""
    item = event.get("item") or {}
    if (event.get("type") != "item.completed" or item.get("type") != "agent_message"
            or item.get("phase") != "commentary"):
        return ""
    for data in (event, item):
        policy = data.get("moderation") or {}
        if not isinstance(policy, dict) or policy.get("display") in ("hide", "block"):
            return ""
    text = _text(item.get("text"), 850)
    if re.search(r"(?:^|[\s`])(?:\$ |(?:sudo|curl|cat|rg|grep|sed|git|zsh|bash)\s+)|/(?:tmp|private|var)/", text):
        return ""
    return text


def _timestamp(value):
    if isinstance(value, str) and re.match(r"^\d{4}-\d\d-\d\d[T ]\d\d:\d\d", value):
        try:
            at = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return (at if at.tzinfo else at.astimezone()).isoformat()
        except (OSError, OverflowError, ValueError):
            pass
    return ""


def _references(items, sources, *, limit=12, with_digest=False):
    if not isinstance(items, (list, dict)):
        return
    for ref in items.values() if isinstance(items, dict) else items:
        if len(sources) >= limit:
            break
        if not isinstance(ref, dict):
            continue
        name, start, end = (ref.get(key) for key in ("path", "start", "end"))
        if not isinstance(name, str) or len(name) > 300 or not name.isprintable() or _text(name) != name:
            continue
        path = Path(name)
        if (path.is_absolute() or "\\" in name or path.as_posix() != name
                or any(x.startswith(".") or x in {"logs", "node_modules", "build", "target", "vendor"}
                       for x in path.parts)
                or path.suffix not in {".py", ".dart", ".java", ".kt", ".go", ".rs", ".js",
                                       ".ts", ".tsx", ".swift", ".md", ".proto", ".sql"}
                or type(start) is not int or type(end) is not int
                or not 1 <= start <= end < start + 28 or end > 500000):
            continue
        entry = {"path": name, "start": start, "end": end}
        if with_digest:
            digest = ref.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                continue
            entry["sha256"] = digest
        sources[(name, start, end)] = entry


def reviewed_locations(home, records, *, limit):
    """Expand only selected local source runs. Never return prior prose or events."""
    refs = {}
    for record in records[:6]:
        run = record.get("run_id", "")
        if not isinstance(run, str) or not _RUN.fullmatch(run) or len(refs) >= limit:
            continue
        try:
            with _directory(home) as root, _directory(".prax", root) as prax, _directory("runs", prax) as runs:
                rows = list(_journal(runs, run))
        except (OSError, ValueError, RecursionError, OverflowError):
            continue
        routes = [r["output"] for r in rows if r.get("step") == "route"]
        if (len(routes) != 1 or routes[0].get("mode") != "analyze"
                or routes[0].get("diagnosis") != "source" or routes[0].get("reference_project")):
            continue
        last = next((r for r in reversed(rows) if r.get("step") == "review"), None)
        if last:
            batch = {}
            _references(last.get("sources"), batch, limit=limit, with_digest=True)
            for key, ref in batch.items():
                if len(refs) >= limit:
                    break
                refs.setdefault(key, ref)
    return list(refs.values())


def _step(output, sources):
    data = output
    raw = output.get("text")
    if isinstance(raw, str):
        if not raw.lstrip().startswith(("{", "[")):
            return _text(raw)
        try:
            data = _json(raw)
        except (ValueError, RecursionError):
            return ""
    if not isinstance(data, dict):
        return ""
    _references(data.get("references"), sources)
    answer, missing = _text(data.get("findings")), _text(data.get("missing"))
    return (answer + "\n尚未核实 · " + missing)[:900] if answer and missing else answer


def brief_context(brief, size=900):
    """Keep the question's answer and caveats when compressing a long public brief."""
    if len(brief) <= size:
        return brief
    head = size // 4
    return brief[:head] + "\n…\n" + brief[-(size - head - 3):]


def _failed_review(plan, checks, decision):
    """A bounded lead for a follow-up. Never import test code, logs or execution instructions."""
    if not plan or not checks or decision.get("verified") is not False:
        return None
    attempt, candidate = checks.get("attempt"), checks.get("candidate")
    if (type(attempt) is not int or attempt < 1 or not isinstance(candidate, str)
            or not re.fullmatch(r"[a-f0-9]{64}", candidate)
            or plan.get("candidate") != candidate or plan.get("attempt") != attempt
            or decision.get("attempt") != attempt):
        return None
    rows, count = checks.get("cases"), checks.get("failure")
    if not isinstance(rows, list) or type(count) is not int or count < 1:
        return None
    failed = [row[0] for row in rows if isinstance(row, list) and len(row) == 2
              and row[1] == "failure" and isinstance(row[0], str)]
    if len(failed) != count:
        return None
    targets = decision.get("targets")
    quotes = [_text(t.get("quote"), 200) for t in targets[:10] if isinstance(t, dict)] if isinstance(targets, list) else []
    return {"failures": count, "assessment": _text(plan.get("assessment"), 500),
            "goals": [q for q in quotes if q],
            "failed_tests": [name for key in failed[:6] if (name := _text(key, 160))]}


def _entry(run_id, rows):
    anchor = datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S").astimezone().isoformat()
    route = None
    state, verified = "interrupted", False
    accepted = False
    summary = answer = ""
    plan = checks = receipt = None
    conclusion = None
    events, linked, reviewed, references = {}, {}, {}, {}
    for row in rows:
        step, output = row.get("step"), row["output"]
        if step == "route":
            if route is not None or output.get("mode") not in ("analyze", "edit", "run", "edit_run", "clarify"):
                return None
            route = output
            summary = _text(route.get("summary"), 180)
        if not route:
            continue
        analyze = route["mode"] == "analyze"
        if step in ("outcome", "acceptance", "conclusion"):
            reason = output.get("status" if step == "acceptance" else "stop_reason")
            positive = output.get("verified") is True
            if analyze:
                verified = positive and reason in (None, "verified")
            else:
                # An executor's success or a summary by itself is not acceptance.
                # Read all three records in order. A later failure invalidates the receipt.
                if step == "acceptance":
                    accepted = positive and reason == "PASS"
                    verified = False
                elif step == "outcome":
                    accepted = accepted and positive and reason == "verified"
                    verified = accepted
                else:
                    verified = verified and positive and output.get("origin") == "acceptance"
                    accepted = verified
            state = "verified" if verified else "unverified"
            if isinstance(reason, str) and reason in _STATES:
                state = reason
            if analyze and step == "conclusion" and output.get("text"):
                brief = _text(output.get("brief"), 10000)
                conclusion = brief_context(brief) if brief else _text(output["text"])
        if not analyze:
            if step == "acceptance_plan":
                plan, checks, receipt = output, None, None
            elif step == "acceptance_tests":
                checks, receipt = output, None
            elif step == "acceptance":
                receipt = _failed_review(plan, checks, output)
            continue
        if step == "question":
            anchor = _timestamp(output.get("anchor")) or anchor
            summary = summary or _text(output.get("request"), 180)
        elif step == "step":
            answer = _step(output, references) or answer
        elif step == "review":
            _references(row.get("sources", output.get("sources")), reviewed)
        elif step == "observations" and isinstance(output.get("events"), list):
            groups = output.get("links")
            group_members = {i for pair in groups if isinstance(pair, list)
                             for i in pair if type(i) is int} if isinstance(groups, list) else set()
            for i, event in enumerate(output["events"]):
                if not isinstance(event, dict):
                    continue
                at, kind = _timestamp(event.get("at")), event.get("kind")
                if at and isinstance(kind, str) and re.fullmatch(r"[a-z][a-z_]{0,47}", kind):
                    events[at, kind] = {"at": at, "kind": kind}
                    if i in group_members:
                        linked[at, kind] = events[at, kind]
    if not route:
        return None
    diagnosis = route.get("diagnosis")
    samples = list(events.values())
    if len(samples) > 32:
        cap = min(len(linked), 24)
        rest = [event for key, event in events.items() if key not in linked]
        keep = min(len(rest), 32 - cap)
        samples = list(linked.values())[-(32 - keep):]
        samples += [rest[i * (len(rest) - 1) // max(1, keep - 1)] for i in range(keep)]
    return {
        "run_id": run_id, "mode": route["mode"], "summary": summary,
        **({"last_review": receipt} if receipt and not verified else {}),
        "diagnosis": diagnosis if diagnosis in ("incident", "source", "client") else "none",
        "anchor": anchor, "state": state, "verified": verified,
        "answer": conclusion if conclusion is not None else answer,
        "events": samples, "sources": list((reviewed | references).values())[:12],
    }


def load_history(home: Path, *, exclude: str = "", limit: int = 120, only: str | None = None) -> list[dict]:
    """Read newest eligible runs first, skipping missing or unsafe journals."""
    entries = []
    if limit <= 0 or os.name != "posix":
        return entries
    try:
        with _directory(home) as root, _directory(".prax", root) as prax, _directory("runs", prax) as runs:
            for name in ([only] if only is not None else sorted(os.listdir(runs), reverse=True)):
                if name == exclude or not _RUN.fullmatch(name):
                    continue
                try:
                    item = _entry(name, _journal(runs, name))
                except (OSError, OverflowError, ValueError):
                    continue
                if item:
                    entries.append(item)
                    if len(entries) >= limit:
                        break
    except OSError:
        pass
    return entries
