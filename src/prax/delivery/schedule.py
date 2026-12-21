"""Manual, weekly authorization for a local brief. No timer or delivery channel."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import brief, journal, providers
from .worker import Access

_WEEK = timedelta(weeks=1)


@dataclass(frozen=True)
class Request:
    template: Path
    reports: tuple[Path, ...]
    output: Path
    goal: str

    def scope(self) -> dict:
        def name(path):
            return str(path.parent.resolve() / path.name)

        return {"template": name(self.template), "reports": [name(p) for p in self.reports],
                "output": name(self.output), "goal": self.goal}


def _time(value: str, zone: ZoneInfo) -> datetime:
    local = datetime.fromisoformat(value)
    if local.tzinfo or local.isoformat(timespec="minutes") != value:
        raise ValueError("Expected a local time in YYYY-MM-DDTHH:MM format.")
    result = local.replace(tzinfo=zone)
    if result.utcoffset() != result.replace(fold=1).utcoffset():
        raise ValueError("Choose an unambiguous local time outside a daylight saving transition.")
    return result


def _clock(plan, now):
    zone = ZoneInfo(plan["timezone"])
    start, end = _time(plan["start"], zone), _time(plan["until"], zone)
    instant = now or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        raise ValueError("An aware clock is required.")
    local = instant.astimezone(zone)
    # Subtract in local wall time. A week crossing a DST change is not always 168 hours.
    return start, end, local, (local - start) // _WEEK


def _save(folder, plan):
    journal.write(folder / "plan.json", {"plan": plan, "sha256": journal.digest(plan)})


def _load(folder):
    record = journal.read(folder / "plan.json")
    plan = record.get("plan")
    if (folder.is_symlink() or not isinstance(plan, dict) or record.get("sha256") != journal.digest(plan)
            or plan.get("schema") != "prax-weekly-brief-v1" or plan.get("location") != journal.location(folder)):
        raise ValueError("The weekly plan was changed or moved.")
    return plan


def _status(plan, now):
    if plan["pending"]:
        return "awaiting_receipt"
    if plan["status"] == "revoked":
        return "revoked"
    _, end, local, slot = _clock(plan, now)
    if local >= end:
        return "expired"
    if plan["status"] != "active":
        return plan["status"]
    approval = plan["approval"]
    if slot < approval["first"]:
        return "not_due"
    if approval["mode"] == "once" and slot > approval["first"]:
        return "expired"
    if slot <= plan["last"]:
        return "already_run"
    return "due"


def propose(folder: Path, request: Request, *, start: str, until: str, zone: str) -> dict:
    """Save a to-do only. Do not open the reports or contact a provider."""
    try:
        tz = ZoneInfo(zone)
    except ZoneInfoNotFoundError:
        raise ValueError("Use an IANA time zone such as Asia/Shanghai.") from None
    if _time(start, tz) >= _time(until, tz):
        raise ValueError("The weekly plan must end after its first trigger.")
    with journal.locked(folder, create=True):
        plan = {"schema": "prax-weekly-brief-v1", "id": secrets.token_hex(12),
                "location": journal.location(folder), "start": start, "until": until, "timezone": zone,
                "scope": request.scope(), "approval": None, "status": "todo", "pending": None,
                "last": -1, "history": []}
        _save(folder, plan)
        return plan


def show(folder: Path, *, now: datetime | None = None) -> dict:
    plan = _load(folder)
    return {**plan, "status": _status(plan, now)}


def revoke(folder: Path) -> dict:
    with journal.locked(folder):
        plan = _load(folder)
        if plan["status"] != "revoked":
            plan.update(approval=None, status="revoked")
            plan["history"].append({"event": "revoked"})
            _save(folder, plan)
        return plan


def grant(folder: Path, request: Request, access: Access, mode: str, *, now: datetime | None = None) -> dict:
    """Explicitly bind this revision to one occurrence or all remaining occurrences."""
    if mode not in ("once", "every"):
        raise ValueError("Choose once or every.")
    with journal.locked(folder):
        plan = _load(folder)
        start, end, local, slot = _clock(plan, now)
        first = max(0, slot, plan["last"] + 1)
        if plan["pending"] or local >= end or start + first * _WEEK >= end:
            raise ValueError("No remaining occurrence or an earlier dispatch awaits its receipt.")
        scope = request.scope()
        sources = brief.source_hashes(request.template, request.reports)
        if request.output.suffix != ".md" or request.output.resolve() in sources or request.output.is_symlink():
            raise ValueError("Choose a separate local Markdown draft.")
        approval = {"mode": mode, "first": first, "model": access.label,
                    "sources": {str(p): h for p, h in sources.items()}}
        plan.update(scope=scope, approval=approval, status="active")
        plan["history"].append({"event": "granted", "mode": mode, "first": first,
                                "revision": journal.digest([scope, approval])})
        _save(folder, plan)
        return plan


def _matches(plan, request, access):
    approval = plan["approval"]
    if request.scope() != plan["scope"] or access.label != approval["model"]:
        return False
    try:
        sources = brief.source_hashes(request.template, request.reports)
    except (OSError, ValueError):
        return False
    return {str(p): h for p, h in sources.items()} == approval["sources"]


async def run_due(folder: Path, request: Request, access: Access, *, now: datetime | None = None,
                  draft=None) -> dict:
    """Dispatch only the current weekly window. A missing receipt never retries the call."""
    with journal.locked(folder):
        plan = _load(folder)
        instant = now or datetime.now(timezone.utc)
        status = _status(plan, instant)
        if status != "due":
            return {"status": status, "id": plan["id"]}
        start, _, _, slot = _clock(plan, instant)
        due = start + slot * _WEEK
        if due.utcoffset() != due.replace(fold=1).utcoffset() or not _matches(plan, request, access):
            plan.update(status="review_required", approval=None)
            plan["history"].append({"event": "review_required", "slot": slot})
            _save(folder, plan)
            return {"status": "review_required", "id": plan["id"]}
        expected = {Path(p): h for p, h in plan["approval"]["sources"].items()}
        pending = {"slot": slot, "due": due.isoformat(timespec="minutes")}
        plan.update(pending=pending, last=slot)
        _save(folder, plan)

    # This is the only action a plan can trigger. The brief rechecks the hashes
    # on the bytes it actually uses before sharing any material with the model.
    generate = draft or brief.generate_brief
    result = await generate(request.template, request.reports, request.output, goal=request.goal,
                            access=access, expected=expected)
    if (not isinstance(result, dict) or result.get("status") != "draft" or result.get("sent") is not False
            or result.get("model") != access.label
            or result.get("sha256") != sha256(brief._read(request.output, limit=512 * 1024)).hexdigest()):
        raise ValueError("Cannot verify the draft receipt. Check the existing dispatch.")
    with journal.locked(folder):
        current = _load(folder)
        if current["id"] != plan["id"] or current["pending"] != pending:
            raise ValueError("Dispatch no longer matches this plan.")
        receipt = {**pending, "sha256": result["sha256"], "sent": False}
        current["history"].append({"event": "draft", **receipt})
        current["pending"] = None
        if current["approval"] and current["approval"]["mode"] == "once":
            current.update(status="consumed", approval=None)
        _save(folder, current)
        return {"status": "draft", "id": current["id"], **receipt}


async def _execute(args):
    folder, command = args.folder, args.command
    if command == "show":
        return show(folder)
    if command == "revoke":
        return revoke(folder)
    request = Request(args.template, tuple(args.reports), args.output, args.goal)
    if command == "propose":
        return propose(folder, request, start=args.start, until=args.until, zone=args.timezone)
    if command == "run":
        state = show(folder)
        if state["status"] != "due":
            return {"status": state["status"], "id": state["id"]}
    async with providers.connect(args) as access:
        if command == "grant":
            return grant(folder, request, access, args.mode)
        return await run_due(folder, request, access)


def main(argv):
    parser = argparse.ArgumentParser(prog="prax schedule", description=(
        "Manage a manually triggered weekly draft. Only run can contact the chosen model. "
        "No timer is installed. No messages are sent."))
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("propose", "Create a weekly to-do without authorizing work"),
        ("grant", "Approve the current materials, local draft destination and model"),
        ("show", "Inspect the plan and previous occurrences"),
        ("run", "Manually trigger the current authorized occurrence, without backfilling"),
        ("revoke", "Withdraw approval for future occurrences"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("folder", type=Path, help="Local plan directory (new for propose)")
        if name == "propose":
            cmd.add_argument("--start", required=True, help="First weekly trigger, YYYY-MM-DDTHH:MM")
            cmd.add_argument("--timezone", required=True, help="IANA time zone, e.g. Asia/Shanghai")
            cmd.add_argument("--until", required=True, help="Exclusive local deadline, YYYY-MM-DDTHH:MM")
        if name == "grant":
            cmd.add_argument("--mode", required=True, choices=("once", "every"))
        if name in ("propose", "grant", "run"):
            brief.add_arguments(cmd, require_model=name != "propose")
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(_execute(args))
    except (OSError, ValueError, RecursionError, OverflowError, ZoneInfoNotFoundError) as exc:
        print(f"prax schedule: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if args.command == "run" and result["status"] != "draft" else 0
