"""Operator interface for candidate preparation and explicit local approval."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from .accept import cancel, status, verify
from .providers import connect, options
from .runtime import deliver
from .suites import feedback


def parser():
    p = argparse.ArgumentParser(prog="prax deliver",
                                description="Reproduce a failing Python test and prepare a reviewable Git change.")
    p.add_argument("goal", nargs="?", help="Request and constraints in your own words")
    p.add_argument("--root", type=Path, help="Trusted Git checkout to inspect")
    p.add_argument("--output", type=Path, help="New review directory outside that checkout")
    p.add_argument("--allow-tests", action="store_true",
                   help="Allow tests, boundary variations and review examples on tested functions in restricted "
                        "macOS copies of trusted projects, including proposed code.")
    p.add_argument("--test", action="append", help="Tracked test module, repeatable. Defaults to discovered tests.")
    p.add_argument("--acceptance", type=Path, help="External directory of private test modules")
    p.add_argument("--regression", type=Path, help="Independent checks that must pass both before and after a repair")
    p.add_argument("--fixture", action="append", metavar="PATH", default=[],
                   help="Copy a tracked UTF-8 data file into restricted checks. Repeat per required file.")
    p.add_argument("--omit-other-data", action="store_true",
                   help="Confirm checks do not depend on the remaining tracked data files.")
    p.add_argument("--discover", action="store_true",
                   help="When tests pass, allow isolated public Python calls with model-selected JSON inputs. "
                        "Results may reach the model. Requires rules in Markdown.")
    p.add_argument("--scope", action="append", help="Limit changes to this clean Python file, repeatable")
    action = p.add_mutually_exclusive_group()
    for name, help_text in (("status", "Inspect the last receipt"), ("cancel", "Stop after the active operation"),
                            ("verify", "Replay before/after checks without a model"),
                            ("apply", "Reverify and apply only the approved change to the original checkout")):
        action.add_argument("--" + name, metavar="RUN", type=Path, help=help_text)
    p.add_argument("--approve", metavar="SHA256", help="Full review digest printed when ready")
    p.add_argument("--resume", action="store_true", help="Recover a paused run using the same inputs")
    p.add_argument("--pause-after-baseline", action="store_true")
    options(p, required=False)
    p.add_argument("--fallback-model", help="Explicitly authorize this tool-capable alias on connection failure")
    p.add_argument("--no-retry", action="store_true", help="Disable the single timeout or malformed reply retry")
    p.add_argument("--max-turns", default=12, type=int)
    p.add_argument("--max-candidates", default=3, type=int)
    p.add_argument("--timeout", type=int, default=300, help="Active seconds across all stages")
    p.add_argument("--json", action="store_true")
    return p


async def execute(args):
    operation = args.status or args.cancel or args.verify or args.apply
    if bool(args.apply) != (args.approve is not None):
        raise ValueError("--apply RUN requires --approve SHA256. Neither is valid on its own.")
    if operation and any((args.goal, args.output, args.resume, args.pause_after_baseline, args.test, args.scope,
                          args.model, args.codex, args.codex_model, args.codex_effort, args.fallback_model)):
        raise ValueError("Use the frozen delivery options when inspecting, verifying or applying a run.")
    if args.status or args.cancel:
        if args.fixture or args.omit_other_data or args.regression:
            raise ValueError("Data selection applies only when running checks.")
        return cancel(args.cancel) if args.cancel else status(args.status)
    if not args.root or not args.allow_tests:
        raise ValueError("Select --root PATH and explicitly authorize execution with --allow-tests.")
    if args.verify or args.apply:
        return await verify(args.root, operation, allow_tests=True, acceptance=args.acceptance,
                            approve=args.approve, discover=args.discover, fixtures=args.fixture,
                            omit_other_data=args.omit_other_data, regression=args.regression)
    if not args.goal or not args.output:
        raise ValueError("Supply a goal and --output outside the checkout.")
    async with AsyncExitStack() as stack:
        access = await stack.enter_async_context(connect(args))
        fallback = None
        if args.fallback_model:
            fallback = await stack.enter_async_context(connect(args, alias=args.fallback_model))
        return await deliver(
            args.root, args.goal, args.output, access, allow_tests=True, acceptance=args.acceptance,
            tests=args.test, scope=args.scope, fallback=fallback, resume=args.resume, timeout=args.timeout,
            retry=not args.no_retry, max_turns=args.max_turns, max_candidates=args.max_candidates,
            pause_after_baseline=args.pause_after_baseline, discover=args.discover,
            fixtures=args.fixture, omit_other_data=args.omit_other_data,
            regression=args.regression,
        )


def render(result):
    print("Status", result["status"])
    for name in ("design", "prediction"):
        if name in result:
            print(name, json.dumps(result[name], ensure_ascii=False))
    for name in ("baseline", "checks"):
        if name in result:
            print(name, json.dumps(feedback(result[name]), ensure_ascii=False))
    for i, entry in enumerate(result.get("attempts", []), 1):
        print(f"{i}.", entry["proposal"]["reason"])
        if entry.get("candidate"):
            print("Changed in copy", ", ".join(entry["candidate"]["changes"]))
        if entry.get("checks"):
            print("Checks", json.dumps(feedback(entry["checks"]), ensure_ascii=False))
        if entry.get("boundaries"):
            print("Boundary checks", json.dumps(entry["boundaries"], ensure_ascii=False))
        if entry.get("domain"):
            print("Input domain", entry["domain"]["reason"])
        if entry.get("objection"):
            print("Initial objection", entry["objection"]["reason"])
            print("Reproduction", entry.get("reproduction", "unavailable"))
        if entry.get("review"):
            print("Review", entry["review"]["reason"])
        if entry["issues"]:
            print("Issues", ", ".join(entry["issues"]))
    for field in ("error", "issues", "files", "metrics", "approval"):
        if result.get(field):
            print(field, result[field])


def main(argv):
    args = parser().parse_args(argv)
    try:
        result = asyncio.run(execute(args))
    except (OSError, ValueError, TypeError, LookupError, RuntimeError, AttributeError) as exc:
        message = str(exc) if type(exc) is ValueError else "Unable to validate inputs or complete this operation."
        print(json.dumps({"status": "blocked", "error": message}) if args.json else message, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        render(result)
    return 0 if args.status or args.cancel or result["status"] in {
        "paused", "ready_for_review", "report", "verified", "applied"
    } else 2
