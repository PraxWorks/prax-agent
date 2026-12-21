"""Collect fixed delivery attempts from a trusted suite without opening grading data."""
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import providers, runtime
from .candidate import _eligible, snapshot
from .journal import digest, locked, write
from .score import _directory, _inputs, _name, _project, _regression
from .suites import external
from .worker import _text

_LIMITS = {"max_turns": 12, "max_candidates": 3, "timeout": 300, "retry": True}
_GIT = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1"}


@contextmanager
def _isolated_git():
    # Delivery's own index reads also run Git. Restore the caller's environment on every exit.
    inherited = {k: v for k, v in os.environ.items() if k.startswith("GIT_")}
    try:
        for key in inherited:
            del os.environ[key]
        os.environ.update(_GIT)
        yield
    finally:
        for key in _GIT:
            os.environ.pop(key, None)
        os.environ.update(inherited)


def _checkout(root, files):
    root.mkdir()
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(text.encode())

    def git(*args):
        date = "2026-01-01T00:00:00Z"
        subprocess.run(
            ["git", "-c", "user.name=Prax", "-c", "user.email=experiment@example.invalid",
             "-c", "core.hooksPath=" + os.devnull, "-c", "commit.gpgsign=false", *args],
            cwd=root, check=True, capture_output=True, timeout=30,
            env={**_GIT, "PATH": os.environ["PATH"], "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
        )

    git("init", "-q", "--initial-branch=main", "--template=")
    git("config", "--local", "core.excludesFile", os.devnull)
    git("config", "--local", "core.attributesFile", os.devnull)
    git("add", "--all")
    git("commit", "-qm", "Frozen fixture")
    before = snapshot(root)
    if before.dirty or before.files != files:
        raise ValueError("Incomplete fixture checkout.")
    return before.digest


def _freeze(suite, repeat):
    if (suite / "inputs.json").lstat().st_nlink != 1:
        raise ValueError("Linked input manifest.")
    fixtures = {}
    for key, goal in _inputs(suite, grading=False).items():
        _name(f"{key}-{repeat}")
        _text(goal, 8192)
        source = _project(suite / "projects" / key)
        if not source or any(not _eligible(p) or "\0" in text for p, text in source.items()):
            raise ValueError("Select eligible UTF-8 project files.")
        fixtures[key] = (goal, source, external(suite / "checks" / key), external(_regression(suite, key)))
    return fixtures


async def _attempt(batch, key, repeat, fixture, access):
    goal, source, checks, regression = fixture
    folder = batch / f"{key}-{repeat}"
    root, run = folder / "project", folder / "run"
    row = {"id": key, "repeat": repeat, "dir": folder.name, "interventions": 0, "unchanged": False}
    start = time.monotonic()
    try:
        folder.mkdir()
        before = _checkout(root, source)
        try:
            with TemporaryDirectory(dir=folder) as tmp:
                for kind, modules in (("checks", checks), ("regression", regression)):
                    (Path(tmp) / kind).mkdir()
                    for name, text in modules.items():
                        (Path(tmp) / kind / Path(name).name).write_bytes(text.encode())
                report = await runtime.deliver(root, goal, run, access, allow_tests=True,
                                               acceptance=Path(tmp) / "checks",
                                               regression=Path(tmp) / "regression" if regression else None,
                                               **_LIMITS)
                checksum = sha256((run / "report.json").read_bytes()).hexdigest()
                row.update(status=report["status"], report_sha256=checksum)
        finally:
            row["unchanged"] = _project(root, checkout=True) == source and snapshot(root).digest == before
    except Exception as exc:  # noqa: BLE001 - isolate a failed attempt and keep the denominator
        # Never expose provider errors, test text or a partial report as a valid submission.
        row.update(status="error", exception=type(exc).__name__, report_sha256="")
    row["wall_ms"] = round(1000 * (time.monotonic() - start))
    return row


async def _collect(args):
    suite = _directory(args.suite).resolve()
    batch = args.output.parent.resolve(strict=True) / args.output.name
    if batch.is_symlink() or batch.exists() or any(p.samefile(suite) for p in batch.parents):
        raise ValueError("Choose a new output directory outside the suite.")
    fixtures = _freeze(suite, args.repeat)
    inputs = {k: {"goal": digest(goal), "source": digest(files), "checks": digest(checks),
                  **({"regression": digest(regression)} if regression else {})}
              for k, (goal, files, checks, regression) in fixtures.items()}
    manifest = batch / "submissions.json"
    async with providers.connect(args) as access:
        settings = {**_LIMITS, "max_tools": 24, **access.label, "routes": [access.label], "scope": None}
        plan = {"version": 1, "label": args.label, "repeat": args.repeat, "settings": settings,
                "inputs": inputs, "runs": []}
        with locked(batch, create=True):
            write(manifest, plan)
            for repeat in range(1, args.repeat + 1):
                for key, fixture in fixtures.items():
                    row = await _attempt(batch, key, repeat, fixture, access)
                    plan["runs"].append(row)
                    write(manifest, plan)
                    print(row["dir"], row["status"], row["wall_ms"], flush=True)
            with (batch / "SEALED").open("x", encoding="ascii") as out:
                out.write(sha256(manifest.read_bytes()).hexdigest() + "\n")
    return 2 if any(r["status"] == "error" or not r["unchanged"] for r in plan["runs"]) else 0


def main(argv):
    parser = argparse.ArgumentParser(prog="prax score --collect", description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the suite")
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeat", type=int, default=2, help="Attempts per task (1..100, default 2)")
    parser.add_argument("--allow-tests", action="store_true", required=True,
                        help="Execute trusted tests and proposed code in restricted copies")
    providers.options(parser)
    args = parser.parse_args(argv)
    if not 1 <= args.repeat <= 100 or not args.label.strip() or not args.label.isprintable():
        parser.error("Choose 1..100 repeats and a nonempty printable label.")
    try:
        with _isolated_git():
            return asyncio.run(_collect(args))
    except (OSError, ValueError, TypeError, LookupError, RuntimeError, AttributeError) as exc:
        print(f"Cannot collect this experiment ({type(exc).__name__}).", file=sys.stderr)
        return 2
