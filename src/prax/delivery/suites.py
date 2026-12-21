"""Capture an immutable test selection and keep independent checks out of model context."""
from __future__ import annotations

import os
import stat
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import discovery
from .candidate import Snapshot
from .checks import Case, CheckRun, compare_checks, failure_type, run_checks
from .journal import digest

_PREFIX = "prax_acceptance/"


def _test(name: str) -> bool:
    return (name.endswith(".py") and
            (Path(name).name.startswith("test_") or name.endswith("_test.py")))


def external(folder: Path | None) -> dict[str, str]:
    """Only a flat, dedicated directory of small test modules is accepted."""
    if folder is None:
        return {}
    files = {}
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        names = sorted(os.listdir(fd))
        if not 1 <= len(names) <= 32:
            raise ValueError("Select a dedicated directory of 1..32 Python tests.")
        for name in names:
            if not (_test(name) and Path(name).stem.isidentifier()):
                raise ValueError("Acceptance directory must contain only test_*.py or *_test.py files.")
            with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as f:
                info = os.fstat(f.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= 262144:
                    raise ValueError("Select regular unlinked acceptance modules of at most 256 KiB.")
                raw = f.read(info.st_size + 1)
                if len(raw) != info.st_size or b"\0" in raw:
                    raise ValueError("Invalid acceptance module.")
                files[_PREFIX + name] = raw.decode()
    finally:
        os.close(fd)
    return files


@dataclass(frozen=True)
class Suites:
    tests: tuple[str, ...]
    acceptance: dict[str, str]
    data: Mapping[str, str] = field(default_factory=dict)
    omitted: tuple[str, ...] = ()
    regression: dict[str, str] = field(default_factory=dict)

    @classmethod
    def capture(cls, snap: Snapshot, tests=None, acceptance: Path | None = None, *,
                omit_other_data=False, regression: Path | None = None):
        for directory in (acceptance, regression):
            if directory and directory.resolve().is_relative_to(snap.root):
                raise ValueError("Supply acceptance and regression tests from outside the project.")
        if acceptance and regression and acceptance.samefile(regression):
            raise ValueError("Use distinct acceptance and regression directories.")
        if snap.omitted and not omit_other_data:
            names = ", ".join(snap.omitted[:5])
            raise ValueError(
                f"Tests may depend on {len(snap.omitted)} unselected tracked data file(s) including {names}. "
                "Select each required file with --fixture PATH. Use --omit-other-data only after checking "
                "that the remaining data files are unnecessary."
            )
        private = external(acceptance)
        selected = tuple(sorted(tests if tests is not None else (p for p in snap.files if _test(p))))
        if (not selected and not private or len(set(selected)) != len(selected)
                or any(p not in snap.files or not _test(p) for p in selected)
                or any(p.casefold().startswith(_PREFIX) for p in snap.files)):
            raise ValueError("Select tracked test modules or supply a dedicated acceptance directory.")
        return cls(selected, private, snap.data, snap.omitted, external(regression))

    @property
    def identity(self):
        info = {"tests": list(self.tests), "acceptance": digest(self.acceptance)}
        if self.data:
            info["fixtures"] = sorted(self.data)
        if self.omitted:
            info["omitted_data"] = {"count": len(self.omitted), "sha256": digest(self.omitted)}
        if self.regression:
            info["regression"] = digest(self.regression)
        return info

    async def run(self, files, *, plan=None):
        result = {}
        options = {"data": self.data} if self.data else {}
        if self.tests:
            result["public"] = asdict(await run_checks(files, self.tests, **options))
        for name, suite in (("acceptance", self.acceptance), ("regression", self.regression)):
            if suite:
                result[name] = asdict(await run_checks({**files, **suite}, tuple(suite), **options))
        if plan:
            result["examples"] = await discovery.measure(files, plan, data=self.data)
        return result


def unpack(record: dict) -> CheckRun:
    return CheckRun(tuple(Case(**c) for c in record["cases"]), record["blocked"], record["elapsed_ms"])


def baseline_issue(before):
    if any(raw["blocked"] == "device_unavailable" for raw in before.values()):
        return "waiting_for_device"
    if not before or any(run.blocked or not run.cases or run.skipped for run in map(unpack, before.values())):
        return "checks_blocked"
    if "regression" in before and not unpack(before["regression"]).ok:
        return "checks_blocked"
    return "" if any(unpack(s).failed for s in before.values()) else "not_reproduced"


def compare(before, after):
    if before.keys() != after.keys() or baseline_issue(before):
        return ["inconsistent_baseline"]
    problems = []
    for name in before:
        a, b = unpack(before[name]), unpack(after[name])
        problems.extend(name + "." + why for why in compare_checks(a, b, require_failure=False))
        if {c.nodeid for c in a.cases} != {c.nodeid for c in b.cases}:
            problems.append(name + ".changed_collection")
    return problems


def feedback(records):
    """No private source, identifiers, assertions, exception messages or tracebacks."""
    result = {}
    for name, raw in records.items():
        run = unpack(raw)
        summary = {"passed": len(run.passed), "failed": len(run.failed),
                   "skipped": len(run.skipped), "blocked": run.blocked}
        if name == "public":
            summary["failures"] = [asdict(c) for c in run.cases if c.status == "failed"][:12]
        if name == "examples":
            summary["observations"] = raw["observations"]
        if name == "regression" and run.failed:
            summary["errors"] = dict(Counter(
                failure_type(c.summary.partition(" ")[2].partition(" ")[0])
                for c in run.cases if c.status in ("failed", "error")))
        result[name] = summary
    return result
