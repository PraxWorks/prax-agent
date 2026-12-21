"""Run fixed pytest selections, including unittest cases, in fresh macOS sandboxes.

For approved project copies. Tests and application code share a Python interpreter.
The OS sandbox restricts effects, but cannot attest to hostile in-process code.
"""
from __future__ import annotations

import asyncio
import json
import sys
import sysconfig
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ..investigation import runner


@dataclass(frozen=True)
class Case:
    nodeid: str
    status: str
    summary: str = ""


@dataclass(frozen=True)
class CheckRun:
    cases: tuple[Case, ...]
    blocked: str
    elapsed_ms: int

    @property
    def passed(self):
        return tuple(c.nodeid for c in self.cases if c.status == "passed")

    @property
    def failed(self):
        return tuple(c.nodeid for c in self.cases if c.status in ("failed", "error"))

    @property
    def skipped(self):
        return tuple(c.nodeid for c in self.cases if c.status == "skipped")

    @property
    def ok(self):
        return not self.blocked and bool(self.cases) and len(self.passed) == len(self.cases)


def compare_checks(baseline: CheckRun, candidate: CheckRun, *, require_failure=True) -> tuple[str, ...]:
    """Return every reason the original behaviors cannot be confirmed."""
    reasons = []
    for label, run in (("baseline", baseline), ("candidate", candidate)):
        if (run.blocked or not run.cases or len({c.nodeid for c in run.cases}) != len(run.cases)
                or any(c.status not in ("passed", "failed", "skipped") for c in run.cases)):
            reasons.append(label + "_blocked")
        if run.skipped:
            reasons.append(label + "_skipped")
    if require_failure and not baseline.failed:
        reasons.append("no_baseline_failure")
    if {c.nodeid for c in baseline.cases} - {c.nodeid for c in candidate.cases}:
        reasons.append("missing_cases")
    green = set(candidate.passed)
    if set(baseline.passed) - green:
        reasons.append("regression")
    if set(baseline.failed) - green:
        reasons.append("unfixed")
    if set(candidate.failed) - set(baseline.failed) - set(baseline.passed):
        reasons.append("new_failure")
    return tuple(reasons)


_MAX_REPORT = 1024 * 1024
# Only pytest, its runtime imports and Prax's YAML reader. Never activate the environment's site
# hooks, editable installs, user configuration, conftests or third-party plugins.
_PACKAGES = ("pytest", "_pytest", "py.py", "pluggy", "iniconfig", "packaging", "yaml",
             "pygments", "tomli", "exceptiongroup", "typing_extensions.py")
_EXTRA = """
(allow file-write* (subpath (param "SCRATCH")))
(allow file-read* (literal (param "LIBRARY")))
""" + "".join(
    f'(allow file-read* (subpath (string-append (param "LIBRARY") "/{name}")))\n'
    for name in _PACKAGES
)

# Reserve a report stream before importing pytest. Neither terminal output nor
# test stdout/stderr is evidence. Emit only once, after pytest.main returned.
_BOOTSTRAP = r"""
import errno, json, os, sys, tempfile
from hashlib import sha256
from pathlib import Path

stream = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
library, scratch, *selection = sys.argv[1:]
sys.path.append(library)
tempfile.tempdir = scratch
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
try:
    import pytest
    if pytest.version_tuple[0] < 8:
        raise ImportError
except ImportError:
    raise SystemExit(80)

root = Path.cwd()
sys.path.extend([str(root / "src"), str(root)])
class Observer:
    collected = []
    reports = {}
    incomplete = False
    missing_device = False
    missing_dependency = False

    def pytest_collectreport(self, report):
        if not report.passed:
            self.incomplete = True

    def pytest_deselected(self, items):
        self.incomplete = True

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(self, item, call):
        report = yield
        if report.failed and call.excinfo:
            exc = call.excinfo.value
            if isinstance(exc, OSError) and exc.errno in (errno.ENODEV, errno.ENXIO):
                self.missing_device = True
            if isinstance(exc, (FileNotFoundError, ModuleNotFoundError, PermissionError)):
                self.missing_dependency = True
            name, line = "", 0
            for entry in reversed(call.excinfo.traceback):
                if isinstance(entry.path, Path) and entry.path.is_relative_to(root):
                    name, line = str(entry.path.relative_to(root)), entry.lineno + 1
                    break
            report.prax_failure = [call.excinfo.typename, name, line]
        return report

    def pytest_runtest_logreport(self, report):
        status = "skipped" if hasattr(report, "wasxfail") else report.outcome
        event = [report.when, status, getattr(report, "prax_failure", None)]
        # pytest 9 emits a separate call report for every subtest before the
        # method's own call report. Never infer a subtest from repeated calls.
        if isinstance(report, getattr(pytest, "SubtestReport", ())):
            context = report.context
            label = json.dumps([context.msg, context.kwargs], sort_keys=True)
            event.append(sha256(label.encode()).hexdigest()[:24])
        self.reports.setdefault(report.nodeid, []).append(event)

observer = Observer()
args = ["-p", "no:terminal", "-p", "no:cacheprovider", "-p", "no:logging",
        "-s", "--noconftest", "--import-mode=importlib", "--assert=plain",
        "--rootdir=.", "--basetemp=" + scratch + "/pytest"]
code = pytest.main(args + [str(root / name) for name in selection], plugins=[observer])
with stream:
    stream.write(json.dumps([observer.incomplete, observer.collected, observer.reports]).encode())
if code == 1 and observer.missing_device:
    raise SystemExit(81)
raise SystemExit(82 if observer.missing_dependency and code == 1 else code)
"""


async def _execute(root: Path, scratch: Path, tests: tuple[str, ...]) -> tuple[int, bytes]:
    python = Path(sys._base_executable).resolve(strict=True)
    stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
    library = Path(sysconfig.get_path("purelib")).resolve(strict=True)
    lib = stdlib.parent / f"lib{stdlib.name}.dylib"
    if sysconfig.get_config_var("PYTHONFRAMEWORK"):
        lib = Path(sys.base_prefix) / "Python"
    proc = await asyncio.create_subprocess_exec(
        runner._SANDBOX, f"-DPYTHON={python}", f"-DSTDLIB={stdlib}", f"-DLIBPYTHON={lib.resolve()}",
        f"-DSNAPSHOT={root.parent}", f"-DSCRATCH={scratch}", f"-DLIBRARY={library}",
        "-p", runner._PROFILE + _EXTRA, str(python), "-I", "-S", "-B", "-X", "utf8",
        "-c", _BOOTSTRAP, str(library), str(scratch), *tests,
        cwd=root, env={}, start_new_session=True, stdin=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
    )
    try:
        data = bytearray()
        while chunk := await proc.stdout.read(65536):
            data.extend(chunk)
            if len(data) > _MAX_REPORT:
                raise ValueError
        return await proc.wait(), bytes(data)
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        await proc.communicate()


def _identity(raw: str, tests: tuple[str, ...]) -> str:
    path, _, target = raw.partition("::")
    symbol, sep, params = target.partition("[")
    if (path not in tests or len(symbol) > 512 or not all(s.isidentifier() for s in symbol.split("::"))
            or (sep and not params.endswith("]"))):
        raise ValueError
    suffix = "[" + sha256(params.encode()).hexdigest()[:24] + "]" if sep else ""
    return f"{path}::{symbol}{suffix}"


_ERRORS = frozenset({
    "AssertionError", "TypeError", "ValueError", "IndexError", "KeyError", "NameError",
    "AttributeError", "RuntimeError", "PermissionError", "FileNotFoundError", "ImportError",
    "ModuleNotFoundError", "FixtureLookupError", "ZeroDivisionError", "SyntaxError",
    "OverflowError", "RecursionError", "ArithmeticError", "UnicodeError", "StopIteration",
})


def failure_type(kind):
    return kind if kind in _ERRORS else "Exception"


def _failure(phase, detail, files):
    if not detail:
        return f"{phase} failed"
    kind, path, line = detail
    kind = failure_type(kind)
    if path in files and type(line) is int and 0 < line <= files[path].count("\n") + 1:
        return f"{phase} {kind} at {path}:{line}"
    return f"{phase} {kind}"


def _cases(nodeid, events, files):
    # Keep each nested result even when the enclosing method reports success.
    # A repeated label represents multiple inputs, including anonymous subtests.
    if len(events) > 3:
        if events[0][1] != "passed":
            raise ValueError
        counts = Counter()
        for phase, status, detail, key in events[1:-2]:
            if (phase != "call" or status not in ("passed", "failed", "skipped")
                    or not isinstance(key, str) or len(key) != 24
                    or any(c not in "0123456789abcdef" for c in key)):
                raise ValueError
            counts[key] += 1
            summary = _failure(phase, detail, files) if status == "failed" else ""
            yield Case(f"{nodeid}[subtest-{key}-{counts[key]}]", status, summary)
        events = [events[0], *events[-2:]]
    # A passing call alone cannot excuse a missing setup or a teardown error.
    phases = ["setup", "call", "teardown"] if events[0][1] == "passed" else ["setup", "teardown"]
    if [phase for phase, _, _ in events] != phases:
        raise ValueError
    result = Case(nodeid, "passed")
    for phase, status, detail in events:
        if status == "failed":
            state = "failed" if phase == "call" else "error"
            result = Case(nodeid, state, _failure(phase, detail, files))
        elif status == "skipped":
            if result.status == "passed":
                result = Case(nodeid, "skipped")
        elif status != "passed":
            raise ValueError
    yield result


def _observe(code, data, tests, files):
    if code == 80:
        return (), "pytest_unavailable"
    if code == 5:
        return (), "no_tests"
    if code not in (0, 1, 81, 82) or not data:
        return (), "collection_failed" if code == 2 else "runner_failed"
    incomplete, collected, reports = json.loads(data)
    if incomplete is not False or not collected or not isinstance(reports, dict) or collected != list(reports):
        return (), "incomplete_collection"
    if {name.partition("::")[0] for name in collected} != set(tests):
        return (), "missing_test_file"
    cases = tuple(case for name in collected for case in _cases(_identity(name, tests), reports[name], files))
    if len({case.nodeid for case in cases}) != len(cases):
        raise ValueError
    if code == 81:
        return cases, "device_unavailable"
    if code == 82:
        return cases, "missing_dependency_or_access"
    if any(c.status == "error" for c in cases):
        return cases, "fixture_error"
    if code != int(any(c.status == "failed" for c in cases)):
        return cases, "inconsistent_exit"
    return cases, ""


async def run_checks(files: dict[str, str], tests: Sequence[str], *, timeout: float = 10.0, data=None) -> CheckRun:
    """Run one operator-selected suite. Call separately for independent acceptance."""
    start = time.monotonic()
    cases = ()
    try:
        selected = tuple(tests)
        if sys.platform != "darwin" or not Path(runner._SANDBOX).is_file():
            blocked = "sandbox_unavailable"
        elif (not selected or len(set(selected)) != len(selected)
              or any(name not in files or not name.endswith(".py") or "::" in name for name in selected)):
            blocked = "invalid_selection"
        else:
            with TemporaryDirectory(prefix="prax-check-") as temp:
                base = Path(temp).resolve(strict=True)
                root, scratch = base / "project", base / "scratch"
                scratch.mkdir()
                runner.write_test_data(root, data)
                for name, source in files.items():
                    if (not name.endswith((".py", ".md")) or not name.isprintable() or "\\" in name
                            or any(p in ("", ".", "..") for p in name.split("/"))):
                        raise ValueError
                    target = root / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as out:
                        out.write(source.encode("utf-8"))
                code, data = await asyncio.wait_for(_execute(root, scratch, selected), timeout)
                cases, blocked = _observe(code, data, selected, files)
    except asyncio.TimeoutError:
        blocked = "timeout"
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError, LookupError):
        blocked = "invalid_execution"
    return CheckRun(cases, blocked, round((time.monotonic() - start) * 1000))
