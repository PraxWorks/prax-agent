"""No tests in this file execute project code outside the macOS sandbox."""

import asyncio
import ctypes
import sys
import sysconfig
import tempfile
from pathlib import Path

import pytest

from prax.delivery import checks
from prax.delivery.checks import Case, CheckRun, compare_checks, run_checks

mac = pytest.mark.skipif(
    sys.platform != "darwin" or not Path(checks.runner._SANDBOX).is_file(),
    reason="requires the macOS sandbox",
)


def test_comparison_preserves_every_case_and_requires_actual_repair():
    red = Case("a", "failed")
    green = Case("a", "passed")
    protected = Case("b", "passed")
    new = Case("c", "passed")

    def run(*cases):
        return CheckRun(cases, "", 10)

    baseline = run(red, protected)
    fixed = run(green, protected)
    assert compare_checks(baseline, fixed) == ()
    assert compare_checks(baseline, run(new, protected, green)) == ()
    assert compare_checks(fixed, fixed) == ("no_baseline_failure",)
    assert compare_checks(fixed, fixed, require_failure=False) == ()
    for candidate, reason in [
        (run(red, protected), "unfixed"),
        (run(green, new), "missing_cases"),
        (run(green, Case("b", "failed")), "regression"),
        (run(green, protected, Case("c", "failed")), "new_failure"),
        (run(green, protected, Case("c", "skipped")), "candidate_skipped"),
        (run(green, green, protected), "candidate_blocked"),
        (CheckRun(fixed.cases, "timeout", 1), "candidate_blocked"),
    ]:
        assert reason in compare_checks(baseline, candidate)
    assert compare_checks(run(red, Case("b", "skipped")), fixed)
    assert compare_checks(run(), fixed, require_failure=False)
    assert compare_checks(baseline, run())
    assert not run().ok


@pytest.mark.asyncio
async def test_unsupported_platform_or_missing_sandbox_never_launches(monkeypatch, tmp_path):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: pytest.fail("spawned"))
    for platform in ("linux", "darwin"):
        monkeypatch.setattr(sys, "platform", platform)
        if platform == "darwin":
            monkeypatch.setattr(checks.runner, "_SANDBOX", str(tmp_path / "absent"))
        result = await run_checks({"test.py": "pass"}, ["test.py"])
        assert result.blocked == "sandbox_unavailable" and not result.ok


@mac
@pytest.mark.asyncio
async def test_only_selected_snapshot_files_can_run(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: pytest.fail("spawned"))
    for selected in ([], ["test.py", "test.py"], ["missing.py"], ["info.md"], ["test.py::test_one"]):
        assert (await run_checks({"test.py": "", "info.md": ""}, selected)).blocked
    for extra in ("../other.py", "a/../../other.py", str(tmp_path / "other.md"), "other.txt", "dir//x.py"):
        assert (await run_checks({"test.py": "", extra: ""}, ["test.py"])).blocked
    assert not list(tmp_path.iterdir())


@mac
@pytest.mark.asyncio
async def test_missing_pytest_and_invalid_sandbox_never_fall_back(tmp_path, monkeypatch):
    files = {"test.py": "def test_pass(): pass"}
    get_path = sysconfig.get_path
    with monkeypatch.context() as patch:
        patch.setattr(sysconfig, "get_path", lambda name: str(tmp_path) if name == "purelib" else get_path(name))
        assert (await run_checks(files, ["test.py"])).blocked == "pytest_unavailable"
    monkeypatch.setattr(checks.runner, "_PROFILE", "invalid")
    assert (await run_checks(files, ["test.py"])).blocked


@mac
@pytest.mark.asyncio
async def test_sandbox_allows_only_scratch_writes_and_no_interaction(tmp_path, monkeypatch):
    outside = tmp_path / "outside.md"
    outside.write_text("private")
    monkeypatch.setenv("PRAX_CHECK_TEST", "host-only")
    script = f"""
import os, subprocess, sys, tempfile
from pathlib import Path
import pytest

def test_policy(tmp_path):
    assert "PRAX_CHECK_TEST" not in os.environ and not sys.stdin.read()
    assert Path("rules.md").read_bytes() == b"rule\\r\\n"
    assert tmp_path.is_relative_to(tempfile.gettempdir())
    (tmp_path / "x").write_text("ok")
    for operation in [
        lambda: Path({str(outside)!r}).read_text(),
        lambda: Path({str(outside)!r}).write_text("changed"),
        lambda: Path("rules.md").write_text("changed"),
        lambda: Path("new.py").write_text("changed"),
        lambda: subprocess.run([sys.executable, "-c", "pass"]),
    ]:
        with pytest.raises(PermissionError):
            operation()
"""
    result = await run_checks({"test.py": script, "rules.md": "rule\r\n"}, ["test.py"])
    assert result.ok, result
    assert outside.read_text() == "private"


@mac
@pytest.mark.asyncio
async def test_run_and_repair_mixed_pytest_and_unittest_with_separate_acceptance():
    visible = "tests/test_amount.py"
    independent = "prax_acceptance/test_limit.py"
    files = {
        "src/amount.py": "def due(n): return n - 20 if n > 100 else n",
        "discount.py": "from amount import due",
        "conftest.py": "raise RuntimeError('unsolicited plugin')",
        visible: """
import builtins, pytest, unittest
from discount import due

@pytest.mark.parametrize("n, expected", [(99,99), (100,80)], ids=["private-label", "other-private-label"])
def test_due(n, expected):
    print("PRIVATE-DIAGNOSTIC")
    builtins.suite_seen = True
    assert due(n) == expected, "PRIVATE-DETAIL"

class Amount(unittest.TestCase):
    def test_above(self):
        self.assertEqual(due(101), 81)
""",
        independent: """
import builtins
from discount import due

def test_limit():
    assert not hasattr(builtins, "suite_seen")
    assert due(100) == 80
""",
    }
    baseline = await run_checks(files, [visible])
    assert not baseline.ok and not baseline.blocked and baseline.elapsed_ms > 0
    assert len(baseline.passed) == 2 and len(baseline.failed) == 1
    assert baseline.passed[-1] == visible + "::Amount::test_above"
    assert baseline.failed[0].startswith(visible + "::test_due[")
    assert baseline.cases[1].summary == "call AssertionError at tests/test_amount.py:9"
    assert "private" not in str(baseline).lower() and "/Users/" not in str(baseline)
    assert (await run_checks(files, [independent])).failed == (independent + "::test_limit",)
    files["src/amount.py"] = files["src/amount.py"].replace(" > ", " >= ")
    repaired = await run_checks(files, [visible])
    assert repaired.ok and compare_checks(baseline, repaired) == ()
    assert (await run_checks(files, [independent])).ok


@mac
@pytest.mark.asyncio
async def test_skips_xpass_and_fixture_failures_are_not_passes():
    source = """
import pytest

@pytest.mark.skip(reason="secret")
def test_skip(): pass

@pytest.mark.xfail
def test_xfail(): assert False

@pytest.mark.xfail
def test_xpass(): pass

@pytest.fixture
def bad():
    yield 1
    raise ValueError("secret")

def test_bad(bad): pass

def test_setup(missing): pass
"""
    result = await run_checks({"test.py": source}, ["test.py"])
    assert not result.ok and result.blocked == "fixture_error" and "secret" not in str(result)
    assert result.skipped == ("test.py::test_skip", "test.py::test_xfail", "test.py::test_xpass")
    assert result.failed == ("test.py::test_bad", "test.py::test_setup")
    assert result.cases[-2].summary.startswith("teardown ValueError")
    assert result.cases[-1].summary == "setup FixtureLookupError"


@mac
@pytest.mark.asyncio
@pytest.mark.parametrize("source", [
    "pass",
    "raise ImportError('private')",
    "import os\ndef test_fake():\n    os.write(1, b'1 passed')\n    os._exit(0)",
    "import os\ndef test_abort(): os._exit(1)",
    "import pytest\ndef test_abort(): pytest.exit('success', returncode=0)",
])
async def test_partial_collection_and_exit_without_evidence_block(source):
    files = {"one.py": "def test_one(): pass", "two.py": source}
    result = await run_checks(files, ["one.py", "two.py"])
    assert result.blocked and not result.ok and "private" not in str(result)


@mac
@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["FileNotFoundError", "ModuleNotFoundError", "PermissionError"])
async def test_missing_input_inside_test_cannot_authorize_repair(error):
    files = {"test_store.py": f"def test_order(): raise {error}('sensitive path')"}
    result = await run_checks(files, ["test_store.py"])
    assert result.blocked == "missing_dependency_or_access" and not result.ok
    assert "sensitive path" not in str(result)


@mac
@pytest.mark.asyncio
async def test_live_network_policy_and_cancellation(monkeypatch):
    # Query the live sandbox in the parent without opening sockets or enabling ctypes in tests.
    check = ctypes.CDLL(None).sandbox_check
    spawn = asyncio.create_subprocess_exec
    started = asyncio.get_running_loop().create_future()

    async def capture(*args, **kwargs):
        proc = await spawn(*args, **kwargs)
        started.set_result((proc, kwargs["cwd"].parent))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    slow = {"test.py": "import time\ndef test_slow(): time.sleep(30)"}
    task = asyncio.create_task(run_checks(slow, ["test.py"]))
    try:
        proc, root = await asyncio.wait_for(started, 2)
        for _ in range(100):
            if check(proc.pid, b"network-outbound", 0):
                break
            await asyncio.sleep(0.01)
        assert check(proc.pid, b"network-outbound", 0) == 1
        assert check(proc.pid, b"network-inbound", 0) == 1
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert proc.returncode is not None and not root.exists()


@mac
@pytest.mark.asyncio
async def test_timeout_and_report_limit_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    slow = {"test.py": "import time\ndef test_slow(): time.sleep(30)"}
    assert (await run_checks(slow, ["test.py"], timeout=0.4)).blocked == "timeout"
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(checks, "_MAX_REPORT", 10)
    assert (await run_checks({"test.py": "def test_ok(): pass"}, ["test.py"])).blocked
    assert not list(tmp_path.iterdir())


@mac
@pytest.mark.asyncio
async def test_real_prax_pytest_module_with_src_layout():
    root = Path(__file__).resolve().parents[2]
    target = "tests/unit/test_content_quality.py"
    names = (target, "src/prax/__init__.py", "src/prax/content_quality.py", "src/prax/article_business.py")
    result = await run_checks({name: (root / name).read_text() for name in names}, [target])
    assert result.ok, result
    assert target + "::test_cli_writes_json_report_and_returns_nonzero_on_failure" in result.passed


subtests = pytest.mark.skipif(not hasattr(pytest, "SubtestReport"), reason="requires pytest subtest reports")


@mac
@subtests
@pytest.mark.asyncio
async def test_subtests_keep_failures_skips_and_method_outcomes_separate():
    source = """
import unittest

class Batch(unittest.TestCase):
    def test_one(self):
        with self.subTest("private-label", value="private-value"):
            self.fail("private-reason")

    def test_many(self):
        for item in range(3):
            with self.subTest(item=item):
                if item == 1:
                    self.skipTest("private-reason")
                self.assertEqual(item, 0)

    def test_outside(self):
        with self.subTest():
            self.skipTest("private-reason")
        self.fail("private-reason")

    def test_stopped(self):
        with self.subTest():
            self.fail("private-reason")
        self.skipTest("private-reason")
"""
    result = await run_checks({"test_batch.py": source}, ["test_batch.py"])
    assert not result.blocked and not result.ok and "private" not in str(result)
    assert len(result.failed) == 4 and len(result.skipped) == 3
    for method, statuses in [
        ("test_one", ["failed", "passed"]),
        ("test_many", ["passed", "skipped", "failed", "passed"]),
        ("test_outside", ["skipped", "failed"]),
        ("test_stopped", ["failed", "skipped"]),
    ]:
        parent = f"test_batch.py::Batch::{method}"
        rows = [c for c in result.cases if c.nodeid.startswith(parent)]
        assert [c.status for c in rows] == statuses
        assert rows[-1].nodeid == parent
        assert all(c.nodeid.startswith(parent + "[subtest-") for c in rows[:-1])
        assert all(c.summary.startswith("call AssertionError at test_batch.py:") for c in rows if c.status == "failed")


@mac
@subtests
@pytest.mark.asyncio
async def test_subtest_identity_and_multiplicity_survive_repair_but_not_lost_coverage():
    test = """
import unittest
from readings import values, convert

class Calibration(unittest.TestCase):
    def test_readings(self):
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(convert(value), value * 2)
"""

    async def observe(values, multiplier=2):
        module = f"values = {values!r}\ndef convert(x): return x * {multiplier}"
        return await run_checks({"readings.py": module, "test.py": test}, ["test.py"])

    baseline = await observe([0, 0, 3], multiplier=1)
    assert not baseline.blocked and len(baseline.failed) == 1
    assert len(set(baseline.passed)) == 3
    repaired = await observe([3, 0, 0])
    assert repaired.ok and compare_checks(baseline, repaired) == ()
    for selected in ([0, 3], [0, 0], [0, 3, 4], []):
        incomplete = await observe(selected)
        assert incomplete.ok and "missing_cases" in compare_checks(baseline, incomplete)


@pytest.mark.parametrize("calls", [
    [["call", "passed", None], ["call", "passed", None]],
    [["call", "failed", None], ["call", "passed", None]],
    [["call", "skipped", None], ["call", "passed", None]],
    [["call", "passed", None, "a" * 24]],
    [["call", "passed", None], ["call", "passed", None, "a" * 24]],
    [["call", "passed", None, "not-a-digest"], ["call", "passed", None]],
    [["setup", "passed", None, "a" * 24], ["call", "passed", None]],
])
def test_extra_ordinary_calls_or_malformed_subtest_reports_still_block(calls):
    events = [["setup", "passed", None], *calls, ["teardown", "passed", None]]
    with pytest.raises(ValueError):
        list(checks._cases("test.py::test_one", events, {}))
