"""Verify actual emitted JUnit evidence. Never infer success from console text."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from prax.core.local_replay import _reports, suite, replay, capture

pytest.importorskip("_pytest.subtests")

EXAMPLE = """from unittest import TestCase
import pytest

class Demo(TestCase):
    def test_context(self):
        for n in (1, 1, 2):
            with self.subTest("private detail", n=n):
                self.assertGreater(n, 0)

def test_native(subtests):
    for n in (3, 4):
        with subtests.test(n=n):
            assert n > 0
"""


def report(tmp_path, body):
    tests = ["test_nested.py"]
    (tmp_path / tests[0]).write_text(body)
    plan = suite(tmp_path, tests)
    run = subprocess.run(plan.argv, cwd=tmp_path, timeout=30, capture_output=True,
                         env={"PATH": os.environ["PATH"], "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    return run.returncode, _reports(plan, tmp_path, tests)


def test_individual_subtest_identities_are_distinct_and_reproducible(tmp_path):
    code, first = report(tmp_path, EXAMPLE)
    assert code == 0 and first["pass"] == 7
    assert len(first["case_files"]) == 7
    assert "private detail" not in str(first)
    _, second = report(tmp_path, EXAMPLE)
    assert first["cases"] == second["cases"]


def test_multiple_bad_children_and_skip_cannot_be_masked(tmp_path):
    body = EXAMPLE.replace("Greater(n, 0)", "Greater(n, 1)").replace(
        "assert n > 0", 'pytest.skip("unavailable") if n == 3 else None')
    code, data = report(tmp_path, body)
    assert code == 1 and data["failure"] == 2 and data["skipped"] == 1
    assert len(data["cases"]) == 7
    _, green = report(tmp_path, EXAMPLE)
    assert sorted(data["case_files"]) == sorted(green["case_files"])


def test_successful_exit_with_skips_retains_all_skips(tmp_path):
    code, data = report(tmp_path, EXAMPLE.replace("assert n > 0", "pytest.skip('pending')"))
    assert code == 0 and data["skipped"] == 2 and data["pass"] == 5


@pytest.mark.skipif(sys.platform != "darwin", reason="native offline sandbox")
def test_subtests_are_verified_inside_real_sandbox(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    name = 'test_nested.py'
    for body, expected in [(EXAMPLE, True), (EXAMPLE.replace("assert n > 0", "assert n < 4"), False),
                           (EXAMPLE.replace("assert n > 0", "pytest.skip('pending')"), False)]:
        (tmp_path / name).write_text(body)
        verdict, record = replay(tmp_path, capture(tmp_path), [name], {})
        assert verdict.passed is expected
        assert len(record["cases"]) == 7



def test_callable_subtest_labels_survive_fresh_checkouts_and_distinguish_code(tmp_path):
    body = """from unittest import TestCase
class Functions(TestCase):
    def test_operators(self):
        for fn in (bool, lambda x: x == 1, lambda x: x != 0):
            with self.subTest(action=fn):
                self.assertTrue(fn(1))
"""
    runs = []
    for n, text in enumerate((body, body, body.replace("x == 1", "x >= 1"))):
        checkout = tmp_path / str(n)
        checkout.mkdir()
        result, data = report(checkout, text)
        assert result == 0 and data["pass"] == 4
        runs.append(set(data["case_files"]))
    first, second, changed = runs
    assert first == second and len(first) == 4
    assert len(first - changed) == len(changed - first) == 1


def test_function_with_global_state_is_not_marked_as_stable():
    from prax.core.subtest_runner import PYTEST_ENTRY
    import types

    namespace = {}
    exec(PYTEST_ENTRY.partition("if SubtestReport:")[0], namespace)
    key = namespace["parameter_key"]
    assert key(lambda x: x + 1) is not None
    def fn(x):
        return x * factor  # noqa: F821

    assert key(fn) is None
    for value in (1, 2):
        dynamic = types.FunctionType(fn.__code__, {"factor": value, "__name__": __name__})
        assert key(dynamic) is None


def test_multiline_helper_failures_retain_call_sites_beyond_preview(tmp_path):
    body = """from unittest import TestCase

class Formatting(TestCase):
    def assertFormatted(self, text, expected):
        self.assertMultiLineEqual(text, expected)

    def test_preserve(self):
        for n in range(12):
            with self.subTest(row=n):
                self.assertFormatted('private-value', 'other')
"""
    code, record = report(tmp_path, body)
    assert code == 1 and record["failure"] == 12 and record["phase"] == "assertion"
    assert len(record["diagnostics"]) == 8 and len(record["assertion_lines"]) == 4
    assert set(record["assertion_lines"].values()) == {10}
    assert all(d["test_line"] == 10 for d in record["diagnostics"])
    assert "private-value" not in str(record)
