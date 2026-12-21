"""Offline diagnosis must never expose runner logs or grant permission to edit."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from prax.core import local_replay as replay
from prax.core.orchestrator_loop import VERIFY_FEATURE_FAIL, VERIFY_HARNESS_ERROR

TEST = "tests/test_rule.py"
SOURCE = "src/rule.py"
JAVA = "one/src/main/java/pkg/Rule.java"
JTEST = "one/src/test/java/pkg/RuleTest.java"
SECRET = "sensitive-diagnostic-text"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf8")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "project"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    write(root / SOURCE, f'def check():\n    raise ValueError("{SECRET}")\n')
    write(root / TEST, "from rule import check\ndef test_input():\n    check()\n")
    return root


def run_python(plan, timeout):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(plan.cwd / "src"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    return subprocess.run(plan.argv, cwd=plan.cwd, env=env, timeout=timeout, capture_output=True).returncode


def test_real_python_exception_needs_the_same_changed_source_in_two_clean_copies(repo):
    copies = []

    def run(plan, timeout):
        copies.append(plan.cwd)
        return run_python(plan, timeout)

    baseline = (repo / TEST).read_bytes()
    write(repo / TEST, "def test_input(): pass\n")
    result, record = replay.replay(repo, replay.capture(repo), [TEST], {}, run=run,
                                   originals={TEST: baseline}, changed_sources=[SOURCE, TEST])
    assert result.status == VERIFY_HARNESS_ERROR and not result.passed
    assert record["baseline"] and record["repairable_exception"] and record["phase"] == "test_exception"
    # Pytest emits <failure> even when the test body raises an exception.
    case, state = record["cases"][0]
    assert state == "failure" and record["case_files"] == {case: TEST}
    assert record["diagnostics"] == [{"case": case, "phase": "test_exception", "exception": "ValueError",
                                      "source": SOURCE, "line": 2}]
    assert len(set(copies)) == 2 and all(not p.exists() for p in copies)
    assert SECRET not in str((result, record))


@pytest.mark.parametrize(("body", "phase"), [
    ("def test_ok(): assert False, 'sensitive-diagnostic-text'", "assertion"),
    ("def test_ok(): import missing_module_name_here", "import"),
    ("from rule import check\ndef test_ok(): check()", "test_exception"),
    ("import pytest\nfrom rule import check\n@pytest.fixture\ndef setup(): check()\ndef test_ok(setup): pass", "harness"),
    ("import pytest\ndef test_ok(): pass\ndef test_later(): pytest.skip('sensitive-diagnostic-text')", "skipped"),
])
def test_real_pytest_classifies_only_explicit_assertions_as_failures(repo, body, phase):
    write(repo / TEST, body + "\n")
    result, record = replay.replay(repo, replay.capture(repo), [TEST], {}, run=run_python, changed_sources=[TEST])
    assert result.status == (VERIFY_FEATURE_FAIL if phase == "assertion" else VERIFY_HARNESS_ERROR)
    assert record["phase"] == phase and not record["repairable_exception"]
    assert SECRET not in str((result, record))


@pytest.mark.parametrize(("body", "phase"), [
    ("import missing_module_name_here", "import"),
    ("def test_bad(\n", "compile"),
    ("import pytest\ndef test_later(): pytest.skip('sensitive-diagnostic-text')", "skipped"),
])
def test_real_pytest_collection_and_all_skipped_are_incomplete(repo, body, phase):
    write(repo / TEST, body + "\n")
    with pytest.raises(replay.EvidenceError) as caught:
        replay.replay(repo, replay.capture(repo), [TEST], {}, run=run_python)
    assert caught.value.phase == phase
    assert SECRET not in str(caught.value) and "missing_module_name_here" not in str(caught.value)


@pytest.fixture
def java(repo):
    write(repo / "pom.xml", "<project/>")
    write(repo / JAVA, "package pkg;\nclass Rule { int value() { throw new IllegalArgumentException(); } }")
    write(repo / JTEST, "package pkg;\nclass RuleTest { void check() { new Rule().value(); } }")
    return repo


def report(plan, *, method="check", status="error", extra="", source="Rule", exception="java.lang.IllegalArgumentException"):
    node = ET.Element("testsuite")
    case = ET.SubElement(node, "testcase", classname="pkg.RuleTest", name="check()[" + SECRET + "]")
    if status:
        issue = ET.SubElement(case, status, type=exception, message=SECRET)
        issue.text = (f"{exception}: {SECRET}\n\tat pkg.{source}.value({source}.java:2)\n"
                      f"\tat pkg.RuleTest.{method}(RuleTest.java:2)\n")
    if extra:
        other = ET.SubElement(node, "testcase", classname="pkg.RuleTest", name="another")
        ET.SubElement(other, extra, message=SECRET)
    write(plan.reports[0] / "TEST-pkg.RuleTest.xml", ET.tostring(node, encoding="unicode"))
    return 1 if status else 0


@pytest.mark.parametrize("variant", ["stable", "fixture", "skip", "other_error", "no_change", "different_source",
                                     "ambiguous", "linkage", "flaky", "wrong_exit"])
def test_maven_stack_requires_test_method_unambiguous_changed_class_and_repeat(java, variant):
    if variant == "ambiguous":
        write(java / JAVA.replace("one/", "two/"), (java / JAVA).read_text())
    options = {"fixture": {"method": "setup"}, "skip": {"extra": "skipped"},
               "other_error": {"extra": "error"}, "different_source": {"source": "Other"},
               "linkage": {"exception": "java.lang.NoClassDefFoundError"}}
    attempts = []

    def run(plan, timeout):
        attempts.append(plan.cwd)
        if variant == "flaky" and len(attempts) == 2:
            return report(plan, status=None)
        code = report(plan, **options.get(variant, {}))
        return 2 if variant == "wrong_exit" else code

    result, record = replay.replay(java, replay.capture(java), [JTEST], {}, run=run,
                                   changed_sources=[] if variant == "no_change" else [JAVA])
    assert result.status == VERIFY_HARNESS_ERROR
    assert record["repairable_exception"] == (variant == "stable")
    assert len(attempts) == (2 if variant in {"stable", "flaky"} else 1)
    assert SECRET not in str((result, record))
    if variant == "stable":
        assert record["diagnostics"][0]["source"] == JAVA
    if variant == "linkage":
        assert record["phase"] == "import"


@pytest.mark.parametrize("frame, expected", [("check", 2), ("setup", None)])
def test_java_repair_location_must_match_the_failed_method(java, frame, expected):
    def runner(plan, timeout):
        return report(plan, method=frame, status="failure", exception="java.lang.AssertionError")

    result, record = replay.replay(java, replay.capture(java), [JTEST], {}, run=runner, changed_sources=[JAVA])
    assert not result.passed
    assert record["diagnostics"][0].get("test_line") == expected
    assert SECRET not in str((result, record))


def test_missing_module_report_blocks_repair_even_after_a_valid_failure(java):
    other = JTEST.replace("one/", "two/")
    write(java / other, "package pkg; class RuleTest {}")
    with pytest.raises(replay.EvidenceError, match="未运行") as err:
        replay.replay(java, replay.capture(java), [JTEST, other], {}, run=lambda plan, _: report(plan),
                      changed_sources=[JAVA])
    assert err.value.phase == "report"


def test_maven_assertion_is_not_a_product_exception(java):
    def run(plan, _):
        return report(plan, status="failure", exception="org.opentest4j.AssertionFailedError")

    result, record = replay.replay(java, replay.capture(java), [JTEST], {}, run=run, changed_sources=[JAVA])
    assert result.status == VERIFY_FEATURE_FAIL and record["phase"] == "assertion"
    assert not record["repairable_exception"] and SECRET not in str((result, record))


def test_mixed_or_truncated_evidence_never_authorizes_a_repair(java):
    def run(plan, _):
        report(plan)
        path = next(plan.reports[0].glob("TEST-*.xml"))
        tree = ET.parse(path)
        for n in range(10):
            case = ET.SubElement(tree.getroot(), "testcase", classname="pkg.RuleTest", name=f"check()[{n}]")
            case.append(tree.find(".//error") if n < 9 else ET.Element("skipped"))
        tree.write(path)
        return 1

    result, record = replay.replay(java, replay.capture(java), [JTEST], {}, run=run, changed_sources=[JAVA])
    assert result.status == VERIFY_HARNESS_ERROR and record["skipped"] == 1
    assert len(record["diagnostics"]) == 8 and not record["repairable_exception"]


def test_wrong_test_or_source_line_prevents_reproduction(java):
    def run(plan, _):
        report(plan)
        path = next(plan.reports[0].glob("TEST-*.xml"))
        write(path, path.read_text().replace(".java:2", ".java:9000"))
        return 1

    result, record = replay.replay(java, replay.capture(java), [JTEST], {}, run=run, changed_sources=[JAVA])
    assert not result.passed and not record["repairable_exception"] and "recheck_reports" not in record


def test_damaged_xml_is_never_a_feature_failure(repo):
    def broken(plan, _):
        write(plan.reports[0], "<testsuite>" + SECRET)
        return 1

    with pytest.raises(replay.EvidenceError) as err:
        replay.replay(repo, replay.capture(repo), [TEST], {}, run=broken)
    assert err.value.phase == "report" and SECRET not in str(err.value)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires system replay sandbox")
@pytest.mark.parametrize(("script", "phase"), [
    ("print('[ERROR] dependency: example:identifier:jar:1.2.3 (compile)')", "dependency"),
    ("print('[ERROR] ... org.apache.maven.plugins:maven-compiler-plugin:3.1:testCompile ...')", "compile"),
    ("print('x' * 100000)", "limit"),
    ("import time; time.sleep(20)", "timeout"),
])
def test_bounded_process_diagnostics_never_forward_output(java, monkeypatch, script, phase):
    tools = java.parent / "tools"
    shim = tools / "mvn"
    write(shim, f"#!{sys.executable}\nprint('{SECRET}')\n{script}\nraise SystemExit(1)\n")
    shim.chmod(0o700)
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(replay, "_MAX_LOG", 8192)
    with pytest.raises(replay.EvidenceError) as err:
        replay.replay(java, replay.capture(java), [JTEST], {}, timeout=0.5 if phase == "timeout" else 10)
    assert err.value.phase == phase and SECRET not in str(err.value)
