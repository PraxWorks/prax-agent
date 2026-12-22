"""Independent replay must account for every selected test file and every reported case."""
import os
import subprocess

import pytest

from prax.core.local_replay import EvidenceError, Suite, _maven_detail, _reports, suite


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def parse(root, xml, files=("a/test_same.py",)):
    report = root / "results.xml"
    write(report, xml)
    return _reports(Suite(root, "pytest", [], (report,)), root, list(files))


CASE = '<testcase classname="a.test_same" name="test_param[1]"/>'


@pytest.mark.parametrize("family", ["xunit1", "xunit2"])
def test_real_pytest_nested_root_duplicate_stems_and_parameters(tmp_path, family):
    files = ["tests/first/test_same.py", "tests/second/test_same.py"]
    write(tmp_path / "tests/pytest.ini", f"[pytest]\naddopts = --import-mode=importlib\njunit_family = {family}\n")
    for filename in files:
        write(tmp_path / filename, """import pytest

class TestOuter:
    class TestInner:
        @pytest.mark.parametrize("n", [0, 1])
        def test_valid(self, n):
            assert n >= 0
""")
    plan = suite(tmp_path, files)
    subprocess.run(plan.argv, cwd=tmp_path, check=True, timeout=30,
                   env={"PATH": os.environ["PATH"], "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    result = _reports(plan, tmp_path, files)
    assert result["pass"] == 4
    assert len({case for case, _ in result["cases"]}) == 4


@pytest.mark.parametrize("attr", [
    'tests="2"', 'tests="-1"', 'tests="NaN"', 'failures="1"', 'errors="1"', 'skipped="1"', 'disabled="1"'
])
@pytest.mark.parametrize("outer", [True, False])
def test_each_declared_counter_checked_against_records(tmp_path, attr, outer):
    doc = (f'<testsuites {attr if outer else ""}><testsuite tests="0" />'
           f'<testsuite {"" if outer else attr}>{CASE}</testsuite></testsuites>')
    with pytest.raises(EvidenceError, match="汇总"):
        parse(tmp_path, doc)


def test_valid_nested_suites_preserve_distinct_outcomes(tmp_path):
    doc = f"""<testsuites tests="4" failures="1" errors="1" skipped="1">
      <testsuite tests="3" failures="1" errors="0" skipped="1">
        {CASE}
        <testcase classname="a.test_same" name="test_case[2]"><failure/></testcase>
        <testsuite tests="1" skipped="1">
          <testcase classname="a.test_same" name="test_skip"><skipped/></testcase>
        </testsuite>
      </testsuite>
      <testsuite tests="1" errors="1">
        <testcase classname="a.test_same" name="test_error"><error/></testcase>
      </testsuite>
    </testsuites>"""
    result = parse(tmp_path, doc)
    assert [result[k] for k in ("pass", "failure", "error", "skipped")] == [1, 1, 1, 1]


@pytest.mark.parametrize(("cases", "files"), [
    (CASE, ["a/test_same.py", "b/test_same.py"]),
    (CASE, ["b/test_same.py"]),
    (CASE.replace("a.test_same", "test_same"), ["a/test_same.py"]),
    (CASE.replace("a.test_same", "a.b.test_same.TestClass"), ["a.b/test_same.py", "a/b/test_same.py"]),
    (CASE.replace("/>", ' file="b/test_same.py"/>'), ["a/test_same.py"]),
    (CASE + CASE.replace("a.test_same", "unrelated.test_same"), ["a/test_same.py"]),
    (CASE.replace("/>", "><failure/><skipped/></testcase>"), ["a/test_same.py"]),
    (CASE + f"<properties>{CASE}</properties>", ["a/test_same.py"]),
])
def test_missing_ambiguous_or_contradictory_identity(tmp_path, cases, files):
    with pytest.raises(EvidenceError):
        parse(tmp_path, f"<testsuite>{cases}</testsuite>", files)


def maven_project(root):
    files = [
        "one/src/test/java/foo/CountTest.java",
        "one/src/test/java/bar/CountTest.java",
        "two/src/test/java/foo/CountTest.java",
    ]
    write(root / "pom.xml", "<project/>")
    for name in files:
        write(root / name, "class CountTest {}")
    plan = suite(root, files)
    assert "-Dtest=bar.CountTest,foo.CountTest" in plan.argv
    return plan, files


def write_surefire(directory, classname):
    xml = f"""<testsuite name="{classname}" tests="2" failures="0" skipped="0" errors="0">
      <properties/>
      <testcase classname="{classname}" name="valid(int)[1]" time="0.1" />
      <testcase classname="{classname}" name="valid(int)[2]" time="0.1" />
    </testsuite>"""
    write(directory / ("TEST-" + classname + ".xml"), xml)


def test_surefire_module_package_nested_and_parameterized_records(tmp_path):
    plan, files = maven_project(tmp_path)
    write_surefire(plan.reports[0], "foo.CountTest$Outer$Inner")
    write_surefire(plan.reports[1], "foo.CountTest$Outer$Inner")
    with pytest.raises(EvidenceError, match="未运行"):
        _reports(plan, tmp_path, files)
    write_surefire(plan.reports[0], "bar.CountTest")
    result = _reports(plan, tmp_path, files)
    assert result["pass"] == 6 and len(set(result["cases"])) == 6


def test_surefire_cannot_substitute_same_class_from_other_module(tmp_path):
    plan, files = maven_project(tmp_path)
    write_surefire(plan.reports[0], "foo.CountTest")
    write_surefire(plan.reports[0], "bar.CountTest")
    with pytest.raises(EvidenceError, match="未运行"):
        _reports(plan, tmp_path, files)
    write_surefire(plan.reports[1], "bar.CountTest")
    with pytest.raises(EvidenceError, match="唯一"):
        _reports(plan, tmp_path, files)


def test_partial_module_requires_a_real_failure_and_wholly_absent_module(tmp_path):
    plan, files = maven_project(tmp_path)
    write(plan.reports[0] / "TEST-foo.xml", '<testsuite><testcase classname="foo.CountTest" name="count">'
          '<failure type="java.lang.AssertionError"/></testcase></testsuite>')
    with pytest.raises(EvidenceError) as exc:
        _reports(plan, tmp_path, files)
    assert exc.value.partial is None  # a missing file in the failed module cannot be explained
    write_surefire(plan.reports[0], "bar.CountTest")
    with pytest.raises(EvidenceError, match="断言失败 1 项") as exc:
        _reports(plan, tmp_path, files)
    assert exc.value.partial["pass"] == 2
    assert set(exc.value.partial["case_files"].values()) == set(files[:2])


def test_maven_failure_detail_excludes_host_and_free_form_text():
    detail = _maven_detail(b"[ERROR] dependency: org.example:lib:jar:1.1 (test) SECRET\n"
                           b"[ERROR] dependency: https://user:password@localhost", "dependency")
    assert detail == " · org.example:lib:jar:1.1"
    assert _maven_detail(b"[ERROR] /private/user/App.java:[30,2] SECRET", "compile") == " · App.java:[30,2]"
