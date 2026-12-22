"""Exact method bindings must survive the XML -> receipt -> target round trip."""
import hashlib
import json
import os
import subprocess

from prax.core.findings import link_results
from prax.core.local_replay import Suite, _reports, suite
from prax.core.replay_recovery import _repair_evidence


def java_report(root, module, cases):
    report = root / module / "target/surefire-reports"
    report.mkdir(parents=True, exist_ok=True)
    (report / "TEST-p.PriceTest.xml").write_text(f"<testsuite>{cases}</testsuite>", encoding="utf-8")
    path = f"{module}/src/test/java/p/PriceTest.java"
    proof = _reports(Suite(root, "maven", [], (report,)), root, [path])
    return path, json.loads(json.dumps(proof))


def target(proof, path, method, required=None):
    goal = {"quote": "验价", "expect": "遵守边界", "checks": [{"path": path, "test": method}]}
    return link_results([goal], proof, {}, None, {} if required is None else required, {})["targets"][0]


def test_exact_unicode_binding_retains_case_ids_variants_and_redaction(tmp_path):
    path, proof = java_report(tmp_path, "items", """
        <testcase classname="p.PriceTest" name="验价(String)[1]"/>
        <testcase classname="p.PriceTest" name="验价(String)[private-value]"/>
        <testcase classname="p.PriceTest" name="验货">
          <failure type="java.lang.AssertionError"/>
        </testcase>
        <testcase classname="p.PriceTest" name="自由文本 private-value"/>
    """)
    digest = hashlib.sha256(f"{path}\0p.PriceTest\0验价(String)[1]".encode()).hexdigest()[:12]
    assert proof["cases"][0][0] == "p.PriceTest.__#" + digest
    assert "private-value" not in str(proof) and "自由文本" not in str(proof)
    counts = {}
    match = target(proof, path, "验价", counts)
    assert match["passed"] == 2 and not match["missing"] and not match["failed"]
    assert target(proof, path, "验货")["failed"] == [proof["cases"][2][0]]
    assert target(proof, path, "__")["missing"]
    assert target(proof, path, "验税")["missing"]
    _, fewer = java_report(tmp_path, "items", '<testcase classname="p.PriceTest" name="验价(String)[1]"/>')
    assert target(fewer, path, "验价", counts)["missing"]


def test_real_pytest_nested_unicode_names_stay_distinct(tmp_path):
    path = "test_limit.py"
    (tmp_path / path).write_text("""
import pytest

class Test上限:
    @pytest.mark.parametrize('n', [1, 2], ids=['private-value', 'another'])
    def test_限额(self, n):
        assert n <= 2

class Test下限:
    def test_限额(self):
        assert 1 >= 0
""", encoding="utf-8")
    plan = suite(tmp_path, [path])
    subprocess.run(plan.argv, cwd=tmp_path, check=True, timeout=30,
                   env={"PATH": os.environ["PATH"], "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    proof = _reports(plan, tmp_path, [path])
    assert "private-value" not in str(proof)
    assert target(proof, path, "test_限额")["missing"]
    assert target(proof, path, "Test上限.test_限额")["passed"] == 2
    assert target(proof, path, "Test下限.test_限额")["passed"] == 1


def test_recovery_preserves_both_modules_and_never_certifies(tmp_path):
    path, red = java_report(tmp_path, "a", """
        <testcase classname="p.PriceTest" name="验价">
          <failure type="java.lang.AssertionError"/>
        </testcase>
    """)
    other, green = java_report(tmp_path, "b", '<testcase classname="p.PriceTest" name="验价"/>')
    merged = _repair_evidence({**red, "exit": 1}, {"state": "pass", "files": [other],
                               "proof": {**green, "exit": 0}}, [path, other])
    assert merged["repair_only"]
    assert target(merged, path, "验价")["failed"] == [red["cases"][0][0]]
    assert target(merged, other, "验价")["passed"] == 1
