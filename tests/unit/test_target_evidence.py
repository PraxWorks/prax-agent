"""Failure attribution and evidence boundaries independent of the review model."""
import hashlib

import pytest

from prax.core.findings import link_results, render_targets
from prax.core.local_replay import EvidenceError
from prax.core.target_evidence import AssertionIndex


PATH = "test_values.py"
CASE = "test_values.test_pair#abc"
SOURCE = "def test_pair():\n    assert count\n    assert source\n"


def target(goal, *ordinals, method="test_pair"):
    return {"quote": goal, "expect": goal, "checks": [
        {"path": PATH, "test": method, "assertion": n} for n in ordinals]}


def receipt(*goals, source=SOURCE, line=3, phase="assertion", states=("failure",)):
    record = dict(cases=[[CASE, s] for s in states], case_files={CASE: PATH},
                  diagnostics=[] if line is None else [dict(case=CASE, phase=phase, test_line=line)],
                  phase=phase)
    probes = {PATH: source}
    return link_results(goals, record, probes, None, {}, {}, AssertionIndex(None, {}, probes))


def test_reported_line_assigns_failure_to_only_its_claim():
    result = receipt(target("count", 1), target("source", 2))
    first, second = result["targets"]
    assert first["failed"] == [] and first["unresolved"] == [CASE]
    assert second["failed"] == [CASE] and not second["unresolved"] and not result["unassigned"]
    assert second["anchors"][0]["line"] == 3
    assert "尚未归因" in "\n".join(render_targets(result))


def test_several_assertions_on_one_goal_count_the_real_invocations_once():
    goal = target("both", 1, 2)
    row, = receipt(goal)["targets"]
    assert row["cases"] == [[CASE, "failure"]] and row["failed"] == [CASE] and not row["unresolved"]
    row, = receipt(goal, states=("pass", "pass"))["targets"]
    assert row["passed"] == 2 and len(row["anchors"]) == 2


def test_combined_comparison_never_indicts_both_goals():
    actual = receipt(target("none", 1), target("source", 1), line=2,
                     source="def test_pair():\n    assert (unused, source) == (None, expected)\n")
    assert actual["unassigned"] == [CASE]
    assert all(not row["failed"] and row["unresolved"] == [CASE] and row["anchors"][0]["compound"]
               for row in actual["targets"])


@pytest.mark.parametrize("options", [
    {"phase": "harness"}, {"phase": "test_exception"}, {"line": None}, {"line": 99},
    {"states": ("failure", "pass")}, {"source": "def test_pair():\n    assert a; assert b\n", "line": 2},
])
def test_inconclusive_failure_is_retained(options):
    actual = receipt(target("a", 1), **options)
    assert actual["unassigned"] == [CASE] and not actual["targets"][0]["failed"]


@pytest.mark.parametrize("n", [0, 3, 900])
def test_passing_method_cannot_validate_bad_ordinal(n):
    row, = receipt(target("a", n), states=("pass",))["targets"]
    assert row["missing"] and not row["passed"]


def test_hidden_or_indirect_assertions_cannot_stand_alone():
    code = "def test_pair():\n    def callback(): assert False\n    check()\n"
    assert receipt(target("a", 0), source=code, states=("pass",))["targets"][0]["missing"]
    assert receipt(target("a", 1), source=code, states=("pass",))["targets"][0]["missing"]


def test_probe_context_is_whole_bounded_source_without_duplicate_failed_files():
    idx = AssertionIndex(None, {}, {PATH: SOURCE, "test_y.py": "a", "test_unused.py": "b"})
    items = idx.review_items([target("one", 1), target("two", 2)]) + [{"path": "test_y.py"}]
    assert items[1]["sites"][1] == [2, 3, "assert source"]
    assert idx.probe_context(items, limit=len(SOURCE)) == {
        "prior_probe_sources": {PATH: SOURCE}, "omitted_probe_files": ["test_y.py"]}
    assert idx.probe_context(items, [PATH])["prior_probe_sources"] == {"test_y.py": "a"}


def test_line_guide_and_resolution_never_count_callback_or_read_wrong_snapshot(tmp_path):
    s = "def test_read():\n    def cli(): assert x\n    assert y\n    assert z\n"
    file = tmp_path / PATH
    file.write_text(s)
    hashes = {PATH: hashlib.sha256(s.encode()).hexdigest() + "/0"}
    index = AssertionIndex(tmp_path.resolve(), hashes, {})
    assert index.line_guide([PATH]) == {PATH: {"test_read": [3, 4]}}
    file.write_text("def test_read(): assert True\n")
    with pytest.raises(EvidenceError):
        AssertionIndex(tmp_path.resolve(), hashes, {}).methods(PATH)


def test_class_qualified_unittest_methods_can_disambiguate_a_short_name():
    src = ("class A:\n    def testKeep(self): self.assertTrue(a)\n"
           "class B:\n    def testKeep(self): self.assertTrue(b)\n")
    idx = AssertionIndex(None, {}, {PATH: src})
    short = dict(path=PATH, test="testKeep", assertion=1)
    assert not idx.resolve(short)
    assert idx.resolve({**short, "test": "B.testKeep"})["line"] == 4
    assert not idx.overlaps(("q", PATH, "testKeep"), ("q", PATH, "A.testKeep"))
    assert idx.overlaps(("q", PATH, "testKeep"), ("q", PATH, "C.testKeep"))


@pytest.mark.parametrize("body", [
    "if False:\n        assert source", "return\n    assert source", "assert True",
])
def test_optimized_out_site_is_not_proof_even_when_method_passes(body):
    code = "def test_pair():\n    " + body + "\n"
    row, = receipt(target("source", 1), source=code, states=("pass",))["targets"]
    assert row["missing"] and not row["anchors"]


def test_dead_branch_does_not_renumber_later_assertion():
    code = "def test_pair():\n    if False:\n        assert x\n    assert y\n"
    idx = AssertionIndex(None, {}, {PATH: code})
    assert idx.resolve({"path": PATH, "test": "test_pair", "assertion": 2})["line"] == 4
