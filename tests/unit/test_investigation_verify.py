"""Replay only the cited action, with no provider or project writes."""
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from prax.investigation import replay, runner
from prax.investigation.evidence import snapshot
from prax.investigation.verify import verify_report

pytestmark = pytest.mark.asyncio
RULE = "每次存档后，\n应当能读回最新数值。"
SCENARIO = {"class_name": "", "args": [], "steps": [{"method": "read", "args": [4]}]}


def make_report(root, *, api=False):
    (root / "guide.md").write_text("# 说明\n\n" + RULE)
    (root / "store.py").write_text("def read(n): return n\nif __name__ == '__main__': print('saved'); print(4)")
    receipt = {"tool": "run_python", "run_id": "r1", "path": "store.py", "exit_code": 0,
               "stdout": "saved\n4\n"}
    if api:
        receipt.update(tool="run_scenario", scenario=deepcopy(SCENARIO), stdout='{"method":"read","result":4}\n')
    finding = {"run_id": "r1", "path": "store.py", "source": "guide.md", "line": 3, "quote": RULE,
               "lines": [1] if api else [2], "output": [receipt["stdout"].splitlines()[-1]],
               "explanation": "读回存入的 4。"}
    answer = {"status": "passed", "gaps": [], "finding": finding}
    return {"schema": "prax-investigation-v1", "goal": "复测存档", "model": "test", "metrics": {},
            "snapshot": snapshot(root)[1], "unchanged": True, "observations": [], **answer,
            "trace": [{"stage": "investigate"}, {"tool": "read_project", "paths": ["guide.md", "store.py"]},
                      receipt, {"assessment": deepcopy(answer)}, {"stage": "review"},
                      {"assessment": deepcopy(answer)}]}


@pytest.fixture
def script(monkeypatch):
    mock = AsyncMock(return_value=(0, "saved\n4\n"))
    monkeypatch.setattr(replay, "run_python", mock)
    monkeypatch.setattr(replay, "run_scenario", AsyncMock(side_effect=AssertionError("unexpected API call")))
    return mock


@pytest.mark.skipif(sys.platform != "darwin" or not Path(runner._SANDBOX).is_file(), reason="macOS sandbox")
@pytest.mark.parametrize("api", [False, True])
async def test_sandbox_reproduction_of_cited_run(tmp_path, api):
    report = make_report(tmp_path, api=api)
    original = deepcopy(report)
    result = await verify_report(tmp_path, report, allow_api=api, allow_python=not api)
    assert result["verified"] and all(result["checks"].values())
    assert report == original and report["snapshot"] == snapshot(tmp_path)[1]
    assert not result["inputs_bound"]  # Legacy reports only attest to the submitted invocation.


async def test_changed_input_with_same_result_rejected_before_execution(tmp_path, monkeypatch):
    report = make_report(tmp_path, api=True)
    receipt = report["trace"][2]
    # The function always returns 4 for either input. A replay of stdout alone cannot detect a switch.
    (tmp_path / "store.py").write_text("def read(n): return 4\n")
    report.update(schema="prax-investigation-v2", snapshot=snapshot(tmp_path)[1],
                  inputs_sha256=replay.inputs_digest(report["trace"]))
    runner_mock = AsyncMock(return_value=(0, receipt["stdout"]))
    monkeypatch.setattr(replay, "run_scenario", runner_mock)
    result = await verify_report(tmp_path, report, allow_api=True)
    assert result["verified"] and result["inputs_bound"]
    runner_mock.reset_mock()
    receipt["scenario"]["steps"][0]["args"] = [5]
    with pytest.raises(ValueError, match="Invalid"):
        await verify_report(tmp_path, report, allow_api=True)
    del report["inputs_sha256"]
    with pytest.raises(ValueError, match="Invalid"):
        await verify_report(tmp_path, report, allow_api=True)
    runner_mock.assert_not_awaited()


@pytest.mark.skipif(sys.platform != "darwin" or not Path(runner._SANDBOX).is_file(), reason="macOS sandbox")
async def test_tracing_is_an_extra_permission_and_must_reproduce(tmp_path):
    report = make_report(tmp_path, api=True)
    receipt = report["trace"][2]
    receipt["flow"] = [[1, "read", 1, {"n": 4}]]
    with pytest.raises(ValueError, match="approval"):
        await verify_report(tmp_path, report, allow_api=True)
    assert (await verify_report(tmp_path, report, allow_api=True, trace_api=True))["verified"]
    receipt["flow"][0][3]["n"] = 3
    result = await verify_report(tmp_path, report, allow_api=True, trace_api=True)
    assert result["checks"]["evidence"] and not result["checks"]["reproduced"] and not result["verified"]


@pytest.mark.parametrize("flow", [
    {}, None, [[2, "read", 1, {}]], [[1, "read", 0, {}]], [[True, "read", 1, {}]],
    [[1, "read", 99, {}]], [[1, "read", 1, {"n": "text"}]], [[1, "read", 1, {"n": 10000}]],
    [[1, "read", 1, {"n": ["str:500"]}]], [[1, "read", 1, {"n": ["str:2"] * 17}]],
    [[1, "read", 1, {}]] * 81, [[1, "", 0, {}], [1, "read", 1, {}]],
])
async def test_invalid_api_trace_rejected_before_replay(tmp_path, monkeypatch, flow):
    report = make_report(tmp_path, api=True)
    report["trace"][2]["flow"] = flow
    mock = AsyncMock(side_effect=AssertionError("invalid traces must not execute"))
    monkeypatch.setattr(replay, "run_traced_scenario", mock)
    with pytest.raises(ValueError, match="Invalid"):
        await verify_report(tmp_path, report, allow_api=True, trace_api=True)
    mock.assert_not_awaited()


async def test_no_extra_executions_and_approval_for_every_mode(tmp_path, script):
    report = make_report(tmp_path)
    report["trace"][3:3] = [
        {"tool": "run_scenario", "path": "store.py", "run_id": "r2", "scenario": SCENARIO,
         "exit_code": 1, "stdout": "failed"},
        {"correction": "invalid_finding"},
    ]
    for flags in ({}, {"allow_api": True}, {"allow_python": True}, {"allow_python": 1, "allow_api": True},
                  {"allow_python": True, "allow_api": "yes"}):
        with pytest.raises(ValueError, match="approval"):
            await verify_report(tmp_path, report, **flags)
    script.assert_not_awaited()
    assert (await verify_report(tmp_path, report, allow_api=True, allow_python=True))["verified"]
    script.assert_awaited_once_with(snapshot(tmp_path)[0], "store.py")


@pytest.mark.parametrize("edit", [
    lambda r: r.update(schema="other"),
    lambda r: r.update(allow_python=True),
    lambda r: r["trace"].insert(2, {"correction": "invalid_finding"}),
    lambda r: r.update(unchanged=False),
    lambda r: r.update(finding=None),
    lambda r: r["finding"].pop("run_id"),
    lambda r: r["finding"].update(line=True),
    lambda r: r["trace"].pop(),
    lambda r: r["trace"].insert(3, {"correction": "run_python"}),
    lambda r: r["trace"].insert(3, dict(r["trace"][2])),
    lambda r: r["trace"].insert(3, r["trace"][2] | {"run_id": "r2"}),
    lambda r: r["trace"].insert(-1, {"tool": "run_shell", "path": "store.py"}),
    lambda r: r["trace"][1].update(paths=["store.py"]),
    lambda r: r["trace"][1].update(paths=["guide.md"]),
    lambda r: r["trace"][1].update(paths=["../private.py"]),
    lambda r: r["trace"][2].update(path="/private.py"),
    lambda r: r["trace"][2].update(exit_code=False),
    lambda r: r["trace"][2].update(exit_code=1),
    lambda r: r["trace"][2].update(scenario=SCENARIO),
    lambda r: r["trace"][2].update(tool="run_scenario"),
    lambda r: r["trace"][2].update(tool="run_scenario", scenario=SCENARIO | {"class_name": "_Private"}),
    lambda r: r["trace"][2].update(code="private"),
    lambda r: r["trace"][3]["assessment"]["finding"].pop("run_id"),
    lambda r: r["trace"][3]["assessment"]["finding"].update(lines=[True]),
])
async def test_reject_invalid_unsupported_or_injected_requests_before_execution(tmp_path, script, edit):
    report = make_report(tmp_path)
    edit(report)
    with pytest.raises(ValueError, match="^Invalid or unsupported investigation report[.]$"):
        await verify_report(tmp_path, report, allow_python=True, allow_api=True)
    script.assert_not_awaited()


@pytest.mark.parametrize("edit", [
    lambda r: r.update(status="failed"),
    lambda r: r.update(gaps=["missing"]),
    lambda r: r["finding"].update(output=["5"]),
    lambda r: r["finding"].update(line=4),
    lambda r: r["trace"][2].update(stdout="saved\n5\n"),
    lambda r: r["trace"][3]["assessment"]["finding"].update(quote="错误规则"),
    lambda r: r["trace"][3]["assessment"]["finding"].update(line=2),
    lambda r: r["trace"][-1]["assessment"].update(status="failed"),
])
async def test_detect_inconsistent_claims_before_replaying(tmp_path, script, edit):
    report = make_report(tmp_path)
    edit(report)
    result = await verify_report(tmp_path, report, allow_python=True)
    assert not result["verified"] and not result["checks"]["evidence"]
    script.assert_not_awaited()


async def test_reproduce_all_stdout_even_if_the_cited_line_is_unchanged(tmp_path, script):
    report = make_report(tmp_path)
    report["trace"][2]["stdout"] = "different\n4\n"
    result = await verify_report(tmp_path, report, allow_python=True)
    assert not result["verified"] and result["checks"]["evidence"] and not result["checks"]["reproduced"]
    assert "different" not in str(result)
    script.assert_awaited_once()


async def test_unverified_business_status_can_have_reproducible_evidence(tmp_path, script):
    report = make_report(tmp_path)
    for record in (report, report["trace"][-1]["assessment"]):
        record.update(status="unverified", gaps=["没有说明持久化期限。"])
    assert (await verify_report(tmp_path, report, allow_python=True))["verified"]


async def test_snapshot_checked_before_and_after_execution(tmp_path, script):
    report = make_report(tmp_path)
    (tmp_path / "extra.md").write_text("new")
    assert not (await verify_report(tmp_path, report, allow_python=True))["checks"]["snapshot"]
    script.assert_not_awaited()
    report["snapshot"] = snapshot(tmp_path)[1]

    def change(*args):
        (tmp_path / "guide.md").write_text("changed")
        return 0, "saved\n4\n"

    script.side_effect = change
    result = await verify_report(tmp_path, report, allow_python=True)
    assert not result["verified"] and not result["checks"]["unchanged"]


async def test_merged_citations_can_exceed_single_assessment_limit(tmp_path, script):
    report = make_report(tmp_path)
    output = [str(n) for n in range(1, 64)]
    report["trace"][2]["stdout"] = "\n".join(output)
    script.return_value = (0, "\n".join(output))
    report["trace"][3]["assessment"]["finding"].update(lines=list(range(1, 33)), output=output[:32])
    report["trace"][-1]["assessment"]["finding"].update(lines=list(range(32, 64)), output=output[31:])
    report["finding"].update(lines=list(range(1, 64)), output=output)
    assert (await verify_report(tmp_path, report, allow_python=True))["verified"]


async def test_enforce_budget_and_detect_reordered_duplicate_scenarios(tmp_path, script):
    report = make_report(tmp_path)
    extra = [{"tool": "run_scenario", "path": "store.py", "run_id": f"r{i}",
              "scenario": {"class_name": "", "args": [], "steps": [{"method": "read", "args": [i]}]},
              "exit_code": 1, "stdout": "failed"} for i in range(2, 6)]
    report["trace"][3:3] = extra
    with pytest.raises(ValueError):
        await verify_report(tmp_path, report, allow_python=True, allow_api=True)
    report["trace"].pop(6)
    extra[2]["scenario"]["steps"] = [{"args": [2], "method": "read"}]
    with pytest.raises(ValueError):
        await verify_report(tmp_path, report, allow_python=True, allow_api=True)
    script.assert_not_awaited()
    extra[2]["scenario"]["steps"][0]["args"] = [4]
    assert (await verify_report(tmp_path, report, allow_python=True, allow_api=True))["verified"]
    script.assert_awaited_once()
