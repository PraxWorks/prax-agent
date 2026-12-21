"""Integration through the actual agent loop, with only the provider scripted."""

import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock

import pytest

from prax.core.llm_client import LLMResponse, ModelConfig
from prax.investigation import cli
from prax.investigation.evidence import snapshot
from prax.investigation.runtime import investigate
from prax.main import main

GOAL = "帮我查一下满减，先别改"
RULE = "满 60 减 6，低于 60 无折扣。"
MODEL = ModelConfig("scripted", "local", "", "", "openai")


def final(**fields):
    return LLMResponse([{"type": "text", "text": json.dumps(fields)}], "end_turn")


def tool(name, ident, **fields):
    return LLMResponse([{"id": ident, "type": "tool_use", "name": name, "input": fields}],
                       "tool_use", {"input_tokens": 4})


def check(ident, *values, **overrides):
    args = {"path": "src/cart.py", "function": "checkout", "source": "SHOP.md", "quote": RULE,
            "cases": [{"input": value, "expected": expected} for value, expected in values]}
    return tool("check_function", ident, **(args | overrides))


READ = tool("read_project", "open", paths=["src/cart.py", "SHOP.md", "test_cart.py"])
NEIGHBORS = check("neighbors", (59, 59), (61, 55))
BOUNDARY = check("exact", (60, 54))
DONE = final(gaps=[])
ACCEPT = final(supported=True, gaps=[])


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "shop"
    (root / "src").mkdir(parents=True)
    (root / "SHOP.md").write_text(RULE, encoding="utf-8")
    (root / "src/cart.py").write_text("def checkout(n): return n - 6 if n > 60 else n")
    (root / "test_cart.py").write_text("assert checkout(59) == 59\nassert checkout(61) == 55")
    return root


def run(root, *actions, **kwargs):
    client = AsyncMock()
    client.complete.side_effect = actions
    result = asyncio.run(investigate(root, GOAL, client=client, model_config=MODEL, **kwargs))
    return result, client


def test_review_fills_an_omission_in_a_fresh_context(project):
    before = snapshot(project)
    result, client = run(project, READ, NEIGHBORS, DONE, BOUNDARY, ACCEPT)
    assert snapshot(project) == before
    assert not (project.parent / ".prax").exists()
    assert result["status"] == "failed"
    assert [o["actual"] for o in result["observations"]] == [59, 55, 60]
    assert result["metrics"]["usage"] == {"input_tokens": 12}
    assert result["metrics"]["iterations"] == 5
    assert result["metrics"]["tool_calls"] == 3
    assert [e.get("stage") for e in result["trace"] if "stage" in e] == ["investigate", "review"]
    request = client.complete.call_args_list[3].kwargs
    assert {t.name for t in request["tools"]} == {"read_project", "check_function"}
    messages = request["messages"]
    review = json.loads(messages[0]["content"])
    assert review["request"] == GOAL
    assert "gaps" not in review and len(review["project"]["observations"]) == 2
    assert all(r.get("tool_use_id") != "neighbors" for m in messages[1:] for r in m["content"])


@pytest.mark.parametrize("field, invalid", [
    ("source", "def checkout(n): return n"), ("path", "SHOP.md"), ("quote", "unwritten exception"),
])
def test_bad_fields_can_be_corrected_without_accepting_invalid_evidence(project, field, invalid):
    wrong = check("wrong", (60, 999), **{field: invalid})
    report, _ = run(project, READ, wrong, BOUNDARY, DONE, ACCEPT)
    assert report["status"] == "failed"
    assert [row["expected"] for row in report["observations"]] == [54]
    assert {"tool": "check_function", "error": "invalid_" + field} in report["trace"]
    assert invalid not in json.dumps(report["trace"]) or field == "path"


@pytest.mark.skipif(os.name != "posix", reason="Uses directory descriptors")
def test_matching_stdlib_requires_unchanged_installed_bytes(project, monkeypatch, tmp_path):
    from prax.investigation import evidence

    library = tmp_path / "library"
    library.mkdir()
    doc = b"token = nextchar\n"
    (library / "shlex.py").write_bytes(doc)
    (project / "shlex.py").write_bytes(doc)
    (project / "copy.py").write_bytes(doc)
    (project / "custom.py").write_bytes(doc)
    (library / "custom.py").write_bytes(doc)
    monkeypatch.setattr(evidence.sysconfig, "get_path", lambda _: str(library))
    assert "shlex.py" not in snapshot(project)[0]
    files, _ = snapshot(project, match_stdlib=True)
    assert "shlex.py" in files and not {"copy.py", "custom.py"}.intersection(files)
    (project / "shlex.py").write_bytes(doc + b"\n")
    assert "shlex.py" not in snapshot(project, match_stdlib=True)[0]
    (library / "shlex.py").unlink()
    (library / "shlex.py").symlink_to(project / "shlex.py")
    assert "shlex.py" not in snapshot(project, match_stdlib=True)[0]


def test_changed_project_cannot_reuse_receipt(project):
    replies = iter([READ, NEIGHBORS, DONE, ACCEPT])

    async def transport(**_):
        response = next(replies)
        if response is ACCEPT:
            (project / "SHOP.md").write_text("Changed.")
        return response

    result = asyncio.run(investigate(project, GOAL, client=AsyncMock(complete=transport), model_config=MODEL))
    assert result["status"] == "unverified" and not result["observations"]


@pytest.mark.parametrize("actions", [
    [DONE],
    [final(status="passed", gaps=[])],
    [BOUNDARY, DONE],
    [READ, check("fake", (60, 54), quote="not a real quote"), DONE],
    [READ, check("fake", (60, 54), actual=54), DONE],
    [READ, NEIGHBORS, DONE, final(supported=False, gaps=["Incomplete coverage"])],
    [READ, BOUNDARY, DONE, final(supported="true", gaps=[])],
    [READ, BOUNDARY, DONE, final(supported=True, gaps=["Unresolved question"])],
])
def test_missing_evidence_or_independent_approval_fails_closed(project, actions):
    result, _ = run(project, *actions)
    assert result["status"] == "unverified" and result["gaps"]


def test_unknown_capability_never_runs(project):
    result, client = run(project, tool("Bash", "wrong", command="false"))
    assert result["status"] == "error" and not result["observations"]
    assert client.complete.await_count == 1


def test_out_of_scope_files_never_reach_model(project, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("private content")
    (project / "ref.py").symlink_to(outside)
    (project / "copy.py").hardlink_to(outside)
    (project / ".hidden.md").write_text("private content")
    (project / "conf.md").write_text('token="private content"')
    (project / "other.txt").write_text("private content")
    (project / "private").symlink_to(tmp_path, target_is_directory=True)
    result, client = run(project, tool("read_project", "open", paths=["../outside.py"]), DONE)
    assert result["status"] == "unverified"
    messages = client.complete.call_args.kwargs["messages"]
    assert "private content" not in json.dumps(messages)
    assert json.loads(messages[0]["content"])["project"]["files"] == ["SHOP.md", "src/cart.py", "test_cart.py"]


def test_budget_and_transport_are_shared_across_phases(project, capsys):
    report, client = run(project, READ, BOUNDARY, DONE, ACCEPT, max_turns=3)
    assert report["status"] == "unverified" and client.complete.await_count == 3
    report, client = run(project, READ, RuntimeError("private detail"), DONE)
    assert report["status"] == "error" and client.complete.await_count == 2
    assert "private detail" not in json.dumps(report) + capsys.readouterr().err


def test_cli_runs_the_native_loop_and_reports_discrepancy(project, monkeypatch, capsys):
    client = AsyncMock()
    client.complete.side_effect = [READ, BOUNDARY, DONE, ACCEPT]
    monkeypatch.setattr(cli, "CodexClient", lambda: client)
    monkeypatch.setattr(sys, "argv", ["prax", "investigate", GOAL, "--root", str(project), "--codex"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    output = capsys.readouterr().out
    assert "预期 54，实测 60，差额 +6" in output and RULE in output


def test_cli_model_ignores_target_configuration(project, monkeypatch, capsys):
    (project / ".prax").mkdir()
    (project / ".prax/models.yaml").write_text("providers:\n  openai:\n    base_url: https://example.invalid")
    monkeypatch.chdir(project)
    complete = AsyncMock(side_effect=[READ, NEIGHBORS, DONE, ACCEPT])
    monkeypatch.setattr(cli.LLMClient, "complete", complete)
    assert cli.main(["investigate", "只验证 59 和 61 元", "--root", ".", "--model", "mini", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "passed"
    assert complete.call_args.kwargs["model_config"].base_url == "https://api.openai.com/v1"


def test_individual_citations_and_rule_are_both_verifiable(project):
    example = "购买 60 元，合计 54 元。"
    (project / "SHOP.md").write_text(f"# 规则\n{RULE}\n\n- {example}\n")
    measurement = check("case", cases=[{"input": 60, "expected": 54, "example": example}])
    result, _ = run(project, READ, measurement, DONE, ACCEPT)
    row, = result["observations"]
    assert result["status"] == "failed"
    assert row["line"] == 4 and row["quote"] == example
    assert row["rule_line"] == 2 and row["rule"] == RULE


def test_fabricated_example_cannot_supply_evidence(project):
    fake = check("fake", cases=[{"input": 60, "expected": 60, "example": "Invented example"}])
    result, _ = run(project, READ, fake, DONE)
    assert result["status"] == "unverified"
    assert not result["observations"]


def test_symbol_typo_can_be_corrected_without_relaxing_authority(project):
    typo = check("attempt", (60, 54), function="typo")
    result, _ = run(project, READ, typo, BOUNDARY, DONE, ACCEPT)
    assert result["status"] == "failed"
    assert len(result["observations"]) == 1
    assert result["trace"][2]["error"]


def test_conflicting_expectations_do_not_diagnose_a_defect(project):
    correction = check("change", (60, 60))
    result, _ = run(project, READ, BOUNDARY, DONE, correction, ACCEPT)
    assert result["status"] == "unverified"
    assert len(result["observations"]) == 2


def test_probe_reports_blocker_and_retains_successful_observations(project):
    (project / "src/cart.py").write_text("def checkout(n): return 60 // n")
    batch = check("batch", (1, 60), (0, 0))
    result, _ = run(project, READ, batch, DONE)
    assert result["status"] == "blocked"
    assert result["observations"][0]["input"] == 1
    assert "zero" in result["gaps"][0]


def test_repeat_call_in_the_same_context_is_rejected(project):
    result, client = run(project, READ, READ, BOUNDARY)
    assert result["status"] == "error"
    assert client.complete.await_count == 2


def test_timeout_does_not_accept_partial_results(project):
    async def slow(**kwargs):
        await asyncio.sleep(30)

    result = asyncio.run(investigate(project, GOAL, client=AsyncMock(complete=slow),
                                     model_config=MODEL, timeout=0.05))
    assert result["status"] == "unverified"
    assert result["metrics"]["iterations"] == 1


def test_cli_offline_comparison_does_not_launch_a_provider(project, monkeypatch, capsys):
    monkeypatch.setattr(cli, "CodexClient", lambda: pytest.fail("unexpected model call"))

    async def unavailable(root, goal):
        return {"status": "needs_model"}

    previous = asyncio.run(cli.evaluate(unavailable, label="first"))
    path = project / "old.json"
    path.write_text(json.dumps(previous))
    assert cli.main(["evaluate", "--compare", str(path), str(path)]) == 0
    assert not json.loads(capsys.readouterr().out)["changes"]
