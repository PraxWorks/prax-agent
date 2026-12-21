"""Collect only generated fixtures, with no provider or user configuration."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from prax.core.llm_client import LLMResponse, ModelConfig
from prax.delivery import collect, providers, runtime, score, suites
from prax.delivery.checks import Case, CheckRun
from prax.delivery.journal import read, write

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX snapshots")

_GOAL = "Increase the input integer by one."
_SOURCE = "def plus(n):\n    return n\n"
_TASK = {"id": "plus", "goal": _GOAL}


@pytest.fixture
def trial(tmp_path, monkeypatch):
    suite, batch = tmp_path / "suite", tmp_path / "batch"
    project, checks = suite / "projects/plus", suite / "checks/plus"
    (project / "src").mkdir(parents=True)
    checks.mkdir(parents=True)
    write(suite / "inputs.json", [_TASK])
    (project / "src/plus.py").write_text(_SOURCE)
    (project / "README.md").write_bytes(b"Arithmetic\r\n")
    (checks / "test_private.py").write_text(
        "from plus import plus\ndef test_hidden_example(): assert plus(1) == 2\n")
    args = ["--suite", str(suite), "--output", str(batch), "--label", "trial", "--repeat", "2",
            "--allow-tests", "--codex", "--codex-model", "fixture", "--codex-effort", "low"]
    requests = []

    async def complete(self, **kwargs):
        requests.append(json.dumps(kwargs["messages"]))
        if len(requests) % 3 == 1:
            tool = {"id": "open", "type": "tool_use", "name": "read_project", "input": {"paths": ["src/plus.py"]}}
            return LLMResponse([tool], "tool_use", {"input_tokens": 5})
        if len(requests) % 3 == 2:
            answer = {"decision": "repair", "source": "src/plus.py", "quote": "return n",
                      "preserve": "Integer output", "reason": "Missing increment",
                      "edits": [{"path": "src/plus.py", "old": "return n", "new": "return n + 1"}]}
        else:
            answer = {"approved": True, "reason": "All inputs are incremented"}
        return LLMResponse([{"type": "text", "text": json.dumps(answer)}], "end_turn", {"output_tokens": 1})

    monkeypatch.setattr(providers.CodexClient, "complete", complete)
    return suite, batch, args, requests


@pytest.fixture
def simulated(trial, monkeypatch):
    async def run(files, tests):
        name, = tests
        status = "passed" if "+ 1" in files["src/plus.py"] else "failed"
        return CheckRun((Case(name + "::test_hidden_example", status),), "", 1)

    monkeypatch.setattr(suites, "run_checks", run)
    return trial


def _add_holdout(suite):
    holdout = suite / "holdout/plus"
    holdout.mkdir(parents=True)
    (holdout / "test_negative.py").write_text(
        "from plus import plus\ndef test_negative(): assert plus(-4) == -3\n")


def test_collect_then_grade_without_private_files_in_prompt_or_project(simulated):
    suite, batch, args, requests = simulated
    # No holdout or reference directory exists during collection.
    assert score.main(["--collect", *args]) == 0
    assert len(requests) == 6
    assert all("test_private" not in req and "test_hidden_example" not in req for req in requests)
    manifest = batch / "submissions.json"
    plan = read(manifest)
    assert (batch / "SEALED").read_text().strip() == sha256(manifest.read_bytes()).hexdigest()
    assert plan["settings"]["model"] == "fixture" and plan["settings"]["effort"] == "low"
    assert [row["dir"] for row in plan["runs"]] == ["plus-1", "plus-2"]
    contracts = []
    for row in plan["runs"]:
        assert row["unchanged"] and row["interventions"] == 0
        folder = batch / row["dir"]
        assert {p.name for p in folder.iterdir()} == {"project", "run"}
        assert (folder / "project/src/plus.py").read_text() == _SOURCE
        assert (folder / "project/README.md").read_bytes() == b"Arithmetic\r\n"
        report = folder / "run/report.json"
        assert sha256(report.read_bytes()).hexdigest() == row["report_sha256"]
        contracts.append(read(report)["contract"])
    assert contracts[0]["head"] == contracts[1]["head"]
    assert contracts[0]["snapshot"] == contracts[1]["snapshot"]
    assert contracts[0]["project"] != contracts[1]["project"]
    assert not list(batch.rglob("test_private.py"))
    _add_holdout(suite)
    summary = asyncio.run(score.score(batch, suite))["summary"]
    assert summary["independent"] == summary["planned"] == 2
    assert len(requests) == 6
    assert collect.main(args) == 2 and read(manifest) == plan


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires the macOS test sandbox")
def test_native_collection_and_independent_replay(trial):
    suite, batch, args, requests = trial
    assert collect.main([*args, "--repeat", "1"]) == 0
    _add_holdout(suite)
    assert asyncio.run(score.score(batch, suite))["summary"]["independent"] == 1
    assert len(requests) == 3


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires the macOS test sandbox")
def test_protected_checks_are_separate_and_frozen(trial):
    suite, batch, args, requests = trial
    directory = suite / "regression/plus"
    directory.mkdir(parents=True)
    # Reuse the private acceptance filename. Different test processes must
    # still run both modules, even though their basenames are identical.
    module = directory / "test_private.py"
    module.write_text("from plus import plus\ndef test_keep_integer(): assert type(plus(6)) is int\n")
    assert collect.main([*args, "--repeat", "1"]) == 0
    assert "test_keep_integer" not in str(requests) and not list(batch.rglob(module.name))
    _add_holdout(suite)
    first = asyncio.run(score.score(batch, suite))
    row, = first["rows"]
    assert row["independent"] and row["identity"]["regression"]
    assert set(row["baseline"]) == {"acceptance", "regression", "holdout"}
    module.write_text("def test_other(): pass\n")
    with pytest.raises(ValueError, match="changed"):
        asyncio.run(score.score(batch, suite))
    module.unlink()
    directory.rmdir()
    with pytest.raises(ValueError, match="changed"):
        asyncio.run(score.score(batch, suite))


def test_mutating_the_original_suite_cannot_change_later_attempts(simulated, monkeypatch):
    suite, batch, args, _ = simulated
    calls = []
    deliver = runtime.deliver

    async def change(root, goal, run, access, **kwargs):
        tests = kwargs["acceptance"]
        calls.append((goal, (root / "src/plus.py").read_text(), (tests / "test_private.py").read_text()))
        if len(calls) == 1:
            write(suite / "inputs.json", [])
            (suite / "projects/plus/src/plus.py").unlink()
            (suite / "checks/plus/test_private.py").unlink()
        return await deliver(root, goal, run, access, **kwargs)

    monkeypatch.setattr(runtime, "deliver", change)
    assert collect.main(args) == 0
    assert len(calls) == 2 and calls[0] == calls[1]
    assert all(r["status"] == "ready_for_review" for r in read(batch / "submissions.json")["runs"])


def test_failure_does_not_drop_a_slot_or_leak_upstream_errors(simulated, monkeypatch, capsys):
    suite, batch, args, _ = simulated
    deliver = runtime.deliver

    async def fail(root, *args, **kwargs):
        if root.parent.name == "plus-1":
            raise OSError("sensitive failure")
        return await deliver(root, *args, **kwargs)

    monkeypatch.setattr(runtime, "deliver", fail)
    assert collect.main(args) == 2
    first, second = read(batch / "submissions.json")["runs"]
    assert first["status"] == "error" and first["exception"] == "OSError" and first["unchanged"]
    assert second["status"] == "ready_for_review"
    assert "sensitive failure" not in str(capsys.readouterr()) + str(first)
    _add_holdout(suite)
    summary = asyncio.run(score.score(batch, suite))["summary"]
    assert summary["planned"] == 2 and summary["independent"] == summary["ungraded"] == 1


def test_alias_and_inherited_git_settings_are_isolated(simulated, monkeypatch, tmp_path):
    _, batch, args, requests = simulated
    cwd = Path.cwd()
    config = tmp_path / "gitconfig"
    config.write_text("[commit]\n\tgpgsign = true\n[core]\n\texcludesfile = /not/here\n")
    for key, value in {"GIT_CONFIG_GLOBAL": str(config), "GIT_INDEX_FILE": str(tmp_path / "bad-index"),
                       "GIT_CONFIG_COUNT": "invalid", "GIT_DIR": str(tmp_path / "another")}.items():
        monkeypatch.setenv(key, value)
    original = dict(os.environ)

    class Client(providers.CodexClient):
        def resolve_model(self, name, config):
            assert name == "local" and config == {}
            return ModelConfig("custom", "fixture-model", "", "", "openai")

        async def close(self):
            pass

    monkeypatch.setattr(providers, "LLMClient", Client)
    monkeypatch.setattr(providers, "load_models_config", lambda include_project: {} if not include_project else None)
    assert collect.main([*args[:args.index("--codex")], "--model", "local"]) == 0
    assert Path.cwd() == cwd and dict(os.environ) == original
    assert len(requests) == 6 and not (tmp_path / "bad-index").exists()
    assert read(batch / "submissions.json")["settings"]["model"] == "fixture-model"


@pytest.mark.parametrize("bad", ["../outside", ".git", "x" * 127, "", "a/b"])
def test_reject_unsafe_slot_names(trial, bad):
    suite, batch, args, requests = trial
    write(suite / "inputs.json", [{**_TASK, "id": bad}])
    assert collect.main(args) == 2 and not batch.exists() and not requests


@pytest.mark.parametrize("case", ["output-inside", "output-link", "duplicate", "project-link", "checks-link",
                                  "input-hardlink", "source-hardlink", "private-dir", "untracked-type"])
def test_reject_unsafe_inputs_before_first_request(trial, case, tmp_path):
    suite, batch, args, requests = trial
    source = suite / "projects/plus"
    if case == "output-inside":
        args[3] = str(suite / "new")
    elif case == "output-link":
        batch.symlink_to(tmp_path / "new")
    elif case == "duplicate":
        write(suite / "inputs.json", [_TASK, {**_TASK, "id": "PLUS"}])
    elif case == "project-link":
        (source / "alias").symlink_to(suite / "checks")
    elif case == "checks-link":
        (suite / "checks").rename(suite / "real")
        (suite / "checks").symlink_to(suite / "real")
    elif case == "input-hardlink":
        os.link(suite / "inputs.json", tmp_path / "duplicate")
    elif case == "source-hardlink":
        os.link(source / "src/plus.py", tmp_path / "duplicate")
    elif case == "private-dir":
        (source / ".git").mkdir()
        (source / ".git/x.py").write_text("pass")
    else:
        (source / "example.sh").write_text("exit")
    assert collect.main(args) == 2
    assert not requests and not batch.exists() and not (suite / "new").exists()


def test_requires_permission_and_bounded_repeats(trial):
    _, batch, args, requests = trial
    for invalid in (["--repeat", "0"], ["--repeat", "101"], ["--model", "other"]):
        with pytest.raises(SystemExit):
            collect.main([*args, *invalid])
    args.remove("--allow-tests")
    with pytest.raises(SystemExit):
        collect.main(args)
    assert not requests and not batch.exists()


def test_interruption_preserves_the_plan_and_missing_slots(trial, monkeypatch):
    suite, batch, args, _ = trial

    async def interrupt(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(runtime, "deliver", interrupt)
    monkeypatch.setenv("GIT_DIR", "restored")
    with pytest.raises(asyncio.CancelledError):
        collect.main(args)
    assert os.environ["GIT_DIR"] == "restored"
    assert not (batch / "SEALED").exists() and not list(batch.rglob("test_private.py"))
    _add_holdout(suite)
    summary = asyncio.run(score.score(batch, suite))["summary"]
    assert summary["planned"] == summary["ungraded"] == 2
    assert summary["statuses"] == {"missing": 2}
    (suite / "projects/plus/src/plus.py").write_text("# changed")
    with pytest.raises(ValueError, match="changed"):
        asyncio.run(score.score(batch, suite))
