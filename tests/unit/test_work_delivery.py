"""Public work CLI, with isolated fake model transports and real sandboxed pytest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from prax.commands import work
from prax.core.codex_cli_executor import CodexCliExecutor, CodexExecutionResult

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin", reason="native offline test sandbox"
)
REQUEST = "修复 twice，让正负数都返回两倍，在本地跑测试并验收。"
PROBE = "from calc import twice\ndef test_negative(): assert twice(-1) == -2\n"
ORIGINAL = "from calc import twice\ndef test_positive(): assert twice(2) == 4\n"
WORKER_CLAIM = "WORKER_CONTENT 我已完成，所有检查通过"


def _plan(required):
    form = {
        "mode": "edit_run",
        "summary": "修复两倍计算",
        "steps": ["改动", "测试"],
        "network": False,
        "diagnosis": "none",
        "local_acceptance": "repair",
        "conversation_source": "none",
        "questions": [],
        "reference_project": "",
        "reference_material": "none",
        "local_instruction": "",
        "guide_ids": [],
        "relevant": [],
        "review_first": False,
    }
    return {name: form[name] for name in required}


def _review(scenario, payload):
    """A reviewer claiming readiness must still face an independent execution."""
    again = bool(payload["prior_targets"])
    independent = not scenario.omit_probe
    form = {
        "status": "ready",
        "findings": [],
        "assessment": "核对正数和负数",
        "criterion": "应返回两倍",
        "evidence": ["calc.py"],
        "tests": ["test_calc.py"],
        "strategy": "",
        "probe_path": "",
        "probe_source": "",
        "targets": [],
    }
    if again:
        assert payload["prior_probe_sources"].get("test_negative.py") == PROBE or (
            payload.get("failed_probe_sources", {}).get("test_negative.py") == PROBE
        )
        form["link_audit"] = [
            {"id": 1, "action": "keep", "assertion": 1, "reason": "负数也需返回两倍"}
        ]
    else:
        if independent:
            form.update(probe_path="test_negative.py", probe_source=PROBE)
        test = "test_negative" if independent else "test_positive"
        path = "test_negative.py" if independent else "test_calc.py"
        form["targets"] = [
            {
                "quote": "修复 twice",
                "expect": "返回两倍",
                "checks": [{"path": path, "test": test, "assertion": 1}],
            }
        ]
    return form


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    root = tmp_path / "math project"
    root.mkdir()
    home = tmp_path / "user"
    (home / ".prax").mkdir(parents=True)
    (home / ".prax/models.yaml").write_text("""providers:
  fake:
    base_url: https://offline.invalid
    format: openai
    models:
      - name: local-plan
      - name: local-review
""")
    worker = tmp_path / "codex"
    worker.write_text(
        '#!/bin/sh\n[ "$*" = "login status" ] || exit 97\necho "Logged in"\n'
    )
    worker.chmod(0o700)
    monkeypatch.chdir(tmp_path)
    for k, v in {
        "HOME": home,
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "PRAX_PLANNER_MODEL": "local-plan",
        "PRAX_REVIEW_MODEL": "local-review",
        "PRAX_TASK_SECONDS": "600",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "XDG_DATA_HOME": home / ".local/share",
    }.items():
        monkeypatch.setenv(k, str(v))
    # Positive inputs need a fix, while negative inputs already work on the old implementation.
    (root / "calc.py").write_text("def twice(x): return x if x > 0 else x * 2\n")
    (root / "test_calc.py").write_text(ORIGINAL)
    (root / "AGENTS.md").write_text("Keep all tests offline.\n")
    for args in (
        ["init", "--template=", "-q"],
        ["add", "."],
        ["commit", "-qm", "baseline"],
    ):
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=local@example.invalid",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=root,
            check=True,
        )
    state = SimpleNamespace(
        calls=[],
        prompts=[],
        implementations=["x * 2"],
        omit_probe=False,
        disconnect=False,
        root=root,
        executor=worker,
        mode="edit_run",
    )
    state.run = lambda *args: work.main(["--root", str(root), *args])

    async def respond(self, url, *, json, headers):
        assert url == "https://offline.invalid/chat/completions" and "tools" not in json
        model = json["model"]
        state.calls.append(model)
        messages = json["messages"]
        payload = decode(messages[-1]["content"])
        if model == "local-plan":
            assert payload["current_request"] == REQUEST
            schema = decode(messages[0]["content"].splitlines()[-1])
            answer = _plan(schema["required"])
            if state.mode == "edit":
                answer.update(mode="edit", steps=["修改"], local_acceptance="none")
        else:
            assert model == "local-review"
            assert "WORKER_CONTENT" not in str(messages)
            if state.disconnect and state.calls.count("local-review") == 1:
                raise httpx.ReadTimeout("fixture interrupted")
            answer = _review(state, payload)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {"message": {"content": encode(answer)}, "finish_reason": "stop"}
                ]
            },
        )

    async def write(self, prompt, **options):
        assert (
            options["sandbox"] == "workspace-write"
            and Path(options["cwd"]).resolve() == root.resolve()
        )
        state.calls.append("worker")
        state.prompts.append(prompt)
        implementation = state.implementations.pop(0)
        (root / "calc.py").write_text(f"def twice(x): return {implementation}\n")
        return CodexExecutionResult(WORKER_CLAIM)

    encode, decode = json.dumps, json.loads
    monkeypatch.setattr(httpx.AsyncClient, "post", respond)
    monkeypatch.setattr(CodexCliExecutor, "run", write)
    return state


def _events(task):
    console = work.WorkConsole(task.root)
    assert console.root.resolve() == task.root.resolve()
    assert not console.home.resolve().is_relative_to(task.root.resolve())
    (path,) = (console.home / ".prax/runs").glob("*/journal.jsonl")
    events = [json.loads(line) for line in path.read_text().splitlines()]
    return lambda name: [row["output"] for row in events if row["step"] == name]


def test_review_reconnect_does_not_replay_edits_and_saved_results_are_read_only(
    delivery, capsys
):
    task = delivery
    task.disconnect = True
    assert task.run(REQUEST) == 0
    assert task.calls == ["local-plan", "worker", "local-review", "local-review"]
    rows = _events(task)
    assert len(rows("review_recovery")) == len(rows("review_restored")) == 1
    assert len(rows("acceptance_tests")) == 1
    assert rows("acceptance")[-1]["verified"] and rows("conclusion")[-1]["verified"]
    assert rows("acceptance")[-1]["targets"][0]["passed"] == 1
    assert "目标 1" in capsys.readouterr().out
    task.executor.unlink()
    assert task.run("--result") == 0
    assert "修复 twice" in capsys.readouterr().out
    assert task.run("--trace") == 0
    assert "pytest" in capsys.readouterr().out
    assert len(task.calls) == 4
    assert len(_events(task)("acceptance_tests")) == 1


@pytest.mark.parametrize("fixed", [True, False])
def test_retry_must_replay_the_failed_case_even_when_both_models_claim_success(
    delivery, fixed
):
    task = delivery
    task.implementations = ["abs(x) * 2", "x * 2" if fixed else "abs(x) * 2"]
    code = task.run(REQUEST)
    assert (code == 0) is fixed
    assert task.calls == [
        "local-plan",
        "worker",
        "local-review",
        "worker",
        "local-review",
    ]
    rows = _events(task)
    first, last = rows("acceptance_tests")
    assert first["pass"] == 1 and first["failure"] == 1
    (failed,) = [name for name, status in first["cases"] if status == "failure"]
    assert "test_negative" in failed and "test_negative" in task.prompts[1]
    assert (
        first["probes"] == last["probes"] and first["case_files"] == last["case_files"]
    )
    assert dict(last["cases"])[failed] == ("pass" if fixed else "failure")
    assert (task.root / "test_calc.py").read_text() == ORIGINAL
    assert not (task.root / "test_negative.py").exists()
    assert rows("acceptance")[0]["verified"] is False
    assert rows("acceptance")[-1]["verified"] is fixed
    assert rows("conclusion")[-1]["verified"] is fixed
    assert rows("outcome")[-1]["verified"] is fixed


def test_missing_independent_evidence_is_not_a_delivery(delivery):
    delivery.omit_probe = True
    assert delivery.run(REQUEST) != 0
    assert delivery.calls == ["local-plan", "worker", "local-review"]
    rows = _events(delivery)
    assert not rows("acceptance_tests")
    assert (
        not rows("acceptance")[-1]["verified"]
        and not rows("conclusion")[-1]["verified"]
    )


def test_unavailable_worker_cannot_write_or_claim_verification(delivery):
    before = (delivery.root / "calc.py").read_bytes()
    delivery.executor.unlink()
    assert delivery.run(REQUEST) != 0
    assert "worker" not in delivery.calls and "local-review" not in delivery.calls
    assert (delivery.root / "calc.py").read_bytes() == before


def test_environment_check_does_not_send_a_model_request(delivery, capsys):
    assert delivery.run("--check") == 0
    assert "已登录" in capsys.readouterr().out
    delivery.executor.write_text("#!/bin/sh\nexit 1\n")
    assert delivery.run("--check") != 0
    assert "codex login" in capsys.readouterr().out
    assert not delivery.calls


def test_edit_without_independent_acceptance_is_not_success(delivery):
    delivery.mode = "edit"
    assert delivery.run(REQUEST) != 0
    assert delivery.calls == ["local-plan", "worker"]
    assert (delivery.root / "calc.py").read_text() == "def twice(x): return x * 2\n"
    assert not _events(delivery)("acceptance_tests")
    assert not _events(delivery)("outcome")[-1]["verified"]
    assert not _events(delivery)("acceptance")[-1]["verified"]


def test_read_only_flag_blocks_a_planner_requesting_edits(delivery):
    before = (delivery.root / "calc.py").read_bytes()
    assert delivery.run("--read-only", REQUEST) != 0
    assert delivery.calls == ["local-plan"]
    assert (delivery.root / "calc.py").read_bytes() == before


@pytest.mark.parametrize("run_id", ["", "  ", "bad", "../other", "20260102-030405-abcdef extra"])
def test_explicit_resume_rejects_bad_ids_before_dispatch(run_id, capsys):
    with pytest.raises(SystemExit) as failure:
        work.main(["--resume", run_id])
    assert failure.value.code == 2
    assert "运行编号" in capsys.readouterr().err


def test_explicit_resume_keeps_the_requested_id():
    run_id = "20260102-030405-abcdef"
    assert work._options(["--resume", run_id])[1] == "续跑 " + run_id


def test_idle_progress_is_a_local_query(delivery, capsys):
    assert delivery.run("进度") == 2
    assert "记录" in capsys.readouterr().err
    assert not delivery.calls


def test_check_does_not_promise_python_acceptance_in_a_node_project(tmp_path, capsys):
    (tmp_path / "package.json").write_text("{}")
    assert not work.WorkConsole(tmp_path).test_tools()
    answer = capsys.readouterr().out
    assert "无法确认" in answer and "pytest" not in answer
