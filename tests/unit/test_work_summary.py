"""Offline work summaries use recorded evidence, never a second model call."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

from prax.commands import work
from prax.core.orchestrator_loop import OrchestrationOutcome


def test_impact_requires_matching_version_and_attempt():
    receipt = {"attempt": 2, "candidate": "after", "summary": "2 项失败",
               "targets": [{"failed": ["negative"], "quote": "支持负数"}]}
    origin = {"attempt": 2, "candidate": "after", "regression": 2}
    events = [{"step": "failure_origin", "output": origin}]
    proof, impact = work._delivery_brief(receipt, False, events)
    assert "支持负数" in proof and "2 项检查改前通过、改后失败" in impact
    for stale in ({"candidate": "before"}, {"attempt": 1}):
        _, impact = work._delivery_brief({**receipt, **stale}, False, events)
        assert "尚不能确认" in impact
    origin.update(regression=0, both_failed=1)
    assert "改前也失败" in work._delivery_brief(receipt, False, events)[1]
    assert "没有完整" in work._delivery_brief({}, False, events)[0]


def test_dirty_warning_precedes_edits_and_full_report_is_retained(tmp_path, monkeypatch, capsys):
    root = tmp_path / "project"
    root.mkdir()
    path = root / "maths.py"
    path.write_text("v = 1\n")

    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Test",
                        "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", *args],
                       cwd=root, check=True)

    git("init", "-q", "--template=")
    git("add", ".")
    git("commit", "-qm", "initial")
    assert not work.WorkspaceGuard(root).edit_notice()
    path.write_text("v = 2\n")
    git("add", "maths.py")
    path.write_text("v = 3\n")
    (root / "secret.txt").write_text("private")
    console = work.WorkConsole(root)
    console.home = tmp_path / "private"
    monkeypatch.setattr(work.shutil, "which", lambda _: "/fake")
    monkeypatch.setattr(console, "test_tools", lambda: True)
    journal = work.RunJournal(str(console.home), "20261221-110253-8555bb")
    route = work.TaskRoute("edit_run", "核对计算结果", ("测试",), local_acceptance="repair")
    monkeypatch.setattr(work, "LocalAcceptance", lambda *a, **kw: SimpleNamespace(original={}))
    initial = work.WorkspaceGuard(root)
    monkeypatch.setattr(console, "git_guard", lambda **kw: initial)

    def deliver(gate, worker, instruction, *, guard, **kwargs):
        assert "开工前已有 2 个文件变动" in instruction
        assert "secret.txt" not in instruction and "归属不明" in instruction
        assert "复用能直接验证目标的已有断言" in instruction
        assert "开工前已有 2 个文件变动" in capsys.readouterr().out
        assert guard.check().passed
        journal.record("step", output={"text": "执行器的原文"})
        journal.record("existing_control", output={"path": "tests/test_maths.py"})
        journal.record("link_audit", output={"items": [{"action": "keep", "unchanged": True}]})
        target = {"failed": [], "missing": [], "passed": 1, "cases": [["test_min", "pass"]],
                  "anchors": [{"path": "tests/test_maths.py", "line": 8}],
                  "quote": "核对计算结果", "expect": "单个输入返回原值"}
        journal.record("acceptance", output={"verified": True, "targets": [target],
                                             "summary": "pytest · 通过 1"})
        return OrchestrationOutcome("verified", 1, True)

    monkeypatch.setattr(work, "deliver", deliver)
    progress = work.ConsoleProgress(root=root)
    _, code = console.execute(route.summary, "", route, journal, progress)
    assert code == 0
    output = capsys.readouterr().out
    assert all(text in output for text in ("交付 ·", "核对计算结果", "依据 · pytest", "影响 ·", "--result"))
    assert output.count("tests/test_maths.py:8") == 1
    assert "test_min" not in output and "执行器的原文" not in output
    console.inspect_run("结果", journal.run_id, "")
    details = capsys.readouterr().out
    assert "执行器的原文" in details and "test_min" in details
    console.inspect_run("过程", journal.run_id, "")
    trace = capsys.readouterr().out
    assert "开工前已有 2 个文件变动" in trace
    assert "选用已有断言" in trace and "确认 1 条未受本次修改影响" in trace
    path.write_text("v = 4\n")
    assert not initial.check(["maths.py"]).passed
    assert (root / "secret.txt").read_text() == "private"
