"""Console summaries use only safe, observable event data."""

import shlex
from unittest.mock import Mock

import pytest

from prax.core.console_progress import ConsoleProgress


def send(view, kind, *, started=False, **item):
    view.event({"type": "item.started" if started else "item.completed", "item": {"type": kind, **item}})


def command(view, cmd, code=0, output=""):
    send(view, "command_execution", command=cmd, exit_code=code, aggregated_output=output)


@pytest.fixture
def project(tmp_path):
    base = tmp_path / "demo project"
    path = base / "lib" / "main.dart"
    path.parent.mkdir(parents=True)
    path.write_text("private contents")
    return base


def test_shell_pipeline_and_completion_by_id(project):
    lines = []
    view = ConsoleProgress(lines.append, root=project)
    batch = "cd lib && nl -ba main.dart | sed -n '15,34p'; git diff --stat"
    send(view, "command_execution", command="/bin/zsh -lc " + shlex.quote(batch), started=True, id="cmd")
    send(view, "command_execution", id="cmd", exit_code=0)
    assert len(lines) == 2
    for line in lines:
        assert "main.dart" in line and "15–34" in line and "git diff" in line
        assert "zsh" not in line and "--stat" not in line
    assert "#1" in lines[-1] and "完成" in lines[-1]


def test_search_count_only_for_supported_output(project):
    lines = []
    view = ConsoleProgress(lines.append, root=project)
    command(view, "rg -c private lib/main.dart", output="27\n")
    assert "命中 27 行" in lines[-1] and "lib/main.dart" in lines[-1]
    command(view, "rg -c private lib/main.dart | head", output="1234")
    command(view, "rg -n private lib/main.dart", output="private\nprivate\n")
    command(view, "rg -c private lib/main.dart", output="999\nprivate\n")
    command(view, "rg false lib/main.dart", 1)
    assert "未命中" in lines[-1]
    command(view, "rg false lib/main.dart", 2)
    assert "失败" in lines[-1] and "退出码 2" in lines[-1]
    assert all("private" not in x and "1234" not in x and "999" not in x for x in lines)
    assert not any("命中 " in x for x in lines[1:4])


@pytest.mark.parametrize("cmd", ["/bin/zsh -lc \"rg -n -g '*.dart' 'a|b' lib\"", "grep -rnE 'a|b' lib"])
def test_search_returned_rows_and_verified_sources(project, cmd):
    lines, history = [], []
    view = ConsoleProgress(lines.append, root=project, on_activity=history.append)
    for name in ("two.dart", "three.dart"):
        (project / "lib" / name).touch()
    output = ("lib/main.dart:11:private\nlib/main.dart:12:private\n"
              f"{project}/lib/two.dart:32:hidden\nlib/three.dart:7:secret")
    command(view, cmd, output=output)
    for summary in (lines[-1], history[-1]):
        assert "返回 4 行" in summary and "lib/main.dart、lib/two.dart" in summary
        assert all(s not in summary for s in ("命中", "private", "secret", "hidden", "three", str(project)))


def test_search_ignores_non_source_and_malformed_prefixes(project):
    view = ConsoleProgress(lambda _: None, root=project)
    (project / "logs").mkdir()
    for name in ("logs/event.py", "data.log", "token.py"):
        (project / name).touch()
    output = ("logs/event.py:1:private\ndata.log:2:private\ntoken.py:3:private\n"
              "lib/main.dart:bad:private\ntext lib/main.dart:4:private\n"
              "/Users/person/a.dart:3:private\nmissing.py:1:private\n")
    command(view, "rg -n private", output=output)
    assert view.stage == "#1 搜索源码 · 返回 7 行"


@pytest.mark.parametrize("cmd", ["rg --count a lib", "rg -nc a lib", "rg --count-matches a lib",
                                 "rg --files", "rg -n a lib 2>/dev/null", "grep a lib > lib/main.dart",
                                 "rg a lib | head", "rg --json a", "grep a lib; echo b"])
def test_nonordinary_search_does_not_interpret_output(project, cmd):
    view = ConsoleProgress(lambda _: None, root=project)
    command(view, cmd, output="lib/main.dart:1:secret\n")
    assert all(s not in view.stage for s in ("返回", "命中", "main.dart", "secret"))


def test_absolute_and_sensitive_paths(project):
    lines = []
    history = []
    view = ConsoleProgress(lines.append, root=project, on_activity=history.append)
    command(view, "cat " + shlex.quote(str(project / "lib/main.dart")))
    assert "lib/main.dart" in lines[-1]
    outside = project.parent / "exposed.py"
    outside.write_text("private")
    (project / "linked.py").symlink_to(outside)
    for name in (".ai-local/private.py", "logs/server.java", "secrets.py", "credentials.md"):
        path = project / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("secret")
        command(view, "cat " + name)
    for cmd in ["cat linked.py", "cat ../exposed.py", "cat /Users/person/hidden.py",
                "cat ~/.ssh/id_rsa", "echo private; curl https://example.test/abc", "git log --grep=private",
                "unknown private", "cat 'unterminated", "curl /tmp/private.log", "cat .env"]:
        command(view, cmd, 7, "never copy any output")
    for substring in ("linked", "hidden", "exposed", "Users", "person", "private", "example", "secret",
                      "credentials", "server", "output", "demo project", ".ssh", ".env", "/tmp"):
        assert substring not in "\n".join(lines + history)


def test_callback_is_activity_only(project):
    lines, history = [], []
    view = ConsoleProgress(lines.append, root=project, on_activity=history.append)
    view.phase("核查阶段")
    view.report("任意文字")
    send(view, "agent_message", text="公开进度")
    send(view, "reasoning", text="private")
    view.event({"type": "error", "message": "private"})
    assert not history and "公开进度" in lines[2]
    command(view, "/bin/zsh -lc 'curl private'", 7)
    assert len(history) == 1 and "curl" in history[0] and "退出码 7" in history[0]
    assert "private" not in "".join(history + lines)
    assert "[  0s]" not in history[0]


def test_change_and_collaboration(project):
    history = []
    view = ConsoleProgress(lambda _: None, root=project, on_activity=history.append)
    send(view, "file_change", changes=[{"path": "lib/main.dart", "kind": "update"},
                                       {"path": "/tmp/private", "kind": "add"},
                                       {"path": "lib/old.py", "kind": "delete"}])
    assert "修改 lib/main.dart" in history[-1] and "删除 lib/old.py" in history[-1]
    send(view, "collab_tool_call", tool="spawn_agent", prompt="private", started=True)
    send(view, "collab_tool_call", tool="wait", result="private", status="failed")
    assert "委派" in history[-2] and "等待" in history[-1] and "失败" in history[-1]
    assert "private" not in "".join(history)


def test_git_and_checks(project):
    view = ConsoleProgress(lambda _: None, root=project)
    command(view, "git -c setting=private status -s")
    assert "git status" in view.stage and "private" not in view.stage
    command(view, "flutter test --no-pub lib/main.dart", 1)
    assert "测试" in view.stage and "lib/main.dart" in view.stage and "失败" in view.stage
    command(view, "make -f Makefile.ai app-analyze")
    assert "静态分析" in view.stage


def test_heartbeat_backs_off_without_faking_activity(monkeypatch):
    lines, history = [], []
    now = [100.0]
    monkeypatch.setattr("prax.core.console_progress.time.monotonic", lambda: now[0])
    view = ConsoleProgress(lines.append, 10, on_activity=history.append)
    command(view, "git status")

    def tick(delay):
        now[0] += delay
        return now[0] > 140

    view.stop = Mock()
    view.stop.wait.side_effect = tick
    view._heartbeat()
    assert len(history) == 1 and view.last == 100
    assert len(lines) == 4 and all("git status" in x for x in lines)
    assert [f"{n} 秒" in s for n, s in zip((10, 20, 40), lines[1:])] == [True] * 3
    command(view, "rg term")
    assert view._delay == 10


@pytest.fixture
def clock(monkeypatch):
    timer = Mock()
    timer.monotonic.return_value = 100
    monkeypatch.setattr("prax.core.console_progress.time", timer)
    return timer.monotonic


def run_until(view, clock, deadline):
    def wait(delay):
        if clock.return_value + delay > deadline:
            return True
        clock.return_value += delay
        return False

    view.stop = Mock()
    view.stop.is_set.return_value = False
    view.stop.wait.side_effect = wait
    view._heartbeat()
    view.finish_check()


def test_compact_wait_is_separate_from_public_progress(clock):
    lines, history = [], []
    view = ConsoleProgress(lines.append, compact=True, on_activity=history.append)
    view.phase("取证 · 初始范围")
    view.event({"type": "turn.started"})
    send(view, "agent_message", text="已查到公开依据")
    clock.return_value = 119
    view.waiting_for("独立复核结果")
    send(view, "reasoning", text="private")
    view.waiting_for("独立复核结果")
    assert len(lines) == 3 and view.last_message == "已查到公开依据"
    run_until(view, clock, 175)
    assert not history and view.last == 100 and view.last_message == "已查到公开依据"
    assert len(lines) == 6
    for seconds, line in zip((25, 50, 75), lines[3:]):
        assert "独立复核结果" in line and f"{seconds} 秒无新进展" in line
        assert all(s not in line for s in ("公开依据", "上次进度", "已开始处理", "private"))

    view.phase("汇总 · 已核实三处引用")
    view.report("阶段发现 · 是否过期仍需确认")
    run_until(view, clock, 200)
    assert "汇总" in lines[-1] and "独立复核" not in lines[-1]
    assert "三处引用" not in lines[-1] and "是否过期" not in lines[-1]


def test_compact_default_wait_and_pending_commands_have_bounded_silence(clock):
    lines = []
    view = ConsoleProgress(lines.append, interval=90, compact=True)
    run_until(view, clock, 130)
    assert "等待中" in lines[0] and "模型回复" in lines[0]
    send(view, "command_execution", started=True, id="private", command="rg private")
    run_until(view, clock, 220)
    assert len(lines) == 5
    for seconds, line in zip((30, 60, 90), lines[2:]):
        assert f"{seconds} 秒无新进展" in line and "命令结果" in line and "1 条尚未结束" in line
        assert "搜索源码" not in line
    assert "private" not in str(lines)


def test_compact_hidden_completion_advances_only_the_work_clock(clock):
    lines, history = [], []
    view = ConsoleProgress(lines.append, compact=True, on_activity=history.append)
    view.local_check = Mock(return_value="文件状态已核对")
    view.on_stall = Mock()
    view.waiting_for("验证结果")
    send(view, "command_execution", started=True, id="a", command="cat private")
    clock.return_value = 124
    send(view, "command_execution", id="a", exit_code=0, aggregated_output="private")
    run_until(view, clock, 125)
    assert len(lines) == 2 and "验证结果" in lines[-1]
    assert "已完成 1 条命令" in lines[-1] and "1 秒无新进展" in lines[-1]
    assert "尚未结束" not in lines[-1] and view.last == 124
    view.local_check.assert_not_called()
    run_until(view, clock, 200)
    view.local_check.assert_called_once()
    view.on_stall.assert_called_once()
    assert view.last == 124 and len(history) == 3 and "本地复核" in history[-1]
    assert "private" not in str(lines + history)


def test_compact_reconnect_takes_precedence_without_discarding_wait(clock):
    lines, history = [], []
    view = ConsoleProgress(lines.append, compact=True, on_activity=history.append)
    view.waiting_for("取证结果")
    view.event({"type": "error", "message": "Reconnecting... 1/5 (private)"})
    run_until(view, clock, 150)
    assert "仍在重连" in lines[-1] and "50 秒" in lines[-1] and "取证结果" not in lines[-1]
    view.event({"type": "connection.restored"})
    run_until(view, clock, 175)
    assert "取证结果" in lines[-1] and "75 秒无新进展" in lines[-1]
    assert len(history) == 2 and view.last == 100 and "private" not in str(lines + history)


def test_subtask_statuses_without_identity_or_messages():
    lines = []
    view = ConsoleProgress(lines.append)
    send(view, "collab_tool_call", tool="wait", agents_states={
        "private-1": {"status": "completed", "message": "private"},
        "private-2": {"status": "running"},
    })
    assert "已完成 1 项" in lines[-1] and "处理中 1 项" in lines[-1]
    assert "private" not in lines[-1]


def test_empty_or_unknown_command_never_leaks_metadata():
    lines = []
    view = ConsoleProgress(lines.append)
    send(view, "command_execution", command=None, id=[], status="failed")
    command(view, "not-a-tool /home/private/file.py")
    assert "失败" in lines[0]
    assert "private" not in "".join(lines)


def test_literal_file_variable_and_pipeline_are_readable(project):
    lines = []
    view = ConsoleProgress(lines.append, root=project)
    command(view, 'f=lib/main.dart; nl -ba "$f" | sed -n "41,48p"')
    assert 'lib/main.dart 第 41–48 行' in lines[-1]
    command(view, 'X=private python3 - <<EOF\nprint("secret")\nEOF')
    assert "private" not in lines[-1] and "secret" not in lines[-1]


def test_long_command_is_identified_once_and_completion_has_same_number(project):
    lines = []
    view = ConsoleProgress(lines.append, root=project)
    batch = "cat lib/main.dart; git diff; git status; git rev-parse --show-toplevel"
    send(view, "command_execution", command=batch, id="one", started=True)
    send(view, "command_execution", command=batch, id="one", exit_code=0)
    assert all("#1" in line for line in lines)
    assert "main.dart" in lines[0] and "main.dart" not in lines[1]
    assert "完成" in lines[1]
