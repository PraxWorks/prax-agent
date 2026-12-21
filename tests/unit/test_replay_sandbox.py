"""Exercise the default offline runner, including its platform failure paths."""
import subprocess
import sys

import pytest

from prax.core import local_replay as replay
from prax.core import replay_sandbox


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_unsupported_or_missing_sandbox_never_invokes_the_suite(tmp_path, monkeypatch, platform):
    name = "test_no_run.py"
    (tmp_path / name).write_text("def test_no_run(): raise AssertionError\n")
    plan = replay.suite(tmp_path, [name])
    monkeypatch.setattr(replay_sandbox.sys, "platform", platform)
    monkeypatch.setattr(replay_sandbox, "_SANDBOX", str(tmp_path / "missing"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected process"))
    with pytest.raises(replay.EvidenceError, match="离线沙箱") as exc:
        replay._run(plan, 5)
    assert exc.value.phase == "harness"


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS")
def test_failed_sandbox_start_is_not_a_test_failure(tmp_path, monkeypatch):
    name = "test_no_run.py"
    (tmp_path / name).write_text("def test_no_run(): raise AssertionError\n")
    monkeypatch.setattr(replay_sandbox, "_SANDBOX", "/usr/bin/false")
    with pytest.raises(replay.EvidenceError, match="沙箱启动失败") as exc:
        replay._run(replay.suite(tmp_path, [name]), 5)
    assert exc.value.phase == "harness"
    assert not (tmp_path / ".prax-junit.xml").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="requires system replay sandbox")
def test_real_pytest_copy_and_child_process_are_confined_without_codex(tmp_path, monkeypatch):
    root = tmp_path / "project"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    outside = tmp_path / "host"
    outside.write_text("unchanged")
    (root / "src").mkdir()
    (root / "src/value.py").write_text("VALUE = 42\n")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("CODEX_HOME", str(outside))
    probe = f"""
from pathlib import Path
import os, socket, tempfile
assert 'CODEX_HOME' not in os.environ
assert Path.home().is_relative_to(Path.cwd())
assert Path(tempfile.gettempdir()).is_relative_to(Path.cwd())
with tempfile.NamedTemporaryFile() as f:
    assert Path(f.name).is_relative_to(Path.cwd())
Path('copy-output').write_text('local')
def denied(action):
    try:
        action()
    except PermissionError:
        return
    raise AssertionError('expected sandbox denial')
denied(lambda: Path({str(outside)!r}).write_text('unexpected'))
denied(lambda: Path({str(root / 'unexpected')!r}).write_text('unexpected'))
denied(lambda: socket.socket().bind(('127.0.0.1', 0)))
denied(lambda: socket.socket().connect(('127.0.0.1', 1)))
"""
    (root / "test_isolation.py").write_text(f"""
import subprocess, sys
from value import VALUE
def test_copy():
    assert VALUE == 42
    exec({probe!r}, {{}})
def test_child():
    subprocess.run([sys.executable, '-B', '-c', {probe!r}], check=True)
""")
    before = replay.capture(root)
    result, record = replay.replay(root, before, ["test_isolation.py"], {}, timeout=20)
    assert result.passed and record["pass"] == 2
    assert outside.read_text() == "unchanged"
    assert replay.capture(root) == before


@pytest.mark.skipif(sys.platform != "darwin", reason="requires macOS and its system Git")
def test_scratch_git_works_without_access_to_host_repository(tmp_path, monkeypatch):
    outside = tmp_path / "host"
    work = tmp_path / "copy"
    work.mkdir()
    scratch = work / "tmp"
    scratch.mkdir()
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    subprocess.run(["git", "init", "-q", str(outside)], check=True)

    def git(*args, check=True):
        cmd, env = replay_sandbox.command(work, scratch, "pytest", ["git", *args])
        assert env["HOME"] == str(scratch)
        return subprocess.run(cmd, cwd=work, env=env, timeout=15, capture_output=True, check=check)

    git("init", "-q")
    (work / "subject").write_text("test")
    git("add", "subject")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "local")
    assert b"local" in git("log", "-1", "--oneline").stdout
    assert git("-C", str(outside), "config", "--local", "user.name", "denied", check=False).returncode
    assert b"denied" not in (outside / ".git/config").read_bytes()
