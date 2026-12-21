import asyncio
import ctypes
import sys
import tempfile
from pathlib import Path

import pytest

from prax.investigation import runner

pytestmark = pytest.mark.asyncio
mac = pytest.mark.skipif(
    sys.platform != "darwin" or not Path(runner._SANDBOX).is_file(),
    reason="requires the macOS sandbox",
)


async def test_unsupported_platform_never_launches(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: pytest.fail("spawned"))
    with pytest.raises(ValueError) as error:
        await runner.run_python({"entry.py": "pass"}, "entry.py")
    assert str(error.value) == runner._BLOCKED


@mac
async def test_only_exact_snapshot_python_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for entry, extra in [
        ("missing.py", "other.py"), ("notes.md", "notes.md"),
        ("../outside.py", "../outside.py"), ("entry.py", str(tmp_path / "outside.md")),
        ("entry.py", "dir/../../outside.py"), ("entry.py", "other.txt"),
    ]:
        with pytest.raises(ValueError):
            await runner.run_python({"entry.py": "pass", extra: ""}, entry)
    assert not list(tmp_path.iterdir())


@mac
async def test_snapshot_imports_argv_cwd_and_only_stdout(monkeypatch):
    monkeypatch.setenv("PRAX_RUNNER_TEST", "host-only")
    entry = "demo/-样 例.py"
    files = {
        "rules.md": "example\r\n",
        "demo/local_value.py": "answer = '结果'",
        entry: r"""
import os, sys
from pathlib import Path
from local_value import answer
assert __name__ == "__main__" and sys.argv == ["demo/-样 例.py"]
assert Path("rules.md").read_bytes() == b"example\r\n"
assert not os.environ and not sys.stdin.read()
print("private diagnostics", file=sys.stderr)
print(answer)
sys.exit(7)
""",
    }
    assert await runner.run_python(files, entry) == (7, "结果\n")
    assert await runner.run_python({"bad.py": "raise ValueError('private')"}, "bad.py") == (1, "")


@mac
async def test_no_external_reads_writes_or_new_processes(tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("private")
    script = f"""
import subprocess, sys
from pathlib import Path
for operation in [
    lambda: Path({str(outside)!r}).read_text(),
    lambda: Path({str(outside)!r}).write_text("changed"),
    lambda: Path("entry.py").write_text("changed"),
    lambda: Path("new.md").write_text("new"),
    lambda: subprocess.run([sys.executable, "-c", "pass"]),
]:
    try:
        operation()
    except PermissionError:
        continue
    raise AssertionError("unexpected permission")
"""
    assert await runner.run_python({"entry.py": script}, "entry.py") == (0, "")
    assert outside.read_text() == "private"


@mac
async def test_setup_failure_never_runs_unconfined(tmp_path, monkeypatch):
    for option, value in [("_PROFILE", "invalid profile"), ("_SANDBOX", str(tmp_path / "absent"))]:
        with monkeypatch.context() as patch:
            patch.setattr(runner, option, value)
            with pytest.raises(ValueError) as error:
                await runner.run_python({"entry.py": "print(1)"}, "entry.py")
            assert str(error.value) == runner._BLOCKED


@mac
async def test_byte_limit_timeout_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    files = {"entry.py": "print('é' * 4096, end='')"}
    assert await runner.run_python(files, "entry.py") == (0, "é" * 4096)
    monkeypatch.setattr(runner, "_TIMEOUT", 0.5)
    for script in ["print('é' * 4096)", "while True: print('x' * 8192)", "import time\ntime.sleep(30)"]:
        with pytest.raises(ValueError) as error:
            await runner.run_python({"entry.py": script}, "entry.py")
        assert str(error.value) == runner._BLOCKED
        assert not list(tmp_path.iterdir())


@mac
async def test_network_policy_and_cancellation(monkeypatch):
    # Query the live child's sandbox directly without making any network requests.
    check = ctypes.CDLL(None).sandbox_check
    spawn = asyncio.create_subprocess_exec
    started = asyncio.get_running_loop().create_future()

    async def capture(*args, **kwargs):
        proc = await spawn(*args, **kwargs)
        started.set_result((proc, kwargs["cwd"]))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    task = asyncio.create_task(runner.run_python({"entry.py": "import time\ntime.sleep(30)"}, "entry.py"))
    try:
        proc, root = await asyncio.wait_for(started, 2)
        for _ in range(100):
            if check(proc.pid, b"network-outbound", 0):
                break
            await asyncio.sleep(0.01)
        assert check(proc.pid, b"network-outbound", 0) == 1
        assert check(proc.pid, b"network-inbound", 0) == 1
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert proc.returncode is not None and not root.exists()
