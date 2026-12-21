"""Experimental macOS execution of an explicitly approved, trusted snapshot."""

from __future__ import annotations

import asyncio
import json
import sys
import sysconfig
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from . import api_runner, flow

_SANDBOX = "/usr/bin/sandbox-exec"
_TIMEOUT = 5
_MAX_OUTPUT = 8192
_BLOCKED = "Sandboxed Python execution unavailable or limit exceeded."
DATA_SUFFIXES = (".json", ".jsonl", ".csv", ".tsv", ".txt", ".yaml", ".yml")


def write_test_data(root: Path, data):
    """Keep explicitly selected data separate from agent-readable project files."""
    for name, content in (data or {}).items():
        if (not name.casefold().endswith(DATA_SUFFIXES) or not name.isprintable()
                or "\\" in name or ":" in name or any(not p or p.startswith(".") for p in name.split("/"))):
            raise ValueError("Invalid test data path.")
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(content.encode("utf-8"))

# dyld opens / during startup. Only the runtime and this copy need subtree reads.
_PROFILE = """
(version 1)
(deny default)
(allow process-exec (literal (param "PYTHON")))
(allow file-read* (literal "/") (literal (param "PYTHON"))
       (literal (param "LIBPYTHON")) (subpath (param "STDLIB"))
       (subpath (param "SNAPSHOT")))
(deny file-read* (subpath (string-append (param "STDLIB") "/site-packages")))
"""

# A leading NUL distinguishes an interpreter that started from sandbox setup failure.
_BOOTSTRAP = r"""
import os, runpy, sys
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
os.write(1, b"\0")
runpy.run_path(sys.argv[0], run_name="__main__")
"""


async def _execute(root: Path, path: str, request: bytes | None) -> tuple[int, str]:
    python = Path(sys._base_executable).resolve(strict=True)
    stdlib = Path(sysconfig.get_path("stdlib")).resolve(strict=True)
    lib = stdlib.parent / f"lib{stdlib.name}.dylib"
    if sysconfig.get_config_var("PYTHONFRAMEWORK"):
        lib = Path(sys.base_prefix) / "Python"
    bootstrap = _BOOTSTRAP if request is None else flow.BOOTSTRAP + "\n" + api_runner.BOOTSTRAP
    stdin = asyncio.subprocess.DEVNULL if request is None else asyncio.subprocess.PIPE
    proc = await asyncio.create_subprocess_exec(
        _SANDBOX, f"-DPYTHON={python}", f"-DSTDLIB={stdlib}", f"-DLIBPYTHON={lib.resolve()}",
        f"-DSNAPSHOT={root}", "-p", _PROFILE, str(python), "-I", "-S", "-B", "-X", "utf8",
        "-c", bootstrap, path, cwd=root, env={}, start_new_session=True,
        stdin=stdin, stderr=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, limit=_MAX_OUTPUT,
    )
    try:
        if request is not None:
            proc.stdin.write(request)
            proc.stdin.close()
        data = bytearray()
        while chunk := await proc.stdout.read(_MAX_OUTPUT + 2 - len(data)):
            data.extend(chunk)
            if len(data) > _MAX_OUTPUT + 1:
                raise ValueError
        code = await proc.wait()
    finally:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        # Drain the pipe after killing a noisy script so a paused reader can close.
        await proc.communicate()
    if code < 0 or not data.startswith(b"\0"):
        raise ValueError
    return code, data[1:].decode("utf-8")


async def _run_snapshot(files: dict[str, str], path: str, request: bytes | None, *, data=None) -> tuple[int, str]:
    try:
        if sys.platform != "darwin" or path not in files or not path.endswith(".py"):
            raise ValueError
        with TemporaryDirectory(prefix="prax-investigate-") as tmp:
            root = Path(tmp).resolve(strict=True)
            write_test_data(root, data)
            for name, source in files.items():
                if not name.endswith((".py", ".md")) or any(p in {"", ".", ".."} for p in name.split("/")):
                    raise ValueError
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(source.encode("utf-8"))
            return await asyncio.wait_for(_execute(root, path, request), timeout=_TIMEOUT)
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError, asyncio.TimeoutError):
        raise ValueError(_BLOCKED) from None


async def run_python(files: dict[str, str], path: str) -> tuple[int, str]:
    """Run one snapshot entry with no arguments. Never fall back to a bare interpreter."""
    return await _run_snapshot(files, path, None)


async def run_scenario(files: dict[str, str], path: str, scenario: dict, *, data=None) -> tuple[int, str]:
    """Call a sequence of public functions or methods in one fresh, approved snapshot."""
    try:
        request = api_runner.encode_scenario(scenario)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return 1, "Invalid API scenario."
    count = len(scenario["steps"])
    code, output = await _run_snapshot(files, path, request, data=data)
    if not output or (code == 0 and output.count("\n") != count):
        return 1, output + "API scenario ended unexpectedly."
    return code, output


async def run_traced_scenario(files: dict[str, str], path: str, scenario: dict) -> tuple[int, str, list]:
    """Only the operator can add tracing. Keep results and trace within the same byte cap."""
    request = json.loads(api_runner.encode_scenario(scenario))
    request["trace_api"] = True
    raw = json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    code, data = await _run_snapshot(files, path, raw)
    output, marker, suffix = data.partition("\0")
    if code:
        return code, output, []
    if not marker or output.count("\n") != len(scenario["steps"]):
        raise ValueError("Incomplete API trace.")
    try:
        events = json.loads(suffix)
        validate_flow(events, len(scenario["steps"]), files[path])
    except (TypeError, RecursionError, ValueError):
        raise ValueError("Invalid API trace.") from None
    return code, output, events


def validate_flow(events, steps: int, source: str):
    """Validate untrusted trace rows before forwarding them to a model or replaying."""
    if (not isinstance(events, list) or len(events) > 80
            or len(json.dumps(events, ensure_ascii=False, separators=(",", ":")).encode()) > 6144):
        raise ValueError
    line_count, previous = source.count("\n") + 1, 1
    for i, event in enumerate(events):
        if not isinstance(event, list) or len(event) != 4:
            raise ValueError
        step, fn, line, changes = event
        if (type(step) is not int or not previous <= step <= steps or type(line) is not int
                or not isinstance(changes, dict) or not isinstance(fn, str)):
            raise ValueError
        previous = step
        if event[1:] == ["", 0, {}] and i == len(events) - 1:
            continue
        if not fn or not fn.isprintable() or not 1 <= line <= line_count:
            raise ValueError
        for name, value in changes.items():
            if not name.isidentifier():
                raise ValueError
            if type(value) is bool or (type(value) is int and -9999 <= value <= 9999):
                continue
            if isinstance(value, list) and len(value) > 16:
                raise ValueError
            for size in value if isinstance(value, list) else [value]:
                if (not isinstance(size, str) or not size.startswith("str:") or not size[4:].isdecimal()
                        or len(size) > 7 or int(size[4:]) > 256):
                    raise ValueError
