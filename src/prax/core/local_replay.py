"""Re-run approved project tests in a clean, disposable, offline workspace.

The reviewer can nominate files and propose a new test. It cannot choose an
executable, flags, shell fragments, a working directory or an evidence path.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import replay_sandbox
from .orchestrator_loop import (
    VERIFY_FEATURE_FAIL,
    VERIFY_HARNESS_ERROR,
    VERIFY_PASS,
    VerifyResult,
)

_EXCLUDED = {".git", ".codex", ".ai-local", ".prax", ".ssh", ".aws", ".venv",
             "node_modules", "__pycache__", "target", ".pytest_cache", ".gradle"}
_SENSITIVE = {".npmrc", ".netrc", "credentials", "id_rsa", "id_ed25519", "settings.xml"}
_SAFE_NAME = re.compile(r"[\w./-]{1,380}")
_MAX_INPUT = 256 << 20
_MAX_LOG = 8 << 20
_MAX_DIAGNOSTICS = 8
_PHASE = {"dependency": "依赖解析", "compile": "编译", "import": "导入", "report": "报告核对",
          "assertion": "断言失败", "test_exception": "测试调用异常", "harness": "测试环境或执行异常",
          "skipped": "测试跳过", "collection": "测试收集", "timeout": "执行超时", "limit": "执行资源超限"}


class EvidenceError(Exception):
    """Only supply bounded public diagnostics here."""

    def __init__(self, message, *, phase="report", partial=None):
        super().__init__(message)
        self.phase = phase
        self.partial = partial


def _file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve() != path:
        raise EvidenceError("文件路径不适合安全回读")
    return info


def _read(path, limit):
    info = _file(path)
    if info.st_size > limit:
        raise EvidenceError("单文件超出本次核验范围")
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise EvidenceError("回读时文件已被替换")
        data = stream.read(limit + 1)
    if len(data) != info.st_size or info.st_mtime_ns != _file(path).st_mtime_ns:
        raise EvidenceError("回读时文件发生变化")
    return data


def capture(root: Path, dest: Path | None = None) -> dict[str, str]:
    """Bind all regular source inputs, including visible untracked changes."""
    raw = subprocess.check_output(
        ["git", "--no-optional-locks", "ls-files", "-co", "--exclude-standard", "-z", "--"],
        cwd=root, timeout=35, stderr=subprocess.DEVNULL,
    )
    remaining = _MAX_INPUT
    result = {}
    for name in sorted(set(os.fsdecode(raw).split("\0")) - {""}):
        rel = Path(name)
        if (rel.is_absolute() or ".." in rel.parts or _EXCLUDED.intersection(rel.parts)
                or rel.name in _SENSITIVE or rel.name.startswith(".env")
                or rel.suffix.lower() in {".pem", ".key", ".pfx", ".p12", ".jks"}):
            continue
        src = root / rel
        try:
            mode = src.lstat().st_mode
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(mode):
            continue
        data = _read(src, remaining)
        remaining -= len(data)
        result[name] = hashlib.sha256(data).hexdigest() + f"/{mode & 0o111}"
        if dest is not None:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as out:
                out.write(data)
            target.chmod(0o700 if mode & 0o111 else 0o600)
    return result


def test_kind(name: str) -> str:
    p = Path(name)
    if (p.is_absolute() or name != p.as_posix() or not _SAFE_NAME.fullmatch(name)
            or any(s.startswith((".", "-")) for s in p.parts)
            or _EXCLUDED.intersection(p.parts)):
        raise EvidenceError("测试路径不合法")
    if p.suffix == ".py" and (p.name.startswith("test_") or p.stem.endswith("_test")):
        return "pytest"
    if (p.suffix == ".java" and f"/{name}".count("/src/test/java/") == 1
            and re.fullmatch(r"[A-Za-z_]\w*(?:Test|Tests|TestCase)", p.stem)):
        return "maven"
    raise EvidenceError("仅支持可定位的 pytest 或 Maven 单元测试文件")


@dataclass(frozen=True)
class Suite:
    cwd: Path
    runner: str
    argv: list[str]
    reports: tuple[Path, ...]
    workspace: Path | None = None


def _java_target(root: Path, path: str) -> tuple[Path, str]:
    directory, _, source = ("/" + path).partition("/src/test/java/")
    return root / directory.lstrip("/"), source.removesuffix(".java").replace("/", ".")


def suite(root: Path, files: list[str]) -> Suite:
    if not files or len(files) > 40:
        raise EvidenceError("缺少定向测试或测试范围过大")
    kinds = {test_kind(s) for s in files}
    if len(kinds) != 1:
        raise EvidenceError("需按测试框架分别验收")
    for name in files:
        _file(root / name)
    if kinds == {"pytest"}:
        report = root / ".prax-junit.xml"
        # Pin the node ID base even when the selected folder has its own config.
        from .subtest_runner import PYTEST_ENTRY
        # Auto/short tracebacks can omit the exception type after a
        # unittest helper's multiline diff. Keep the runner's full frames.
        cmd = [sys.executable, "-B", "-c", PYTEST_ENTRY, "-q", "--tb=long", "-p", "no:cacheprovider",
               "--rootdir=.", "--junitxml=" + str(report), "--", *files]
        return Suite(root, "pytest", cmd, (report,))
    targets = [_java_target(root, path) for path in files]
    modules = {directory for directory, _ in targets}
    parents = {p.parent if (p.parent / "pom.xml").is_file() and p != root else p for p in modules}
    if len(parents) != 1:
        raise EvidenceError("测试跨越多个 Maven 工程")
    cwd = parents.pop()
    if not cwd.is_relative_to(root):
        raise EvidenceError("Maven 根目录不在副本内")
    _file(cwd / "pom.xml")
    cmd = ["mvn", "-o", "-B", "-f", "pom.xml"]
    if modules != {cwd}:
        cmd += ["-pl", ",".join(sorted(str(m.relative_to(cwd)) for m in modules)), "-am"]
    names = {name for _, name in targets}
    cmd += ["-Dtest=" + ",".join(sorted(names)), "-Dsurefire.failIfNoSpecifiedTests=false"]
    # A sandbox cannot dynamically attach Mockito. Use an already cached agent
    # only if the project uses Mockito; no downloads or build-file changes.
    if any(b"mockito" in (root / s).read_bytes() for s in files):
        cache = Path.home() / ".m2/repository/org/mockito/mockito-core"
        jars = [p for p in cache.glob("*/mockito-core-*.jar")
                if p.name == f"mockito-core-{p.parent.name}.jar"
                and re.fullmatch(r"\d+\.\d+\.\d+", p.parent.name)]
        if jars:
            jar = max(jars, key=lambda p: tuple(map(int, p.parent.name.split("."))))
            if jar.resolve() == jar and jar.is_file():
                with zipfile.ZipFile(jar) as archive:
                    if b"Premain-Class:" in archive.read("META-INF/MANIFEST.MF"):
                        cmd.append("-DargLine=-javaagent:" + str(jar))
    reports = tuple(p / "target" / "surefire-reports" for p in sorted(modules))
    return Suite(cwd, "maven", [*cmd, "test"], reports, root)


def _maven_stage(tail: bytes) -> str | None:
    """Use Maven's coordinates, plugin goal and error identifiers, never free-form explanations."""
    tail = re.sub(rb"\x1b\[[0-9;]*m", b"", tail)
    if re.search(rb"(?m)^\[ERROR\] (?:[ \t]*dependency: [\w.-]+:[\w.-]+:|[^\n]*"
                 rb"/(?:DependencyResolutionException|PluginResolutionException|ArtifactResolutionException)[ \t\r]*$)", tail):
        return "dependency"
    if re.search(rb"(?m)^\[ERROR\] [^\n]*:maven-compiler-plugin:[\w.-]+:(?:compile|testCompile)\b", tail):
        return "compile"
    return None


def _maven_detail(tail: bytes, phase: str) -> str:
    # Only Maven coordinates or a compiler location, never error text or host paths.
    pattern = (rb"^\[ERROR\]\s*dependency: ([\w.-]+:[\w.-]+:[\w.-]+:[\w.-]+(?:[:][\w.-]+)?)(?=\s|$)"
               if phase == "dependency" else
               rb"^\[ERROR\] [^\n]*/([\w$-]+\.java:\[\d+,\d+\])")
    items = dict.fromkeys(re.findall(pattern, re.sub(rb"\x1b\[[0-9;]*m", b"", tail), re.MULTILINE))
    return " · " + "、".join(s.decode("ascii") for s in list(items)[:4])[:280] if items else ""


def _run(s: Suite, timeout: int) -> int:
    deadline = time.monotonic() + timeout
    work = s.workspace or s.cwd
    with tempfile.TemporaryDirectory(prefix=".prax-tmp-", dir=work) as tmp:
        try:
            cmd, env = replay_sandbox.command(work, Path(tmp), s.runner, s.argv)
            proc = subprocess.Popen(cmd, cwd=s.cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError:
            raise EvidenceError("离线沙箱或测试工具未安装，已阻止执行", phase="harness") from None
        except (OSError, ValueError):
            raise EvidenceError("系统离线沙箱不可用，已阻止执行", phase="harness") from None
        return _wait(proc, deadline, s.runner)


def _wait(proc, deadline, runner):
    try:
        # A pipe must be drained even when all output is confidential. Keep
        # only a small tail in memory and bound both bytes and wall time.
        total, tail, started = 0, b"", None
        with proc.stdout, selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise EvidenceError("测试进程超时", phase="timeout")
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                if started is None:
                    started = chunk.startswith(b"\0")
                    chunk = chunk.removeprefix(b"\0")
                total += len(chunk)
                if total > _MAX_LOG:
                    raise EvidenceError("测试进程输出超出限制", phase="limit")
                tail = (tail + chunk)[-65536:]
        try:
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise EvidenceError("测试进程超时", phase="timeout") from None
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # Darwin can reject a group signal once the last member exits.
            # Still stop the direct child if it is alive.
            if proc.poll() is None:
                proc.kill()
        proc.wait()
        raise
    if not started:
        raise EvidenceError("系统离线沙箱启动失败，已阻止执行", phase="harness")
    if code and runner == "maven" and (phase := _maven_stage(tail)):
        raise EvidenceError(f"maven 退出码 {code} · {_PHASE[phase]}失败" + _maven_detail(tail, phase),
                            phase=phase)
    return code


def _case_symbol(value):
    identifier = value.split("[", 1)[0].split("(", 1)[0]
    if not re.fullmatch(r"[\w.$-]+", identifier):
        return "case"  # A free-form display name can contain parameter values.
    return identifier[:180]


def _safe_case(value):
    return re.sub(r"[^a-zA-Z0-9_.$-]", "_", _case_symbol(value))


def _case_rows(node, depth=0):
    """Validate each suite against its own subtree, including nested suites."""
    if depth > 32:
        raise EvidenceError("测试报告嵌套过深")
    counters = {"failure": "failures", "error": "errors", "skipped": "skipped"}
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "disabled": 0}
    for child in node:
        if child.tag in {"testsuite", "testsuites"}:
            entries = _case_rows(child, depth + 1)
        elif child.tag == "testcase":
            states = [c.tag for c in child if c.tag not in {"properties", "system-out", "system-err"}]
            if len(states) > 1 or (states and states[0] not in counters):
                raise EvidenceError("测试记录的结果不明确")
            entries = [(child, states[0] if states else "pass")]
        elif child.tag in {"properties", "system-out", "system-err"}:
            continue
        else:
            raise EvidenceError("测试报告含无法核对的记录")
        for case, status in entries:
            totals["tests"] += 1
            if status != "pass":
                totals[counters[status]] += 1
            yield case, status
    # JUnit wrappers can omit counters. Every declared value must agree.
    for key, expected in totals.items():
        value = node.get(key)
        if value is not None and (not re.fullmatch(r"[0-9]{1,12}", value) or int(value) != expected):
            raise EvidenceError("测试报告汇总与逐项记录不一致")


def _identities(root: Path, plan: Suite, files: list[str]):
    for path in files:
        if plan.runner == "pytest":
            yield path, plan.reports[0], path.removesuffix(".py").replace("/", ".")
        else:
            directory, name = _java_target(root, path)
            yield path, directory / "target/surefire-reports", name


_PY_FRAME = re.compile(r"^([^:\r\n]{1,400}\.py):([1-9]\d{0,6}):(?:[ \t]*(?:in \w+|([\w.]+)))?[ \t]*$", re.MULTILINE)
_JAVA_FRAME = re.compile(r"^[ \t]*at ([\w.$]+)\.([\w$<>]+)\(([\w$]+\.java):([1-9]\d{0,6})\)[ \t]*$", re.MULTILINE)
_ASSERTIONS = {"AssertionError", "Failed", "java.lang.AssertionError", "org.junit.ComparisonFailure",
               "junit.framework.AssertionFailedError", "org.opentest4j.AssertionFailedError",
               "org.opentest4j.MultipleFailuresError"}
_INFRASTRUCTURE = {
    "import": {"ImportError", "ModuleNotFoundError", "java.lang.NoClassDefFoundError",
               "java.lang.ClassNotFoundException", "java.lang.ExceptionInInitializerError",
               "java.lang.LinkageError", "java.lang.NoSuchMethodError", "java.lang.NoSuchFieldError",
               "java.lang.UnsatisfiedLinkError", "java.lang.IncompatibleClassChangeError",
               "java.lang.AbstractMethodError", "java.lang.VerifyError"},
    "compile": {"SyntaxError", "IndentationError", "TabError", "java.lang.UnsupportedClassVersionError"},
    "harness": {"OSError", "FileNotFoundError", "PermissionError", "TimeoutError", "ConnectionError",
                "ConnectionRefusedError", "ConnectionResetError", "BrokenPipeError", "MemoryError",
                "RecursionError", "java.lang.OutOfMemoryError", "java.lang.StackOverflowError",
                "java.lang.InterruptedException", "java.util.concurrent.TimeoutException", "java.io.IOException",
                "java.io.FileNotFoundException", "java.net.ConnectException", "java.net.SocketTimeoutException"},
}


def _changed_production(expected, changes):
    """Index only captured production files. Never resolve a path supplied by a traceback."""
    changed = set(changes)
    sources = {}
    for path in expected:
        if not _SAFE_NAME.fullmatch(path):
            continue
        p = Path(path)
        if path.endswith(".java") and "/src/main/java/" in "/" + path:
            qualified = ("/" + path).partition("/src/main/java/")[2][:-5].replace("/", ".")
            # A stack frame doesn't carry Maven module identity. Even an
            # unchanged duplicate elsewhere makes that location ambiguous.
            sources[qualified] = path if path in changed and qualified not in sources else None
        elif (path in changed and p.suffix == ".py" and not {"test", "tests", "fixtures"}.intersection(p.parts)
              and p.name != "conftest.py" and not p.name.startswith("test_") and not p.stem.endswith("_test")):
            sources[path] = path
    return sources


def _python_method(root, path, name, line):
    try:
        tree = ast.parse(_read(root / path, 512 << 10))
    except (SyntaxError, ValueError, RecursionError, EvidenceError):
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == name and node.lineno <= line <= node.end_lineno for node in ast.walk(tree))


def _valid_line(path, line):
    try:
        data = _read(path, 2 << 20)
    except EvidenceError:
        return False
    return 1 <= int(line) <= data.count(b"\n") + int(not data.endswith(b"\n"))


def _diagnostic(root, runner, case, status, path, sources):
    """Match the runner's test frame and throw site. Never emit stack text or exception messages."""
    if status == "skipped":
        return {"phase": "skipped", "exception": ""}
    detail = case.find(status)
    method = case.get("name", "").split("[", 1)[0].split("(", 1)[0]
    body = (detail.text or "").replace("\r\n", "\n").rstrip()
    exception = detail.get("type", "")
    in_test = False
    source, line, test_line = None, 0, None
    if len(body) <= 65536 and runner == "pytest":
        frames = list(_PY_FRAME.finditer(body))
        if frames and frames[-1].end() == len(body) and frames[-1][3]:
            exception = frames[-1][3]
            origin, line, _ = frames[-1].groups()
            source = sources.get(origin)
            test_line = next((int(frame[2]) for frame in frames[:2]
                              if frame[1] == path and _python_method(root, path, method, int(frame[2]))), None)
            in_test = status == "failure" and test_line is not None
        elif status == "error":
            # Pytest collection errors have no classname or terminal frame.
            match = re.search(r"(?m)^E +([A-Za-z]+Error):", body)
            exception = match[1] if match else ""
    elif len(body) <= 65536 and runner == "maven":
        frames = list(_JAVA_FRAME.finditer(body))
        if frames:
            owner, _, filename, line = frames[0].groups()
            source = sources.get(owner.split("$")[0])
            if source and Path(source).name != filename:
                source = None
            test_frame = next((frame for frame in frames if frame[1] == case.get("classname")
                               and frame[2] == method and frame[3] == Path(path).name), None)
            in_test = test_frame is not None and _valid_line(root / path, test_frame[4])
            if in_test:
                test_line = int(test_frame[4])
    if len(exception) > 180 or not re.fullmatch(r"(?:[\w$]+\.)*[A-Z][\w$]*", exception):
        exception = ""
    phase = "harness"
    if status == "failure" and exception in _ASSERTIONS:
        phase = "assertion"
    elif exception and in_test and exception not in _ASSERTIONS:
        phase = "test_exception"
    for key, types in _INFRASTRUCTURE.items():
        if exception in types:
            phase = key
    info = {"phase": phase, "exception": exception}
    if phase == "assertion" and test_line:
        info["test_line"] = test_line
    if phase == "test_exception" and source and _valid_line(root / source, line):
        info.update(source=source, line=int(line))
    return info


def _reports(s: Suite, root: Path, files: list[str], *, sources=None) -> dict:
    records = []
    case_files, diagnostics, assertion_lines = {}, [], {}
    case_symbols = {}
    phases, failures = set(), []
    remaining = 32 << 20
    covered = set()
    hashes = []
    identities = list(_identities(root, s, files))
    nested = "." if s.runner == "pytest" else "$"
    for location in s.reports:
        paths = ([location] if s.runner == "pytest"
                 else sorted(itertools.islice(location.glob("TEST-*.xml"), 257)))
        for report in paths:
            if len(hashes) >= 256:
                raise EvidenceError("测试报告数量超限")
            if not report.is_file() or not report.resolve().is_relative_to(root):
                raise EvidenceError("没有本轮生成的测试报告")
            data = _read(report, min(12 << 20, remaining))
            remaining -= len(data)
            if b"\0" in data or b"<!DOCTYPE" in data or b"<!ENTITY" in data:
                raise EvidenceError("不支持此测试报告格式")
            hashes.append(hashlib.sha256(data).hexdigest())
            try:
                xml = ET.fromstring(data)
            except (ET.ParseError, LookupError, ValueError):
                raise EvidenceError("本轮测试报告不完整") from None
            if xml.tag not in {"testsuites", "testsuite"}:
                raise EvidenceError("测试报告格式不正确")
            start = len(records)
            for c, status in _case_rows(xml):
                module, name = c.get("classname", ""), c.get("name", "")
                if len(records) >= 20000:
                    raise EvidenceError("测试记录数量超限")
                if not module and s.runner == "pytest" and status == "error":
                    issue = _diagnostic(root, s.runner, c, status, "", {})
                    phase = issue["phase"] if issue["phase"] in {"import", "compile"} else "collection"
                    raise EvidenceError(f"{_PHASE[phase]}失败 · {issue['exception']}", phase=phase)
                if not module.strip() or not name.strip():
                    raise EvidenceError("测试记录缺少标识")
                matches = [path for path, origin, expected in identities
                           if location == origin and (module == expected or module.startswith(expected + nested))]
                if s.runner == "pytest" and c.get("file") is not None:
                    matches = [path for path in matches if root / c.get("file") == root / path]
                if len(matches) != 1:
                    raise EvidenceError("无法将测试记录唯一对应到指定测试文件")
                path = matches[0]
                case_id = hashlib.sha256(f"{path}\0{module}\0{name}".encode()).hexdigest()[:12]
                symbol = _case_symbol(module + "." + name)
                key = _safe_case(symbol) + "#" + case_id
                # Keep existing failure IDs stable across repairs. The ASCII
                # preview is lossy, so retain the parameter-free identifier
                # for exact method lookup when it differs from that preview.
                if not symbol.isascii() and len(symbol) < 180:
                    case_symbols[key] = symbol
                records.append((key, status))
                case_files[key] = path
                if status != "pass":
                    # Only the human-readable preview is capped. Keep a compact
                    # classification for *every* record, including the tail.
                    issue = _diagnostic(root, s.runner, c, status, path, sources or {})
                    phases.add(issue["phase"])
                    failures.append((key, issue["phase"], issue["exception"]))
                    if len(diagnostics) < _MAX_DIAGNOSTICS:
                        diagnostics.append({"case": key, **issue})
                    elif "test_line" in issue:
                        assertion_lines[key] = issue["test_line"]
                if status != "skipped":
                    covered.add(path)
            if len(records) - start != sum(1 for _ in xml.iter("testcase")):
                raise EvidenceError("有测试记录不在有效的测试套件内")
    # An unshown exception lacks the complete source frames required
    # for automatic repair. Only a full set of assertions is actionable.
    if len(diagnostics) < len(failures) and phases != {"assertion"}:
        phases.add("harness")
    phase = next(iter(phases), "pass") if len(phases) <= 1 else "harness"
    proof = {"runner": s.runner, "reports": hashes, "cases": records, "case_files": case_files,
            **({"case_symbols": case_symbols} if case_symbols else {}),
            "phase": phase, "diagnostics": diagnostics, "repairable_exception": False,
            **({"assertion_lines": assertion_lines} if assertion_lines else {}),
            **({"failure_index": failures} if len(failures) > len(diagnostics) else {}),
            **{key: sum(row[1] == key for row in records) for key in ("pass", "failure", "error", "skipped")}}
    if not records or set(files) - covered:
        missing = sorted(set(files) - covered)
        names = "、".join(Path(p).name for p in missing[:4])[:240]
        # Maven can stop the reactor at the first red module. Keep the validated
        # reports for diagnosis only if every missing module is wholly absent.
        absent = {location for path, location, _ in identities if path in missing}
        partial = (s.runner == "maven" and phase == "assertion" and absent
                   and all(location not in absent for path, location, _ in identities if path in covered))
        detail = f"已执行 {len(records)} 项，断言失败 {proof['failure']} 项 · " if partial else ""
        phase = "skipped" if set(missing) <= set(case_files.values()) else "report"
        raise EvidenceError(detail + f"有指定测试未运行或全部跳过（{len(missing)} 个文件）· {names}",
                            phase=phase, partial=proof if partial else None)
    return proof


def _once(root, expected, tests, extra, run, timeout, originals, maven_settings, sources):
    with tempfile.TemporaryDirectory(prefix="prax-verify-") as folder:
        copy = Path(folder).resolve()
        if capture(root, copy) != expected:
            raise EvidenceError("待测源码已经变化")
        for name, data in (originals or {}).items():
            if name not in tests or name not in expected:
                raise EvidenceError("基线测试未包含在本轮范围")
            test_kind(name)
            (copy / name).write_bytes(data)
        for name, code in extra.items():
            test_kind(name)
            path = copy / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as output:
                output.write(code)
        files = list(dict.fromkeys([*tests, *extra]))
        plan = suite(copy, files)
        if plan.runner == "maven" and maven_settings is not None:
            # An optional host-owned mirror ID binds Maven's offline cache.
            # Never take this path from the reviewer or the tested checkout.
            _file(maven_settings)
            if maven_settings.is_relative_to(root.resolve()):
                raise EvidenceError("离线 Maven 配置必须位于工程之外")
            plan.argv[1:1] = ["-s", str(maven_settings)]
        if any(p.exists() for p in plan.reports):
            raise EvidenceError("测试报告位置已被占用")
        # capture() already checked every copied byte against the candidate.
        # Only the host-supplied originals and probes differ from that snapshot.
        inputs = {p: stamp.partition("/")[0] for p, stamp in expected.items()
                  if p.endswith((".py", ".java", ".xml", ".toml"))}
        for name, data in (originals or {}).items():
            inputs[name] = hashlib.sha256(data).hexdigest()
        for name in extra:
            inputs[name] = hashlib.sha256(_read(copy / name, _MAX_INPUT)).hexdigest()
        code = run(plan, timeout)
        if any(hashlib.sha256(_read(copy / p, _MAX_INPUT)).hexdigest() != h for p, h in inputs.items()):
            raise EvidenceError("测试期间副本源码、配置或断言发生变化")
        try:
            record = _reports(plan, copy, files, sources=sources)
        except EvidenceError as exc:
            partial = {**exc.partial, "exit": code} if exc.partial and code == 1 else None
            raise EvidenceError(f"{plan.runner} 退出码 {code} · {_PHASE[exc.phase]} · {exc}",
                                phase=exc.phase, partial=partial) from exc
        record["exit"] = code
        return record


def replay(root: Path, expected: dict, tests: list[str], extra: dict[str, str],
           *, run=_run, timeout=180, originals=None, maven_settings: Path | None = None,
           changed_sources=()) -> tuple[VerifyResult, dict]:
    """Replay one authorized suite. A stable throw site is evidence, never permission to edit."""
    deadline = time.monotonic() + timeout
    sources = _changed_production(expected, changed_sources)
    record = _once(root, expected, tests, extra, run, timeout, originals, maven_settings, sources)
    record["baseline"] = bool(originals)
    code, phase = record["exit"], record["phase"]
    summary = (f"{record['runner']} · 通过 {record['pass']}，失败 {record['failure']}，"
               f"错误 {record['error']}，跳过 {record['skipped']}")
    if code == 0 and phase == "pass" and record["pass"]:
        return VerifyResult(True, summary, VERIFY_PASS), record
    if phase == "pass" or (code != 1 and phase in {"assertion", "test_exception"}):
        record["phase"] = phase = "harness"
    detail = "、".join(" ".join((d["case"], d["exception"])).strip() for d in record["diagnostics"])
    label = _PHASE[phase]
    if (phase == "harness" and code == 1 and not record.get("failure_index")
            and {d["phase"] for d in record["diagnostics"]} == {"assertion", "test_exception"}):
        label = "断言失败与测试调用异常并存，未确认全部异常的来源"
    summary += f" · {label} · 退出码 {code}" + (" · " + detail[:600] if detail else "")
    if "failure_index" in record:
        summary += f" · 已判定 {len(record['failure_index'])} 项，预览最多 {_MAX_DIAGNOSTICS} 项"
    if phase == "assertion":
        return VerifyResult(False, summary, VERIFY_FEATURE_FAIL), record
    remaining = deadline - time.monotonic()
    if (phase == "test_exception" and remaining > 0 and len(record["case_files"]) == len(record["cases"])
            and all("source" in issue for issue in record["diagnostics"])):
        # A flaky pass, a different failing case or an incomplete second
        # run cannot turn an execution error into grounds for a repair.
        again = _once(root, expected, tests, extra, run, remaining, originals, maven_settings, sources)
        record["recheck_reports"] = again["reports"]
        record["repairable_exception"] = all(record[key] == again[key]
                                              for key in ("exit", "cases", "phase", "diagnostics"))
        summary += " · 相同异常已复现" if record["repairable_exception"] else " · 未稳定复现"
    return VerifyResult(False, summary + " · 未取得完整有效的通过证据", VERIFY_HARNESS_ERROR), record
