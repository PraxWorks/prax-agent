"""Live, bounded terminal output for the Codex JSONL protocol."""

from __future__ import annotations

import re
import shlex
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .codex_cli_executor import reconnect_attempt, stream_resumed

_SOURCE = re.compile(r"[\w./-]{1,220}\.(?:dart|py|java|kt|js|jsx|ts|tsx|go|rs|swift|cc|cpp|c|h|md|proto|vue|css|html|sh)")
_PRIVATE = re.compile(r"password|private|secret|token|credential|api[_-]?key|(?:^|/)(?:logs?|users|home|config|secrets)(?:/|$)", re.IGNORECASE)
_RANGE = re.compile(r"([1-9]\d{0,6})(?:,([1-9]\d{0,6}))?p")
_GIT = {"status": "查看工作区状态", "diff": "核对差异", "show": "查看版本",
        "log": "查看提交历史", "blame": "追溯改动", "ls-files": "列出项目文件",
        "rev-parse": "核对仓库版本", "branch": "检查分支", "grep": "搜索版本库",
        "add": "暂存文件", "commit": "提交变更"}
_READ = {"sed", "nl", "cat", "head", "tail", "less"}
_SEARCH = {"rg", "grep"}
_ACTIONS = {"ls": "列出目录", "find": "查找文件", "pwd": "检查工作目录",
            "curl": "请求服务（curl）", "lsof": "检查资源占用", "ps": "核对进程",
            "python": "执行 Python 步骤", "python3": "执行 Python 步骤",
            "make": "执行项目检查或构建", "pytest": "运行 pytest 测试",
            "dart": "执行 Dart 工具", "flutter": "执行 Flutter 工具",
            "mvn": "执行 Maven", "node": "执行 Node.js", "go": "执行 Go 工具"}


def _display(text: str) -> str:
    return "".join(c for c in text if c.isprintable() or c in "\n\t")


def _source(root, cwd, value, *, deleted=False):
    """Display only a verified project-relative source path. Never reveal a basename on failure."""
    if not root or not cwd or not isinstance(value, str) or len(value) > 1024:
        return ""
    try:
        path = cwd / value
        rel = path.relative_to(root)
        label = rel.as_posix()
        if (any(part.startswith(".") for part in rel.parts) or not _SOURCE.fullmatch(label)
                or _PRIVATE.search(label) or path.resolve() != path):
            return ""
        if path.is_file() or (deleted and path.parent.is_dir()):
            return label
    except (OSError, ValueError, RuntimeError):
        pass
    return ""


def _parts(command):
    """Decode only simple invocations. Never evaluate shell expansions."""
    if not isinstance(command, str) or len(command) > 16384:
        return []
    try:
        first = shlex.split(command)
        if (len(first) == 3 and first[1] in ("-c", "-lc")
                and first[0].split("/")[-1] in ("zsh", "sh", "bash")):
            command = first[2]
        if "\x00" in command:
            return []
        if any(c in command for c in ("$(", chr(96), "<<")):
            # Only the leading program is reliable for heredocs and substitutions.
            head = command.strip().split(None, 1)
            return [([head[0]], ";")] if head else []
        lexer = shlex.shlex(command.replace("\n", ";"), posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        parts, words = [], []
        for token in lexer:
            if token in {";", "&&", "||", "|"}:
                if words:
                    parts.append((words, token))
                words = []
            else:
                words.append(token)
        if words:
            parts.append((words, ""))
        return parts
    except (ValueError, IndexError):
        return []


def _git_action(words):
    args = iter(words)
    for arg in args:
        if arg in {"-C", "-c", "--git-dir", "--work-tree"}:
            next(args, None)
        elif not arg.startswith("-"):
            if arg in _GIT:
                return f"{_GIT[arg]}（git {arg}）"
            break
    return "执行 Git 操作"


def _search_args(args):
    """Separate patterns and option values from file operands for ordinary searches."""
    if len(args) == 3 and args[0] in {"-c", "--count"} and not any(a.startswith("-") for a in args[1:]):
        return args[2:], "count"
    operands = []
    explicit_pattern = False
    words = iter(args)
    for word in words:
        if word == "--":
            operands.extend(words)
            break
        if word in {"-e", "--regexp", "-g", "--glob", "--iglob", "-t", "--type", "--type-not"}:
            if next(words, None) is None:
                return [], ""
            explicit_pattern |= word in {"-e", "--regexp"}
        elif word.startswith(("--glob=", "--iglob=", "--type=", "--type-not=")) or word in {"--line-number", "--with-filename", "--ignore-case", "--fixed-strings",
                      "--smart-case", "--hidden", "--no-heading", "--color=never", "--recursive"}:
            continue
        elif word.startswith("-"):
            if not re.fullmatch(r"-[inIEHFrRSwxvP]+", word):
                return [], ""
        else:
            operands.append(word)
    return (operands if explicit_pattern else operands[1:]), "search"


def _activity(command, root):
    """Return a public label and a narrowly recognized output format."""
    parts = _parts(command)
    cwd = root
    labels, kind = [], ""
    previous_pipe = False
    paths_by_var = {}
    for words, sep in parts[:32]:
        # Map only literal source assignments in this command, never shell variables
        # from the process or command substitutions.
        while words and re.fullmatch(r"[a-zA-Z_]\w*=.*", words[0]):
            name, _, value = words[0].partition("=")
            paths_by_var[name] = _source(root, cwd, value)
            words = words[1:]
        if not words:
            continue
        program, args = words[0].split("/")[-1], words[1:]
        if program == "cd":
            try:
                path = (cwd / args[0]).resolve(strict=True) if cwd and len(args) == 1 else None
                cwd = path if path and path.is_relative_to(root) and path.is_dir() else None
            except (OSError, ValueError, RuntimeError):
                cwd = None
            continue
        if program == "git":
            label = _git_action(args)
        elif program in _READ or program in _SEARCH or program == "pytest":
            candidates = [a for a in args if a and not a.startswith("-")]
            if program in _SEARCH:
                # A pattern is never a path, even if it resembles a filename.
                redirected = any(re.fullmatch(r"[<>&|;]+", a) for a in args)
                candidates, search_mode = ([], "") if redirected else _search_args(args)
                label = "查找项目文件" if "--files" in args else "搜索源码"
                if len(parts) == 1 and not sep:
                    kind = search_mode
            else:
                label = "运行 pytest 测试" if program == "pytest" else "读取源码"
            paths = []
            for a in candidates[:8]:
                if a.startswith("$") and program in _READ:
                    path = paths_by_var.get(a[1:].removeprefix("{").removesuffix("}"))
                else:
                    path = _source(root, cwd, a)
                if path:
                    paths.append(path)
            if paths:
                label += " " + "、".join(paths[:2])
            if program == "sed" and "-n" in args:
                spans = []
                for arg in args:
                    if match := _RANGE.fullmatch(arg):
                        a, b = match.groups()
                        spans.append(f"{a}–{b}" if b else a)
                if spans:
                    label += " 第 " + "、".join(spans[:3]) + " 行"
        elif program in {"flutter", "dart", "go", "mvn", "npm", "make"} and any(
                a in {"test", "app-test", "app-config-test", "build-script-test"} for a in args):
            label = f"运行 {program} 测试"
            for arg in args[:10]:
                if path := _source(root, cwd, arg):
                    label += " " + path
                    break
        elif program in {"flutter", "dart", "make"} and any(a in {"analyze", "app-analyze"} for a in args):
            label = "执行静态分析"
        else:
            label = _ACTIONS.get(program, "执行项目命令")
        if previous_pipe and labels and label.startswith("读取源码 第 ") and labels[-1].startswith("读取源码 "):
            labels[-1] += label.removeprefix("读取源码")
        elif previous_pipe and label == "读取源码" and labels:
            pass
        elif label not in labels:
            labels.append(label)
        previous_pipe = sep == "|"
    if len(parts) > 1:
        kind = "batch"
    useful = [label for label in labels if label not in {"读取源码", "执行项目命令"}]
    labels = useful or [label for label in labels if label != "执行项目命令"]
    if len(labels) > 4:
        labels = labels[:4] + [f"另有 {len(labels)-4} 项"]
    return " → ".join(labels) or "执行项目步骤（隐藏未识别的参数）", kind


def _search_summary(output, root):
    # Count returned lines, never inferred matches. Inspect only bounded path prefixes.
    rows = output.count("\n") + int(not output.endswith("\n"))
    names = []
    for line in output.split("\n", 64)[:64]:
        match = re.match(r"([^:\r\n]{1,1024}):[1-9][0-9]{0,8}:", line)
        if match and (path := _source(root, root, match[1])) and path not in names:
            names.append(path)
            if len(names) == 2:
                break
    return f"返回 {rows} 行" + (" · " + "、".join(names) if names else "")


def _result(item, kind, root):
    code = item.get("exit_code")
    if type(code) is not int:
        return "失败" if item.get("status") == "failed" else "已结束"
    if kind == "batch":
        return "完成" if code == 0 else f"组合步骤失败 · 退出码 {code}"
    if kind and code == 1:
        return "未命中 · 退出码 1"
    output = item.get("aggregated_output")
    if code == 0 and isinstance(output, str) and output:
        if kind == "count" and re.fullmatch(r"[0-9]{1,8}\n?", output):
            return f"命中 {int(output)} 行"
        if kind == "search" and "\x00" not in output:
            return _search_summary(output, root)
    return "完成" if code == 0 else f"失败 · 退出码 {code}"


def _collaboration(item, done):
    tool = item.get("tool")
    label = {"spawn_agent": "委派子任务", "send_input": "补充子任务说明",
             "wait": "等待子任务", "wait_agent": "等待子任务",
             "close_agent": "关闭子任务", "resume_agent": "继续子任务"}.get(tool, "协作操作")
    if not done:
        return label
    if item.get("status") == "failed":
        return label + " · 失败"
    states = item.get("agents_states")
    if isinstance(states, dict):
        statuses = [s.get("status") for s in states.values() if isinstance(s, dict)]
        counts = [f"{title} {statuses.count(status)} 项" for status, title in (
            ("running", "处理中"), ("completed", "已完成"), ("errored", "出错"), ("failed", "失败")
        ) if status in statuses]
        if counts:
            return label + " · " + "、".join(counts)
    return {"spawn_agent": "已委派子任务", "wait": "子任务等待结束",
            "wait_agent": "子任务等待结束"}.get(tool, label + " · 完成")


class ConsoleProgress:
    """Display public messages and actual activity separately from waiting notices."""

    def __init__(self, emit: Callable[[str], None] | None = None, interval: float = 25,
                 *, root: Path | None = None, on_activity: Callable[[str], None] | None = None,
                 compact: bool = False):
        self.emit = emit or (lambda s: print(s, flush=True))
        self.root = Path(root).resolve() if root is not None else None
        self.on_activity = on_activity
        self.compact = compact
        self.started = self.last = self._last_visible = time.monotonic()
        self.stage = "等待模型"
        self._waiting = ""
        self.interval = max(0.05, interval)
        if compact:
            self.interval = min(30, self.interval)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.commands = 0
        self._next_number = 0
        self._pending = {}
        self._delay = self.interval
        self.local_check: Callable[[], str] | None = None
        self.on_stall: Callable[[], None] | None = None
        self._checking: threading.Thread | None = None
        self._lock = threading.Lock()
        self._checked = False
        self._disconnected = None
        self._touched: set[str] = set()
        self.last_message = ""

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.finish_check()

    @property
    def touched(self):
        with self._lock:
            return frozenset(self._touched)

    def finish_check(self):
        with self._lock:
            checking = self._checking
        if checking:
            checking.join()

    def _notice(self, text):
        # Local progress must not reset the clock for the remote worker.
        now = time.monotonic()
        if self.compact:
            self._last_visible = now
        self.emit(f"[{int(now - self.started):>3}s] {_display(text)}")
        if self.on_activity:
            self.on_activity(text)

    def _checkpoint(self):
        check = self.local_check
        if not check or self.stop.is_set():
            return

        def run():
            try:
                summary = check()
            except (OSError, ValueError, subprocess.SubprocessError):
                summary = "暂时无法读取工作区，收尾时需重新检查。"
            self._notice("本地复核 · " + summary)

        with self._lock:
            if self._checked or (self._checking and self._checking.is_alive()):
                return
            self._checked = True
            if self.on_stall:
                self.on_stall()
            self._checking = threading.Thread(target=run, daemon=True)
            self._checking.start()

    def report(self, text: str):
        self.last = self._last_visible = time.monotonic()
        self._delay = self.interval
        self._checked = False
        self.emit(f"[{int(self.last - self.started):>3}s] {_display(text)}")

    def phase(self, stage: str):
        # Use only the public phase title, never the accompanying findings.
        self.waiting_for(stage.partition(" · ")[0])
        self._show_stage(stage)

    def waiting_for(self, stage: str):
        """Set a short public label for compact waits until the next phase.

        Pass a task label, never raw model or tool text. This is not progress.
        """
        self._waiting = " ".join(_display(stage).split())[:64]

    def _show_stage(self, stage: str):
        self.stage = stage
        self.report(stage)

    def _wait_status(self, now):
        disconnected = self._disconnected
        if disconnected is not None:
            return (f"仍在重连 · 已过 {int(now - disconnected)} 秒"
                    f" · 已完成 {self.commands} 条命令 · 不重复执行")
        elapsed = int(now - self.last)
        if not self.compact:
            return f"上次进度 · {_display(self.stage)} · 已过去 {elapsed} 秒"
        pending = len(self._pending)
        label = self._waiting or ("命令结果" if pending else "模型回复")
        return (f"等待中 · {label} · {elapsed} 秒无新进展 · 已完成 {self.commands} 条命令"
                + (f" · {pending} 条尚未结束" if pending else ""))

    def _heartbeat(self):
        # A quiet command completion advances `last`, not the visible deadline.
        while True:
            remaining = self._last_visible + self._delay - time.monotonic()
            if self.stop.wait(max(0.05, min(self.interval, remaining))):
                return
            now = time.monotonic()
            if now - self._last_visible < self._delay:
                continue
            if self.compact:
                self._last_visible = now
            else:
                self._delay *= 2
            self.emit(f"[{int(now - self.started):>3}s] {self._wait_status(now)}")
            if now - self.last >= self.interval:
                self._checkpoint()

    def _action(self, text):
        self._show_stage(text)
        if self.on_activity:
            self.on_activity(text)

    def _command(self, number, label, summary, prior):
        """Keep the full safe action in replay. Reduce noise in the live terminal."""
        text = f"#{number} {label}" + (" · " + summary if summary else "")
        if self.on_activity:
            self.on_activity(text)
        # Only shorten paths that _activity/_result have already validated.
        display = re.sub(r"(?:[\w.-]+/)+(?=[\w.-]+\.)", "", text)
        if summary == "完成" and prior:
            self.last = time.monotonic()
            self._delay = self.interval
            self._checked = False
            self.stage = f"#{number} 已完成 · 等待下一条进展"
            return
        self._show_stage(display)

    def event(self, event: dict):
        kind = event.get("type")
        if kind == "connection.ended":
            self._disconnected = None
            return
        if kind == "connection.cleanup":
            if event.get("scope") == "evidence":
                self._notice("取证已完成 · 已清理只读进程，继续检查源码引用")
            elif event.get("scope") == "decision":
                self._notice("已取得模型判定 · 已清理只读进程并核对完整输出")
            else:
                self._notice("已收到完成事件 · 已结束退出超时的 Codex 进程，保留本轮结果")
            return
        attempt = reconnect_attempt(event)
        if attempt or kind == "connection.fallback":
            if self._disconnected is None:
                self._disconnected = time.monotonic()
            elapsed = int(time.monotonic() - self._disconnected)
            action = f"正在重连 {attempt}" if attempt else "正在切换到 HTTPS 重连"
            self._notice(f"Codex {action} · 已过 {elapsed} 秒 · 已完成 {self.commands} 条命令"
                         + (f" · 仍在运行 {len(self._pending)} 条" if self._pending else "")
                         + " · 保留当前进程，不重发任务")
            self._checkpoint()
            return
        if self._disconnected is not None and (kind == "connection.restored" or stream_resumed(event)):
            self._notice(f"Codex 连接已恢复 · 用时 {int(time.monotonic() - self._disconnected)} 秒 · 继续原任务")
            self._disconnected = None
            self._checked = False
        if kind == "turn.started":
            self.last_message = ""
            self._disconnected = None
            self._show_stage("Codex 已开始处理")
        elif kind == "turn.completed":
            self._show_stage(f"Codex 本轮结束 · 已完成 {self.commands} 条命令，正在收尾")
        elif kind == "turn.failed":
            self.report("Codex 本轮失败")
        elif kind == "error":
            self.report("Codex 报告错误")
        elif kind in ("item.started", "item.completed"):
            item = event.get("item") or {}
            action = item.get("type")
            done = kind == "item.completed"
            if action == "agent_message" and done:
                self.last_message = item.get("text") or ""
                self.report(self.last_message)
            elif action == "command_execution":
                ident = item.get("id") if isinstance(item.get("id"), str) else None
                prior = self._pending.get(ident)
                if prior:
                    label, mode, number = prior
                else:
                    label, mode = _activity(item.get("command"), self.root)
                    self._next_number += 1
                    number = self._next_number
                if done:
                    self._pending.pop(ident, None)
                    self.commands += 1
                    summary = _result(item, mode, self.root)
                    if self.compact:
                        self._command(number, label, summary, prior)
                    elif prior and len(label) > 65:
                        self._action(f"#{number} {summary}")
                        self.stage = f"#{number} {label[:90]} · {summary}"
                    else:
                        self._action(f"#{number} {label} · {summary}")
                else:
                    if isinstance(ident, str):
                        self._pending[ident] = (label, mode, number)
                    if self.compact:
                        self._command(number, label, "", None)
                    else:
                        self._action(f"#{number} {label}")
            elif action == "file_change":
                names = []
                for change in item.get("changes") or []:
                    if not isinstance(change, dict):
                        continue
                    raw = change.get("path")
                    if self.root and isinstance(raw, str) and 0 < len(raw) <= 4096 and "\x00" not in raw:
                        path = self.root / raw
                        if path.is_relative_to(self.root) and ".." not in path.parts:
                            with self._lock:
                                self._touched.add(path.relative_to(self.root).as_posix())
                    if len(names) >= 3:
                        continue
                    op = {"add": "新增", "update": "修改", "delete": "删除"}.get(change.get("kind"), "变更")
                    path = _source(self.root, self.root, change.get("path"), deleted=op == "删除")
                    if path:
                        names.append(f"{op} {path}")
                label = "、".join(names[:3]) or "文件变动"
                self._action(label + (" · 失败" if item.get("status") == "failed" else " · 完成" if done else ""))
            elif action == "collab_tool_call":
                self._action(_collaboration(item, done))
            elif action in ("mcp_tool_call", "web_search"):
                label = "工具调用" if action == "mcp_tool_call" else "检索资料"
                self._action(label + ("结束" if done else "开始"))
