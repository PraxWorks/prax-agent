"""Read-only Git checks across a single editing window, including reconnects.

The executor's file list is only a hint. Compare HEAD, index and actual worktree
changes independently. No checkout, temporary index, write-tree or stash.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock

from .orchestrator_loop import VERIFY_REVIEW, VerifyResult

_LIMIT = 1 << 20
_PRIVATE = re.compile(
    rb"(^|/)(?:\.env(?:\.|$)|\.ssh/|\.aws/|\.ai-local/|\.npmrc$|\.netrc$|id_(?:rsa|ed25519)|"
    rb"[^/]*(?:credential|secret|password|token|keystore)|[^/]*\.(?:key|pem|p12|pfx|jks)$)", re.IGNORECASE,
)
_OPERATIONS = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "REBASE_HEAD",
               "rebase-merge", "rebase-apply", "sequencer")
_DIFF = ("diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--no-color", "--ignore-submodules=none")
_CONFLICT = re.compile(rb"^(?:<{7}|>{7}|={7}|\|{7})(?:\s|$)")


class _Review(Exception):
    """Only fixed, non-sensitive diagnostics are used here."""


@dataclass(frozen=True)
class _File:
    stamp: tuple
    lines: tuple[bytes, ...] | None


@dataclass
class _Snapshot:
    branch: bytes
    head: bytes
    staged: dict
    dirty: dict
    work: dict
    warnings: Counter


def _stamp(info):
    return (info.st_mode, info.st_size, info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)


def _digest(line):
    return hashlib.sha256(line).digest()[:16]


_BLANK = frozenset(map(_digest, (b"\n", b"\r\n", b"\r")))


def _lines(data, name=None, warnings=None):
    """Keep only line fingerprints. Untracked files aren't covered by git diff --check."""
    if b"\0" in data or data.count(b"\n") > 20000:
        return None
    rows = data.splitlines(keepends=True)
    if len(rows) > 20000:
        return None
    if warnings is not None:
        for row in rows:
            line = row.rstrip(b"\r\n")
            if line.endswith((b" ", b"\t")) or re.match(rb"^ +\t", line) or _CONFLICT.match(line):
                warnings[name, _digest(line)] += 1
        if rows and not rows[-1].strip():
            warnings[name, "blank-eof"] += 1
    return tuple(map(_digest, rows))


def _ranges(base, other):
    # Repeated lines can otherwise make SequenceMatcher quadratic.
    counts = Counter(base)
    if sum(counts[row] for row in other) > 3_000_000:
        raise _Review("同文件改动存在大量重复行，无法可靠定位。")
    return [(a, b, x, y) for tag, a, b, x, y in SequenceMatcher(None, base, other, autojunk=False).get_opcodes()
            if tag != "equal"]


def _independent_insertion(before, middle, after, left, right, counts):
    """Prove a boundary insertion leaves an identifiable old block and its neighbours intact."""
    a, b, x, y = left
    point, _, u, v = right
    start = u if point == a else u - (b - a)
    end = v + (b - a) if point == a else v
    old_start = v if point == a else start
    old = middle[a:b]
    added = after[u:v]
    if start < 0 or after[old_start:old_start + len(old)] != old:
        return False

    def neighbours(lines, first, last):
        return lines[max(0, first - 1):first], lines[last:last + 1]

    context = neighbours(middle, a, b)
    if not any(context) or context != neighbours(before, x, y) or context != neighbours(after, start, end):
        return False
    if not any(all(count[row] == 1 for count in counts) for side in context for row in side):
        return False
    # Require a distinct leading line in each block. A repeated match chosen
    # arbitrarily by SequenceMatcher is insufficient evidence of ownership.
    prior, current, final = counts
    for block, expected in ((old, 1), (added, 0)):
        rows = [row for row in block if row not in _BLANK]
        if not rows or (prior[rows[0]], current[rows[0]], final[rows[0]]) != (0, expected, 1):
            return False
        if x == y and len(rows) < 2:
            return False
    if x != y:
        # Reinstating any part of a previous replacement needs review.
        return set(added).isdisjoint(before[x:y] + old)
    # Two insertions share a base position. Only separate whole, blank-line
    # delimited sections, never extensions of the same paragraph.
    boundary = v if point == a else u
    return all(pos in (0, len(after)) or after[pos - 1] in _BLANK or after[pos] in _BLANK
               for pos in (start, boundary, end))


def _location(start, end):
    if start == end:
        return f"第 {start} 行后" if start else "首行前"
    return f"第 {end} 行" if end == start + 1 else f"第 {start + 1}–{end} 行"


def _overlap(before, middle, after, *, allow_adjacent=True):
    """Return conflicting locations in the common middle version, without file names or text."""
    if before == middle or middle == after:
        return None
    left, right = _ranges(middle, before), _ranges(middle, after)
    counts = None
    i = j = 0
    while i < len(left) and j < len(right):
        a, b, _, _ = left[i]
        c, d, _, _ = right[j]
        if max(a, c) < min(b, d) or ((a == b or c == d) and max(a, c) == min(b, d)):
            if not allow_adjacent or a == b or c != d or c not in (a, b):
                return _location(a, b), _location(c, d)
            if counts is None:
                counts = tuple(map(Counter, (before, middle, after)))
            if not _independent_insertion(before, middle, after, left[i], right[j], counts):
                return _location(a, b), _location(c, d)
        if b <= c:
            i += 1
        else:
            j += 1
    return None


class WorkspaceGuard:
    """Take one immutable baseline and validate repeated observations against it."""

    def __init__(self, root: Path, *, protect_sources=False):
        self.root = Path(root).resolve()
        self.protect_sources = protect_sources
        self._lock = Lock()
        self._before = None
        self._reason = ""
        try:
            top, gitdir = self._git("rev-parse", "--show-toplevel", "--absolute-git-dir").splitlines()
            if Path(os.fsdecode(top)).resolve() != self.root:
                raise ValueError
            self._dir = Path(os.fsdecode(gitdir))
            self._before = self._snapshot()
        except _Review as exc:
            self._reason = str(exc)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    def _git(self, *args, allowed=(0,)):
        result = subprocess.run(
            ["git", "--no-optional-locks", "--no-pager", "--no-replace-objects",
             "-c", "core.fsmonitor=false", "-c", "diff.autoRefreshIndex=false", *args],
            cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
                 "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"},
            timeout=30, check=False,
        )
        if result.returncode not in allowed:
            raise ValueError
        return result.stdout

    def _raw(self, *args):
        fields = self._git(*_DIFF, "--raw", "--no-abbrev", "-z", *args, "--").split(b"\0")[:-1]
        delta = {}
        for header, name in zip(fields[::2], fields[1::2], strict=True):
            old_mode, mode, old, new, status = header[1:].split()
            if status == b"U":
                raise _Review("索引有未解决的合并冲突。")
            delta[name] = ((old_mode, old), (mode, new))
        return delta

    def _warnings(self, *args):
        # Hash warnings and affected text, ignoring line-number shifts.
        raw = self._git(*_DIFF, "--check", *args, "--", allowed=(0, 2))
        return Counter(_digest(re.sub(rb":\d+: ", b": ", row, count=1)) for row in raw.splitlines())

    def _read(self, name, warnings):
        path = self.root / os.fsdecode(name)
        if path.parent.resolve() != path.parent:
            raise _Review("改动路径包含目录链接，未跟随链接。")
        try:
            info = path.lstat()
        except FileNotFoundError:
            return _File((), ())
        stamp = _stamp(info)
        if (self.protect_sources or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or _PRIVATE.search(name)
                or info.st_size > min(_LIMIT, self._remaining)):
            return _File(stamp, None)
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as handle:
            if _stamp(os.fstat(handle.fileno())) != stamp:
                raise _Review("快照期间文件发生变化。")
            data = handle.read(info.st_size + 1)
            if len(data) != info.st_size or _stamp(os.fstat(handle.fileno())) != stamp:
                raise _Review("快照期间文件发生变化。")
        lines = _lines(data, name, warnings)
        self._remaining -= len(data) + 64 * len(lines or ())
        return _File(stamp, lines)

    def _status(self):
        # One porcelain snapshot supplies ref, commit, index blobs and all visible paths.
        raw = self._git("status", "--porcelain=v2", "--branch", "--no-ahead-behind",
                        "--untracked-files=all", "--no-renames", "--ignore-submodules=none", "-z")
        if any((self._dir / marker).exists() for marker in _OPERATIONS):
            raise _Review("仓库处于合并、变基或其他未完成的 Git 操作中，可能有未解决的冲突。")
        return raw

    def _snapshot(self):
        raw = self._status()
        branch = head = None
        staged, dirty, extra = {}, {}, set()
        for row in raw.split(b"\0"):
            if row.startswith(b"# branch.oid "):
                head = row.split(b" ", 2)[2]
            elif row.startswith(b"# branch.head "):
                branch = row.split(b" ", 2)[2]
            elif row.startswith(b"? "):
                extra.add(row[2:])
            elif row.startswith(b"u "):
                raise _Review("索引有未解决的合并冲突。")
            elif row.startswith(b"1 "):
                _, xy, _, base, index, mode, old, new, name = row.split(b" ", 8)
                if xy[0:1] != b".":
                    staged[name] = ((base, old), (index, new))
                if xy[1:2] != b".":
                    dirty[name] = ((index, new), mode)
            elif row and not row.startswith(b"# "):
                raise ValueError
        if not branch or not head:
            raise ValueError
        warnings = self._warnings() if dirty else Counter()
        if staged:
            warnings.update(self._warnings("--cached"))
        self._remaining = 32 << 20
        work = {name: self._read(name, None if name in dirty else warnings)
                for name in sorted(dirty.keys() | extra)}
        if self._status() != raw:
            raise _Review("快照期间分支、提交、暂存区或工作区再次变化。")
        return _Snapshot(branch, head, staged, dirty, work, warnings)

    def _blob(self, name, entry):
        mode, oid = entry
        if mode == b"000000":
            return ()
        if mode not in (b"100644", b"100755") or _PRIVATE.search(name):
            return None
        if int(self._git("cat-file", "-s", oid)) > min(_LIMIT, self._remaining):
            return None
        data = self._git("cat-file", "blob", oid)
        self._remaining -= len(data)
        return _lines(data)

    def _compare(self, old, new, commits, touched, changed, staged):
        shared = 0
        concurrent = commits.keys() | staged
        at_risk = concurrent & (old.work.keys() | new.work.keys() | old.staged.keys())
        for name in changed | touched | at_risk | (commits.keys() & new.staged.keys()):
            head = commits.get(name)
            start, end = old.staged.get(name), new.staged.get(name)
            prior, current = old.work.get(name), new.work.get(name)
            parallel = head or start != end
            if not parallel and name not in old.dirty and not start:
                continue
            if parallel and name in touched and not current and (not head or not end):
                raise _Review("本轮编辑路径与并行提交相同，缺少独立工作区差异，无法确认是否覆盖。")
            if head:
                initial, latest = head
            else:
                initial = latest = (start or end or old.dirty[name])[0]
            left = start[1] if start else initial
            right = end[1] if end else latest
            if left == right and not prior and not current:
                continue  # An existing staged edit was simply committed.
            cache = {}

            def read(entry, cache=cache, name=name):
                if entry not in cache:
                    cache[entry] = self._blob(name, entry)
                return cache[entry]

            before = prior.lines if prior else read(left)
            after = current.lines if current else read(right)
            sequences = []
            if head:
                sequences.append(("新提交", (read(initial), read(latest), after)))
            if left != right:
                sequences.append(("当前暂存区", (read(left), read(right), after)))
            if name in old.dirty:
                sequences.append(("原工作区", (read(left), before, after)))
            if start:
                if left != right:
                    sequences.append(("原暂存区", (read(initial), read(left), read(right))))
                elif not prior:
                    sequences.append(("原暂存区", (read(initial), read(left), after)))
            # Concurrent changes and mixed staged/unstaged baselines can
            # have more than one owner at an otherwise clear boundary.
            allow_adjacent = not parallel and not (start and prior)
            for basis, triple in sequences:
                if None in triple:
                    raise _Review("同一文件包含敏感、非文本或过大改动，无法安全核对。")
                conflict = _overlap(*triple, allow_adjacent=allow_adjacent)
                if conflict:
                    raise _Review(f"同一文件的改动区域重叠（{basis}的{conflict[0]}与{conflict[1]}），"
                                  "可能覆盖已有或并行修改。")
            if sequences:
                shared += 1
        return shared

    def __call__(self) -> VerifyResult:
        return self.check()

    def edit_notice(self) -> str:
        """Flag ownership risk before editing, without exposing paths or guessing ownership."""
        snap = self._before
        if snap is None:
            return self._reason or "未能记录初始 Git 状态，改动归属待核对。"
        count = len(snap.staged.keys() | snap.work.keys())
        if not count:
            return ""
        return f"开工前已有 {count} 个文件变动。写入前先核对相关差异，避免覆盖其他工作。"

    def export_baseline(self):
        """Keep original ownership across offline resumes, without file bodies."""
        snap = self._before
        if snap is None or self._reason or self.protect_sources:
            raise ValueError("无法保留初始工作区保护信息")

        def encode(value):
            if value == "blank-eof":
                return value
            if isinstance(value, bytes):
                return value.hex()
            return [encode(v) for v in value]

        return {
            "branch": snap.branch.hex(), "head": snap.head.hex(),
            "staged": {k.hex(): encode(v) for k, v in snap.staged.items()},
            "dirty": {k.hex(): encode(v) for k, v in snap.dirty.items()},
            "work": {k.hex(): [list(f.stamp), None if f.lines is None else b"".join(f.lines).hex()]
                     for k, f in snap.work.items()},
            "warnings": [[encode(k), v] for k, v in snap.warnings.items()],
        }

    def restore_baseline(self, saved):
        """Restore the earlier comparison point, then enforce the usual guard."""
        if self._before is None or self._reason or self.protect_sources:
            raise ValueError("当前工作区不可复核")

        def decode(value):
            if value == "blank-eof":
                return value
            if isinstance(value, str):
                return bytes.fromhex(value)
            return tuple(decode(v) for v in value)

        def unpack(value):
            if value is None:
                return None
            raw = bytes.fromhex(value)
            if len(raw) % 16:
                raise ValueError("工作区行摘要不完整")
            return tuple(raw[i:i+16] for i in range(0, len(raw), 16))

        with self._lock:
            self._before = _Snapshot(
                decode(saved["branch"]), decode(saved["head"]),
                {decode(k): decode(v) for k, v in saved["staged"].items()},
                {decode(k): decode(v) for k, v in saved["dirty"].items()},
                {decode(k): _File(tuple(stamp), unpack(lines)) for k, (stamp, lines) in saved["work"].items()},
                Counter({decode(k): value for k, value in saved["warnings"]}),
            )

    def check(self, touched=()) -> VerifyResult:
        with self._lock:
            return self._verify(touched)

    def _verify(self, touched) -> VerifyResult:
        """Structural evidence only. Never treat these checks as feature acceptance."""
        try:
            old = self._before
            if self._reason:
                raise _Review(self._reason)
            if old is None:
                raise ValueError
            new = self._snapshot()
            if old.branch != new.branch:
                raise _Review("执行期间切换了分支或 HEAD 状态。")
            if isinstance(touched, (str, bytes, os.PathLike)):
                touched = (touched,)
            touched = {os.path.normpath(os.fsencode(name)) for name in touched}
            if any(path.startswith((b"/", b"../")) or path == b".." for path in touched):
                raise _Review("观测到仓库相对范围外的编辑路径。")
            changed = {name for name in old.work.keys() | new.work.keys()
                       if old.work.get(name) != new.work.get(name)}
            staged = {name for name in old.staged.keys() | new.staged.keys()
                      if old.staged.get(name) != new.staged.get(name)}
            if self.protect_sources and (old.head != new.head or changed or staged or touched):
                raise _Review("只读保护期间提交、暂存区或工作区发生变化。")
            commits = {}
            if old.head != new.head:
                if b"(initial)" in (old.head, new.head):
                    raise _Review("空仓库的提交历史发生变化。")
                base = self._git("merge-base", old.head, new.head, allowed=(0, 1)).strip()
                if base != old.head:
                    raise _Review("提交历史被改写或回退，无法确认原有改动。")
                commits = self._raw(old.head, new.head)
                new.warnings |= self._warnings(old.head, new.head)
            opaque = [name for name in changed if name not in new.dirty and name in new.work
                      and new.work[name].lines is None]
            if opaque:
                caches = sum(b"__pycache__" in name.split(b"/") and name.endswith(b".pyc")
                             and not _PRIVATE.search(name) for name in opaque)
                hint = (f"其中 {caches} 项位于 Python 缓存路径。请核对生成物，"
                        "在干净副本禁用字节码写入后复验。" if caches else "")
                raise _Review("新变动的未跟踪文件为敏感文件、链接、二进制或超过核对上限。" + hint)
            if new.warnings - old.warnings:
                raise _Review("新增空白错误或冲突标记，请核对改动。")
            shared = self._compare(old, new, commits, touched, changed, staged)
            prefix = "提交快进" if old.head != new.head else "提交未变"
            return VerifyResult(True, f"分支未变，{prefix}（{len(commits)} 个文件），暂存差异变化 {len(staged)} 项，"
                                f"工作区及可见未跟踪变化 {len(changed)} 项。同文件复核 {shared} 项，"
                                "未发现区域重叠、新增空白错误或冲突标记。")
        except _Review as exc:
            return VerifyResult(False, f"待复核 · {exc} 未自动还原。", VERIFY_REVIEW)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError):
            return VerifyResult(False, "Git 状态读取失败，无法完成核对。", "HARNESS-ERROR")
