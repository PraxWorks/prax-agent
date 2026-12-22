"""Compare failures against task-start code. New checks never create legacy exemptions."""
from __future__ import annotations

import hashlib
import os
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .local_replay import EvidenceError, _read, capture, test_kind

_RETAIN = 24 << 20


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "--no-replace-objects", "-c", "core.fsmonitor=false", *args],
        cwd=root, stderr=subprocess.DEVNULL, timeout=25,
        env={**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
             "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )


def _issues(report):
    if "failure_index" in report:
        return report["failure_index"]
    return [(d["case"], d.get("phase"), d.get("exception")) for d in report.get("diagnostics", ())]


def diagnostic_report(report):
    """A complete case report can support comparison, never waive a harness failure."""
    if (report.get("phase") not in {"harness", "test_exception", "assertion"}
            or report.get("exit") != 1 or report.get("skipped") or not report.get("reports")):
        return False
    failed = Counter(key for key, s in report.get("cases", ()) if s in {"failure", "error"})
    diagnoses = Counter(key for key, phase, error in _issues(report)
                        if error and key in report.get("case_files", {})
                        and phase in {"harness", "test_exception", "assertion"})
    return bool(failed and failed == diagnoses)


def _exceptions(report):
    grouped = {}
    for key, _, error in _issues(report):
        grouped.setdefault(key, Counter())[error] += 1
    return grouped


def classify(current, original, pathset):
    """Match by exact case, origin and multiplicity. Never grant approval."""
    old = Counter((k, s) for k, s in original.get("cases", ()))
    now = Counter((k, s) for k, s in current.get("cases", ()))
    before = Counter(k for k, _ in original.get("cases", ()))
    after = Counter(k for k, _ in current.get("cases", ()))
    counts = Counter()
    details, existing = [], []
    old_errors, new_errors = _exceptions(original), _exceptions(current)
    for (key, status), count in now.items():
        if status not in ("failure", "error"):
            continue
        path = current.get("case_files", {}).get(key)
        if path not in pathset or original.get("case_files", {}).get(key) != path or before[key] != after[key]:
            kind = "unknown"
        elif count != after[key]:
            # Repeated identities with mixed outcomes cannot be paired safely.
            kind = "unknown"
        elif old[key, "pass"] == before[key]:
            kind = "regression"
        elif old[key, status] == count and new_errors.get(key) == old_errors.get(key) and all(old[key, s] == now[key, s]
                                               for s in ("pass", "failure", "error", "skipped")):
            kind = "both_failed"
        else:
            kind = "unknown"
        if kind == "both_failed":
            existing.append(key)
        counts[kind] += count
        if len(details) < 20:
            details.append({"case": key, "count": count, "kind": kind})
    return {**{key: counts[key] for key in ("both_failed", "regression", "unknown")}, "examples": details,
            "existing": existing}


def compare_observations(current, old, paths):
    """A later test on old code can show a difference, not a historical test result."""
    def group(report):
        results, errors = {}, {}
        for key, state in report.get("cases", ()):
            path = report["case_files"].get(key)
            if path in paths:
                results.setdefault(path, {}).setdefault(key, Counter())[state] += 1
        # Added checks run from identical bytes. Two AssertionErrors
        # at different assertions are not the same failure.
        lines = {**report.get("assertion_lines", {}),
                 **{d["case"]: d["test_line"] for d in report.get("diagnostics", ()) if d.get("test_line")}}
        for key, phase, error in _issues(report):
            errors.setdefault(key, Counter())[phase, error, lines.get(key)] += 1
        return results, errors

    before, then = group(old)
    after, now = group(current)
    entries = []
    for path, items in after.items():
        # Collection changes and different duplicate counts invalidate a pairing.
        left = before.get(path, {})
        if {k: sum(v.values()) for k, v in left.items()} != {k: sum(v.values()) for k, v in items.items()}:
            continue
        for key, counts in items.items():
            n = counts["failure"] + counts["error"]
            if not n or n != sum(counts.values()):
                continue
            other = left[key]
            if other["pass"] == n:
                kind = "regression"
            elif n == 1 and other["failure"] + other["error"] == n:
                kind = "paired_red" if counts == other and now.get(key) == then.get(key) else "changed_failure"
            else:
                continue
            entries.append({"case": key, "count": n, "kind": kind})
    return entries


class OriginalInputs:
    """Clean files come from the pinned commit. Dirty bytes never go to the journal."""

    def __init__(self, root, original, *, head=None):
        self.root, self.original = Path(root), original
        self.dirty = {}
        self.head = head or ""
        if head is not None:
            return
        try:
            self.head = git(root, "rev-parse", "--verify", "HEAD").decode().strip()
            names = (git(root, "diff", "--no-ext-diff", "--name-only", "-z", "HEAD", "--")
                     + git(root, "ls-files", "--exclude-standard", "--others", "-z"))
            remaining = _RETAIN
            for name in sorted(set(os.fsdecode(names).split("\0")) & original.keys()):
                try:
                    data = _read(self.root / name, remaining)
                except (EvidenceError, OSError):
                    continue
                if self.matches(name, data):
                    self.dirty[name] = data
                    remaining -= len(data)
        except (subprocess.SubprocessError, OSError, UnicodeError):
            pass

    def matches(self, name, data):
        return self.original[name].partition("/")[0] == hashlib.sha256(data).hexdigest()

    def content(self, name):
        if name in self.dirty:
            return self.dirty[name]
        if not self.head or len(self.head) not in (40, 64) or not all(c in "0123456789abcdef" for c in self.head):
            raise EvidenceError("未找到对应的改前源码")
        ref = self.head + ":" + name
        if int(git(self.root, "cat-file", "-s", ref)) > (256 << 20):
            raise EvidenceError("改前文件超出回读范围")
        data = git(self.root, "cat-file", "blob", ref)
        if not self.matches(name, data):
            raise EvidenceError("起始文件含未提交改动，无法还原原始内容")
        return data

    def _restore(self, scratch, candidate):
        if capture(self.root, scratch) != candidate:
            raise EvidenceError("对照期间源码变化")
        for name in candidate.keys() - self.original.keys():
            (scratch / name).unlink()
        for name, stamp in self.original.items():
            dest = scratch / name
            if candidate.get(name) != stamp:
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(self.content(name))
            # capture copies are private (0700). Reproduce the original
            # execution-bit fingerprint before comparing all inputs.
            mode = int(stamp.partition("/")[2]) & 0o111
            if mode or candidate.get(name) != stamp:
                dest.chmod(0o600 | mode)
        git(scratch, "init", "-q", "--template=")
        # The clean checkout may track files now matched by .gitignore.
        # Reconstruct visibility in this disposable index only. The byte
        # and executable-bit comparison below still has to match exactly.
        git(scratch, "-c", "core.hooksPath=/dev/null", "add", "--intent-to-add", "--force", "--", ".")
        if capture(scratch) != self.original:
            raise EvidenceError("改前对照快照无法完整重建")

    def compare(self, candidate, current, baseline_tests, runner, *, original_suite=False):
        # Only these pre-existing tests may populate the legacy blocker list.
        by_id = current.get("case_files", {})
        failed = {by_id.get(k) for k, s in current.get("cases", ()) if s in {"failure", "error"}}
        paths = sorted(p for p in failed if p in baseline_tests and
                       (original_suite or self.original.get(p) == candidate.get(p)))
        result = classify(current, {}, set())
        if not paths:
            return {**result, "state": "no_identical_test"}
        try:
            with TemporaryDirectory(prefix="prax-origin-") as temp:
                scratch = Path(temp).resolve()
                self._restore(scratch, candidate)
                _, old = runner(scratch, self.original, paths, {})
                if old.get("skipped") or (old.get("phase") != "pass" and not diagnostic_report(old)):
                    raise EvidenceError("对照测试未完整执行")
                return {**classify(current, old, set(paths)), "state": "compared",
                        "files": paths, "reports": old.get("reports", [])}
        except (OSError, ValueError, EvidenceError, subprocess.SubprocessError, TimeoutError):
            return {**result, "state": "unavailable"}


    def compare_additions(self, candidate, current, tests, probes, runner):
        """Repeat the authorized suite in its original order, including new checks."""
        if not diagnostic_report(current):
            return None
        by_id = current["case_files"]
        failed = {by_id[key] for key, state in current["cases"] if state in {"failure", "error"}}
        added = (failed & (set(tests) | probes.keys())) - self.original.keys()
        if not added:
            return None
        extra = {}
        ordered = list(dict.fromkeys([*tests, *probes]))
        try:
            # Omitting earlier green tests can manufacture a false regression
            # through fixture state or test order. Never mix changed old tests in.
            for name in ordered:
                test_kind(name)
                if name in self.original:
                    if self.original[name] != candidate.get(name) or name in probes:
                        raise EvidenceError("无法用相同的原测试进行对照")
                elif name in probes:
                    if name in candidate:
                        raise EvidenceError("独立测试路径与候选文件冲突")
                    extra[name] = probes[name]
                else:
                    raw = _read(self.root / name, 2 << 20)
                    if hashlib.sha256(raw).hexdigest() != candidate[name].partition("/")[0]:
                        raise EvidenceError("新增测试内容已变更")
                    extra[name] = raw.decode("utf-8")
            with TemporaryDirectory(prefix="prax-origin-") as temp:
                scratch = Path(temp).resolve()
                self._restore(scratch, candidate)
                _, old = runner(scratch, self.original, list(tests), extra)
                passed = (old.get("phase") == "pass" and old.get("exit") == 0 and old.get("reports")
                          and not old.get("skipped") and all(s == "pass" for _, s in old["cases"]))
                if not passed and not diagnostic_report(old):
                    raise EvidenceError("改前对照缺少完整报告")
                def identities(record):
                    return [(record["case_files"][k], k) for k, _ in record["cases"]]

                if identities(old) != identities(current):
                    raise EvidenceError("对照的测试身份、次序或数量不一致")
                return {"state": "compared", "files": ordered, "checks": {
                    name: hashlib.sha256(code.encode()).hexdigest() for name, code in extra.items()},
                    "reports": old["reports"], "cases": old["cases"], "case_files": old["case_files"],
                    "diagnostics": list(_issues(old)), "phase": old["phase"], "exit": old["exit"],
                    "pairs": compare_observations(current, old, added)}
        except (OSError, ValueError, KeyError, EvidenceError, subprocess.SubprocessError, TimeoutError):
            return {"state": "unavailable", "pairs": []}
