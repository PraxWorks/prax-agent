"""Compare actual test identities across a baseline and independent full reruns."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json


def _matches(argv, earlier, current):
    """-f may expose more subtests, but cannot remove even a repeated input."""
    matched = {key: key for key in earlier.keys() & current.keys()}
    if not argv or argv[0] != "python3" or "-f" not in argv or len(matched) == len(earlier):
        return matched

    def parts(key):
        method, _, data = key.partition("\x1fsubtests=")
        return method, Counter(json.loads(data)) if data else Counter()

    methods = {parts(key)[0]: key for key in current}
    if len(methods) != len(current):
        raise ValueError("存在同名测试方法，无法核对子用例。")
    for key in earlier.keys() - matched.keys():
        method, seen = parts(key)
        if earlier[key] == "fail" and method in methods and seen <= parts(methods[method])[1]:
            matched[key] = methods[method]
    return matched


def missing_cases(argv, earlier, current):
    return earlier.keys() - _matches(argv, earlier, current).keys()


@dataclass(frozen=True)
class Comparison:
    baseline: bool
    passed: frozenset[str]
    failed: frozenset[str]
    skipped: frozenset[str]
    fixed: frozenset[str]
    regressed: frozenset[str]
    missing: frozenset[str]
    kept: bool

    @property
    def complete(self):
        return not (self.missing or self.skipped)

    @property
    def verified(self):
        return self.kept and not self.baseline and not self.failed and bool(self.fixed)

    def summary(self):
        return dict(baseline=self.baseline, total=len(self.passed | self.failed | self.skipped),
                    passed=len(self.passed), failed=len(self.failed), skipped=len(self.skipped),
                    fixed=len(self.fixed), regressed=len(self.regressed), missing=len(self.missing),
                    kept=self.kept, restored=False)


class FunctionalChecks:
    """A repair never trades a known passing behavior for more green tests."""
    def __init__(self, argv=()):
        self.argv = tuple(argv)
        self.original = {}
        self.best = {}
        self.last = None

    def observe(self, cases: dict[str, str]) -> Comparison:
        if not isinstance(cases, dict) or not cases or not all(
            isinstance(k, str) and k.strip() and v in ("pass", "fail", "skip") for k, v in cases.items()
        ):
            raise ValueError("没有可核对的逐项测试结果。")
        initial = not self.original
        seen = _matches(self.argv, self.best, cases)
        old = _matches(self.argv, self.original, cases)
        passed, failed, skipped = (
            frozenset(k for k, v in cases.items() if v == outcome) for outcome in ("pass", "fail", "skip")
        )
        fixed = frozenset(v for k, v in old.items() if self.original[k] == "fail" and v in passed)
        lost = frozenset(v for k, v in seen.items() if self.best[k] == "pass" and v in failed)
        missing = frozenset((self.best.keys() - seen.keys()) | (self.original.keys() - old.keys()))
        kept = not (lost or missing or skipped)
        if kept:
            if initial:
                self.original = dict(cases)
            self.best = dict(cases)
        self.last = Comparison(initial, passed, failed, skipped, fixed, lost, missing, kept)
        return self.last
