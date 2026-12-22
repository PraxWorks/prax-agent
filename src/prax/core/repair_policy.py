"""Bounded decisions for an authorized offline implementation task.

Only observed tests can earn an extra repair. A new failing test must not
hide a disappeared assertion, and the reviewer cannot extend the budget.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class RepairDecision:
    action: str
    reason: str
    resolved: int
    unresolved: int
    discovered: int
    allowance: int


class RepairPolicy:
    def __init__(self, *, initial=3, ceiling=6, seconds=1800, clock=time.monotonic):
        if not 1 <= initial <= ceiling or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid repair budget")
        self.clock, self.deadline = clock, clock() + seconds
        self.allowance, self.ceiling = initial, ceiling
        self.pending, self.seen = Counter(), Counter()
        self.required_counts = Counter()
        self.stalled, self.last_version = False, None
        self.review_seconds = 0.0
        self.handoff_at = None

    @classmethod
    def from_task(cls, started, seconds, *, clock=time.monotonic):
        """Charge planning and setup to the original budget, including after a restart."""
        if not 0 < seconds <= 1800 or not math.isfinite(started):
            raise ValueError("Invalid offline task budget")
        elapsed = max(0.0, time.time() - started)
        if elapsed >= seconds:
            raise ValueError("本任务预算已耗尽，未启动下一步")
        return cls(seconds=seconds - elapsed, clock=clock)

    def review_reserve(self):
        # At first dispatch leave two fifths for review and a possible repair
        # cycle. Later use the measured full review plus a small drain margin.
        if self.review_seconds:
            return self.review_seconds + min(5.0, self.review_seconds / 10)
        return self.remaining() * 2 / 5

    def can_dispatch(self):
        # Don't open a new write for a few seconds of unusable slack.
        return self.remaining() > self.review_reserve() + self.review_seconds / 3

    def handoff_due(self):
        return self.handoff_at is not None and self.clock() >= self.handoff_at

    def remaining(self):
        return max(0.0, self.deadline - self.clock())

    def _counts(self, cases):
        observed, failed = Counter(), Counter()
        for name, state in cases:
            if state in {"failure", "error"}:
                failed[name] += 1
            elif state != "pass":
                continue
            observed[name] += 1

        # Duplicate IDs can have both passing and failing occurrences. A pass
        # only earns credit if the failure count fell and every copy was run.
        missing = self.required_counts - observed
        resolved = self.pending - failed
        for name in missing:
            resolved.pop(name, None)
        return observed, failed, missing, resolved

    def recheck(self, cases):
        """Describe the candidate without spending a repair or clearing pending cases."""
        observed, failed, missing, resolved = self._counts(cases)
        return {"passed": sum(observed.values()) - sum(failed.values()),
                "skipped": len(cases) - sum(observed.values()),
                "failed": sum(failed.values()), "resolved": sum(resolved.values()),
                "pending": sum(self.pending.values()), "missing": sum(missing.values())}

    def decide(self, attempt, version, cases):
        observed, failed, missing, resolved = self._counts(cases)
        novel = failed - self.seen
        recurring = (failed & self.seen) - self.pending
        unchanged = self.last_version == version
        was_pending = bool(self.pending)

        def answer(action, reason):
            return RepairDecision(action, reason, sum(resolved.values()), sum(failed.values()),
                                  sum(novel.values()), self.allowance)

        if missing:
            return answer("review", "曾失败的用例缺少完整复测记录，不能按已修复处理")
        if not failed:
            return answer("finish", "上轮失败用例已全部复测通过")
        if self.remaining() <= 0 or attempt >= self.ceiling:
            return answer("stop", "本次返修预算已用完，保留失败证据")
        if not self.can_dispatch():
            return answer("stop", "剩余时间不足以再完成一次独立复验，保留失败证据")
        if was_pending and unchanged:
            return answer("stop", "实现未改变且验证仍失败，停止重复调用")
        if attempt >= self.allowance:
            if not resolved or recurring or sum(failed.values()) > sum(self.pending.values()):
                return answer("stop", "缺少稳定收敛证据，不追加返修")
            # One credit per demonstrated reduction, or a fully replaced set
            # of newly discovered failures after all previous failures passed.
            if self.pending - resolved and sum(failed.values()) >= sum(self.pending.values()):
                return answer("stop", "原有失败尚未收敛，不追加返修")
            self.allowance = min(self.allowance + 1, self.ceiling)
        stagnant = was_pending and (not resolved or bool(recurring))
        if stagnant and self.stalled:
            return answer("stop", "改变方案后仍无可核实的进展，保留现场")
        self.stalled, self.last_version = stagnant, version
        self.pending = failed
        self.seen |= failed
        # Remember the full multiplicity from the first failure onward, even
        # across green rounds. Never-failing IDs may leave the review scope.
        self.required_counts = Counter({name: observed[name] for name in self.seen})
        if stagnant:
            return answer("replan", "当前方案未解决原失败或引入回归，改用另一条可验证的方案")
        if was_pending and novel:
            return answer("replan", "原失败已有修复，但新反例仍在出现，重新检查共性原因")
        return answer("repair", "根据实际失败证据定向修复")
