"""A private, fail-closed resume point for a single authorized offline repair."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from .baseline_diagnosis import OriginalInputs, git
from .local_replay import EvidenceError, _read, test_kind
from .orchestrator_loop import (
    VERIFY_FEATURE_FAIL,
    VERIFY_HARNESS_ERROR,
    OrchestrationOutcome,
    OrchestratorLoop,
    ReviewHandoff,
    StepInterrupted,
    StepResult,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def workspace(root):
    return hashlib.sha256(git(root, "status", "--porcelain=v2", "-z", "--branch", "--untracked-files=all")
                          + git(root, "ls-files", "-s", "-z")).hexdigest()


def _file(journal):
    return journal.path.parent / "local-delivery.json"


def _binding(journal, root):
    route = journal.result_for("route") or {}
    if (route.get("mode") != "edit_run" or route.get("local_acceptance") != "repair"
            or route.get("network") is not False or route.get("reference_project")
            or not (journal.result_for("intent") or {}).get("goal")):
        raise ValueError("仅支持继续本项目已授权的离线返修")
    return digest([str(root.resolve()), journal.run_id, journal.result_for("intent"), route])


def read_checkpoint(journal, root):
    try:
        path = _file(journal)
        raw = _read(path, 12 << 20)
        marker = journal.result_for("delivery_checkpoint") or {}
        if path.stat().st_mode & 0o077 or marker.get("sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError
        data = json.loads(raw)
        if (data["format"] != 1 or data["binding"] != _binding(journal, root)
                or data["stage"] not in ("verify", "repair")
                or (journal.result_for("outcome") or {}).get("verified")):
            raise ValueError
        return data
    except (KeyError, OSError, TypeError, EvidenceError, ValueError) as exc:
        raise ValueError("没有与本项目和原任务匹配的可续跑检查点") from exc


class LocalCheckpoint:
    def __init__(self, gate, *, resume=None, guard=None):
        self.gate = gate
        self.guard = guard
        self.memo = {}
        self.restoring = bool(resume)
        self.invalidated = False
        self.review_retry_used = bool(resume and resume.get("review_retry_used"))
        self.data = None
        if resume:
            self.restore(resume)

    def save(self, files, stage, *, reviewing=False):
        g = self.gate
        p = g.policy
        self.memo = {}
        self.data = {
            "format": 1, "binding": _binding(g.journal, g.root), "goal": g.goal,
            "stage": stage, "attempt": g.attempt - int(reviewing), "tree": digest(files),
            "workspace": workspace(g.root), "original": g.original, "head": g.inputs.head,
            "tests": g.tests.copy(), "probes": g.probes.copy(), "last_failure": g.last_failure,
            "repair_files": g.repair_files, "previous": g.previous, "next_action": g.next_action,
            "repair_locations": g.repair_locations, "targets": g.targets,
            "required_cases": g.required_cases, "contract_quotes": g.contract_quotes,
            "guard": self.guard.export_baseline() if self.guard is not None else None,
            "attribution": g.attribution,
            "strategy": g.strategy, "reference_retry": g.reference_retry,
            "recovery_used": g.recovery_used, "memo": self.memo,
            "policy": {"remaining": p.remaining(), "allowance": p.allowance,
                       "pending": p.pending.copy(), "seen": p.seen.copy(),
                       "required_counts": p.required_counts.copy(),
                       "last_version": p.last_version, "stalled": p.stalled},
        }
        self.persist()

    def persist(self):
        if self.invalidated:
            return  # Never re-sign a missing, replaced or unbound checkpoint.
        g = self.gate
        self.data["review_retry_used"] = self.review_retry_used
        self.data["policy"]["remaining"] = g.policy.remaining()
        self.data["policy"]["review_seconds"] = g.policy.review_seconds
        self.data["recovery_used"] = g.recovery_used
        path = _file(g.journal)
        payload = json.dumps(self.data, ensure_ascii=True, sort_keys=True).encode()
        if len(payload) > 12 << 20:
            raise EvidenceError("检查点超出本地记录范围")
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
        g.journal.record("delivery_checkpoint", output={
            "stage": self.data["stage"], "attempt": self.data["attempt"],
            "candidate": self.data["tree"], "sha256": hashlib.sha256(payload).hexdigest(),
        })

    def close(self):
        _file(self.gate.journal).unlink(missing_ok=True)

    def restore(self, data):
        g = self.gate
        if (self.guard is None) != (data["guard"] is None):
            raise ValueError("无法复原原工作区保护范围")
        if self.guard is not None:
            self.guard.restore_baseline(data["guard"])
        if (data["binding"] != _binding(g.journal, g.root) or data["goal"] != g.goal
                or digest(g.original) != data["tree"] or workspace(g.root) != data["workspace"]
                or not g.structural().passed):
            raise ValueError("工作区、暂存区、分支或任务已变化，未复用检查点")
        files = g.original
        g.current = files
        g.original = data["original"]
        if any(not name or Path(name).is_absolute() or ".." in Path(name).parts
               or ".git" in Path(name).parts for name in g.original):
            raise ValueError("无效的改前文件索引")
        g.inputs = OriginalInputs(g.root, g.original, head=data["head"])
        for name in list(g.baseline):
            if name not in g.original:
                del g.baseline[name]
            elif g.original[name] != files[name]:
                g.baseline[name] = g.inputs.content(name)
        for name in g.original.keys() - files.keys():
            try:
                test_kind(name)
            except EvidenceError:
                continue
            raise ValueError("改前测试已移除，不续跑")
        for field in ("tests", "probes", "last_failure", "repair_files", "previous",
                      "next_action", "strategy", "reference_retry", "recovery_used", "attempt", "attribution"):
            setattr(g, field, data[field])
        g.repair_locations = data.get("repair_locations", [])
        g.targets = data.get("targets", [])
        g.required_cases = data.get("required_cases", {})
        g.contract_quotes = data.get("contract_quotes", {})
        p, saved = g.policy, data["policy"]
        for key in ("pending", "required_counts", "seen"):
            setattr(p, key, Counter(saved[key]))
        if not 0 <= g.attempt < saved["allowance"] <= p.ceiling:
            raise ValueError("原返修额度不足，不续跑")
        p.allowance = saved["allowance"]
        p.deadline = p.clock() + min(p.remaining(), max(0, saved["remaining"]))
        p.review_seconds = saved.get("review_seconds", 0.0)
        p.last_version, p.stalled = saved["last_version"], saved["stalled"]
        self.data, self.memo = data, data["memo"]
        g.journal.record("delivery_restored", output={"stage": data["stage"], "attempt": g.attempt,
                                                       "candidate": data["tree"]})

    def before_review(self, files):
        if self.data and self.data["stage"] == "verify" and self.data["attempt"] + 1 == self.gate.attempt:
            if self.data["tree"] != digest(files) or workspace(self.gate.root) != self.data["workspace"]:
                raise EvidenceError("待复核版本变化，停止使用检查点")
            return
        self.save(files, "verify", reviewing=True)

    def check_review(self):
        """Revalidate the binding and candidate on both sides of a retry."""
        g = self.gate
        self.invalidated = True
        data = read_checkpoint(g.journal, g.root)
        if (data["stage"] != "verify" or data["goal"] != g.goal
                or data["attempt"] + 1 != g.attempt
                or bool(data.get("review_retry_used")) != self.review_retry_used
                or data["tree"] != digest(g.current) or g.snapshot(g.root) != g.current
                or data["workspace"] != workspace(g.root) or not g.structural().passed):
            raise EvidenceError("复核中断后项目或授权已变化，未采用复核结果")
        self.invalidated = False

    def retry_review(self, key, started, exc):
        """Spend at most one automatic retry on the failed read-only request."""
        g = self.gate
        elapsed = g.policy.clock() - started

        def report(action):
            g.journal.record("review_recovery", output={
                "attempt": g.attempt, "candidate": digest(g.current), "request": key,
                "failure": type(exc).__name__, "action": action,
                "elapsed": round(elapsed, 3), "remaining": round(g.policy.remaining(), 3),
            })

        if self.review_retry_used or getattr(exc, "completed", False):
            report("no_retry")
            return False
        if g.policy.remaining() <= max(elapsed, g.policy.review_seconds):
            report("budget")
            return False
        try:
            self.check_review()
        except (ValueError, EvidenceError):
            report("drift")
            raise
        if g.policy.remaining() <= max(elapsed, g.policy.review_seconds):
            report("budget")
            return False
        self.review_retry_used = True
        self.persist()
        report("retry")
        g.progress.report(f"独立复核中断 · 版本和授权已核对，仅重试本次只读请求一次，"
                          f"不重复开发 · 本单剩余 {int(g.policy.remaining())} 秒")
        return True

    def remember(self, key, answer):
        self.memo[key] = answer
        self.persist()

    def remember_comparison(self, proof, origin, comparison):
        """Bind the three observations to this checkpoint, never a verdict."""
        if (origin.get("state") != "compared" or origin.get("both_failed") or origin.get("unknown")
                or not origin.get("regression") or comparison["comparison"]["original_missing"]):
            return
        current = comparison["proof"]
        if (current.get("phase") != "pass" or current.get("exit") != 0
                or not current.get("reports") or current.get("skipped")):
            return
        self.data["comparison_sha256"] = digest([proof, origin, comparison])
        self.persist()

    def pending_comparison(self, scope):
        """Resume only the interrupted read-only decision on identical evidence."""
        expected = self.data.get("comparison_sha256")
        if not self.restoring or not expected:
            return None
        journal = self.gate.journal
        original = journal.result_for("original_tests")
        origin = journal.result_for("failure_origin")
        current = journal.result_for("contract_comparison")
        if digest([original, origin, current]) != expected:
            return None
        if (origin["baseline"] != digest(self.gate.original) or original["files"] != scope["originals"]
                or any(current[k] != scope[k] for k in ("attempt", "candidate", "files", "probes"))):
            return None
        return original, origin, current


def _record_verdict(journal, result, n):
    journal.record("verify", output={"passed": result.passed, "status": result.status,
                                     "output": result.output}, iteration=n-1)
    if result.status == VERIFY_FEATURE_FAIL:
        return None
    reason = ("verified" if result.passed else "harness_error" if result.status == VERIFY_HARNESS_ERROR
              else "review_required")
    outcome = OrchestrationOutcome(reason, n, result.passed)
    journal.record("outcome", output=vars(outcome))
    return outcome


def deliver(gate, executor, instruction, *, resume=None, guard=None):
    """Resume outstanding verification first. Never auto-replay an interrupted write."""
    j = gate.journal
    if resume and resume != read_checkpoint(j, gate.root):
        raise ValueError("续跑点已改变")
    if resume and (j.result_for("intent") or {}).get("goal") != instruction:
        raise ValueError("原任务授权不匹配")
    point = gate.checkpoint = LocalCheckpoint(gate, resume=resume, guard=guard)
    if resume and resume["stage"] == "verify":
        gate.progress.phase("已核对检查点 · 从独立复核继续，不重复开发")
        result = _record_verdict(j, gate(), gate.attempt)
        if result:
            if result.verified or result.stop_reason == "review_required":
                point.close()
            else:
                point.persist()
            return result
    if resume and (not gate.policy.can_dispatch() or not gate.last_failure):
        raise ValueError("没有可继续的失败证据或剩余返修时间")
    if resume:
        last = next((e for e in reversed(j.events()) if e.get("step") == "verify"), {})
        if (last.get("iteration") != gate.attempt - 1
                or (last.get("output") or {}).get("status") != VERIFY_FEATURE_FAIL
                or gate.snapshot(gate.root) != gate.current or not gate.structural().passed):
            raise ValueError("缺少同一版本、同一轮次的失败记录，未重新执行")
        # The default orchestrator correctly parks interrupted writes. An
        # explicit resume plus a newly verified failure is a fresh decision.
        if (j.result_for("outcome") or {}).get("stop_reason") == "connection_interrupted":
            j.record("outcome", output={"verified": False, "stop_reason": "resume_repair",
                                         "iterations": gate.attempt})

    class Worker:
        def run(self, instruction, **kwargs):
            policy = gate.policy
            if not policy.can_dispatch():
                raise StepInterrupted("Insufficient time for independent verification")
            left, reserve = policy.remaining(), policy.review_reserve()
            window = left - reserve
            cutoff = time.strftime("%H:%M:%S %Z", time.localtime(time.time() + window))
            j.record("execution_budget", output={"attempt": gate.attempt + 1, "remaining": left,
                     "reserve": reserve, "window": window, "previous_review": policy.review_seconds})
            gate.progress.report(f"本单剩余 {int(left)} 秒 · 本轮执行 {int(window)} 秒 · "
                                 f"为后续验收预留 {int(reserve)} 秒")
            instruction += (f"\n本轮执行窗口 {int(window)} 秒，最晚于本机时间 {cutoff} 交接。"
                            f"请在前 {int(window * 0.8)} 秒内完成修改，余下时间用于必要自测和交接。"
                            "完成即返回，不重复已完成的检查。到点后 Prax 会在工具空闲时接管独立验收。")
            # Consume the previous repair authorization before starting
            # the writer. A hard crash must not replay an unobserved write.
            if point.data:
                point.close()
            policy.handoff_at = policy.deadline - reserve
            try:
                return executor.run(instruction, **kwargs)
            except (KeyboardInterrupt, StepInterrupted) as exc:
                # Only park a candidate if it really differs and the same
                # structural guard that preceded the write still accepts it.
                try:
                    current = gate.snapshot(gate.root)
                    if ((current != gate.original or gate.last_failure) and gate.structural().passed
                            and gate.attempt < gate.policy.allowance):
                        if (isinstance(exc, ReviewHandoff) and policy.handoff_due()
                                and policy.remaining() > 0
                                and any((name in exc.edited or str(gate.root / name) in exc.edited)
                                        and current.get(name) != gate.current.get(name)
                                        for name in current.keys() | gate.current.keys())):
                            point.save(current, "verify")
                            j.record("review_handoff", output={"attempt": gate.attempt + 1,
                                     "candidate": digest(current), "remaining": policy.remaining()})
                            gate.progress.report("执行窗口结束 · 已回收空闲执行器，开始独立验收本轮改动")
                            return StepResult("本轮执行到点，改动待独立验证", session_id=exc.session_id)
                        j.record("step", output={"text": "执行中断，改动待独立验证",
                                                 "interrupted": True}, iteration=gate.attempt)
                        point.save(current, "verify")
                        gate.progress.report("保留改动待验收 · 续跑 " + j.run_id)
                except (OSError, EvidenceError, ValueError, subprocess.SubprocessError):
                    gate.progress.report("无法保存可靠的续跑点，未确认交付")
                raise
            finally:
                policy.handoff_at = None

    result = OrchestratorLoop(journal=j, executor=Worker(), verifier=gate, compose=gate.compose,
                              max_iterations=gate.policy.ceiling, stuck_after=0, error_limit=1).run(instruction)
    if result.stop_reason not in ("connection_interrupted", "harness_error"):
        point.close()
    elif point.data and _file(j).is_file():
        point.persist()
    return result
