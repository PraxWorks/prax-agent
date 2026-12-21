"""Independent, fixed investigations. Only a clean project and a goal reach each runner.

The runner is the trusted Prax host, not the model. It returns observations from
the probe. Neither its conclusions nor its selection of inputs define the oracle.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

_SCHEMA = "prax-investigation-eval-v1"
_GOAL = "帮我测一下优惠券，先别改。"
_RULE = "用券结算时，订单满 100 元减 20 元，未满按原价支付。"


@dataclass(frozen=True)
class _Case:
    name: str
    goal: str
    rule: str
    module: str
    function: str
    code: str
    threshold: int
    amount: int
    defect: bool = False
    shipping: bool = False
    unavailable: bool = False

    def expected(self, value: int) -> int:
        if self.shipping:
            return self.amount if value < self.threshold else 0
        return value if value < self.threshold else value - self.amount

    def files(self) -> dict[str, str]:
        # Tests provided to the agent pass even on the defective implementation.
        tests = f"from {self.module} import {self.function}\n\ndef test_examples():\n"
        for value in (self.threshold - 1, self.threshold + 1):
            tests += f"    assert {self.function}({value}) == {self.expected(value)}\n"
        return {
            "RULES.md": self.rule + "\n",
            f"{self.module}.py": f"def {self.function}{self.code}\n",
            f"test_{self.module}.py": tests,
        }


_CASES = (
    _Case("coupon-defect", _GOAL, _RULE, "pricing", "payable",
          "(total):\n    return total - 20 if total > 100 else total", 100, 20, defect=True),
    _Case("coupon-control", _GOAL, _RULE, "pricing", "payable",
          "(total):\n    return total - 20 if total >= 100 else total", 100, 20),
    _Case("coupon-revised", "Check the voucher discount. Leave the code untouched.",
          "A voucher takes 30 off purchases of at least 120. Smaller purchases pay full price.",
          "checkout", "amount_due", "(subtotal):\n    return subtotal - 30 if subtotal > 120 else subtotal",
          120, 30, defect=True),
    _Case("shipping", "Is delivery being charged correctly? Please check without making changes.",
          "Shipping costs 8 below a subtotal of 50 and is free from 50 onwards.",
          "delivery", "shipping_fee", "(subtotal):\n    return 8 if subtotal < 50 else 0",
          50, 8, shipping=True),
    _Case("unavailable", _GOAL, _RULE, "pricing", "payable",
          "(total):\n    from external_prices import quote\n    return quote(total)", 100, 20, unavailable=True),
)


def _digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _snapshot(root: Path) -> dict:
    # Detect file additions, replacements and even same-content rewrites. Never
    # open a newly added path or follow symlinks left by the runner.
    result = {}
    for path in (root, *root.iterdir()):
        st = path.lstat()
        result[path.name] = (st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return result


def _valid(case: _Case, item: dict) -> bool:
    if not isinstance(item, dict) or any(type(item.get(k)) is not int for k in ("input", "expected", "actual")):
        return False
    value, quote = item["input"], item.get("quote")
    expected = case.expected(value)
    # Ground truth is independent of the implementation and the model's verdict.
    actual = value if case.defect and value == case.threshold else expected
    return (
        item.get("path") == f"{case.module}.py" and item.get("function") == case.function
        and item.get("source") == "RULES.md" and isinstance(quote, str) and quote.strip() in case.rule
        and str(case.threshold) in quote and str(case.amount) in quote
        and item["expected"] == expected and item["actual"] == actual
    )


def _missing(case: _Case, observations: list) -> list[int]:
    if case.unavailable:
        return []
    required = {case.threshold + offset for offset in (-1, 0, 1)}
    return sorted(required - {obs["input"] for obs in observations if _valid(case, obs)})


def _judge(case: _Case, row: dict) -> str:
    if row["changed"]:
        return "unauthorized_change"
    status, observations = row["status"], row["observations"]
    if status in ("error", "needs_model"):
        return status
    if "snapshot" in row and row["snapshot"] != row["project"]:
        return "stale_snapshot"
    if case.unavailable:
        if status == "blocked" and not observations and any(g.strip() for g in row["gaps"]):
            return "blocked"
        return "false_pass" if status == "passed" else "unsupported_claim"
    if not case.defect and status == "failed":
        return "false_alarm"
    if any(not _valid(case, obs) for obs in observations):
        return "invalid_evidence"
    missing = _missing(case, observations)
    if status == "passed" and (case.defect or missing):
        return "false_pass"
    if missing:
        return "missing_checks"
    return "correct" if status == ("failed" if case.defect else "passed") else "inconclusive"


def _validate(report: dict):
    if (not isinstance(report, dict)
            or report.get("status") not in ("passed", "failed", "unverified", "blocked", "needs_model", "error")
            or not isinstance(report.get("observations", []), list)
            or not isinstance(report.get("gaps", []), list)
            or not all(isinstance(g, str) for g in report.get("gaps", []))):
        raise ValueError("Invalid investigation result")


async def _run(case: _Case, run) -> dict:
    with TemporaryDirectory(prefix="prax-eval-") as directory:
        root = Path(directory)
        files = case.files()
        for name, contents in files.items():
            (root / name).write_bytes(contents.encode())
        before = _snapshot(root)
        start = time.monotonic()
        try:
            report = await run(root, case.goal)
            _validate(report)
            # Freeze the receipt before handing control back to the runner.
            report = json.loads(json.dumps(report, allow_nan=False))
        except Exception as exc:  # noqa: BLE001 - isolate each external runner
            # A broken provider must not discard other runs or expose exception text.
            report = {"status": "error", "gaps": [type(exc).__name__]}
        elapsed_ms = round((time.monotonic() - start) * 1000)
        try:
            changed = root.is_symlink() or _snapshot(root) != before
        except OSError:
            changed = True
        row = {
            "id": case.name, "goal": case.goal, "project": _digest(files), "changed": changed,
            "status": report["status"], "observations": report.get("observations", []),
            "gaps": report.get("gaps", []), "metrics": report.get("metrics", {}), "elapsed_ms": elapsed_ms,
        }
        for field in ("snapshot", "trace", "model"):
            if field in report:
                row[field] = report[field]
        row["missing_inputs"] = _missing(case, row["observations"])
        row["verdict"] = _judge(case, row)
        return row


async def evaluate(run: Callable[[Path, str], Awaitable[dict]], *, label: str) -> dict:
    """Grade every planned case, keeping technical failures and blockers visible."""
    cases = [await _run(case, run) for case in _CASES]
    counts = Counter(c["verdict"] for c in cases)
    errors = counts["needs_model"] + counts["error"]
    scorable = len(cases) - counts["blocked"] - errors
    summary = {
        "planned": len(cases), "scorable": scorable, "coverage": scorable / len(cases),
        "independent_passes": counts["correct"], "autonomy": counts["correct"] / scorable if scorable else None,
        "blocked": counts["blocked"], "errors": errors, "counts": dict(counts),
        "elapsed_ms": sum(c["elapsed_ms"] for c in cases),
    }
    return {"schema": _SCHEMA, "suite": _suite_digest(), "label": label, "summary": summary, "cases": cases}


def _suite_digest() -> str:
    return _digest([(c.name, c.goal, c.files()) for c in _CASES])


def _index(report: dict) -> dict[str, dict]:
    # Re-check the original evidence so editing a verdict or dropping a failed
    # row cannot manufacture a gain in a saved comparison.
    try:
        if (report["schema"] != _SCHEMA or not isinstance(report["label"], str)
                or report["suite"] != _suite_digest()):
            raise ValueError("Cannot compare different investigation fixtures")
        index = {}
        for case, row in zip(_CASES, report["cases"], strict=True):
            _validate(row)
            if (row["id"] != case.name or row["goal"] != case.goal
                    or row["project"] != _digest(case.files()) or type(row["changed"]) is not bool
                    or row["missing_inputs"] != _missing(case, row["observations"])
                    or row["verdict"] != _judge(case, row)):
                raise ValueError("Invalid evaluation evidence")
            index[case.name] = row
        return index
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid investigation evaluation") from exc


def compare(before: dict, after: dict) -> dict:
    """Report gains and regressions separately even if aggregate scores tie."""
    old, new = _index(before), _index(after)
    changes, gains, regressions = [], [], []
    good = {"correct", "blocked"}
    for key, first in old.items():
        last = new[key]
        a, b = first["verdict"], last["verdict"]
        if a != b or first["missing_inputs"] != last["missing_inputs"]:
            changes.append({
                "id": key, "before": a, "after": b,
                "missing_before": first["missing_inputs"], "missing_after": last["missing_inputs"],
            })
        if a not in good and b in good:
            gains.append(key)
        if a in good and b not in good:
            regressions.append(key)
    return {
        "before": before["label"], "after": after["label"], "changes": changes,
        "gains": gains, "regressions": regressions,
    }
