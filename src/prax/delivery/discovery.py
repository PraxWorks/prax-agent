"""Ask for examples before measuring. Two contexts must agree on the expected outputs."""
from __future__ import annotations

import json
import time
from dataclasses import asdict

from ..investigation.api_runner import encode_scenario
from ..investigation.evidence import _PRIVATE
from ..investigation.runner import run_scenario
from .checks import Case, CheckRun
from .journal import digest

DESIGN = """The selected tests are green. Look for missing cases relevant to the request.
Use read_project to examine the current Markdown rule, implementation and public tests.
Pick one public module-level function that accepts positional JSON arguments and returns
a JSON value. Choose 2-8 distinct valid examples covering a likely counterexample and
nearby controls. Every expected output must follow from the rule, never infer a rule
from buggy code. Return only the following JSON shape, no runnable code or commands:
{"path":"module.py","function":"name","source":"rules.md","quote":"exact rule excerpt",
"cases":[{"args":[1],"expected":2},{"args":[0],"expected":0}]}
When evidence is missing, scope is ambiguous, the user forbids testing, or the interface
is unsuitable, return {"blocked":"brief reason"}. No permission to change the project."""

PREDICT = """Study the supplied specification and ordered list of calls. Do not try to
run anything. Predict each exact JSON return value using only the provided evidence.
The implementation, actual results and prior predictions are not available to you.
Compute each answer independently. Start with an empty state for each call.
Check the input shape and every element before returning the ordered list.
Return {"expected":[...]} with one return value per call in order, using the documented
output type. If a value is underdetermined, return {"blocked":"brief reason"}.
Do not use any tools or suggest edits."""


def _scenario(plan, case):
    return {"class_name": "", "args": [], "steps": [{"method": plan["function"], "args": case["args"]}]}


def validate(value, opened, role):
    if not isinstance(value, dict):
        raise TypeError
    raw = json.dumps(value, allow_nan=False, ensure_ascii=False)
    if len(raw.encode()) > 8192 or _PRIVATE.search(raw):
        raise ValueError
    if value.keys() == {"blocked"} and isinstance(value["blocked"], str) and value["blocked"].strip():
        return
    if role == "predict":
        if value.keys() != {"expected"} or not isinstance(value["expected"], list):
            raise ValueError
        return
    if value.keys() != {"path", "function", "source", "quote", "cases"}:
        raise ValueError
    path, document, quote, cases = (value[k] for k in ("path", "source", "quote", "cases"))
    if (not isinstance(path, str) or not path.endswith(".py") or path not in opened
            or not isinstance(document, str) or not document.endswith(".md") or document not in opened
            or not isinstance(quote, str) or not 3 <= len(quote.strip()) <= 2048 or quote not in opened[document]
            or not isinstance(cases, list) or not 2 <= len(cases) <= 8):
        raise ValueError
    for case in cases:
        if not isinstance(case, dict) or case.keys() != {"args", "expected"}:
            raise ValueError
        encode_scenario(_scenario(value, case))
    if len({digest(c["args"]) for c in cases}) != len(cases):
        raise ValueError


def confirmed(plan, prediction, files):
    validate(plan, files, "design")
    validate(prediction, {}, "predict")
    return ("blocked" not in plan and "blocked" not in prediction and
            digest(prediction["expected"]) == digest([c["expected"] for c in plan["cases"]]))


async def measure(files, plan, *, data=None):
    """One fresh process per call. Do not let exceptions count as proof of a bug."""
    start = time.monotonic()
    observed, cases = [], []
    blocked = ""
    try:
        for case in plan["cases"]:
            scenario = _scenario(plan, case)
            code, text = await run_scenario(files, plan["path"], scenario, data=data)
            if code or len(text.encode()) > 4096 or _PRIVATE.search(text):
                raise ValueError
            record = json.loads(text)
            if record["method"] != plan["function"]:
                raise ValueError
            actual = record["result"]
            ok = digest(actual) == digest(case["expected"])
            observed.append({**case, "actual": actual})
            cases.append(Case(f"{plan['path']}::{plan['function']}[{digest(case)[:24]}]",
                              "passed" if ok else "failed"))
    except (ValueError, TypeError, KeyError, RecursionError):
        blocked = "incomplete_measurement"
    result = CheckRun(tuple(cases), blocked, round((time.monotonic() - start) * 1000))
    return {**asdict(result), "observations": observed}
