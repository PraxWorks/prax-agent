"""Bounded JSON requests and the fixed program run inside the snapshot sandbox."""

from __future__ import annotations

import json
import keyword

_MAX_INPUT = 8192


def _check_json(value, depth=0, remaining=_MAX_INPUT):
    # json.dumps alone would silently convert tuples and non-string object keys.
    # Bound the traversal even when a Python caller passes shared or cyclic objects.
    remaining -= 1
    if depth > 12 or remaining < 0:
        raise ValueError
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError
            remaining = _check_json(item, depth + 1, remaining - len(key))
    elif type(value) is list:
        for item in value:
            remaining = _check_json(item, depth + 1, remaining)
    elif type(value) is str:
        remaining -= len(value)
        if remaining < 0:
            raise ValueError
    elif value is not None and type(value) not in (int, float, bool):
        raise ValueError
    return remaining


def _public(name):
    return (type(name) is str and len(name) <= 128 and name.isidentifier() and not name.startswith("_")
            and not keyword.iskeyword(name))


def _args(args):
    return type(args) is list and len(args) <= 32


def encode_scenario(scenario: dict) -> bytes:
    """Validate the exact request before spending a run or recording arguments."""
    _check_json(scenario)
    if type(scenario) is not dict or scenario.keys() != {"class_name", "args", "steps"}:
        raise ValueError
    name, args, steps = scenario["class_name"], scenario["args"], scenario["steps"]
    if not _args(args) or (name == "" and args) or (name != "" and not _public(name)):
        raise ValueError
    if type(steps) is not list or not 1 <= len(steps) <= 12:
        raise ValueError
    for step in steps:
        if (type(step) is not dict or step.keys() != {"method", "args"}
                or not _public(step["method"]) or not _args(step["args"])):
            raise ValueError
    data = json.dumps(scenario, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > _MAX_INPUT:
        raise ValueError
    return data


# The request is data on stdin. Neither arguments nor project code enter the command.
BOOTSTRAP = r"""
import ast, importlib.util, json, os, sys, types

# Keep the report separate from project prints, even writes directly to fd 1.
report = os.dup(1)
os.dup2(2, 1)
os.write(report, b"\0")

def run():
    reason = "Invalid API request."
    try:
        request = json.load(sys.stdin)
        sys.argv = sys.argv[1:]
        path = os.path.abspath(sys.argv[0])
        name = request["class_name"]
        steps = request["steps"]
        reason = "API must be defined directly in the selected source."
        with open(path, "rb") as source:
            body = ast.parse(source.read(), filename=path).body
        if name:
            cls_node, = (n for n in body if isinstance(n, ast.ClassDef) and n.name == name)
            body = cls_node.body
        declared = {n.name for n in body if isinstance(n, ast.FunctionDef)}
        if any(step["method"] not in declared for step in steps):
            raise ValueError

        reason = "Could not load the selected module."
        sys.path.insert(0, os.path.dirname(path))
        spec = importlib.util.spec_from_file_location("_prax_snapshot", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        obj = None
        if name:
            reason = "Could not construct the selected class."
            cls = vars(module)[name]
            if not isinstance(cls, type) or cls.__module__ != spec.name or cls.__qualname__ != name:
                raise ValueError
            obj = cls(*request["args"])
            if type(obj) is not cls:
                raise ValueError

        trace = []
        for i, step in enumerate(steps, 1):
            reason = f"Step {i} requires a local function or instance method."
            method = step["method"]
            target = vars(cls if name else module)[method]
            qualified = f"{name}.{method}" if name else method
            if (type(target) is not types.FunctionType or target.__globals__ is not vars(module)
                    or target.__qualname__ != qualified or target.__code__.co_name != method):
                raise ValueError
            if name:
                bound = getattr(obj, method)
                if (type(bound) is not types.MethodType or bound.__self__ is not obj
                        or bound.__func__ is not target):
                    raise ValueError
                target = bound
            reason = f"API call failed at step {i}."
            if request.get("trace_api"):
                result, events = _trace_call(path, i, target, step["args"])
                trace.extend(events)
            else:
                result = target(*step["args"])
            reason = f"Step {i} did not return JSON data."
            line = json.dumps({"method": method, "result": result}, sort_keys=True,
                              ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            # Reject lossy conversions such as {1: "x"} becoming {"1": "x"}.
            if json.loads(line)["result"] != result:
                raise ValueError
            for char in "\x85\u2028\u2029":
                line = line.replace(char, "\\u%04x" % ord(char))
            os.write(report, (line + "\n").encode())
        if request.get("trace_api"):
            os.write(report, b"\0" + json.dumps(trace, ensure_ascii=False, separators=(",", ":")).encode())
    except BaseException:
        os.write(report, (reason + "\n").encode())
        raise SystemExit(1)

run()
"""
