"""Fixed program copied into the restricted snapshot. No host-side module imports."""
# The date probes intentionally operate on the same naive datetimes as the public example.
# ruff: noqa: DTZ001, DTZ901
import ast
import copy
import datetime
import functools
import importlib
import itertools
import json
import os
import sys
import types
from pathlib import Path


def _literal(node, bindings):
    if isinstance(node, ast.Name):
        return bindings[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "datetime" and not node.keywords):
        return datetime.datetime(*(ast.literal_eval(a) for a in node.args))
    return ast.literal_eval(node)


def _calls(tests, changed):
    """Use direct imports and literal examples only. Never execute a test to extract inputs."""
    for index, test in enumerate(tests):
        tree = ast.parse(Path(test).read_bytes())
        imports = {}
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            path = node.module.replace(".", "/") + ".py"
            if path not in changed:
                path = "src/" + path
            if path not in changed:
                continue
            for item in node.names:
                if item.name.isidentifier() and not item.name.startswith("_"):
                    imports[item.asname or item.name] = (path, node.module, item.name)
        if not imports:
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("test"):
                continue
            bindings = {}
            for statement in fn.body:
                if isinstance(statement, ast.Assign):
                    for name in statement.targets:
                        if isinstance(name, ast.Name):
                            bindings.pop(name.id, None)
                            try:
                                bindings[name.id] = _literal(statement.value, bindings)
                            except (TypeError, KeyError, ValueError, OverflowError):
                                pass
                for call in ast.walk(statement):
                    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                            and call.func.id in imports):
                        yield index, call, bindings, imports[call.func.id]


@functools.lru_cache(maxsize=128)
def _function(target):
    path, module, name = target
    body = ast.parse(Path(path).read_bytes()).body
    if not any(isinstance(n, ast.FunctionDef) and n.name == name for n in body):
        raise ValueError
    owner = importlib.import_module(module)
    function = vars(owner)[name]
    if (Path(owner.__file__).resolve() != Path(path).resolve() or type(function) is not types.FunctionType
            or function.__globals__ is not vars(owner) or function.__qualname__ != name
            or function.__code__.co_name != name):
        raise ValueError
    return function


def _variants(value, limit, depth=0):
    if depth > 4:
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value[:8]):
            for kind, control, edge in _variants(item, limit, depth + 1):
                def replace(new, index=i):
                    return value[:index] + type(value)([new]) + value[index + 1:]
                yield kind, replace(control), replace(edge)
    if type(value) is str and 0 < limit <= 8192 and len(value) <= 256:
        start = 0
        for digits, group in itertools.groupby(value, lambda c: "0" <= c <= "9"):
            end = start + len(list(group))
            if digits:
                yield ("decimal", value[:start] + "9" * limit + value[end:],
                       value[:start] + "9" * (limit + 1) + value[end:])
            start = end
    if type(value) is datetime.datetime:
        edge = datetime.datetime.max.replace(second=value.second, microsecond=value.microsecond)
        yield "datetime", edge - datetime.timedelta(days=14), edge


def _limits(limit):
    errors = {}
    try:
        if 0 < limit <= 8192:
            int("9" * (limit + 1))
    except ValueError as exc:
        errors["decimal"] = (type(exc), exc.args)
    try:
        datetime.datetime.max + datetime.timedelta(days=1)
    except OverflowError as exc:
        errors["datetime"] = (type(exc), exc.args)
    return errors


def _observe(target, values, keys, kind, errors):
    try:
        args, named = copy.deepcopy(values)
        _function(target)(*args, **dict(zip(keys, named, strict=True)))
        return "ok"
    except (ValueError, OverflowError) as exc:
        if (type(exc), exc.args) == errors.get(kind):
            return "limit"
    except Exception:  # noqa: BLE001 - untrusted application errors cannot prove a limit
        return "other"
    return "other"


def _stress(request):
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    errors = _limits(limit)
    results = []
    for index, call, names, target in _calls(request["tests"], request["changed"]):
        try:
            args = [_literal(a, names) for a in call.args]
            kwargs = {kw.arg: _literal(kw.value, names) for kw in call.keywords}
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
        if None in kwargs:
            continue
        for n, (kind, control, edge) in enumerate(_variants((args, list(kwargs.values())), limit)):
            status = "other"
            if _observe(target, control, kwargs.keys(), kind, errors) == "ok":
                status = _observe(target, edge, kwargs.keys(), kind, errors)
            results.append([index, call.lineno, call.col_offset, n, kind, status])
            if len(results) >= 64:
                return results
    return results


def _data(text):
    node = ast.parse(text, mode="eval")
    if any(not isinstance(n, (ast.Expression, ast.Dict, ast.List, ast.Tuple, ast.Load, ast.Constant,
                              ast.UnaryOp, ast.USub, ast.UAdd)) for n in ast.walk(node)):
        raise ValueError
    return ast.literal_eval(node)


def _matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) in (list, tuple):
        return len(actual) == len(expected) and all(_matches(a, b) for a, b in zip(actual, expected))
    if type(expected) is dict:
        return (len(actual) == len(expected) and all(type(k) is str for k in expected)
                and all(type(k) is str for k in actual) and actual.keys() == expected.keys()
                and all(_matches(actual[k], v) for k, v in expected.items()))
    return type(expected) in (int, float, str, bool, type(None)) and actual == expected


def _reproduce(request):
    case = request["case"]
    args, expected = _data(case["args"]), _data(case["expected"])
    if type(args) is not list or len(args) > 32 or not _matches(args, args):
        return "unsupported"
    for _, _, _, target in _calls(request["tests"], request["changed"]):
        if (target[0], target[2]) == (case["path"], case["function"]):
            actual = _function(target)(*args)
            return "match" if _matches(actual, expected) else "mismatch"
    return "unsupported"


def main():
    report = os.dup(1)
    os.dup2(2, 1)
    sys.path.insert(0, str(Path("src").resolve()))
    request = json.loads(Path("_prax_request.md").read_bytes())
    result = _reproduce(request) if "case" in request else _stress(request)
    os.write(report, json.dumps(result, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
