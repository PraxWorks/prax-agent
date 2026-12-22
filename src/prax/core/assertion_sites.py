"""Index explicit Python assertion syntax without importing or executing the input."""

from __future__ import annotations

import ast
import dis
import types
from collections import Counter

_MAX_BYTES = 512 * 1024
_MAX_NODES = 50000
_MAX_SITES = 2048
_MAX_TEXT = 180

# Recognize the standard TestCase API, not arbitrary assertion-like helpers.
_UNIT = frozenset("""
    assertEqual assertNotEqual assertTrue assertFalse assertIs assertIsNot
    assertIsNone assertIsNotNone assertIn assertNotIn assertIsInstance assertNotIsInstance
    assertAlmostEqual assertNotAlmostEqual assertGreater assertGreaterEqual
    assertLess assertLessEqual assertRegex assertNotRegex assertCountEqual
    assertMultiLineEqual assertSequenceEqual assertListEqual assertTupleEqual
    assertSetEqual assertDictEqual assertRaises assertRaisesRegex assertWarns
    assertWarnsRegex assertLogs assertNoLogs assertIsSubclass assertNotIsSubclass
    assertHasAttr assertNotHasAttr assertStartsWith assertNotStartsWith
    assertEndsWith assertNotEndsWith
""".split())
# Number of arguments preceding the callable in the functional form.
_CONTEXT = {
    "raises": 1, "warns": 1, "assertRaises": 1, "assertWarns": 1,
    "assertRaisesRegex": 2, "assertWarnsRegex": 2,
}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _definitions(scope, prefix=""):
    """Ignore ambiguous names, including conditional redefinitions in this scope."""
    names = Counter()
    stack = list(scope.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES):
            if not isinstance(node, ast.Lambda):
                names[node.name] += 1
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names[node.id] += 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        stack.extend(ast.iter_child_nodes(node))
    for node in scope.body:
        if isinstance(node, ast.ClassDef) and names[node.name] == 1:
            yield from _definitions(node, prefix + node.name + ".")
        elif (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
              and node.name.startswith("test" if prefix else "test_") and names[node.name] == 1):
            yield prefix + node.name, node


def _assertion_call(node, context):
    func = node.func
    if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name):
        return False
    owner, name = func.value.id, func.attr
    if not ((owner == "self" and name in _UNIT)
            or (owner == "pytest" and name in ("raises", "warns"))):
        return False
    if name in ("assertLogs", "assertNoLogs"):
        return context
    if name in _CONTEXT:
        return context or len(node.args) > _CONTEXT[name]
    return not context


def _sites(function):
    stack = [(node, False) for node in function.body]
    while stack:
        node, context = stack.pop()
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, ast.Assert) or (
            isinstance(node, ast.Call) and _assertion_call(node, context)
        ):
            yield node
            continue
        for child in ast.iter_child_nodes(node):
            stack.append((child, isinstance(node, ast.withitem) and child is node.context_expr))


def _guarded_results(function):
    """Trace a failed, guarded call to the comparison its result would feed."""
    def assigned(stmt):
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call)):
            return stmt.targets[0].id
        return None

    for block in ast.walk(function):
        body = getattr(block, "body", None)
        if not isinstance(body, list):
            continue
        for i, guard in enumerate(body):
            if (not i or not isinstance(guard, ast.Try) or guard.orelse or guard.finalbody
                    or len(guard.body) != 1 or len(guard.handlers) != 1):
                continue
            expected, actual = assigned(body[i-1]), assigned(guard.body[0])
            handler = guard.handlers[0]
            error = handler.type.attr if isinstance(handler.type, ast.Attribute) else getattr(handler.type, "id", None)
            if (not expected or not actual or expected == actual or len(handler.body) != 1
                    or error in {None, "Exception", "BaseException"}):
                continue
            fail = handler.body[0]
            if not isinstance(fail, ast.Expr) or not isinstance(fail.value, ast.Call):
                continue
            fn = fail.value.func
            if not (isinstance(fn, ast.Attribute) and fn.attr == "fail"
                    and isinstance(fn.value, ast.Name) and fn.value.id in {"self", "pytest"}):
                continue
            # Stop at any intervening setup, branch or reassignment. Only the
            # comparison of the two results can own this failure.
            for stmt in body[i+1:]:
                if isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.Compare):
                    node, args = stmt, [stmt.test.left, *stmt.test.comparators]
                elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                      and _assertion_call(stmt.value, False)
                      and stmt.value.func.attr in {"assertIs", "assertEqual"}):
                    node, args = stmt.value, stmt.value.args[:2]
                else:
                    break
                operands = [arg.value if isinstance(arg, ast.Subscript) else arg for arg in args]
                if len(args) == 2 and {x.id for x in operands if isinstance(x, ast.Name)} == {actual, expected}:
                    yield node, guard.body[0].lineno
                    break


def sole_probe_check(source, name):
    """Legacy probes have no ordinal. Never guess between multiple checks.

    A single TestCase call can locate an observed failure, but cannot
    supply an assertion ordinal or count as direct proof of a pass.
    """
    try:
        matches = [fn for method, fn in _definitions(ast.parse(source))
                   if method == name or method.rpartition(".")[-1] == name]
        if len(matches) != 1:
            return None
        fn = matches[0]
        checks = list(_sites(fn))
        if not checks:
            statements = [s for s in ast.walk(fn) if isinstance(s, ast.stmt)
                          and s is not fn and not isinstance(s, (ast.For, ast.With))]
            if len(statements) != 1 or not isinstance(statements[0], ast.Expr):
                return None
            call = statements[0].value
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute)
                    or not isinstance(call.func.value, ast.Name) or call.func.value.id != "self"
                    or not call.func.attr.startswith("assert") or len(call.args) < 2):
                return None
            checks = [call]
        return checks[0].lineno if len(checks) == 1 else None
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _compound(site):
    expression = site.test if isinstance(site, ast.Assert) else site
    comparisons = 0
    for node in ast.walk(expression):
        if isinstance(node, (ast.BoolOp, ast.Tuple, ast.IfExp)):
            return True
        if isinstance(node, ast.Compare):
            comparisons += len(node.ops)
            if comparisons > 1:
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("all", "any"):
            return True
    return False


def _executable_lines(code, prefix=""):
    """Ignore optimized-out branches. Presence here is not proof a branch ran."""
    for child in code.co_consts:
        if not isinstance(child, types.CodeType) or child.co_name.startswith("<"):
            continue
        name = prefix + child.co_name
        if child.co_name.startswith("test"):
            line = child.co_firstlineno
            lines = set()
            for instruction in dis.get_instructions(child):
                line = instruction.starts_line or line
                position = getattr(instruction, "positions", None)
                if instruction.opname not in {"NOP", "RESUME", "RETURN_CONST", "RETURN_VALUE"}:
                    lines.add(getattr(position, "lineno", None) or line)
            yield name, lines
        yield from _executable_lines(child, name + ".")


def index_python(source: str) -> dict[str, list[dict]]:
    """Return test names and assertion sites in source order, with 1-based inclusive lines.

    Index module test_* functions and direct class test* methods. A context
    assertion spans its call, not the guarded body. Names are syntactic; helper
    bodies, imports, aliases and test collection are never resolved. An invalid
    or over-budget file yields no index, rather than a partial numbering.
    """
    if not isinstance(source, str) or len(source) > _MAX_BYTES:
        return {}
    try:
        source = source.replace("\r\n", "\n").replace("\r", "\n")
        data = source.encode("utf-8")
        if len(data) > _MAX_BYTES:
            return {}
        tree = ast.parse(source)
        if any(i > _MAX_NODES for i, _ in enumerate(ast.walk(tree), 1)):
            return {}
        compiled = compile(tree, "<test>", "exec", dont_inherit=True, optimize=0)
        executable = dict(_executable_lines(compiled))
        # AST columns are UTF-8 byte offsets, even for non-ASCII source.
        starts = [0] + [i + 1 for i, b in enumerate(data) if b == 10]
        result = {}
        remaining = _MAX_SITES
        for name, function in _definitions(tree):
            sites = sorted(_sites(function), key=lambda x: (x.lineno, x.col_offset))
            remaining -= len(sites)
            if remaining < 0:
                return {}
            rows = []
            guards = dict(_guarded_results(function))
            for i, node in enumerate(sites):
                line, end = node.lineno, node.end_lineno
                left = starts[line - 1] + node.col_offset
                right = starts[end - 1] + node.end_col_offset
                segment = data[left:right].decode("utf-8")
                text = " ".join(part.strip() for part in segment.splitlines() if part.strip())
                shared = ((i > 0 and sites[i - 1].end_lineno >= line)
                          or (i + 1 < len(sites) and sites[i + 1].lineno <= end))
                rows.append({"line": line, "end": end, "text": text[:_MAX_TEXT],
                             "compound": shared or len(text) > _MAX_TEXT or _compound(node)})
                if node in guards and not rows[-1]["compound"]:
                    rows[-1]["guard_line"] = guards[node]
                if ((isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant))
                        or not any(n in executable.get(name, ()) for n in range(line, end + 1))):
                    rows[-1]["inactive"] = True
            result[name] = rows
        return result
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError):
        return {}
