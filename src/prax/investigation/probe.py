"""Interpret a bounded integer function from a snapshot. Never load the project."""

from __future__ import annotations

import ast
import operator

_ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Eq: operator.eq,
    ast.NotEq: operator.ne, ast.GtE: operator.ge, ast.Gt: operator.gt,
}


def _integer(value):
    if type(value) is not int or abs(value) > 1_000_000_000:
        raise ValueError("probe requires integers between -10^9 and 10^9")
    return value


def _name(name, reserved):
    if name.startswith("_") or name == "int" or name in reserved:
        raise ValueError("unsupported or shadowed name in probe")
    return name


def _annotation(node):
    if node is not None and not (isinstance(node, ast.Name) and node.id == "int"):
        raise ValueError("only int annotations are supported")


def _without_docstring(body):
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        return body[1:]
    return body


def _condition(node, scope, active):
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARISONS:
        left = _value(node.left, scope, active)
        right = _value(node.comparators[0], scope, active)
        return _COMPARISONS[type(node.ops[0])](left, right)
    raise ValueError("probe conditions require a single integer comparison")


def _value(node, scope, active):
    if isinstance(node, ast.Constant):
        return _integer(node.value)
    if isinstance(node, ast.Name) and node.id in scope:
        return scope[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _value(node.operand, scope, active)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        left = _value(node.left, scope, active)
        right = _value(node.right, scope, active)
        if not active:
            return 0
        return _integer(_ARITHMETIC[type(node.op)](left, right))
    if isinstance(node, ast.IfExp):
        test = _condition(node.test, scope, active)
        yes = _value(node.body, scope, active and test)
        no = _value(node.orelse, scope, active and not test)
        return yes if test else no
    raise ValueError("unsupported expression or unknown name in probe")


def _assign(stmt, scope, reserved, active):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
    elif isinstance(stmt, ast.AnnAssign) and stmt.simple:
        target = stmt.target
        _annotation(stmt.annotation)
    else:
        raise ValueError("unsupported statement in probe")
    if not isinstance(target, ast.Name):
        raise ValueError("probe assignments require one local name")  # noqa: TRY004 - invalid project syntax
    name = _name(target.id, reserved)
    scope[name] = _value(stmt.value, scope, active)


def _block(body, scope, reserved, active):
    """Validate both paths, computing arithmetic only for the chosen one.

    Return the names bound on every path reaching the next statement (None
    when all paths returned), and the actual result on the chosen path.
    """
    result = None
    for stmt in body:
        if scope is None:
            raise ValueError("unreachable statement in probe")
        if isinstance(stmt, ast.Return):
            value = _value(stmt.value, scope, active)
            if active:
                result = value
            scope = None
        elif isinstance(stmt, ast.If):
            test = _condition(stmt.test, scope, active)
            yes, yes_result = _block(stmt.body, scope.copy(), reserved, active and test)
            no, no_result = _block(stmt.orelse, scope.copy(), reserved, active and not test)
            if active:
                result = yes_result if test else no_result
                active = result is None
            if yes is None or no is None:
                scope = no if yes is None else yes
            else:
                scope = {k: (yes if test else no)[k] for k in yes.keys() & no.keys()}
        else:
            _assign(stmt, scope, reserved, active)
    return scope, result


def _check_depth(node, depth=0):
    if depth > 32:
        raise ValueError("probe expression too deep")
    for child in ast.iter_child_nodes(node):
        _check_depth(child, depth + 1)


class UnknownFunction(ValueError):
    """A typo in the selected symbol can be corrected without expanding the probe."""


def probe(source: str, function: str, value: int) -> int:
    """Probe a single public, one-argument Python function or raise ValueError.

    Only integer expressions, local assignments and branches are supported.
    Both paths must be in that subset and all paths must return an integer.
    """
    _integer(value)
    if (type(source) is not str or len(source) > 8192 or len(source.encode()) > 8192
            or type(function) is not str or len(function) > 128 or not function.isidentifier()):
        raise ValueError("invalid probe source or function")
    _name(function, set())
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError("cannot parse probe source") from exc
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("probe source too complex")
    _check_depth(tree)
    if not any(isinstance(stmt, ast.FunctionDef) and stmt.name == function for stmt in tree.body):
        raise UnknownFunction("No such top-level function. Check the documented entry point.")
    scope = {}
    target = None
    try:
        for stmt in _without_docstring(tree.body):
            if isinstance(stmt, ast.FunctionDef) and stmt.name == function and target is None:
                target = stmt
            else:
                _assign(stmt, scope, {function, *scope}, True)
        if target is None or target.decorator_list or getattr(target, "type_params", ()):
            raise ValueError("probe requires one undecorated function")
        args = target.args
        params = args.posonlyargs + args.args
        if len(params) != 1 or args.defaults or args.vararg or args.kwonlyargs or args.kwarg:
            raise ValueError("probe requires one positional argument")
        _annotation(params[0].annotation)
        _annotation(target.returns)
        scope[_name(params[0].arg, {function, *scope})] = value
        remaining, result = _block(_without_docstring(target.body), scope, {function, *scope}, True)
    except ZeroDivisionError as exc:
        raise ValueError("division by zero in probe") from exc
    if remaining is not None or result is None:
        raise ValueError("all probe paths must return an integer")
    return result
