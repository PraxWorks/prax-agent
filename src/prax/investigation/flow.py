"""Fixed, optional line tracer for the isolated API interpreter."""

BOOTSTRAP = r"""
import json, os, sys

# Share the budget across steps. Reserve one row and space for the truncation marker.
_trace_rows = 79
_trace_bytes = 6 * 1024 - 32

def _trace_value(value):
    kind = type(value)
    if kind is bool or (kind is int and -9999 <= value <= 9999):
        return value
    if kind is str and len(value) <= 256:
        return f"str:{len(value)}"
    if (kind is list or kind is tuple) and len(value) <= 16:
        lengths = []
        for item in value:
            if type(item) is not str or len(item) > 256:
                return None
            lengths.append(f"str:{len(item)}")
        return lengths

def _trace_call(path, step, function, args):
    events = []

    def on_call(frame, event, arg):
        code = frame.f_code
        # CO_OPTIMIZED excludes module and class namespaces. Exclude free variables too.
        if (event != "call" or type(code.co_filename) is not str or code.co_filename != path
                or type(code.co_name) is not str or not (code.co_flags & 1)):
            return None
        names = frozenset(code.co_varnames + code.co_cellvars)
        previous = None

        def on_line(frame, event, arg):
            nonlocal previous
            global _trace_rows, _trace_bytes
            if event != "line" or not frame.f_lineno:
                return on_line
            current = {}
            for key, value in frame.f_locals.items():
                if type(key) is str and key in names:
                    safe = _trace_value(value)
                    if safe is not None:
                        current[key] = safe
            changed = current if previous is None else {
                k: v for k, v in current.items()
                if type(previous.get(k)) is not type(v) or previous[k] != v
            }
            first = previous is None
            previous = current
            if first or changed:
                row = [step, code.co_name, frame.f_lineno, changed]
                size = 1 + len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode())
                if _trace_rows <= 0 or size > _trace_bytes:
                    events.append([step, "", 0, {}])
                    _trace_rows = -1
                    sys.settrace(None)
                    return None
                _trace_rows -= 1
                _trace_bytes -= size
                events.append(row)
            return on_line
        return on_line

    try:
        if _trace_rows >= 0 and type(path) is str and os.path.isabs(path):
            sys.settrace(on_call)
        result = function(*args)
    finally:
        sys.settrace(None)
    return result, events
"""
