"""Host-supplied pytest entry point for the existing isolated replay process.

pytest's XML reporter groups reports by node id. A native subtest reuses
its parent's id, which can collapse separate cases into a single XML row.
Split their identities during reporting only, without changing collection,
test execution, outcomes, exit codes or our strict JUnit checks.
"""

# Pass the code directly so a checkout cannot shadow a new Prax plugin file.
PYTEST_ENTRY = r"""
from collections import Counter
import dis
import hashlib
import marshal
import os
import sys
import types

import pytest

try:
    from _pytest.subtests import SubtestReport
except ModuleNotFoundError as exc:
    if exc.name != "_pytest.subtests":
        raise
    SubtestReport = ()


def parameter_key(value):
    # Function repr contains the process address. Only normalize plain, stateless
    # Python functions. Retain conservative identity checks for dynamic bindings.
    if (type(value) is not types.FunctionType or value.__closure__ or value.__defaults__
            or value.__kwdefaults__ or value.__dict__):
        return None
    code = value.__code__
    module = sys.modules.get(value.__module__) if type(value.__module__) is str else None
    if (type(module) is not types.ModuleType or value.__globals__ is not vars(module)
            or any(i.opname in {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF", "IMPORT_NAME"}
                   for i in dis.get_instructions(code))):
        return None
    if any(isinstance(c, types.CodeType) for c in code.co_consts):
        return None
    filename = code.co_filename
    if os.path.isabs(filename) and filename.startswith(os.getcwd() + os.sep):
        filename = os.path.relpath(filename)
    # Keep constants, qualified name, source position and bytecode. Never put
    # a parameter or function body in a report. v2 avoids reference-count effects.
    body = marshal.dumps(code.replace(co_filename=filename), 2)
    return value.__module__, value.__qualname__, hashlib.sha256(body).hexdigest()


if SubtestReport:
    # pytest converts values to display strings before logreport. Intercept only
    # this module's rendering of subtest parameters in this private child.
    from _pytest import subtests
    render = getattr(subtests, "saferepr", None)
    if render is not None:
        def stable_label(value, *args, **kwargs):
            key = parameter_key(value)
            if key is None:
                return render(value, *args, **kwargs)
            raw = repr(key).encode("utf-8", "backslashreplace")
            return "<function-v1-" + hashlib.sha256(raw).hexdigest() + ">"

        subtests.saferepr = stable_label


class SubtestIDs:
    def __init__(self):
        self.seen = Counter()

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_logreport(self, report):
        if not isinstance(report, SubtestReport):
            yield
            return
        if report.when != "call":
            raise RuntimeError("Unexpected subtest phase")
        parent = report.nodeid
        context = report.context
        # Never expose the message or parameter values in the recorded id.
        key = repr((context.msg, sorted(context.kwargs.items())))
        token = hashlib.sha256(key.encode("utf-8", "backslashreplace")).hexdigest()[:24]
        self.seen[parent, token] += 1
        report.nodeid = f"{parent}[sub-{token}-{self.seen[parent, token]}]"
        try:
            yield
        finally:
            report.nodeid = parent


sys.exit(pytest.main(sys.argv[1:], plugins=[SubtestIDs()]))
"""
