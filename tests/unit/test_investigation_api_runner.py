import asyncio
import json
import sys
import tempfile
from pathlib import Path

import pytest

from prax.investigation import runner

pytestmark = pytest.mark.asyncio
mac = pytest.mark.skipif(
    sys.platform != "darwin" or not Path(runner._SANDBOX).is_file(),
    reason="requires the macOS sandbox",
)


def scenario(*methods, cls="", args=None):
    return {"class_name": cls, "args": [] if args is None else args,
            "steps": [{"method": name, "args": []} for name in methods]}


async def test_bad_requests_never_launch(monkeypatch):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: pytest.fail("spawned"))
    bad = [
        None, {}, scenario(), scenario(*["f"] * 13), scenario("f", args=[1]),
        scenario("f", cls="pkg.C"), scenario("f", cls="_C"), scenario("f", cls=None),
        scenario("f" * 129), scenario("f", cls="Foo", args=[0] * 33), scenario("f", args=0),
        scenario("obj.f"), scenario("_hidden"), scenario("__class__"), scenario("f()"),
        {**scenario("f"), "code": "pass"}, {**scenario("f"), "steps": [{"method": "f"}]},
        {**scenario("f"), "steps": [{"method": "f", "args": [], "kwargs": {}}]},
    ]
    cycle = []
    cycle.append(cycle)
    for arg in [cycle, float("nan"), float("inf"), (1, 2), {1: True}, object(), "书" * 3000, "\udfff"]:
        request = scenario("f")
        request["steps"][0]["args"] = [{"key": arg}]
        bad.append(request)
    for request in bad:
        code, output = await runner.run_scenario({"a.py": "pass"}, "a.py", request)
        assert code != 0 and output == "Invalid API scenario."


async def test_no_unconfined_fallback(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", lambda *a, **kw: pytest.fail("spawned"))
    with pytest.raises(ValueError, match=runner._BLOCKED):
        await runner.run_scenario({"a.py": "def f(): pass"}, "a.py", scenario("f"))


@mac
async def test_trace_stays_separate_from_standard_output_and_cannot_be_requested_by_model():
    files = {"flow.py": "def measure():\n    name = 'private'\n    count = len(name)\n    return count\n"}
    plan = scenario("measure")
    code, output = await runner.run_scenario(files, "flow.py", {**plan, "trace_api": True})
    assert code == 1 and output == "Invalid API scenario."
    code, output, events = await runner.run_traced_scenario(files, "flow.py", plan)
    assert (code, output) == await runner.run_scenario(files, "flow.py", plan)
    assert code == 0 and json.loads(output)["result"] == 7
    assert events[-2:] == [[1, "measure", 3, {"name": "str:7"}], [1, "measure", 4, {"count": 7}]]
    assert "private" not in str(events)


@mac
async def test_stateful_methods_imports_and_clean_utf8_output():
    entry = "子目录/-entry.py"
    files = {
        "子目录/values.py": "factor = 2",
        entry: """
import os, sys
from values import factor
print("hidden on import")
if __name__ == "__main__":
    raise RuntimeError("entry point")
class Inventory:
    def __init__(self, start):
        print("hidden in constructor")
        self.stock = start
    def add(self, item, quantity):
        os.write(1, b"hidden direct write")
        self.stock[item] = self.stock.get(item, 0) + factor * quantity
    def summary(self):
        print("hidden diagnostics", file=sys.stderr)
        return self.stock
""",
    }
    request = scenario("summary", "add", "summary", cls="Inventory", args=[{"书": 1}])
    request["steps"][1]["args"] = ["书", 3]
    expected = (
        '{"method":"summary","result":{"书":1}}\n'
        '{"method":"add","result":null}\n'
        '{"method":"summary","result":{"书":7}}\n'
    )
    for _ in range(2):
        assert await runner.run_scenario(files, entry, request) == (0, expected)
    assert request["args"] == [{"书": 1}]


@mac
async def test_functions_get_only_json_data_and_preserve_line_boundaries():
    value = ["print('literal')\n\x85\u2028\u2029", {"data": [True, None, 1.5]}]
    request = scenario("echo", *(["inc"] * 11))
    request["steps"][0]["args"] = [value]
    files = {"a.py": """
n = 0
def echo(value): return value
def inc():
    global n
    n += 1
    return n
"""}
    code, out = await runner.run_scenario(files, "a.py", request)
    assert code == 0
    assert [json.loads(line) for line in out.splitlines()] == [
        {"method": "echo", "result": value},
        *({"method": "inc", "result": i} for i in range(1, 12)),
    ]


@mac
@pytest.mark.parametrize("source, cls", [
    ("from local import f", ""),
    ("def f(): pass\nfrom local import f", ""),
    ("def f(): pass\nf = len", ""),
    ("f = lambda: 1", ""),
    ("from local import A", "A"),
    ("class A: pass\nfrom local import A", "A"),
    ("class B:\n    def f(self): return 1\nclass A(B): pass", "A"),
    ("class A:\n    @property\n    def f(self): return len", "A"),
    ("class A:\n    @classmethod\n    def f(cls): return 1", "A"),
    ("class A:\n    @staticmethod\n    def f(): return 1", "A"),
    ("class A:\n    def __init__(self): self.f = len\n    def f(self): pass", "A"),
])
async def test_only_direct_local_definitions(source, cls):
    files = {"a.py": source, "local.py": "def f(): return 1\nclass A:\n    def f(self): return 2"}
    code, out = await runner.run_scenario(files, "a.py", scenario("f", cls=cls))
    assert code != 0 and out and '"result"' not in out


@mac
@pytest.mark.parametrize("statement", [
    "raise RuntimeError('private')", "raise SystemExit(0)", "return object()",
    "return (1, 2)", "return {1: 'private'}",
    "return float('nan')", "return {'private'}", "import os; os._exit(0)",
])
async def test_failed_step_never_claims_success_or_leaks_diagnostics(statement):
    files = {"a.py": f"def ok(): return 42\ndef fail():\n    print('private')\n    {statement}"}
    code, out = await runner.run_scenario(files, "a.py", scenario("ok", "fail"))
    assert code != 0 and out and "private" not in out and "Traceback" not in out
    assert out.splitlines()[0] == '{"method":"ok","result":42}'
    assert len(out.splitlines()) == 2


@mac
async def test_sandbox_copy_limits_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    outside = tmp_path / "other.md"
    outside.write_text("private")
    files = {"a.py": f"""
from pathlib import Path
def read(): return Path({str(outside)!r}).read_text()
def edit(): return Path("a.py").write_text("changed")
def huge(): return "书" * 3000
def loop():
    while True: pass
"""}
    for name in ("read", "edit"):
        code, out = await runner.run_scenario(files, "a.py", scenario(name))
        assert code != 0 and "private" not in out
    monkeypatch.setattr(runner, "_TIMEOUT", 0.5)
    for name in ("huge", "loop"):
        with pytest.raises(ValueError, match=runner._BLOCKED):
            await runner.run_scenario(files, "a.py", scenario(name))
    monkeypatch.setattr(runner, "_PROFILE", "invalid profile")
    with pytest.raises(ValueError, match=runner._BLOCKED):
        await runner.run_scenario(files, "a.py", scenario("read"))
    assert list(tmp_path.iterdir()) == [outside]
