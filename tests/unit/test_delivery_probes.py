"""Exercise the sandbox without any model, network or hidden checks."""
import sys

import pytest

from prax.delivery import probes
from prax.delivery.worker import _text

pytestmark = pytest.mark.asyncio
native = pytest.mark.skipif(sys.platform != "darwin", reason="requires snapshot sandbox")
TESTS = ("test_parts.py",)


async def _stress(test, old, new):
    files = {"test_parts.py": test, "parts.py": old}
    return await probes.boundaries(files, {**files, "parts.py": new}, TESTS, ["parts.py"], {})


@native
async def test_nested_decimal_loss_and_controls():
    test = ("from parts import peak as rank\n"
            "def test_rank():\n"
            "    rows = ['unit:12', 'unit:3']\n"
            "    assert rank(rows, strict=True) == '12'\n")
    original = "def peak(rows, strict): return max((x[5:] for x in rows), key=len)\n"
    limited = original.replace("key=len", "key=int")
    broken = await _stress(test, original, limited)
    assert broken["issue"] == "boundary_regression"
    assert len(broken["limits"]) == 2 and broken["controls"] == 2
    assert all(x["previous"] == "ok" and x["limit"] == "decimal" for x in broken["limits"])
    old_loss = await _stress(test, limited, limited)
    assert not old_loss["issue"] and old_loss["limits"][0]["previous"] == "limit"
    fixed = await _stress(test, limited, original)
    assert not fixed["issue"] and fixed["limits"] == []
    invalid = await _stress(test, original, "def peak(rows, strict):\n"
                            "    if any(len(x)>100 for x in rows): raise ValueError('outside domain')\n"
                            "    return '12'\n")
    assert not invalid["issue"] and invalid["controls"] == 0


@native
async def test_calendar_limit_native_failure_and_bounded_control():
    test = ("from datetime import datetime\nfrom parts import open_at\n"
            "def test_now():\n"
            "    stamp = datetime(2025, 6, 3, 11)\n"
            "    assert open_at(stamp) == stamp\n")
    original = "def open_at(at): return at\n"
    buggy = ("from datetime import timedelta\n"
             "def open_at(at):\n    end = at + timedelta(days=1)\n    return min(at, end)\n")
    check = await _stress(test, original, buggy)
    assert check["issue"] == "boundary_regression"
    assert [x["limit"] for x in check["limits"]] == ["datetime"]
    assert not (await _stress(test, buggy, original))["issue"]


@native
async def test_equivalent_named_arguments_are_probed():
    test = "from parts import rank\ndef test_call():\n    assert rank(text='8') == 8\n"
    check = await _stress(test, "def rank(text): return 8\n", "def rank(text): return int(text)\n")
    assert check["issue"] == "boundary_regression" and check["controls"] == 1


async def test_domain_quote_must_exist_in_original():
    claim = {"excluded": True, "quote": "Four digits only.", "source": "parts.py", "reason": "Width."}
    probes.validate_domain(claim, {"parts.py": "Four digits only."}, _text)
    for files in ({"parts.py": "Digits only."}, {"new.py": "Four digits only."}):
        with pytest.raises(ValueError):
            probes.validate_domain(claim, files, _text)
    assert not probes.excluded({"issue": "boundary_check_incomplete"}, claim)


@native
@pytest.mark.parametrize(("args", "expected", "fn", "result"), [
    ("[[(2, 3)]]", "[(2, 3)]", "copy", "match"),
    ("[[(2, 3)]]", "[[2, 3]]", "copy", "mismatch"),
    ("[True]", "1", "copy", "mismatch"),
    ("[{'n': 0}]", "{'n': False}", "copy", "mismatch"),
    ("[0]", "0", "unselected", "unsupported"),
    ("[0]", "0", "_private", "unsupported"),
    ("[0]", "0", "raises", "incomplete"),
    ("[0]", "0", "foreign", "incomplete"),
    ("[1+2]", "3", "copy", "incomplete"),
    ("[str(3)]", "'3'", "copy", "incomplete"),
    ("['hello']", "copy('hello')", "copy", "incomplete"),
])
async def test_exact_public_literal_only(args, expected, fn, result):
    files = {
        "test_parts.py": "from parts import copy, raises, foreign\n"
                         "def test_api():\n    copy(3)\n    raises(1)\n    foreign(1)\n",
        "parts.py": "def copy(x): return x\ndef unselected(x): return x\n"
                    "def _private(x): return x\ndef raises(x): return 1/x\nforeign = int\n",
    }
    case = {"path": "parts.py", "function": fn, "args": args, "expected": expected}
    assert await probes.reproduce(files, TESTS, ["parts.py"], {}, case) == result


async def test_probe_failures_never_clear_a_candidate(monkeypatch):
    async def failed(*a, **kw):
        raise ValueError
    monkeypatch.setattr(probes.runner, "_run_snapshot", failed)
    assert (await _stress("", "", ""))["issue"] == "boundary_check_incomplete"
    assert await probes.reproduce({}, TESTS, ["parts.py"], {}, {}) == "incomplete"


async def test_challenge_must_cite_opened_rule_and_editable_module():
    opened = {"doc.md": "One per box.", "parts.py": "", "other.py": ""}
    valid = {"path": "parts.py", "function": "total", "args": "[3]", "expected": "3",
                 "source": "doc.md", "quote": "One per box."}
    probes.validate(valid, opened, ["parts.py"], _text)
    for update in ({"path": "other.py"}, {"function": "_total"}, {"quote": "Missing"},
                   {"source": "parts.py"}, {"expected": ""}, {"function": "x.y"}, {"extra": "ok"}):
        with pytest.raises(ValueError):
            probes.validate({**valid, **update}, opened, ["parts.py"], _text)
