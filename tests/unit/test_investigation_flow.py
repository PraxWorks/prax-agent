import json
import subprocess
import sys
import textwrap

import pytest

from prax.investigation.flow import BOOTSTRAP


@pytest.fixture
def trace_call():
    environment = {}
    exec(BOOTSTRAP, environment)  # noqa: S102 - fixed package code only, no user or project input
    original = sys.gettrace()
    try:
        yield environment["_trace_call"]
    finally:
        sys.settrace(original)


def _assert_empty_chunk_transitions(events):
    changes = [row[3] for row in events]
    first = next(i for i, change in enumerate(changes) if "space_left" in change)
    assert changes[first]["space_left"] == 0
    before = ["str:5", "str:1"]
    assert next(c["cur_line"] for c in reversed(changes[:first]) if "cur_line" in c) == before
    lines = [c["cur_line"] for c in changes[first:] if "cur_line" in c]
    assert lines[0] == [*before, "str:0"]
    assert next(line for line in lines if line != lines[0]) == before


def test_installed_textwrap_in_isolated_interpreter():
    code = BOOTSTRAP + """
import textwrap
result, events = _trace_call(textwrap.__file__, 1, textwrap.wrap, ["Order ABC12345", 6])
print(json.dumps([result, events]))
"""
    output = subprocess.check_output([sys.executable, "-I", "-S", "-B", "-c", code], timeout=5)
    result, events = json.loads(output)
    assert result == textwrap.wrap("Order ABC12345", 6)
    assert events and "Order" not in str(events) and "ABC12345" not in str(events)
    # The standard library can fix the trailing space. The sample below always exercises it.
    if result[0] == "Order ":
        _assert_empty_chunk_transitions(events)


def _sample(word, width):
    cur_line = [word, " "]
    space_left = width - sum(map(len, cur_line))
    cur_line.append("ABC12345"[:space_left])
    if not cur_line[-1].strip():
        del cur_line[-1]
    return "".join(cur_line)


def test_lengths_snapshot_in_place_changes_without_retaining_strings(trace_call):
    code = _sample.__code__
    result, events = trace_call(code.co_filename, 3, _sample, ["Order", 6])
    assert result == "Order "
    assert events[0][-1] == {"word": "str:5", "width": 6}
    assert all(step == 3 and name == "_sample" and line > 0 for step, name, line, _ in events)
    _assert_empty_chunk_transitions(events)
    assert all("word" not in delta and "width" not in delta for *_, delta in events[1:])


_GLOBAL = 852


def test_only_exact_safe_locals_and_no_user_hooks(trace_call):
    class TrapType(type):
        def __eq__(self, other):
            pytest.fail("compared a user-defined type")

    class Trap(list, metaclass=TrapType):
        def forbidden(self, *args):
            pytest.fail("inspected a user object")

        __len__ = __iter__ = __eq__ = __repr__ = forbidden

    captured = 123
    trap = Trap()

    def sample(obj, mixed, pair, huge, long_text, long_list, low, high):
        flag = 1
        flag = True
        flag = False
        return obj if _GLOBAL and captured and not flag else None

    args = [trap, ["private", trap], ("你好", ""), 10000, "private" * 100, ["x"] * 100, -9999, 9999]
    result, events = trace_call(sample.__code__.co_filename, 1, sample, args)
    assert result is trap
    assert [delta for *_, delta in events] == [
        {"pair": ["str:2", "str:0"], "low": -9999, "high": 9999},
        {"flag": 1}, {"flag": True}, {"flag": False},
    ]
    assert type(events[2][-1]["flag"]) is bool


def test_separate_frames_and_exact_path(trace_call):
    def recurse(n, constant):
        if n:
            return recurse(n - 1, constant)
        return textwrap.wrap("abcdefg", 4)

    path = recurse.__code__.co_filename
    result, events = trace_call(path, 1, recurse, [2, 10])
    assert result == ["abcd", "efg"]
    assert [row[1] for row in events] == ["recurse"] * 3
    assert [row[3] for row in events] == [{"n": n, "constant": 10} for n in (2, 1, 0)]
    assert trace_call(path + ".other", 2, recurse, [1, 10]) == (result, [])


def test_exception_propagates_once_and_disables_tracing(trace_call):
    calls = []

    def fail():
        calls.append(1)
        raise LookupError

    with pytest.raises(LookupError):
        trace_call(fail.__code__.co_filename, 1, fail, [])
    assert calls == [1] and sys.gettrace() is None


def _counter(limit):
    for i in range(limit):
        pass
    return limit


def _wide(limit):
    for i in range(limit):
        lengths = ["a"] * (15 + i % 2)
    return len(lengths)


@pytest.mark.parametrize("function", [_counter, _wide])
def test_shared_row_and_byte_limits_keep_calling_after_truncation(trace_call, function):
    path = function.__code__.co_filename
    events = []
    for step, limit in enumerate((4, 200, 3), 1):
        result, rows = trace_call(path, step, function, [limit])
        assert result == function(limit) and sys.gettrace() is None
        assert all(row[0] == step for row in rows)
        if step == 1:
            assert rows and rows[-1][1]
        if step == 3:
            assert not rows
        events.extend(rows)
    assert events[-1] == [2, "", 0, {}]
    assert sum(not row[1] for row in events) == 1
    if function is _counter:
        assert len(events) == 80
    else:
        assert len(events) < 80
    assert len(json.dumps(events, ensure_ascii=False, separators=(",", ":")).encode()) <= 6144
