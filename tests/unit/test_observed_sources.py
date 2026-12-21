"""Only source lines actually returned by a successful read are review candidates."""

import shlex

import pytest

from prax.investigation.observed_sources import observed_ranges


def event(command, output, **fields):
    return {"type": "item.completed", "item": {
        "type": "command_execution", "command": command, "aggregated_output": output,
        "status": "completed", "exit_code": 0, **fields,
    }}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/main.py").write_text("one\n  two\nthree\nfour\n")
    (tmp_path / "other.py").write_text("other\n")
    return tmp_path


def test_shell_batch_with_eof_numbering_and_truncation(root):
    command = "cat other.py && sed -n '3,90p' lib/main.py; nl -ba lib/main.py | sed -n '2,4p'"
    output = "other\nthree\nfour\n     2\t  two\n     3\tthree\n     4\tfo…"
    assert observed_ranges(root, event("/bin/zsh -lc " + shlex.quote(command), output)) == [
        {"path": "other.py", "start": 1, "end": 1},
        {"path": "lib/main.py", "start": 3, "end": 4},
        {"path": "lib/main.py", "start": 2, "end": 3},
    ]


def test_search_only_cites_returned_lines_within_operands(root):
    output = "lib/main.py:1:one\nlib/main.py:3:three\nlib/main.py:4:four\nother.py:1:other"
    assert observed_ranges(root, event("rg -n 'one|three|four' lib", output)) == [
        {"path": "lib/main.py", "start": 1, "end": 1},
        {"path": "lib/main.py", "start": 3, "end": 4},
    ]
    assert observed_ranges(root, event("rg -n two lib/main.py", "2:  two")) == [
        {"path": "lib/main.py", "start": 2, "end": 2},
    ]


def test_cat_never_fills_in_unobserved_lines(root):
    lines = [f"line {i}\n" for i in range(100)]
    (root / "long.py").write_text("".join(lines))
    assert observed_ranges(root, event("cat ./long.py", "".join(lines[:36]) + "truncated")) == [
        {"path": "long.py", "start": 1, "end": 28},
        {"path": "long.py", "start": 29, "end": 36},
    ]


@pytest.mark.parametrize(("cmd", "output"), [
    ("cat lib/main.py", "  two\n"), ("sed -n '3p' lib/main.py", "one\n"),
    ("nl -ba lib/main.py | sed -n '2,4p'", "     3\tthree\n"),
    ("rg -n one lib", "lib/main.py:1:unknown"), ("rg one lib", "lib/main.py:1:one"),
    ("rg -n two lib/main.py", "2:two"), ("cat $(touch marker)", "one"),
    ("cat 'unclosed", "one"), ("echo other", "other"),
    ("cat other.py", "other\n" + "x" * 500_000),
    ("sed -n '1," + "9" * 6000 + "p' other.py", "other"),
    ("cat other.py", "other\n\x00"), ([], "other"), ("cat other.py", {}),
])
def test_unverified_and_malformed_output(root, cmd, output):
    assert observed_ranges(root, event(cmd, output)) == []
    assert not (root / "marker").exists()


@pytest.mark.parametrize("fields", [{"exit_code": 1}, {"exit_code": False}, {"exit_code": None},
                                     {"status": "failed"}, {"type": "agent_message"},
                                     {"cwd": "/another/project"}])
def test_failed_or_incomplete(root, fields):
    assert observed_ranges(root, event("cat other.py", "other", **fields)) == []
    assert observed_ranges(root, {**event("cat other.py", "other"), "type": "item.started"}) == []


def test_dangerous_sources(root):
    (root / "alias.py").symlink_to(root / "other.py")
    (root / "link").symlink_to(root / "lib")
    (root / "auth.py").write_text("password = 'example'")
    for name in ["secret.py", ".hidden.py", "vendor.py.txt"]:
        (root / name).write_text("other")
    for name in ["secret.py", ".hidden.py", "vendor.py.txt", "alias.py",
                 str(root / "other.py"), "lib/../other.py"]:
        assert not observed_ranges(root, event(f"cat {name}", "other"))
        assert not observed_ranges(root, event("rg -n other", f"{name}:1:other"))
    assert not observed_ranges(root, event("cat link/main.py", "one"))
    assert not observed_ranges(root, event("cat auth.py", "password = 'example'"))
    (root / "hard.py").hardlink_to(root / "other.py")
    assert not observed_ranges(root, event("cat hard.py", "other"))


def test_relative_directory_and_separate_numbered_read(root):
    cmd = "cd lib && rg -n one main.py && nl -ba main.py | sed -n '3,4p'"
    assert observed_ranges(root, event(cmd, "1:one\n     3\tthree\n     4\tfour\n")) == [
        {"path": "lib/main.py", "start": 1, "end": 1},
        {"path": "lib/main.py", "start": 3, "end": 4},
    ]


def test_numbered_read_after_metadata_is_verified_against_disk(root):
    cmd = "git status --short; nl -ba lib/main.py | sed -n '3,4p'"
    assert observed_ranges(root, event(cmd, " M demo\n  3\tthree\n  4\tfour\n")) == [
        {"path": "lib/main.py", "start": 3, "end": 4},
    ]
    assert not observed_ranges(root, event(cmd, " M demo\n 3\tother\n 4\tfour\n"))
    assert not observed_ranges(root, event(cmd, " M demo\n 4\tfour\n"))


@pytest.mark.parametrize("cmd", ["cat other.py > marker", "cat other.py | sed -n '1p'",
                                 "cd .. && cat other.py", "cat other.py $(touch marker)"])
def test_unrecognized_read_never_executes(root, cmd):
    assert not observed_ranges(root, event(cmd, "other"))
    assert not (root / "marker").exists()
