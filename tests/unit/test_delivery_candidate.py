"""All modifications in these tests are confined to freshly created repositories."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess

import pytest

from prax.delivery import candidate
from prax.delivery.candidate import (
    apply_candidate,
    build_candidate,
    replace_text,
    snapshot,
    verify_candidate,
)
from prax.delivery.journal import digest, locked

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Local snapshot uses POSIX file descriptors")


def git(root, *args):
    return subprocess.check_output([
        "git", "-c", "user.name=Tester", "-c", "user.email=test@example.invalid",
        "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false",
        *args,
    ], cwd=root, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})


def commit(root):
    git(root, "add", "-f", ".")
    git(root, "commit", "-q", "-m", "fixture")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    git(root, "init", "-q")
    (root / "src").mkdir()
    (root / "src/alpha.py").write_bytes(b"value = 1\r\n")
    (root / "src/alpha.py").chmod(0o750)
    (root / "beta.py").write_text("name = '中文'")
    (root / "README.md").write_text("Rule\n")
    (root / "test_beta.py").write_text("assert True\n")
    commit(root)
    return root


def propose(snap):
    files = snap.files.copy()
    replace_text(snap, files, "src/alpha.py", "1", "2")
    replace_text(snap, files, "beta.py", "中文", "新值")
    return build_candidate(snap, files)


def test_only_read_selected_tracked_sources(project, monkeypatch):
    for path in ("private/a.py", ".env", ".env.py", ".cache/b.py", "secrets.py", "ignored.py", "other.txt",
                 "tests/helpers.py", "src/config.py", "conftest.py", "src/__init__.py"):
        file = project / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("")
    (project / ".gitignore").write_text("ignored.py\n")
    (project / "link.py").symlink_to(project / "beta.py")
    (project / "bad.py").write_bytes(b"\xff")
    (project / "binary.md").write_bytes(b"a\0b")
    (project / "hard.py").write_text("no")
    commit(project)
    os.link(project / "hard.py", project / "untracked.py")
    (project / "untracked.md").write_text("draft")
    original = candidate._read
    opened = set()

    def recording_read(fd, name):
        opened.add(name)
        return original(fd, name)

    monkeypatch.setattr(candidate, "_read", recording_read)
    snap = snapshot(project)
    assert not opened.intersection({"a.py", ".env", ".env.py", "b.py", "secrets.py", "ignored.py",
                                    "other.txt", "link.py", "untracked.py", "untracked.md"})
    assert set(snap.files) == {"src/alpha.py", "src/config.py", "src/__init__.py", "beta.py",
                               "README.md", "tests/helpers.py", "test_beta.py", "conftest.py"}
    assert snap.files["src/__init__.py"] == ""
    assert snap.allowed == ("beta.py", "src/__init__.py", "src/alpha.py")
    assert snap.files["src/alpha.py"] == "value = 1\r\n"
    with pytest.raises(TypeError):
        snap.files["beta.py"] = "changed"


def test_staged_and_unstaged_files_never_writable(project):
    (project / "src/alpha.py").write_bytes(b"staged\n")
    git(project, "add", "src/alpha.py")
    (project / "beta.py").write_text("unsaved")
    (project / "README.md").write_text("changed")
    snap = snapshot(project)
    assert snap.allowed == ()
    assert snap.dirty == ("README.md", "beta.py", "src/alpha.py")
    assert snap.files["beta.py"] == "unsaved"
    assert snap.files["src/alpha.py"] == "staged\n"
    for path in snap.dirty:
        with pytest.raises(ValueError):
            snapshot(project, [path])


def test_data_selection_read_only_and_bound_to_writeback(project):
    settings = project / "data" / "stock.json"
    settings.parent.mkdir()
    settings.write_bytes(b'{"count":12}\r\n')
    (project / "catalog.CSV").write_text("sku,price\n")
    commit(project)
    empty = snapshot(project)
    assert empty.omitted == ("catalog.CSV", "data/stock.json") and not empty.data
    snap = snapshot(project, fixtures=["data/stock.json"])
    assert snap.digest != empty.digest and "data/stock.json" not in snap.files
    assert snap.data["data/stock.json"] == '{"count":12}\r\n'
    assert snap.omitted == ("catalog.CSV",)
    with pytest.raises(TypeError):
        snap.data["data/stock.json"] = ""
    review = propose(snap)
    assert "data/stock.json" not in str(review)
    settings.write_bytes(b'{"count":10}\r\n')
    with pytest.raises(ValueError, match="changed"):
        apply_candidate(snap, review, review["digest"])
    assert (project / "beta.py").read_text() == "name = '中文'"


@pytest.mark.parametrize("name", ["untracked.csv", ".ignored.tsv", "nested/../src.txt", "private/stock.json",
                                  "binary.yml", "linked.json", "aliased.json", "src/alpha.py", "README.md"])
def test_invalid_test_data_never_enters_snapshot(project, name):
    (project / "private").mkdir()
    (project / "private/stock.json").write_text("[]")
    (project / ".ignored.tsv").write_text("test")
    (project / "binary.yml").write_bytes(b"\xff")
    (project / "linked.json").symlink_to("README.md")
    (project / "aliased.json").hardlink_to(project / "README.md")
    commit(project)
    (project / "untracked.csv").write_text("a,b")
    with pytest.raises(ValueError):
        snapshot(project, fixtures=[name])


def test_no_duplicate_or_excess_data_permissions(project):
    for bad in (["a.tsv", "a.tsv"], [f"f{i}.txt" for i in range(33)], "path.txt", [None]):
        with pytest.raises(ValueError, match="distinct"):
            snapshot(project, fixtures=bad)


def test_explicit_scope_is_exact(project):
    for scope in ([], "beta.py", ["beta.py", "beta.py"], ["README.md"], ["test_beta.py"], ["unknown.py"],
                  [str(project / "beta.py")], ["src/../beta.py"], ["./beta.py"], ["src\\alpha.py"], [None]):
        with pytest.raises(ValueError):
            snapshot(project, scope)
    linked = project.parent / "linked"
    linked.symlink_to(project, target_is_directory=True)
    for directory in (linked, project / "src", project.parent):
        with pytest.raises(ValueError):
            snapshot(directory)


def test_replacement_requires_a_single_exact_match_and_no_scope_change(project):
    (project / "beta.py").write_text("aaa\naaa\n")
    commit(project)
    snap = snapshot(project, ["beta.py"])
    files = snap.files.copy()
    for old, new in (("a", "b"), ("aaa\n", "b"), ("", "b"), ("missing", "b"), ("aaa\na", "aaa\na"),
                     ("aaa\na", "\0"), ("aaa\na", "b" * 1048577)):
        with pytest.raises(ValueError):
            replace_text(snap, files, "beta.py", old, new)
    with pytest.raises(ValueError):
        replace_text(snap, files, "src/alpha.py", "1", "2")
    assert files == snap.files
    for invalid in (files, {"beta.py": "b"}, {**files, "new.py": "x"}, {**files, "src/alpha.py": "b"}):
        with pytest.raises(ValueError):
            build_candidate(snap, invalid)


def test_large_tree_and_maximum_six_changes(project):
    for i in range(7):
        (project / f"module{i}.py").write_text("#" + "a" * 500000 + "\nvalue = 1\n")
    commit(project)
    snap = snapshot(project)
    assert len(snap.allowed) == 9
    with pytest.raises(ValueError):
        snapshot(project, list(snap.allowed[:7]))
    files = snap.files.copy()
    for i in range(6):
        replace_text(snap, files, f"module{i}.py", "1", "2")
    with pytest.raises(ValueError):
        replace_text(snap, files, "module6.py", "1", "2")
    assert len(build_candidate(snap, files)["changes"]) == 6


def test_portable_replay_and_exact_diff(project):
    snap = snapshot(project, ["src/alpha.py", "beta.py"])
    review = json.loads(json.dumps(propose(snap)))
    copy = shutil.copytree(project, project.parent / "replay")
    replay = snapshot(copy, ["beta.py", "src/alpha.py"])
    assert replay.digest == snap.digest
    files = verify_candidate(replay, review, review["digest"])
    assert set(review["changes"]) == set(snap.allowed)
    assert files["beta.py"] == "name = '新值'"
    assert "+++ b/src/alpha.py\n" in review["diff"] and "+value = 2\r\n" in review["diff"]
    assert review["diff"].count("\\ No newline at end of file\n") == 2
    assert (project / "beta.py").read_text() == (copy / "beta.py").read_text() == "name = '中文'"
    with pytest.raises(ValueError):
        verify_candidate(snapshot(project), review, review["digest"])


def test_reject_wrong_approval_and_rehashed_inconsistent_candidates(project):
    snap = snapshot(project)
    review = propose(snap)
    for wrong in (None, "", "0" * 64, snap.digest):
        with pytest.raises(ValueError):
            apply_candidate(snap, review, wrong)
    for change in ({"diff": "looks fine"}, {"allowed": ["test_beta.py"]}, {"head": "stale"},
                   {"changes": {"test_beta.py": "pass"}}, {"changes": {"../beta.py": "oops"}},
                   {"extra": True}, {"changes": {"beta.py": "different"}}):
        modified = {**review, **change}
        del modified["digest"]
        modified["digest"] = digest(modified)
        with pytest.raises(ValueError):
            apply_candidate(snap, modified, modified["digest"])
    assert snapshot(project).digest == snap.digest


def test_explicit_approval_preserves_existing_work_and_cannot_repeat(project):
    (project / "README.md").write_text("staged")
    git(project, "add", "README.md")
    (project / "README.md").write_text("more work")
    (project / "draft.py").write_text("new work")
    index = git(project, "ls-files", "--stage")
    snap = snapshot(project, ["src/alpha.py", "beta.py"])
    review = propose(snap)
    with locked(project), pytest.raises(ValueError):
        apply_candidate(snap, review, review["digest"])
    assert apply_candidate(snap, review, review["digest"]) == ["beta.py", "src/alpha.py"]
    assert (project / "beta.py").read_text() == "name = '新值'"
    assert (project / "src/alpha.py").read_bytes() == b"value = 2\r\n"
    assert stat.S_IMODE((project / "src/alpha.py").stat().st_mode) == 0o750
    assert (project / "README.md").read_text() == "more work"
    assert (project / "draft.py").read_text() == "new work"
    assert git(project, "ls-files", "--stage") == index
    with pytest.raises(ValueError):
        apply_candidate(snap, review, review["digest"])


@pytest.mark.parametrize("drift", ["test", "head", "staged", "symlink", "linked_dir"])
def test_recheck_project_before_write(project, drift):
    snap = snapshot(project)
    review = propose(snap)
    if drift == "head":
        git(project, "commit", "--allow-empty", "-qm", "new revision")
    elif drift == "staged":
        (project / "note.txt").write_text("staged")
        git(project, "add", "note.txt")
    elif drift == "test":
        (project / "test_beta.py").write_text("new test")
    else:
        target = project / ("src" if drift == "linked_dir" else "src/alpha.py")
        external = project.parent / "external"
        target.rename(external)
        target.symlink_to(external, target_is_directory=external.is_dir())
    with pytest.raises((OSError, ValueError)):
        apply_candidate(snap, review, review["digest"])
    assert (project / "beta.py").read_text() == "name = '中文'"
    assert (project / "src/alpha.py").read_bytes() == b"value = 1\r\n"


@pytest.mark.parametrize("interrupt", ["next_file", "io", "test", "already_written"])
def test_rollback_preserves_concurrent_edits(project, monkeypatch, interrupt):
    snap = snapshot(project)
    review = propose(snap)
    original = os.replace
    calls = 0

    def interrupted(source, target, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2 and interrupt == "io":
            raise OSError("write failed")
        original(source, target, **kwargs)
        if calls == 1 and interrupt != "io":
            path = {"next_file": "src/alpha.py", "test": "test_beta.py", "already_written": "beta.py"}[interrupt]
            (project / path).write_text("concurrent edit")

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises((OSError, ValueError)):
        apply_candidate(snap, review, review["digest"])
    for path, before in snap.files.items():
        edited = {"next_file": "src/alpha.py", "test": "test_beta.py", "already_written": "beta.py"}.get(interrupt)
        assert (project / path).read_bytes() == (b"concurrent edit" if path == edited else before.encode())
    assert not list(project.rglob(".prax-*"))


def test_local_approval_expires_if_checkout_is_replaced_with_identical_copy(project):
    snap = snapshot(project)
    review = propose(snap)
    moved = project.rename(project.parent / "moved")
    shutil.copytree(moved, project)
    assert snapshot(project).digest == snap.digest
    with pytest.raises(ValueError):
        apply_candidate(snap, review, review["digest"])
    assert snapshot(project).files == snap.files
