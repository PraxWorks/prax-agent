"""All Git mutations are confined to per-test temporary repositories."""

import os
import subprocess

import pytest

from prax.core.workspace_guard import WorkspaceGuard

_FILE = "work file.txt"
_BASE = "start\nmiddle\nend\n"


def git(root, *args, expected=0):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    result = subprocess.run(["git", "-c", "user.email=fixture@example.invalid", "-c", "user.name=fixture",
                             *args], cwd=root, env=env, capture_output=True, check=False, timeout=10)
    assert result.returncode == expected, result.stderr
    return result.stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "checkout"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / _FILE).write_text(_BASE)
    (root / "other").write_text("original\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "initial")
    return root


def review(result, reason):
    assert not result.passed and result.status == "REVIEW-REQUIRED" and reason in result.output


def test_no_index_writes_and_repeated_baseline(repo):
    (repo / "other").write_text("preexisting\n")
    git(repo, "add", "other")
    (repo / _FILE).write_text(_BASE.replace("start", "prior"))
    (repo / "未跟踪").write_text("preexisting  \n")
    index = repo / ".git/index"
    original = (index.read_bytes(), index.stat().st_mtime_ns)
    guard = WorkspaceGuard(repo)
    (repo / _FILE).write_text("prior\nmiddle\nlocal\n")
    assert guard.check([_FILE]).passed
    assert guard.check().passed
    (repo / _FILE).write_text("lost\nmiddle\nlocal\n")
    review(guard.check(), "重叠")
    assert original == (index.read_bytes(), index.stat().st_mtime_ns)


@pytest.mark.parametrize("commit", [False, True])
def test_independent_changes(repo, commit):
    guard = WorkspaceGuard(repo)
    (repo / _FILE).write_text("new\n")
    (repo / "other").write_text("parallel\n")
    git(repo, "add", "other")
    if commit:
        git(repo, "commit", "-qm", "parallel")
    result = guard.check([_FILE])
    assert result.passed and ("快进" if commit else "暂存") in result.output
    assert guard.check() == result


@pytest.mark.parametrize("commit", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_parallel_regions_independent_of_worker_claims(repo, commit, overlap):
    guard = WorkspaceGuard(repo)
    path = repo / _FILE
    path.write_text(_BASE.replace("start", "parallel"))
    git(repo, "add", _FILE)
    if commit:
        git(repo, "commit", "-qm", "parallel")
    path.write_text("lost\nmiddle\nend\n" if overlap else "parallel\nmiddle\nlocal\n")
    if overlap:
        review(guard.check(["other"]), "重叠")
        review(guard.check(), "重叠")
    else:
        result = guard.check([_FILE])
        assert result.passed and "同文件复核 1" in result.output


def test_disappearing_worker_edit_needs_review(repo):
    guard = WorkspaceGuard(repo)
    (repo / _FILE).write_text("replacement\n")
    git(repo, "commit", "-am", "parallel")
    review(guard.check([_FILE]), "并行提交")


def test_branch_switch_and_history_rewrite(repo):
    guard = WorkspaceGuard(repo)
    git(repo, "switch", "-qc", "new")
    review(guard.check(), "分支")
    git(repo, "switch", "-q", "main")
    git(repo, "commit", "--amend", "-qm", "replaced")
    review(guard.check(), "历史")


def test_in_progress_merge_then_unresolved_index(repo):
    git(repo, "switch", "-qc", "side")
    (repo / _FILE).write_text("side\n")
    git(repo, "commit", "-am", "side")
    git(repo, "switch", "-q", "main")
    (repo / _FILE).write_text("main\n")
    git(repo, "commit", "-am", "main")
    guard = WorkspaceGuard(repo)
    git(repo, "merge", "--no-edit", "side", expected=1)
    review(guard.check(), "冲突")
    (repo / _FILE).write_text("resolved\n")
    git(repo, "add", _FILE)
    review(guard.check(), "合并")


@pytest.mark.parametrize("stage", ["untracked", "unstaged", "staged", "committed", "marker"])
def test_new_warning_private_output(repo, stage):
    guard = WorkspaceGuard(repo)
    path = repo / ("new" if stage == "untracked" else _FILE)
    path.write_text("<<<<<<< private\n" if stage == "marker" else "private   \n")
    if stage in ("staged", "committed"):
        git(repo, "add", _FILE)
    if stage == "committed":
        git(repo, "commit", "-qm", "parallel")
    result = guard.check()
    review(result, "空白")
    assert "private" not in result.output


def test_existing_warning_can_shift_without_being_new(repo):
    (repo / _FILE).write_text("start\nmiddle\nend   \n")
    guard = WorkspaceGuard(repo)
    (repo / _FILE).write_text("new\nstart\nmiddle\nend   \n")
    assert guard.check().passed
    (repo / _FILE).write_text("new   \nstart\nmiddle\nend   \n")
    review(guard.check(), "空白")


@pytest.mark.parametrize("operation", ["dirty", "new", "delete", "stage", "commit", "untracked"])
def test_read_only_never_relaxes_on_changed_sources(repo, operation):
    (repo / _FILE).write_text("initial dirty\n")
    (repo / "untracked").write_text("prior\n")
    guard = WorkspaceGuard(repo, protect_sources=True)
    assert guard.check().passed
    if operation == "delete":
        (repo / "other").unlink()
    elif operation in {"stage", "commit"}:
        git(repo, "add", _FILE)
        if operation == "commit":
            git(repo, "commit", "-qm", "advance")
    else:
        (repo / (_FILE if operation == "dirty" else operation)).write_text("changed\n")
    review(guard.check(), "只读")


def test_sensitive_large_and_links_are_opaque(repo):
    (repo / ".env").write_text("SECRET=private\n")
    (repo / "linked").symlink_to(repo / ".env")
    with (repo / "huge").open("wb") as fh:
        fh.truncate(5 << 30)
    guard = WorkspaceGuard(repo, protect_sources=True)
    assert guard.check().passed
    (repo / ".env").write_text("SECRET=changed\n")
    result = guard.check()
    review(result, "只读")
    assert "SECRET" not in result.output


def test_actual_tool_failure_is_distinct(repo, tmp_path, monkeypatch):
    assert WorkspaceGuard(tmp_path).check().status == "HARNESS-ERROR"
    guard = WorkspaceGuard(repo)
    monkeypatch.setenv("PATH", "")
    result = guard.check()
    assert not result.passed and result.status == "HARNESS-ERROR"


def test_direct_call_and_concurrent_checks_share_an_immutable_baseline(repo):
    from concurrent.futures import ThreadPoolExecutor

    guard = WorkspaceGuard(repo)
    (repo / _FILE).write_text("local\nmiddle\nend\n")
    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(guard.check, [(), [_FILE]]))
    assert guard().passed and results == [guard(), guard()]


def test_parallel_staged_overlap_with_commit_is_visible_without_touched(repo):
    guard = WorkspaceGuard(repo)
    (repo / _FILE).write_text("commit\nmiddle\nend\n")
    git(repo, "commit", "-am", "parallel")
    (repo / _FILE).write_text("staged\nmiddle\nend\n")
    git(repo, "add", _FILE)
    review(guard(), "重叠")


def test_private_untracked_is_not_read_or_named(repo):
    guard = WorkspaceGuard(repo)
    (repo / ".env.local").write_text("private value\n")
    result = guard()
    review(result, "未跟踪")
    assert ".env" not in result.output and "private" not in result.output


def test_staged_edit_may_be_committed_but_not_overwritten(repo):
    path = repo / _FILE
    path.write_text("already staged\nmiddle\nend\n")
    git(repo, "add", _FILE)
    guard = WorkspaceGuard(repo)
    git(repo, "commit", "-qm", "accepted staged work")
    assert guard().passed
    path.write_text("lost\nmiddle\nend\n")
    git(repo, "commit", "-am", "replaced staged work")
    review(guard(), "重叠")


def test_metadata_only_change_in_index_still_compares_dirty_lines(repo):
    path = repo / _FILE
    path.write_text("dirty\nmiddle\nend\n")
    guard = WorkspaceGuard(repo)
    other = repo.parent / "staged"
    other.write_text("parallel\nmiddle\nend\n")
    oid = git(repo, "hash-object", "-w", str(other)).decode().strip()
    git(repo, "update-index", "--cacheinfo", "100644", oid, _FILE)
    review(guard(), "重叠")


_HEADER = "title\nsummary\nusage\nexamples\nsettings\nfunctions\n\n"
_PREVIOUS = "def previous():\n    return 1\n\n"
_ADDITION = "def additional():\n    return 2\n\n"


@pytest.fixture
def sections(repo):
    path = repo / _FILE
    path.write_text(_HEADER + _BASE)
    git(repo, "commit", "-am", "sections")
    path.write_text(_HEADER + _PREVIOUS + _BASE)
    return path


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("first", [False, True])
def test_independent_sections_at_old_block_boundary(sections, staged, first):
    if staged:
        git(sections.parent, "add", _FILE)
    guard = WorkspaceGuard(sections.parent)
    blocks = _ADDITION + _PREVIOUS if first else _PREVIOUS + _ADDITION
    sections.write_text("new line\n" + _HEADER + blocks + _BASE)
    result = guard.check([_FILE])
    assert result.passed and "同文件复核 1" in result.output


@pytest.mark.parametrize("commit", [False, True])
def test_parallel_section_at_same_boundary_needs_review(repo, commit):
    path = repo / _FILE
    path.write_text(_HEADER + _BASE)
    git(repo, "commit", "-am", "sections")
    guard = WorkspaceGuard(repo)
    path.write_text(_HEADER + _PREVIOUS + _BASE)
    git(repo, "add", _FILE)
    if commit:
        git(repo, "commit", "-qm", "parallel")
    path.write_text(_HEADER + _PREVIOUS + _ADDITION + _BASE)
    review(guard(), "重叠")


@pytest.mark.parametrize("blocks", [
    _PREVIOUS + "one more line\n",  # Same insertion site.
    _PREVIOUS + "extra\ncontinuation\n",  # No independent section.
    _PREVIOUS + _PREVIOUS,  # Ambiguous copy.
    _PREVIOUS + _PREVIOUS.replace("1", "3"),  # Repeated heading.
    _PREVIOUS.replace("1", "3") + _ADDITION,  # Old body overwritten.
    _PREVIOUS.replace("    return", "more\n    return"),  # Inside the old block.
    _ADDITION,  # Old block removed.
])
def test_indistinct_or_overwritten_sections_need_review(sections, blocks):
    guard = WorkspaceGuard(sections.parent)
    sections.write_text(_HEADER + blocks + _BASE)
    result = guard()
    review(result, "重叠")
    assert "原工作区" in result.output and "行" in result.output
    assert _FILE not in result.output and "previous" not in result.output


def test_safe_insertion_does_not_hide_later_overwrite(sections):
    sections.write_text(sections.read_text().replace("end", "earlier"))
    guard = WorkspaceGuard(sections.parent)
    sections.write_text(_HEADER + _PREVIOUS + _ADDITION + _BASE)
    review(guard(), "重叠")


def test_replacement_boundary_keeps_the_original_edit(repo):
    path = repo / _FILE
    path.write_text("start\nprior\nend\n")
    guard = WorkspaceGuard(repo)
    for block in ("local\nprior\n", "prior\nlocal\n"):
        path.write_text("start\n" + block + "end\n")
        assert guard().passed
    for block in ("prior\nprior\n", "prior\nmiddle\n", "lost\nlocal\n"):
        path.write_text("start\n" + block + "end\n")
        review(guard(), "重叠")


def test_deleted_region_cannot_be_reinstated_or_reused(repo):
    path = repo / _FILE
    path.write_text("start\nend\n")
    guard = WorkspaceGuard(repo)
    for text in (_BASE, "start\nlocal\nend\n", "start\nreplacement\n"):
        path.write_text(text)
        review(guard(), "重叠")


def test_partially_staged_change_cannot_restore_a_removed_line_at_boundary(repo):
    path = repo / _FILE
    path.write_text("start\nstaged\nend\n")
    git(repo, "add", _FILE)
    path.write_text("start\nstaged\ndirty\n")
    guard = WorkspaceGuard(repo)
    path.write_text("start\nstaged\nmiddle\ndirty\n")
    review(guard(), "重叠")


def test_generated_bytecode_still_requires_review_and_is_never_removed(repo):
    guard = WorkspaceGuard(repo)
    folder = repo / "__pycache__"
    folder.mkdir()
    blob = folder / "untrusted.pyc"
    blob.write_bytes(b"opaque\0data")
    result = guard()
    review(result, "Python 缓存路径")
    assert blob.read_bytes() == b"opaque\0data"
    assert "untrusted" not in result.output
