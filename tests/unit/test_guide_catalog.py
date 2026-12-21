"""Only literal, readable guides from the project's current indexes are discoverable."""

import os
import subprocess
from pathlib import Path

import pytest

from prax.investigation.guide_catalog import guide_paths, is_registered_guide


def write(root, name, text="guide\n"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    return tmp_path


def test_local_index_only_exposes_explicit_paths(tmp_path):
    write(tmp_path, "AGENTS.md", """
[Plan](./docs/plan.md#step) and `docs/plan.md`
[More](docs/设计%20指南.md "Notes")
`docs/not-there.md` `.ai/rules/offline.md` docs/unlisted.md
`cat docs/unlisted.md` [remote](https://example.org/docs/unlisted.md)
[`docs/unlisted.md`](https://example.org/doc.md)
""")
    write(tmp_path, "docs/plan.md", "[Do not recurse](unlisted.md)")
    write(tmp_path, "docs/设计 指南.md")
    write(tmp_path, "docs/unlisted.md")
    write(tmp_path, ".ai/rules/offline.md")
    assert guide_paths(tmp_path) == ("docs/plan.md", "docs/设计 指南.md")
    assert not is_registered_guide(tmp_path, Path("docs/plan.md"))


def test_tracked_child_indexes_resolve_relative_paths_in_one_git_query(repo, monkeypatch):
    write(repo, "app/AGENTS.md", """
[Local](./docs/guide.md)
[Common](../.ai/rules/sub/guide.md#scope)
`../docs/guide.md` `../../escape.md`
""")
    write(repo, "app/docs/guide.md")
    write(repo, "docs/guide.md")
    write(repo, ".ai/rules/sub/guide.md")
    write(repo, "app/inner/AGENTS.md", "`../../.ai/rules/other.md`")
    write(repo, ".ai-local/AGENTS.md", "`../.ai/rules/other.md`")
    write(repo, ".ai/rules/other.md")
    git(repo, "add", "-f", ".")
    write(repo, "local/AGENTS.md", "`../.ai/rules/other.md`")
    calls = []
    original = subprocess.check_output

    def checked(argv, **kwargs):
        calls.append(argv)
        return original(argv, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", checked)
    assert guide_paths(repo) == ("app/docs/guide.md", ".ai/rules/sub/guide.md", "docs/guide.md")
    assert len(calls) == 1 and "ls-files" in calls[0]


def test_hidden_rules_require_both_registration_and_current_tracking(repo):
    path = Path(".ai/rules/guide.md")
    write(repo, path)
    index = write(repo, "AGENTS.md", f"`{path}`")
    git(repo, "add", "AGENTS.md")
    assert not is_registered_guide(repo, path)
    git(repo, "add", "-f", str(path))
    assert guide_paths(repo) == (str(path),)
    assert is_registered_guide(repo, path)
    assert not is_registered_guide(repo, repo / path)
    index.write_text("[remote](https://example.org/.ai/rules/guide.md)")
    assert not is_registered_guide(repo, path)
    index.write_text(f"[guide]({path}#section)")
    assert is_registered_guide(repo, path)
    git(repo, "rm", "-q", "--cached", str(path))
    assert not is_registered_guide(repo, path)


def test_hidden_siblings_private_paths_and_escapes_stay_closed(repo):
    blocked = [
        ".ai-local/rules/guide.md", ".ai/other/guide.md", ".ai/rules/.other/guide.md",
        ".ai/rules/.hidden.md", ".ai/rules/credentials.md", ".ai/rules/secret.md",
        ".ai/rules/config.md", ".ai/rules/other.txt", "docs/private.md", "docs/CONFIG/data.md",
        "docs/.local.md", "logs/output.md", "docs/token.md", "app/.ai/rules/guide.md",
    ]
    for name in blocked:
        write(repo, name)
    write(repo, ".ai/rules/guide.md")
    refs = [*blocked, "../outside.md", str(repo / ".ai/rules/guide.md"),
            "file:///.ai/rules/guide.md", "//host/.ai/rules/guide.md", "docs/../../outside.md",
            ".ai/rules/../other/guide.md", ".ai-local/../.ai/rules/guide.md", ".ai/rules/*.md"]
    write(repo, "AGENTS.md", "\n".join(f"`{name}`" for name in refs))
    git(repo, "add", "-f", ".")
    assert guide_paths(repo) == ()


def test_reject_links_and_special_files_even_when_tracked(repo):
    items = [".ai/rules/guide.md", ".ai/rules/sub/guide.md", ".ai/rules/fifo.md", ".ai/rules/hard.md"]
    for name in items:
        write(repo, name)
    index = write(repo, "AGENTS.md", "\n".join(f"`{name}`" for name in items))
    git(repo, "add", "-f", ".")
    target = write(repo, "other/guide.md")
    link, sub, fifo, hard = (repo / name for name in items)
    link.unlink()
    link.symlink_to(target)
    sub.parent.rename(repo / "moved")
    sub.parent.symlink_to(repo / "moved")
    fifo.unlink()
    os.mkfifo(fifo)
    os.link(hard, repo / "copy.md")
    assert guide_paths(repo) == ()
    link.unlink()
    write(repo, items[0])
    index.rename(repo / "other/index.md")
    index.symlink_to(repo / "other/index.md")
    assert not is_registered_guide(repo, Path(items[0]))
