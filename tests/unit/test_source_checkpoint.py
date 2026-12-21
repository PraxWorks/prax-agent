"""Recovery material must be current, scoped, bounded and untrusted."""

import os
import subprocess
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.codex_cli_executor import CollectionTimeout
from prax.core.run_journal import RunJournal
from prax.investigation.diagnosis import Diagnosis
from prax.task_routing import TaskRoute


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    root.mkdir()
    for name in ("app.py", "app_test.py", "unrelated.py", "private.py", "key.py"):
        (root / name).write_text("safe = True\n")
    for args in (("init", "-q", "--template="), ("add", "."), ("commit", "-qm", "fixture")):
        subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                        *args], cwd=root, check=True,
                       env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    (root / "app.py").write_text("new_value = 123\n")
    (root / "app_test.py").write_text("assert value == 123\n" * 64)
    (root / "unrelated.py").write_text("unrelated = True\n")
    (root / "private.py").write_text("sensitive = True\n")
    (root / "key.py").write_text("api_key = 'do not reveal'\n")
    return Diagnosis(root=root, journal=RunJournal(str(tmp_path), "case"),
                     question="check app.py, app_test.py, private.py and key.py",
                     plan=TaskRoute("analyze", "check", ("read",), diagnosis="source"),
                     progress=Mock(), fallback=AsyncMock(return_value="conditional answer"))


def test_fallback_receives_current_code_not_raw_diffs_or_unrelated_paths(repo):
    worker = Mock()
    worker.run.side_effect = CollectionTimeout("")
    summary = repo.check_local_changes()
    assert "app.py" in summary and "app_test.py" in summary
    assert "private.py" not in summary and "key.py" not in summary
    outcome, answer = repo.run("read", worker)
    assert not outcome.verified and "conditional answer" in answer
    refs = repo.fallback.await_args.args[0]["reread_excerpts_untrusted"]
    assert {item["path"] for item in refs} == {"app.py", "app_test.py"}
    assert all(0 < len(item["lines"]) <= 28 for item in refs)
    assert any(item["end"] == 64 for item in refs)
    assert "new_value" in str(refs) and "safe = True" not in str(refs)
    assert "new_value" not in repo.journal.path.read_text()
    worker.run.assert_called_once()


def test_modified_or_missing_excerpts_are_not_reused(repo):
    repo.check_local_changes()
    (repo.root / "app.py").write_text("new_value = 234\n")
    (repo.root / "app_test.py").unlink()
    assert repo._current_excerpts() == []


def test_only_model_selected_leads_used_without_named_files(repo):
    repo.question = "continue earlier task"
    assert repo.check_local_changes() == ""
    repo.follow_leads([{"sources": [{"path": "app.py", "start": 1, "end": 1}]}])
    assert "app.py" in repo.check_local_changes()
    assert [ref["path"] for ref in repo._current_excerpts()] == ["app.py"]
