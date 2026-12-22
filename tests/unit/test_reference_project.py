"""Project selection is explicit, local to a single request and read-only."""

import json
from unittest.mock import AsyncMock

import pytest

from prax.core.llm_client import LLMResponse
from prax.reference_project import named_in_request, resolve_reference
from prax.task_routing import plan_task


@pytest.fixture
def repos(tmp_path):
    current = tmp_path / "workspace"
    other = tmp_path / "my-repo"
    for path in (current, other):
        (path / ".git").mkdir(parents=True)
    return current, other


def test_match_one_user_named_project(repos):
    root, other = repos
    assert resolve_reference(root, "My-Repo", "读一下my-repo的实现") == other
    assert named_in_request("工具箱", "参考“工具箱”中的说明")
    assert named_in_request("Project A", "Check Project A.")
    assert not named_in_request("my-repo", "比对 my-repo-2 和 other-my-repo")


@pytest.mark.parametrize("target", ["../my-repo", ".git", ".hidden", "/tmp", "x/y", "x\\y",
                                     "unknown", "workspace", "my-repo\n", ""])
def test_invalid_or_unavailable_reference_never_falls_back(repos, target):
    with pytest.raises(ValueError):
        resolve_reference(repos[0], target, f"查看 {target} 里的源码")


def test_no_link_or_non_git_directory(repos):
    root, other = repos
    link = root.parent / "link"
    link.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError):
        resolve_reference(root, "link", "查看 link")
    (other / ".git").rmdir()
    with pytest.raises(ValueError):
        resolve_reference(root, other.name, "查看 my-repo")
    (other / ".git").symlink_to(root / ".git", target_is_directory=True)
    with pytest.raises(ValueError):
        resolve_reference(root, other.name, "查看 my-repo")


async def plan(goal, **fields):
    data = {"mode": "analyze", "diagnosis": "none", "summary": "查参考项目",
            "review_scope": {"followup": False, "items": []},
            "steps": ["核对"], "network": False, "conversation_source": "auto",
            "reference_project": "my-repo", "reference_material": "both", "local_instruction": ""}
    resp = LLMResponse([{"type": "text", "text": json.dumps({**data, **fields})}], stop_reason="end_turn")
    client = AsyncMock(complete=AsyncMock(return_value=resp))
    return await plan_task(goal, previous="查 my-repo", allow_references=True, client=client,
                           conversation_sources=("auto", "gemini"))


@pytest.mark.asyncio
async def test_independent_reference_and_active_action():
    route = await plan("查 my-repo 的历史对话与代码")
    assert route.diagnosis == "source" and route.conversation_source == "auto" and not route.edit
    local = "只修改当前项目的存储"
    route = await plan("参考 my-repo 的源码，" + local, mode="edit", local_instruction=local,
                       reference_material="files", conversation_source="none")
    assert route.edit and not route.run and route.local_instruction == local


@pytest.mark.asyncio
@pytest.mark.parametrize("goal,fields", [
    ("继续之前的任务", {}),
    ("请查 my-repo 的对话", {"conversation_source": "none"}),
    ("读 my-repo 源码", {"reference_material": "files"}),
    ("读 my-repo 对话", {"mode": "edit"}),
    ("请修改 my-repo", {"mode": "edit", "local_instruction": "修改 my-repo"}),
    ("参考 my-repo", {"mode": "edit", "local_instruction": "改当前项目"}),
    ("查 my-repo", {"mode": "run", "network": True, "local_instruction": "查"}),
    ("看代码", {"reference_project": ""}),
])
async def test_disallow_wider_access_from_context_or_invalid_decision(goal, fields):
    with pytest.raises(ValueError):
        await plan(goal, **fields)
