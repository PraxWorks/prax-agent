"""Exercise the drafting and review loop with a scripted provider and real files."""
import json
import os
from contextlib import asynccontextmanager
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest

from prax.core.llm_client import LLMResponse, ModelConfig
from prax.delivery import brief
from prax.delivery.worker import Access

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Local drafts use POSIX file locks")


def reply(**fields):
    return LLMResponse([{"type": "text", "text": json.dumps(fields)}], "end_turn", {"input_tokens": 10})


def proposal(risk, source, *, latest="R1.3"):
    return reply(sections=[
        [{"kind": "risk", "text": risk, "sources": [source]}],
        [{"kind": "gap", "text": "复测排期未定。", "sources": [latest]}],
    ])


FIRST = proposal("回退耗时 18 分钟。", "R1.2")
UPDATE = proposal("回退耗时 12 分钟。", "R2.2", latest="R2.3")
APPROVE = reply(approved=True, reason="Citations and current conclusions match.")
REJECT = reply(approved=False, reason="Remove the resolved payment issue.")


def access(*answers):
    client = AsyncMock()
    client.complete.side_effect = answers
    return Access(client, ModelConfig("scripted", "test", "", "", "openai"))


@pytest.fixture
def material(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    previous, first, update, draft = (tmp_path / name for name in
                                      ("last.md", "initial.md", "update.md", "weekly.md"))
    previous.write_text("# 发布周会\n\n## 风险\n\n- 上周已完成的旧事项\n\n## 待确认\n")
    first.write_bytes("# 首轮\r\n回退耗时 18 分钟。\r\n复测排期未定。".encode())
    update.write_text("# 次轮\n回退耗时 12 分钟。\n复测排期未定。\n重复扣款已关闭。")
    return previous, first, update, draft


@pytest.mark.asyncio
async def test_updated_sources_and_local_only_edits(material):
    previous, first, update, draft = material
    model = access(FIRST, APPROVE, UPDATE, APPROVE, UPDATE, APPROVE)
    result = await brief.generate_brief(previous, [first], draft, access=model)
    assert result["status"] == "draft" and result["sent"] is False
    assert result["risks"] == result["gaps"] == 1
    assert result["sha256"] == sha256(draft.read_bytes()).hexdigest()
    assert result["metrics"]["usage"] == {"input_tokens": 20}
    assert [a["stage"] for a in result["metrics"]["attempts"]] == ["draft", "review"]
    original = draft.read_text()
    assert original.startswith("# 发布周会\n\n## 风险\n")
    assert "18 分钟。" in original and "initial.md#L2" in original
    edited = original.replace("## 待确认", "## 待会上确认") + "\n主持人私下标注\n"
    draft.write_text(edited)
    for _ in range(2):
        receipt = await brief.generate_brief(previous, [first, update], draft, access=model)
        assert receipt["preserved"] == 2 and receipt["sent"] is False
        current = draft.read_text()
        assert "18 分钟" not in current and "12 分钟。 `update.md#L2`" in current
        assert current.count("主持人私下标注") == 1 and "## 待会上确认" in current
    for call in model.client.complete.await_args_list:
        assert call.kwargs["tools"] == []
        sent = str(call.kwargs["messages"])
        for secret in ("上周已完成的旧事项", "主持人私下标注", "待会上确认", str(previous.parent), "initial.md"):
            assert secret not in sent
    review = json.loads(model.client.complete.await_args_list[-1].kwargs["messages"][0]["content"])
    assert review["project"]["lines"]["R2.4"] == "重复扣款已关闭。"
    assert set(review["project"]) == {"title", "headings", "lines", "proposal"}


def test_conflicts_preserve_human_words_separately_and_do_not_restore_closed_findings():
    prior = "# Weekly\n\n- Slow rollback\n- Open payment issue\n- Old FYI\n"
    edited = prior.replace("Slow rollback", "Ask about deployment phases").replace("- Old FYI\n", "")
    updated = "# Weekly\n\n- Rollback now 12 min\n- Old FYI\n"
    merged, count = brief._merge(prior, edited, updated)
    assert count == 2
    assert "Open payment issue" not in merged and "Old FYI" not in merged
    assert merged.startswith("# Weekly\n\n- Rollback now 12 min")
    assert "> - Ask about deployment phases" in merged
    assert brief._merge(updated, merged, updated)[0] == merged


@pytest.mark.asyncio
async def test_review_rejection_reworks_once_in_a_fresh_context(material):
    previous, first, update, draft = material
    wrong = proposal("支付仍在排查。", "R2.4", latest="R2.3")
    model = access(wrong, REJECT, UPDATE, APPROVE)
    result = await brief.generate_brief(previous, [first, update], draft, access=model)
    assert result["metrics"]["calls"] == 4 and "支付" not in draft.read_text()
    call = model.client.complete.await_args_list[2].kwargs
    assert "Remove the resolved payment issue." in call["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    FIRST,  # no citation of the newest input
    reply(sections=[]),
    proposal("made up", "R2.404"),
    proposal("[active](link)", "R2.3"),
    proposal("first\n# heading", "R2.3"),
    reply(send=True, message="approved"),
])
async def test_missing_evidence_and_invalid_structure_produce_no_draft(material, bad):
    previous, first, update, draft = material
    model = access(bad, bad, bad)
    with pytest.raises(ValueError):
        await brief.generate_brief(previous, [first, update], draft, access=model)
    assert not draft.exists() and not draft.with_suffix(".md.prax.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("responses", [
    [FIRST, REJECT, FIRST, REJECT],
    [FIRST, reply(approved="yes", reason="looks good")],
    [RuntimeError("transport detail")],
    [LLMResponse([{"type": "tool_use", "id": "send", "name": "send", "input": {}}], "tool_use")],
])
async def test_rejected_or_unavailable_model_keeps_current_draft(material, responses):
    previous, first, _, draft = material
    await brief.generate_brief(previous, [first], draft, access=access(FIRST, APPROVE))
    original = draft.read_bytes()
    with pytest.raises(ValueError) as error:
        await brief.generate_brief(previous, [first], draft, access=access(*responses))
    assert "transport detail" not in str(error.value)
    assert draft.read_bytes() == original


@pytest.mark.asyncio
async def test_pin_original_bytes_and_recheck_sources_before_writing(material):
    previous, first, _, draft = material
    pinned = brief.source_hashes(previous, [first])
    assert pinned[first.resolve()] == sha256(first.read_bytes()).hexdigest()
    first.write_text(first.read_text())
    model = access(FIRST, APPROVE)
    with pytest.raises(ValueError, match="changed"):
        await brief.generate_brief(previous, [first], draft, access=model, expected=pinned)
    model.client.complete.assert_not_called()
    responses = iter((FIRST, APPROVE))

    async def late_update(**kwargs):
        first.write_text("new input")
        return next(responses)

    model.client.complete.side_effect = late_update
    with pytest.raises(ValueError, match="changed"):
        await brief.generate_brief(previous, [first], draft, access=model)
    assert not draft.exists()


@pytest.mark.asyncio
async def test_preserve_a_concurrent_edit_and_refuse_unmanaged_drafts(material):
    previous, first, _, draft = material
    draft.write_text("unmanaged")
    model = access(FIRST, APPROVE)
    with pytest.raises(ValueError):
        await brief.generate_brief(previous, [first], draft, access=model)
    model.client.complete.assert_not_called()
    assert draft.read_text() == "unmanaged"
    draft.unlink()
    await brief.generate_brief(previous, [first], draft, access=model)
    responses = iter((FIRST, APPROVE))

    async def edit(**kwargs):
        draft.write_text("new note")
        return next(responses)

    model.client.complete.side_effect = edit
    with pytest.raises(ValueError, match="changed"):
        await brief.generate_brief(previous, [first], draft, access=model)
    assert draft.read_text() == "new note"


@pytest.mark.asyncio
async def test_no_linked_or_private_sources_or_overwriting_an_input(material):
    previous, first, update, draft = material
    model = access()
    with pytest.raises(ValueError):
        await brief.generate_brief(previous, [first], first, access=model)
    draft.symlink_to(first)
    with pytest.raises(ValueError):
        await brief.generate_brief(previous, [first], draft, access=model)
    with pytest.raises((OSError, ValueError)):
        await brief.generate_brief(previous, [draft], update, access=model)
    for value in ["", "x" * 65536, "API_KEY=placeholder"]:
        first.write_text(value)
        with pytest.raises(ValueError):
            await brief.generate_brief(previous, [first], update, access=model)
    model.client.complete.assert_not_called()


def test_cli_never_sends_or_prints_report_content(material, monkeypatch, capsys):
    previous, first, _, draft = material

    @asynccontextmanager
    async def connect(args):
        assert args.codex
        yield access(FIRST, APPROVE)

    monkeypatch.setattr(brief.providers, "connect", connect)
    args = ["--template", str(previous), "--report", str(first), "--output", str(draft), "--codex"]
    assert brief.main(args) == 0
    output = capsys.readouterr().out
    assert "回退耗时" not in output and json.loads(output)["sent"] is False
    with pytest.raises(SystemExit):
        brief.main([*args, "--send"])


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["record", "draft"])
async def test_write_failure_preserves_both_local_files(material, monkeypatch, failure):
    previous, first, update, draft = material
    await brief.generate_brief(previous, [first], draft, access=access(FIRST, APPROVE))
    draft.write_text(draft.read_text() + "\n本地备注\n")
    state = draft.with_suffix(".md.prax.json")
    before = draft.read_bytes(), state.read_bytes()
    replace = brief.Path.replace

    def refuse(path, target):
        if target == (state if failure == "record" else draft):
            raise PermissionError
        return replace(path, target)

    monkeypatch.setattr(brief.Path, "replace", refuse)
    with pytest.raises(PermissionError):
        await brief.generate_brief(previous, [first, update], draft, access=access(UPDATE, APPROVE))
    assert (draft.read_bytes(), state.read_bytes()) == before
