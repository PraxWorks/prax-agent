"""Markdown citations must round-trip through the original snapshot and offline replay."""
import json
from unittest.mock import AsyncMock

import pytest

from prax.core.llm_client import LLMResponse, ModelConfig
from prax.investigation import replay
from prax.investigation.evidence import Evidence, snapshot
from prax.investigation.runtime import investigate
from prax.investigation.verify import verify_report

FINDING = {"run_id": "r1", "path": "read.py", "source": "guide.md", "lines": [1],
           "explanation": "读到了最新数值 4。"}
RULE = "存档后，\n\n应读回 [最新] 数值。\n例外 (a.b) 保留原值。"


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [RULE, RULE.replace("\n", "\r\n"), RULE.replace("\n", "\r\n", 1)])
async def test_multiline_citations_keep_original_bytes_and_verify_offline(raw, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    files = {"guide.md": "# 说明\r\n\n规则：" + raw + " 请注意。\r\n", "read.py": "print(4)\r\n"}
    for path, text in files.items():
        (tmp_path / path).write_bytes(text.encode())
    before = snapshot(tmp_path)
    assert before[0] == files

    def answer(quote):
        data = {"status": "passed", "gaps": [], "finding": {**FINDING, "quote": quote}}
        return LLMResponse([{"type": "text", "text": json.dumps(data)}], "end_turn")

    client = AsyncMock()
    client.complete.side_effect = [
        LLMResponse([{"id": "open", "type": "tool_use", "name": "read_project",
                      "input": {"paths": list(files)}}], "tool_use"),
        LLMResponse([{"id": "run", "type": "tool_use", "name": "run_python",
                      "input": {"path": "read.py"}}], "tool_use"),
        answer(RULE), answer(raw),
    ]
    run = AsyncMock(return_value=(0, "4\n"))
    monkeypatch.setattr(replay, "run_python", run)
    report = await investigate(tmp_path, "核对存档数值", client=client,
                               model_config=ModelConfig("test", "test", "", "", "openai"), allow_python=True)
    assert report["status"] == "passed"
    assert report["snapshot"] == before[1]
    expected = {**FINDING, "quote": raw, "line": 3, "output": ["4"]}
    assert report["finding"] == expected
    assert [row["assessment"]["finding"] for row in report["trace"] if "assessment" in row] == [expected] * 2
    result = await verify_report(tmp_path, json.loads(json.dumps(report)), allow_python=True)
    assert result["verified"] and result["inputs_bound"]
    assert report["schema"] == "prax-investigation-v2"
    assert run.await_count == 2
    assert snapshot(tmp_path) == before
    for path, text in files.items():
        assert (tmp_path / path).read_bytes() == text.encode()


def verify(doc, quote, **changes):
    finding = {**FINDING, "quote": quote, **changes}
    evidence = Evidence({})
    evidence.read[finding["source"]] = doc
    reader = replay.Replay(evidence, scripts=True, api=False)
    reader.receipts["run"] = {"run_id": "r1", "path": finding["path"], "exit_code": 0, "stdout": "4\n"}
    return reader.verify(finding)


def test_exact_passage_takes_precedence_over_an_earlier_equivalent():
    mixed = RULE.replace("\n", "\r\n", 1)
    doc = mixed + "\n" + RULE
    assert verify(doc, RULE)["line"] == 5
    assert verify(doc, mixed)["line"] == 1


def test_original_passage_must_fit_the_same_limit_for_offline_replay():
    raw = "a" * 2045 + "\r\nb"
    quote = raw.replace("\r\n", "\n")
    assert verify(raw, quote)["quote"] == raw
    with pytest.raises(ValueError):
        verify(raw + "c", quote + "c")


@pytest.mark.parametrize("quote", [
    "存档后，\n应读回 [最新] 数值。", "存档后，\n\n应读回 最新 数值。",
    RULE.replace("a.b", "aXb"), RULE.replace("\n", "\r"), RULE + "\r",
])
def test_only_line_endings_may_differ(quote):
    with pytest.raises(ValueError):
        verify(RULE.replace("\n", "\r\n"), quote)


@pytest.mark.parametrize("field", ["path", "source", "explanation"])
def test_crlf_is_only_accepted_in_quotes(field):
    with pytest.raises(ValueError):
        verify(RULE, RULE, **{field: "extra\r\n" + FINDING[field]})
