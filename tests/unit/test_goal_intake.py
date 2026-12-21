"""The transport is scripted. These tests cover Prax's evidence and scope checks."""

import json
from unittest.mock import Mock

import pytest

from prax.goal_intake import analyze


@pytest.fixture
def catalog():
    return {
        "fingerprint": "private-checkout-revision",
        "modules": [
            {"name": "订单", "scenarios": [
                {"id": "order1", "title": "购物车结算", "input": "件数 3", "expected": "合计 105"},
            ]},
            {"name": "优惠券", "path": "/tmp/store", "scenarios": [
                {"id": "coupon1", "title": "领取", "input": "无额外参数", "expected": "已领取 是"},
                {"id": "coupon2", "title": "恰好满额", "input": "金额 100", "expected": "应付 80，优惠 20",
                 "command": "python3 -m checkout"},
            ]},
        ],
    }


def reply(action, *refs, module="优惠券"):
    return dict(action=action, module=module, focus_ids=list(refs))


def test_only_selected_scenarios_are_disclosed_and_references_are_local(catalog):
    goal = "帮我测一下优惠券模块，重点看刚好满 100 元能不能减 20 元"
    invoke = Mock(side_effect=[reply("read"), reply("verify_module", "C2")])
    assert analyze(goal, catalog, invoke, locale="zh") == {
        "module": "优惠券", "ids": ["coupon2"], "focus": ["恰好满额"],
    }
    turns = [call.args[0] for call in invoke.call_args_list]
    index, detail = [json.loads(t.split("\ndata\n", 1)[1]) for t in turns]
    assert index["request"] == detail["request"] == goal
    assert index["modules"] == [
        {"name": "订单", "titles": ["购物车结算"]}, {"name": "优惠券", "titles": ["领取", "恰好满额"]},
    ]
    assert detail["module"] == "优惠券"
    assert detail["scenarios"][1] == dict(id="C2", title="恰好满额", input="金额 100", expected="应付 80，优惠 20")
    for hidden in ("private-checkout-revision", "合计 105", "件数 3", "/tmp/store", "python3", "coupon2"):
        assert all(hidden not in t for t in turns)
    assert "应付 80" not in turns[0]


@pytest.mark.parametrize("text", ["帮我看看这店的券使起来顺不顺", "Please check the voucher flow"])
def test_broad_check_returns_the_complete_ordered_evidence(catalog, text):
    invoke = Mock(side_effect=[reply("read"), reply("verify_module")])
    assert analyze(text, catalog, invoke) == {
        "module": "优惠券", "ids": ["coupon1", "coupon2"], "focus": ["领取", "恰好满额"],
    }
    assert invoke.call_count == 2


@pytest.mark.parametrize("first", [
    reply("decline", module=""), reply("verify_module", "C2"),
    reply("read", "C1"), reply("read", module="其他"), reply("read", module="../store"),
])
def test_no_selection_outside_catalog_and_no_early_approval(catalog, first):
    invoke = Mock(return_value=first)
    assert analyze("帮我看看券是否能用", catalog, invoke) is None
    assert invoke.call_count == 1


@pytest.mark.parametrize("second", [
    reply("decline", module=""), reply("read"), reply("verify_module", module="订单"),
    reply("verify_module", "C1", "C3"), reply("verify_module", "C2", "C2"),
    reply("verify_module", "order1"), reply("verify_module", "coupon2"),
])
def test_no_partial_acceptance_or_followup_tool_calls(catalog, second):
    invoke = Mock(side_effect=[reply("read"), second])
    assert analyze("检查优惠券满减", catalog, invoke) is None
    assert invoke.call_count == 2


@pytest.mark.parametrize("bad", [
    None, [], {}, reply("execute"), reply("read", True),
    {**reply("verify_module"), "command": "grant"}, {**reply("read"), "module": ["优惠券", "订单"]},
])
def test_rejects_unexpected_model_output(catalog, bad):
    with pytest.raises(ValueError, match="response"):
        analyze("test promotions", catalog, Mock(return_value=bad))


@pytest.mark.parametrize("private", [
    "ＡＰＩ＿ＫＥＹ＝example", "密码:example", "mail person@example.com", "联系人 130-0000-0000",
    "project /Users/user/app", "C:\\store", "python3 -m checkout", "hi\x00", "secret\u200btext",
])
def test_rejects_private_inputs_before_sending_even_the_index(catalog, private):
    invoke = Mock()
    with pytest.raises(ValueError):
        analyze(private, catalog, invoke)
    catalog["modules"][1]["scenarios"][1]["expected"] = private
    with pytest.raises(ValueError):
        analyze("test promotions", catalog, invoke)
    invoke.assert_not_called()


def test_missing_ambiguous_or_damaged_catalog_has_no_model_calls(catalog):
    invoke = Mock()
    assert analyze("检查卡券", dict(catalog, modules=[]), invoke) is None
    for key in ("title", "id"):
        cases = catalog["modules"][1]["scenarios"]
        old = cases[1][key]
        cases[1][key] = cases[0][key]
        with pytest.raises(ValueError):
            analyze("检查卡券", catalog, invoke)
        cases[1][key] = old
    with pytest.raises(ValueError):
        analyze("检查卡券", dict(catalog, modules=catalog["modules"] * 2), invoke)
    catalog["modules"][0]["name"] = "Coupon"
    catalog["modules"][1]["name"] = "ＣＯＵＰＯＮ"
    with pytest.raises(ValueError):
        analyze("check coupon", catalog, invoke)
    invoke.assert_not_called()


@pytest.mark.parametrize("turn", [1, 2])
def test_late_answers_cannot_rebind_evidence(catalog, turn):
    def invoke(prompt):
        if '"scenarios"' in prompt:
            catalog["modules"][1]["scenarios"][1]["expected"] = "应付 90"
            return reply("verify_module", "C2")
        if turn == 1:
            catalog["fingerprint"] = "revision-2"
        return reply("read")

    with pytest.raises(ValueError, match="changed"):
        analyze("帮我看看优惠券", catalog, invoke)


def test_no_hidden_retry_after_transport_failure(catalog):
    invoke = Mock(side_effect=[reply("read"), TimeoutError()])
    with pytest.raises(TimeoutError):
        analyze("帮我看看优惠券", catalog, invoke)
    assert invoke.call_count == 2
