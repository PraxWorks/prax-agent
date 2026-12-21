from textwrap import dedent

import pytest

from prax.core.assertion_sites import index_python


def test_index_source_order_and_class_scopes():
    source = dedent('''\
        def test_z():
            if flag:
                with pytest.raises(ValueError, match="wrong"):
                    bad()
            assert ok
            with pytest.warns(Warning):
                noisy()

        class TestA:
            class Inner:
                async def test_a(self):
                    self.assertEqual(await load(), 2)
                    with self.assertRaises(TypeError):
                        bad()
            def test_a(self):
                self.assertTrue(True)
        def test_empty():
            pass
    ''')
    result = index_python(source)
    assert list(result) == ["test_z", "TestA.Inner.test_a", "TestA.test_a", "test_empty"]
    assert result["test_z"] == [
        {"line": 3, "end": 3, "text": 'pytest.raises(ValueError, match="wrong")', "compound": False},
        {"line": 5, "end": 5, "text": "assert ok", "compound": False},
        {"line": 6, "end": 6, "text": "pytest.warns(Warning)", "compound": False},
    ]
    assert [item["text"] for item in result["TestA.Inner.test_a"]] == [
        "self.assertEqual(await load(), 2)", "self.assertRaises(TypeError)"
    ]
    assert result["TestA.test_a"][0]["text"] == "self.assertTrue(True)"
    assert result["test_empty"] == []


def test_source_is_never_run_and_decorators_and_helpers_are_not_sites():
    source = dedent('''\
        if __name__: raise RuntimeError("do not execute")
        @pytest.raises(ValueError, bad)
        def test_body(arg=pytest.warns(Warning, noisy)):
            @pytest.raises(ValueError, bad)
            def helper():
                assert False
            class Inner:
                def test_shadow(self):
                    self.assertTrue(False)
            fn = lambda: pytest.warns(Warning, noisy)
            helper()
            assert visible
        def helper():
            assert False
    ''')
    assert index_python(source) == {
        "test_body": [{"line": 12, "end": 12, "text": "assert visible", "compound": False}]
    }


def test_calls_and_non_assertion_lookalikes():
    source = dedent('''\
        class Tests:
            def test_calls(self):
                pytest.raises(ValueError)
                cm = self.assertRaisesRegex(ValueError, "bad")
                fake.raises(ValueError, bad)
                self.assertSomethingCustom()
                helper.assertEqual(a, b)
                with self.assertWarnsRegex(Warning, "old"):
                    noisy()
                self.assertRaisesRegex(ValueError, "bad", bad)
                result = pytest.raises(ValueError, bad)
                pytest.warns(Warning, noisy)
    ''')
    assert [s["text"] for s in index_python(source)["Tests.test_calls"]] == [
        'self.assertWarnsRegex(Warning, "old")',
        'self.assertRaisesRegex(ValueError, "bad", bad)',
        "pytest.raises(ValueError, bad)",
        "pytest.warns(Warning, noisy)",
    ]


def test_non_ascii_columns_multiline_span_and_literal_spaces():
    source = (
        'def test_spaces():\r\n'
        '    值 = 1; assert 值 == "一  二"  # omitted\r\n'
        '    assert (\r\n'
        '        值 == 3\r\n'
        '    ), "消息"\r\n'
    )
    assert index_python(source)["test_spaces"] == [
        {"line": 2, "end": 2, "text": 'assert 值 == "一  二"', "compound": False},
        {"line": 3, "end": 5, "text": 'assert ( 值 == 3 ), "消息"', "compound": False},
    ]


def test_assertions_sharing_a_line_remain_distinct_but_ambiguous():
    sites = index_python(
        "def test_overlap():\n"
        "    assert (\n"
        "        a\n"
        "    ); assert b; assert c\n"
        "    with pytest.raises(TypeError): assert d\n"
        "    assert e\n"
    )["test_overlap"]
    assert [s["text"] for s in sites] == [
        "assert ( a )", "assert b", "assert c", "pytest.raises(TypeError)", "assert d", "assert e"
    ]
    assert [s["compound"] for s in sites] == [True, True, True, True, True, False]


@pytest.mark.parametrize("body", [
    "assert a and b", "assert a or b", "assert (a, b) == result",
    "assert 0 < value < 3", "self.assertEqual((a, b), actual)",
    "self.assertTrue(a == b and c != d)", "assert all(items)",
    "assert (a == b) == (c == d)",
])
def test_combined_assertion_is_flagged(body):
    item, = index_python("def test_many(self):\n    " + body)["test_many"]
    assert item["compound"] is True


def test_duplicate_and_rebound_names_are_not_indexed():
    source = dedent('''\
        def test_ok(): assert True
        def test_repeat(): assert False
        async def test_repeat(): assert True
        class TestDuplicate:
            def test_one(self): assert True
        class TestDuplicate:
            def test_two(self): assert False
        def test_conditional(): assert True
        if cond:
            def test_conditional(): assert False
        def test_rebound(): assert True
        test_rebound = other
        class TestSeparate:
            def test_ok(self): assert False
    ''')
    assert list(index_python(source)) == ["test_ok", "TestSeparate.test_ok"]


def test_preview_is_bounded_and_long_sites_are_ambiguous():
    line = 'assert value == "' + '甲' * 250 + '"'
    item, = index_python("def test_long():\n    " + line)["test_long"]
    assert item["text"] == line[:180]
    assert item["compound"] is True


@pytest.mark.parametrize("source", [
    "def test_ok(): assert True\ndef test_bad(",
    "def test_bad():\n    assert \0",
    "def test_bad():\n    assert '\ud800'",
    "def test_long(): assert True\n#" + "a" * (512 * 1024),
    "def test_long(): assert True\n#" + "甲" * 180000,
    "def test_many():\n" + "    assert ok\n" * 2049,
    "def test_large():\n" + "    a = 1\n" * 13000,
], ids=["syntax", "nul", "surrogate", "characters", "bytes", "sites", "nodes"])
def test_unusable_or_over_budget_source_gives_no_partial_result(source):
    assert index_python(source) == {}
