"""Read-only checks over the integer subset, independent of the model."""

import pytest

from prax.investigation.probe import probe


@pytest.mark.parametrize("threshold", [100, 120])
def test_rule_boundary_can_be_observed_without_an_existing_case(threshold):
    source = f'''"""Local pricing."""
LIMIT: int = {threshold}
OFF = 20

def checkout(amount: int) -> int:
    """Return the final price."""
    discount: int = 0
    if amount >= LIMIT:
        discount = OFF
    return amount - discount
'''
    assert [probe(source, "checkout", n) for n in range(threshold - 1, threshold + 2)] == [
        threshold - 1, threshold - 20, threshold - 19,
    ]
    buggy = source.replace(">=", ">")
    assert probe(buggy, "checkout", threshold) == threshold


def test_branch_scopes_and_short_circuiting():
    source = """def cost(n, /):
    if n < 0:
        return -1
    elif n == 0:
        return 0
    if n % 2 != 0:
        charge = 12 // n
    else:
        charge = n * 3
    return charge + 1 if n <= 8 else +charge
"""
    assert [probe(source, "cost", n) for n in (-3, 0, 3, 8, 10)] == [-1, 0, 5, 25, 30]
    assert probe("def f(n): return 7 if n == 0 else 5 // n", "f", 0) == 7


def test_unsupported_behavior_in_unselected_branch_is_rejected(tmp_path):
    marker = tmp_path / "mutated"
    write = f"open({str(marker)!r}, 'w')"
    for source in [
        f"{write}\ndef f(n): return n",
        f"def f(n): return {write}",
        f"def f(n): return n if n > 0 else {write}",
        f"def f(n):\n    if n < 0:\n        {write}\n    return n",
    ]:
        with pytest.raises(ValueError):
            probe(source, "f", 1)
        assert not marker.exists()


@pytest.mark.parametrize("source", [
    "", "not valid python", "def f(n): return", "def g(n): return n",
    "@wrap\ndef f(n): return n", "import os\ndef f(n): return n",
    "def f(n=2): return n", "def f(n: bool): return n", "def f(n) -> str: return n",
    "def f(*args): return 1", "def f(n, m): return n",
    "def f(n): return n\ndef f(n): return 1", "def f(f): return f",
    "LIMIT = 2\ndef f(LIMIT): return LIMIT",
    "LIMIT = 2\ndef f(n):\n    LIMIT = 4\n    return n",
    "def f(n):\n    if n > 0: total = n\n    return total",
    "def f(n):\n    if n > 0: return n",
    "def f(n):\n    return n\n    print('done')",
    "def f(n): return n if n > 0 else unknown",
    "def f(n): return n.__class__", "def f(n): return n == 2",
    "def f(n): return True", "def f(n): return 0.5", "def f(n): return 'hello'",
    "def f(n): return n ** 99999999", "def f(n): return 1 << 32",
    "def f(n): return n // 0", "def f(n): return n % 0",
    "def f(n): return 1000000001", "def f(n): return n * 1000000000 - 1000000000",
    pytest.param("def f(n): return " + "-" * 40 + "n", id="depth"),
    pytest.param("def f(n): return 1\n#" + "a" * 8192, id="bytes"),
    pytest.param("def f(n):\n" + "    total = n\n" * 60 + "    return total", id="nodes"),
])
def test_rejects_unsupported_sources(source):
    with pytest.raises(ValueError):
        probe(source, "f", 2)


@pytest.mark.parametrize("value", [-1_000_000_001, 1_000_000_001, 1.5, True, "20", None])
def test_rejects_noninteger_or_out_of_range_inputs(value):
    with pytest.raises(ValueError):
        probe("def f(n): return n", "f", value)
