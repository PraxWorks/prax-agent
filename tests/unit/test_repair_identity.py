"""Regression checks for duplicate case IDs in the offline repair policy."""

import pytest

from prax.core.repair_policy import RepairPolicy


def rows(*states, name="shared"):
    return [(name, state) for state in states]


@pytest.mark.parametrize("red", ["failure", "error"])
def test_persistent_mixed_id_never_earns_extra_attempts(red):
    policy = RepairPolicy()
    policy.decide(1, "v1", rows("pass", red))
    again = policy.decide(2, "v2", rows(red, "pass"))
    assert (again.action, again.resolved, again.unresolved) == ("replan", 0, 1)
    last = policy.decide(3, "v3", rows("pass", red, "pass"))
    assert (last.action, last.resolved, last.allowance) == ("stop", 0, 3)


@pytest.mark.parametrize("remaining", [
    ("pass",), ("failure",), ("pass", "skipped"), ("skipped", "error"),
])
def test_disappeared_copy_requires_review_even_with_other_passes(remaining):
    policy = RepairPolicy(initial=2)
    policy.decide(1, "v1", rows("failure", "pass"))
    result = policy.decide(2, "v2", rows(*remaining) + rows("pass", name="other"))
    assert (result.action, result.resolved, result.allowance) == ("review", 0, 2)


def test_all_copies_pass_but_only_previous_failure_is_credited():
    policy = RepairPolicy()
    policy.decide(1, "v1", rows("pass", "error", "pass"))
    result = policy.decide(2, "v2", rows("pass", "pass", "pass"))
    assert (result.action, result.resolved, result.unresolved) == ("finish", 1, 0)


def test_only_net_reduction_in_failures_earns_credit():
    policy = RepairPolicy(initial=2)
    policy.decide(1, "v1", rows("failure", "pass", "error"))
    result = policy.decide(2, "v2", rows("pass", "failure", "pass"))
    assert (result.action, result.resolved, result.unresolved, result.allowance) == ("repair", 1, 1, 3)


def test_residual_failure_is_not_a_recurrence():
    policy = RepairPolicy()
    other = rows("failure", name="other")
    policy.decide(1, "v1", rows("failure", "failure") + other)
    policy.decide(2, "v2", rows("pass", "failure") + other)
    result = policy.decide(3, "v3", rows("pass", "failure") + rows("pass", name="other"))
    assert (result.action, result.resolved, result.allowance) == ("repair", 1, 4)


def test_return_of_a_second_failure_is_a_recurrence():
    policy = RepairPolicy()
    other_red = rows("failure", "failure", name="other")
    policy.decide(1, "v1", rows("failure", "failure") + other_red)
    policy.decide(2, "v2", rows("pass", "failure") + other_red)
    result = policy.decide(3, "v3", rows("error", "failure") + rows("pass", "pass", name="other"))
    assert (result.action, result.discovered, result.allowance) == ("stop", 0, 3)


def test_required_count_grows_and_survives_an_intervening_green_round():
    policy = RepairPolicy()
    policy.decide(1, "v1", rows("failure"))
    policy.decide(2, "v2", rows("pass", "pass") + rows("failure", name="other"))
    result = policy.decide(3, "v3", rows("pass") + rows("pass", name="other"))
    assert result.action == "review"


def test_never_failing_cases_are_not_locked_into_subsequent_review():
    policy = RepairPolicy()
    policy.decide(1, "v1", rows("pass", "failure") + rows("pass", "pass", name="other"))
    result = policy.decide(2, "v2", rows("pass", "pass"))
    assert (result.action, result.resolved) == ("finish", 1)
