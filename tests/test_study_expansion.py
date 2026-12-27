from decimal import Decimal

import pytest

from study.expansion import STEPS, RequestBudget, next_step, queue


def test_one_complete_release_before_the_next():
    first, second, *_ = queue().items()
    name, pin = first
    assert len(queue()) == 16
    assert "torchcast_31b" not in queue()
    assert list(queue())[:5] == ["starlord_27b", "strands_decider_31b", "karpo_31b",
                                 "knowline_gen2", "bison_1"]
    assert next_step({}) == (*first, "qualification")
    steps = list(STEPS)
    entry = {"revision": pin, "completed": steps[:2]}
    assert next_step({name: entry}) == (*first, "A0")
    assert next_step({name: dict(entry, completed=steps[:3])}) == (*first, "A1")
    assert next_step({name: dict(entry, completed=steps)}) == (*second, "qualification")
    with pytest.raises(ValueError, match="order"):
        next_step({name: entry, second[0]: dict(entry, revision=second[1])})
    with pytest.raises(ValueError, match="prefix"):
        next_step({name: dict(entry, completed=["features"])})
    with pytest.raises(ValueError, match="revision"):
        next_step({name: dict(entry, revision="latest")})
    assert next_step({n: dict(revision=p, completed=steps) for n, p in queue().items()}) is None


def test_credit_estimate_is_for_one_model_and_rounds_up():
    budget = RequestBudget()
    assert budget.allowance == 2_100_000_000
    assert budget.dollars("0.042") == Decimal("88.20")
    assert RequestBudget(100_000_000).allowance == 200_000_000
    assert RequestBudget(1).dollars("0.000001") == Decimal("0.01")
    for value in ["-0.1", "nan", "inf"]:
        with pytest.raises(ValueError):
            budget.dollars(value)

def test_deferral_needs_a_pin_reason_and_no_work_in_progress():
    first, second, *_ = queue().items()
    name, pin = first
    entry = dict(revision=pin, completed=[], deferred_reason="Context limit exceeded")
    assert next_step({name: entry}) == (*second, "qualification")
    for bad in [dict(deferred_reason=" "), dict(completed=list(STEPS[:1])), dict(revision="latest")]:
        with pytest.raises(ValueError):
            next_step({name: entry | bad})
