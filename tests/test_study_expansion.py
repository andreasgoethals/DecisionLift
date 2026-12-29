from decimal import Decimal

import pytest

from study.expansion import STEPS, RequestBudget, feature_queue, next_step, queue


def test_ordered_evaluation_after_parallel_features():
    first, second, *_ = queue().items()
    name, pin = first
    assert len(queue()) == 17
    assert queue()['elephant_1'] == '2e80345f1e41b2c1eaff8ae2538c0ac657210c44'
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
        next_step({name: entry, second[0]: dict(entry, revision=second[1], completed=steps[:3])})
    with pytest.raises(ValueError, match="prefix"):
        next_step({name: dict(entry, completed=["features"])})
    with pytest.raises(ValueError, match="revision"):
        next_step({name: dict(entry, revision="latest")})
    assert next_step({n: dict(revision=p, completed=steps) for n, p in queue().items()}) is None


def test_parallel_features_use_only_reviewed_pins_and_preserve_the_first_pending_step():
    first, *others = list(queue().items())[:5]
    progress = {name: dict(revision=pin, completed=["qualification"]) for name, pin in reversed(others)}
    assert next_step(progress) == (*first, "qualification")
    assert feature_queue(progress) == others
    progress[first[0]] = dict(revision=first[1], completed=list(STEPS[:2]))
    assert next_step(progress) == (*first, "A0")
    assert feature_queue(progress) == others
    progress[others[0][0]]["completed"].append("features")
    assert next_step(progress) == (*first, "A0")
    assert feature_queue(progress) == others[1:]
    progress[others[-1][0]]["revision"] = "changed"
    with pytest.raises(ValueError, match="revision"):
        feature_queue(progress)


def test_credit_estimate_is_for_one_model_and_rounds_up():
    budget = RequestBudget()
    assert budget.allowance == 2_100_000_000
    assert budget.dollars("0.042") == Decimal("88.20")
    assert RequestBudget(100_000_000).allowance == 200_000_000
    assert RequestBudget(1).dollars("0.000001") == Decimal("0.01")
    for value in ["-0.1", "nan", "inf"]:
        with pytest.raises(ValueError):
            budget.dollars(value)


def test_capacity_uses_full_request_count_and_includes_robustness_checks():
    plan = RequestBudget()
    assert plan.requests == 1_698_127 + 72_876 + 12_000
    assert plan.minimum_rates(24) == (1239, 1_458_334)
    assert [plan.daily_quotas(n) for n in (10_000, 100_000, 150_000, 2_000_000)] == [179, 18, 12, 1]
    assert RequestBudget(requests=120).minimum_rates(2)[0] == 1
    assert RequestBudget(requests=120).daily_quotas(60) == 2
    for invalid in [True, -1, 0, 0.2]:
        with pytest.raises(ValueError):
            plan.daily_quotas(invalid)
        with pytest.raises(ValueError):
            plan.minimum_rates(invalid)


def test_capacity_command_is_offline_and_does_not_read_progress(monkeypatch, capsys):
    from study.expansion import main

    monkeypatch.setattr("sys.argv", ["expansion", "--usd-per-million", "0.10",
                                    "--target-hours", "24", "--requests-per-day", "10000"])
    main()
    out = capsys.readouterr().out
    for value in ("USD 210.00", "1,239 requests/min", "1,458,334 input tokens/min", "requests/day = 179"):
        assert value in out
    monkeypatch.setattr("sys.argv", ["expansion", "--target-hours", "0"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not capsys.readouterr().out


def test_deferral_needs_a_pin_reason_and_no_work_in_progress():
    first, second, *_ = queue().items()
    name, pin = first
    entry = dict(revision=pin, completed=[], deferred_reason="Context limit exceeded")
    assert next_step({name: entry}) == (*second, "qualification")
    for bad in [dict(deferred_reason=" "), dict(completed=list(STEPS[:1])), dict(revision="latest")]:
        with pytest.raises(ValueError):
            next_step({name: entry | bad})
