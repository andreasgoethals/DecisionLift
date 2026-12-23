"""Cross-check request accounting and exact held-out scores independently."""
import itertools

import numpy as np
import pytest
from sklearn.metrics import r2_score, roc_auc_score

from decisionlift.evaluations.common.acquisition_replay import RequestPlan
from decisionlift.evaluations.common.acquisition_scoring import FoldScorer
from decisionlift.evaluations.common.metrics import observed_log_losses


def test_training_only_cache_and_repeated_input_prices():
    rows = [["x", "", -1], ["a", "z", "a"], ["a"], ["b", "y"], "c", []]
    plan = RequestPlan.from_rows(rows, [["x", "x", "y"], ["z", ""], [None]])
    assert (plan.training_requests, plan.n_requests) == (3, 3)
    assert plan.free_rows.tolist() == [True, False, False, False, False, True]
    replay = plan.rank([9, 2, 2, 3, -2, 0], percentages=(0, 25, 34, 67, 100))
    assert replay.at.tolist() == [0, 1, 1, 2, 3, 0]
    assert replay.spent.tolist() == [0, 0, 1, 2, 3]
    assert np.array_equal(replay.masks[0], plan.free_rows)
    assert replay.masks[-1].all()
    # A previous replay must never warm another policy or the next fold.
    assert plan.rank([0, 0, 0, 0, 1, 0]).at[4] == 1
    assert RequestPlan.from_rows(rows).n_requests == 6


def test_bundles_are_indivisible_and_group_all_unlocked_benefits():
    plan = RequestPlan.from_rows([("a", "b"), "a", "c"])
    # Buying ab earns 4+1, so it wins against c despite costing two calls.
    result = plan.rank([4, 1, 2.2], percentages=(0, 34, 67, 100))
    assert result.limits.tolist() == [0, 1, 2, 3]
    assert result.spent.tolist() == [0, 0, 2, 3]
    assert result.at.tolist() == [2, 2, 3]
    # Once a arrives, b jointly completes two different rows.
    plan = RequestPlan.from_rows(["a", ("a", "b"), "b", "c"])
    assert plan.rank([100, 5, 4, 7]).at.tolist() == [1, 2, 2, 3]


def _brute_rank(rows, weights):
    """Slow full recomputation of completed groups after every purchase."""
    bought, at = set(), np.zeros(len(rows), dtype=int)
    while True:
        unpaid = [set(row) - bought for row in rows]
        choices = {frozenset(keys) for keys in unpaid if keys}
        if not choices:
            return at

        def value(keys, outstanding=unpaid):
            return sum(v for v, need in zip(weights, outstanding) if need and need <= keys) / len(keys)

        bought |= max(choices, key=value)
        for i, row in enumerate(rows):
            if at[i] == 0 and set(row) <= bought:
                at[i] = len(bought)


def test_greedy_matches_exhaustive_marginal_rewards_for_overlapping_bundles():
    rng = np.random.default_rng(42)
    for _ in range(60):
        rows = [rng.integers(0, 14, size=rng.integers(1, 5)).tolist() for _ in range(35)]
        scores = rng.normal(size=len(rows))
        replay = RequestPlan.from_rows(rows).rank(scores)
        assert np.array_equal(replay.at, _brute_rank(rows, scores))
        assert np.all(replay.spent <= replay.limits)
        assert np.all(replay.masks[:-1] <= replay.masks[1:])


def test_uniform_random_permutations_are_seeded_and_activate_overlap_at_first_completion():
    plan = RequestPlan.from_rows([[1, 2], [2, 3], [1, 3], [5], [1, 3], [1]])
    samples = list(plan.random(seed=249))
    assert len(samples) == 100
    assert len({tuple(r.at) for r in samples}) > 1
    for actual, repeated in zip(samples, plan.random(seed=249)):
        np.testing.assert_array_equal(actual.at, repeated.at)
        assert actual.at[4] == actual.at[2]
        assert actual.at[5] <= min(actual.at[0], actual.at[2])
        assert actual.spent[-1] == 4
        assert np.all(actual.spent <= actual.limits)
        assert np.all(actual.masks[:-1] <= actual.masks[1:])
        assert np.all(actual.at <= 4)


def test_integer_matrix_training_cache_and_all_free_cases():
    rows = np.array([[0, -1, 0], [-1, -1, -1], [1, 2, 1]], dtype=np.int64)
    plan = RequestPlan.from_rows(rows, np.array([0, 1, 2, 2], dtype=np.int64))
    assert plan.training_requests == 3 and plan.n_requests == 0
    for replay in (plan.rank(np.ones(3)), next(plan.random())):
        assert not replay.at.any() and not replay.spent.any()
        assert replay.masks.all()


def test_shared_field_has_only_one_additional_charge():
    n = 20_001
    plan = RequestPlan.from_rows(np.column_stack((np.zeros(n, dtype=int), np.arange(1, n + 1))))
    result = plan.rank(np.arange(n, dtype=float))
    assert plan.n_requests == n + 1
    np.testing.assert_array_equal(result.at, np.arange(n + 1, 1, -1))


def test_invalid_request_policy_inputs_fail_closed():
    plan = RequestPlan.from_rows([0, 1])
    for values in ([1], [1, np.nan], [1, np.inf], [[1], [2]]):
        with pytest.raises(ValueError):
            plan.rank(values)
    for bad in ([100, 0], [-1, 0], [0, 101], [0.1, 1], [0, 0], []):
        with pytest.raises(ValueError):
            plan.rank([0, 1], percentages=bad)
    for bad in ([[-2]], [[np.nan]], [[True]], []):
        with pytest.raises(ValueError):
            RequestPlan.from_rows(bad)
    with pytest.raises(ValueError):
        next(plan.random(draws=0))


def test_parallel_multiclass_rank_pairs_preserve_serial_scores_and_masks():
    from concurrent.futures import ThreadPoolExecutor

    y = np.arange(2037) % 8
    rng = np.random.default_rng(42)
    p = rng.integers(1, 5, (2, len(y), 8)).astype(float)
    a, b = p / p.sum(axis=2, keepdims=True)
    masks = rng.random((20, 7, len(y))) < 0.5
    original = masks.copy()
    scorer = FoldScorer(y, a, b)
    reference = scorer.score(masks)
    with ThreadPoolExecutor(max_workers=2) as pool:
        scores = scorer.score(masks[:, 1:-1], pool=pool)
    for left, right in zip(reference, scores):
        np.testing.assert_array_equal(left[:, 1:-1], right)
    np.testing.assert_array_equal(masks, original)


@pytest.mark.parametrize(("k", "positive"), [(2, 0), (2, 1), (3, 1)])
def test_mixed_fold_auc_matches_sklearn_exhaustive_ties_and_probability_zeros(k, positive):
    y = np.arange(6) % k
    rng = np.random.default_rng(46)
    p = rng.integers(0, 3, (2, len(y), k)).astype(float)
    p[:, :, 0] += 1
    a, b = p / p.sum(axis=2, keepdims=True)
    scorer = FoldScorer(y, a, b, positive_index=positive)
    masks = np.array(list(itertools.product([False, True], repeat=len(y))))
    auc, loss = scorer.score(masks.reshape(8, 8, -1))
    for mask, actual, error in zip(masks, auc.ravel(), loss.ravel()):
        mixed = np.where(mask[:, None], b, a)
        if k == 2:
            expected = roc_auc_score(y == positive, mixed[:, positive])
        else:
            expected = roc_auc_score(y, mixed, multi_class="ovr", average="macro")
        assert actual == pytest.approx(expected, abs=1e-14)
        assert error == pytest.approx(observed_log_losses(mixed, y).mean())
    np.testing.assert_allclose(scorer.row_gain, observed_log_losses(a, y) - observed_log_losses(b, y))
    assert scorer.uncertainty.shape == y.shape


def test_mixed_fold_regression_scaled_loss_and_r2_use_different_variances():
    y = np.array([0.0, -7, 9.0, 1.0])
    a, b = np.array([2, -3, 6, 9]), np.array([-1, 0, 7, 1])
    scorer = FoldScorer(y, a, b, variance=7)
    for mask in itertools.product([False, True], repeat=len(y)):
        r2, loss = scorer.score(mask)
        mixed = np.where(mask, b, a)
        assert r2 == pytest.approx(r2_score(y, mixed))
        assert loss == pytest.approx(np.mean((y - mixed) ** 2) / 7)
    np.testing.assert_allclose(scorer.row_gain, ((y - a) ** 2 - (y - b) ** 2) / 7)
    assert scorer.uncertainty is None


def test_common_budget_endpoints_preserve_full_batch_multiclass_rounding():
    from concurrent.futures import ThreadPoolExecutor

    # More than one internal batch and a final partial draw. Include cache hits.
    rng = np.random.default_rng(42)
    y = np.arange(6001) % 30
    probs = rng.uniform(size=(2, len(y), 30))
    a, b = probs / probs.sum(axis=2, keepdims=True)
    masks = rng.random((29, 7, len(y))) < 0.5
    masks[:, 0] = masks[0, 0]
    masks[:, -1] = True
    scorer = FoldScorer(y, a, b)
    expected = scorer.score(masks.reshape(-1, len(y)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = scorer.score(masks, pool=pool)
    for left, right in zip(expected, actual):
        np.testing.assert_array_equal(left, right.ravel())


def test_constant_targets_have_undefined_headlines_and_valid_losses():
    regression = FoldScorer([0.1] * 7, [0] * 7, [1] * 7, variance=0.1)
    binary = FoldScorer([0] * 7, [[0.5, 0.5]] * 7, [[1.0, 0.0]] * 7)
    for scorer in (regression, binary):
        primary, loss = scorer.score([True] + [False] * 6)
        assert np.isnan(primary) and np.isfinite(loss)


def test_invalid_fold_inputs_are_rejected():
    with pytest.raises(ValueError):
        FoldScorer([0, 1], [0, 1], [0, 1], variance=0)
    with pytest.raises(ValueError):
        FoldScorer([0, 1], [0, 1], [0])
    with pytest.raises(ValueError):
        FoldScorer([0, 2], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2)
    with pytest.raises(ValueError):
        FoldScorer([0, 1], [[0.5, 0.5]] * 2, [[0.5, 0.5]] * 2, positive_index=True)
    with pytest.raises(ValueError):
        FoldScorer([0, 1], [[0.6, 0.5]] * 2, [[0.5, 0.5]] * 2)
    scorer = FoldScorer([0, 1], [0, 1], [1, 0], variance=1)
    with pytest.raises(ValueError):
        scorer.score([0, 1])
    with pytest.raises(ValueError):
        scorer.score([True])
