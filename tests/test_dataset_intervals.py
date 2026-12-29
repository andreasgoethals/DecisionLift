"""Synthetic checks of the per-dataset A1/A3 interval rules (no stores, no output files)."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from decisionlift.evaluations.A import dataset_intervals as di
from decisionlift.results.metrics import bootstrap_interval


def _expanded(values, counts):
    return np.repeat(np.asarray(values), counts)


def test_first_edition_joint_and_first_field_share_the_seed_stream():
    def draws(field):
        return next(di.count_draws(37, resamples=8, seed=di.field_seed(0, field)))

    np.testing.assert_array_equal(draws(None), draws(0))
    assert not np.array_equal(draws(0), draws(1))


def test_count_draws_are_the_indices_of_bootstrap_interval():
    values = np.random.default_rng(3).normal(size=37)
    draws = np.concatenate([c @ values / len(values) for c in di.count_draws(37, resamples=103, seed=0, chunk=10)])
    low, high, undefined = di.interval(draws)
    expected = bootstrap_interval(values, resamples=103, seed=0)
    assert undefined == 0
    assert low == pytest.approx(expected[0], abs=1e-12) and high == pytest.approx(expected[1], abs=1e-12)


def test_counts_sum_to_units_and_chunking_does_not_change_draws():
    one = np.concatenate(list(di.count_draws(50, resamples=30, seed=5, chunk=30)))
    many = np.concatenate(list(di.count_draws(50, resamples=30, seed=5, chunk=7)))
    assert (one.sum(axis=1) == 50).all() and np.array_equal(one, many)


def test_weighted_statistics_equal_the_expanded_resample():
    rng = np.random.default_rng(1)
    x = np.round(rng.normal(size=60), 1)  # ties
    y = x + np.round(rng.normal(size=60), 1)
    positive = rng.random(60) < 0.4
    counts = next(di.count_draws(60, resamples=1, seed=2))[0]
    rx, ry = di.Ranker(x), di.Ranker(y)
    np.testing.assert_allclose(rx.ranks(np.ones(60)), rankdata(x))
    ex, ey = _expanded(x, counts), _expanded(y, counts)
    assert di.weighted_spearman(rx, ry, counts) == pytest.approx(spearmanr(ex, ey).statistic, abs=1e-12)
    assert di.weighted_auc(rx, positive, counts) == pytest.approx(
        roc_auc_score(_expanded(positive, counts), ex), abs=1e-12)
    for q in (0.0, 0.25, 0.5, 0.9, 1.0):
        assert di.weighted_quantile(rx, counts, q) == pytest.approx(np.quantile(ex, q), abs=1e-12)


def test_constant_resample_is_undefined_and_left_out():
    low, high, undefined = di.interval([np.nan, 0.1, 0.2, 0.3, np.inf])
    assert undefined == 2 and low < high
    assert np.isnan(di.weighted_spearman(di.Ranker([1.0, 1.0, 1.0]), di.Ranker([1.0, 2.0, 3.0]), np.ones(3)))


def test_geometry_intervals_exclude_undefined_original_fields():
    for distances in ([0.2], [0.2] * 6):
        right = {"m": np.asarray(distances)}
        left = {"e": np.arange(len(distances), dtype=float)}
        draws = di.a3_field_draws(left, right, 1, resamples=8, seed=3)
        assert np.isnan(draws["m", "e", "neighbour_overlap"]).all()
        assert np.isnan(draws["m", "e", "spearman"]).all()


def test_geometry_draws_use_distinct_text_pairs_only():
    rng = np.random.default_rng(4)
    n = 12
    encoder = {"enc": pdist(rng.normal(size=(n, 3)), "cosine")}
    decision = {"model": pdist(rng.dirichlet(np.ones(3), n), "cityblock") / 2}
    draws = di.a3_field_draws(encoder, decision, 3, resamples=5, seed=0)
    counts = next(di.count_draws(n, resamples=5, seed=0))[0]
    # Expanded resample: every pair of draws of DIFFERENT texts, with multiplicity.
    picked = np.repeat(np.arange(n), counts)
    i, j = np.triu_indices(len(picked), k=1)
    keep = picked[i] != picked[j]
    a, b = np.triu_indices(n, k=1)
    position = {(p, q): t for t, (p, q) in enumerate(zip(a, b))}
    pairs = [position[min(p, q), max(p, q)] for p, q in zip(picked[i][keep], picked[j][keep])]
    expected = spearmanr(encoder["enc"][pairs], decision["model"][pairs]).statistic
    assert draws["model", "enc", "spearman"][0] == pytest.approx(expected, abs=1e-12)
    assert len(draws["model", "enc", "neighbour_overlap"]) == 5
    assert np.isfinite(draws["model", "enc", "neighbour_overlap"]).all()


def test_full_sample_weights_reproduce_the_point_estimates():
    from decisionlift.evaluations.A.geometry_study import relation

    rng = np.random.default_rng(6)
    n = 15
    left = pdist(rng.normal(size=(n, 4)), "cosine")
    right = pdist(rng.dirichlet(np.ones(4), n), "cityblock") / 2
    point = relation(left, right, 42)
    assert di.weighted_spearman(di.Ranker(left), di.Ranker(right), np.ones(len(left))) == pytest.approx(
        point["spearman"], abs=1e-12)
    terms = di._neighbour_terms(left, right, point["neighbour_k"])
    assert terms.mean() == pytest.approx(point["neighbour_overlap"], abs=1e-12)


def test_entry_mirrors_the_score_record_ci_format():
    row = di.entry(0.5, 0.4, 0.6, unit="distinct_request", units=10, undefined=0, resamples=2000, seed=0)
    assert row["method"] == "percentile_bootstrap" and row["level"] == 0.95
    assert (row["lower"], row["upper"], row["resamples"], row["seed"]) == (0.4, 0.6, 2000, 0)
    missing = di.entry(0.5, np.nan, np.nan, unit="scored_row", units=1, undefined=2000, resamples=2000, seed=0)
    assert missing["lower"] is None and missing["upper"] is None
