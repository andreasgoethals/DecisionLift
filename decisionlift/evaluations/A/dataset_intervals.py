"""Per-dataset percentile-bootstrap intervals for the A1 output metrics and the A3 geometry.

The same bootstrap as the A2 meaning swap (`meaning_swap.bounded_summary`,
`results.metrics.bootstrap_interval`): 2,000 draws, seed 0, 95% percentile interval, units
resampled with replacement WITHIN one dataset. The point estimates are the published export
values; every one is first recomputed from the sealed stores with the export's own code and
must equal the published value exactly, otherwise nothing is written.

Resampling units follow how each metric is defined:

* A1 label-free output metrics (top probability, normalised entropy, leave-one-out consensus
  agreement, answer preference) average DISTINCT inputs (`weighting = unique_inputs`), so the
  unit is a distinct request. Joint requests use `default_rng(seed)`, exactly the indices of
  `bootstrap_interval`. Each field uses `default_rng([seed, field])` and fields receive
  equal weight. In the first edition, seed zero gives the joint view and field zero the
  same random stream. The entropy shift therefore combines dependent draws. Equal
  sample sizes give equal indices, even when those indices denote different requests.
* A1 stand-alone quality and calibration score every source row with a joint request, so the
  unit is a scored source row; ROC-AUC, Spearman rho, ECE and log loss are recomputed on each
  resample (all decision models share the draws of a dataset, so intervals are paired).
* A3 resamples texts within each sampled field (never pairs: shared endpoints make pairs
  dependent). Spearman's rho is recomputed over all pairs of DISTINCT resampled texts (a text
  drawn twice adds no pair with itself, as the sample holds distinct texts only); the
  neighbourhood agreement is the mean of the per-text overlaps of the full sample over the
  resampled texts (neighbour sets fixed by the full sample). The draws use the position
  among fields with at least two sampled texts. These fields receive equal weight.

Each resample is evaluated as a weighted statistic of the original units (weights = draw
counts), which equals the statistic of the expanded resample exactly (tied values keep their
mid-ranks) without materialising it.
"""

from __future__ import annotations

import json
from collections import defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

#: Same draws and seed as the A2 meaning-swap intervals (`score_exports.INTERVAL`).
RESAMPLES = 2000
SEED = 0
LEVEL = 0.95
#: Bump when a resampling rule changes; part of every per-dataset output identity.
VERSION = 1
CHUNK = 25


# ----------------------------------------------------------------------------- primitives


def count_draws(n: int, *, resamples: int, seed, chunk: int = CHUNK):
    """Yield `(draws, n)` count matrices of a with-replacement bootstrap of `n` units.

    The indices are those of `results.metrics.bootstrap_interval` with the same seed (the
    generator is consumed in the same order), so a mean over these counts is that bootstrap.
    """
    rng = np.random.default_rng(seed)
    done = 0
    while done < resamples:
        size = min(chunk, resamples - done)
        indices = rng.integers(0, n, (size, n))
        offsets = (indices + (np.arange(size) * n)[:, None]).ravel()
        done += size
        yield np.bincount(offsets, minlength=size * n).reshape(size, n)


def field_seed(seed: int, field: int | None):
    """Use the base seed for the joint view, or pair it with the analysis field index.

    A3 numbers only the fields with enough sampled rows for measurement.
    """
    return seed if field is None else [seed, field]


def interval(draws, *, level: float = LEVEL):
    """Percentile interval as `bootstrap_interval`; draws where the statistic is undefined
    (e.g. a constant resample) are left out and counted. Returns `(low, high, undefined)`."""
    draws = np.asarray(draws, float)
    finite = draws[np.isfinite(draws)]
    undefined = int(len(draws) - len(finite))
    if len(finite) < 2:
        return np.nan, np.nan, undefined
    tail = .025 if level == .95 else (1 - level) / 2
    low, high = np.quantile(finite, (tail, 1 - tail))
    return float(low), float(high), undefined


class Ranker:
    """Mid-ranks of one fixed vector under any unit weights (ties share their mid-rank)."""

    def __init__(self, values):
        values = np.asarray(values, float)
        self.order = np.argsort(values, kind="stable")
        ordered = values[self.order]
        self.groups = np.concatenate([[0], np.cumsum(ordered[1:] != ordered[:-1])])
        self.n_groups = int(self.groups[-1]) + 1 if len(values) else 0
        self.sorted = ordered

    def ranks(self, weights):
        """Mid-ranks in the expanded sample where unit i appears `weights[i]` times."""
        w = np.asarray(weights, float)[self.order]
        totals = np.bincount(self.groups, weights=w, minlength=self.n_groups)
        before = np.cumsum(totals) - totals
        out = np.empty(len(w))
        out[self.order] = (before + (totals + 1) / 2)[self.groups]
        return out


def weighted_correlation(x, y, w) -> float:
    """Pearson correlation of the expanded sample (NaN when either side is constant)."""
    total = w.sum()
    if total <= 0:
        return np.nan
    x = x - (w @ x) / total
    y = y - (w @ y) / total
    sx, sy = w @ (x * x), w @ (y * y)
    if sx <= 0 or sy <= 0:
        return np.nan
    return float((w @ (x * y)) / np.sqrt(sx * sy))


def weighted_spearman(rx: Ranker, ry: Ranker, w) -> float:
    w = np.asarray(w, float)
    return weighted_correlation(rx.ranks(w), ry.ranks(w), w)


def weighted_auc(ranker: Ranker, positive, w) -> float:
    """Mann-Whitney ROC-AUC of the expanded sample (`positive` is a boolean unit mask)."""
    w = np.asarray(w, float)
    pos, neg = w[positive].sum(), w[~positive].sum()
    if pos <= 0 or neg <= 0:
        return np.nan
    ranks = ranker.ranks(w)
    return float(((w * ranks)[positive].sum() - pos * (pos + 1) / 2) / (pos * neg))


def weighted_quantile(ranker: Ranker, w, q: float) -> float:
    """`np.quantile(expanded, q)` (linear method) of the expanded sample."""
    w = np.asarray(w, float)[ranker.order]
    cumulative = np.cumsum(w)
    total = cumulative[-1]
    h = (total - 1) * q
    lo, hi = np.floor(h), np.ceil(h)
    at = np.searchsorted(cumulative, [lo, hi], side="right")
    a, b = ranker.sorted[at[0]], ranker.sorted[at[1]]
    return float(a + (h - lo) * (b - a))


def entry(value, low, high, *, unit: str, units: int, undefined: int, resamples: int, seed: int):
    """One output row: the `ci` entry of `results.metrics.interval_entry` plus the value."""
    from decisionlift.results.metrics import interval_entry

    ci = interval_entry(low, high, unit=unit, resamples=resamples, seed=seed, level=LEVEL)
    return {"value": None if value is None or not np.isfinite(value) else float(value),
            "lower": ci["lower"] if ci else None, "upper": ci["upper"] if ci else None,
            "level": LEVEL, "method": "percentile_bootstrap", "unit": unit, "resamples": resamples,
            "seed": seed, "units": int(units), "undefined_draws": int(undefined)}


# ----------------------------------------------------------------------------- A1 loading


def _a1_groups(entry_, inventory, options, providers, representation):
    """`(group, context, names, ps, present, hashes, task)` per text group, as A1 aligns them
    (`decision_comparison._compare_dataset` and `analyze_group`, read only)."""
    from decisionlift.evaluations.common.decision_comparison import (
        artifact_matches,
        normalize_group,
        payload_hashes,
    )
    from decisionlift.features.stores.features import load_block
    from decisionlift.features.stores.portable_features import verified_payload_hashes

    dataset_id = entry_["id"]
    blocks, hash_maps = [], []
    for provider in providers:
        matches = artifact_matches(inventory, dataset_id, provider, representation, options)
        if len(matches) != 1:
            raise ValueError(f"A1 intervals need one artifact for {dataset_id}/{provider}/{representation}")
        selected = matches.iloc[0]
        path = Path(selected.feature_store)
        block = load_block(path, artifact_id=selected.artifact_id)
        if block.manifest["identity"]["dataset_id"] != dataset_id:
            raise ValueError("Feature file belongs to a different dataset")
        blocks.append(block)
        hash_maps.append(verified_payload_hashes(path, block.requests.request_key.dropna().unique())
                         if selected.portable else payload_hashes(path, block))
    names = (["all_text"] if representation == "joint"
             else [f"text_{i:03d}" for i in range(len(blocks[0].manifest["text_columns"]))])
    for group in names:
        groups = [normalize_group(block, group, hashes) for block, hashes in zip(blocks, hash_maps)]
        reference = groups[0]
        ps, all_hashes = [], []
        for g in groups:
            if g.signature != reference.signature or g.task != reference.task or g.labels != reference.labels:
                raise ValueError("Cannot compare different data, questions, classes or text policies")
            order = pd.Index(g.row_ids).get_indexer(reference.row_ids)
            if len(g.row_ids) != len(reference.row_ids) or (order < 0).any():
                raise ValueError("Cannot compare different source row sets")
            ps.append(g.probabilities[order])
            all_hashes.append(g.input_hashes[order])
        ps = np.stack(ps)
        present = np.isfinite(ps).all(axis=2)
        if not (present == present[0]).all():
            raise ValueError("Complete feature blocks disagree about which text inputs are missing")
        hashes = np.array([None] * len(reference.row_ids), dtype=object)
        for h, good in zip(all_hashes, present):
            both = good & pd.notna(hashes)
            if (hashes[both] != h[both]).any():
                raise ValueError("Providers received different payloads for the same row")
            hashes[good] = h[good]
        title = (blocks[0].manifest["text_columns"][int(group[5:])] if group != "all_text"
                 else "All available text columns")
        context = {"dataset_id": dataset_id, "dataset": entry_.get("name", dataset_id),
                   "representation": representation, "group": group, "text_column": title,
                   "task": reference.task}
        yield group, context, [g.provider for g in groups], ps, present, hashes, reference.task


def _unique_rows(mask, hashes):
    from decisionlift.evaluations.common.decision_comparison import _weighting_indices

    ((_, idx, _, _),) = list(_weighting_indices(mask, hashes, ["unique_inputs"]))
    return idx


class _Group:
    """Per-unit values of one text group (distinct inputs) for every decision model."""

    def __init__(self, context, names, ps, present, hashes, task, options):
        from decisionlift.evaluations.common.decision_comparison import (
            LEVELS,
            TIED,
            entropy,
            leave_one_out_consensus,
            output_shape,
            top_answers,
        )

        self.context, self.names, self.task = context, names, task
        idx = _unique_rows(present[0], hashes)
        if any(not np.array_equal(_unique_rows(present[i], hashes), idx) for i in range(len(names))):
            raise ValueError("Decision models differ in their distinct inputs")
        self.n = len(idx)
        threshold = options["confident_threshold"]
        consensus, eligible = leave_one_out_consensus(ps, present, task, options["consensus_minimum_other_models"])
        tops = np.stack([top_answers(p) for p in ps])
        self.shape_rows, self.loo_rows, self.distribution_rows = [], [], []
        self.top, self.entropy, self.agree, self.decided, self.scalar, self.spread = [], [], [], [], [], []
        base = {**context, "weighting": "unique_inputs"}
        for i, name in enumerate(names):
            p = ps[i, idx]
            self.shape_rows.append({**base, "provider": name, **output_shape(p, task, threshold)})
            self.top.append(p.max(axis=1))
            self.entropy.append(entropy(p))
            usable = idx[eligible[i, idx]]
            agree, decided = np.zeros(self.n), np.zeros(self.n)
            record = {**base, "provider": name, "top_agreement": np.nan}
            if len(usable):
                own, shared = tops[i, usable], top_answers(consensus[i, usable])
                ok = (own != TIED) & (shared != TIED)
                record["top_agreement"] = float((own[ok] == shared[ok]).mean()) if ok.any() else np.nan
                where = np.flatnonzero(eligible[i, idx])
                decided[where] = ok
                agree[where] = ok & (own == shared)
            self.loo_rows.append(record)
            self.agree.append(agree)
            self.decided.append(decided)
            if task == "binary_classification":
                scalar = p[:, 1]
                q = np.quantile(scalar, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
                self.distribution_rows.append({**base, "provider": name, "variable": "main_scalar", "median": q[3]})
                self.scalar.append(scalar)
            elif task == "regression":
                expected = p @ LEVELS
                self.scalar.append(expected)
                self.spread.append(np.sqrt(np.maximum(p @ LEVELS ** 2 - expected ** 2, 0)))
        self.top, self.entropy = np.stack(self.top), np.stack(self.entropy)
        self.agree, self.decided = np.stack(self.agree), np.stack(self.decided)

    def draws(self, *, resamples, seed, field=None):
        """`{(provider, metric): draws}` for the distinct-input metrics of this group."""
        out = defaultdict(list)
        rankers = [Ranker(s) for s in self.scalar]
        spread = np.stack(self.spread) if self.spread else None
        for counts in count_draws(self.n, resamples=resamples, seed=field_seed(seed, field)):
            c = counts.astype(float)
            top, ent = self.top @ c.T / self.n, self.entropy @ c.T / self.n
            with np.errstate(invalid="ignore", divide="ignore"):
                agree = (self.agree @ c.T) / (self.decided @ c.T)
            level_std = spread @ c.T / self.n if spread is not None else None
            for i, name in enumerate(self.names):
                out[name, "mean_top_probability"].extend(top[i])
                out[name, "mean_normalized_entropy"].extend(ent[i])
                out[name, "consensus_agreement"].extend(agree[i])
                if self.task == "binary_classification":
                    out[name, "binary_p_positive"].extend(weighted_quantile(rankers[i], w, .5) for w in c)
                elif self.task == "regression":
                    out[name, "regression_level"].extend(weighted_quantile(rankers[i], w, .5) for w in c)
                    out[name, "regression_spread"].extend(level_std[i])
        return {k: np.asarray(v) for k, v in out.items()}


def _quality_units(dataset, blocks, task, bins):
    """Per-row arrays behind `zero_shot.dataset_scores` (scored joint rows of every model)."""
    from decisionlift.evaluations.A import zero_shot

    y_all = zero_shot.target_values(dataset)
    n_rows = len(dataset.frame)
    units = {}
    for provider, (block, _) in blocks.items():
        matrix, available = zero_shot.joint_matrix(block, task, n_rows)
        p = zero_shot._normalised(matrix[available])
        y = y_all[available]
        if task == "regression":
            units[provider] = {"n": len(y), "level": p @ zero_shot.LEVELS, "y": y}
            continue
        k = p.shape[1]
        confidence = p.max(axis=1)
        correct = zero_shot.top_label_correct(y, p)
        edges = np.linspace(0, 1, bins + 1)
        which = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
        clipped = np.clip(np.clip(p, 1e-15, 1), np.finfo(float).eps, 1 - np.finfo(float).eps)
        onehot = np.eye(k)[y]
        brier = ((p[:, 1] - (y == 1)) ** 2 if task == "binary_classification"
                 else ((p - onehot) ** 2).sum(axis=1))
        units[provider] = {"n": len(y), "y": y, "p": p, "confidence": confidence, "correct": correct,
                           "bin": which, "log_loss": -np.log(clipped[np.arange(len(y)), y]), "brier": brier,
                           "present": len(np.unique(y)) == k}
    return units


def _quality_draws(units, task, bins, *, resamples, seed):
    from decisionlift.evaluations.A import zero_shot

    out = {}
    for provider, u in units.items():
        n = u["n"]
        result = defaultdict(list)
        if task == "regression":
            rl, ry = Ranker(u["level"]), Ranker(u["y"])
            for counts in count_draws(n, resamples=resamples, seed=seed):
                result[zero_shot.REGRESSION_METRIC].extend(weighted_spearman(rl, ry, w) for w in counts)
        else:
            k = u["p"].shape[1]
            metric = zero_shot.CLASSIFICATION_METRICS[task]
            columns = [1] if task == "binary_classification" else range(k)
            rankers = {j: Ranker(u["p"][:, j]) for j in columns}
            gap = u["correct"] - u["confidence"]
            for counts in count_draws(n, resamples=resamples, seed=seed):
                c = counts.astype(float)
                result["log_loss"].extend(c @ u["log_loss"] / n)
                result["brier"].extend(c @ u["brier"] / n)
                result["overconfidence"].extend(-(c @ gap) / n)
                for w in c:
                    per_bin = np.bincount(u["bin"], weights=w * gap, minlength=bins)
                    result["ece"].append(np.abs(per_bin).sum() / n)
                    if not u["present"]:
                        result[metric].append(np.nan)
                        continue
                    aucs = [weighted_auc(rankers[j], u["y"] == j, w) for j in columns]
                    result[metric].append(float(np.mean(aucs)))
        out[provider] = {m: np.asarray(v) for m, v in result.items()}
    return out


def _decomposition_checks(units, quality, task, tolerance=1e-9):
    """The per-row decomposition reproduces the published value (float-rounding tolerance)."""
    from decisionlift.evaluations.A import zero_shot

    checks = []
    for provider, u in units.items():
        published = quality[quality.provider.eq(provider)].set_index("metric").value
        w = np.ones(u["n"])
        if task == "regression":
            mine = {zero_shot.REGRESSION_METRIC: weighted_spearman(Ranker(u["level"]), Ranker(u["y"]), w)}
        else:
            gap = u["correct"] - u["confidence"]
            columns = [1] if task == "binary_classification" else range(u["p"].shape[1])
            mine = {"log_loss": u["log_loss"].mean(), "brier": u["brier"].mean(),
                    "ece": np.abs(np.bincount(u["bin"], weights=gap)).sum() / u["n"],
                    zero_shot.CLASSIFICATION_METRICS[task]: float(np.mean(
                        [weighted_auc(Ranker(u["p"][:, j]), u["y"] == j, w) for j in columns]))}
        for metric, value in mine.items():
            target = published.get(metric)
            ok = (target is None or pd.isna(target)) and not np.isfinite(value) or (
                target is not None and np.isfinite(value) and abs(value - target) <= tolerance * max(1, abs(target)))
            checks.append({"check": f"decomposition {provider}/{metric}", "equal": bool(ok),
                           "published": None if target is None or pd.isna(target) else float(target),
                           "recomputed": float(value) if np.isfinite(value) else None})
    return checks


def _exact(name, published: pd.DataFrame, rebuilt: pd.DataFrame, keys, value="value"):
    a = published.set_index(keys)[value].sort_index()
    b = rebuilt.set_index(keys)[value].sort_index()
    try:
        pd.testing.assert_series_equal(a.astype(float), b.astype(float), check_exact=True, check_names=False)
        return {"check": name, "equal": True, "values": int(len(a))}
    except AssertionError as error:
        return {"check": name, "equal": False, "detail": str(error)[:1500]}


def a1_published(result, receipt):
    """Long table `(provider, dataset_id, arm, feature_set, metric, value)` of the per-dataset A1
    values held in the score records (`score_exports.convert_a1`, same arms and feature sets)."""
    from decisionlift.evaluations.A import group_a
    from decisionlift.evaluations.A.score_exports import consensus_arm

    shape, loo = result.table("output_shape"), result.table("loo_consensus")
    quality, reliability = result.table("quality"), result.table("reliability")
    return _a1_values(shape, loo, quality, reliability, result.table("distributions"), consensus_arm(receipt), group_a)


def _a1_values(shape, loo, quality, reliability, distributions, consensus, group_a):
    parts = []
    values = group_a.a1_profile_values(shape, loo, quality, reliability)
    per_column = group_a.a1_dataset_values(shape, loo, pd.DataFrame(), mode="per_column")
    for table, mode in ((values, "joint"), (per_column, "per_column")):
        profile = table[table.metric.ne("consensus_agreement")]
        parts.append(profile.assign(arm="profile", feature_set=mode))
        parts.append(table[table.metric.eq("consensus_agreement")].assign(arm=consensus, feature_set=mode))
    parts.append(group_a.mode_shift_by_dataset(shape).assign(
        metric="normalized_entropy_joint_minus_per_column", arm="mode_shift", feature_set=None))
    parts.append(group_a.answer_preference(distributions, shape).assign(arm="answer_preference", feature_set="joint"))
    if not quality.empty:
        descriptive = quality[quality.status.eq("descriptive")]
        calibration = pd.concat([descriptive[descriptive.metric.eq("ece")],
                                 group_a.overconfidence_by_dataset(reliability)], ignore_index=True)
        parts.append(calibration.assign(arm="calibration", feature_set="joint"))
        parts.append(descriptive.assign(arm="quality", feature_set="joint"))
    columns = ["provider", "dataset_id", "arm", "feature_set", "metric", "value"]
    return pd.concat([p[columns] for p in parts if not p.empty], ignore_index=True)


#: Interval unit by A1 arm (the configuration a value belongs to).
A1_UNITS = {"profile": "distinct_request", "consensus": "distinct_request", "mode_shift": "distinct_request",
            "answer_preference": "distinct_request", "calibration": "scored_row", "quality": "scored_row"}


def a1_dataset(entry_, cfg, published, receipt, *, resamples=RESAMPLES, seed=SEED):
    """Intervals and exact point checks of every A1 per-dataset value of one dataset.

    `published` is the dataset's slice of the verified export tables (`result.table(...)`).
    Returns `(rows, checks)`; rows carry the published value and its interval.
    """
    from decisionlift.core.registry import load_dataset
    from decisionlift.evaluations.A import group_a, zero_shot
    from decisionlift.evaluations.A.score_exports import consensus_arm
    from decisionlift.features.stores.portable_features import notebook_inventory

    options = cfg["comparison"]
    dataset_id = entry_["id"]
    providers = sorted(published["output_shape"].provider.unique(), key=options["providers"].index)
    inventory = notebook_inventory(dataset_id)
    groups = {rep: [_Group(context, names, ps, present, hashes, task, options)
                    for _, context, names, ps, present, hashes, task
                    in _a1_groups(entry_, inventory, options, providers, rep)]
              for rep in options["representations"]}
    dataset = load_dataset(entry_, allow_download=False)
    task = dataset.metadata.task_type
    bins = options["standalone_quality"]["calibration_bins"]
    loader = zero_shot.inventory_loader(options["artifacts"], selectors=options.get("feature_selectors"))
    blocks = {p: loader(dataset_id, p) for p in providers}
    quality, reliability = zero_shot.dataset_scores(dataset, blocks, bins=bins)
    units = _quality_units(dataset, blocks, task, bins)

    # -- exact point checks: recomputed tables through the published summary functions --------
    shape = pd.DataFrame([r for rep in groups.values() for g in rep for r in g.shape_rows])
    loo = pd.DataFrame([r for rep in groups.values() for g in rep for r in g.loo_rows])
    distributions = pd.DataFrame([r for rep in groups.values() for g in rep for r in g.distribution_rows],
                                 columns=[*published["distributions"].columns])
    arm = consensus_arm(receipt)
    mine = _a1_values(shape, loo, quality, reliability, distributions, arm, group_a)
    theirs = _a1_values(*(published[t] for t in ("output_shape", "loo_consensus", "quality", "reliability",
                                                 "distributions")), arm, group_a)
    keys = ["provider", "dataset_id", "arm", "feature_set", "metric"]
    checks = [_exact(f"A1 {dataset_id} per-dataset values", theirs.fillna({"feature_set": "-"}),
                     mine.fillna({"feature_set": "-"}), keys)]
    checks += _decomposition_checks(units, quality, task)

    # -- draws ---------------------------------------------------------------------------------
    joint = groups["joint"][0].draws(resamples=resamples, seed=seed)
    columns = [g.draws(resamples=resamples, seed=seed, field=f) for f, g in enumerate(groups["per_column"])]
    column_mean = {}
    for key in set().union(*columns) if columns else ():
        stacked = np.stack([c[key] for c in columns if key in c])
        with np.errstate(invalid="ignore"):
            column_mean[key] = np.nanmean(stacked, axis=0) if np.isfinite(stacked).any() else stacked[0]
    quality_draws = _quality_draws(units, task, bins, resamples=resamples, seed=seed)
    n_joint = groups["joint"][0].n
    n_columns = sum(g.n for g in groups["per_column"])
    n_rows = {p: u["n"] for p, u in units.items()}

    rows = []
    for record in theirs.to_dict("records"):
        provider, metric, which = record["provider"], record["metric"], record["arm"]
        mode = record["feature_set"]
        if which == "profile" or which == arm:
            draws = (joint if mode == "joint" else column_mean).get((provider, metric))
            units_n = n_joint if mode == "joint" else n_columns
            unit = "distinct_request" if mode == "joint" else "distinct_request_within_text_field"
            if metric in {"classification_auc", "regression_spearman", "overconfidence"}:
                name = {"classification_auc": zero_shot.CLASSIFICATION_METRICS.get(task),
                        "regression_spearman": zero_shot.REGRESSION_METRIC}.get(metric, metric)
                draws, units_n, unit = quality_draws[provider].get(name), n_rows[provider], "scored_row"
        elif which == "mode_shift":
            draws = joint[provider, "mean_normalized_entropy"] - column_mean[provider, "mean_normalized_entropy"]
            units_n, unit = n_joint + n_columns, "distinct_request_joint_and_per_field"
        elif which == "answer_preference":
            draws, units_n, unit = joint.get((provider, metric)), n_joint, "distinct_request"
        else:  # calibration and quality: scored source rows
            draws, units_n, unit = quality_draws[provider].get(metric), n_rows[provider], "scored_row"
        if draws is None:
            raise ValueError(f"No bootstrap rule for A1 {which}/{metric}")
        low, high, undefined = interval(draws)
        rows.append({"experiment": "A1", "dataset": dataset_id, "provider": provider, "kind": "decision",
                     "arm": which, "feature_set": mode, "metric": metric,
                     **entry(record["value"], low, high, unit=unit, units=units_n, undefined=undefined,
                             resamples=resamples, seed=seed)})
    return rows, checks


# ----------------------------------------------------------------------------- A3


def _neighbour_terms(left, right, k):
    from scipy.spatial.distance import squareform

    from decisionlift.evaluations.A.geometry_study import neighbours

    return (neighbours(squareform(left), k) * neighbours(squareform(right), k)).sum(axis=1) / k


def a3_field_draws(encoder_distances: dict, decision_distances: dict, k: int, *, resamples, seed):
    """Draws of rho and neighbour overlap for every (decision, encoder) and encoder pair of one field.

    Distances are condensed (scipy order) over the same n texts. Returns `{(left, right, metric):
    draws}`: left is a decision model or encoder, right an encoder.
    """
    from scipy.spatial.distance import squareform

    vectors = {**{("encoder", e): d for e, d in encoder_distances.items()},
               **{("decision", p): d for p, d in decision_distances.items()}}
    n = squareform(next(iter(vectors.values()))).shape[0]
    upper = np.triu_indices(n, k=1)
    rankers = {key: Ranker(d) for key, d in vectors.items()}
    cells = [(("decision", p), ("encoder", e)) for p in decision_distances for e in encoder_distances]
    cells += [(("encoder", a), ("encoder", b)) for a, b in combinations(encoder_distances, 2)]
    # Match relation() on the original field. Neighbour sets stay fixed
    # during resampling, so a degenerate draw cannot redefine eligibility.
    eligible = {key for key, d in vectors.items() if n >= 3 and np.ptp(d) != 0}
    terms = {cell: _neighbour_terms(vectors[cell[0]], vectors[cell[1]], k)
             for cell in cells if all(key in eligible for key in cell)}
    out = defaultdict(list)
    for counts in count_draws(n, resamples=resamples, seed=seed):
        c = counts.astype(float)
        for row in c:
            w = row[upper[0]] * row[upper[1]]
            total = w.sum()
            distinct = int((row > 0).sum())
            ranks = {key: r.ranks(w) for key, r in rankers.items()}
            centred = {}
            for key, r in ranks.items():
                z = r - (w @ r) / total if total > 0 else r
                s = np.sqrt(w) * z
                norm = np.sqrt(s @ s)
                centred[key] = (s, norm)
            for cell in cells:
                (sa, na), (sb, nb) = centred[cell[0]], centred[cell[1]]
                rho = float(sa @ sb / (na * nb)) if distinct >= 3 and na > 1e-12 and nb > 1e-12 else np.nan
                out[cell[0][1], cell[1][1], "spearman"].append(rho)
            for cell in cells:
                overlap = float(row @ terms[cell] / n) if cell in terms else np.nan
                out[cell[0][1], cell[1][1], "neighbour_overlap"].append(overlap)
    return {key: np.asarray(v) for key, v in out.items()}


def _encoder_vectors(dataset_id, encoder, artifact, keys):
    from decisionlift.features.extraction import text_embeddings as em

    path = em.cache_path(dataset_id, em.encoder_config(encoder))
    with closing(em._connect(path, readonly=True)) as db:
        stored = db.execute("SELECT value FROM metadata WHERE key='artifact_id'").fetchone()[0]
        if stored != artifact:
            raise ValueError(f"{dataset_id}/{encoder}: embedding artifact differs from the geometry result")
        return [np.frombuffer(db.execute("SELECT vector FROM embeddings WHERE key=?", (k,)).fetchone()[0],
                              dtype="<f4") for k in keys]


def _decision_probabilities(dataset_id, body, inventory):
    """Sampled per-field probabilities of every decision model, as `geometry_study.run` reads them."""
    from decisionlift.evaluations.common.decision_comparison import normalize_group, payload_hashes
    from decisionlift.features.stores.features import FeatureBlock, load_block
    from decisionlift.features.stores.portable_features import verified_payload_hashes

    artifacts = {}
    for row in body["comparisons"]:
        if artifacts.setdefault(row["provider"], row["artifact_id"]) != row["artifact_id"]:
            raise ValueError("Several decision artifacts for one provider")
    out = {}
    for provider, artifact in artifacts.items():
        item = inventory[inventory.artifact_id.eq(artifact) & inventory.representation.eq("per_column")]
        if len(item) != 1:
            raise ValueError(f"{dataset_id}/{provider}: geometry artifact not found")
        item = item.iloc[0]
        path = Path(item.feature_store)
        block = load_block(path, artifact_id=artifact)
        values = block.values.set_index("row_id", drop=False)
        requests = block.requests.set_index(["group", "row_id"], drop=False)
        for index, sample in enumerate(body["samples"]):
            if len(sample["rows"]) < 2:
                continue
            group_name, row_ids = f"text_{index:03d}", sample["rows"]
            sampled = FeatureBlock(values.loc[row_ids].reset_index(drop=True),
                                   requests.loc[group_name].loc[row_ids].reset_index(drop=True), block.manifest)
            hashes = (verified_payload_hashes(path, sampled.requests.request_key.dropna().unique())
                      if item.portable else payload_hashes(path, sampled))
            group = normalize_group(sampled, group_name, hashes)
            positions = {row: i for i, row in enumerate(group.row_ids)}
            out[provider, sample["field"]] = group.probabilities[[positions[r] for r in row_ids]]
    return out


A3_METRICS = ("spearman", "neighbour_overlap")


def a3_dataset(dataset_id, body, comparisons, references, *, resamples=RESAMPLES, seed=SEED, config_seed=42):
    """Intervals and exact point checks of the A3 per-dataset values of one dataset.

    `body` is the dataset's verified geometry result (samples, encoder artifacts); `comparisons`
    and `references` are its rows of the verified export. Returns `(rows, checks)`.
    """
    from decisionlift.evaluations.A import group_a
    from decisionlift.evaluations.A.geometry import decision_distances, encoder_distances
    from decisionlift.evaluations.A.geometry_study import relation
    from decisionlift.features.stores.portable_features import notebook_inventory

    inventory = notebook_inventory(dataset_id)
    probabilities = _decision_probabilities(dataset_id, body, inventory)
    encoders = list(body["encoders"])
    providers = list(dict.fromkeys(r["provider"] for r in body["comparisons"]))
    rebuilt, rebuilt_refs, field_draws = [], [], []
    measured = [s for s in body["samples"] if len(s["rows"]) >= 2]
    for index, sample in enumerate(measured):
        field = sample["field"]
        enc = {e: encoder_distances(_encoder_vectors(dataset_id, e, body["encoders"][e], sample["text_keys"]))
               for e in encoders}
        dec = {p: decision_distances(probabilities[p, field]) for p in providers}
        for p in providers:
            for e in encoders:
                rebuilt.append({"dataset": dataset_id, "field": field, "provider": p, "encoder": e,
                                "status": "measured", **{k: v for k, v in relation(enc[e], dec[p], config_seed).items()
                                                          if k in ("spearman", "neighbour_overlap", "null_mean",
                                                                   "chance_overlap", "status")}})
        for a, b in combinations(encoders, 2):
            rebuilt_refs.append({"dataset": dataset_id, "field": field, "left_encoder": a, "right_encoder": b,
                                 **{k: v for k, v in relation(enc[a], enc[b], config_seed).items()
                                    if k in ("spearman", "neighbour_overlap", "null_mean", "chance_overlap", "status")}})
        n = len(sample["rows"])
        k = min(10, max(1, (n - 1) // 2))
        field_draws.append(a3_field_draws(enc, dec, k, resamples=resamples, seed=field_seed(seed, index)))
    rebuilt, rebuilt_refs = pd.DataFrame(rebuilt), pd.DataFrame(rebuilt_refs)
    checks = []
    keys = ["dataset", "field", "provider", "encoder"]
    for metric in ("spearman", "neighbour_overlap", "null_mean"):
        checks.append(_exact(f"A3 {dataset_id} per-field {metric}", comparisons, rebuilt, keys, metric))
        checks.append(_exact(f"A3 {dataset_id} encoder-reference {metric}", references, rebuilt_refs,
                             ["dataset", "field", "left_encoder", "right_encoder"], metric))
    published = group_a.geometry_by_dataset(comparisons)
    published_refs = group_a.geometry_by_dataset(references.rename(columns={"left_encoder": "provider",
                                                                            "right_encoder": "encoder"}))
    for name, table, mine in (("decision", published, rebuilt),
                              ("embedder", published_refs, rebuilt_refs.rename(
                                  columns={"left_encoder": "provider", "right_encoder": "encoder"}))):
        again = group_a.geometry_by_dataset(mine)
        for metric in A3_METRICS:
            checks.append(_exact(f"A3 {dataset_id} per-dataset {name} {metric}", table, again,
                                 ["dataset", "provider", "encoder"], metric))

    rows = []
    for kind, table in (("decision", published), ("embedder", published_refs)):
        for record in table.to_dict("records"):
            for metric in A3_METRICS:
                pair = record["provider"], record["encoder"]
                valid = [i for i, d in enumerate(field_draws)
                         if np.isfinite(d[pair[0], pair[1], "neighbour_overlap"]).any()]
                draws = np.full(resamples, np.nan)
                if valid:
                    stacked = np.stack([field_draws[i][pair[0], pair[1], metric] for i in valid])
                    counts = np.isfinite(stacked).sum(axis=0)
                    np.divide(np.nansum(stacked, axis=0), counts, out=draws, where=counts > 0)
                low, high, undefined = interval(draws)
                rows.append({"experiment": "A3", "dataset": dataset_id, "provider": record["provider"], "kind": kind,
                             "arm": f"geometry/{record['encoder']}", "feature_set": None, "metric": metric,
                             **entry(record[metric], low, high, unit="text_within_field",
                                     units=sum(len(measured[i]["rows"]) for i in valid), undefined=undefined,
                                     resamples=resamples, seed=seed)})
    return rows, checks


def geometry_bodies(cohort=None):
    """`{dataset: (body, sha256)}` of the verified A3 export's per-dataset results."""
    from decisionlift.core.utils.serialization import file_sha256
    from decisionlift.evaluations.A import geometry_export, study_reports

    frames, receipt = study_reports.geometry_export_tables(cohort=cohort)
    if receipt.get("status") != "verified_export":
        raise ValueError(f"A3 export is not verified: {receipt.get('status')}")
    root = geometry_export.export_path(cohort).parent
    out = {}
    for row in frames["sources"].itertuples(index=False):
        path = root / row.file
        if file_sha256(path) != row.json_sha256:
            raise ValueError(f"{path}: differs from the checksum in the A3 export")
        out[row.dataset] = json.loads(path.read_text(encoding="utf-8"))
    return frames, receipt, out


__all__ = ["RESAMPLES", "SEED", "VERSION", "Ranker", "a1_dataset", "a1_published", "a3_dataset",
           "a3_field_draws", "count_draws", "geometry_bodies", "interval", "weighted_auc",
           "weighted_quantile", "weighted_spearman"]
