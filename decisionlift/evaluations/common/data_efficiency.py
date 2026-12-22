"""B5: how much labelled data do decision features replace?

This study DELIBERATELY subsamples outer-training rows, as an explicit owner-approved design
(20 November 2026); AGENTS.md forbids only *silent* caps. Every subsample is recorded in its
split identity (parent split, size, draw, row positions); test rows, classes, columns and
features are unchanged, and the full-data comparison is B1/B2 itself.

* Sizes 32 ... 16,384 (no full set). Draws: 10 through 64, 5 through 512, 3 through 2,048, 1 above.
* Within one outer fold and draw the subsets are NESTED across sizes (a prefix of one fixed
  ordering). Classification orderings are stratified: one example of every class first, then
  every class proportionally (systematic sampling inside a random within-class order), so no
  class is dropped whenever the size is at least the number of classes. Missing classes are
  recorded (and refused by the predictors), never merged. Regression orderings are uniform.
* Two fixed dataset sets: the main curve uses all 18 datasets at 32-2,048; the extended
  curve uses the seven datasets with at least 16,384 rows in every outer-training fold at
  all sizes. Membership is computed from the training-fold sizes and must equal the config.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict

import numpy as np
import pandas as pd

from decisionlift.core.b5 import fit_version as fit_version
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json, digest, scalar

CONFIG = "B5"


def config():
    cfg = load_yaml(CONFIG)
    sizes = cfg["training_sizes"]
    if not sizes or any(type(n) is not int or n < 1 for n in sizes) or sizes != sorted(set(sizes)):
        raise ValueError("Training sizes must be increasing and positive")
    main = cfg["curves"]["main"]["sizes"]
    if not main or main != sizes[:len(main)] or cfg["curves"]["extended"]["sizes"] != sizes:
        raise ValueError("The fixed B5 curves must agree with the training sizes")
    draws = [draws_for(size, cfg) for size in sizes]
    if any(type(n) is not int or n < 1 for n in draws) or draws != sorted(draws, reverse=True):
        raise ValueError("B5 needs positive, non-increasing draw counts for nested sampling")
    return cfg


def regression_recipe(cfg, version):
    """Resolve the exact linear recipe for a saved or planned B5 ridge fit."""
    recipe = dict(cfg["linear_regression"])
    if recipe["estimator"] != "ridge" or type(version) is not int or version not in (2, 3):
        raise ValueError("Invalid B5 linear regression recipe")
    if version == 2:
        recipe.pop("input_guard", None)
    elif recipe.get("input_guard") != "training_range":
        raise ValueError("B5 v3 requires a training range guard")
    return recipe


def legacy_config(cfg=None, *, version=1):
    """Project the resolved study configuration onto a historical B5 edition."""
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Expected historical B5 version 1 or 2")
    original = copy.deepcopy(cfg) if cfg is not None else config()
    if version == 2:
        original["linear_regression"] = regression_recipe(original, version)
        return original
    original.pop("linear_regression", None)
    original.pop("sample_preparation", None)
    original["training_sizes"] = [s for s in original["training_sizes"] if s not in (32, 64)]
    for curve in original["curves"].values():
        curve["sizes"] = [s for s in curve["sizes"] if s not in (32, 64)]
    original["draws"] = [r for r in original["draws"] if r["max_size"] != 64]
    return original


def draws_for(size, cfg=None):
    cfg = cfg or config()
    for rule in cfg["draws"]:
        if size <= rule["max_size"]:
            return rule["draws"]
    raise ValueError(f"No draw rule for training size {size}")


def min_training_rows(rows, folds=5):
    """Smallest outer-training partition of (stratified) K-fold over `rows` rows."""
    return rows - math.ceil(rows / folds)


def curve_membership(entries, cfg=None):
    """{dataset_id: sizes}; asserts the extended set equals the configured seven datasets."""
    cfg = cfg or config()
    extended = cfg["curves"]["extended"]
    observed = sorted(e["id"] for e in entries
                      if min_training_rows(e["paper_summary"]["rows"]) >= extended["min_training_rows"])
    if observed != sorted(extended["datasets"]):
        raise ValueError(f"Extended-curve membership differs from the configuration: {observed}")
    largest_main = max(cfg["curves"]["main"]["sizes"])
    sizes = {}
    for e in entries:
        if min_training_rows(e["paper_summary"]["rows"]) < largest_main:
            raise ValueError(f"{e['id']} cannot supply {largest_main} training rows in every fold")
        sizes[e["id"]] = list(extended["sizes"] if e["id"] in extended["datasets"]
                              else cfg["curves"]["main"]["sizes"])
    return sizes


def curve_of(dataset_id, size, cfg=None):
    cfg = cfg or config()
    if size in cfg["curves"]["main"]["sizes"]:
        return "main"
    return "extended"


def nested_order(train, labels, *, seed):
    """Fixed ordering of outer-training positions; every prefix is one nested subsample.

    `labels` are class codes (classification) or None (regression). Classification: every
    class appears once before any class appears twice, then rows follow systematic
    proportional allocation (key (rank + u) / n_class), so prefixes stay stratified.
    """
    train = np.asarray(train)
    rng = np.random.default_rng(seed)
    if labels is None:
        return train[rng.permutation(len(train))]
    labels = np.asarray(labels)
    keys = np.empty(len(train))
    first = np.zeros(len(train), dtype=bool)
    for value in np.unique(labels):
        members = np.flatnonzero(labels == value)
        members = members[rng.permutation(len(members))]
        offset = rng.random()
        keys[members] = (np.arange(len(members)) + offset) / len(members)
        first[members[0]] = True
    order = np.lexsort((keys, ~first))  # all first-of-class rows, then by proportional key
    return train[order]


def subsample_specification(parent, labels, size, draw, *, seed, classes=None):
    """A recorded B5 split: outer test rows unchanged, nested stratified training subsample.

    `labels`: per-row target values of the whole dataset (classification) or None.
    """
    folds, missing = [], []
    if type(size) is not int or size < 1 or type(draw) is not int or draw < 0:
        raise ValueError("B5 needs a positive training size and a nonnegative integer draw")
    if parent["split_id"] != digest({k: v for k, v in parent.items() if k != "split_id"}):
        raise ValueError("B5 parent split checksum differs")
    labels = None if labels is None else np.asarray(labels, dtype=object)
    if labels is not None and labels.shape != (parent["rows"],):
        raise ValueError("B5 labels must match the parent dataset rows")
    for number, fold in enumerate(parent["folds"]):
        train = np.asarray(fold["train"])
        positions = np.concatenate((train, fold["test"]))
        if (positions.dtype.kind not in "iu" or positions.shape != (parent["rows"],)
                or not np.array_equal(np.sort(positions), np.arange(parent["rows"]))):
            raise ValueError("B5 parent training and test rows must partition the dataset")
        if len(train) < size:
            raise ValueError(f"Outer fold {number} has {len(train)} training rows, fewer than {size}")
        codes = None
        if labels is not None:
            codes = np.array([canonical_json(scalar(v)) for v in labels[train]])
        order = nested_order(train, codes, seed=[int(seed), int(draw), number])
        chosen = sorted(int(i) for i in order[:size])
        if classes is not None and labels is not None:
            present = {canonical_json(scalar(labels[i])) for i in chosen}
            absent = [c for c in classes if canonical_json(c) not in present]
            missing.append(absent)
        folds.append({"train": chosen, "test": list(fold["test"])})
    body = {k: v for k, v in parent.items() if k not in ("split_id", "folds")}
    body["folds"] = folds
    body["subsample"] = {
        "parent_split_id": parent["split_id"],
        "training_size": int(size),
        "draw": int(draw),
        "sampling_seed": int(seed),
        "method": "nested_stratified_one_per_class_first" if labels is not None else "nested_uniform",
        "missing_classes_by_fold": missing,
    }
    return {**body, "split_id": digest(body)}


def sampled_split(dataset, arm, cfg, parent):
    """Resolve the same B5 partition for CPU preparation and downstream fitting."""
    classification = dataset.metadata.task_type != "regression"
    specification = subsample_specification(
        parent,
        dataset.frame[dataset.metadata.target].to_numpy() if classification else None,
        arm["training_size"], arm["draw"], seed=cfg["sampling_seed"],
        classes=list(dataset.metadata.classes) if classification else None,
    )
    if any(specification["subsample"]["missing_classes_by_fold"]):
        raise ValueError("A training subsample lacks a class; classes are never dropped")
    return specification


class SampleCache:
    """Reuse one dataset's exact B5 samples across representations in a worker.

    All 44 samples on the longest curve need 216,640 training positions. Keep
    up to 2 MiB of int64 positions plus one private parent and target snapshot.
    Larger datasets or draws bypass this optimization without changing any rows.
    """

    MAX_ROWS = 131_072
    MAX_POSITIONS = 262_144
    MAX_SAMPLES = 64

    def __init__(self):
        self._source = None
        self._samples = OrderedDict()
        self._positions = 0

    def get(self, dataset, arm, cfg, parent):
        size, draw = arm["training_size"], arm["draw"]
        if (type(size) is not int or type(draw) is not int or len(dataset.frame) > self.MAX_ROWS
                or len(parent["folds"]) != 5 or size * 5 > self.MAX_POSITIONS):
            return sampled_split(dataset, arm, cfg, parent)
        meta = dataset.metadata
        source = (parent["split_id"], meta.dataset_id, dataset.source["data_identity"],
                  meta.fingerprint, meta.target)
        target = dataset.frame[meta.target]
        # A caller modifying a parent list or label in place must force a fresh
        # validation even if its declared identity has not been updated.
        same = self._source == source and self._parent == parent and self._target.equals(target)
        key = (size, draw, int(cfg["sampling_seed"]))
        if same and key in self._samples:
            self._samples.move_to_end(key)
            header, positions = self._samples[key]
            folds = [{"train": rows.tolist(), "test": list(fold["test"])}
                     for rows, fold in zip(positions, self._parent["folds"], strict=True)]
            return {**copy.deepcopy(header), "folds": folds}

        result = sampled_split(dataset, arm, cfg, parent)
        if not same:
            self._samples.clear()
            self._positions = 0
            # shared_splits emits immutable scalar metadata and integer row IDs.
            # Copy the mutable containers without walking every scalar in Python.
            self._parent = {
                **parent,
                "folds": [{"train": list(f["train"]), "test": list(f["test"])}
                          for f in parent["folds"]],
            }
            self._target = target.copy(deep=True)
            self._source = source
        positions = np.asarray([fold["train"] for fold in result["folds"]], dtype=np.int64)
        while len(self._samples) >= self.MAX_SAMPLES or self._positions + positions.size > self.MAX_POSITIONS:
            _, (_, evicted) = self._samples.popitem(last=False)
            self._positions -= evicted.size
        header = copy.deepcopy({k: v for k, v in result.items() if k != "folds"})
        self._samples[key] = (header, positions)
        self._positions += positions.size
        return result


def registered_membership(entries, cfg=None):
    """`({dataset_id: feasible sizes}, dropped)` for the registered cohort's datasets.

    External datasets may be smaller than the release curves. A size that some outer-training
    fold cannot supply is never planned; `dropped` lists every such (dataset, size) with the
    rows available, so the omission is reported rather than silent.
    """
    cfg = cfg or config()
    membership, dropped = {}, []
    extended = cfg["curves"]["extended"]
    for entry in entries:
        count = entry["paper_summary"]["rows"]
        if count is None:
            membership[entry["id"]] = []
            dropped.append({"dataset_id": entry["id"], "training_size": None, "available_rows": None,
                            "reason": "unknown_row_count"})
            continue
        available = min_training_rows(count)
        sizes = extended["sizes"] if available >= extended["min_training_rows"] else cfg["curves"]["main"]["sizes"]
        membership[entry["id"]] = [size for size in sizes if size <= available]
        dropped.extend({"dataset_id": entry["id"], "training_size": size, "available_rows": available,
                        "reason": "exceeds_smallest_outer_training_fold"} for size in sizes if size > available)
    return membership, dropped


def data_efficiency_arms(entries, models, providers, cfg=None, *, registered=False, encoders=None):
    """Plan rows of the B5 grid (one row = dataset x predictor x arm x size x draw).

    In the registered cohort, sizes a dataset cannot supply are left out and reported with a
    warning (`registered_membership` returns them for tables and receipts). `encoders` replaces
    the configured frozen-embedding arms (the registered cohort passes every zero-shot embedder).
    """
    cfg = cfg or config()
    if registered:
        membership, dropped = registered_membership(entries, cfg)
        if dropped:
            import warnings

            listed = ", ".join(f"{d['dataset_id']}:{d['training_size']}" for d in dropped)
            warnings.warn(f"B5 omits training sizes the datasets cannot supply: {listed}", stacklevel=2)
    else:
        membership = curve_membership(entries, cfg)
    arms_cfg = cfg["arms"]
    rows = []
    for entry in entries:
        for size in membership[entry["id"]]:
            for draw in range(draws_for(size, cfg)):
                extra = dict(training_size=size, draw=draw, curve=curve_of(entry["id"], size, cfg))
                for model in models:
                    base = dict(dataset_id=entry["id"], model=model, phase="B5", **extra)
                    rows.append({**base, "feature_set": "non_text", "provider": None})
                    for provider in providers:
                        rows.append({**base, "feature_set": arms_cfg["decision_feature_set"],
                                     "provider": provider})
                    for encoder in (arms_cfg["encoders"] if encoders is None else encoders):
                        rows.append({**base, "feature_set": "non_text_plus_frozen_e5", "provider": None,
                                     "encoder": encoder, "pca_scope": arms_cfg["pca"]["scope"],
                                     "pca_components": arms_cfg["pca"]["components"]})
                    rows.append({**base, "feature_set": "non_text_plus_supervised_probe",
                                 "provider": None, "encoder": arms_cfg["probe"]["encoder"],
                                 "probe_view": arms_cfg["probe"]["view"]})
    return rows


# --------------------------------------------------------------------------- analysis


def draw_gains(head):
    """Pair the identical sampled rows and predictor; reduce five finite folds before dividing by headroom."""
    from decisionlift.evaluations.common import gains as group_b

    extra = ("training_size", "draw")
    head = head.dropna(subset=list(extra))
    group_b.validate_fold_identities(head, extra=extra)
    return group_b.dataset_gains(group_b.fold_gains(head, extra_keys=extra), extra_keys=extra)


def over_draws(per_draw, cfg=None):
    """Keep only complete planned draw sets; retain their variance in each outcome's units."""
    cfg = cfg or config()
    keys = ["dataset_id", "task_type", "model_id", "representation", "training_size"]
    draw_ids = per_draw["draw"].to_numpy(dtype=float)
    if not (np.isfinite(draw_ids) & (draw_ids >= 0) & (draw_ids == np.floor(draw_ids))).all():
        raise ValueError("B5 draw identities must be nonnegative integers")
    if per_draw.duplicated([*keys, "draw"]).any():
        raise ValueError("Several records for one B5 draw")
    out = per_draw.groupby(keys, as_index=False).agg(
        raw_gain=("raw_gain", "mean"), headroom_share=("headroom_share", "mean"),
        baseline=("baseline", "mean"), draws=("draw", "size"),
        draw_min=("draw", "min"), draw_max=("draw", "max"), share_draws=("headroom_share", "count"),
        draw_variance=("raw_gain", "var"), headroom_share_draw_variance=("headroom_share", "var"))
    planned = {s: draws_for(s, cfg) for s in out.training_size.unique()}
    full = out.draws.eq(out.training_size.map(planned)) & out.draw_min.eq(0) & out.draw_max.eq(out.draws - 1)
    out = out.loc[full].copy()
    out.loc[out.share_draws.ne(out.draws), ["headroom_share", "headroom_share_draw_variance"]] = np.nan
    out["log2_size"] = np.log2(out.training_size.astype(float))
    return out.drop(columns=["draw_min", "draw_max", "share_draws"])


def dropped_sizes(per_draw, curves=None, cfg=None):
    """Every (dataset, predictor, arm, size) cell that `over_draws` or `cohort_gains` leaves out.

    ``incomplete_draws``: fewer than the planned draws (or non-consecutive draw IDs); the size is
    absent from `over_draws`. ``incomplete_curve_cohort``: a complete size whose fixed curve
    lacks another dataset at that size, so `cohort_gains` leaves the whole cell out of that curve.
    """
    cfg = cfg or config()
    columns = ["dataset_id", "model_id", "representation", "training_size", "curve", "reason",
               "draws", "planned_draws", "curve_datasets", "expected_datasets"]
    if per_draw.empty:
        return pd.DataFrame(columns=columns)
    keys = ["dataset_id", "model_id", "representation", "training_size"]
    counts = per_draw.groupby(keys, as_index=False).agg(
        draws=("draw", "size"), draw_min=("draw", "min"), draw_max=("draw", "max"))
    counts["planned_draws"] = counts.training_size.map(lambda s: draws_for(int(s), cfg))
    full = (counts.draws.eq(counts.planned_draws) & counts.draw_min.eq(0)
            & counts.draw_max.eq(counts.draws - 1))
    rows = [counts.loc[~full, [*keys, "draws", "planned_draws"]].assign(reason="incomplete_draws", curve=None)]
    curves = curves if curves is not None else cfg["curves"]
    complete = counts.loc[full, keys]
    for name in ("main", "extended"):
        spec = curves[name]
        expected = spec["datasets"]
        if expected == "all_selected":
            from decisionlift.evaluations.common.components import analysis_entries

            expected = [e["id"] for e in analysis_entries(load_yaml("B1"))]
        cells = complete[complete.training_size.isin(spec["sizes"]) & complete.dataset_id.isin(expected)]
        present = cells.groupby(["model_id", "representation", "training_size"]).dataset_id.transform("nunique")
        short = cells[present.lt(len(expected))]
        rows.append(short.assign(reason="incomplete_curve_cohort", curve=name,
                                 curve_datasets=present[present.lt(len(expected))].to_numpy(),
                                 expected_datasets=len(expected)))
    out = pd.concat([r for r in rows if not r.empty], ignore_index=True) if any(not r.empty for r in rows) else None
    return pd.DataFrame(columns=columns) if out is None else out.reindex(columns=columns)


def size_gains(headline, *, cfg=None):
    return over_draws(draw_gains(headline), cfg)


#: Across-draw variance column in the units of each pooled outcome.
DRAW_VARIANCE = {"raw_gain": "draw_variance", "headroom_share": "headroom_share_draw_variance"}


def cohort_gains(gains, curves):
    """`size_gains` rows tagged with their fixed curve cohort (column ``curve``).

    main: every dataset at the main sizes; extended: only the configured extended datasets, at
    all their sizes (their small-size rows therefore appear in both curves). A curve thus keeps
    one dataset membership along its whole x-axis.
    """
    parts = []
    for name in ("main", "extended"):
        spec = curves[name]
        rows = gains[gains.training_size.isin(spec["sizes"])]
        expected = spec["datasets"]
        if expected == "all_selected":
            from decisionlift.evaluations.common.components import analysis_entries

            expected = [e["id"] for e in analysis_entries(load_yaml("B1"))]
        rows = rows[rows.dataset_id.isin(expected)]
        cell = ["model_id", "representation", "training_size"]
        if rows.duplicated([*cell, "dataset_id"]).any():
            raise ValueError("Several gains for one dataset of a fixed curve")
        counts = rows.groupby(cell).dataset_id.transform("nunique")
        parts.append(rows[counts.eq(len(expected))].assign(curve=name))
    return pd.concat(parts, ignore_index=True)


def pooled_curve(gains, *, outcome="raw_gain"):
    """Random-effects (DerSimonian-Laird) combination over datasets per predictor, arm, size
    (and fixed curve cohort when ``gains`` carries ``curve``; see `cohort_gains`).

    Within-dataset variance: the outcome's own variance over draws / draws where several draws
    exist; with one draw, the between-dataset spread alone is reported (fixed zero within
    variance is not assumed) and the status says so.
    """
    from decisionlift.evaluations.common.moderator_statistics import dersimonian_laird

    rows = []
    if gains.empty:
        return pd.DataFrame()
    from decisionlift.evaluations.common.gains import task_family

    if outcome == "raw_gain" and "task_type" in gains and gains.task_type.map(task_family).nunique() > 1:
        raise ValueError("Pool raw headline gains within a task family")
    cohort = ["curve"] if "curve" in gains else []
    for key, group in gains.groupby([*cohort, "model_id", "representation", "training_size"], sort=True):
        *curve, model, representation, size = key
        values = group[outcome].to_numpy(float)
        variances = (group[DRAW_VARIANCE[outcome]] / group.draws).to_numpy(float)
        row = dict(zip(cohort, curve)) | dict(
            model_id=model, representation=representation, training_size=size,
            log2_size=math.log2(size), datasets=len(group), mean=float(np.mean(values)))
        if not np.isfinite(values).all():
            row.update(pooled=np.nan, ci_low=np.nan, ci_high=np.nan, tau2=np.nan,
                       status="undefined_outcome_in_fixed_cohort")
        elif np.isfinite(variances).all() and (variances > 0).all():
            result = dersimonian_laird(values, variances)
            row.update(pooled=result["pooled"], ci_low=result["ci_low"], ci_high=result["ci_high"],
                       tau2=result["tau2"], status=result["status"])
        else:
            se = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else np.nan
            row.update(pooled=row["mean"], ci_low=row["mean"] - 1.96 * se,
                       ci_high=row["mean"] + 1.96 * se, tau2=np.nan,
                       status=("single_draw_equal_weight_normal_interval" if group.draws.eq(1).all()
                               else "undefined_or_zero_draw_variance_equal_weight_normal_interval"))
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_curve_by_family(gains, *, outcome="raw_gain"):
    """`pooled_curve` separately for classification (AUC) and regression (R^2) datasets.

    Raw gains are in task-specific units and are never pooled across task families; the
    result carries a ``task_family`` column.
    """
    from decisionlift.evaluations.common.gains import task_family

    if gains.empty:
        return pd.DataFrame()
    parts = []
    for family, group in gains.assign(task_family=gains.task_type.map(task_family)).groupby("task_family"):
        pooled = pooled_curve(group.drop(columns="task_family"), outcome=outcome)
        parts.append(pooled.assign(task_family=family))
    return pd.concat(parts, ignore_index=True)


def planned_sizes(dataset_id, curve=None, cfg=None):
    """The training sizes a dataset's learning curve is planned at (its fixed curve, or its own)."""
    cfg = cfg or config()
    curves = cfg["curves"]
    if curve is not None:
        return list(curves[curve]["sizes"])
    return list(curves["extended"]["sizes"] if dataset_id in curves["extended"]["datasets"]
                else curves["main"]["sizes"])


def gain_slopes(gains, *, outcome="raw_gain", planned=None, cfg=None):
    """Per dataset x predictor x arm: least-squares slope of gain on log2(size).

    A slope needs the complete planned curve: every planned size with a finite outcome.
    `planned` is a list of sizes for every curve, or None for each dataset's configured curve
    (`planned_sizes`). Incomplete curves stay in the table with ``complete`` False, the missing
    sizes listed and no slope, so a partial curve is never compared with complete ones.
    """
    rows = []
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    if "curve" in gains:
        keys.append("curve")
    for key, group in gains.groupby(keys):
        if group.training_size.duplicated().any():
            raise ValueError("Duplicate training size in one learning curve")
        fields = dict(zip(keys, key))
        expected = sorted(planned if planned is not None
                          else planned_sizes(fields["dataset_id"], fields.get("curve"), cfg))
        group = group.loc[np.isfinite(group[outcome]) & np.isfinite(group.log2_size)]
        group = group[group.training_size.isin(expected)]
        missing = sorted(set(expected) - set(group.training_size))
        complete = not missing and len(expected) >= 2
        slope = float(np.polyfit(group.log2_size, group[outcome], 1)[0]) if complete else np.nan
        rows.append(fields | dict(slope_per_doubling=slope, sizes=int(group.training_size.nunique()),
                                  planned_sizes=len(expected), complete=complete,
                                  missing_sizes=",".join(map(str, missing))))
    return pd.DataFrame(rows)
