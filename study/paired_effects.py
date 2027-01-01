"""Paired effects behind the main figures: replacing a text representation, or adding to it.

Every effect is a difference between two arms on the same dataset, tabular predictor and test
folds. An arm that contains decision answers uses the median score over the complete model roster
within each dataset and predictor, as stored in the reviewed exports. `by_dataset` then averages
the four predictors, so one dataset contributes one value. AUC and R² are never averaged together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from study.group_b_views import _paper_predictors, with_family

ANSWERS = "decision/both/median"
FROZEN = "frozen/e5_small_v2/per_column32"
TUNED = "tar/e5_small_v2_tar/per_column32"
PROBE = "probe/e5_small_v2/per_column"
FROZEN_ANSWERS = "decision+frozen/both/median"
TUNED_ANSWERS = "decision+tar/both/median"
OTHER_ENCODERS = ("frozen/e5_large_v2/per_column32", "frozen/qwen3_embedding_0_6b/per_column32")

KEYS = ["dataset_id", "task_type", "model_id"]


def _scores(gains, arms):
    """Align arms on one full predictor panel before subtracting or averaging."""
    predictors = _paper_predictors()
    data = gains[gains.representation.isin(arms) & gains.model_id.isin(predictors)]
    if data.duplicated([*KEYS, "representation"]).any():
        raise ValueError("Repeated score for one dataset, predictor and representation")
    raw = data.pivot(index=KEYS, columns="representation", values="raw_gain").reindex(columns=arms)
    base = data.pivot(index=KEYS, columns="representation", values="baseline").reindex(columns=arms)
    if (data[KEYS].isna().any(axis=None) or not np.isfinite(raw.to_numpy(float)).all()
            or not np.isfinite(base.to_numpy(float)).all()):
        raise ValueError(f"Unpaired or invalid scores for {arms}")
    if not np.allclose(base.to_numpy(float), base.to_numpy(float)[:, :1], rtol=0, atol=1e-12):
        raise ValueError("The two arms use different structured baselines")
    cells = raw.index.to_frame(index=False)
    if (not cells.groupby("dataset_id").size().eq(len(predictors)).all()
            or not cells.groupby("dataset_id").task_type.nunique().eq(1).all()
            or set(cells.dataset_id) != set(gains.dataset_id)):
        raise ValueError("Each dataset needs the complete predictor panel and a single task type")
    return raw


def effect(gains: pd.DataFrame, new: str, reference: str) -> pd.DataFrame:
    """Score of `new` minus score of `reference`, per dataset and predictor."""
    if new == reference:
        raise ValueError("The two arms must be different")
    raw = _scores(gains, [new, reference])
    return with_family((raw[new] - raw[reference]).rename("effect").reset_index())


def over_structured(gains: pd.DataFrame, arm: str = ANSWERS) -> pd.DataFrame:
    """Gain of one arm over the structured columns, already paired in the export."""
    return with_family(_scores(gains, [arm])[arm].rename("effect").reset_index())


def by_dataset(effects: pd.DataFrame) -> pd.DataFrame:
    """Mean over predictors with their range. One row per dataset."""
    return effects.groupby(["dataset_id", "task_type", "task_family"], as_index=False).agg(
        value=("effect", "mean"), low=("effect", "min"), high=("effect", "max"))


def paired_contrasts(frozen: pd.DataFrame, tuned: pd.DataFrame) -> pd.DataFrame:
    """Hold dataset, predictor and embedding fixed for both questions."""
    parts = []
    reference_answers = None
    for name, gains, reference, combined in (("frozen", frozen, FROZEN, FROZEN_ANSWERS),
                                             ("tuned", tuned, TUNED, TUNED_ANSWERS)):
        raw = _scores(gains, [ANSWERS, combined, reference])
        original = gains[gains.representation.eq(ANSWERS)].set_index(KEYS).reindex(raw.index)
        comparison = original[["raw_gain", "baseline"]]
        if reference_answers is not None:
            if not raw.index.equals(reference_answers.index):
                raise ValueError("Frozen and fine-tuned comparisons must cover the same tasks")
            if not np.allclose(comparison, reference_answers, rtol=0, atol=1e-12):
                raise ValueError("Frozen and fine-tuned comparisons must share the same answer scores")
        reference_answers = comparison
        parts.append(pd.DataFrame({"replace": raw[ANSWERS] - raw[reference],
                                   "add": raw[combined] - raw[reference], "embedding": name}))
    return with_family(pd.concat(parts).reset_index())


def replace_and_add(frozen: pd.DataFrame, tuned: pd.DataFrame) -> pd.DataFrame:
    """One row per dataset and embedding, with equal weight for each predictor."""
    paired = paired_contrasts(frozen, tuned)
    keys = ["embedding", "dataset_id", "task_type", "task_family"]
    return paired.groupby(keys, as_index=False)[["replace", "add"]].mean()


def predictor_sensitivity(paired: pd.DataFrame) -> pd.DataFrame:
    """Repeat the descriptive comparison omitting one predictor at a time, keeping all datasets."""
    rows = []
    for omitted in [None, *_paper_predictors()]:
        selected = paired if omitted is None else paired[paired.model_id.ne(omitted)]
        if selected.empty:
            continue
        keys = ["task_family", "embedding", "dataset_id"]
        cells = selected.groupby(keys, as_index=False)[["replace", "add"]].mean()
        for (family, embedding), part in cells.groupby(keys[:2]):
            positive = part["add"].gt(0)
            worse = part["replace"].lt(0)
            rows.append(dict(embedding=embedding, family=family, omitted=omitted or "none",
                             datasets=len(part), mean_add=part["add"].mean(), median_add=part["add"].median(),
                             smallest_add=part["add"].min(), positive=int(positive.sum()),
                             worse_replacement=int(worse.sum()), positive_and_worse=int((positive & worse).sum())))
    return pd.DataFrame(rows)


def margin_counts(effects: pd.DataFrame, margins) -> pd.DataFrame:
    """Descriptive counts on dataset averages in the native units of each task family."""
    if effects.empty:
        return pd.DataFrame()
    if (effects.duplicated(["embedding", "dataset_id"]).any()
            or not np.isfinite(effects[["replace", "add"]].to_numpy(float)).all()):
        raise ValueError("Expected one finite pair per dataset and embedding")
    rows = []
    for threshold in margins:
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Use finite, non-negative margins")
        for (family, embedding), part in effects.groupby(["task_family", "embedding"]):
            gain = part["add"].gt(threshold)
            loss = part["replace"].lt(-threshold)
            # Both axes use the embedding as a reference. Their difference compares
            # the combined pipeline with the answer features alone.
            beats_answers = part["add"].gt(part["replace"] + threshold)
            rows.append(dict(family=family, embedding=embedding, margin=threshold, datasets=len(part),
                             beats_both_references=int((gain & beats_answers).sum()),
                             addition_gains=int(gain.sum()), replacement_losses=int(loss.sum()),
                             both=int((gain & loss).sum())))
    return pd.DataFrame(rows)


def summary(effects: pd.DataFrame, *, value="value", tie=0.0) -> pd.DataFrame:
    """Equal-dataset mean with a dataset-bootstrap interval and the number of improvements."""
    from study.group_b_views import _bootstrap

    rows = []
    for family, part in effects.groupby("task_family", sort=False):
        low, high = _bootstrap(part[value])
        rows.append(dict(task_family=family, datasets=len(part), mean=part[value].mean(), low=low, high=high,
                         improved=int(part[value].gt(tie).sum())))
    return pd.DataFrame(rows)
