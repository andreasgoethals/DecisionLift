"""Which properties of the answers go with larger gains, and do they help to choose a model?

Both questions keep the dataset and tabular predictor fixed and compare the 16 decision models.
The inputs come from the public results report (`within_task_links` and `matched_scores`). These are descriptive analyses of finished experiments:
a diagnostic and a gain can depend on the same labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DISCRIMINATION = ("binary_auc", "multiclass_auc", "regression_rho")
STARTS = {"B1": "No text", "B2": "Frozen E5", "B3": "Fine-tuned E5"}
PROPERTIES = ("discrimination", "validity", "calibration", "option_order", "field_order", "stability")
TOP = 4


def _interval(values):
    from decisionlift.results.metrics import dataset_bootstrap

    return dataset_bootstrap(np.asarray(values, float), statistic=np.mean, resamples=2000, seed=0)


def property_links(links: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Compare ranks within each task, then average predictors and datasets in that order."""
    if links.empty or changes.empty:
        return pd.DataFrame()
    families = changes[["dataset", "family"]].drop_duplicates()
    links = links.merge(families, on="dataset", how="left", validate="m:1")
    if not links.family.isin(["classification", "regression"]).all():
        raise ValueError("A task family is required for every diagnostic")
    links["property"] = links.axis.where(~links.axis.isin(DISCRIMINATION), "discrimination")
    if links.duplicated(["property", "dataset", "predictor"]).any():
        raise ValueError("Each dataset has one discrimination measure")
    if not np.isfinite(links[list(STARTS)].to_numpy(float)).all():
        raise ValueError("Omit undefined rank correlations before averaging")
    per_task = links.groupby(["family", "property", "dataset"], as_index=False)[list(STARTS)].mean()
    rows = []
    for (family, name), part in per_task.groupby(["family", "property"]):
        if name not in PROPERTIES:
            continue
        for start in STARTS:
            low, high = _interval(part[start])
            rows.append(dict(family=family, property=name, start=start, rho=part[start].mean(),
                             low=low, high=high, datasets=len(part), positive=int(part[start].gt(0).sum())))
    return pd.DataFrame(rows)

def _places(values: pd.DataFrame, top: int) -> pd.DataFrame:
    """Share the credit at a cutoff. Tied fourth and fifth places get half a hit each."""
    first = values.rank(axis=1, ascending=False, method="min")
    last = values.rank(axis=1, ascending=False, method="max")
    return ((top + 1 - first) / (last + 1 - first)).clip(0, 1)


def fixed_model_hits(scores: pd.DataFrame) -> pd.DataFrame:
    """Hindsight reference for selecting the same model on every task and predictor."""
    if scores.empty:
        return pd.DataFrame()
    if not scores.columns.is_unique or not scores.index.is_unique or not np.isfinite(scores.to_numpy(float)).all():
        raise ValueError("Fixed-model counts require a complete, unique panel")
    return pd.DataFrame({"first": _places(scores, 1).sum(), "top_four": _places(scores, TOP).sum(),
                         "choices": len(scores)}).rename_axis("model").reset_index()


def selection_rules(panels: dict, axes: pd.DataFrame, *, top=TOP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How often does a rule pick one of the `top` models by gain, on each dataset and predictor?

    `discrimination` takes the model whose answers best separate the outcomes of this dataset,
    `stability` the one least sensitive to rewording and `other_datasets` the one with the best
    average gain rank for the same predictor on the remaining datasets. Ties share credit.
    Return the rank summary and the gap to the best score, by task family. The reference
    for random choice is the exact expectation over models on the same task and predictor.
    """
    if set(panels) != set(STARTS) or axes is None:
        return pd.DataFrame(), pd.DataFrame()
    panel = panels["B1"]
    roster = panel.columns
    index = panel.index
    if (panel.empty or not roster.is_unique or index.names != ["dataset", "predictor"]
            or not index.is_unique or index.get_level_values("dataset").nunique() < 2
            or len(index) != len(index.unique("dataset")) * len(index.unique("predictor"))):
        raise ValueError("Selection requires a full dataset by predictor panel with at least two datasets")
    if any(not x.index.equals(index) or not x.columns.equals(roster)
           or not np.isfinite(x.to_numpy(float)).all() for x in panels.values()):
        raise ValueError("Selection requires the same complete models and tasks at each starting point")

    def table(names):
        part = axes[axes.measure.isin(names) & axes.component.isin(roster)]
        return part.pivot(index="dataset", columns="component", values="value").reindex(
            index=index.unique("dataset"), columns=roster)

    metrics = axes.loc[axes.measure.isin(DISCRIMINATION) & axes.component.isin(roster)
                       & axes.dataset.isin(index.unique("dataset")), ["dataset", "measure"]].drop_duplicates()
    if metrics.dataset.duplicated().any():
        raise ValueError("A task cannot have different discrimination measures across models")
    measures = metrics.set_index("dataset").measure
    preference = {"discrimination": table(DISCRIMINATION), "stability": -table(["stability"])}
    if not isinstance(top, (int, np.integer)) or isinstance(top, bool) or top < 1:
        raise ValueError("The selection cutoff must be a positive integer")
    top = min(top, len(roster))
    rows = []
    for start, values in panels.items():
        gaps = values.rsub(values.max(axis=1), axis=0)
        ranks = values.rank(axis=1, ascending=False, method="average")
        credit = _places(values, top)
        winners = _places(values, 1)
        for (dataset, predictor), rank in ranks.iterrows():
            same = ranks.xs(predictor, level="predictor").drop(index=dataset)
            choices = {**{k: v.loc[dataset] for k, v in preference.items()}, "other_datasets": -same.mean()}
            gap = gaps.loc[(dataset, predictor)]
            for rule, liking in choices.items():
                if not np.isfinite(liking.to_numpy(float)).all():
                    raise ValueError(f"The {rule} rule needs every model on {dataset}")
                chosen = liking.index[liking.eq(liking.max())]
                rows.append(dict(rule=rule, start=start, dataset=dataset, predictor=predictor,
                                 hit=credit.loc[(dataset, predictor), chosen].mean(),
                                 first=winners.loc[(dataset, predictor), chosen].mean(), rank=rank[chosen].mean(),
                                 metric="R²" if measures.loc[dataset] == "regression_rho" else "AUC",
                                 gap=gap[chosen].mean(), random_gap=gap.mean()))
    cells = pd.DataFrame(rows)
    out = []
    for (rule, start), part in cells.groupby(["rule", "start"], sort=False):
        by_task = part.groupby("dataset").hit.mean()
        low, high = _interval(by_task)
        out.append(dict(rule=rule, start=start, share=by_task.mean(), low=low, high=high, choices=len(part),
                        hits=part.hit.sum(), first=part["first"].sum(), mean_rank=part["rank"].mean(), datasets=len(by_task),
                        chance=top / len(roster)))
    keys = ["start", "metric", "rule"]
    by_dataset = cells.groupby([*keys, "dataset"], as_index=False)[["gap", "random_gap"]].mean()
    gaps = by_dataset.groupby(keys, as_index=False).agg(
        mean_gap=("gap", "mean"), median_gap=("gap", "median"), uniform_mean_gap=("random_gap", "mean"),
        datasets=("dataset", "size"))
    return pd.DataFrame(out), gaps
