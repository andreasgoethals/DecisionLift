"""Evaluate allocation rules on full held-out B1 folds, including cache hits."""
from __future__ import annotations

import numpy as np
import pandas as pd

from decisionlift.api import digest
from decisionlift.evaluations.common.acquisition import TrainingPanel, predict_benefit, quintiles
from decisionlift.evaluations.common.acquisition_replay import PERCENTAGES, RequestPlan
from decisionlift.evaluations.common.acquisition_scoring import FoldScorer
from decisionlift.evaluations.common.gains import task_family
from study.acquisition_data import FOLDS, VIEWS, open_arrays

DRAWS = 100
SEED = 20261222
PRIMARY_BUDGET = 25
N_RESAMPLES = 2000
CPU_RULES = ("ridge", "boosted")
SENSITIVITY = ("ridge_row_weight", "causilo_1_5")


def _selector_scores(workspace, panel, dataset, data, extra):
    """The target dataset contributes only its pre-call covariates to selection."""
    family = task_family(panel.datasets[dataset])
    others = [d for d, t in panel.datasets.items() if d != dataset and task_family(t) == family]
    for m in range(len(panel.models)):
        sources = []
        for source in others:
            with open_arrays(workspace, panel, source) as a:
                x = a[f"x{m}"]
                sources.append((source, {v: (x[a[f"paid_{v}"]], a[f"target_{v}_{m}"])
                                         for v in VIEWS}))
        for view in VIEWS:
            observations = [TrainingPanel(d, *inputs[view]) for d, inputs in sources
                            if len(inputs[view][0])]
            scores = predict_benefit(observations, dataset, data[f"x{m}"], seed=SEED,
                                     unweighted_estimator=extra)
            yield (view, m), scores


def _random_replay(plan, seed):
    draws = list(plan.random(seed=seed, draws=DRAWS))
    return (np.stack([r.masks for r in draws]), np.mean([r.spent for r in draws], axis=0),
            draws[0].limits)


def _records(identifier, scorer, rules, plan, n_training, random, seed, ordered, pool=None):
    """Compare equal request caps. The baseline uses no decision features at all."""
    gains, curves = [], []
    free = plan.free_rows
    base, base_loss = scorer.score(np.zeros(len(free), dtype=bool))
    full, full_loss = scorer.score(np.ones(len(free), dtype=bool))
    eligible = ~free
    for name in ("random", *rules):
        if name == "random":
            masks, spent, limits = random
            predicted = np.zeros(len(free))
            n_draws = DRAWS
        else:
            predicted = rules[name]
            if name not in ordered:
                ordered[name] = plan.rank(predicted, seed=seed)
            replay = ordered[name]
            masks, spent, limits = replay.masks[None, :, :], replay.spent, replay.limits
            n_draws = 1
        if not (np.all(masks[:, 0] == free) and masks[:, -1].all() and np.all(spent <= limits)):
            raise ValueError(f"{identifier} {name}: failed replay boundaries")
        scores, losses = scorer.score(masks, pool=pool)
        if not (np.isfinite(scores).all() and np.isfinite(losses).all()
                and np.allclose(scores[:, -1], full) and np.allclose(losses[:, -1], full_loss)):
            raise ValueError(f"{identifier} {name}: invalid replay score or full-budget endpoint")
        mean_score, mean_loss = scores.mean(axis=0), losses.mean(axis=0)
        mean_rows = masks.sum(axis=-1).mean(axis=0)
        for k, pct in enumerate(PERCENTAGES):
            curves.append(dict(**identifier, strategy=name, budget=pct, rows=len(free),
                               training_requests=n_training, full_requests=plan.n_requests,
                               free_rows=int(free.sum()), limit=limits[k], spent=spent[k],
                               augmented_rows=mean_rows[k], draws=n_draws,
                               baseline=float(base), baseline_loss=float(base_loss),
                               full=float(full), full_loss=float(full_loss),
                               score=mean_score[k], loss=mean_loss[k]))
        for q, value in enumerate(quintiles(predicted, scorer.row_gain, eligible), 1):
            gains.append(dict(**identifier, strategy=name, quintile=q,
                              eligible_rows=int(eligible.sum()), gain=value))
    return curves, gains


def replay_dataset(panel, dataset, workspace, *, extra=None, pool=None):
    """Reuse random permutations across providers with the same request incidence."""
    curves, rankings = [], []
    task = panel.datasets[dataset]
    with open_arrays(workspace, panel, dataset) as a:
        scores = dict(_selector_scores(workspace, panel, dataset, a, extra))
        start = 0
        for f in FOLDS:
            y = a[f"truth{f}"]
            region = slice(start, start + len(y))
            start += len(y)
            length = a[f"length{f}"]
            variance = float(a[f"variance{f}"]) if task == "regression" else None
            positive = int(a["positive"]) if task == "binary_classification" else None
            base = [a[f"base{m}_{f}"] for m in range(len(panel.models))]
            for view in VIEWS:
                groups = {}
                for j in range(len(panel.providers)):
                    group = int(a[f"group_{view}_{f}_{j}"])
                    groups.setdefault(group, []).append(j)
                seed = int(digest([SEED, dataset, f, view])[:8], 16)
                for group, providers in groups.items():
                    plan = RequestPlan.from_rows(a[f"keys{group}"])
                    n_training = int(a[f"train{group}"])
                    random = _random_replay(plan, seed)
                    for m, predictor in enumerate(panel.models):
                        ordered = {}
                        for j in providers:
                            augmented = a[f"arm_{view}_{m}_{f}_{j}"]
                            scorer = FoldScorer(y, base[m], augmented, positive_index=positive,
                                                variance=variance)
                            rules = {"length": length}
                            if scorer.uncertainty is not None:
                                rules["uncertainty"] = scorer.uncertainty
                            rules.update({k: v[region] for k, v in scores[view, m].items()})
                            ids = dict(dataset_id=dataset, task_type=task, model_id=predictor,
                                       provider=panel.providers[j], view=view, outer_fold=f)
                            values, bins = _records(ids, scorer, rules, plan, n_training,
                                                    random, seed, ordered, pool)
                            curves.extend(values)
                            rankings.extend(bins)
                    del random
    return {"budget_folds": pd.DataFrame(curves), "ranking_folds": pd.DataFrame(rankings)}


def _dataset_summary(curves):
    cells = ["dataset_id", "task_type", "view", "model_id", "provider", "outer_fold", "budget"]
    random = curves.loc[curves.strategy.eq("random"), [*cells, "score", "loss"]]
    data = curves.merge(random.rename(columns={"score": "random_score", "loss": "random_loss"}),
                        on=cells, how="left", validate="many_to_one")
    if data.random_score.isna().any():
        raise ValueError("Missing paired random run")
    data["gain"] = data.score - data.baseline
    data["over_random"] = data.score - data.random_score
    data["loss_reduction"] = data.baseline_loss - data.loss
    data["loss_over_random"] = data.random_loss - data.loss
    # Provider and predictor panels are complete. Average over those and folds
    # before resampling datasets, never individual rows or policies.
    dimensions = ["dataset_id", "task_type", "view", "strategy", "budget"]
    measures = ["gain", "over_random", "loss_reduction", "loss_over_random",
                "baseline", "full", "score", "training_requests", "full_requests", "spent"]
    grouped = data.groupby(dimensions, observed=True)[measures].mean().reset_index()
    grouped["family"] = grouped.task_type.map(task_family)
    grouped["total_saving"] = ((grouped.full_requests - grouped.spent)
                                / (grouped.training_requests + grouped.full_requests))
    grouped["new_saving"] = (grouped.full_requests - grouped.spent) / grouped.full_requests
    return grouped


def summarise(curves, rankings):
    """Within-task paired estimates and descriptive dataset bootstrap intervals."""
    data = _dataset_summary(curves)
    summary = []
    for key, frame in data.groupby(["family", "view", "strategy", "budget"], observed=True):
        family, view, strategy, pct = key
        ordered = frame.sort_values("dataset_id")
        row = dict(family=family, view=view, strategy=strategy, budget=pct, datasets=len(frame))
        indices = np.random.default_rng(SEED).integers(len(frame), size=(N_RESAMPLES, len(frame)))
        for metric in ("gain", "over_random", "loss_reduction", "loss_over_random"):
            values = ordered[metric].to_numpy(float)
            row[metric] = values.mean()
            low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
            row[f"{metric}_low"], row[f"{metric}_high"] = low, high
        for metric in ("total_saving", "new_saving", "score", "baseline", "full"):
            row[metric] = ordered[metric].mean()
        gap = row["full"] - row["baseline"]
        row["gain_retained"] = row["gain"] / gap if gap > 0 else np.nan
        summary.append(row)
    bins = rankings.copy()
    bins["family"] = bins.task_type.map(task_family)
    keys = ["dataset_id", "family", "view", "strategy", "quintile"]
    bins["weighted_gain"] = bins.gain * bins.eligible_rows
    means = bins.groupby(keys, observed=True)[["eligible_rows", "weighted_gain"]].sum()
    bins = (means.weighted_gain / means.eligible_rows).rename("gain").reset_index()
    return {"dataset_curves": data, "budget_summary": pd.DataFrame(summary),
            "dataset_quintiles": bins}
