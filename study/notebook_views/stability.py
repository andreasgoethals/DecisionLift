"""A2 separates changes in meaning, presentation effects and averaging skill."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import (
    _models,
    model_ticks,
    row_guides,
)


def _model_axis(ax, names):
    model_ticks(ax, names)
    ax.set_ylim(len(names) - 0.5, -0.5)


def meaning_profile(tables, roster):
    """Keep the original denominators of the two A2 interventions, including undefined cells."""
    if any(" A2/" in change for change in tables.get("_stale", [])):
        raise ValueError("Collect the current score records before comparing the two A2 interventions")
    data = tables["per_dataset"]
    a2 = data.loc[data.evaluation.eq("A2") & data.component.isin(roster)]
    swap = a2.loc[a2.arm.eq("meaning_swap") & a2.variant.eq("all_requests")]
    rate = "meaning_following_rate"
    metrics = [rate, "informative_rate", "informative_requests", "measured"]
    if swap.empty:
        return pd.DataFrame()
    cells = swap.loc[swap.metric.isin(metrics)].pivot(
        index=["component", "dataset"], columns="metric", values="value"
    )
    wording = a2.loc[a2.arm.eq("stability/wording") & a2.variant.eq("joint") & a2.metric.eq("excess_tv")]
    distances = wording.pivot(index="component", columns="dataset", values="value")
    expected = {item["id"] for item in tables.get("_sources", {}).get("datasets", [])}
    if (set(cells.index.get_level_values("component")) != set(roster) or set(distances.index) != set(roster)
            or (expected and set(distances.columns) != expected)
            or not set(metrics).issubset(cells) or not np.isfinite(distances.to_numpy()).all()
            or not set(cells.index.get_level_values("dataset")).issubset(distances.columns)
            or not np.isfinite(cells[["measured", "informative_requests"]].to_numpy()).all()
            or (cells.measured <= 0).any() or not np.allclose(
                cells.informative_rate, cells.informative_requests / cells.measured)
            or not cells[rate].notna().equals(cells.informative_requests.gt(0))
            or not cells[rate].dropna().between(0, 1).all()):
        raise ValueError("Incomplete A2 release or inconsistent reversal denominators")
    eligible = cells.informative_rate.unstack("dataset")
    following = cells[rate].unstack("dataset")
    if eligible.isna().any().any() or not eligible.stack().between(0, 1).all():
        raise ValueError("Each model needs a reversal record for every eligible dataset")
    # Resample whole datasets with identical draws for all models on the same panel.
    # No interval or full-panel estimate is imputed for a partial panel.
    profile = pd.DataFrame(index=distances.index)
    for metric, matrix in (("wording", distances), ("informative", eligible), ("following", following)):
        matrix = matrix.reindex(profile.index)
        profile[metric] = matrix.mean(axis=1)
        profile[metric + "_n"] = matrix.count(axis=1)
        k = matrix.shape[1]
        profile[metric + "_total"] = k
        draws = np.random.default_rng(0).integers(k, size=(2000, k))
        estimates = matrix.to_numpy(dtype=float, na_value=np.nan)[:, draws].mean(axis=-1)
        profile[metric + "_lo"], profile[metric + "_hi"] = np.quantile(estimates, [.025, .975], axis=1)
    return profile.sort_values("wording", ascending=False, kind="stable").reset_index()


def _replay_sentence(replay_max):
    if replay_max is None or not np.isfinite(replay_max):
        return ""
    if replay_max == 0:
        return (" Every unchanged replay reproduced the original probabilities exactly (replay distance 0 for every "
                "model and dataset), so the excess equals the raw change.")
    return f" The largest mean replay distance of any model and dataset is {replay_max:.4f}."


def stability_order(summary, factor="wording", mode="joint"):
    """Models ordered by their equal-dataset mean change for one factor and mode (largest first)."""
    rows = summary[summary.factor.eq(factor) & summary["mode"].eq(mode)].sort_values("mean", ascending=False)
    rest = [p for p in _models(summary.provider) if p not in set(rows.provider)]
    return [*rows.provider, *rest]


PANELS = {"wording": "New wording", "field_order": "New field order", "option_order": "New option order"}


def presentation_and_meaning(summary, profile, *, order=None, replay_max=None):
    """The three edits that keep the meaning beside the one that reverses it, for joint requests."""
    if summary.empty or profile.empty:
        return
    joint = summary[summary["mode"].eq("joint")]
    names = [p for p in (list(order) if order is not None else stability_order(summary)) if p in set(joint.provider)]
    counts = {f: int(joint.loc[joint.factor.eq(f), "datasets"].max()) for f in PANELS if joint.factor.eq(f).any()}
    meaning = profile.set_index("component").loc[names]
    fig, axes = plt.subplots(1, len(counts) + 1, sharey=True, figsize=(style.PAPER_SPAN, 1.25 + .175 * len(names)))
    y = np.arange(len(names))
    limit = joint.ci_high.max() * 1.04
    for ax, factor in zip(axes, counts):
        rows = joint[joint.factor.eq(factor)].set_index("provider").loc[names]
        row_guides(ax, len(names))
        ax.hlines(y, rows.ci_low, rows.ci_high, color=style.WINDOW_COLOR, lw=1.1, alpha=.75, zorder=2)
        ax.scatter(rows["mean"], y, s=18, color=style.WINDOW_COLOR, edgecolors="white", linewidths=.4, zorder=3)
        ax.set_xlim(min(0, joint.ci_low.min() * 1.04), limit)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.locator_params(axis="x", nbins=4)
        ax.set_title(f"{PANELS[factor]}\n{counts[factor]} datasets", fontsize=8)
        ax.set_xlabel("Probability moved", fontsize=7.5)
    ax = axes[-1]
    row_guides(ax, len(names))
    total = int(meaning.following_total.iloc[0])
    complete = meaning.following_n.eq(meaning.following_total).to_numpy()
    ax.axvline(.5, color=style.MEDIAN_COLOR, lw=.8, ls=":", zorder=1)
    ax.hlines(y[complete], meaning.following_lo[complete], meaning.following_hi[complete], color=style.ANSWER_COLOR,
              lw=1.1, alpha=.75, zorder=2)
    ax.scatter(meaning.following, y, s=18, zorder=3, linewidths=.9, edgecolors=style.ANSWER_COLOR,
               facecolors=np.where(complete, style.ANSWER_COLOR, "white"))
    for i, share in enumerate(meaning.informative):
        ax.text(1.06, i, f"{share:.0%}", transform=ax.get_yaxis_transform(), fontsize=7, va="center",
                color=style.TOTAL_COLOR)
    ax.text(1.06, 1.01, "Tested", transform=ax.transAxes, fontsize=7, va="bottom", color=style.TOTAL_COLOR)
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, .5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(f"Reversed options\n{total} datasets", fontsize=8)
    ax.set_xlabel("Answers that follow", fontsize=7.5)
    for ax in axes:
        ax.tick_params(axis="both", labelsize=7, length=0)
        layout.light_grid(ax)
    for ax, text in ((axes[0], "Same meaning"), (axes[-1], "Opposite meaning")):
        ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(0, 25), textcoords="offset points",
                    fontsize=8, color=style.TOTAL_COLOR, va="bottom")
    _model_axis(axes[0], names)
    yield fig, "presentation_and_meaning", (
        "The first three panels give the total variation distance between the answers to an original joint "
        "request and to a version with the same meaning, less the distance between unchanged repeats. They use "
        "three other wordings, reversed field order where at least two fields contain text and reversed options "
        "on multiclass tasks. In the last panel the option meanings are reversed on binary and regression tasks. "
        "It gives the share of answers that move with the meaning, where a tie counts as half and the dotted "
        "line marks no preference. A request is tested only if a reversal would move at least 0.10 of its "
        "probability. The right-hand column gives the share tested over both request types. Datasets count "
        "equally and lines show 95% intervals from resampling datasets. Open points lack a tested request on "
        "at least one dataset." + _replay_sentence(replay_max))


MODES = (("per_column", "Separate text fields"), ("joint", "All text fields together"))
