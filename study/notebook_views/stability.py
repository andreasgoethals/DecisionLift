"""A2 separates changes in meaning, presentation effects and averaging skill."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from decisionlift.reporting import layout, style
from study.notebook_views.decision_diagnostics import (
    _models,
    dataset_rows,
    distribution,
    distribution_key,
    model_ticks,
    row_guides,
)

FACTORS = (("wording", "Wording"), ("field_order", "Field order"), ("option_order", "Option order"))
MODE_MARKERS = {"per_column": "o", "joint": "s"}
MODE_NAMES = {"per_column": "Per-column requests", "joint": "Joint requests"}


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


def meaning_figure(profile):
    """Wording sensitivity, the fraction eligible for testing and conditional meaning following."""
    if profile.empty:
        return
    names = profile.component.tolist()
    n_word = int(profile.wording_total.iloc[0])
    n_swap = int(profile.following_total.iloc[0])
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=style.SYNTH_FINGERPRINT_SIZE)
    fig.suptitle("Does a stable answer follow a change in meaning?", x=.01, ha="left")
    panels = [("wording", "Rewording", "Excess TV × 100"),
              ("informative", "Distinguishable", "Requests (%)"),
              ("following", "Follows reversal", "Conditional rate (%)")]
    for ax, (metric, title, xlabel), color in zip(axes, panels, style.A2_DIAGNOSTIC_COLORS, strict=True):
        ax.set_title(title, fontsize=8.5, loc="left", fontweight="semibold")
        for i, row in profile.reset_index(drop=True).iterrows():
            if i % 2 == 0:
                ax.axhspan(i - .5, i + .5, color=style.ROW_BAND, linewidth=0, zorder=-2)
            value, lo, hi = (100 * row[metric + tail] for tail in ("", "_lo", "_hi"))
            complete = row[metric + "_n"] == row[metric + "_total"]
            if complete:
                ax.hlines(i, lo, hi, color=color, lw=1.1)
            if np.isfinite(value):
                ax.scatter(value, i, s=17, facecolor=color if complete else "white",
                           edgecolor=color, lw=.95, zorder=3)
            if metric == "following" and not complete:
                ax.text(1.02, i, f"{int(row.following_n)}/{n_swap}", fontsize=7, va="center",
                        color=style.TEXT_COLOR, transform=ax.get_yaxis_transform())
        if metric == "wording":
            ax.set_xlim(min(0, 104 * profile.wording_lo.min()), max(.1, 104 * profile.wording_hi.max()))
        else:
            ax.set_xlim(-4, 104)
            ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.tick_params(axis="both", labelsize=7, length=0)
        layout.light_grid(ax)
    _model_axis(axes[0], names)
    fig.supxlabel("Filled dots show means with 95% intervals. Open dots use only the indicated datasets.", fontsize=8)
    caption = (
        f"Rewording changes are measured against unchanged replay for joint requests on {n_word} datasets. "
        f"The reversal test uses both request types on {n_swap} binary and regression datasets. "
        "It counts a request when reversing the original probabilities moves them by at least 0.10 in "
        "total variation. A response closer to the reversed distribution earns one point and a tie earns "
        "half. Points average datasets equally. Lines show 95% intervals from 2,000 dataset resamples. "
        "Open points average only the indicated datasets with informative requests."
    )
    return fig, "wording_and_meaning", caption


def _datasets_per_factor(summary):
    return {f: int(summary.loc[summary.factor.eq(f), "datasets"].max()) if summary.factor.eq(f).any() else 0
            for f, _ in FACTORS}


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


def excess_change_figure(summary, *, order=None, replay_max=None):
    """Compare equivalent changes within mode, including any effects below the replay baseline."""
    if summary.empty:
        return
    names = [p for p in (list(order) if order else stability_order(summary)) if p in set(summary.provider)]
    counts = _datasets_per_factor(summary)
    factors = [(f, label) for f, label in FACTORS if counts[f]]
    fig, grid = plt.subplots(1, len(factors), sharey=True, squeeze=False, figsize=style.SYNTH_MAP_SIZE)
    axes = grid[0]
    fig.suptitle("How much probability moves when the meaning stays the same?", x=.01, ha="left")
    for ax, (factor, label) in zip(axes, factors, strict=True):
        frame = summary[summary.factor.eq(factor)]
        modes = [m for m in ("per_column", "joint") if frame["mode"].eq(m).any()]
        row_guides(ax, len(names))
        for mode in modes:
            rows = frame[frame["mode"].eq(mode)].set_index("provider").reindex(names)
            offset = {"per_column": -0.17, "joint": 0.17}[mode] if len(modes) > 1 else 0
            y = np.arange(len(names)) + offset
            color = style.MODE_COLORS[mode]
            ax.hlines(y, rows.ci_low, rows.ci_high, color=color, lw=1.0, alpha=0.8, zorder=2)
            ax.scatter(rows["mean"], y, s=14, marker=MODE_MARKERS[mode], color=color, linewidths=0, zorder=3)
        _effect_scale(ax, frame, asymmetric=True)
        ax.axvline(0, color=style.MEDIAN_COLOR, lw=0.8)
        ax.set_title(f"{label}\n{counts[factor]} datasets", fontsize=8.5)
    _model_axis(axes[0], names)
    for ax in axes:
        ax.set_xlabel("TV above repeats", fontsize=8)
    fig.legend(handles=[Line2D([], [], ls="-", marker=MODE_MARKERS[m], ms=4, lw=1.0, color=style.MODE_COLORS[m],
                               label=MODE_NAMES[m]) for m in ("per_column", "joint")]
               + [Line2D([], [], color=style.MEDIAN_COLOR, lw=0.8, label="Mean and 95% interval")],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    yield fig, "excess_change", (
        "Each point gives the average total variation distance after a presentation change, less the mean "
        "distance from the same original to its two unchanged repeats. The tests use three alternative wordings, "
        "reversed field order where at least two fields contain text, and reversed options on multiclass tasks "
        "with probabilities realigned to the original classes. Datasets count equally. Lines show 95% intervals "
        "from 2,000 dataset resamples. The horizontal scales differ by factor." + _replay_sentence(replay_max)
    )


def _effect_scale(ax, rows, *, asymmetric):
    """Show the whole interval, even if repeat noise exceeds the intervention effect."""
    data = rows[["mean", "ci_low", "ci_high"]].to_numpy(float).ravel()
    data = data[np.isfinite(data)]
    if not len(data):
        return
    low, high = min(0, data.min()), max(0, data.max())
    pad = max(high - low, .01) * .075
    if asymmetric:
        ax.set_xlim(low - pad, high + pad)
    else:
        bound = max(abs(low), high) + pad
        ax.set_xlim(-bound, bound)
    ax.locator_params(axis="x", nbins=4)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1 if high - low <= .04 else 0))
    ax.tick_params(axis="x", labelsize=7.5)


def sensitivity_by_dataset(flips, *, mode="joint", replay_max=None):
    """Show the range of top-answer changes without 16 overlapping dots per cell."""
    from study.notebook_views.study import _ordered_datasets

    if flips.empty:
        return
    factors = [(f, label) for f, label in FACTORS if flips.factor.eq(f).any()]
    datasets, tasks, catalog = _ordered_datasets(flips.dataset.unique())
    fig, grid = plt.subplots(1, len(factors), sharey=True, sharex=True, squeeze=False, figsize=style.SYNTH_DATASET_SIZE)
    axes = grid[0]
    fig.suptitle("How often does the top answer change?", x=.01, ha="left")
    top = float(np.nanmax(flips.flip_rate)) if flips.flip_rate.notna().any() else 0.1
    for ax, (factor, label) in zip(axes, factors, strict=True):
        frame = flips[flips.factor.eq(factor)]
        row_guides(ax, len(datasets))
        for i, dataset in enumerate(datasets):
            rows = frame[frame.dataset.eq(dataset)].dropna(subset=["flip_rate"])
            if rows.empty:
                ax.text(.5, i, "—", va="center", ha="center", fontsize=8,
                        transform=ax.get_yaxis_transform(), color=style.REMOVED_COLOR)
            else:
                distribution(ax, i, rows.flip_rate)
        n = frame.dropna(subset=["flip_rate"]).dataset.nunique()
        ax.set_title(f"{label}  ·  {n} datasets", fontsize=8.5)
        ax.set_xlim(-.03 * max(top, .01), max(.01, top * 1.05))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="x", labelsize=7.5)
        layout.task_rules(ax, tasks)
    dataset_rows(axes[0], [catalog[d] for d in datasets], tasks)
    for ax in axes:
        ax.set_xlabel("Top answer changed", fontsize=8)
    handles = distribution_key("models") + [Line2D([], [], color=style.REMOVED_COLOR, label="No estimate")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=7.5)
    yield fig, "sensitivity_by_dataset", (
        f"Each row summarises {flips.provider.nunique()} models on {MODE_NAMES[mode].lower()}. A change means a different most likely class or "
        "regression level on the same request. Wording averages three rephrasings. Field order requires "
        "at least two nonempty fields. Option order applies only to multiclass tasks. A dash marks an "
        "inapplicable or unavailable comparison."
        + (" All unchanged repeats gave the same probabilities." if replay_max == 0 else "")
    )


def _margin(ax, rows, names):
    """Keep the corrected p-values next to the relevant estimates and the posterior in the report."""
    rows = rows.set_index("provider").reindex(names)
    for i, value in enumerate(rows.p_holm):
        if np.isfinite(value):
            ax.text(.5, i, f"{value:.3f}" if value >= .001 else "<.001", va="center", ha="center",
                    fontsize=7.5, color=style.MEDIAN_COLOR, transform=ax.get_yaxis_transform())
    ax.set_title("Holm p", loc="center", fontsize=7.5)
    ax.set_axis_off()


def averaging_skill_forest(summary, by_dataset, *, order=None, tests=None):
    """Equal-dataset reduction in loss, with the original presentation as the baseline."""
    if summary.empty:
        return
    names = [n for n in (list(order) if order else _models(summary.provider)) if n in set(summary.provider)]
    counts = _datasets_per_factor(summary)
    factors = [(f, label) for f, label in FACTORS if counts[f]]
    ratios = ([1, .30] if tests is not None else [1]) * len(factors)
    fig, grid = plt.subplots(1, len(ratios), sharey=True, squeeze=False, figsize=style.SYNTH_MAP_SIZE,
                             gridspec_kw={"width_ratios": ratios})
    axes = grid[0]
    panels = axes[::2] if tests is not None else axes
    y = np.arange(len(names))
    fig.suptitle("Does averaging answers reduce loss on the same requests?", x=.01, ha="left")
    for k, (ax, (factor, label)) in enumerate(zip(panels, factors, strict=True)):
        rows = summary[summary.factor.eq(factor)].set_index("provider").reindex(names)
        row_guides(ax, len(names))
        ax.hlines(y, rows.ci_low, rows.ci_high, color=style.MEDIAN_COLOR, lw=1.15, zorder=3)
        ax.scatter(rows["mean"], y, s=18, marker="D", color=style.A2_DIAGNOSTIC_COLORS[0], linewidths=0, zorder=4)
        ax.axvline(0, color=style.WINDOW_COLOR, ls="--", lw=.9, zorder=2)
        _effect_scale(ax, rows, asymmetric=False)
        ax.set_title(f"{label}\n{counts[factor]} datasets", fontsize=8.5)
        if tests is not None:
            _margin(axes[2 * k + 1], tests[tests.factor.eq(factor)], names)
    _model_axis(axes[0], names)
    fig.supxlabel("Mean relative loss reduction and 95% interval   ·   Positive values favour averaging", fontsize=8)
    margin = (" Holm p adjusts paired Wilcoxon tests across models within each factor." if tests is not None else "")
    yield fig, "averaging_skill", (
        "For each dataset we divide the loss from the averaged probabilities by the loss from the original "
        "presentation and subtract the ratio from one. Classification uses log loss and regression uses the "
        "ranked probability score. We average four wordings or both orderings on matched joint requests. "
        "Diamonds give the mean across datasets. Lines show 95% intervals from 2,000 dataset resamples." + margin
    )


WORDING_SERIES = (("single_tv", "Single wordings", style.TOTAL_COLOR, "s"),
                  ("averaged_tv", "Pairs of wordings", style.A2_DIAGNOSTIC_COLORS[0], "D"))
MODES = (("per_column", "Separate text fields"), ("joint", "All text fields together"))


def wording_averaging_figure(summary, *, order=None):
    """Per model: single-wording distance and the distance between averages of two wordings."""
    if summary.empty:
        return
    names = list(order) if order else list(
        summary[summary["mode"].eq("joint")].sort_values("single_tv", ascending=False).provider)
    names = [n for n in names if n in set(summary.provider)]
    names += [n for n in _models(summary.provider) if n not in names]
    fig, axes = plt.subplots(1, 2, sharey=True, sharex=True,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.3 + 0.2 * len(names))))
    fig.suptitle("Does averaging reduce sensitivity to wording?", x=.01, ha="left")
    for ax, (mode, title) in zip(axes, MODES, strict=True):
        frame = summary[summary["mode"].eq(mode)].set_index("provider").reindex(names)
        row_guides(ax, len(names))
        ax.hlines(np.arange(len(names)), frame.averaged_tv, frame.single_tv, color=style.MISSING_COLOR, lw=1.2)
        for column, _, color, marker in WORDING_SERIES:
            ax.scatter(frame[column], np.arange(len(names)), s=15, color=color, marker=marker, zorder=3,
                       linewidths=0)
        ax.set_title(title, fontsize=8.5)
        layout.light_grid(ax)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Mean total variation between answers", fontsize=8)
    values = summary[["single_tv", "averaged_tv"]].to_numpy(float)
    axes[0].set_xlim(0, max(.01, float(np.nanmax(values)) * 1.08) if np.isfinite(values).any() else 1)
    _model_axis(axes[0], names)
    axes[1].tick_params(axis="y", length=0)
    fig.legend(handles=[Line2D([], [], ls="none", marker=m, ms=4, color=c, label=label)
                        for _, label, c, m in WORDING_SERIES],
               loc="outside lower center", ncol=2, frameon=False, fontsize=7.5)
    replay = summary["replay_tv"].max() if "replay_tv" in summary else np.nan
    yield fig, "wording_averaging", (
        "Squares give the mean distance between individual answers from two pairs of wordings. The first pair "
        "contains the original question and the first paraphrase. The second contains the other two paraphrases. "
        "Diamonds give the distance between the two pair averages. Datasets have equal weight."
        + (" All unchanged repeats gave the same probabilities." if replay == 0 else "")
    )
