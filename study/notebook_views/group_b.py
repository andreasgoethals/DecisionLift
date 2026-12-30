"""Group B figures (B1, B2, B6, B5), drawn at final A4 width from the per-experiment exports.

Every generator yields ``(figure, name, caption)`` and yields nothing for an empty table, so
the notebooks show a waiting state instead of an empty figure. Gains are "arm minus the same
predictor's no-text baseline" in the fixed headline metric; raw gains stay within one task
family (classification: ROC-AUC/macro AUC, N = 9; regression: R², N = 9) in separate panels,
and only the headroom share pools all 18 datasets. Colour marks the compared input or the direction of a gain. Tables come from
`study.group_b_views`; B6 lives in `when_text_helps`, the synthesis in
`group_b_synthesis`.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from decisionlift.evaluations.common.gains import TIE_TOLERANCE
from decisionlift.reporting import layout, style
from study import notebook_views as paper

PREDICTORS = paper.MAIN_PREDICTORS
MARKERS = paper.PREDICTOR_MARKERS
NATIVE_MARKER = "*"
FAMILY_LABELS = {
    "decision/joint/median": "Decision, joint (median model)",
    "decision/per_column/median": "Decision, per column (median model)",
    "decision/both/median": "Decision, both (median model)",
    "decision+frozen/both/median": "Decision both + E5-small (median model)",
    "baseline": "No text (same predictor)",
}
ENCODER_NAMES = {"e5_small_v2": "E5-small", "e5_large_v2": "E5-large",
                 "qwen3_embedding_0_6b": "Qwen3-Emb-0.6B", "e5_small_v2_tar": "TAR E5-small"}
TASK_UNITS = {"classification": "ΔAUC", "regression": "ΔR²"}



def _scope(text):
    """per_column32 -> per-column PCA32; joint64 -> joint PCA64; per_column -> per column."""
    for key, words in (("per_column", "per-column"), ("joint", "joint")):
        if text.startswith(key):
            rest = text[len(key):]
            return f"{words} PCA{rest}" if rest else words.replace("-", " ")
    return text


def _label(representation: str) -> str:
    if representation in FAMILY_LABELS:
        return FAMILY_LABELS[representation]
    parts = representation.split("/")
    if parts[0] == "frozen":
        return f"{ENCODER_NAMES.get(parts[1], parts[1])}, {_scope(parts[2])}"
    if parts[0] == "tar":
        return f"{ENCODER_NAMES.get(parts[1], 'TAR ' + parts[1])}, {_scope(parts[2])}"
    if parts[0] in {"decision+frozen", "decision+tar"} and len(parts) in (3, 4):
        tar = parts[0] == "decision+tar"
        encoder = parts[2] if len(parts) == 4 else ("e5_small_v2_tar" if tar else "e5_small_v2")
        encoder = ENCODER_NAMES.get(encoder, ("TAR " if tar else "") + encoder)
        provider = "median model" if parts[-1] == "median" else style.DECISION_SHORT.get(parts[-1], parts[-1])
        return f"Decision {parts[1]} + {encoder} ({provider})"
    if parts[0] == "probe":
        return f"Classifier on {ENCODER_NAMES.get(parts[1], parts[1])}, {parts[2].replace('_', ' ')}"
    if parts[0] == "native":
        return f"{style.PREDICTOR_LABELS.get(parts[1], parts[1])} (native text)"
    if parts[0] == "decision" and len(parts) == 3:
        return f"{style.DECISION_SHORT.get(parts[2], parts[2])}, {parts[1].replace('_', ' ')}"
    return representation


def arm_label(arm):
    """Short labels for narrow comparison panels. Table keys retain exact identities."""
    return {
        "decision/joint/median": "Joint answer",
        "decision/per_column/median": "Separate answers",
        "decision/both/median": "Both views",
        "decision+frozen/both/median": "Both + E5-small",
        "decision+tar/both/median": "Both + TAR",
        "structured": "Without availability flags",
        "baseline": "Structured baseline",
    }.get(arm, _label(arm).replace("Classifier on ", "Probe · ").replace("per-column PCA32", "per field")
          .replace("per column", "per field").replace("joint PCA64", "joint").replace(" (native text)", ""))


def color_of(representation: str) -> str:
    """Colour = representation: decision view, encoder, label-trained route, native system."""
    parts = representation.split("/")
    if parts[0] == "decision" and len(parts) > 1:
        return style.MODE_COLORS.get(parts[1], style.MEDIAN_COLOR)
    if parts[0] == "decision+tar":
        return style.DECISION_TAR_COLOR
    if parts[0] == "decision+frozen":
        return style.DECISION_EMBEDDING_COLOR
    if parts[0] == "frozen":
        return style.EMBEDDING_COLORS.get(parts[1], style.MEDIAN_COLOR)
    if parts[0] == "tar":
        return style.TAR_COLOR
    if parts[0] == "probe":
        return style.PROBE_COLOR
    if parts[0] == "native":
        return style.NATIVE_COLORS.get(parts[1], style.MEDIAN_COLOR)
    if parts[0] == "baseline":
        return style.NON_TEXT_COLOR
    return style.MEDIAN_COLOR


#: Label-trained arms are also told apart by line and marker (PROBE_COLOR is close to E5-small).
LINESTYLES = {"probe": "--", "tar": ":"}
ARM_MARKERS = {"probe": "s", "tar": "^", "frozen": "D"}


def line_of(representation):
    return LINESTYLES.get(representation.split("/")[0], "-")


def marker_of(representation):
    return ARM_MARKERS.get(representation.split("/")[0], "o")


def predictor_handles(models):
    handles = [Line2D([], [], ls="none", marker=MARKERS.get(m, NATIVE_MARKER), ms=4, mfc="none",
                      mec=style.PREDICTOR_INK, label=style.PREDICTOR_LABELS.get(m, m))
               for m in models if m != "native"]
    if "native" in models:
        handles.append(Line2D([], [], ls="none", marker=NATIVE_MARKER, ms=5, color=style.PREDICTOR_INK,
                              label="Native system (vs median no-text)"))
    return handles


def ordered_datasets(dataset_ids):
    """(ids, tasks, names) in the project-wide task order (catalog order within a task)."""
    from study.notebook_views.study import _ordered_datasets

    return _ordered_datasets(dataset_ids)


def _family_layout(data, *, row_height=0.19, extra=1.1, ncols=1, sharex=False):
    """One panel column per task family, rows = that family's datasets in catalog order."""
    ids, tasks, names = ordered_datasets(set(data.dataset_id))
    families = [f for f in style.TASK_FAMILIES
                if any((t == "regression") == (f == "regression") for t in tasks)]
    rows = {f: [(d, t) for d, t in zip(ids, tasks) if (t == "regression") == (f == "regression")]
            for f in families}
    height = min(style.MAX_HEIGHT, extra + row_height * max(len(r) for r in rows.values()))
    fig, axes = plt.subplots(1, len(families) * ncols, figsize=(style.WIDTH_FULL, height),
                             layout="constrained", squeeze=False, sharex=sharex)
    return fig, axes[0], families, rows, names


def _dataset_rows(ax, rows, names, *, labels=True):
    if labels:
        layout.dataset_axis(ax, [names.get(d, d) for d, _ in rows], [t for _, t in rows], fontsize=7)
    else:  # a panel sharing rows with a labelled one: same limits and rules, no labels
        ax.set_ylim(len(rows) - 0.5, -0.5)
        layout.task_rules(ax, [t for _, t in rows])
        ax.tick_params(axis="y", labelleft=False, length=0)


def _zero(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=style.MEDIAN_COLOR, lw=0.7, zorder=1)


def _count_range(values):
    low, high = int(values.min()), int(values.max())
    return str(low) if low == high else f"{low}–{high}"


def _family_title(ax, family, n, *, letter="", note="", wrap=False):
    unit = TASK_UNITS[family]
    prefix = f"{letter}  " if letter else ""
    gap = "\n" if wrap else " "
    ax.set_title(f"{prefix}{'Classification' if family == 'classification' else 'Regression'}{gap}"
                 f"({unit}, {n} datasets){note}", loc="left", fontsize=8)


def corner_note(ax, text, *, loc="upper right"):
    """Small grey annotation inside the axes (counts, units); never data."""
    x, ha = (0.99, "right") if "right" in loc else (0.01, "left")
    y, va = (0.99, "top") if "upper" in loc else (0.01, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=6.5, color=style.MEDIAN_COLOR,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)


LETTERS = "abcdefghijklmnop"


def shade_rows(ax, n, *, start=1):
    """Faint band behind every other row of a categorical y axis (reading aid only)."""
    for i in range(start, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=style.FAINT_COLOR, lw=0, zorder=0)


def decision_ticks(ax, providers, *, axis="y", fontsize=7.5):
    """Model names identify rows. Keep colour free for gains and comparisons."""
    labels = [style.DECISION_SHORT.get(p, p) for p in providers]
    if axis == "y":
        ax.set_yticks(range(len(providers)), labels, fontsize=fontsize, color=style.PREDICTOR_INK)
    else:
        ax.set_xticks(range(len(providers)), labels, fontsize=fontsize, rotation=50, ha="right")


def _dataset_labels(ax, order, names, *, show=True):
    ax.set_yticks(range(len(order)), [names.get(d, d) for d in order], fontsize=7.5)
    ax.set_ylim(len(order) - .5, -.5)
    ax.tick_params(axis="y", labelleft=show, length=0)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines["left"].set_visible(False)


def _gain_color(value, tolerance=0.0):
    """The sign is always readable from position as well as colour."""
    if abs(value) <= tolerance:
        return style.PREDICTOR_INK
    return style.MODE_COLORS["both"] if value > 0 else style.MODE_COLORS["joint"]


def _side_value(ax, y, value, *, fmt="+.3f", color=style.PREDICTOR_INK):
    label = format(value, fmt).replace("-", "−") if np.isfinite(value) else "–"
    if fmt == "+.3f" and abs(value) < .0005:
        label = "≈0" if value else "0"
    ax.text(1.025, y, label,
            transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.2, color=color)


def _matrix(ax, table, *, limit, fmt=".2f", cmap=style.EFFECT_CMAP, vmin=None, shade=None):
    """Values stay legible if a single extreme estimate saturates the colour range."""
    vmin = -limit if vmin is None else vmin
    shade = table if shade is None else shade
    if shade.shape != table.shape:
        raise ValueError("Matrix annotations and colours need the same shape")
    image = ax.imshow(shade, aspect="auto", cmap=cmap, vmin=vmin, vmax=limit)
    for (i, j), v in np.ndenumerate(table):
        if not np.isfinite(v):
            ax.text(j, i, "×", ha="center", va="center", color=style.PREDICTOR_INK, fontsize=7)
            continue
        colour_value = shade[i, j]
        rgb = image.cmap(image.norm(colour_value))[:3] if np.isfinite(colour_value) else (1, 1, 1)
        brightness = np.dot(rgb, [.2126, .7152, .0722])
        text = format(v, fmt).replace("-", "−")
        ax.text(j, i, text, ha="center", va="center", fontsize=7.3,
                color=style.BACKGROUND_COLOR if brightness < .52 else style.TEXT_COLOR)
    ax.tick_params(length=0, labelsize=7.2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def record_exports(exports, cohort):
    """Keep provenance available in the complete report without crowding the first result."""
    from pathlib import Path

    from decisionlift.reporting.notebook_report import record

    record(cohort, "Decision-model cohort and members")
    for study, (frames, receipt) in exports.items():
        fields = ("status", "created_utc", "origin", "sha256", "bytes", "schema", "receipt_sha256")
        identity = {key: receipt.get(key) for key in fields}
        identity.update({k: receipt[k] for k in ("b5_version", "analysis_headroom_rule") if k in receipt})
        if receipt.get("path"):
            identity["file"] = Path(receipt["path"]).name
        record(identity, f"{study} export identity")
        if frames:
            record(frames["coverage"], f"{study} planned and complete five-fold comparisons")
            gaps = frames.get("median_roster_gaps")
            if gaps is not None and not gaps.empty:
                record(gaps, f"{study} incomplete decision-model cohorts")
                print(f"{study} has {len(gaps)} incomplete model cohorts. See the report for their identities.")


def record_comparisons(framework):
    """Record all predictor-specific tests, even when their rankings are tied."""
    from decisionlift.reporting.notebook_report import record

    for group in framework.get("groups", []):
        label = group.get("label", group.get("name", "Comparison"))
        if "table" in group:
            record(group["table"], f"{label} paired comparisons")
        if "omnibus" in group:
            record(group["omnibus"], f"{label} rank statistics")


def describe_reference(pairs):
    """State the paired descriptive comparison without turning it into an inferential test."""
    findings = []
    for label, frame in pairs.items():
        if frame.empty:
            continue
        data = frame.dropna(subset=["x", "y"])
        if not data.empty:
            diff = data.y - data.x
            wins, ties = int((diff > TIE_TOLERANCE).sum()), int((diff.abs() <= TIE_TOLERANCE).sum())
            findings.append(f"Against {label}, decision features led on **{wins} of {len(data)}** datasets, "
                            f"tied on {ties} and trailed on {len(data) - wins - ties}.")
    if findings:
        reading(" ".join(findings) + f" Differences within ±{TIE_TOLERANCE} count as ties.")


def reading(text):
    """Keep short data-dependent interpretations beside the plot and in the full report."""
    from IPython import get_ipython
    from IPython.display import Markdown, display

    from decisionlift.reporting.notebook_report import record

    record(text, "Reading the comparison")
    if get_ipython() is not None:
        display(Markdown(text))


def describe_gains(medians, gains):
    """Report the full-grid win count separately from the typical effect by dataset."""
    data = medians[medians.representation.eq("decision/both/median")]
    raw = gains[gains.representation.str.startswith("decision/both/")].raw_gain.dropna()
    if data.empty or raw.empty:
        return
    per_dataset = data.groupby("dataset_id").raw_gain.median().dropna()
    wins = (per_dataset > TIE_TOLERANCE).sum()
    dropped = (raw < -TIE_TOLERANCE).sum()
    tied = (raw.abs() <= TIE_TOLERANCE).sum()
    reading(
        f"The typical gain exceeds {TIE_TOLERANCE} on **{wins} of {len(per_dataset)} datasets**. "
        f"Across {len(raw):,} individual model, predictor and dataset combinations, "
        f"{len(raw) - dropped - tied:,} improved, {tied} tied and {dropped} declined. "
        "The same rows enter many comparisons. The dataset remains the unit of evidence."
    )


def describe_regression_tail(gains):
    """Expose unusually severe losses in the raw units where they occurred."""
    data = gains[gains.representation.str.startswith("decision/both/") & gains.task_type.eq("regression")]
    extreme = data[data.raw_gain.lt(-1.)]
    if extreme.empty:
        return
    row = extreme.loc[extreme.raw_gain.idxmin()]
    provider = row.representation.rsplit("/", 1)[-1]
    _, _, names = ordered_datasets([row.dataset_id])
    predictor = style.PREDICTOR_LABELS.get(row.model_id, row.model_id)
    if row.model_id == "linear":
        predictor = "linear regression"
    reading(f"The largest drop in R² was **{abs(row.raw_gain):.3f}** for "
            f"{style.DECISION_SHORT.get(provider, provider)} with {predictor} on "
            f"{names.get(row.dataset_id, row.dataset_id)}. This result is retained in the mean. "
            "Check the individual folds before attributing the loss to the decision model.")


def describe_views(contrasts):
    if contrasts.empty:
        return
    data = contrasts.groupby(["dataset_id", "contrast"]).value.median().unstack()
    if not {"joint_minus_per_column", "both_minus_per_column"} <= set(data.columns):
        return
    matched = data.dropna()
    if matched.empty:
        return
    lost = (matched.joint_minus_per_column < -TIE_TOLERANCE).sum()
    won = (matched.both_minus_per_column > TIE_TOLERANCE).sum()
    reading(f"Replacing separate answers with a joint answer lowered the median score by more than {TIE_TOLERANCE} on "
            f"**{lost} of {len(matched)}** datasets. Adding a joint answer while retaining separate "
            f"answers improved it by more than {TIE_TOLERANCE} on **{won} of {len(matched)}**.")


def waiting(study: str, shows: str) -> None:
    """One informative waiting line: what the section will show and which export it needs."""
    from decisionlift.evaluations.B.exports import STUDIES
    from decisionlift.reporting.notebook_report import record

    file = STUDIES[study]["file"].replace(".zip", ".<cohort>-<roster digest>.zip")
    message = f"Waiting for the {study} export to show {shows}."
    record(f"Expected output/B/{study}/results/group_b/{file}")
    print(message)
    record(message)  # the complete printed report keeps the waiting state in section order


# =============================================================================== B1


def gain_landscape(models, medians, *, name, what):
    """Show the effect size and how much it varies across the fixed predictors."""
    if models is None or models.empty or medians is None or medians.empty:
        return
    data = medians[medians["mode"].eq("both")]
    if data.empty:
        return
    fig, axes, families, rows, names = _family_layout(data, row_height=.29, extra=1.1)
    for ax, family in zip(axes, families):
        part = data[data.dataset_id.isin(d for d, _ in rows[family])].sort_values("value", ascending=False)
        shade_rows(ax, len(part))
        _zero(ax)
        for i, row in enumerate(part.itertuples()):
            color = _gain_color(row.value, TIE_TOLERANCE)
            ax.hlines(i, row.low, row.high, color=style.NON_TEXT_COLOR, lw=2)
            ax.scatter(row.value, i, color=color, s=24, edgecolors="white", linewidths=.5, zorder=3)
            _side_value(ax, i, row.value, color=color)
        _dataset_labels(ax, part.dataset_id, names)
        layout.light_grid(ax)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(f"{family.title()}   ·   {len(part)} datasets", loc="left", fontsize=8.5)
        ax.set_xlabel("Change in AUC" if family == "classification" else "Change in R²", fontsize=8)
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", color=style.MODE_COLORS["both"], ms=4, label="Median gain"),
        Line2D([], [], color=style.NON_TEXT_COLOR, lw=2, label="Range across tabular predictors")],
        loc="outside lower center", frameon=False, ncol=2, fontsize=7.5)
    models_used = models.loc[models["mode"].eq("both"), "provider"].nunique()
    yield fig, name, (
        f"{what}. Each row compares the same predictor with and without joint and per-field answers "
        f"on five held-out folds. We take the median gain across all {models_used} decision models for each "
        "predictor. Dots and labels give the median of those gains. Lines span the predictors. "
        "Classification uses binary or macro one-vs-rest AUC. Regression uses R². "
        "Positive values favour the added features. Values within ±0.001 count as ties.")


def model_rank_heatmap(per_dataset, summary, *, win_rates=None, profile=None, name, what, mode="both"):
    """Keep local rank variation and its uncertainty separate from absolute gains."""
    if per_dataset is None or per_dataset.empty or summary is None or summary.empty:
        return
    order = list(summary.sort_values(["mean_rank", "provider"]).provider)
    ids, tasks, names = ordered_datasets(set(per_dataset.dataset_id))
    table = per_dataset.pivot(index="provider", columns="dataset_id", values="rank").reindex(
        index=order, columns=ids)
    fig, (ax, ranks) = plt.subplots(1, 2, sharey=True, width_ratios=[2.5, 1],
                                   figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.8 + .17 * len(order))),
                                   layout="constrained")
    image = ax.imshow(table.to_numpy(float), cmap=style.AGREEMENT_CMAP + "_r",
                      vmin=1, vmax=max(len(order), 2), aspect="auto")
    decision_ticks(ax, order)
    ax.set_xticks(range(len(ids)), [names.get(d, d) for d in ids], rotation=90, fontsize=7)
    for index in range(1, len(tasks)):
        if tasks[index] != tasks[index - 1]:
            ax.axvline(index - .5, color="white", lw=1.3)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Rank by dataset", loc="left", fontsize=8.5)
    bar = fig.colorbar(image, ax=ax, location="bottom", shrink=.85, aspect=32, pad=.025)
    bar.set_ticks(np.unique(np.rint(np.linspace(1, len(order), 4)).astype(int)))
    bar.set_label("Darker = larger gain within a dataset", fontsize=7)
    bar.ax.tick_params(labelsize=7, length=0)
    data = summary.set_index("provider").reindex(order)
    shade_rows(ranks, len(order))
    for i, row in enumerate(data.itertuples()):
        ranks.hlines(i, row.rank_ci_low, row.rank_ci_high, color=style.NON_TEXT_COLOR, lw=1.3)
        ranks.scatter(row.mean_rank, i, s=16, color=style.MODE_COLORS["per_column"], zorder=3, linewidths=0)
        _side_value(ranks, i, row.mean_rank, fmt=".1f")
    ranks.set_xlim(.5, max(len(order), 2) + .5)
    ranks.set_xticks(np.unique(np.rint(np.linspace(1, len(order), 4)).astype(int)))
    ranks.set_xlabel("1 = largest gain", fontsize=7.5)
    ranks.set_title("Mean rank", loc="left", fontsize=8.5)
    ranks.tick_params(axis="y", labelleft=False, length=0)
    ranks.tick_params(axis="x", labelsize=7)
    layout.light_grid(ranks)
    yield fig, name, (
        f"{what}. Each column ranks the {len(order)} models by gain from the {mode.replace('_', '-')}-view "
        "features. Ranks are calculated within each predictor on complete rosters, with ties sharing "
        "a rank, then averaged across predictors. The right panel averages the ranks across datasets. "
        "Lines show 95% bootstrap intervals from resampling whole datasets. Ranks describe ordering "
        "and give equal weight to small and large margins.")


def view_contrast(contrasts, *, name, what, single_text=()):
    """Compare pooling text with keeping fields separate using paired within-model differences."""
    if contrasts is None or contrasts.empty:
        return
    ids, tasks, names = ordered_datasets(set(contrasts.dataset_id))
    rows = {f: [d for d, t in zip(ids, tasks) if (t == "regression") == (f == "regression")]
            for f in style.TASK_FAMILIES}
    rows = {f: ds for f, ds in rows.items() if ds}
    options = {"joint_minus_per_column": "Replace separate answers",
               "both_minus_per_column": "Add the joint answer"}
    kinds = [k for k in options if k in set(contrasts.contrast)]
    if not kinds or not rows:
        return
    fig, axes = plt.subplots(len(rows), len(kinds), figsize=(style.WIDTH_FULL, style.MAX_HEIGHT),
                             layout="constrained", squeeze=False, sharey="row",
                             gridspec_kw={"height_ratios": [len(ds) for ds in rows.values()]})
    for i, (family, order) in enumerate(rows.items()):
        for j, kind in enumerate(kinds):
            ax = axes[i, j]
            part = contrasts[contrasts.contrast.eq(kind) & contrasts.dataset_id.isin(order)]
            quantiles = part.groupby("dataset_id").value.quantile([.25, .5, .75]).unstack().reindex(order)
            shade_rows(ax, len(order))
            _zero(ax)
            for k, (lower, point, upper) in enumerate(quantiles.to_numpy()):
                color = _gain_color(point, TIE_TOLERANCE)
                ax.hlines(k, lower, upper, color=color, lw=1.55)
                ax.scatter(point, k, s=18, color=color, zorder=3, edgecolors="white", linewidths=.35)
                _side_value(ax, k, point, color=color)
            _dataset_labels(ax, order, names, show=j == 0)
            layout.light_grid(ax)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(f"{TASK_UNITS[family]} relative to separate answers", fontsize=7)
            if i == 0:
                ax.set_title(options[kind], loc="left", fontsize=8.4)
    yield fig, name, (
        f"{what}. On {len(ids)} datasets with several text fields, the left panel replaces separate "
        "answers with one joint answer. The right panel retains both. Each model contributes its median "
        "paired score difference over the predictors. Dots show medians across decision models and lines "
        "span the middle 50%. Green indicates gains above 0.001, brown losses below −0.001 and grey ties. "
        "Axis ranges differ by panel. Single-field datasets have identical inputs across views.")


def _row_labels(ax, rows, label=None, color=None):
    label = label or _label
    color = color or color_of
    ax.set_yticks(range(len(rows)), [label(r) for r in rows], fontsize=7)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(color(r))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


def gain_forest(summary, representations, *, name, what, share=False, separators=(), median=True,
                pooled=False):
    """A labelled estimate per input and task, with predictor spread on its own row."""
    if summary is None or summary.empty:
        return
    data = summary[summary.representation.isin(representations)]
    if "task_family" not in data:
        if not share:
            return
        data = data.assign(task_family="all")
    panels = ["all"] if share else [f for f in style.TASK_FAMILIES if f in set(data.task_family)]
    if pooled and not share and data.task_family.eq("all").any():
        panels.append("all")
    data = data[data.task_family.isin(panels)]
    if data.empty or not panels:
        return
    rows = [r for r in representations if r in set(data.representation)]
    height = min(style.MAX_HEIGHT, 1.2 + .31 * len(rows))
    fig, axes = plt.subplots(1, len(panels), sharey=True, layout="constrained", squeeze=False,
                             figsize=(style.WIDTH_FULL, height))
    titles = {"classification": "Classification", "regression": "Regression", "all": "Both tasks"}
    for ax, panel in zip(axes[0], panels):
        part = data[data.task_family.eq(panel)]
        is_share = panel == "all"
        metric = "mean_headroom_share" if is_share else "mean_raw_gain"
        stats = part.groupby("representation")[metric].agg(["median", "mean", "min", "max"]).reindex(rows)
        shade_rows(ax, len(rows))
        for i, arm in enumerate(rows):
            row = stats.iloc[i]
            value = row["median" if median else "mean"]
            color = style.MODE_COLORS["both"] if arm.startswith("decision") else style.PREDICTOR_INK
            ax.hlines(i, row["min"], row["max"], color=color, alpha=.68, lw=1.45)
            ax.scatter(value, i, s=22, color=color, zorder=3, linewidth=.4, edgecolors="white")
            _side_value(ax, i, value, fmt=".1%" if is_share else ".3f", color=color)
        _zero(ax)
        for position in separators:
            ax.axhline(position - .5, color=style.GRID_COLOR, lw=.7)
        layout.light_grid(ax)
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        if is_share:
            ax.xaxis.set_major_formatter("{x:.0%}")
        ax.set_title(titles[panel], loc="left", fontsize=8.2)
        ax.set_xlabel("Gap closed" if is_share else TASK_UNITS[panel], fontsize=7.5)
    _row_labels(axes[0, 0], rows, label=arm_label, color=lambda _: style.PREDICTOR_INK)
    native = (" Native systems use the median structured baseline and have one estimate each."
              if any(r.startswith("native/") for r in rows) else "")
    pooled_note = (" Gap closed divides each gain by one minus its baseline score on eligible datasets."
                   if "all" in panels else "")
    yield fig, name, (
        f"{what}. Each predictor contributes the equal-dataset mean improvement over its structured baseline. "
        f"Dots give the {'median' if median else 'mean'} across predictors and lines show the range. "
        "Green marks inputs that contain decision features, summarised within each dataset and predictor "
        "by the median over decision models. Classification uses binary or macro one-vs-rest AUC. "
        "Regression uses R²." + pooled_note + native)


NORMALIZED_TEXT = (
    "Per dataset and outer fold, each configuration's headline score (binary ROC-AUC, multiclass "
    "macro one-vs-rest ROC-AUC, regression R² with negative values clipped at 0) is min-max "
    "normalised across all {configurations} compared configurations (predictor x arm), so 1 is the "
    "best and 0 the worst of them on that dataset; folds on which all tie are skipped, and the fold "
    "mean is each dataset's score (MulTaBench-style pooling of AUC and R²). The score is relative to "
    "this comparison set and complements, never replaces, the per-task-family gains.")


def normalized_score_forest(summary, representations, *, name, what, separators=(), labels=None,
                            colors=None, note=""):
    """Equal-dataset mean (filled) and median (open) normalised score per arm and predictor over
    all datasets, with the dataset-bootstrap 95% interval of the mean (`group_b.summarize_normalized`)."""
    if summary is None or summary.empty:
        return
    data = summary[summary.task_family.eq("all") & summary.representation.isin(representations)]
    if data.empty:
        return
    rows = [r for r in representations if r in set(data.representation)]

    def label(representation):
        return (labels or {}).get(representation) or _label(representation)

    def color(representation):
        return (colors or {}).get(representation) or color_of(representation)

    models = [m for m in PREDICTORS if m in set(data.model_id)]
    natives = sorted(set(data.model_id) - set(PREDICTORS))
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.0 + 0.3 * len(rows))),
                           layout="constrained")
    offsets = dict(zip(models, np.linspace(-0.32, 0.32, max(len(models), 1))))
    for model in [*models, *natives]:
        frame = data[data.model_id.eq(model)].set_index("representation").reindex(rows)
        y = np.arange(len(rows)) + offsets.get(model, 0.0)
        colors_ = [color(r) for r in rows]
        marker = MARKERS.get(model, NATIVE_MARKER)
        size = 14 if model in offsets else 30
        ax.hlines(y, frame.normalized_ci_low, frame.normalized_ci_high, colors=colors_, lw=0.7, zorder=2)
        ax.scatter(frame.mean_normalized_score, y, marker=marker, s=size, c=colors_, linewidths=0, zorder=3)
        ax.scatter(frame.median_normalized_score, y, marker=marker, s=size * 0.85, facecolors="none",
                   edgecolors=colors_, linewidths=0.6, zorder=3)
    for position in separators:
        ax.axhline(position - 0.5, color=style.GRID_COLOR, lw=0.8)
    ax.set_xlim(-0.02, 1.02)
    layout.light_grid(ax)
    ax.tick_params(axis="x", labelsize=7)
    n, k = _count_range(data.datasets), _count_range(data.configurations)
    ax.set_xlabel(f"Normalised score (0 = worst, 1 = best of {k} configurations; {n} datasets)",
                  fontsize=7.5)
    ax.set_yticks(range(len(rows)), [label(r) for r in rows], fontsize=7)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(color(r))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    handles = predictor_handles(models)
    if natives:
        handles.append(Line2D([], [], ls="none", marker=NATIVE_MARKER, ms=5, color=style.PREDICTOR_INK,
                              label="Native-text system"))
    handles.append(Line2D([], [], ls="none", marker=None, label="filled = mean, open = median"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    yield fig, name, (
        f"{what}: equal-dataset mean (filled marker) and median (open marker) normalised score; lines are "
        "95% percentile intervals of the mean from resampling datasets (2,000 draws). One marker shape "
        "per predictor; colour marks the representation. " + NORMALIZED_TEXT.format(configurations=k)
        + (f" {note}" if note else ""))


def fold_win_rate_forest(win_rates, learners, *, name, what):
    """Fold-level win rate against the same predictor without text, per predictor and pooled."""
    if win_rates is None or win_rates.empty:
        return
    data = win_rates[win_rates.learner.isin(learners)]
    if data.empty:
        return
    rows = [r for r in learners if r in set(data.learner)]
    models = [m for m in PREDICTORS if m in set(data.model_id)]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.2 + 0.42 * len(rows))),
                           layout="constrained")
    offsets = dict(zip([*models, "all"], np.linspace(-0.33, 0.33, len(models) + 1)))
    for model in [*models, "all"]:
        frame = data[data.model_id.eq(model)].set_index("learner").reindex(rows)
        y = np.arange(len(rows)) + offsets[model]
        colors = [color_of(r) for r in rows]
        ax.hlines(y, frame.win_rate_ci_low_dataset_bootstrap, frame.win_rate_ci_high_dataset_bootstrap,
                  colors=colors, lw=0.7 if model != "all" else 1.4)
        ax.scatter(frame.win_rate, y, marker=MARKERS.get(model, "D"), s=14 if model != "all" else 24,
                   c=colors if model != "all" else style.PREDICTOR_INK, zorder=3, linewidths=0)
    ax.axvline(0.5, color=style.MEDIAN_COLOR, lw=0.7, ls=":")
    ax.set_xlim(0, 1)
    shade_rows(ax, len(rows), start=0)
    _row_labels(ax, rows)
    ax.set_xlabel("Share of (dataset, fold) cells won against the same predictor without text (→ better)",
                  fontsize=7)
    layout.light_grid(ax)
    handles = predictor_handles(models) + [Line2D([], [], ls="none", marker="D", ms=4,
                                                  color=style.PREDICTOR_INK, label="All predictors pooled")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    level = float(data.ci_level.drop_duplicates().item())
    draws = int(data.bootstrap_resamples.drop_duplicates().item())
    cells = int(data.fold_cells.max())
    excluded = int(data.excluded_incomplete_cells.max())
    yield fig, name, (
        f"{what}: share of paired (dataset, outer fold) cells on which the arm's headline score exceeds "
        "the same predictor's no-text score (ties count as not won), per predictor and pooled over "
        f"predictors (diamond, up to {cells} cells). Lines are {level:.1%} percentile intervals from resampling "
        f"datasets with all their folds ({draws:,} bootstrap draws). Folds are never resampled "
        f"alone. Descriptive, no p-value; at most {excluded} incomplete cells were excluded.")


def model_by_predictor(gains, *, order=None, mode="both", name, what):
    """Equal-dataset mean raw gain of every decision model (rows) in every predictor, per family."""
    if gains is None or gains.empty:
        return
    data = gains[gains.representation.str.startswith(f"decision/{mode}/")
                 & ~gains.representation.str.endswith("/median")]
    if data.empty:
        return
    from decisionlift.evaluations.common.gains import task_family

    data = data.assign(provider=data.representation.str.split("/").str[2],
                       task_family=data.task_type.map(task_family))
    order = order or sorted(set(data.provider))
    families = [f for f in style.TASK_FAMILIES if f in set(data.task_family)]
    fig, axes = plt.subplots(1, len(families), figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.5 + 0.17 * len(order))),
                             layout="constrained", squeeze=False, sharey=True)
    for ax, family in zip(axes[0], families):
        part = data[data.task_family.eq(family)]
        cells = part[part.provider.isin(order) & part.model_id.isin(PREDICTORS) & np.isfinite(part.raw_gain)]
        aligned = cells.pivot(index="dataset_id", columns=["provider", "model_id"], values="raw_gain")
        grid = pd.MultiIndex.from_product([order, PREDICTORS], names=["provider", "model_id"])
        aligned = aligned.reindex(index=sorted(part.dataset_id.unique()), columns=grid)
        means = aligned.mean(skipna=False)
        if not means.notna().any():
            ax.set_axis_off()
            ax.text(.5, .5, "No complete model–predictor pairs", ha="center", va="center", transform=ax.transAxes)
            continue
        table = means.unstack().reindex(index=order, columns=PREDICTORS)
        values = table.to_numpy(float)
        # One linear fit can drive the regression mean far below zero. Keep the
        # exact estimate in the cell while retaining contrast among positive gains.
        limit = max(float(np.nanmax(values)), 0.) or float(np.nanmax(np.abs(values))) or 1.
        _matrix(ax, values, limit=limit, fmt=".3f")
        labels = ["Linear" if m == "linear" else style.PREDICTOR_LABELS.get(m, m) for m in table.columns]
        ax.set_xticks(range(len(labels)), labels, fontsize=7.1, rotation=35, ha="right")
        decision_ticks(ax, order)
        ax.set_title(f"{family.title()}   ·   mean {TASK_UNITS[family]}", loc="left", fontsize=8.5)
    yield fig, name, (
        f"{what}. Each cell is the mean gain from the {mode.replace('_', '-')}-view features over "
        "the same predictor without text. Datasets have equal weight within each task family. "
        "Teal marks gains and brown marks losses. Each panel scales colour to its largest positive "
        "gain and saturates at the corresponding loss. Values retain the original scale. "
        "A cross marks an incomplete dataset panel.")


def predictor_rank_agreement(agreement, *, name, what):
    """Kendall tau_b of the decision-model ranking between every pair of predictors."""
    if agreement is None or agreement.empty:
        return
    table = agreement.pivot_table(index="predictor_a", columns="predictor_b", values="tau_b")
    models = [m for m in PREDICTORS if m in table.index] + sorted(set(table.index) - set(PREDICTORS))
    table = table.reindex(index=models, columns=models)
    values = table.to_numpy(float)
    lower = np.tril(np.ones_like(values, dtype=bool), k=-1)
    if not np.isfinite(values[lower]).any():
        return
    fig, ax = plt.subplots(figsize=(style.WIDTH_HALF, 2.9), layout="constrained")
    image = ax.imshow(np.where(lower, values, np.nan), cmap=style.AGREEMENT_DIVERGING, vmin=-1, vmax=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    off = values[lower]
    off = off[np.isfinite(off)]
    if len(off):
        ax.set_title(f"Median τ_b {np.median(off):.2f} (range {off.min():.2f} to {off.max():.2f})",
                     loc="left", fontsize=7.5)
    for (i, j), value in np.ndenumerate(values):
        if lower[i, j] and np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(value) > 0.6 else style.TEXT_COLOR)
    labels = [style.PREDICTOR_LABELS.get(m, m) for m in models]
    ax.set_xticks(range(len(models)), labels, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(models)), labels, fontsize=6.5)
    ax.set_xlim(-0.5, len(models) - 1.5)
    ax.set_ylim(len(models) - 0.5, 0.5)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("Kendall τ_b", fontsize=7)
    bar.ax.tick_params(labelsize=6.5)
    n_models, n_data = int(agreement.models.max()), int(agreement.datasets.max())
    yield fig, name, (
        f"{what}: Kendall τ_b between two predictors' rankings of the {n_models} decision models, each "
        f"ranking ordering models by their mean within-dataset rank of the gain over {n_data} datasets "
        "(both view; 1 = identical order, 0 = unrelated, −1 = reversed); lower triangle only, since "
        "the matrix is symmetric. The title gives the median and range over the predictor pairs.")


# =============================================================================== B2


def paired_scatter(panels, *, name, what):
    """Show the difference of the paired-arm medians, labelling each dataset directly."""
    panels = {k: v for k, v in panels.items() if v is not None and not v.empty}
    if not panels:
        return
    ids, tasks, names = ordered_datasets(set().union(*(set(d.dataset_id) for d in panels.values())))
    rows = {f: [d for d, t in zip(ids, tasks) if (t == "regression") == (f == "regression")]
            for f in style.TASK_FAMILIES}
    rows = {f: ds for f, ds in rows.items() if ds}
    if not rows:
        return
    by_family = len(panels) == 1
    cols = len(rows) if by_family else len(panels)
    nrows = 1 if by_family else len(rows)
    fig, axes = plt.subplots(nrows, cols, layout="constrained", squeeze=False, sharey=not by_family and "row",
                             figsize=(style.WIDTH_FULL, 3.65 if by_family else style.MAX_HEIGHT))
    for j, (title, table) in enumerate(panels.items()):
        values = table.set_index("dataset_id")
        for i, (family, order) in enumerate(rows.items()):
            ax = axes[0, i] if by_family else axes[i, j]
            part = values.reindex(order)
            diff = (part.y - part.x).to_numpy()
            shade_rows(ax, len(order))
            _zero(ax)
            for k, value in enumerate(diff):
                color = _gain_color(value, TIE_TOLERANCE)
                if np.isfinite(value):
                    ax.barh(k, value, height=.42, color=color, zorder=2)
                _side_value(ax, k, value, color=color)
            _dataset_labels(ax, order, names, show=j == 0)
            layout.light_grid(ax)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(f"Difference in {TASK_UNITS[family].removeprefix('Δ')}", fontsize=7.5)
            if by_family or i == 0:
                heading = family.title() if by_family else f"Compared with {title}"
                ax.set_title(heading, loc="left", fontsize=8.5)
    fig.legend(handles=[
        Patch(color=style.MODE_COLORS["joint"], label="Reference ahead"),
        Patch(color=style.PREDICTOR_INK, label=f"Tie within ±{TIE_TOLERANCE}"),
        Patch(color=style.MODE_COLORS["both"], label="Decision features ahead")],
        loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    yield fig, name, (
        f"{what}. Each row subtracts the reference gain from the gain with both decision views. "
        "Each gain is the median across the same tabular predictors on matched five-fold evaluations. "
        "Decision features use the median across the complete decision-model cohort within each predictor. "
        "Classification uses binary or macro one-vs-rest AUC. Regression uses R². "
        "Bar lengths are comparable within a panel.")


def compactness(table, *, name, what):
    """Read feature width and predictive gain separately on the same row."""
    if table is None or table.empty:
        return
    families = [f for f in style.TASK_FAMILIES if f in set(table.task_family)]
    if not families:
        return
    arms = list(dict.fromkeys(table.representation))
    arms.sort(key=lambda r: (r.split("/")[0] != "decision", r.split("/")[0], r))
    fig, axes = plt.subplots(1, len(families) * 2, layout="constrained", sharey=True,
                             figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.2 + .26 * len(arms))))
    for j, family in enumerate(families):
        part = table[table.task_family.eq(family)]
        width, gain = axes[j * 2:j * 2 + 2]
        for ax, metric in [(width, "columns"), (gain, "value")]:
            shade_rows(ax, len(arms))
            stats = part.groupby("representation")[metric].quantile([.25, .5, .75]).unstack().reindex(arms)
            for i, (lo, point, hi) in enumerate(stats.to_numpy()):
                color = style.MODE_COLORS["both"] if arms[i].startswith("decision") else style.PREDICTOR_INK
                ax.hlines(i, lo, hi, color=color, lw=1.2, alpha=.65)
                ax.scatter(point, i, color=color, s=16, zorder=3, linewidths=0)
                _side_value(ax, i, point, fmt=".0f" if metric == "columns" else ".2f", color=color)
            layout.light_grid(ax)
            ax.tick_params(length=0, labelsize=7)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            _zero(ax)
        width.set_title(family.title(), loc="left", fontsize=8.3)
        width.set_xlabel("Columns", fontsize=7.5)
        gain.set_xlabel(TASK_UNITS[family], fontsize=7.5)
    axes[0].set_yticks(range(len(arms)), [arm_label(a) for a in arms], fontsize=7.3)
    axes[0].set_ylim(len(arms) - .5, -.5)
    yield fig, name, (
        f"{what}. Each pair of panels compares the added columns and the change in held-out score. "
        "Dots mark dataset medians and lines span the middle 50% of datasets. Each dataset contributes "
        "its median over predictors. Green marks inputs that include decision features, with decision "
        "models summarised by their median. Width counts added features, independently of extraction time.")


# =============================================================================== B5


SIZE_ARMS = ("decision/both/median", "frozen/e5_small_v2/per_column32", "probe/e5_small_v2/per_column")
SIZE_LABELS = dict(zip(SIZE_ARMS, ("Answers", "Frozen E5-small", "Probe on E5-small")))
SIZE_POOLING = (
    "At each size, we average the five-fold gain over draws. We use DerSimonian–Laird random effects "
    "when every dataset has positive draw variance, dividing each variance by its number of draws. "
    "With a single draw or an undefined or zero variance, datasets receive equal weight and the "
    "interval uses the spread across datasets."
)


def _size_ticks(ax, sizes):
    ax.set_xticks(np.log2(sizes), [f"{s // 1024}k" if s >= 1024 else str(s) for s in sizes], fontsize=7)


def _size_lines(ax, data, arms, model, *, intervals=True):
    """Distinguish overlapping trajectories by marker and line, including in monochrome."""
    for arm, offset in zip(arms, np.linspace(-.11, .11, len(arms)) if len(arms) > 1 else [0.]):
        rows = data[data.representation.eq(arm) & data.model_id.eq(model)].sort_values("training_size")
        if rows.empty:
            continue
        x = np.log2(rows.training_size) + (offset if intervals else 0)
        if intervals:
            ax.vlines(x, rows.ci_low, rows.ci_high, color=color_of(arm), lw=.9, alpha=.62)
        ax.plot(x, rows.pooled, color=color_of(arm), lw=1.35,
                marker=marker_of(arm), ms=3.5, mec=style.BACKGROUND_COLOR, mew=.35, ls=line_of(arm))
    _zero(ax, "y")
    _size_ticks(ax, sorted(set(data.training_size)))
    ax.tick_params(axis="y", labelsize=7)
    layout.light_grid(ax, axis="y")


def _size_legend(fig, arms):
    handles = [Line2D([], [], color=color_of(a), lw=1.35, ls=line_of(a), marker=marker_of(a), ms=3.5,
                      label=SIZE_LABELS.get(a, _label(a))) for a in arms]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)


def budget_outcomes(summary, *, name):
    """Show every eligible comparison, including missed targets and failed catch-ups."""
    if summary.empty or not summary.complete.sum():
        return
    rows = summary[summary.complete.gt(0)].copy()
    rows["order"] = rows.model_id.map({p: i for i, p in enumerate(PREDICTORS)})
    rows = rows.sort_values(["control", "order"]).reset_index(drop=True)
    labels = [style.PREDICTOR_LABELS.get(p, p) for p in rows.model_id]
    keys = rows.control.ne(rows.control.shift()).cumsum().to_numpy()
    y = np.arange(len(rows)) + (keys - 1) * 1.35
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 3.65), layout="constrained", sharey=True)
    panels = [
        ("A   Labels needed by answers",
         [("fewer_labels", "Fewer"), ("same_budget", "Same"), ("more_labels", "More"),
          ("target_missed", "Missed")]),
        ("B   Did the control catch up?",
         [("answers_ahead_at_last", "No"), ("control_caught_up", "Caught up"),
          ("control_never_behind", "Never behind")]),
    ]
    colors = [style.MODE_COLORS["both"], style.GRID_COLOR, style.MODE_COLORS["per_column"],
              style.WINDOW_COLOR]
    for ax, (title, items) in zip(axes, panels):
        left = np.zeros(len(rows))
        for (col, label), color in zip(items, colors):
            counts = rows[col].to_numpy(dtype=float)
            ax.barh(y, counts, left=left, height=.71, color=color, label=label, edgecolor="white", lw=.4)
            for yi, x0, count in zip(y, left, counts):
                if count:
                    ax.text(x0 + count / 2, yi, f"{int(count)}", ha="center", va="center", fontsize=7,
                            color=style.TEXT_COLOR if color == style.GRID_COLOR else style.BACKGROUND_COLOR)
            left += counts
        for group, part in rows.groupby("control", sort=False):
            ax.text(0, y[part.index[0]] - .78, group, ha="left", va="center", fontsize=7.5, weight="bold")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_yticks(y, labels, fontsize=7.2)
        ax.tick_params(left=False, bottom=False, labelbottom=False)
        ax.set_xlim(0, rows.complete.max())
        ax.set_ylim(y[-1] + .6, -1.35)
        ax.spines[:].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.005), frameon=False, ncol=len(items),
                  handlelength=.85, handletextpad=.3, columnspacing=.7, fontsize=6.9)
    yield fig, name, (
        "Counts of datasets with complete paired curves. Panel A compares the first budgets at which "
        "each method reaches and retains the control’s final score within 0.001. Missed means the answers "
        "did not reach it at the last budget. Panel B compares both inputs at equal budgets. A catch-up "
        "requires an earlier answer lead and no later reversal. The two controls use E5-small. "
        "Counts exclude incomplete series, listed separately in the accompanying table.")


def matched_advantage(data):
    """Show the paired, equal-dataset-weight difference at each common label budget."""
    if data.empty:
        return
    families = [f for f in style.TASK_FAMILIES if f in set(data.task_family)]
    fig, grid = plt.subplots(1, len(families), squeeze=False, figsize=(style.PAPER_SPAN, 2.22))
    for j, family in enumerate(families):
        ax = grid[0, j]
        part = data[data.task_family.eq(family)]
        x = sorted(part.training_size.unique())
        ax.axhline(0, color=style.PAPER_RULE, lw=.9)
        for arm in SIZE_ARMS[1:]:
            scores = part[part.control.eq(arm)].pivot(index="dataset_id", columns="training_size", values="advantage")
            if list(scores.columns) != x or len(scores) != part.dataset_id.nunique() or not np.isfinite(scores).all(axis=None):
                raise ValueError("The paired label grid must cover the same datasets at each size")
            # Whiskers describe heterogeneity, not repeated sampling of rows.
            where = np.log2(x) + (-.065 if arm == SIZE_ARMS[1] else .065)
            q1, q3 = scores.quantile(.25), scores.quantile(.75)
            ax.vlines(where, q1, q3, color=color_of(arm), alpha=.55, lw=1.6)
            ax.plot(where, scores.mean(), ls=line_of(arm), color=color_of(arm), marker=marker_of(arm),
                    markersize=4, lw=1.3, markeredgecolor=style.BACKGROUND_COLOR, markeredgewidth=.4)
        _family_title(ax, family, part.dataset_id.nunique(), letter=LETTERS[j])
        _size_ticks(ax, x)
        ax.tick_params(length=0, labelsize=7)
        ax.set_xlabel("Labelled training rows", fontsize=7.5)
        ax.set_ylabel("Answers − alternative", fontsize=7.5)
        layout.light_grid(ax, axis="y")
    _size_legend(fig, SIZE_ARMS[1:])
    yield fig, "b5_paired_advantage", (
        "Score with decision probabilities minus the score with each alternative on the same training "
        "draws and test folds. Positive values favour the answers. Within each predictor and draw, we "
        "take the median five-fold score across decision models. We average the paired differences over "
        "draws, predictors and datasets, in that order. Lines show equal-weight means and vertical bars "
        "span the middle half of dataset differences. The series are offset horizontally. A k denotes "
        "1,024 rows.")


def describe_size_curves(curves):
    """Put the first and final matched budgets beside the plot, keeping AUC and R² apart."""
    if curves.empty:
        return
    data = curves[curves.curve.eq("main") & curves.model_id.eq("all")]
    for family, frame in data.groupby("task_family"):
        scores = frame.pivot(index="training_size", columns="representation", values="pooled").reindex(
            columns=SIZE_ARMS).dropna()
        if len(scores) < 2:
            continue
        lo, hi = scores.index.min(), scores.index.max()
        values = [f"{label} **{scores.at[lo, key]:+.3f} to {scores.at[hi, key]:+.3f}**"
                  for key, label in SIZE_LABELS.items()]
        reading(f"**{family.title()}** · Pooled {TASK_UNITS[family]} as labels increase "
                f"from {lo:,} to {hi:,} rows. " + " · ".join(values))


def describe_small_sample_fits(folds):
    """Show failure frequency beside the typical fit, without filtering the analysis."""
    from decisionlift.reporting.notebook_display import display_table
    from decisionlift.reporting.notebook_report import record
    from study.label_budgets import classification_tail, regression_tail

    flagged = classification_tail(folds)
    if not flagged.empty:
        denominator = (folds.metric.eq("log_loss") & folds.value.notna()).sum()
        reading(f"**Classification stability.** In {flagged.flagged.sum():,} of {denominator:,} fits, "
                "mean log loss exceeds 5. This flags very confident errors. With few labels, scaling a "
                "nearly constant feature can amplify small differences. The flag is descriptive and "
                "all scores remain in the comparison.")
        record(flagged, "Large log losses with counts and denominators by predictor, dataset, input and budget")
    grouped, extreme = regression_tail(folds)
    if extreme.empty:
        return
    reading(f"**Regression stability.** In {len(extreme):,} fits on {extreme.dataset_id.nunique()} datasets, "
            "the root mean squared error exceeded ten times the held-out target standard deviation (R² < −99). "
            "This descriptive flag does not exclude any score. The table shows each affected group’s "
            "full denominator and median so that a few large errors remain visible alongside typical performance.")
    display_table("Regression errors by predictor, dataset, input and label budget", grouped)
    record(extreme[["model_id", "dataset_id", "feature_set", "encoder", "provider", "training_size",
                    "draw", "outer_fold", "value"]], "All flagged regression fits, retained in the analysis")


def size_curves(curves, *, name, what, curve="main", representations=SIZE_ARMS, outcome="raw_gain",
                model="all"):
    """Pooled gain against labelled training rows (log2), one panel per task family."""
    if curves is None or curves.empty:
        return
    data = curves[curves.curve.eq(curve) & curves.representation.isin(representations) & curves.model_id.eq(model)]
    if data.empty:
        return
    families = [f for f in style.TASK_FAMILIES if f in set(data.task_family)]
    fig, axes = plt.subplots(1, len(families), figsize=(style.PAPER_SPAN, 2.54), layout="constrained",
                             squeeze=False)
    arms = [r for r in representations if r in set(data.representation)]
    for k, (ax, family) in enumerate(zip(axes[0], families)):
        part = data[data.task_family.eq(family)]
        _size_lines(ax, part, arms, model)
        ax.set_xlabel("Labelled training rows", fontsize=7.5)
        ax.set_ylabel("Gain over structured inputs" if outcome == "raw_gain" else "Share of gap closed", fontsize=7.5)
        _family_title(ax, family, int(part.datasets.max()), letter=LETTERS[k])
    _size_legend(fig, arms)
    scope = (f"all datasets from {int(data.training_size.min()):,} to {int(data.training_size.max()):,} rows" if curve == "main" else
             "seven datasets with at least 16,384 training rows in every fold")
    who = ("the mean over the common predictor panel (per dataset and draw)" if model == "all"
           else style.PREDICTOR_LABELS.get(model, model))
    yield fig, name, (
        f"{what} ({scope}). Each point compares text with the structured baseline fitted on the "
        f"same labelled rows for {who}. Positions are slightly offset within each label budget for "
        f"readability. Each step doubles the labelled sample. A k denotes 1,024 rows. {SIZE_POOLING} "
        "Vertical lines give 95% intervals. The answer line uses the median across the complete "
        "decision-model cohort within each dataset, predictor and draw. "
        "Classification (ROC-AUC/macro AUC) and regression (R²) are separate panels.")


def size_curves_by_predictor(curves, *, name, what, family, representations=SIZE_ARMS):
    """Supporting: one small panel per predictor (pooled curves, main curve) for one family."""
    if curves is None or curves.empty:
        return
    data = curves[curves.curve.eq("main") & curves.task_family.eq(family)
                  & curves.representation.isin(representations) & curves.model_id.ne("all")]
    if data.empty:
        return
    available = set(data.model_id)
    models = [m for m in PREDICTORS if m in available] + sorted(available - set(PREDICTORS))
    columns = min(4, len(models))
    rows_count = (len(models) + columns - 1) // columns
    height = min(style.MAX_HEIGHT, 0.6 + 1.85 * rows_count)
    fig, axes = plt.subplots(rows_count, columns, figsize=(style.WIDTH_FULL, height),
                             layout="constrained", sharex=True, sharey=True, squeeze=False)
    arms = [r for r in representations if r in set(data.representation)]
    for ax, model in zip(axes.flat, models):
        _size_lines(ax, data, arms, model, intervals=False)
        # Repeated seven-tick labels overlap at four panels per page.
        sizes = sorted(set(data.training_size))
        if len(sizes) > 5:
            _size_ticks(ax, [*sizes[:-1:2], sizes[-1]])
        ax.set_title(style.PREDICTOR_LABELS.get(model, model), loc="left", fontsize=7.5)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    _size_legend(fig, arms)
    for ax in axes.flat[len(models) - columns:len(models)]:
        ax.set_xlabel("Labelled rows", fontsize=7)
        ax.tick_params(labelbottom=True)
    fig.supylabel(f"Gain over baseline ({TASK_UNITS[family]})", fontsize=7.5)
    yield fig, name, (
        f"{what}, {family} datasets ({TASK_UNITS[family]}). Each panel shows the pooled mean gain over "
        "the structured baseline as the labelled training set doubles. A k denotes 1,024 rows. "
        f"{SIZE_POOLING} The decision line is the per-dataset "
        "median over the complete decision-model cohort.")


def size_slopes(slopes, *, name, what, representations=SIZE_ARMS):
    """Per dataset, median of predictor slopes per doubling of labelled rows."""
    if slopes is None or slopes.empty:
        return
    data = slopes[slopes.representation.isin(representations)]
    if data.empty:
        return
    fig, axes, families, rows, names = _family_layout(data, row_height=0.22, extra=1.2)
    arms = [r for r in representations if r in set(data.representation)]
    offsets = dict(zip(arms, np.linspace(-0.22, 0.22, len(arms))))
    for ax, family in zip(axes, families):
        order = [d for d, _ in rows[family]]
        y = {d: i for i, d in enumerate(order)}
        for arm in arms:
            part = data[data.representation.eq(arm) & data.dataset_id.isin(order)]
            ys = part.dataset_id.map(y) + offsets[arm]
            ax.hlines(ys, 0, part.value, color=color_of(arm), lw=.75)
            ax.scatter(part.value, ys, s=14, color=color_of(arm), marker=marker_of(arm), zorder=3, linewidths=0)
        _zero(ax)
        _dataset_rows(ax, rows[family], names)
        layout.light_grid(ax)
        _family_title(ax, family, len(order))
        ax.set_xlabel(f"Change in gain per doubling ({TASK_UNITS[family]})", fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
    _size_legend(fig, arms)
    yield fig, name, (
        f"{what}. Within each dataset we take the least-squares slope of the gain over the structured "
        "baseline against log₂ training size (all main budgets, draws averaged). Dots mark the median "
        "predictor slope. The complete predictor ranges are retained in the report. Negative slopes mean the gain shrinks as "
        "labelled rows double. Separate panels and axes for classification and regression.")


# =============================================================================== B4


def native_references(scores, *, name, what):
    """Compare whole systems using the original metric on each dataset."""
    if scores is None or scores.empty or not scores.representation.str.startswith("native/").any():
        return
    ids, tasks, names = ordered_datasets(scores.dataset_id)
    columns = ["baseline", "decision/both/median",
               *sorted(d for d in scores.representation.unique() if d.startswith("native/"))]
    table = scores.pivot_table(index="dataset_id", columns="representation", values="value",
                               aggfunc="median").reindex(index=ids, columns=columns)
    labels = ["Structured", "+ Decisions",
              *[style.PREDICTOR_LABELS.get(d[7:], d[7:]) for d in columns[2:]]]
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.15 + .18 * len(ids))),
                           layout="constrained")
    # The numbers answer "how good?". The colours answer "which system is ahead here?".
    scores = table.to_numpy(float)
    compared = scores - scores[:, 1:2]
    compared[:, :2] = np.nan
    image = _matrix(ax, scores, shade=compared, limit=.1, fmt=".3f")
    key = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.72, aspect=40,
                       pad=.035, extend="both", ticks=[-.1, -.05, 0, .05, .1])
    key.ax.tick_params(labelsize=7, length=2)
    key.set_label("Native system score minus score with decision features", fontsize=7.5)
    key.outline.set_visible(False)
    row_labels = [f"{names[d]}   ·   {'R²' if t == 'regression' else 'AUC'}" for d, t in zip(ids, tasks)]
    ax.set_yticks(range(len(ids)), row_labels, fontsize=7.2)
    ax.set_xticks(range(len(labels)), labels, fontsize=7.3)
    ax.xaxis.tick_top()
    ax.axvline(1.5, color=style.MEDIAN_COLOR, lw=.8)
    for i in range(1, len(tasks)):
        if tasks[i] != tasks[i - 1]:
            ax.axhline(i - .5, color=style.MEDIAN_COLOR, lw=.65)
    ax.set_title("Held-out scores   ·   tabular predictors and native text systems", loc="left", fontsize=8.5, pad=9)
    yield fig, name, (
        f"{what}. The first two columns show the median score across tabular predictors before and "
        "after adding both decision views. Both columns require the same full predictor panel. "
        "Each predictor uses the median over decision models. Other "
        "columns give whole-system scores on the same test folds. Numbers are absolute scores. "
        "Colour shows the difference between each native system and the second column on the same "
        "dataset. Missing comparisons have no shading. Green favours the native system and brown "
        "favours decision features. Differences beyond "
        "±0.10 saturate the scale. AUC is macro one-vs-rest for "
        "multiclass tasks. A comparison between systems changes both the predictor and text processing.")


def render(save, generator):
    """Save (PDF + caption), display and close every figure of a generator."""
    import matplotlib.pyplot as plt

    from decisionlift.reporting.notebook_display import display_local

    for fig, name, caption in generator:
        save(fig, name, caption=caption)
        display_local(fig)
        plt.close(fig)
