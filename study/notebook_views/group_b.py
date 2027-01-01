"""Group B figures drawn at publication width from the experiment exports.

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
from matplotlib.lines import Line2D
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


LETTERS = "abcdefghijklmnop"


def shade_rows(ax, n, *, start=1):
    """Faint band behind every other row of a categorical y axis (reading aid only)."""
    for i in range(start, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=style.FAINT_COLOR, lw=0, zorder=0)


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
    matched = data.dropna(subset=["joint_minus_per_column", "both_minus_per_column"])
    if matched.empty:
        return
    lost = (matched.joint_minus_per_column < -TIE_TOLERANCE).sum()
    won = (matched.both_minus_per_column > TIE_TOLERANCE).sum()
    reading(f"The median paired change was below −{TIE_TOLERANCE} on **{lost} of {len(matched)}** datasets "
            f"when a joint answer replaced the separate answers. It exceeded {TIE_TOLERANCE} on "
            f"**{won} of {len(matched)}** when the joint answer was added alongside them.")
    pairs = contrasts.pivot(index=["dataset_id", "provider"], columns="contrast", values="value").dropna()
    loss = pairs.joint_minus_per_column < -TIE_TOLERANCE
    gain = pairs.both_minus_per_column > TIE_TOLERANCE
    reading(f"Keeping each decision model fixed, the same comparisons give {loss.sum()} replacement losses "
            f"and {gain.sum()} gains from adding the joint answer in {len(pairs)} dataset–model pairs. "
            f"**{(loss & gain).sum()} pairs show both**. Each pair uses the median change across predictors.")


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
                _side_value(ax, k, point)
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


def _row_labels(ax, rows, label=None, color=None):
    label = label or _label
    color = color or color_of
    ax.set_yticks(range(len(rows)), [label(r) for r in rows], fontsize=7)
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(color(r))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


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


# =============================================================================== B5


SIZE_ARMS = ("decision/both/median", "frozen/e5_small_v2/per_column32", "probe/e5_small_v2/per_column")
SIZE_LABELS = dict(zip(SIZE_ARMS, ("Answers", "Frozen E5-small", "Probe on E5-small")))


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


# =============================================================================== B4


NATIVE_INPUTS = {
    "baseline": "Structured",
    "decision/both/median": "+ Answers",
    "tar/e5_small_v2_tar/per_column32": "+ Tuned\nE5",
    "decision+tar/both/median": "+ Answers\n& tuned E5",
}


def native_references(scores, *, name, what):
    """Compare whole systems using the original metric on each dataset."""
    if scores is None or scores.empty or not scores.representation.str.startswith("native/").any():
        return
    ids, tasks, names = ordered_datasets(scores.dataset_id)
    references = [key for key in NATIVE_INPUTS if key in ("baseline", "decision/both/median")
                  or scores.representation.eq(key).any()]
    labels = [NATIVE_INPUTS[key] for key in references]
    systems = sorted(d for d in scores.representation.unique() if d.startswith("native/"))
    columns = references + systems
    labels.extend(style.PREDICTOR_LABELS.get(d[7:], d[7:]).replace(" v", "\nv") for d in systems)
    table = scores.pivot_table(index="dataset_id", columns="representation", values="value",
                               aggfunc="mean").reindex(index=ids, columns=columns)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, min(style.MAX_HEIGHT, 1.15 + .18 * len(ids))),
                           layout="constrained")
    # The numbers answer "how good?". The colours answer "which system is ahead here?".
    scores = table.to_numpy(float)
    compared = scores - scores[:, 1:2]
    compared[:, :len(references)] = np.nan
    image = _matrix(ax, scores, shade=compared, limit=.1, fmt=".3f")
    key = fig.colorbar(image, ax=ax, orientation="horizontal", shrink=.72, aspect=40,
                       pad=.035, extend="both", ticks=[-.1, -.05, 0, .05, .1])
    key.ax.tick_params(labelsize=7, length=2)
    key.set_label("Native system minus structured inputs with answers", fontsize=7.5)
    key.outline.set_visible(False)
    row_labels = [f"{names[d]}   ·   {'R²' if t == 'regression' else 'AUC'}" for d, t in zip(ids, tasks)]
    ax.set_yticks(range(len(ids)), row_labels, fontsize=7.2)
    ax.set_xticks(range(len(labels)), labels, fontsize=7.3)
    ax.xaxis.tick_top()
    ax.axvline(len(references) - .5, color=style.MEDIAN_COLOR, lw=.8)
    for i in range(1, len(tasks)):
        if tasks[i] != tasks[i - 1]:
            ax.axhline(i - .5, color=style.MEDIAN_COLOR, lw=.65)
    yield fig, name, (
        f"{what}. Left of the line, each input includes the structured baseline. Scores average four "
        "predictors. For inputs with separate and joint answers, take the median across decision models "
        "after averaging folds within each model. Right of the line, text systems use the same test "
        "rows but change both predictor and text processing. Green favours the text system over column two, "
        "brown favours column two. Colour saturates at ±0.10. Numbers give absolute scores. "
        "Multiclass AUC is macro one-vs-rest.")


def render(save, generator):
    """Save (PDF + caption), display and close every figure of a generator."""
    import matplotlib.pyplot as plt

    from decisionlift.reporting.notebook_display import display_local

    for fig, name, caption in generator:
        save(fig, name, caption=caption)
        display_local(fig)
        plt.close(fig)
