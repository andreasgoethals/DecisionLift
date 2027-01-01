"""Request/feature design schematic and planned predictor-input widths; no model outputs."""

import matplotlib.pyplot as plt

from decisionlift.reporting import style


def _box(ax, x, y, w, h, color, *, fill=None, lw=0.9):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor=fill or style.BACKGROUND_COLOR, edgecolor=color,
                                linewidth=lw, transform=ax.transAxes))


def _arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": style.TOTAL_COLOR, "lw": 0.9,
                            "mutation_scale": 8})


def input_design_figure():
    """What one request contains, what it returns, and how blocks enter each predictor arm."""
    fig, ax = plt.subplots(figsize=(style.PAPER_SPAN, style.MAX_HEIGHT))
    ax.set_axis_off()
    ink, faint = style.TOTAL_COLOR, style.FAINT_COLOR
    per = joint = style.ANSWER_COLOR
    ax.text(0, 1, "a   One decision request", weight="bold", fontsize=8, va="top",
            transform=ax.transAxes)
    _box(ax, 0.005, 0.505, 0.40, 0.43, ink)
    lines = [
        ("Task", "dataset, target and row meaning"),
        ("Question", "fixed wording for this dataset"),
        ("Options", "documented class meanings, or the\nnine-level direction rubric (−4 … +4)"),
        ("Text", "one named field (separate) or all\navailable fields together (joint)"),
    ]
    y = 0.905
    for head, body in lines:
        ax.text(0.02, y, head, weight="bold", fontsize=7, va="top", transform=ax.transAxes)
        ax.text(0.11, y, body, fontsize=7, va="top", transform=ax.transAxes, linespacing=1.15)
        y -= 0.07 if "\n" not in body else 0.105
    ax.text(0.02, 0.555, "Never sent: structured values, row targets,\nclass frequencies",
            fontsize=7, va="top", linespacing=1.15,
            color=style.DIRECTION_COLORS["higher"], transform=ax.transAxes)
    _arrow(ax, (0.41, 0.72), (0.455, 0.72))
    _box(ax, 0.46, 0.62, 0.15, 0.20, ink, fill=faint)
    ax.text(0.535, 0.72, "Frozen decision\nmodel\n(non-generative\nprobabilities)",
            ha="center", va="center", fontsize=7, transform=ax.transAxes)
    _arrow(ax, (0.615, 0.72), (0.66, 0.72))
    _box(ax, 0.665, 0.505, 0.33, 0.43, ink)
    ax.text(0.68, 0.905, "Features per request", weight="bold", fontsize=7, va="top",
            transform=ax.transAxes)
    outputs = [
        ("Binary", "1", "p(positive class)"),
        ("Multiclass", "K", "class probabilities,\nfixed class order"),
        ("Regression", "9", "probabilities over\nordered levels"),
    ]
    y = 0.82
    for task, width, body in outputs:
        key = {"Binary": "binary_classification", "Multiclass": "multiclass_classification",
               "Regression": "regression"}[task]
        ax.text(0.68, y, task, fontsize=7, va="top", color=style.TASK_COLORS[key],
                weight="bold", transform=ax.transAxes)
        ax.text(0.785, y, width, fontsize=7, va="top", weight="bold", transform=ax.transAxes)
        ax.text(0.81, y, body, fontsize=7, va="top", transform=ax.transAxes)
        y -= 0.075 if "\n" not in body else 0.11
    ax.text(0, 0.465, "b   Predictor input for a row with two text fields, A and B",
            weight="bold", fontsize=8, va="top", transform=ax.transAxes)
    frozen, probe, tar = style.EMBEDDING_COLORS["e5_small_v2"], style.PROBE_COLOR, style.TAR_COLOR
    base = [("structured", 0.30, style.MISSING_COLOR), ("flags", 0.06, faint)]
    arms = [
        ("No text (reference)", [("structured columns", 0.30, style.MISSING_COLOR), ("flags", 0.06, faint)]),
        ("Joint answer", [*base, ("joint · f", 0.08, joint)]),
        ("Separate answers", [*base, ("A · f", 0.08, per), ("B · f", 0.08, per)]),
        ("Answers (main input)", [*base, ("A · f", 0.08, per), ("B · f", 0.08, per), ("joint · f", 0.08, joint)]),
        ("Frozen E5", [*base, ("frozen E5 · 2 × 32", 0.16, frozen)]),
        ("Frozen E5 + answers", [*base, ("frozen E5 · 2 × 32", 0.16, frozen), ("A · f", 0.08, per),
                                 ("B · f", 0.08, per), ("joint · f", 0.08, joint)]),
        ("Fine-tuned E5", [*base, ("tuned E5 · 2 × 32", 0.16, tar)]),
        ("Tuned E5 + answers", [*base, ("tuned E5 · 2 × 32", 0.16, tar), ("A · f", 0.08, per),
                                ("B · f", 0.08, per), ("joint · f", 0.08, joint)]),
        ("Probe on frozen E5", [*base, ("A · f", 0.08, probe), ("B · f", 0.08, probe)]),
    ]
    for i, (name, blocks) in enumerate(arms):
        center = 0.401 - i * 0.047
        ax.text(0.20, center, name, ha="right", va="center", fontsize=7, transform=ax.transAxes)
        x = 0.215
        for label, width, color in blocks:
            light = color in (faint, style.MISSING_COLOR)
            ax.add_patch(plt.Rectangle((x, center - 0.019), width - 0.004, 0.038, color=color,
                                       transform=ax.transAxes, linewidth=0))
            ax.text(x + width / 2, center, label, ha="center", va="center", fontsize=7,
                    color=style.TEXT_COLOR if light else style.BACKGROUND_COLOR,
                    transform=ax.transAxes)
            x += width
    return (
        fig,
        "request_and_feature_design",
        "(a) Contents of one provider-neutral decision request and the numeric features it "
        "returns. Every decision model receives the same task context, question, options and named "
        "text; adapters differ only in native prompt framing and readout. (b) Column blocks "
        "entering the four fixed predictors for a row with two text fields. Each arm starts from the "
        "same structured columns and one availability flag per field. The value f is 1 for binary, 9 for regression (all nine level "
        "probabilities) and K for multiclass. Frozen E5 adds 32 principal "
        "components per text field, fitted on training rows only. Fine-tuned E5 has the same shape after "
        "training on the labels of each outer training partition. The probe replaces every answer by the "
        "output of a cross-fitted classifier on frozen E5. Identical requests are answered once and reused "
        "across rows. With one text field the joint and separate answers coincide and enter once.",
    )
