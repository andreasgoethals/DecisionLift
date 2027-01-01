"""Build a self-contained, offline explorer from verified release summaries.

The same files work locally and in a static Space. The browser never loads
a third-party script, contacts a model or runs a submitted prediction.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from decisionlift.reporting import style
from decisionlift.reporting.benchmark import complement_cells as _complement_cells

TABLES = ("leaderboard", "behaviour", "cost", "site_per_dataset", "models", "model_differences")
DOWNLOADS = (*TABLES, "predictor_matrix", "paired_gains", "rank_agreement", "metric_intervals")
#: Card tags (Hugging Face Space front matter).
TAGS = ("benchmark", "leaderboard", "tabular", "text", "decision-models", "llm-evaluation")


def _records(frame: pd.DataFrame) -> list[dict]:
    out = []
    for row in frame.to_dict("records"):
        clean = {}
        for key, value in row.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            clean[str(key)] = value
        out.append(clean)
    return out


def _a2_checks(summaries: dict) -> list[dict]:
    """Keep inconclusive swaps and cross-run drift visible alongside ranked scores."""
    data = summaries.get("per_dataset")
    if data is None or data.empty:
        return []
    selected = data[(data.evaluation == "A2") & (data.status == "ok") & (
        ((data.arm == "source") & data.metric.isin(
            ["archive_checked", "archive_above_tolerance", "archive_max_difference", "archive_tolerance"]))
        | ((data.arm == "meaning_swap") & (data.variant == "all_requests")
           & data.metric.isin(["measured", "informative_requests"]))
    )]
    if selected.empty:
        return []
    table = selected.pivot(index=["component", "dataset"], columns="metric", values="value")
    return _records(table.reset_index())


def _budget_plan(sources: dict) -> dict:
    """Use a supplied design or, for the matching reference suite, its registered design."""
    from decisionlift import suites

    if "label_budget" in sources:
        return sources["label_budget"]
    if sources.get("suite") != suites.DEFAULT:
        return {}
    suite = suites.load()
    if (suite.version != sources.get("suite_version")
            or set(suite.datasets) != {item["id"] for item in sources.get("datasets", [])}):
        return {}
    # Only the historical v1 bundle predated the portable sampling plan.
    return suite.budget_plan(1)


def _label_budget(metrics: pd.DataFrame, plan: dict, *, reference=()) -> pd.DataFrame:
    """Pair B5 scores with the same draw before averaging over the complete draw set."""
    from decisionlift.core.b5 import VARIANT
    from decisionlift.results.scoring import HEADLINE_METRICS

    if not {"predictor", "task_type"} <= set(metrics):
        return pd.DataFrame()
    b = metrics[metrics.evaluation.eq("B5") & metrics.metric.eq(metrics.task_type.map(HEADLINE_METRICS))]
    b = b.reset_index(drop=True)
    if b.empty:
        return b
    # Keep B5 distinct from full-training scores. Each additional arm has one fixed text view.
    parts = b.variant.astype("string").str.extract(VARIANT)
    parts["view"] = parts["view"].fillna("").str.rstrip("+")
    eligible = (
        (b.arm.eq("non_text") & b.kind.eq("predictor") & b.component.eq(b.predictor) & parts["view"].eq(""))
        | (b.arm.eq("non_text_plus_both") & b.kind.eq("decision") & parts["view"].eq(""))
        | (b.arm.eq("non_text_plus_frozen_e5") & b.kind.eq("embedder") & parts["view"].eq("per_column/32"))
        | (b.arm.eq("non_text_plus_supervised_probe") & b.kind.eq("embedder") & parts["view"].eq("probe_per_column"))
    )
    # Historical tables have no evaluation_version. Never fill gaps using a
    # different estimator, even where v2 and v3 share a training budget.
    ridge = parts.ridge.notna()
    linear_regression = b.predictor.eq("linear") & b.task_type.eq("regression")
    eligible &= parts["size"].notna() & (~ridge | linear_regression)
    version = plan.get("version")
    new_sizes = parts["size"].isin(["32", "64"])
    if version is None:
        if (eligible & parts.ridge.eq("+ridge_v3")).any():
            version = 3
        else:
            version = 2 if (eligible & (ridge | new_sizes)).any() else 1
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError(f"Unknown B5 label budget version: {version}")
    if version == 1:
        eligible &= ~ridge & ~new_sizes
    else:
        eligible &= ~linear_regression | parts.ridge.eq(f"+ridge_v{version}")
    b = b.loc[eligible.fillna(False)].copy()
    if b.empty:
        return b
    b["training_size"] = parts.loc[b.index, "size"].astype(int)
    b["draw"] = parts.loc[b.index, "draw"].astype(int)
    needed = {int(n): int(value) for n, value in plan.get("draws", {}).items()}
    if not needed:
        needed = (b[b.arm.eq("non_text")].groupby("training_size").draw.max() + 1).to_dict()
    match = ["dataset", "predictor", "metric", "training_size"]
    keys = [*match, "arm", "component"]
    b = b[~b.duplicated([*keys, "draw"], keep=False) & b.status.eq("ok") & b.value.notna()]
    base = b[b.arm.eq("non_text")][[*match, "draw", "value"]].rename(columns={"value": "baseline"})
    pairs = b[~b.arm.eq("non_text")].merge(base, on=[*match, "draw"], validate="many_to_one")
    # Mean baselines must be bit-identical across arms for the same draws.
    pairs = pairs.sort_values("draw", kind="stable")
    pairs["gain"] = pairs.value - pairs.baseline
    if reference:
        # Median and averaging do not commute. Match the study's estimator:
        # first reduce the fixed model panel on a single draw, then average
        # complete draws. Keep this derived series out of model selectors.
        decision = pairs[pairs.arm.eq("non_text_plus_both") & pairs.component.isin(reference)]
        pooled = decision.groupby([*match, "draw"], as_index=False, observed=True).agg(
            baseline=("baseline", "first"), gain=("gain", "median"), models=("component", "nunique"))
        pooled = pooled[pooled.models.eq(len(reference))].assign(arm="median_per_draw", component="reference")
        if not pooled.empty:
            pairs = pd.concat([pairs, pooled], ignore_index=True).sort_values("draw", kind="stable")
    summary = pairs.groupby(keys, as_index=False, observed=True).agg(
        draws=("draw", "size"), last=("draw", "max"), baseline=("baseline", "mean"), gain=("gain", "mean"))
    complete = summary.draws.eq(summary.training_size.map(needed)) & summary["last"].eq(summary.draws - 1)
    result = summary.loc[complete].drop(columns="last")
    result.attrs["budget_version"] = version
    return result


def _datasets(sources):
    """Enrich only matching catalogue revisions. Never open a source dataset."""
    from decisionlift.core.registry import discover

    entries = []
    plugins = discover("datasets")
    for item in sources.get("datasets", []):
        row = dict(item)
        plugin = plugins.get(item.get("id"))
        if plugin and plugin.meta.revision == item.get("revision"):
            meta = plugin.meta
            entry = getattr(plugin, "catalog_entry", None) or {}
            summary = entry.get("paper_summary", {})
            if note := getattr(plugin, "interpretation_note", None):
                row["interpretation_note"] = note
            row.update(short=entry.get("name"), task=meta.task_type, target=meta.target,
                       fields=list(meta.text_columns),
                       rows=summary.get("rows", meta.rows), structured=summary.get("non_text_columns"))
        entries.append(row)
    return entries


def _minimum_gap(sources) -> float:
    from decisionlift.results.metrics import HEADROOM_RULE, MINIMUM_HEADROOM

    rule = sources.get("headroom_rule")
    if rule is None:
        return 0.02  # archived summaries predate the post-inspection amendment
    if rule != HEADROOM_RULE:
        raise ValueError(f"Unknown headroom rule: {rule}")
    return MINIMUM_HEADROOM


def _measured_tables(summaries: dict) -> tuple[dict, list[str]]:
    # Registration and gate receipts alone are not empirical evidence. Keep
    # diagnostic rows for measured participants, including unranked comparisons.
    behaviour = summaries["behaviour"]
    observed = set(summaries["leaderboard"].component)
    if "status" in behaviour:
        observed.update(behaviour.loc[behaviour.status.isin(["measured", "partial"]), "component"])
    elif "value" in behaviour:
        observed.update(behaviour.loc[behaviour.value.notna(), "component"])
    components = sorted(observed)
    models = summaries["models"]
    unmeasured = set()
    if {"kind", "component"} <= set(models):
        unmeasured = set(models.loc[models.kind.eq("decision"), "component"]) - observed
        models = models.loc[models.kind.ne("decision") | models.component.isin(observed)]
    from decisionlift.reporting.benchmark import leaderboard_view

    summaries = {**summaries, "models": models, "leaderboard": leaderboard_view(summaries),
                 "behaviour": behaviour.loc[behaviour.component.isin(observed)]}
    # Never let an unscored registration enter a drill-down or CSV via a
    # secondary arm. Keep reference predictors and partial Group A evidence.
    for key in ("per_dataset", "cost", "metric_intervals", "site_per_dataset"):
        frame = summaries.get(key)
        if frame is not None and {"kind", "component"} <= set(frame):
            summaries[key] = frame.loc[frame.kind.ne("decision") | frame.component.isin(observed)]
        elif frame is not None and "component" in frame and unmeasured:
            summaries[key] = frame.loc[~frame.component.isin(unmeasured)]
    return summaries, components


def payload(summaries: dict, labels: dict) -> dict:
    return _payload(*_measured_tables(summaries), labels)


def _payload(summaries: dict, components: list[str], labels: dict) -> dict:
    sources, models = summaries["_sources"], summaries["models"]
    if {"kind", "component", "display_name"} <= set(models):
        defaults = models[models.kind.eq("decision")].set_index("component").display_name.dropna().to_dict()
        labels = {**defaults, **labels}
    return {"suite": sources["suite"], "suite_version": sources["suite_version"], "records": sources["records"],
            "headline": sources["headline"], "cost_metric": sources.get("cost_metric", "gpu_seconds_per_1000_requests"),
            "dataset_count": len(sources.get("datasets", [])), "a2_checks": _a2_checks(summaries),
            "confidence_levels": sources.get("confidence_levels", {}),
            "answer_reporting": sources.get("answer_reporting"),
            "labels": {c: labels.get(c, c) for c in components},
            "minimum_gap": _minimum_gap(sources),
            "predictor_labels": dict(style.PREDICTOR_LABELS),
            "datasets": _datasets(sources),
            "columns": {name: list(summaries[name].columns) for name in DOWNLOADS},
            **{name: _records(summaries[name]) for name in DOWNLOADS}}


def repository_url() -> str | None:
    """The `Repository` project URL of the installed `decisionlift` distribution, if declared."""
    from importlib import metadata

    try:
        urls = metadata.metadata("decisionlift").get_all("Project-URL") or []
    except metadata.PackageNotFoundError:
        return None
    for entry in urls:
        label, _, url = entry.partition(",")
        if label.strip().lower() in {"repository", "source", "source code"} and url.strip():
            return url.strip().rstrip("/")
    return None


def _code_links(hub: dict | None) -> str:
    """Licence and catalogue sentence; links come from the suite `hub.repository` or package metadata."""
    repository = ((hub or {}).get("repository") or repository_url() or "").rstrip("/")
    licence = f"([MIT licence]({repository}/blob/main/LICENSE))" if repository else "(MIT licence)"
    catalogue = (f"The [DecisionLift catalogue]({repository}/tree/main/decisionlift/datasets)" if repository
                 else "The DecisionLift catalogue (`decisionlift/datasets/`)")
    return (f"The `license: mit` above covers the DecisionLift code and this page only {licence}. "
            "The data are not relicensed. The dataset table below identifies the sources used by this suite. "
            f"{catalogue} documents the bundled datasets. ")


def front_matter(summaries: dict, hub: dict | None = None) -> str:
    """Card front matter: the code licence, tags and the datasets behind the page."""
    published = (hub or {}).get("dataset")
    datasets = [published] if published else (hub or {}).get("upstream_datasets", [])
    lines = ["---", "title: DecisionLift", "short_description: Decision models for text-rich tabular data",
             "sdk: static", "app_file: index.html", "license: mit", "tags:", *(f"- {t}" for t in TAGS)]
    if datasets:
        lines += ["datasets:", *(f"- {d}" for d in datasets)]
    return "\n".join([*lines, "---", ""]) + "\n"


def _check_destination(out: Path) -> None:
    """Refuse unrelated files before writing or signing a site release."""
    allowed = {"README.md", "index.html", "MANIFEST.json", "data", *(f"data/{name}.csv" for name in DOWNLOADS)}
    if out.is_symlink() or out.is_junction():
        raise ValueError(f"Linked site directory: {out}")
    for path in out.rglob("*"):
        member = path.relative_to(out).as_posix()
        if (member not in allowed or path.is_symlink() or path.is_junction()
                or (member == "data") != path.is_dir() or (path.is_file() and path.stat().st_nlink != 1)):
            raise ValueError(f"Unexpected site entry: {member}. Build into a clean directory.")


def write_site_manifest(out: Path) -> Path:
    """`MANIFEST.json` with the SHA-256 of every page file (index, card, data/*.csv)."""
    from decisionlift.core.utils.files import atomic_text
    from decisionlift.results import artifacts

    _check_destination(out)
    files = {p.relative_to(out).as_posix(): {"sha256": artifacts.sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(Path(out).rglob("*")) if p.is_file() and p.name != artifacts.MANIFEST}
    target = Path(out) / artifacts.MANIFEST
    atomic_text(target, json.dumps({"schema": artifacts.MANIFEST_SCHEMA, "files": files}, indent=1) + "\n")
    return target


def _inline_summary(snapshot: dict) -> str:
    """Keep provenance, source terms and small reports readable in the HTML itself."""
    def encode(data):
        return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")

    tables = {k: v for k, v in snapshot.items() if isinstance(v, list) and k not in {"datasets", "models"}}
    payload = encode(tables)
    if len(payload) < 1_000_000:
        return encode(snapshot)
    # The snapshot digest and downloadable files always use the original records.
    package = {k: v for k, v in snapshot.items() if k not in tables}
    compressed = gzip.compress(payload.encode("ascii"), compresslevel=6, mtime=0)
    package["tables_gzip"] = base64.b64encode(compressed).decode("ascii")
    return encode(package)


def build(summaries: dict, out: Path, *, labels: dict | None = None, hub: dict | None = None) -> Path:
    """Write `<out>/index.html`, `<out>/data/*.csv`, the card and `MANIFEST.json`; returns the index."""
    out = Path(out)
    _check_destination(out)
    summaries, components = _measured_tables(summaries)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in DOWNLOADS:
        summaries[name].to_csv(out / "data" / f"{name}.csv", index=False, lineterminator="\n")
    card = out / "README.md"
    card.write_text(
        front_matter(summaries, hub) + "# DecisionLift\n\n"
        "How can a tabular predictor use text? DecisionLift compares features from a fixed target "
        "question with generic and fine-tuned embeddings. The decision model assigns probabilities "
        "to the answer options using the row’s text. The tabular predictor uses those probabilities "
        "alongside its other inputs. The same answers can help when added to an embedding even "
        "on a dataset where they score worse as its replacement.\n\n"
        "Start with **Findings** for the paired gains. **Prediction gains** explores the effects of "
        "different inputs, predictors, training sizes and fields. **Answer diagnostics** checks "
        "what the probabilities capture and how they respond to changes in the question. "
        "**Models & cost** brings the leaderboard, efficiency frontier and head-to-head comparisons "
        "together. **Datasets & reuse** lists tasks, downloads and contribution routes.\n\n"
        + _code_links(hub) +
        "Source datasets and model weights retain their publishers' licences.\n", encoding="utf-8", newline="\n")
    if labels is None:
        models = summaries["models"]
        field = "display_name" if "display_name" in models else "model"
        labels = dict(zip(models.component, models[field].fillna(models.component))) if field in models else {}
    attribution = ["", "## Dataset sources", "", "| Dataset | Pinned version | Source label at collection |",
                   "| --- | --- | --- |"]
    upstream = (hub or {}).get("upstream_sources", {})
    for meta in summaries["_sources"].get("datasets", []):
        terms = meta.get("licence") or "Licence unverified"
        if meta.get("licence_source"):
            terms = f"[{terms}]({meta['licence_source']})"
        label = f"[{meta['name']}]({meta['source']})" if meta.get("source") else meta["name"]
        mirror = upstream.get(meta["id"])
        if mirror and mirror[0] == meta["revision"]:
            label += f" · [MulTaBench copy]({mirror[1]})"
        attribution.append(f"| {label} | {meta['revision']} | {terms} |")
    repository = ((hub or {}).get("repository") or "").rstrip("/")
    if repository:
        attribution.extend(["", f"[Cite the software]({repository}/blob/main/CITATION.cff). "
                            "Record the snapshot identifier with any exported results."])
    attribution.extend(["", "These labels describe the study inputs. Check each original source before reuse. "
                        "Model weights keep their publishers' licences.",
                        "", "Use **Download** in the explorer for metric intervals, paired differences and "
                        "the catalogue. Each export identifies the snapshot in its file name."])
    snapshot = _payload(summaries, components, labels or {})
    for row in snapshot["datasets"]:
        if note := row.get("interpretation_note"):
            attribution.extend(["", f"**Interpretation.** {note}"])
    with card.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(attribution) + "\n")
    from decisionlift.reporting.benchmark import (
        fixed_model_comparisons,
        gain_after_tuning,
        matched_associations,
        verified_reference,
        within_task_links,
    )

    # The chart reduces over models. Keep same-model counts separate, including tiny effects.
    snapshot["fixed_model_checks"] = [
        dict(row, margin=margin)
        for margin in (0., .001, .01)
        for row in _records(fixed_model_comparisons(summaries, margin=margin, by_predictor=True))
    ]
    snapshot["matched_associations"] = _records(matched_associations(summaries))
    snapshot["within_task_links"] = _records(within_task_links(summaries))
    snapshot["after_tuning"] = _records(gain_after_tuning(summaries))
    reviews = (hub or {}).get("source_reviews", {})
    for row in snapshot["datasets"]:
        if row.get("id") in reviews:
            row.update(reviews[row["id"]])
    metrics = summaries.get("per_dataset")
    if metrics is not None and {"kind", "arm", "component", "dataset", "variant", "evaluation", "metric", "value", "status"} <= set(metrics):
        panel = metrics[metrics.evaluation.isin(("A1", "A2", "A3")) & metrics.kind.eq("decision")
                        & metrics.dataset.ne("_all") & metrics.status.eq("ok")]
        extra = metrics[metrics.evaluation.isin(("A1", "A2", "A3")) &
                        (metrics.kind.ne("decision") | metrics.dataset.eq("_all") | metrics.status.ne("ok"))]
        snapshot["controls"] = _records(extra)
        # Study references are downloadable separately from the paired B1 leaderboard.
        # Retain exact arm and variant names, including individual field omissions.
        context = metrics[metrics.evaluation.isin(("B1", "B2", "B3", "B4", "B6")) & metrics.status.eq("ok")
                          & metrics.metric.isin(("roc_auc", "roc_auc_ovr_macro", "r2"))]
        budget_plan = _budget_plan(summaries["_sources"]) if metrics.evaluation.eq("B5").any() else {}
        reference = verified_reference(summaries["_sources"], summaries["models"])
        budget = _label_budget(metrics, budget_plan, reference=reference)
        if not budget.empty:
            snapshot["label_budget"] = _records(budget)
            snapshot["columns"]["label_budget"] = list(budget.columns)
            snapshot["budget_curves"] = budget_plan.get("curves", {})
            snapshot["budget_version"] = budget.attrs["budget_version"]
        snapshot["context_scores"] = _records(context)
        snapshot["complements"] = _complement_cells(context, summaries["_sources"], summaries["models"])
        snapshot["columns"]["context_scores"] = list(context.columns)
        snapshot["panels"] = [
            {"evaluation": phase, "arm": arm, "variant": variant if pd.notna(variant) else None,
             "metric": metric, "cells": [[row.component, row.dataset, float(row.value)]
                                        for row in group.itertuples() if pd.notna(row.value) and math.isfinite(row.value)]}
            for (phase, arm, variant, metric), group in panel.groupby(
                ["evaluation", "arm", "variant", "metric"], dropna=False, observed=True)
        ]
    snapshot["repository"] = (hub or {}).get("repository") or repository_url()
    snapshot["hub"] = (hub or {}).get("dataset")
    revision = (hub or {}).get("dataset_revision")
    if revision:
        import re

        if not re.fullmatch(r"[0-9a-f]{40}", revision) or not re.fullmatch(
                r"[\w.-]+/[\w.-]+", snapshot["hub"] or ""):
            raise ValueError("Pinned site requires a Dataset name and full commit ID")
        snapshot["dataset_revision"] = revision
        if hub.get("downloads"):
            snapshot["downloads"] = hub["downloads"]
        with card.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"\n[Exact Dataset revision](https://huggingface.co/datasets/{snapshot['hub']}"
                         f"/tree/{revision}) · `{revision}`\n")
            if reviews:
                handle.write(f"\n[Source reviews and evidence](https://huggingface.co/datasets/{snapshot['hub']}"
                             f"/blob/{revision}/catalogue/datasets.csv)\n")
    from decisionlift.core.utils.serialization import digest

    # Two releases may have identical records but different reporting panels or approvals.
    snapshot["snapshot"] = revision or digest(snapshot)
    data = _inline_summary(snapshot)
    index = out / "index.html"
    from decisionlift.core.utils.files import atomic_text

    rule = ("Every positive gap counts. This rule changed after the first analysis."
            if snapshot["minimum_gap"] == 0 else
            "This earlier release requires at least 0.02 of remaining gap. Smaller gaps retain only raw scores.")
    atomic_text(index, PAGE.replace("__GAP_RULE__", rule).replace("__DATA__", data))
    write_site_manifest(out)
    return index


_ASSETS = Path(__file__).with_name("assets")


def _page() -> str:
    def assets(*names):
        return "\n".join((_ASSETS / name).read_text(encoding="utf-8") for name in names)

    code = assets("charts.js", "board.js", "explorer.js", "state.js", "insights.js", "comparisons.js",
                  "atlas.js", "answers.js", "home.js", "overview.js", "representations.js",
                  "field-effects.js", "findings.js", "gains-map.js", "budget.js", "frontier.js", "navigation.js")
    code = assets("snapshot.js").replace("__RENDER__", code)
    script_hash = base64.b64encode(hashlib.sha256(("\n" + code + "\n").encode()).digest()).decode()
    styles = assets("charts.css", "board.css", "explorer.css", "insights.css", "atlas.css", "answers.css", "home.css",
                    "overview.css", "frontier.css", "study.css", "gains-map.css", "budget.css")
    return assets("index.html").replace("__HASH__", script_hash).replace("__STYLE__", styles).replace("__CODE__", code)


PAGE = _page()
