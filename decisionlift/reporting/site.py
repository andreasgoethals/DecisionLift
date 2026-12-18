"""Build a self-contained, offline explorer from verified release summaries.

The same files work locally and in a static Space. The browser never loads
a third-party script, contacts a model or runs a submitted prediction.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from decisionlift.reporting import style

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
            summary = (getattr(plugin, "catalog_entry", None) or {}).get("paper_summary", {})
            row.update(task=meta.task_type, target=meta.target, fields=list(meta.text_columns),
                       rows=summary.get("rows", meta.rows), structured=summary.get("non_text_columns"))
        entries.append(row)
    return entries


def _complement_cells(scores: pd.DataFrame, sources: dict, models: pd.DataFrame) -> list[dict]:
    """Describe the benefit of adding both sets of answers to three fixed baselines.

    Use the original reference roster so adding a contributor cannot change the
    comparison. Release only complete predictor-by-dataset panels. Preserve raw
    task units and the exact matched arms in the public download.
    """
    refs = (sources.get("answer_reporting") or {}).get("reference", {})
    predictors = sources["headline"].get("strong_predictors", [])
    tasks = [d["id"] for d in sources["datasets"]]
    if not refs or not predictors or not tasks or scores.empty:
        return []
    revisions = models[models.kind.eq("decision")].set_index("component").revision.to_dict()
    if any(revisions.get(c) != rev for c, rev in refs.items()):
        return []
    rows = []
    design = [
        ("B1", "non_text", None, None, "non_text_plus_both", None),
        ("B2", "non_text_plus_frozen_e5", "e5_small_v2", "per_column/32",
         "non_text_plus_both_plus_frozen_e5", "encoder-e5_small_v2+per_column/32"),
        ("B3", "non_text_plus_tar", "e5_small_v2_tar", "per_column/32",
         "non_text_plus_tar_plus_both", "encoder-e5_small_v2_tar+per_column/32"),
    ]
    keys = ["dataset", "predictor"]
    expected = pd.MultiIndex.from_product([tasks, predictors], names=keys)
    for phase, base_arm, component, variant, combined_arm, combined_view in design:
        phase_scores = scores[scores.evaluation.eq(phase)]
        base = phase_scores[phase_scores.arm.eq(base_arm)]
        if component is None:
            base = base[base.component.eq(base.predictor) & base.variant.isna()]
        else:
            base = base[base.component.eq(component) & base.variant.eq(variant)]
        plus = phase_scores[phase_scores.arm.eq(combined_arm) & phase_scores.component.isin(refs)]
        plus = plus[plus.variant.eq(combined_view) if combined_view else plus.variant.isna()]
        if base.duplicated(keys).any() or plus.duplicated(keys + ["component"]).any() or plus.empty:
            continue
        baseline = base.set_index(keys).reindex(expected)
        values = plus.pivot(index=keys, columns="component", values="value").reindex(index=expected, columns=list(refs))
        metrics = plus.pivot(index=keys, columns="component", values="metric").reindex(index=expected, columns=list(refs))
        if (values.isna().any(axis=None) or baseline.value.isna().any()
                or not metrics.eq(baseline.metric, axis=0).all(axis=None)):
            continue
        panel = baseline[["evaluation", "metric", "arm", "value"]].rename(columns={"value": "baseline"})
        panel["augmented_arm"] = combined_arm
        panel["models"] = len(refs)
        panel["median_score"] = values.median(axis=1)
        panel["change"] = panel.median_score - panel.baseline
        rows.extend(_records(panel.reset_index()))
    return rows


def _minimum_gap() -> float:
    from decisionlift.results.metrics import MINIMUM_HEADROOM

    return MINIMUM_HEADROOM


def payload(summaries: dict, labels: dict) -> dict:
    sources = summaries["_sources"]
    components = sorted(set(summaries["leaderboard"].component) | set(summaries["behaviour"].component))
    models = summaries["models"]
    if {"kind", "component", "display_name"} <= set(models):
        defaults = models[models.kind.eq("decision")].set_index("component").display_name.dropna().to_dict()
        labels = {**defaults, **labels}
    return {"suite": sources["suite"], "suite_version": sources["suite_version"], "records": sources["records"],
            "headline": sources["headline"], "cost_metric": sources.get("cost_metric", "gpu_seconds_per_1000_requests"),
            "dataset_count": len(sources.get("datasets", [])), "a2_checks": _a2_checks(summaries),
            "confidence_levels": sources.get("confidence_levels", {}),
            "answer_reporting": sources.get("answer_reporting"),
            "labels": {c: labels.get(c, c) for c in components},
            "minimum_gap": _minimum_gap(),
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
    return (f"The `license: mit` above covers the DecisionLift code and this page only {licence}; "
            "the data are not relicensed. The dataset table below identifies the sources used by this suite. "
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


def write_site_manifest(out: Path) -> Path:
    """`MANIFEST.json` with the SHA-256 of every page file (index, card, data/*.csv)."""
    from decisionlift.core.utils.files import atomic_text
    from decisionlift.results import artifacts

    files = {p.relative_to(out).as_posix(): {"sha256": artifacts.sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(Path(out).rglob("*")) if p.is_file() and p.name != artifacts.MANIFEST}
    target = Path(out) / artifacts.MANIFEST
    atomic_text(target, json.dumps({"schema": artifacts.MANIFEST_SCHEMA, "files": files}, indent=1) + "\n")
    return target


def build(summaries: dict, out: Path, *, labels: dict | None = None, hub: dict | None = None) -> Path:
    """Write `<out>/index.html`, `<out>/data/*.csv`, the card and `MANIFEST.json`; returns the index."""
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for name in DOWNLOADS:
        summaries[name].to_csv(out / "data" / f"{name}.csv", index=False, lineterminator="\n")
    card = out / "README.md"
    card.write_text(
        front_matter(summaries, hub) + "# DecisionLift\n\n"
        "Group A uses known outcomes to examine how decision models interpret text. "
        "Group B measures what the same answers add to a tabular predictor on matched test rows. "
        "Compare gains with extraction time to judge where additional calls may be worthwhile.\n\n"
        + _code_links(hub) +
        "Source datasets and model weights retain their publishers' licences.\n", encoding="utf-8", newline="\n")
    if labels is None:
        models = summaries["models"]
        field = "display_name" if "display_name" in models else "model"
        labels = dict(zip(models.component, models[field].fillna(models.component))) if field in models else {}
    attribution = ["", "## Dataset sources", "", "| Dataset | Pinned version | Source label at collection |",
                   "| --- | --- | --- |"]
    for meta in summaries["_sources"].get("datasets", []):
        terms = meta.get("licence") or "Licence unverified"
        if meta.get("licence_source"):
            terms = f"[{terms}]({meta['licence_source']})"
        label = f"[{meta['name']}]({meta['source']})" if meta.get("source") else meta["name"]
        attribution.append(f"| {label} | {meta['revision']} | {terms} |")
    attribution.extend(["", "These labels describe the study inputs. Check each original source before reuse. "
                        "Model weights keep their publishers' licences.",
                        "", "Use **Download** in the explorer for metric intervals, paired differences and "
                        "the catalogue. Each export identifies the snapshot in its file name."])
    with card.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(attribution) + "\n")
    snapshot = payload(summaries, labels or {})
    from decisionlift.reporting.benchmark import matched_associations

    snapshot["matched_associations"] = _records(matched_associations(summaries))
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
    data = json.dumps(snapshot, sort_keys=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    index = out / "index.html"
    from decisionlift.core.utils.files import atomic_text

    atomic_text(index, PAGE.replace("__DATA__", data))
    write_site_manifest(out)
    return index


_ASSETS = Path(__file__).with_name("assets")


def _page() -> str:
    def assets(*names):
        return "\n".join((_ASSETS / name).read_text(encoding="utf-8") for name in names)

    code = assets("charts.js", "board.js", "explorer.js", "state.js", "insights.js", "comparisons.js",
                  "atlas.js", "answers.js", "home.js", "overview.js", "representations.js", "navigation.js")
    script_hash = base64.b64encode(hashlib.sha256(("\n" + code + "\n").encode()).digest()).decode()
    styles = assets("charts.css", "board.css", "explorer.css", "insights.css", "atlas.css", "answers.css", "home.css", "overview.css")
    return assets("index.html").replace("__HASH__", script_hash).replace("__STYLE__", styles).replace("__CODE__", code)


PAGE = _page()
