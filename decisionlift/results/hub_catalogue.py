"""Small, deterministic navigation tables for the Hub. Never duplicate a data row."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pyarrow.parquet as pq

from decisionlift.results import artifacts, distribution, hub_layout, resources, summaries

# One definition drives both the card and the machine-readable directory.
TABLES = {
    "leaderboard": ("Overview", "Model scores and coverage"),
    "models": ("Overview", "Models and exact revisions"),
    "cost": ("Overview", "Extraction time and hardware"),
    "behaviour": ("Behaviour", "Answer quality, sensitivity and coverage"),
    "per_dataset": ("Behaviour", "Individual measures, similarity tests and controls"),
    "site_per_dataset": ("Behaviour", "Dataset scores and normalisation references"),
    "paired_gains": ("Prediction", "Gains on matched test folds"),
    "predictor_matrix": ("Prediction", "Comparisons across tabular predictors"),
    "rank_agreement": ("Prediction", "Agreement between rankings"),
    "metric_intervals": ("Uncertainty", "Intervals within datasets"),
    "model_differences": ("Uncertainty", "Paired differences between models"),
    "records": ("Reproduction", "Measurement keys and checksums"),
    "measurements": ("Reproduction", "Original JSON records in the record_json column"),
}


def _cell(value):
    """Match the safe representation sent to a spreadsheet, even for revision IDs."""
    if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@"))
                                   or value.startswith(("\r", "\t", "\n"))):
        return "'" + value
    return value


def _csv(rows, *, fields=None):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        # Keep spreadsheet applications from executing a third-party label as a formula.
        writer.writerow({k: _cell(v) for k, v in row.items()})
    return out.getvalue().encode("utf-8")


def datasets(suite, sources, *, private_assets, selection=None):
    policy = distribution.register(suite)
    inputs = {item["id"]: item for item in sources["datasets"]}
    if len(inputs) != len(sources["datasets"]) or set(inputs) != set(suite.datasets):
        raise ValueError("Dataset catalogue differs from the release")
    for key in suite.datasets:
        artifacts._part(key, "dataset")
        src, entry = inputs[key], policy.get(key, {})
        if entry and any(entry.get(k) != src.get(k) for k in ("source", "revision")):
            raise ValueError(f"{key}: source review does not cover this version")
        review = entry.get("assessment", {})
        ref = entry.get("multabench", {})
        intermediate = review.get("intermediate", {})
        mirror = (f"https://huggingface.co/datasets/{ref['repo']}/tree/{ref['revision']}"
                  if ref.get("repo") and ref.get("revision") else "")
        prepared = private_assets or (selection and key in selection.tables)
        yield {
            "dataset": key, "name": src["name"],
            "table": f"prepared/{key}/data.parquet" if prepared else "",
            "metadata": f"prepared/{key}/metadata.json" if prepared else "",
            "study_input": src["source"], "revision": src["revision"],
            "upstream_reference": mirror, "original_source": review.get("origin", src["source"]),
            "intermediate_data": intermediate.get("dataset", ""),
            "intermediate_work": intermediate.get("work", ""),
            "intermediate_licence": intermediate.get("licence", ""),
            "intermediate_evidence": intermediate.get("evidence", ""),
            "intermediate_scope": intermediate.get("scope", ""),
            "source_label": entry.get("source_label") or src.get("licence"),
            "terms": review.get("summary") or src.get("licence") or "Unverified",
            "finding": review.get("finding", "unresolved"), "checked": review.get("checked", ""),
            "scope": review.get("reason", ""), "next_check": entry.get("action", ""),
            "evidence": entry.get("evidence") or src.get("licence_source"),
            "additional_evidence": " | ".join(review.get("sources", [])),
        }


def source_reviews(rows, sources):
    """Match the display notes to this revision without altering the scored inputs."""
    inputs = {_cell(item["id"]): item for item in sources["datasets"]}
    reviews = {}
    for row in rows:
        item = inputs.get(row["dataset"])
        if (not item or item["id"] in reviews or row["study_input"] != _cell(item["source"])
                or row["revision"] != _cell(item["revision"])):
            raise ValueError("Source review differs from the release")
        scope = row["scope"]
        if row.get("intermediate_licence"):
            scope += " Shi et al. (2021) list " + row["intermediate_licence"] + "."
        reviews[item["id"]] = {"terms": row["terms"], "finding": row["finding"],
                        "scope": scope, "checked": row["checked"]}
    if reviews.keys() != {item["id"] for item in sources["datasets"]}:
        raise ValueError("Incomplete source review")
    return reviews


def read_reviews(root, suite):
    """A pinned Space can also render older releases with no review table."""
    path = artifacts.relative_member(root, "catalogue/datasets.csv")
    if not path.is_file():
        return {}
    meta = artifacts.relative_member(root, f"{suite}/summaries/sources.json")
    with path.open(encoding="utf-8", newline="") as stream:
        return source_reviews(csv.DictReader(stream), json.loads(meta.read_bytes()))


def partitions(suite):
    """Optional, label-free assignment of each ordered row to its outer test fold."""
    artifacts._part(suite.name, "suite")
    return Path(__file__).parents[1] / "suites" / "partitions" / (suite.name + ".parquet")


def partition_rows(suite):
    """Check all assignments, including their order, independently of any original observations."""
    import pyarrow as pa

    raw = partitions(suite).read_bytes()
    if artifacts.sha256_bytes(raw) != distribution.policy(suite)["partitions_sha256"]:
        raise ValueError("Fold catalogue checksum differs from the release")
    rules = distribution.register(suite)
    rows = pq.read_table(pa.BufferReader(raw)).to_pylist()
    if len(rows) != len(suite.datasets) or {r["dataset"] for r in rows} != set(suite.datasets):
        raise ValueError("Fold catalogue differs from the suite")
    for row in rows:
        ref = rules[row["dataset"]]["multabench"]
        if (row["split_id"] != ref["split_id"] or row["ordered_values_sha256"] != ref["study_frame_sha256"]
                or row["rows"] != ref["rows"] or len(row["test_fold_by_row"]) != row["rows"]
                or row["row_id"] != "csv:<zero-based row position>"
                or set(row["test_fold_by_row"]) != set(range(5))):
            raise ValueError("Fold catalogue differs from the dataset revision")
    return raw, {row["dataset"]: row for row in rows}


def paths(private_assets, suite=None, selection=None):
    names = {"catalogue/results.csv", "catalogue/datasets.csv"}
    if private_assets or (selection and selection.features):
        names.add("catalogue/features.csv")
    if suite is not None and partitions(suite).is_file():
        names.add("catalogue/partitions.parquet")
    return names


def build(suite, folder: Path, *, private_assets, selection=None):
    """Derive links only from a matching source inventory and actual staged resources."""
    locations = hub_layout.PATHS if hub_layout.organised(folder) else {}

    def member(name):
        return artifacts.relative_member(folder, locations.get(name, name))

    sources = json.loads(member("sources.json").read_bytes())
    if set(TABLES) != set(summaries.TABLES) | {"measurements"}:
        raise ValueError("Update the Hub catalogue for the new summary tables")
    result_rows = []
    for key, (section, title) in TABLES.items():
        name = f"{key}.parquet"
        count = pq.read_metadata(member(name)).num_rows
        if not count:
            continue
        result_rows.append({
            "section": section, "table": key, "description": title,
            "rows": count,
            "parquet": hub_layout.PATHS[name], "csv": hub_layout.PATHS.get(f"{key}.csv", ""),
        })
    files = {
        "catalogue/results.csv": _csv(result_rows, fields=("section", "table", "description", "rows", "parquet", "csv")),
        "catalogue/datasets.csv": _csv(list(datasets(suite, sources, private_assets=private_assets, selection=selection))),
    }
    assignment = partitions(suite)
    if assignment.is_file() or distribution.policy(suite).get("partitions_sha256"):
        files["catalogue/partitions.parquet"] = partition_rows(suite)[0]
    if private_assets or (selection and selection.features):
        inventory = json.loads(member("response-index.json").read_bytes())
        hashes = json.loads(member(resources.INDEX).read_bytes())["files"]
        rows = []
        for block in sorted(inventory["artifacts"], key=lambda b: (b["dataset"], b["component"], b["representation"])):
            key = block["component"], block["dataset"], block["representation"]
            if selection and key not in selection.features:
                continue
            path = resources.feature_path(*key)
            rows.append({"dataset": block["dataset"], "model": block["component"],
                         "revision": block["revision"], "view": block["representation"],
                         "rows": block["rows"], "path": path, "sha256": hashes[path]})
        selected = {row["path"] for row in rows}
        if (len(selected) != len(rows) or selected != {p for p in hashes if p.startswith("features/")}
                or (selection and len(rows) != len(selection.features))):
            raise ValueError("Feature catalogue does not match the archive inventory")
        files["catalogue/features.csv"] = _csv(rows)
    return files


def write(suite, folder, *, private_assets, selection=None):
    files = build(suite, folder, private_assets=private_assets, selection=selection)
    (folder / "catalogue").mkdir()
    for path, content in files.items():
        (folder / path).write_bytes(content)
