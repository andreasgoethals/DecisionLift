"""Dataset guide rendered from the same directory used by download clients."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from decisionlift.results import hub_catalogue, hub_layout


def guide(suite, folder: Path, summary, *, repo: str, space_link: str, private_assets: bool):
    url = f"https://huggingface.co/datasets/{repo}" if repo else ""

    def file(name, label):
        path = hub_layout.PATHS.get(name, name)
        return f"[{label}]({url}/resolve/main/{path}?download=true)" if url else f"`{path}`"

    def tree(name, label):
        return f"[{label}]({url}/tree/main/{name})" if url else f"`{name}/`"

    def link(label, address):
        return f"[{label}]({address})" if address else label

    sources = json.loads((folder / "sources.json").read_bytes())
    rows = list(hub_catalogue.datasets(suite, sources, private_assets=private_assets))
    models = {}
    if private_assets:
        inventory = json.loads((folder / "response-index.json").read_bytes())
        for block in inventory["artifacts"]:
            models.setdefault(block["component"], set()).add(block["dataset"])
    lines = [
        "# DecisionLift",
        "",
        space_link + file("leaderboard.csv", "Download scores") +
        " · [Code and protocol](https://github.com/andreasgoethals/DecisionLift)",
        "",
        "DecisionLift tests how decision models interpret text and how much their answers "
        "improve predictions from a table. Each release fixes the tasks, model versions and scoring rules.",
        "",
        "## Start here",
        "",
        "| I want to… | Open | What to look for |", "|---|---|---|",
        f"| Compare models | {file('leaderboard.csv', 'Leaderboard')} | Scores, uncertainty and coverage |",
        f"| Choose a result table | {file('catalogue/results.csv', 'Results index')} | "
        "One row per table with CSV and Parquet paths and row counts |",
        f"| Find a dataset | {file('catalogue/datasets.csv', 'Dataset index')} | "
        "Study inputs, original sources, versions and reuse conditions |",
    ]
    if private_assets:
        lines += [
            f"| Reuse a model's answers | {file('catalogue/features.csv', 'Feature index')} | "
            "One row per archive with model revision, input view, path and SHA-256 |",
        ]
    lines += [
        f"| Audit or extend a comparison | {file('measurements.parquet', 'Measurement records')} | "
        f"{summary['records']:,} records with the original JSON in `record_json` |",
    ]
    if hub_catalogue.partitions(suite).is_file():
        lines += [
            f"| Match rows to test folds | {file('catalogue/partitions.parquet', 'Row order and folds')} | "
            "One list per dataset. Position i is row csv:i, and the value is its held-out fold. |",
            "",
            "Use `decisionlift.api.multabench_dataset(dataset_id)` to load a pinned table directly from "
            "MulTaBench. The loader checks the ordered values and exact test folds.",
            "",
        ]
    lines.append("")
    if private_assets:
        lines += [
            f"**Access** · This private copy holds {len(rows)} prepared tables and "
            f"{len(inventory['artifacts']):,} feature blocks. Use a separate, clean release "
            "for public distribution of cleared files.",
            "",
        ]
    lines += [
        "## Results",
        "",
        "Choose CSV for spreadsheets or Parquet for typed analysis. The two formats contain "
        "the same summaries. Empty cells indicate missing measurements. A missing value has no rank.",
        "",
        "| Question | Table | Download |", "|---|---|---|",
    ]
    for key, (section, title) in hub_catalogue.TABLES.items():
        if not pq.read_metadata(folder / f"{key}.parquet").num_rows:
            continue
        links = [file(f"{key}.parquet", "Parquet")]
        if key + ".csv" in hub_layout.PATHS:
            links.insert(0, file(f"{key}.csv", "CSV"))
        lines.append(f"| {section} | {title} | {' · '.join(links)} |")
    lines += [
        "",
        "### Reading the scores",
        "",
        "A1 checks direct predictions, confidence and agreement. A2 measures responses to changed "
        "wording, field order, answer order and meaning. A3 compares which texts look similar "
        "to a decision model and a text encoder. The prediction tests compare gains on matched folds. "
        "Cost is measured in GPU seconds per 1,000 requests.",
        "",
        "The optional 0–100 profile gives equal weight to A1 and A2. Each measure uses fixed "
        "reference models within a dataset. Lower errors count as better, ties on a flat reference score 50 and "
        "values outside the reference range are clipped. We average across datasets for each "
        "measure, then across measures in a group. Incomplete groups stay blank. Similarity and "
        "cost are reported separately.",
        "",
        "## Datasets and source terms",
        "",
        "The [MIT licence](https://github.com/andreasgoethals/DecisionLift/blob/main/LICENSE) "
        "covers the project code. Each input retains its source terms. Review the evidence for the "
        "exact version, including any rights in the text, before redistributing. Model outputs and "
        "request identifiers require separate checks.",
        "",
        "The study uses the archived [MulTaBench](https://github.com/alanarazi7/MulTaBench) "
        "inputs. The dataset index distinguishes the study version from later mirrors. "
        "For Kickstarter, retain the original timestamp strings to reproduce this study.",
        "",
    ]
    if any(row["intermediate_licence"] for row in rows):
        lines += [
            "The rows marked **Shi et al.** came through an earlier benchmark. "
            "[Shi et al. (2021)](https://github.com/sxjscience/automl_multimodal_benchmark#license) "
            "released their modifications under CC BY-NC-SA 4.0. "
            "[Appendix C](https://arxiv.org/pdf/2111.02705#page=19) preserves the original data terms.",
            "",
        ]
    lines += ["| Dataset | Input | Evidence |", "|---|---|---|"]
    for row in rows:
        key = row["dataset"]
        name = tree(f"prepared/{key}", row["name"]) if private_assets else row["name"]
        source = link("Study", row["study_input"])
        if row["upstream_reference"]:
            source += " · " + link("MulTaBench Parquet", row["upstream_reference"])
        if row["intermediate_data"]:
            source += " · " + link("Shi et al.", row["intermediate_data"])
        if row["original_source"] != row["study_input"]:
            source += " · " + link("Origin", row["original_source"])
        extra = row["additional_evidence"].split(" | ")[0]
        evidence = link(row["terms"], row["evidence"])
        if extra and extra != row["evidence"]:
            evidence += " · " + link("Details", extra)
        lines.append(f"| {name} | {source} | {evidence} |")
    lines.append("")
    if private_assets:
        lines += [
            "## Reuse the prepared inputs and features",
            "",
            f"Choose a table in {tree('prepared', 'prepared')} or a model in {tree('features', 'features')}. "
            "The feature index supports filtering by dataset first. Use the same Dataset revision "
            "for inputs, answers and measurements.",
            "",
            "| Component | Datasets | Component | Datasets |", "|---|---:|---|---:|",
        ]
        cells = [f"{tree('features/' + key, key)} | {len(tasks)}" for key, tasks in sorted(models.items())]
        lines.extend(f"| {left} | {right} |" for left, right in zip(cells[::2], (cells + [' | '])[1::2]))
        lines += [
            "",
            "- `prepared/DATASET/data.parquet` preserves the study rows. The adjacent `metadata.json` "
            "records the columns, classes, source and test folds. Link row `i` to `csv:i` before sorting. "
            "Fit learned transformations inside training folds.",
            "- `features/MODEL/DATASET/VIEW.zip` contains `features.parquet`, `requests.parquet`, "
            "`identity.json` and `MANIFEST.json`. Choose `joint` for the combined text or "
            "`per_column` for separate fields. Weights, prompts and downstream predictions are excluded.",
            "",
        ]
    lines += [
        "## Reproduce a release",
        "",
        "The links above follow the current release. For a reproducible download replace `COMMIT` "
        "with the full Dataset commit shown in the explorer. The first command retrieves only the "
        "summary tables. Omit `--summaries-only` for the measurement records as well.",
        "",
        "```sh",
        f"decisionlift fetch --suite {suite.name} --revision COMMIT --summaries-only",
    ]
    if private_assets:
        item = min(inventory["artifacts"], key=lambda r: (r["dataset"], r["component"], r["representation"]))
        lines += [
            f"decisionlift fetch --prepared {item['dataset']} --revision COMMIT",
            f"decisionlift fetch --features {item['component']} {item['dataset']} {item['representation']} --revision COMMIT",
        ]
    lines += [
        "```", "",
        f"`{suite.name}` · protocol {suite.version} · " + file("release.json", "Release") + " · "
        + file("sources.json", "Scoring rules") + " · " + file("MANIFEST.json", "Result checksums"),
        "",
        f"Snapshot `{summary['snapshot_sha256']}`",
    ]
    return "\n".join(lines) + "\n"
