"""Dataset guide rendered from the same directory used by download clients."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from decisionlift.results import hub_catalogue, hub_layout


def protocol_link(suite) -> str:
    """Return a Markdown link only for an explicitly configured public web address."""
    url = (suite.hub or {}).get("repository")
    if not isinstance(url, str) or any(c.isspace() or c in "()<>\\" for c in url):
        return ""
    try:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.hostname or parts.username is not None:
            return ""
    except ValueError:
        return ""
    return f"[Code and protocol]({url})"


def guide(suite, folder: Path, summary, *, repo: str, space_link: str, private_assets: bool, selection=None):
    url = f"https://huggingface.co/datasets/{repo}" if repo else ""

    def file(name, label):
        path = hub_layout.PATHS.get(name, name)
        return f"[{label}]({url}/resolve/main/{path}?download=true)" if url else f"`{path}`"

    def tree(name, label):
        return f"[{label}]({url}/tree/main/{name})" if url else f"`{name}/`"

    def link(label, address):
        return f"[{label}]({address})" if address else label

    sources = json.loads((folder / "sources.json").read_bytes())
    rows = list(hub_catalogue.datasets(suite, sources, private_assets=private_assets, selection=selection))
    measured = {key for key in hub_catalogue.TABLES if pq.read_metadata(folder / f"{key}.parquet").num_rows}
    primary = (file("leaderboard.csv", "Download scores") if "leaderboard" in measured else
               file("catalogue/results.csv", "Results index"))
    models = {}
    blocks = []
    if private_assets or selection:
        inventory = json.loads((folder / "response-index.json").read_bytes())
        for block in inventory["artifacts"]:
            if selection and (block["component"], block["dataset"], block["representation"]) not in selection.features:
                continue
            models.setdefault(block["component"], set()).add(block["dataset"])
            blocks.append(block)
    prepared = [row for row in rows if row["table"]]
    upstream = {row["dataset"] for row in rows if row["upstream_reference"]}
    suite_arg = "" if suite.name == "decisionlift-v1" else f', suite="{suite.name}"'
    lines = [
        "# DecisionLift",
        "",
        " · ".join(filter(None, [space_link.removesuffix(" · "), primary, protocol_link(suite)])),
        "",
        "How do decision models interpret text, and when do their answers improve prediction? "
        "DecisionLift studies both questions using the same responses. Compare model behaviour, "
        "changes in predictive performance and extraction time on a fixed set of tasks.",
        "",
    ]
    if "leaderboard" in measured and repo:
        lines += [
            "## Read just the leaderboard",
            "",
            "Install `huggingface_hub`, `pandas` and `pyarrow`. Sign in first for a private release. "
            "Save the printed revision to repeat this download later.",
            "",
            "```python",
            "import pandas as pd",
            "from huggingface_hub import HfApi, hf_hub_download",
            f"repo = {repo!r}",
            "revision = HfApi().dataset_info(repo).sha",
            f"path = hf_hub_download(repo, {hub_layout.PATHS['leaderboard.parquet']!r}, "
            "repo_type='dataset', revision=revision)",
            "print(revision, pd.read_parquet(path).head())",
            "```",
            "",
        ]
    lines += ["## Start here", "", "| I want to… | Open | What to look for |", "|---|---|---|"]
    if "leaderboard" in measured:
        lines.append(f"| Compare models | {file('leaderboard.csv', 'Leaderboard')} | Scores, uncertainty and coverage |")
    lines += [
        f"| Choose a result table | {file('catalogue/results.csv', 'Results index')} | "
        "One row per table with CSV and Parquet paths and row counts |",
        f"| Find a dataset | {file('catalogue/datasets.csv', 'Dataset index')} | "
        "Study inputs, original sources, versions and reuse conditions |",
    ]
    if blocks:
        lines += [
            f"| Reuse a model's answers | {file('catalogue/features.csv', 'Feature index')} | "
            "One row per archive with model revision, input view, path and SHA-256 |",
        ]
    if "measurements" in measured:
        lines.append(f"| Audit or extend a comparison | {file('measurements.parquet', 'Measurement records')} | "
                     f"{summary['records']:,} records with the original JSON in `record_json` |")
    if hub_catalogue.partitions(suite).is_file():
        lines += [
            f"| Match rows to test folds | {file('catalogue/partitions.parquet', 'Row order and folds')} | "
            "One list per dataset. Position i is row csv:i, and the value is its held-out fold. |",
            "",
            f"Use `decisionlift.api.partition_index(dataset_id{suite_arg})` for the row IDs, held-out folds "
            "and fingerprints." + (
                f" For the linked MulTaBench datasets, `decisionlift.api.multabench_dataset(dataset_id{suite_arg})` "
                "loads the pinned table and verifies the ordered values and folds." if upstream else ""
            ),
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
    if selection:
        lines += [
            f"This edition includes {len(prepared)} prepared tables and {len(blocks)} reusable feature blocks. "
            "The remaining datasets link to their upstream releases.",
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
        if key not in measured:
            continue
        links = [file(f"{key}.parquet", "Parquet")]
        if key + ".csv" in hub_layout.PATHS:
            links.insert(0, file(f"{key}.csv", "CSV"))
        lines.append(f"| {section} | {title} | {' · '.join(links)} |")
    lines += [
        "",
        "### Reading the scores",
        "",
        "**Behaviour** · A1 uses known outcomes to examine what a model infers from text and how well "
        "its confidence reflects accuracy. A2 varies the wording, field order, answer order and meaning. "
        "A3 compares which texts look similar to a decision model and to a text encoder.",
        "",
        "**Added value** · The tabular predictor makes the final prediction. Compare it with and without "
        "decision features on the same held-out rows. The primary score measures how much of the remaining "
        "gap to a perfect score the features close. Negative values mean performance fell. "
        "The cost table reports GPU seconds per 1,000 requests to extract the features.",
        "",
        "The optional 0–100 profile gives equal weight to A1 and A2. Each measure uses fixed "
        "reference models within a dataset. Lower errors count as better, ties on a flat reference score 50 and "
        "values outside the reference range are clipped. We average across datasets for each "
        "measure, then across measures in a group. Incomplete groups stay blank. Similarity and "
        "cost are reported separately.",
        "",
        "## Datasets and source terms",
        "",
        "The MIT licence covers the DecisionLift package. Each input retains its source terms. "
        "Review the evidence for the "
        "exact version, including any rights in the text, before redistributing. Model outputs and "
        "request identifiers require separate checks.",
        "",
    ]
    if upstream:
        lines += [
            "The rows linked to [MulTaBench](https://github.com/alanarazi7/MulTaBench) use archived inputs. "
            "The dataset index distinguishes the study version from later mirrors." + (
                " For Kickstarter, retain the original timestamp strings to reproduce this study."
                if "BIN_TEXT_KICKSTARTER_FUNDING" in upstream else ""
            ),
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
        name = tree(f"prepared/{key}", row["name"]) if row["table"] else row["name"]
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
    if selection:
        lines.extend(["### Terms for the included files", ""])
        for approved in selection.require_approved(suite, inventory, sources):
            lines.append(f"- `{approved['dataset']}/{approved['asset']}` · {approved['terms']} · {approved['attribution']}")
        lines.append("")
    if prepared or blocks:
        lines.extend(["## Reuse the files", "", "Pin the same Dataset revision for all downloads.", ""])
    if prepared:
        lines += [
            f"Choose a dataset in {tree('prepared', 'prepared')}. The Parquet file preserves column and row order. "
            "The adjacent `metadata.json` records the columns, classes, source and test folds. "
            "Link row `i` to `csv:i` before sorting. Fit learned transformations inside training folds.",
            "",
        ]
    if blocks:
        lines += [
            f"Browse {tree('features', 'features')} by model or filter the feature index by dataset and view.",
            "",
            "| Component | Datasets | Component | Datasets |", "|---|---:|---|---:|",
        ]
        cells = [f"{tree('features/' + key, key)} | {len(tasks)}" for key, tasks in sorted(models.items())]
        lines.extend(f"| {left} | {right} |" for left, right in zip(cells[::2], (cells + [' | '])[1::2]))
        lines += [
            "",
            "`features/MODEL/DATASET/VIEW.zip` contains `features.parquet`, `requests.parquet`, "
            "`identity.json` and `MANIFEST.json`. Choose `joint` for the combined text or "
            "`per_column` for separate fields. Weights, prompts and downstream predictions are excluded.",
            "",
        ]
    repo_arg = f" --repo {repo}" if repo and repo != (suite.hub or {}).get("dataset") else ""
    lines += [
        "## Reproduce a release",
        "",
        "The links above follow the current release. For a reproducible download replace `COMMIT` "
        "with the full Dataset commit shown in the explorer. The first command retrieves only the "
        "summary tables. Omit `--summaries-only` for the measurement records as well.",
        "",
        "```sh",
        f"decisionlift fetch --suite {suite.name}{repo_arg} --revision COMMIT --summaries-only",
    ]
    if prepared:
        lines.append(f"decisionlift fetch --prepared {prepared[0]['dataset']}{repo_arg} --revision COMMIT")
    if blocks:
        item = min(blocks, key=lambda r: (r["dataset"], r["component"], r["representation"]))
        lines.append(f"decisionlift fetch --features {item['component']} {item['dataset']} {item['representation']} "
                     f"--revision COMMIT{repo_arg}")
    lines += [
        "```", "",
        f"`{suite.name}` · protocol {suite.version} · " + file("release.json", "Release") + " · "
        + file("sources.json", "Scoring rules") + " · " + file("MANIFEST.json", "Result checksums"),
        "",
        f"Snapshot `{summary['snapshot_sha256']}`",
    ]
    return "\n".join(lines) + "\n"
