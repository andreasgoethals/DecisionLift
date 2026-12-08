"""Materialize the scored open-weight response blocks as portable, checksummed Parquet."""

import json
from pathlib import Path

from decisionlift.core.utils.files import atomic_text
from decisionlift.core.utils.locking import file_lock
from decisionlift.results import artifacts, store


def verify_response_release(index: Path, directory: Path, *, components=None) -> int:
    """Verify every file against the portable index without SQLite, model weights or raw rows."""
    doc = json.loads(Path(index).read_text(encoding="utf-8"))
    if doc.get("schema") != "decisionlift.response-index/1":
        raise ValueError("Unknown response index schema")
    components = None if components is None else set(components)
    if components == set():
        return 0
    root = Path(directory).resolve()
    seen = set()
    for row in doc["artifacts"]:
        if components and row["component"] not in components:
            continue
        key = row["component"], row["dataset"], row["representation"]
        folder = (root / row["folder"]).resolve()
        if (key in seen or key[2] not in {"joint", "per_column"} or not folder.is_relative_to(root)
                or not folder.is_dir() or artifacts.verify_manifest(folder)):
            raise ValueError(f"{key}: incomplete, repeated or invalid response directory")
        seen.add(key)
        meta = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
        if (meta["schema"] != "decisionlift.responses/1" or meta["suite"] != doc["suite"]
                or (meta["component"], meta["dataset"], meta["representation"]) != key
                or (meta["artifact_id"], meta["revision"], meta["row_count"]) !=
                   (row["artifact_id"], row["revision"], row["rows"])):
            raise ValueError(f"{key}: source identity differs from the release index")
        for table in ("features", "requests"):
            filename = table + ".parquet"
            if not (meta["sha256"][filename] == row[table + "_sha256"] == artifacts.sha256_file(folder / filename)):
                raise ValueError(f"{key}: {table} checksum differs from the release index")
    models, datasets = {k[0] for k in seen}, {k[1] for k in seen}
    if (len(models), len(datasets)) != (len(components) if components else doc["models"], doc["datasets"]) or (
        not seen or len(seen) != len(models) * len(datasets) * 2
    ):
        raise ValueError("The response index is missing release coverage")
    return len(seen)


def export_suite(suite, records: Path, destination: Path, databases: Path, *, components=None) -> dict:
    """Append complete participants. Existing participants keep their released files and hashes.

    The index has ONE location, the tracked `results/<suite>/response-index.json` of the records
    root; its folders are relative to `destination` (normally `results/<suite>/artifacts/responses`).
    """
    components = None if components is None else set(components)
    if components == set():
        raise ValueError("Select at least one component to publish")
    destination = Path(destination).resolve()
    index = store.response_index_path(suite.name, records)
    with file_lock(store.lock_path(records, f"response-index-{suite.name}")):
        old = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
        if old and (old.get("schema"), old.get("suite"), old.get("suite_version")) != (
                "decisionlift.response-index/1", suite.name, suite.version):
            raise ValueError("A different release already owns this response index")
        entries = list(old.get("artifacts", ()))
        prior = {}
        for row in entries:
            cells = prior.setdefault(row["component"], {})
            key = row["dataset"], row["representation"]
            if key in cells:
                raise ValueError("Duplicate response block in the existing index")
            cells[key] = row
        panel = {(d, v) for d in suite.datasets for v in ("joint", "per_column")}
        if old and (old.get("models") != len(prior) or old.get("datasets") != len(suite.datasets)):
            raise ValueError("Existing response release has inconsistent coverage totals")
        if any(set(cells) != panel for cells in prior.values()):
            raise ValueError("Existing response release has incomplete dataset coverage")
        expected, revisions = {}, {}
        wanted = set(components or ())
        for _, record in store.iter_records(suite.name, records, evaluation="A1"):
            dataset, participant = record.dataset.name, record.component
            if (dataset == store.ALL_DATASETS or participant.kind != "decision"
                    or wanted and participant.name not in wanted):
                continue
            if revisions.setdefault(participant.name, participant.revision) != participant.revision:
                raise ValueError(f"{participant.name}: different model revisions in the scored release")
            expected.setdefault(participant.name, set()).add(dataset)
        if not expected or wanted - expected.keys() or any(v != set(suite.datasets) for v in expected.values()):
            raise ValueError("The A1 records must cover every suite dataset for each requested model")
        for model in prior.keys() & expected.keys():
            if any(row["revision"] != revisions[model] for row in prior[model].values()):
                raise ValueError(f"{model}: existing response revision differs")
        # Reusing a publication never reads the large response blobs. When its source is
        # installed, compare the pinned identities before accepting a retry of the same model.
        retained = prior.keys() & expected.keys()
        if retained:
            for dataset in suite.datasets:
                db = Path(databases) / (dataset + ".sqlite3")
                if not db.is_file():
                    continue
                identities = {(r["provider"], r["representation"], r["artifact_id"], r["version"])
                              for r in artifacts.response_artifacts(db) if r["dataset"] == dataset}
                for model in retained:
                    for view in ("joint", "per_column"):
                        row = prior[model][dataset, view]
                        if (model, view, row["artifact_id"], row["revision"]) not in identities:
                            raise ValueError(f"{model}/{dataset}/{view}: source differs from the published identity")
        new = expected.keys() - prior.keys()
        if not new:
            verify_response_release(index, destination, components=wanted or set(expected))
            return old
        for dataset in suite.datasets:
            db = Path(databases) / (dataset + ".sqlite3")
            if not db.is_file():
                raise FileNotFoundError(f"Missing full response store: {db}")
            found = artifacts.export_responses(db, destination, components=new, release={
                "suite": suite.name, "dataset": dataset, "revisions": revisions})
            keys = {(item["component"], item["representation"]) for item in found}
            if len(keys) != len(found) or keys != {(c, v) for c in new for v in ("joint", "per_column")}:
                raise ValueError(f"{dataset}: missing or ambiguous full response blocks")
            row_counts = {c[(dataset, "joint")]["rows"] for c in prior.values()}
            if len(row_counts.union(item["rows"] for item in found)) != 1:
                raise ValueError(f"{dataset}: response blocks disagree on the number of source rows")
            for item in found:
                item["folder"] = Path(item["folder"]).relative_to(destination).as_posix()
            entries.extend(found)
        document = {"schema": "decisionlift.response-index/1", "suite": suite.name,
                    "suite_version": suite.version, "datasets": len(suite.datasets), "models": len(set(prior) | new),
                    "artifacts": sorted(entries, key=lambda x: (x["component"], x["dataset"], x["representation"]))}
        atomic_text(index, json.dumps(document, indent=1, sort_keys=True) + "\n")
        return document
