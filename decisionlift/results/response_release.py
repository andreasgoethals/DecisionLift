"""Materialize the scored open-weight response blocks as portable, checksummed Parquet."""

import json
from pathlib import Path

from decisionlift.core.utils.files import atomic_text
from decisionlift.core.utils.locking import file_lock
from decisionlift.results import artifacts, store


def verify_response_release(index: Path, directory: Path) -> int:
    """Verify every file against the portable index without SQLite, model weights or raw rows."""
    doc = json.loads(Path(index).read_text(encoding="utf-8"))
    if doc.get("schema") != "decisionlift.response-index/1":
        raise ValueError("Unknown response index schema")
    root = Path(directory).resolve()
    seen = set()
    for row in doc["artifacts"]:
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
    if (len(models), len(datasets)) != (doc["models"], doc["datasets"]) or (
        not seen or len(seen) != len(models) * len(datasets) * 2
    ):
        raise ValueError("The response index is missing release coverage")
    return len(seen)


def export_suite(suite, records: Path, destination: Path, databases: Path) -> dict:
    """Only complete Group A participants enter the public response bundle."""
    expected = {}
    revisions = {}
    for _, record in store.iter_records(suite.name, records, evaluation="A1"):
        dataset, component = record.dataset.name, record.component
        if dataset == store.ALL_DATASETS or component.kind != "decision":
            continue
        if revisions.setdefault(component.name, component.revision) != component.revision:
            raise ValueError(f"{component.name}: different model revisions in the scored release")
        expected.setdefault(component.name, set()).add(dataset)
    if not expected or any(datasets != set(suite.datasets) for datasets in expected.values()):
        raise ValueError("The A1 records must cover every suite dataset for each participating model")
    destination = Path(destination).resolve()
    entries = []
    for dataset in suite.datasets:
        db = Path(databases) / (dataset + ".sqlite3")
        if not db.is_file():
            raise FileNotFoundError(f"Missing full response store: {db}")
        release = {"suite": suite.name, "dataset": dataset, "revisions": revisions}
        found = artifacts.export_responses(db, destination, components=expected, release=release)
        pairs = {(item["component"], item["representation"]) for item in found}
        if len(pairs) != len(found) or pairs != {(c, v) for c in expected for v in ("joint", "per_column")}:
            raise ValueError(f"{dataset}: missing or ambiguous full response blocks")
        if len({item["rows"] for item in found}) != 1:
            raise ValueError(f"{dataset}: response blocks disagree on the number of source rows")
        for item in found:
            item["folder"] = Path(item["folder"]).relative_to(destination).as_posix()
        entries.extend(found)
    document = {"schema": "decisionlift.response-index/1", "suite": suite.name,
                "suite_version": suite.version, "datasets": len(suite.datasets), "models": len(expected),
                "artifacts": sorted(entries, key=lambda x: (x["component"], x["dataset"], x["representation"]))}
    index = destination / "response-index.json"
    with file_lock(destination / ".locks" / "response-index.lock"):
        if index.is_file():
            old = json.loads(index.read_text(encoding="utf-8"))
            previous = {e["artifact_id"]: e for e in old["artifacts"]}
            current = {e["artifact_id"]: e for e in document["artifacts"]}
            if (old["suite"], old["suite_version"]) != (suite.name, suite.version) or any(
                current.get(key) != value for key, value in previous.items()
            ):
                raise ValueError("A different release already owns this response index")
        atomic_text(index, json.dumps(document, indent=1, sort_keys=True) + "\n")
    return document
