"""Materialize the scored open-weight response blocks as portable, checksummed Parquet."""

import hashlib
import io
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

from decisionlift.core.utils.files import atomic_text
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts, response_packs, store


def _index(index):
    doc = json.loads(Path(index).read_text(encoding="utf-8"))
    if doc.get("schema") != "decisionlift.response-index/1":
        raise ValueError("Unknown response index schema")
    return doc


def _dataset_digest(features, meta):
    import pandas as pd

    ids = pd.read_parquet(features, columns=["row_id"])["row_id"]
    if len(ids) != meta["row_count"] or not ids.is_unique or ids.isna().any():
        raise ValueError("Invalid feature row identifiers")
    return artifacts.response_dataset_digest(meta, ids.tolist())


def _verified_block(suite, root, row, bindings=None):
    key = row["component"], row["dataset"], row["representation"]
    expected = f"{key[0]}/{key[1]}/{key[2]}__{row['artifact_id'][:16]}"
    if row["folder"] != expected:
        raise ValueError(f"{key}: response directory differs from the declared identity")
    folder = artifacts.relative_member(root, row["folder"])
    required = {artifacts.MANIFEST, "features.parquet", "requests.parquet", "identity.json"}
    if folder.is_dir() and (extra := sorted(f.name for f in folder.iterdir() if f.name not in required)):
        raise ValueError(f"{key}: incomplete or invalid response directory, unexpected file {folder / extra[0]}")
    if (key[2] not in {"joint", "per_column"} or not folder.is_dir()
            or {f.name for f in folder.iterdir()} != required
            or any((folder / f).is_symlink() for f in required)
            or artifacts.verify_manifest(folder)):
        raise ValueError(f"{key}: incomplete or invalid response directory")
    meta = json.loads((folder / "identity.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / artifacts.MANIFEST).read_text(encoding="utf-8"))
    _check_identity(suite, row, meta, manifest)
    if bindings is not None and bindings.get(key[1]) != _dataset_digest(folder / "features.parquet", meta):
        raise ValueError(f"{key}: dataset identity, class order or row IDs differ from the release index")
    return folder, meta


def _check_identity(suite, row, meta, manifest):
    key = row["component"], row["dataset"], row["representation"]
    if digest(meta) != row.get("identity_sha256"):
        raise ValueError(f"{key}: response metadata differs from the release index")
    if (meta["schema"] != "decisionlift.responses/1" or meta["suite"] != suite
            or (meta["component"], meta["dataset"], meta["representation"]) != key
            or (meta["artifact_id"], meta["revision"], meta["row_count"]) !=
               (row["artifact_id"], row["revision"], row["rows"])):
        raise ValueError(f"{key}: source identity differs from the release index")
    for table in ("features", "requests"):
        filename = table + ".parquet"
        if not (meta["sha256"][filename] == row[table + "_sha256"] == manifest["files"][filename]["sha256"]):
            raise ValueError(f"{key}: {table} checksum differs from the release index")


def _feature_source(root, row, doc, *, bind=False):
    """Hash the request stream without extracting it. Retain at most one feature block."""
    if not response_packs.packed(root, row):
        folder, meta = _verified_block(doc["suite"], root, row)
        features = folder / "features.parquet"
    else:
        actual = {}
        for name, size, stream in response_packs.block_files(root, row, doc):
            if name == artifacts.MANIFEST:
                manifest = json.load(stream)
                continue
            if name == "requests.parquet":
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                raw = stream.read()
                checksum = artifacts.sha256_bytes(raw)
                if name == "identity.json":
                    meta = json.loads(raw)
                else:
                    features = io.BytesIO(raw)
            actual[name] = {"sha256": checksum, "bytes": size}
        if manifest.get("schema") != artifacts.MANIFEST_SCHEMA or manifest.get("files") != actual:
            raise ValueError("Incomplete or invalid response directory in archive")
        _check_identity(doc["suite"], row, meta, manifest)
    if bind and "dataset_sha256" in doc and (
        doc["dataset_sha256"].get(row["dataset"]) != _dataset_digest(features, meta)
    ):
        raise ValueError("Dataset identity, class order or row IDs differ from the release index")
    return features, meta


def inventory(index, directory, suite, *, verify=False):
    """Report local availability against the release index for directories and archives."""
    doc = _index(index)
    if doc["suite"] != suite:
        raise ValueError("Wrong suite in response index")
    rows = []
    for row in doc["artifacts"]:
        folder = artifacts.relative_member(directory, row["folder"])
        required = (artifacts.MANIFEST, "features.parquet", "requests.parquet", "identity.json")
        status = "absent"
        packed = response_packs.packed(directory, row)
        if folder.exists() or packed:
            status = "present" if packed or all((folder / f).is_file() for f in required) else "partial"
            if verify:
                _feature_source(directory, row, doc, bind=True)
                status = "verified"
        rows.append({**row, "local_status": status})
    return rows


def load_features(index: Path, directory: Path, *, component: str, dataset: str,
                  representation: str, row_ids=None, data_identity=None, revision=None, expected_suite=None):
    """Read one verified block as a DataFrame keyed by row_id, without any inference.

    Only this block needs to be installed. If provided, row_ids must be an exact permutation
    of the released identifiers. Pass the original data_identity to reject a different
    dataset revision even if the row numbers were reused. Missing text stays missing.
    The portable identity, including
    class order and model revision, is available in frame.attrs["decisionlift"].
    """
    import pandas as pd

    doc = _index(index)
    if expected_suite is not None and doc["suite"] != expected_suite:
        raise ValueError("The response index belongs to a different suite")
    rows = [r for r in doc["artifacts"] if (r["component"], r["dataset"], r["representation"])
            == (component, dataset, representation)]
    if len(rows) != 1:
        raise ValueError("Expected one indexed response block for the selected component, dataset and view")
    features, meta = _feature_source(directory, rows[0], doc)
    if revision is not None and meta["revision"] != revision:
        raise ValueError("Released model revision differs from the requested revision")
    if data_identity is not None and meta["data_identity"] != data_identity:
        raise ValueError("The release index does not establish this data_identity")
    frame = pd.read_parquet(features)
    if (list(frame.columns) != ["row_id", *meta["feature_columns"]] or len(frame) != meta["row_count"]
            or not frame.columns.is_unique or frame["row_id"].isna().any()
            or any(not pd.api.types.is_numeric_dtype(frame[c]) for c in meta["feature_columns"])):
        raise ValueError("Released feature schema or row identities differ from the manifest")
    if "dataset_sha256" in doc and (
        doc["dataset_sha256"].get(dataset) != artifacts.response_dataset_digest(meta, frame["row_id"].tolist())
    ):
        raise ValueError("Released dataset identity, class order or row IDs differ from the release index")
    frame = frame.set_index("row_id", verify_integrity=True)
    if row_ids is not None:
        requested = pd.Index(row_ids, name="row_id")
        if (not requested.is_unique or len(requested) != len(frame)
                or not requested.isin(frame.index).all()):
            raise ValueError("row_ids must match the released rows exactly, without duplicates")
        frame = frame.loc[requested]
    frame.attrs["decisionlift"] = meta
    return frame


def verify_response_release(index: Path, directory: Path, *, components=None) -> int:
    """Verify every file against the portable index without SQLite, model weights or raw rows."""
    doc = _index(index)
    components = None if components is None else set(components)
    if components == set():
        raise ValueError("Select at least one component to verify")
    root = Path(directory).resolve()
    seen, revisions, counts, identities = set(), {}, {}, {}
    for row in doc["artifacts"]:
        if components and row["component"] not in components:
            continue
        key = row["component"], row["dataset"], row["representation"]
        if (key in seen or revisions.setdefault(key[0], row["revision"]) != row["revision"]
                or counts.setdefault(key[1], row["rows"]) != row["rows"]):
            raise ValueError(f"{key}: repeated or inconsistent response block")
        _, meta = _feature_source(root, row, doc, bind=True)
        identity = (meta["data_identity"], meta.get("class_labels"))
        if identities.setdefault(key[1], identity) != identity:
            raise ValueError(f"{key}: dataset identity or class order changed between feature blocks")
        seen.add(key)
    models, datasets = {k[0] for k in seen}, {k[1] for k in seen}
    if (len(models), len(datasets)) != (len(components) if components else doc["models"], doc["datasets"]) or (
        not seen or len(seen) != len(models) * len(datasets) * 2
    ):
        raise ValueError("The response index is missing release coverage")
    return len(seen)


def export_suite(suite, records: Path, destination: Path, databases: Path, *, components=None, pack_new=False) -> dict:
    """Append complete participants. Existing participants keep their released files and hashes.

    With pack_new the only new permanent feature artifact is one ZIP per participant.
    Raw per-block files exist only in operating-system scratch during assembly.
    The index has ONE location, the tracked `results/<suite>/response-index.json` of the records
    root; its folders are relative to `destination` (normally `results/<suite>/artifacts/responses`).
    """
    components = None if components is None else set(components)
    if components == set():
        raise ValueError("Select at least one component to publish")
    destination = Path(destination).resolve()
    index = store.response_index_path(suite.name, records)
    with file_lock(store.lock_path(records, f"response-index-{suite.name}")), ExitStack() as staging:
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
        new = expected.keys() - prior.keys()
        retained = prior.keys() & expected.keys()
        # A Git checkout may have its index and no payloads. Stage whole absent
        # participants off-tree. Never shadow partial or legacy installations.
        fresh = {model for model in new | retained if pack_new
                 and not artifacts.relative_member(destination, model).exists()
                 and not (destination / (model + ".zip")).exists()}
        for model in sorted(new):
            response_packs.require_no_archive(destination, model)
        scratch = (Path(staging.enter_context(tempfile.TemporaryDirectory(prefix="decisionlift-release-"))).resolve()
                   if fresh else None)
        expanded = scratch / "blocks" if scratch else destination
        if prior and set(old.get("dataset_sha256", {})) != set(suite.datasets) and new:
            fresh -= retained  # Upgrading legacy bindings needs every block in the same root.
        restore = retained & fresh
        if retained:
            for dataset in suite.datasets:
                db = Path(databases) / (dataset + ".sqlite3")
                # Git carries the index, while new checkouts have no bulk Parquet files.
                # Reconstruct only absent blocks, using the exact indexed IDs and hashes.
                # A damaged or changed existing block must fail verification, never be replaced.
                absent = {}
                for model in retained:
                    for view in ("joint", "per_column"):
                        row = prior[model][dataset, view]
                        if not (response_packs.packed(destination, row) or
                                artifacts.relative_member(destination, row["folder"]).exists()):
                            absent[row["artifact_id"]] = row
                if not db.is_file():
                    if absent:
                        raise FileNotFoundError(f"Missing indexed blocks and source store: {db}")
                    continue
                identities = {(r["provider"], r["representation"], r["artifact_id"], r["version"])
                              for r in artifacts.response_artifacts(db) if r["dataset"] == dataset}
                for model in retained:
                    for view in ("joint", "per_column"):
                        row = prior[model][dataset, view]
                        if (model, view, row["artifact_id"], row["revision"]) not in identities:
                            raise ValueError(f"{model}/{dataset}/{view}: source differs from the published identity")
                for models, folder in ((retained - restore, destination), (restore, expanded)):
                    missing = {k: v for k, v in absent.items() if v["component"] in models}
                    if missing:
                        artifacts.export_responses(db, folder, components=models, release={
                            "suite": suite.name, "dataset": dataset, "revisions": revisions,
                            "indexed_blocks": missing})
            if restore:
                response_packs.install_new(index, expanded, destination, restore)
            verify_response_release(index, destination, components=retained)
        if not new:
            return old
        bindings = dict(old.get("dataset_sha256", {}))
        if prior and set(bindings) != set(suite.datasets):
            # Older indexes pin metadata per block. Only upgrade with all originals present.
            verify_response_release(index, destination)
            for row in entries:
                features, meta = _feature_source(destination, row, old)
                fingerprint = _dataset_digest(features, meta)
                if bindings.setdefault(row["dataset"], fingerprint) != fingerprint:
                    raise ValueError("Existing feature blocks disagree on dataset identity or row IDs")
        for dataset in suite.datasets:
            db = Path(databases) / (dataset + ".sqlite3")
            if not db.is_file():
                raise FileNotFoundError(f"Missing full response store: {db}")
            found = []
            for models, folder in ((new - fresh, destination), (new & fresh, expanded)):
                if models:
                    batch = artifacts.export_responses(db, folder, components=models, release={
                        "suite": suite.name, "dataset": dataset, "revisions": revisions, "dataset_sha256": bindings})
                    for item in batch:
                        item["folder"] = Path(item["folder"]).relative_to(folder).as_posix()
                    found.extend(batch)
            keys = {(item["component"], item["representation"]) for item in found}
            if len(keys) != len(found) or keys != {(c, v) for c in new for v in ("joint", "per_column")}:
                raise ValueError(f"{dataset}: missing or ambiguous full response blocks")
            row_counts = {c[(dataset, "joint")]["rows"] for c in prior.values()}
            if len(row_counts.union(item["rows"] for item in found)) != 1:
                raise ValueError(f"{dataset}: response blocks disagree on the number of source rows")
            entries.extend(found)
        document = {"schema": "decisionlift.response-index/1", "suite": suite.name, "dataset_sha256": bindings,
                    "suite_version": suite.version, "datasets": len(suite.datasets), "models": len(set(prior) | new),
                    "artifacts": sorted(entries, key=lambda x: (x["component"], x["dataset"], x["representation"]))}
        payload = json.dumps(document, indent=1, sort_keys=True) + "\n"
        if new & fresh:
            proposed = scratch / "index.json"
            atomic_text(proposed, payload)
            response_packs.install_new(proposed, expanded, destination, new & fresh, publish_index=index)
        else:
            atomic_text(index, payload)
        return document
