"""Layer 1 of the results: large artifacts and the checksum manifest of every artifact folder.

Out-of-fold predictions: one Parquet file per (evaluation, component, dataset, arm, predictor,
fold), keyed by the source row id, WITHOUT labels. Labels are joined only when a score is
computed (`decisionlift.results.scoring`), so a published prediction never carries a target:

    <root>/<evaluation>/<component>/<dataset>/<arm>[__<variant>]/<predictor>/fold_<k>.parquet
    <root>/<evaluation>/<component>/<dataset>/<arm>[__<variant>]/<predictor>/MANIFEST.json

Cluster runs pack live cells in `predictions.sqlite3`. Completed cells may be indexed by
dataset alongside private records. Use `export_prediction_cell` for standalone public files.

Columns: `row_id`, then `prediction` (regression) or `p_c000`, `p_c001`, ... in the recorded
class order. The Parquet schema metadata (`decisionlift`) records the evaluation, component,
dataset, arm, variant, predictor, fold, task type, class order and positive class.

Responses: the per-dataset SQLite stores stay the internal, protected format. `export_responses`
writes their feature and request tables as Parquet for publication (additional derived files;
the store is opened read-only and never modified).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core.utils.files import (
    atomic_output,
    atomic_replace,
    atomic_text,
    portable_identifier,
    staging_directory,
    staging_parent,
)
from decisionlift.core.utils.locking import file_lock, publication_lock
from decisionlift.core.utils.serialization import digest
from decisionlift.results import packed_predictions as packs
from decisionlift.results import prediction_index

MANIFEST = "MANIFEST.json"
MANIFEST_SCHEMA = "decisionlift.artifact-manifest/1"
LEGACY_PREDICTION_SCHEMA = "decisionlift.predictions/1"
PREDICTION_SCHEMA = "decisionlift.predictions/2"
METADATA_KEY = b"decisionlift"
#: Column names a prediction artifact may never contain (labels are joined at scoring only).
LABEL_COLUMNS = frozenset({"y_true", "target", "label", "labels", "y"})
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=+-]*$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- checksum manifests ----------------------------------------------------------------------
def write_manifest(folder: Path) -> Path:
    """(Re)write `MANIFEST.json` listing every file of `folder` (not recursive) with SHA-256."""
    folder = Path(folder)
    files = {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size}
             for p in sorted(folder.iterdir()) if p.is_file() and p.name != MANIFEST and not p.name.endswith(".pending")}
    target = folder / MANIFEST
    atomic_text(target, json.dumps({"schema": MANIFEST_SCHEMA, "files": files}, indent=1) + "\n")
    return target


def verify_manifest(folder: Path) -> list[str]:
    """Problems of one artifact folder against its manifest (empty when every file matches)."""
    folder = Path(folder)
    path = folder / MANIFEST
    if not path.is_file():
        return [f"{folder}: no {MANIFEST}"]
    listed = json.loads(path.read_text(encoding="utf-8"))
    if listed.get("schema") != MANIFEST_SCHEMA:
        return [f"{path}: unknown manifest schema"]
    problems = []
    present = {p.name for p in folder.iterdir() if p.is_file() and p.name != MANIFEST and not p.name.endswith(".pending")}
    for name in sorted(present - set(listed["files"])):
        problems.append(f"{folder / name}: not in the manifest")
    for name, entry in sorted(listed["files"].items()):
        file = relative_member(folder, name)
        if not file.is_file():
            problems.append(f"{file}: listed but missing")
        elif sha256_file(file) != entry["sha256"]:
            problems.append(f"{file}: checksum differs from the manifest")
    return problems


#: Bundle-relative folder of every artifact of a suite: `results/<suite>/artifacts/`.
BUNDLE_ARTIFACTS = "artifacts"
EVIDENCE = BUNDLE_ARTIFACTS + "/evidence/sha256"


def evidence_dir(suite: str, root: Path) -> Path:
    """`<root>/<suite>/artifacts/evidence/sha256/`: content-addressed evidence of one suite."""
    return Path(root) / _part(suite, "suite") / EVIDENCE


def evidence_key(checksum: str) -> str:
    """The bundle-relative `artifact_checksums` key of one content-addressed evidence file."""
    if not re.fullmatch(r"[0-9a-f]{64}", checksum or ""):
        raise ValueError(f"Invalid SHA-256 digest: {checksum!r}")
    return f"{EVIDENCE}/{checksum}"


def restore_evidence(suite: str, root: Path, sources: list[Path]) -> int:
    """Recover missing content-addressed evidence from explicitly named local sources.

    Discover by hash, never by file name. Check all existing files and locate
    all missing objects before installing any. Do not edit the score records.
    """
    from decisionlift.results import store

    root = Path(root).resolve()
    folder = evidence_dir(suite, root)
    if folder.resolve() != folder:
        raise ValueError("Evidence destination must not be redirected")
    expected = set()
    for path, record in store.iter_records(suite, root):
        if record.suite != suite:
            raise ValueError(f"{path}: score record belongs to a different suite")
        for key, checksum in record.provenance.artifact_checksums.items():
            if key.startswith(EVIDENCE + "/"):
                if key != evidence_key(checksum):
                    raise ValueError(f"{path}: evidence address differs from its declared checksum")
                expected.add(checksum)
    if not expected:
        raise ValueError("No content-addressed evidence in this suite's score records")
    missing = set()
    for checksum in expected:
        target = folder / checksum
        if target.is_symlink() or (target.exists() and (not target.is_file() or sha256_file(target) != checksum)):
            raise ValueError(f"Existing evidence is corrupt or redirected: {target}")
        if not target.is_file():
            missing.add(checksum)
    found = {}
    for source in sources:
        if not missing:
            break
        source = Path(source)
        if source.is_symlink() or not (source.is_file() or source.is_dir()):
            raise ValueError(f"Expected a local evidence file or directory: {source}")
        parent = source.resolve()
        for candidate in source.rglob("*") if source.is_dir() else [source]:
            if candidate.is_symlink() or not candidate.is_file() or not candidate.resolve().is_relative_to(parent):
                continue
            checksum = sha256_file(candidate)
            if checksum in missing:
                found[checksum] = candidate
                missing.remove(checksum)
                if not missing:
                    break
    if missing:
        raise ValueError(f"Unable to locate {len(missing)} evidence files, including {min(missing)}")
    for checksum, source in found.items():
        publish_evidence(source, suite=suite, root=root, expected_sha256=checksum)
    return len(found)


def publish_evidence(source: Path, *, root: Path, suite: str, name: str | None = None,
                     expected_sha256: str | None = None) -> dict[str, str]:
    """Install an immutable evidence file in the suite bundle; returns its `artifact_checksums` entry.

    The copy lives at `results/<suite>/artifacts/evidence/sha256/<digest>` and the returned
    key is that path relative to the suite bundle, so a record never names a local `output/`
    path. `name` is accepted for compatibility and ignored: the content identifies the file.
    """
    import shutil

    del name
    folder = evidence_dir(suite, root)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=staging_parent(folder), suffix=".pending", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with Path(source).open("rb") as incoming, temp.open("wb") as target:
            shutil.copyfileobj(incoming, target)
        checksum = sha256_file(temp)
        if expected_sha256 is not None and checksum != expected_sha256:
            raise ValueError("Evidence changed before installation")
        final = folder / checksum
        with publication_lock(Path(root) / ".locks" / "evidence", f"{checksum}.lock"):
            if os.path.lexists(final):
                if final.is_symlink() or not final.is_file() or sha256_file(final) != checksum:
                    raise ValueError("Existing evidence is corrupt")
            else:
                try:
                    atomic_replace(temp, final)
                except PermissionError:
                    temp = None  # The exception points at the complete recovery copy.
                    raise
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return {evidence_key(checksum): checksum}


def manifest_folders(root: Path) -> list[Path]:
    return sorted(p.parent for p in Path(root).rglob(MANIFEST))


# -- out-of-fold predictions -----------------------------------------------------------------
def _part(value: str, label: str) -> str:
    value = str(value)
    if not _SAFE.fullmatch(value) or not portable_identifier(value):
        raise ValueError(f"Unsafe {label} for an artifact path: {value!r}")
    return value


def arm_folder(arm: str, variant: str | None = None, *, legacy=False) -> str:
    from base64 import b32encode

    base = _part(arm, "arm")
    if legacy:
        return base + (f"__{_part(variant.replace('/', '-'), 'variant')}" if variant else "")
    if variant == "":
        raise ValueError("An empty prediction variant is ambiguous; use None")
    if base == base.lower() and "__" not in base and (variant is None or (
        _SAFE.fullmatch(variant) and variant.lower() == variant and "__" not in variant
        and ".." not in variant and not variant.endswith(".") and "-" not in variant
    )):
        return base if variant is None else base + "__" + variant
    # Tilde is outside the plain-name alphabet. Base32 stays portable on case-insensitive disks.
    packed = json.dumps([arm, variant], ensure_ascii=False, separators=(",", ":")).encode()
    return "~" + b32encode(packed).decode().lower().rstrip("=")


def prediction_cell(root: Path, evaluation: str, component: str, dataset: str) -> Path:
    return Path(root) / _part(evaluation, "evaluation") / _part(component, "component") / _part(dataset, "dataset")


def prediction_folder(root: Path, *, evaluation: str, component: str, dataset: str, arm: str,
                      predictor: str, variant: str | None = None) -> Path:
    return prediction_cell(root, evaluation, component, dataset) / arm_folder(arm, variant) / _part(predictor, "predictor")


def prediction_path(root: Path, *, fold: int, **keys) -> Path:
    if type(fold) is not int or fold < 0:
        raise ValueError("A fold number is a non-negative integer")
    return prediction_folder(root, **keys) / f"fold_{fold}.parquet"


def prediction_frame(row_ids, predictions, *, task_type: str, n_classes: int | None = None) -> pd.DataFrame:
    """`row_id` plus `prediction` (regression) or one probability column per class."""
    values = np.asarray(predictions, dtype=float)
    frame = pd.DataFrame({"row_id": [str(r) for r in row_ids]})
    if not values.ndim or len(frame) != len(values) or frame.row_id.duplicated().any():
        raise ValueError("Prediction rows must align one-to-one with distinct row ids")
    if task_type == "regression":
        if values.ndim != 1:
            raise ValueError("Regression predictions are one value per row")
        frame["prediction"] = values
    else:
        if values.ndim != 2 or (n_classes is not None and values.shape[1] != n_classes):
            raise ValueError("Classification predictions are one probability per class and row")
        for i in range(values.shape[1]):
            frame[f"p_c{i:03d}"] = values[:, i]
    return frame


def validate_frame(frame, task_type, class_order):
    if not len(frame) or frame.columns.duplicated().any() or "row_id" not in frame:
        raise ValueError("Prediction artifacts need distinct columns and at least one identified row")
    ids = frame["row_id"]
    if ids.isna().any() or ids.duplicated().any() or not ids.map(lambda v: isinstance(v, str) and bool(v)).all():
        raise ValueError("Each prediction requires a distinct nonempty source row id")
    if task_type == "regression":
        if class_order:
            raise ValueError("Regression has no class order")
        columns = ["prediction"]
    else:
        n = len(class_order)
        if (len(set(class_order)) != n or
                not ((task_type == "binary_classification" and n == 2) or
                     (task_type == "multiclass_classification" and n >= 3))):
            raise ValueError("Invalid task type or class vocabulary")
        columns = [f"p_c{i:03d}" for i in range(n)]
    if list(frame.columns) != ["row_id", *columns]:
        raise ValueError("Prediction artifact columns must be row_id and only the declared outputs")
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Predictions must be finite")
    if task_type != "regression" and ((values < 0).any() or (values > 1).any() or
                                      not np.allclose(values.sum(axis=1), 1.0, atol=1e-5, rtol=0)):
        raise ValueError("Probability rows must be nonnegative and sum to one")


def relative_member(root, name):
    """Resolve a portable, relative artifact reference within its declared root."""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or any(
        part in {"", ".", ".."} for part in name.split("/")
    ):
        raise ValueError(f"Invalid relative artifact reference: {name!r}")
    original = Path(root)
    cursor = original
    for part in ("", *name.split("/")):
        cursor = cursor / part
        if cursor.is_symlink() or cursor.is_junction():
            raise ValueError(f"Linked paths are not permitted in artifact references: {name!r}")
    root = original.resolve()
    member = (root / name).resolve()
    # Windows can leave an extended path prefix on only one side when a
    # concurrent writer creates a missing parent mid-resolution. Resolve both
    # again against the original paths, then enforce the same containment test.
    if os.name == "nt" and not member.is_relative_to(root):
        root = original.resolve()
        member = (root / name).resolve()
    if not member.is_relative_to(root):
        raise ValueError(f"Artifact reference leaves its root: {name!r}")
    return member


def _matching_publication(recorded, current):
    if "execution" not in recorded:
        return recorded == {k: v for k, v in current.items() if k != "execution"}
    if recorded == current:
        return True
    # An interrupted stage can lose the private fold after publishing its predictions.
    # A byte-equivalent refit must preserve the first publication and its costs.
    original, retry = recorded.get("execution"), current.get("execution")
    if (not recorded.get("fold_recipe_id") or not isinstance(original, dict) or not isinstance(retry, dict)
            or not original.get("producer_commit")
            or original.get("producer_dirty") is not False or retry.get("producer_dirty") is not False):
        return False
    def scientific(meta):
        ignored = {"job_id", "wall_seconds", "cpu_seconds", "hardware"}
        return {**meta, "execution": {k: v for k, v in meta["execution"].items() if k not in ignored}}
    return scientific(recorded) == scientific(current)


def write_predictions(root: Path, frame: pd.DataFrame, *, evaluation: str, component: str,
                      component_kind: str, dataset: str, arm: str, predictor: str, fold: int,
                      task_type: str, class_order=(), positive_class=None, variant: str | None = None,
                      extra: dict | None = None, exist_ok: bool = False, packed: bool = False) -> Path:
    """Publish label-free predictions and return their logical path in either storage layout.

    Artifacts are immutable: an existing file is accepted only with `exist_ok` and only when it
    holds exactly the same rows and predictions (a resumed fold); anything else is refused.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if {c.lower() for c in frame.columns} & LABEL_COLUMNS:
        raise ValueError("Prediction artifacts never contain labels; they are joined at scoring")
    if list(frame.columns[:1]) != ["row_id"]:
        raise ValueError("The first prediction column is row_id")
    validate_frame(frame, task_type, class_order)
    if task_type == "binary_classification" and positive_class not in class_order:
        raise ValueError("Declare the binary positive class from the class vocabulary")
    keys = dict(evaluation=evaluation, component=component, dataset=dataset, arm=arm,
                predictor=predictor, variant=variant)
    path = prediction_path(root, fold=fold, **keys)
    schema = PREDICTION_SCHEMA
    try:
        legacy_dir = arm_folder(arm, variant, legacy=True)
    except ValueError:
        legacy_dir = None
    if legacy_dir:
        prior = path.parents[2] / legacy_dir / path.parent.name / path.name
        if prior.is_file() or (prior != path and packs.get(prior) is not None):
            previous = read_predictions(prior)[1]
            if previous.get("schema") == LEGACY_PREDICTION_SCHEMA and all(previous.get(k) == v for k, v in keys.items()):
                path, schema = prior, LEGACY_PREDICTION_SCHEMA
            elif prior == path and (previous.get("arm"), previous.get("variant")) != (arm, variant):
                raise FileExistsError(f"A different legacy prediction occupies {prior}")
    metadata = {"schema": schema, **keys, "component_kind": component_kind, "fold": fold,
                "task_type": task_type, "class_order": [_jsonable(c) for c in class_order],
                "positive_class": _jsonable(positive_class), "rows": int(len(frame))}
    if set(extra or {}) & metadata.keys():
        raise ValueError("Extra metadata cannot replace the prediction contract")
    metadata.update(extra or {})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           METADATA_KEY: json.dumps(metadata, sort_keys=True).encode()})
    # Both layouts share a lock. Concurrent predictors can publish into the same cell.
    relative = path.parents[2].relative_to(Path(root)).as_posix()
    lock = Path(root) / ".locks" / (hashlib.sha256(relative.encode()).hexdigest() + ".lock")
    with file_lock(lock):
        compact = packs.get(path, resuming=packed)
        if path.exists() or compact is not None:
            stored, recorded = read_predictions(path)
            if not (exist_ok and _matching_publication(recorded, metadata)
                    and stored.equals(frame.reset_index(drop=True))):
                raise FileExistsError(f"Immutable prediction artifact already exists: {path}")
            if compact is not None:
                return path
        elif packed:
            data = io.BytesIO()
            pq.write_table(table, data)
            packs.put(path, data.getvalue())
            return path
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(path) as temporary:
                pq.write_table(table, temporary)
        # Rebuild even on an identical retry after interruption between the two publications.
        write_manifest(path.parent)
    return path


def prediction_bytes(path: Path) -> bytes:
    path = Path(path)
    data = packs.get(path)
    return path.read_bytes() if data is None else data


def _prediction_payload(path: Path) -> tuple[bytes, str]:
    path = Path(path)
    packed = packs.get_with_checksum(path)
    if packed is not None:
        return packed
    data = path.read_bytes()
    return data, sha256_bytes(data)


def prediction_checksum(path: Path) -> str:
    return _prediction_payload(path)[1]


def read_predictions(path: Path) -> tuple[pd.DataFrame, dict]:
    return _decode_predictions(path, prediction_bytes(path))


def read_predictions_with_checksum(
    path: Path, *, expected_checksums: tuple[str | None, ...] = ()
) -> tuple[pd.DataFrame, dict, str]:
    """Check all supplied digests before decoding the exact bytes used for scoring."""
    data, checksum = _prediction_payload(path)
    if any(checksum != expected for expected in expected_checksums):
        raise ValueError("artifact checksum differs")
    frame, metadata = _decode_predictions(path, data)
    return frame, metadata, checksum


def _decode_predictions(path: Path, data: bytes) -> tuple[pd.DataFrame, dict]:
    import pyarrow.parquet as pq

    table = pq.ParquetFile(io.BytesIO(data)).read()
    raw = (table.schema.metadata or {}).get(METADATA_KEY)
    if raw is None:
        raise ValueError(f"{path} is not a DecisionLift prediction artifact")
    metadata = json.loads(raw)
    if metadata.get("schema") not in {PREDICTION_SCHEMA, LEGACY_PREDICTION_SCHEMA}:
        raise ValueError(f"{path}: unknown prediction schema {metadata.get('schema')!r}")
    frame = table.to_pandas(ignore_metadata=True)
    validate_frame(frame, metadata["task_type"], metadata["class_order"])
    if metadata.get("rows") != len(frame):
        raise ValueError(f"{path}: recorded row count differs")
    return frame, metadata


def prediction_files(root: Path) -> list[Path]:
    root = Path(root)
    files = set(root.rglob("fold_*.parquet"))
    for path in prediction_index.members(root):
        if path in files:
            raise ValueError(f"Duplicate loose and indexed prediction: {path}")
        files.add(path)
    for db in root.rglob(packs.NAME):
        for path in packs.members(db):
            if path in files:
                raise ValueError(f"Duplicate loose and packed prediction: {path}")
            files.add(path)
    return sorted(files)


@prediction_index.session()
def export_prediction_cell(root: Path, destination: Path, *, evaluation: str, component: str, dataset: str) -> Path:
    """Materialize one completed cell as ordinary Parquet files under a fresh destination cell."""
    cell = prediction_cell(root, evaluation, component, dataset)
    target = prediction_cell(destination, evaluation, component, dataset)
    if target.exists():
        raise FileExistsError(target)
    files = prediction_files(cell)
    if not files:
        raise FileNotFoundError(cell)
    target.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(target.parent) as tmp:
        staged = Path(tmp) / "cell"
        folders = set()
        for path in files:
            if path.parents[2] != cell or path.is_symlink() or not path.resolve().is_relative_to(cell.resolve()):
                raise ValueError(f"Unexpected prediction layout: {path}")
            out = staged / path.relative_to(cell)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(prediction_bytes(path))
            _, metadata = read_predictions(out)
            if (metadata["evaluation"], metadata["component"], metadata["dataset"]) != (evaluation, component, dataset):
                raise ValueError(f"Unexpected prediction identity: {path}")
            folders.add(out.parent)
        for folder in folders:
            write_manifest(folder)
        atomic_replace(staged, target, fresh_directory=True)
    return target


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


# -- response export -------------------------------------------------------------------------
def _readonly(path: Path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def response_artifacts(store: Path) -> list[dict]:
    """`{artifact_id, provider, dataset, representation, version}` of one store (read-only)."""
    with _readonly(store) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "feature_artifacts" not in tables:
            return []
        rows = db.execute("SELECT artifact_id, manifest_json FROM feature_artifacts ORDER BY artifact_id").fetchall()
    found = []
    for artifact_id, manifest in rows:
        identity = json.loads(manifest).get("identity", {})
        found.append({"artifact_id": artifact_id, "provider": identity.get("provider"),
                      "dataset": identity.get("dataset_id"), "representation": identity.get("representation"),
                      "version": identity.get("version")})
    return found


def _portable_response(source: dict, tables: dict[str, bytes], release: dict) -> dict:
    identity = source["identity"]
    if (source.get("status") != "complete" or source.get("row_selection") or source.get("purpose")
            or identity.get("include_non_text_features") is not False
            or identity.get("dataset_id") != release["dataset"]
            or identity.get("version") != release["revisions"].get(identity.get("provider"))
            or identity.get("representation") not in {"joint", "per_column"}):
        raise ValueError("A published response block must match the complete, scored release")
    import pyarrow.parquet as pq

    # A pandas index can otherwise carry extra source columns into a public block.
    for name, allowed in (("features.parquet", ["row_id", *source["feature_columns"]]),
                          ("requests.parquet", ["row_id", "group", "request_key", "status"])):
        fields = pq.read_schema(io.BytesIO(tables[name])).names
        if len(set(fields)) != len(fields) or sorted(fields) != sorted(allowed):
            raise ValueError("Unexpected physical columns in response Parquet table violate the publication contract")
    features = pd.read_parquet(io.BytesIO(tables["features.parquet"]))
    requests = pd.read_parquet(io.BytesIO(tables["requests.parquet"]))
    if (list(features.columns) != ["row_id", *source["feature_columns"]]
            or len(features) != source["row_count"] or not features["row_id"].is_unique
            or features["row_id"].isna().any()
            or any(not pd.api.types.is_numeric_dtype(features[c]) for c in source["feature_columns"])
            or set(requests.columns) != {"row_id", "group", "request_key", "status"}
            or set(requests["row_id"]) != set(features["row_id"])):
        raise ValueError("Response Parquet columns or row identities differ from the publication contract")
    if "dataset_sha256" in release:
        bindings = release["dataset_sha256"]
        fingerprint = response_dataset_digest({**source, "data_identity": identity["data_identity"]},
                                              features["row_id"].tolist())
        if bindings.setdefault(release["dataset"], fingerprint) != fingerprint:
            raise ValueError(f"{release['dataset']}: dataset identity or class order or row IDs changed between feature blocks")
    return {"schema": "decisionlift.responses/1", "suite": release["suite"],
            "artifact_id": source["artifact_id"], "dataset": identity["dataset_id"],
            "component": identity["provider"], "model": identity["model"], "revision": identity["version"],
            "representation": identity["representation"], "data_identity": identity["data_identity"],
            "settings_sha256": identity["settings_sha256"], "row_count": source["row_count"],
            "feature_columns": source["feature_columns"], "class_labels": source.get("class_labels"),
            "sha256": source["sha256"]}


def response_dataset_digest(meta: dict, row_ids) -> str:
    """The input revision and typed class order must agree across models and views."""
    return digest({"data_identity": meta["data_identity"], "class_labels": meta.get("class_labels"),
                   "row_ids": sorted(row_ids)})


def _publish_response(folder: Path, manifest: dict, tables: dict[str, bytes], out_dir: Path) -> None:
    """Expose the complete directory in one rename and check identical retries against their source."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    relative = folder.relative_to(out_dir).as_posix()
    key = hashlib.sha256(relative.encode()).hexdigest()
    with publication_lock(Path(out_dir) / ".locks", f"{key}.lock"):
        if folder.is_symlink() or folder.is_junction():
            raise ValueError(f"Redirected response folder: {folder}")
        if folder.exists():
            expected = {*tables, "identity.json", MANIFEST}
            if (set(p.name for p in folder.iterdir()) != expected or verify_manifest(folder)
                    or json.loads((folder / "identity.json").read_text(encoding="utf-8")) != manifest
                    or any(sha256_file(folder / name) != manifest["sha256"][name] for name in tables)):
                raise FileExistsError(f"Different or incomplete response export already exists: {folder}")
            return
        with staging_directory(folder.parent) as work:
            staged = Path(work) / "artifact"
            staged.mkdir()
            for name, payload in tables.items():
                (staged / name).write_bytes(payload)
            (staged / "identity.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8", newline="\n")
            write_manifest(staged)
            atomic_replace(staged, folder)


def export_responses(store: Path, out_dir: Path, *, components=None, limit: int | None = None,
                     release: dict | None = None) -> list[dict]:
    """Export the feature and request tables of a response store as Parquet (read-only).

    Writes `<out>/<component>/<dataset>/<representation>__<artifact id prefix>/` with
    `features.parquet`, `requests.parquet` (the stored Parquet payloads, byte for byte),
    `identity.json` (the stored manifest) and `MANIFEST.json`. Returns one row per export.
    """
    wanted = set(components) if components is not None else None
    pinned = (release or {}).get("indexed_blocks")
    exported = []
    if limit is not None and limit < 0:
        raise ValueError("The export limit must be nonnegative")
    with _readonly(store) as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='feature_artifacts'").fetchone():
            return []
        rows = db.execute("SELECT artifact_id, manifest_json FROM feature_artifacts ORDER BY artifact_id").fetchall()
        for artifact_id, manifest in rows:
            if pinned is not None and artifact_id not in pinned:
                continue
            source = json.loads(manifest)
            identity = source.get("identity", {})
            provider = identity.get("provider")
            if wanted is not None and provider not in wanted:
                continue
            if release is not None and pinned is None:
                # A pilot or a different pinned model revision may coexist with
                # this release. Never relax validation of a matching candidate.
                other_revision = (identity.get("version") and provider in release["revisions"]
                                  and identity["version"] != release["revisions"][provider])
                if source.get("purpose") == "validation_only" or other_revision:
                    continue
            if limit is not None and len(exported) >= limit:
                break
            features, requests = db.execute("SELECT features_parquet, requests_parquet FROM feature_artifacts "
                                            "WHERE artifact_id = ?", (artifact_id,)).fetchone()
            if source.get("artifact_id") != artifact_id:
                raise ValueError(f"Stored response artifact has a different identity: {artifact_id}")
            tables = {"features.parquet": features, "requests.parquet": requests}
            for name, payload in tables.items():
                if sha256_bytes(payload) != source.get("sha256", {}).get(name):
                    raise ValueError(f"Source checksum mismatch for {artifact_id}/{name}")
            if release is not None:
                source = _portable_response(source, tables, release)
            else:
                for payload in tables.values():
                    pd.read_parquet(io.BytesIO(payload))
            folder = (Path(out_dir) / _part(provider, "component") / _part(identity["dataset_id"], "dataset")
                      / f"{_part(identity.get('representation') or 'all', 'representation')}__{_part(artifact_id, 'artifact')[:16]}")
            row = {"artifact_id": artifact_id, "component": provider, "dataset": identity["dataset_id"],
                   "representation": identity.get("representation"), "folder": str(folder),
                   "revision": identity.get("version"), "rows": source.get("row_count"),
                   "features_sha256": source["sha256"]["features.parquet"],
                   "requests_sha256": source["sha256"]["requests.parquet"]}
            # A release must authenticate the meaning of its columns as well as their bytes.
            if release is not None:
                row["identity_sha256"] = digest(source)
            if pinned is not None and {**row, "folder": folder.relative_to(out_dir).as_posix()} != pinned[artifact_id]:
                raise ValueError(f"{artifact_id}: source differs from the published identity")
            relative_member(out_dir, folder.relative_to(out_dir).as_posix())
            _publish_response(folder, source, tables, Path(out_dir))
            exported.append(row)
    return exported
