"""Revision-bound reuse of private archives and independently approved tables and numeric responses."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from decisionlift.core.metadata import LoadedDataset, TaskMetadata
from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts, distribution, response_packs, response_release

INDEX = "resources.json"
FILES = ("features.parquet", "requests.parquet", "identity.json", artifacts.MANIFEST)
_SCHEMA = "decisionlift.resources/1"
_PUBLIC_SCHEMA = "decisionlift.resources/2"


def _write(path, body):
    path.write_bytes((json.dumps(body, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def feature_path(component, dataset, representation):
    for item in (component, dataset):
        artifacts._part(item, "feature selection")
    if representation not in {"joint", "per_column"}:
        raise ValueError("Invalid feature representation")
    return f"features/{component}/{dataset}/{representation}.zip"


def _binding(loaded):
    return artifacts.response_dataset_digest(
        {"data_identity": loaded.source["data_identity"], "class_labels": list(loaded.metadata.classes)},
        [f"csv:{i}" for i in range(len(loaded.frame))],
    )


def _folds(loaded):
    from decisionlift.core.splits import shared_splits

    spec = shared_splits(loaded)
    fold_ids = [-1] * len(loaded.frame)
    for i, fold in enumerate(spec["folds"]):
        for pos in fold["test"]:
            fold_ids[pos] = i
    if min(fold_ids) < 0:
        raise ValueError("Missing assignment to an outer test fold")
    return {"seed": spec["seed"], "split_id": spec["split_id"], "test_fold_by_row": fold_ids}


def _check_folds(loaded, outer_cv):
    """Reconstruct the original split digest from row assignments without needing scikit-learn."""
    ids = outer_cv["test_fold_by_row"]
    if (len(ids) != len(loaded.frame) or not all(type(f) is int for f in ids)
            or set(ids) != set(range(5))):
        raise ValueError("Incorrect prepared test folds")
    spec = {
        "dataset_id": loaded.metadata.dataset_id, "data_identity": loaded.source["data_identity"],
        "task_schema_sha256": loaded.metadata.fingerprint, "rows": len(ids), "seed": outer_cv["seed"],
        "strategy": "kfold" if loaded.metadata.task_type == "regression" else "stratified_kfold",
        "folds": [
            {"train": [i for i, f in enumerate(ids) if f != k], "test": [i for i, f in enumerate(ids) if f == k]}
            for k in range(5)
        ],
    }
    if digest(spec) != outer_cv["split_id"]:
        raise ValueError("Incorrect prepared test folds")


def _read(folder, dataset, expected):
    import pandas as pd

    meta = json.loads(artifacts.relative_member(folder, "metadata.json").read_bytes())
    if meta["schema"] != "decisionlift.prepared/1" or meta["task"]["dataset_id"] != dataset:
        raise ValueError("Unexpected prepared dataset")
    task = dict(meta["task"])
    for key in ("classes", "text_columns", "non_text_columns"):
        task[key] = tuple(task[key])
    table = artifacts.relative_member(folder, "data.parquet")
    if artifacts.sha256_file(table) != meta["table_sha256"]:
        raise ValueError("Prepared table checksum mismatch")
    frame = pd.read_parquet(table, engine="pyarrow")
    # Arrow nulls become None. Study CSV object columns use NaN instead.
    for name in frame.select_dtypes(include="object"):
        frame[name] = frame[name].where(frame[name].notna(), float("nan"))
    loaded = LoadedDataset(frame=frame, metadata=TaskMetadata(**task), official=meta["official"],
                           source=meta["source"], issues=[])
    if (meta["columns"] != list(frame) or meta["dtypes"] != list(frame.dtypes.astype(str))
            or len(frame) != meta["rows"] or not frame.index.equals(pd.RangeIndex(len(frame)))
            or _binding(loaded) != expected):
        raise ValueError("Prepared table does not match the feature row and class inventory")
    _check_folds(loaded, meta["outer_cv"])
    return loaded


def _prepare(root, dataset, entry, binding, *, loaded=None):
    import pandas as pd

    from decisionlift.core import registry

    if loaded is None:
        loaded = registry.dataset(dataset).load(allow_download=False)
    if loaded.issues or loaded.metadata.dataset_id != dataset or _binding(loaded) != binding:
        raise ValueError(f"{dataset}: unverified source or different response revision")
    folder = artifacts.relative_member(root, f"prepared/{dataset}")
    folder.mkdir(parents=True)
    table = folder / "data.parquet"
    loaded.frame.to_parquet(table, engine="pyarrow", index=False, compression="zstd")
    _write(folder / "metadata.json", {
        "schema": "decisionlift.prepared/1", "task": asdict(loaded.metadata),
        "rows": len(loaded.frame), "columns": list(loaded.frame), "dtypes": list(loaded.frame.dtypes.astype(str)),
        "row_id": "csv:<zero-based row position>", "table_sha256": artifacts.sha256_file(table),
        "source": {k: loaded.source[k] for k in ("url", "kaggle_ref", "version", "retrieved_at", "sha256",
                                                "archive_sha256", "dataset_id", "schema_sha256", "data_identity")},
        "official": loaded.official, "provenance": entry,
        "outer_cv": _folds(loaded),
    })
    restored = _read(folder, dataset, binding)
    pd.testing.assert_frame_equal(loaded.frame, restored.frame, check_exact=True)
    if restored.metadata != loaded.metadata:
        raise ValueError(f"{dataset}: changed task or split after round trip")


def stage_inputs(suite, out, datasets=None):
    """Build one ordinary Hub dataset directory per input, without any results or credentials."""
    from decisionlift.core import registry
    from decisionlift.core.utils.files import staging_directory
    from decisionlift.results.hub_tables import frame_fingerprint

    requested = list(suite.datasets if datasets is None else datasets)
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(suite.datasets):
        raise ValueError("Choose distinct datasets in the selected suite")
    policy = distribution.register(suite)
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use a new folder for the staged datasets")
    out.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(out.parent) as temp:
        prepared = temp / "prepared"
        prepared.mkdir()
        for key in requested:
            artifacts._part(key, "dataset")
            entry = policy[key]
            ref = entry["multabench"]
            loaded = registry.dataset(key).load(allow_download=False)
            if frame_fingerprint(loaded.frame) != ref["study_frame_sha256"]:
                raise ValueError(f"{key}: ordered table differs from the release")
            provenance = {k: v for k, v in entry.items() if k != "asset_approvals"}
            _prepare(temp, key, provenance, _binding(loaded), loaded=loaded)
            folder = prepared / key
            meta = json.loads((folder / "metadata.json").read_bytes())
            if meta["outer_cv"]["split_id"] != ref["split_id"]:
                raise ValueError(f"{key}: partition differs from the release")
            # Match the upstream directory and top-level metadata keys while retaining
            # the task types, fingerprints and folds required by DecisionLift.
            _write(folder / "metadata.json", {**loaded.official, **meta})
            _read(folder, key, _binding(loaded))
            origin = entry["assessment"]["origin"]
            hub = f"https://huggingface.co/datasets/{ref['repo']}/tree/{ref['revision']}"
            card = (
                f"# {loaded.metadata.dataset_name}\n\n"
                f"DecisionLift · {key} · {len(loaded.frame):,} rows · target `{loaded.metadata.target}`\n\n"
                "The Parquet table preserves the values, column types and order used by the benchmark. "
                "Position i corresponds to `csv:i` in the decision features. "
                "Use `outer_cv.test_fold_by_row` in `metadata.json` for the held-out fold.\n\n"
                f"[Original source]({origin}) · [Study input]({entry['source']}) · [MulTaBench]({hub})\n\n"
                "The dataset retains the terms of its original source. The MIT licence covers the code.\n"
            )
            (folder / "README.md").write_text(card, encoding="utf-8", newline="\n")
            slug = ref["repo"].split("/")[-1]
            artifacts._part(slug, "dataset directory")
            folder.rename(prepared / slug)
        prepared.rename(out)
    return len(requested)


def _selected_paths(selection):
    names = {feature_path(*key) for key in selection.features}
    names.update(f"prepared/{key}/{name}" for key in selection.tables for name in ("data.parquet", "metadata.json"))
    return names


def _verify_public_table(root, key, ref, binding):
    from decisionlift.results.hub_tables import frame_fingerprint

    folder = artifacts.relative_member(root, f"prepared/{key}")
    loaded = _read(folder, key, binding)
    if (frame_fingerprint(loaded.frame) != ref["study_frame_sha256"]
            or json.loads((folder / "metadata.json").read_bytes())["outer_cv"]["split_id"] != ref["split_id"]):
        raise ValueError(f"{key}: changed ordered data or test folds")


def pack(suite, blocks, root, snapshot, *, selection: distribution.Selection | None = None):
    """Pack a complete private copy or only the explicitly requested, independently approved assets."""
    index = root / "response-index.json"
    doc = response_release._index(index)
    policy = distribution.register(suite)
    if ((doc["suite"], doc["suite_version"]) != (suite.name, suite.version)
            or set(doc["dataset_sha256"]) != set(suite.datasets)
            or {r["dataset"] for r in doc["artifacts"]} != set(suite.datasets)
            or (not selection and not set(suite.datasets) <= policy.keys())):
        raise ValueError("Unrecognised study or incomplete source inventory")
    if selection:
        selection.require_approved(suite, doc, json.loads((root / "sources.json").read_bytes()))
    else:
        response_release.verify_response_release(index, blocks)
    for dataset in selection.tables if selection else suite.datasets:
        artifacts._part(dataset, "dataset")
        entry = policy[dataset]
        # Confidential evidence or unrelated approvals do not belong in a public table.
        provenance = {k: entry[k] for k in ("source", "revision")} if selection else entry
        _prepare(root, dataset, provenance, doc["dataset_sha256"][dataset])
        if selection:
            _verify_public_table(root, dataset, entry["multabench"], doc["dataset_sha256"][dataset])
    for row in doc["artifacts"]:
        if selection and (row["component"], row["dataset"], row["representation"]) not in selection.features:
            continue
        dest = root / feature_path(row["component"], row["dataset"], row["representation"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with response_packs.source(blocks, row, doc) as base, ZipFile(dest, "x") as archive:
            source = artifacts.relative_member(base, row["folder"])
            for name in FILES:
                path = artifacts.relative_member(source, name)
                info = ZipInfo(name)
                info.file_size = path.stat().st_size
                with path.open("rb") as src, archive.open(info, "w") as stream:
                    shutil.copyfileobj(src, stream, 1 << 20)
        # Verify the packed copy, even if a local response directory changed between checks.
        with tempfile.TemporaryDirectory(prefix="decisionlift-verify-") as tmp:
            _unpack(dest, Path(tmp), doc, row)
    paths = _selected_paths(selection) if selection else _names(doc)
    _write(root / INDEX, {"schema": _PUBLIC_SCHEMA if selection else _SCHEMA,
                          "access": "public" if selection else "private", "suite": suite.name,
                          "suite_version": suite.version, "files": {
                              name: artifacts.sha256_file(root / name) for name in sorted(paths)}})
    return bind(snapshot, artifacts.sha256_file(root / INDEX), includes_features=not selection or bool(selection.features))


def bind(snapshot, checksum, *, includes_features=True):
    body = {k: v for k, v in snapshot.items() if k != "snapshot_sha256"}
    body.update(includes_features=includes_features, resources_sha256=checksum)
    return {**body, "snapshot_sha256": digest(body)}


def _names(doc):
    names = {feature_path(r["component"], r["dataset"], r["representation"]) for r in doc["artifacts"]}
    for dataset in doc["dataset_sha256"]:
        artifacts._part(dataset, "dataset")
        names.update(f"prepared/{dataset}/{f}" for f in ("metadata.json", "data.parquet"))
    return names


def download_index(root, suite, *, public_only=False):
    """Expose just the paths and hashes pinned by the release, never any data rows."""
    from decisionlift.results import hub_layout

    mapping = hub_layout.PATHS if hub_layout.organised(root) else {}
    release = json.loads(artifacts.relative_member(root, mapping.get("release.json", "release.json")).read_bytes())
    if "resources_sha256" not in release:
        return {}
    path = artifacts.relative_member(root, mapping.get(INDEX, INDEX))
    if (release.get("suite") != suite or artifacts.sha256_file(path) != release["resources_sha256"]
            or bind(release, release["resources_sha256"], includes_features=release["includes_features"]) != release):
        raise ValueError("Resource links are not bound to this release")
    manifest = json.loads(path.read_bytes())
    audience = (manifest.get("schema"), manifest.get("access"))
    if public_only and audience != (_PUBLIC_SCHEMA, "public"):
        raise ValueError("Public upload blocked while the Dataset contains private research history")
    if (audience not in {(_SCHEMA, "private"), (_PUBLIC_SCHEMA, "public")}
            or manifest.get("suite") != suite or manifest.get("suite_version") != release.get("suite_version")):
        raise ValueError("Unexpected resource inventory")
    for name, checksum in manifest["files"].items():
        if not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ValueError("Invalid resource checksum")
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "prepared" and parts[2] in {"data.parquet", "metadata.json"}:
            artifacts._part(parts[1], "dataset")
            if not all(f"prepared/{parts[1]}/{f}" in manifest["files"] for f in ("data.parquet", "metadata.json")):
                raise ValueError("Incomplete prepared table")
        elif len(parts) != 4 or name != feature_path(parts[1], parts[2], parts[3].removesuffix(".zip")):
            raise ValueError("Unexpected resource path")
    if not manifest["files"] or release["includes_features"] is not any(
            key.startswith("features/") for key in manifest["files"]):
        raise ValueError("Resource availability differs from the release")
    return manifest["files"]


def check(root, suite, *, selected=None, selection: distribution.Selection | None = None):
    """Bind the two inventories to one snapshot and check the requested bytes only."""
    from decisionlift.results import hub_layout

    paths_for = hub_layout.PATHS if hub_layout.organised(root) else {}
    release = json.loads(artifacts.relative_member(root, paths_for.get("release.json", "release.json")).read_bytes())
    manifest = artifacts.relative_member(root, paths_for.get(INDEX, INDEX))
    index = artifacts.relative_member(root, paths_for.get("response-index.json", "response-index.json"))
    hashes = download_index(root, suite, public_only=selection is not None)
    if not hashes or release.get("response_index_sha256") != artifacts.sha256_file(index):
        raise ValueError("Resource manifest or feature index differs from the release")
    doc = response_release._index(index)
    public = json.loads(manifest.read_bytes())["access"] == "public"
    if (doc["suite"] != suite or doc["suite_version"] != release["suite_version"]
            or not set(hashes) <= _names(doc)
            or (not public and set(hashes) != _names(doc))
            or (selection and set(hashes) != _selected_paths(selection))
            or (selected is None and public != bool(selection))):
        raise ValueError("Invalid resource manifest")
    paths = {}
    for name in hashes if selected is None else selected:
        if name not in hashes:
            raise ValueError(f"This revision does not offer {name}")
        path = artifacts.relative_member(root, name)
        if artifacts.sha256_file(path) != hashes[name]:
            raise ValueError(f"Incorrect resource checksum: {name}")
        paths[name] = path
    return doc, paths


def _unpack(path, blocks, doc, row):
    folder = artifacts.relative_member(blocks, row["folder"])
    folder.mkdir(parents=True)
    with ZipFile(path) as archive:
        if (sorted(archive.namelist()) != sorted(FILES)
                or any(info.compress_type != ZIP_STORED for info in archive.infolist())):
            raise ValueError("Unexpected response archive contents")
        for name in FILES:
            (folder / name).write_bytes(archive.read(name))
    response_release._verified_block(doc["suite"], blocks, row, doc["dataset_sha256"])


def verify_selection(suite, root, selection, doc, sources):
    """Revalidate terms and selected content immediately before creating a public commit."""
    selection.require_approved(suite, doc, sources)
    policy = distribution.register(suite)
    for dataset in selection.tables:
        _verify_public_table(root, dataset, policy[dataset]["multabench"], doc["dataset_sha256"][dataset])
    with tempfile.TemporaryDirectory(prefix="decisionlift-approved-") as temp:
        for row in doc["artifacts"]:
            key = row["component"], row["dataset"], row["representation"]
            if key in selection.features:
                _unpack(artifacts.relative_member(root, feature_path(*key)), Path(temp), doc, row)


def feature_patterns(pattern):
    match = re.fullmatch(r"[^/]+/artifacts/responses/([^/]+)/([^/]+)/(joint|per_column)__\*/\*", pattern)
    return ["release.json", INDEX, "response-index.json", feature_path(*match.groups())] if match else []


def restore_feature(root, suite, path):
    doc, paths = check(root, suite, selected=[path])
    rows = [r for r in doc["artifacts"] if feature_path(r["component"], r["dataset"], r["representation"]) == path]
    if len(rows) != 1:
        raise ValueError("Expected one response block")
    bundle = artifacts.relative_member(root, suite)
    if bundle.exists():
        raise ValueError("Cannot mix expanded and compact features")
    _unpack(paths[path], bundle / "artifacts" / "responses", doc, rows[0])
    (root / "response-index.json").rename(bundle / "response-index.json")


def load_prepared(bundle, dataset):
    artifacts._part(dataset, "dataset")
    doc = response_release._index(artifacts.relative_member(bundle, "response-index.json"))
    if doc["suite"] != bundle.name or dataset not in doc["dataset_sha256"]:
        raise ValueError("Prepared dataset is not in this release")
    return _read(artifacts.relative_member(bundle, f"prepared/{dataset}"), dataset, doc["dataset_sha256"][dataset])


def fetch_prepared(suite, root, dataset, *, revision, repo=None, api=None):
    from decisionlift.results import hub_layout
    from decisionlift.results.fetch import install

    artifacts._part(suite.name, "suite")
    artifacts._part(dataset, "dataset")
    repo = repo or (suite.hub or {}).get("dataset")
    if not repo or dataset not in suite.datasets or not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("Choose a suite dataset and pin the full Dataset commit with --revision")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    names = [f"prepared/{dataset}/{name}" for name in ("data.parquet", "metadata.json")]
    with tempfile.TemporaryDirectory(prefix="decisionlift-table-") as temp:
        patterns = hub_layout.patterns([*names, "response-index.json", INDEX, "release.json"])
        local = Path(api.snapshot_download(repo_id=repo, revision=revision, repo_type="dataset", local_dir=temp,
                                           allow_patterns=patterns))
        hub_layout.unpack_download(local)
        if not (local / INDEX).is_file():
            raise ValueError("This revision has no prepared tables")
        doc, _ = check(local, suite.name, selected=names)
        if doc["suite_version"] != suite.version:
            raise ValueError("Prepared dataset belongs to another protocol")
        bundle = artifacts.relative_member(local, suite.name)
        for name in [*names, "response-index.json"]:
            dest = artifacts.relative_member(bundle, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            (local / name).rename(dest)
        load_prepared(bundle, dataset)
        return install(bundle, suite.name, root)


def card(suite, front, *, selection=None):
    if selection and not selection.tables:
        return front
    lines = [] if "\nconfigs:\n" in front else ["configs:"]
    for dataset in sorted(selection.tables) if selection else suite.datasets:
        lines.extend([f"- config_name: {dataset}", "  data_files:", "  - split: benchmark",
                      f"    path: prepared/{dataset}/data.parquet"])
    return front.removesuffix("---\n") + "\n".join(lines) + "\n---\n"
