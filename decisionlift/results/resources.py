"""Private, selective, revision-bound reuse of the study's prepared tables and numeric responses."""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from decisionlift.core.metadata import LoadedDataset, TaskMetadata
from decisionlift.core.utils.serialization import digest
from decisionlift.results import artifacts, distribution, response_release

INDEX = "resources.json"
FILES = ("features.parquet", "requests.parquet", "identity.json", artifacts.MANIFEST)
_SCHEMA = "decisionlift.resources/1"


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
    return loaded


def _prepare(root, dataset, entry, binding, *, loaded=None):
    import pandas as pd

    from decisionlift.core import registry
    from decisionlift.core.splits import shared_splits

    if loaded is None:
        loaded = registry.dataset(dataset).load(allow_download=False)
    if loaded.issues or loaded.metadata.dataset_id != dataset or _binding(loaded) != binding:
        raise ValueError(f"{dataset}: unverified source or different response revision")
    folder = artifacts.relative_member(root, f"prepared/{dataset}")
    folder.mkdir(parents=True)
    table = folder / "data.parquet"
    loaded.frame.to_parquet(table, engine="pyarrow", index=False, compression="zstd")
    spec = shared_splits(loaded)
    fold_ids = [-1] * len(loaded.frame)
    for i, fold in enumerate(spec["folds"]):
        for pos in fold["test"]:
            fold_ids[pos] = i
    _write(folder / "metadata.json", {
        "schema": "decisionlift.prepared/1", "task": asdict(loaded.metadata),
        "rows": len(loaded.frame), "columns": list(loaded.frame), "dtypes": list(loaded.frame.dtypes.astype(str)),
        "row_id": "csv:<zero-based row position>", "table_sha256": artifacts.sha256_file(table),
        "source": {k: loaded.source[k] for k in ("url", "kaggle_ref", "version", "retrieved_at", "sha256",
                                                "archive_sha256", "dataset_id", "schema_sha256", "data_identity")},
        "official": loaded.official, "provenance": entry,
        "outer_cv": {"seed": spec["seed"], "split_id": spec["split_id"], "test_fold_by_row": fold_ids},
    })
    restored = _read(folder, dataset, binding)
    pd.testing.assert_frame_equal(loaded.frame, restored.frame, check_exact=True)
    if (restored.metadata != loaded.metadata or min(fold_ids) < 0
            or shared_splits(restored)["split_id"] != spec["split_id"]):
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
            _prepare(temp, key, entry, _binding(loaded), loaded=loaded)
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


def pack(suite, blocks, root, snapshot):
    """Build only from a complete, verified inventory. No caches, jobs, credentials or weight files."""
    index = root / "response-index.json"
    doc = response_release._index(index)
    policy = distribution.register(suite)
    if ((doc["suite"], doc["suite_version"]) != (suite.name, suite.version)
            or set(doc["dataset_sha256"]) != set(suite.datasets)
            or {r["dataset"] for r in doc["artifacts"]} != set(suite.datasets)
            or not set(suite.datasets) <= policy.keys()):
        raise ValueError("Unrecognised study or incomplete source inventory")
    response_release.verify_response_release(index, blocks)
    for dataset in suite.datasets:
        artifacts._part(dataset, "dataset")
        _prepare(root, dataset, policy[dataset], doc["dataset_sha256"][dataset])
    for row in doc["artifacts"]:
        dest = root / feature_path(row["component"], row["dataset"], row["representation"])
        source = artifacts.relative_member(blocks, row["folder"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(dest, "x") as archive:
            for name in FILES:
                archive.writestr(ZipInfo(name), artifacts.relative_member(source, name).read_bytes())
        # Verify the packed copy, even if a local response directory changed between checks.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            _unpack(dest, Path(tmp), doc, row)
    paths = _names(doc)
    _write(root / INDEX, {"schema": _SCHEMA, "access": "private", "suite": suite.name,
                          "suite_version": suite.version, "files": {
                              name: artifacts.sha256_file(root / name) for name in sorted(paths)}})
    return bind(snapshot, artifacts.sha256_file(root / INDEX))


def bind(snapshot, checksum):
    body = {k: v for k, v in snapshot.items() if k != "snapshot_sha256"}
    body.update(includes_features=True, resources_sha256=checksum)
    return {**body, "snapshot_sha256": digest(body)}


def _names(doc):
    names = {feature_path(r["component"], r["dataset"], r["representation"]) for r in doc["artifacts"]}
    for dataset in doc["dataset_sha256"]:
        artifacts._part(dataset, "dataset")
        names.update(f"prepared/{dataset}/{f}" for f in ("metadata.json", "data.parquet"))
    return names


def download_index(root, suite):
    """Expose just the paths and hashes pinned by the release, never any data rows."""
    release = json.loads(artifacts.relative_member(root, "release.json").read_bytes())
    if "resources_sha256" not in release:
        return {}
    path = artifacts.relative_member(root, INDEX)
    if release.get("suite") != suite or artifacts.sha256_file(path) != release["resources_sha256"]:
        raise ValueError("Resource links are not bound to this release")
    manifest = json.loads(path.read_bytes())
    if (manifest.get("schema") != _SCHEMA or manifest.get("access") != "private"
            or manifest.get("suite") != suite or manifest.get("suite_version") != release.get("suite_version")):
        raise ValueError("Unexpected resource inventory")
    for name, checksum in manifest["files"].items():
        if not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ValueError("Invalid resource checksum")
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "prepared" and parts[2] in {"data.parquet", "metadata.json"}:
            artifacts._part(parts[1], "dataset")
        elif len(parts) != 4 or name != feature_path(parts[1], parts[2], parts[3].removesuffix(".zip")):
            raise ValueError("Unexpected resource path")
    return manifest["files"]


def check(root, suite, *, selected=None):
    """Bind the two inventories to one snapshot and check the requested bytes only."""
    from decisionlift.results import hub_layout

    paths_for = hub_layout.PATHS if hub_layout.organised(root) else {}
    release = json.loads(artifacts.relative_member(root, paths_for.get("release.json", "release.json")).read_bytes())
    manifest = artifacts.relative_member(root, paths_for.get(INDEX, INDEX))
    index = artifacts.relative_member(root, paths_for.get("response-index.json", "response-index.json"))
    if (release.get("resources_sha256") != artifacts.sha256_file(manifest)
            or release.get("response_index_sha256") != artifacts.sha256_file(index)
            or bind(release, release["resources_sha256"]) != release):
        raise ValueError("Resource manifest or feature index differs from the release")
    doc = response_release._index(index)
    resources = json.loads(manifest.read_bytes())
    if (any(item["suite"] != suite or item["suite_version"] != doc["suite_version"]
            for item in (resources, doc, release))
            or resources["schema"] != _SCHEMA or resources["access"] != "private"
            or set(resources["files"]) != _names(doc)):
        raise ValueError("Invalid resource manifest")
    paths = {}
    for name in resources["files"] if selected is None else selected:
        path = artifacts.relative_member(root, name)
        if name not in resources["files"] or artifacts.sha256_file(path) != resources["files"][name]:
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


def card(suite, front):
    lines = []
    for dataset in suite.datasets:
        lines.extend([f"- config_name: {dataset}", "  data_files:", "  - split: benchmark",
                      f"    path: prepared/{dataset}/data.parquet"])
    return front.removesuffix("---\n") + "\n".join(lines) + "\n---\n"
