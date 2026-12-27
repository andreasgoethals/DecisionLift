"""Fetch a published result bundle (records, summaries, optionally artifacts) and verify it.

    decisionlift fetch --suite decisionlift-v1 [--artifacts] [--revision REV] [--repo OWNER/NAME]

The bundle is a Hugging Face dataset named in the suite YAML (`hub: {dataset: <repo id>}`)
with the layout documented in results/README.md:

    <suite>/records/<evaluation>/<component>/<dataset>.json
    <suite>/summaries/{*.csv, *.parquet, sources.json, MANIFEST.json}
    <suite>/response-index.json                         (when responses are released)
    <suite>/artifacts/evidence/sha256/<sha256>          (only with --artifacts)
    <suite>/artifacts/...                                (responses, predictions)

Nothing is installed unless every downloaded file checks out: the summary MANIFEST, every
record against the SHA-256 the summaries' `sources.json` lists for it, and (with
`--artifacts`) every evidence file against its content address and every evidence key a
record names, including the individual prediction folds. Records land at `results/<suite>/<evaluation>/...` (the repository layout),
summaries and artifacts beside them. `huggingface_hub` is optional and imported only here.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from decisionlift.results import prediction_index


def hub_snapshot(repo: str, revision: str | None, patterns: list[str], target: Path, *, api=None, downloads=None,
                 reviews=None) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("decisionlift fetch needs the optional package huggingface_hub "
                         "(pip install huggingface_hub)") from exc
    from decisionlift.results import compact, hub_layout

    suite = patterns[0].split("/", 1)[0]
    tables = f"{suite}/summaries/**" in patterns
    records = f"{suite}/records/**" in patterns
    from decisionlift.results import resources

    selection = resources.feature_patterns(patterns[-1]) if not tables else []
    selected = [*patterns, *selection]
    if tables:
        selected.extend(["release.json", *compact.TABLE_FILES])
        if downloads is not None:
            selected.append(resources.INDEX)
        if reviews is not None:
            selected.append("catalogue/datasets.csv")
        if records:
            selected.extend([compact.MEASUREMENTS, "response-index.json"])
    download = api.snapshot_download if api is not None else snapshot_download
    root = Path(download(repo_id=repo, repo_type="dataset", revision=revision,
                         allow_patterns=hub_layout.patterns(selected), local_dir=str(target)))
    hub_layout.unpack_download(root)
    if tables and (root / "MANIFEST.json").exists():
        if f"{suite}/artifacts/**" in patterns:
            raise ValueError("This compact release has no prediction artifacts. Fetch the records without --artifacts.")
        compact.restore(root, suite, records=records)
    if tables and downloads is not None and (root / "release.json").is_file():
        downloads.update(resources.download_index(root, suite))
    if tables and reviews is not None:
        from decisionlift.results.hub_catalogue import read_reviews

        reviews.update(read_reviews(root, suite))
    if selection and (root / resources.INDEX).is_file():
        resources.restore_feature(root, suite, selection[-1])
    if not tables and not (root / suite / "response-index.json").is_file():
        raise ValueError("No downloadable feature blocks in this revision. An inventory alone cannot supply features.")
    return root


def _prediction_refs(record):
    """The logical Parquet members a score record actually uses, irrespective of packaging."""
    for config in record.configurations:
        for fold in config.per_fold:
            if not isinstance(fold, dict) or "artifact" not in fold:
                continue
            key, checksum = fold["artifact"], fold.get("sha256")
            if (not isinstance(key, str) or not isinstance(checksum, str)
                    or record.provenance.artifact_checksums.get(key) != checksum
                    or key.split("/")[:3] != [record.evaluation, record.component.name, record.dataset.name]
                    or len(key.split("/")) != 6 or not key.endswith(".parquet")):
                raise ValueError(f"Invalid prediction reference or checksum for {key!r}")
            yield key, checksum


@prediction_index.session()
def _check_predictions(folder, references):
    from decisionlift.results import artifacts

    files = {path.relative_to(folder).as_posix() for path in artifacts.prediction_files(folder)}
    if files != references.keys():
        raise ValueError(f"Prediction inventory differs ({len(references.keys() - files)} missing, "
                         f"{len(files - references.keys())} unreferenced)")
    for name, checksum in references.items():
        path = artifacts.relative_member(folder, name)
        if artifacts.prediction_checksum(path) != checksum:
            raise ValueError(f"{name}: prediction checksum differs from its record")


def bundle_problems(bundle: Path, *, artifacts: bool, responses: bool = False, suite=None,
                    score_source: Path | None = None) -> list[str]:
    """Problems of one downloaded suite bundle (`<suite>/` with records/, summaries/, artifacts/)."""
    from decisionlift.results import ScoreRecord
    from decisionlift.results import artifacts as evidence
    from decisionlift.results.artifacts import sha256_file
    from decisionlift.results.scoring import check_b5_record

    if bundle.is_symlink() or bundle.is_junction():
        return ["Unexpected link at bundle root"]
    for path in bundle.rglob("*"):
        if path.is_symlink() or path.is_junction():
            return [f"Unexpected link in bundle: {path.relative_to(bundle)}"]
    summaries = bundle / "summaries"
    if not (summaries / evidence.MANIFEST).is_file():
        return ["the bundle has no summaries/MANIFEST.json"]
    problems = [f"summaries: {p}" for p in evidence.verify_manifest(summaries)]
    actual_artifacts, allowed_artifacts = set(), set()
    for path in bundle.rglob("*"):
        relative = path.relative_to(bundle)
        if not path.is_file():
            continue
        parts = relative.parts
        if parts[0] == evidence.BUNDLE_ARTIFACTS:
            actual_artifacts.add(relative.as_posix())
        if (relative.as_posix() == "response-index.json"
                or (parts[0] == "summaries" and len(parts) == 2 and not path.name.endswith(".pending"))
                or (parts[0] == "records" and len(parts) == 4 and path.suffix == ".json")
                or (responses and parts[:2] == ("artifacts", "responses"))
                or (artifacts and parts[0] == "artifacts" and len(parts) >= 3
                    and parts[1] in {"responses", "evidence", "predictions"})):
            continue
        problems.append(f"Unexpected bundle file: {relative}")
    try:
        sources = json.loads((summaries / "sources.json").read_text(encoding="utf-8"))
        listed = sources.get("record_sha256") if isinstance(sources, dict) else None
        if not isinstance(listed, dict):
            raise ValueError("record_sha256 is not a mapping")
        if suite is not None and (sources.get("suite"), sources.get("suite_version"), sources.get("records")) != (
                suite.name, suite.version, len(listed)):
            raise ValueError("Summary inventory does not match the selected release")
    except (OSError, ValueError) as exc:
        return problems + [f"summaries/sources.json: unreadable ({exc})"]
    if (summaries / "records.parquet").is_file():
        import pandas as pd

        from decisionlift.results.summaries import check_inventory

        try:
            check_inventory(pd.read_parquet(summaries / "records.parquet"), sources)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            problems.append(f"summaries/records.parquet: {exc}")
    records = bundle / "records"
    from decisionlift.results import store

    if score_source is None:
        present = {p.relative_to(records).as_posix(): p for p in records.rglob("*.json")} if records.is_dir() else {}
    else:
        if records.exists() or score_source.name != bundle.name:
            return ["Cannot mix staged scores with an external record source"]
        present = {p.relative_to(score_source).as_posix(): p
                   for p in store.record_files(bundle.name, score_source.parent)}
    for name in sorted(listed.keys() - present.keys()):
        problems.append(f"records/{name}: listed in sources.json but missing")
    for name in sorted(present.keys() - listed.keys()):
        problems.append(f"records/{name}: not listed in sources.json")
    keys, predictions = set(), {}
    b5_versions = set()
    for name in sorted(listed.keys() & present.keys()):
        if store.record_sha256(present[name]) != listed[name]:
            problems.append(f"records/{name}: checksum differs from sources.json")
            continue
        try:
            record = ScoreRecord.read(present[name])
            if (record.suite != bundle.name
                    or name != f"{record.evaluation}/{record.component.name}/{record.dataset.name}.json"):
                raise ValueError("Record path and declared identity differ")
            if record.evaluation == "B5":
                b5_versions.add(record.evaluation_version)
                check_b5_record(record)
            checksums = record.provenance.artifact_checksums
            for key, value in _prediction_refs(record):
                if predictions.setdefault(key, value) != value:
                    raise ValueError(f"Conflicting prediction hashes for {key}")
        except Exception as exc:  # noqa: BLE001 - any unreadable record is a verification problem
            problems.append(f"records/{name}: unreadable record ({type(exc).__name__}: {exc})")
            continue
        for key, declared in checksums.items():
            if key.startswith(evidence.EVIDENCE + "/"):
                keys.add(key)
                if key.rsplit("/", 1)[1] != declared:
                    problems.append(f"records/{name}: {key} declares checksum {declared!r}, which differs from its key")
    if len(b5_versions) > 1:
        problems.append("Bundle mixes archived and revised B5 records")
    index = bundle / "response-index.json"
    blocks = bundle / evidence.BUNDLE_ARTIFACTS / "responses"
    if index.exists() or responses or (artifacts and blocks.exists()):
        from decisionlift.results.response_release import verify_response_release

        try:
            inventory = json.loads(index.read_text(encoding="utf-8"))
            if (inventory.get("schema") != "decisionlift.response-index/1"
                    or inventory.get("suite") != bundle.name or not inventory.get("artifacts")
                    or (suite is not None and inventory.get("suite_version") != suite.version)):
                raise ValueError("unrecognised or wrong-suite response index")
            if artifacts or responses:
                from decisionlift.results import response_packs

                verify_response_release(index, blocks)
                for entry in inventory["artifacts"]:
                    if response_packs.packed(blocks, entry):
                        allowed_artifacts.add(f"{evidence.BUNDLE_ARTIFACTS}/responses/{entry['component']}.zip")
                        continue
                    allowed_artifacts.update(
                        f"{evidence.BUNDLE_ARTIFACTS}/responses/{entry['folder']}/{name}"
                        for name in (evidence.MANIFEST, "features.parquet", "requests.parquet", "identity.json")
                    )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            problems.append(f"response-index.json: {exc}")
    if artifacts:
        try:
            from decisionlift.results import packed_predictions

            pred = bundle / evidence.BUNDLE_ARTIFACTS / "predictions"
            _check_predictions(pred, predictions)
            checked = set()
            for name in predictions:
                path = pred / name
                manifest = path.parent / evidence.MANIFEST
                if path.is_file() and manifest.is_file() and manifest not in checked:
                    problems.extend(evidence.verify_manifest(path.parent))
                    allowed_artifacts.add(manifest.relative_to(bundle).as_posix())
                    checked.add(manifest)
                physical = path if path.is_file() else path.parents[2] / packed_predictions.NAME
                allowed_artifacts.add(physical.relative_to(bundle).as_posix())
        except (OSError, ValueError) as exc:
            problems.append(f"predictions: {exc}")
        folder = bundle / evidence.EVIDENCE
        allowed_artifacts.update(keys)
        stored = {p.name: p for p in folder.iterdir() if p.is_file()} if folder.is_dir() else {}
        for key in sorted(keys):
            if key.rsplit("/", 1)[1] not in stored:
                problems.append(f"{key}: evidence named by a record is missing")
        for name, path in sorted(stored.items()):
            if sha256_file(path) != name:
                problems.append(f"{evidence.EVIDENCE}/{name}: content differs from its address")
    for member in sorted(actual_artifacts - allowed_artifacts):
        problems.append(f"Unexpected or unreferenced artifact: {member}")
    return problems


def install(bundle: Path, suite: str, root: Path, *, force: bool = False, members=None) -> int:
    """Return the number of verified files present, including unchanged files on a retry."""
    from contextlib import ExitStack

    from decisionlift.core.utils.locking import file_lock
    from decisionlift.results import artifacts, store

    artifacts._part(suite, "suite")
    root = Path(root).resolve()
    files = sorted(p for p in bundle.rglob("*") if p.is_file()) if members is None else list(members)
    groups = {path.parent.relative_to(bundle / "records").as_posix()
              for path in files if path.is_relative_to(bundle / "records")}
    if len({g.casefold() for g in groups}) != len(groups):
        raise ValueError("Case-colliding score components in download")
    with (file_lock(store.lock_path(root, f"response-index-{suite}")),
          file_lock(store.lock_path(root, f"summaries/{suite}")), ExitStack() as locks):
        for group in sorted(groups, key=str.casefold):
            locks.enter_context(store.component_lock(root, artifacts.relative_member(root / suite, group)))
        return _install_locked(bundle, suite, root, force, files)


def _check_features(target, folders, *, archives=(), new_index=False):
    """Verify installed blocks, including no-op retries, before committing summaries."""
    from decisionlift.results import response_packs, response_release

    blocks = target / "artifacts" / "responses"
    packs = set(archives)
    if new_index:
        packs.update(p.stem for p in blocks.glob("*.zip"))
    unseen = set(folders)
    if new_index:
        # A records-only update can also strand a previous selective download.
        unseen.update(p.relative_to(blocks).as_posix() for p in blocks.glob("*/*/*__*") if p.is_dir())
    if not unseen and not packs:
        return
    index = target / "response-index.json"
    doc = response_release._index(index)
    if doc["suite"] != target.name:
        raise ValueError("Feature release suite mismatch")
    if packs:
        # A forced records-only upgrade must not invalidate an installed archive.
        response_release.verify_response_release(index, blocks, components=packs)
    for row in doc["artifacts"]:
        if row["folder"] in unseen:
            unseen.remove(row["folder"])
            if row["component"] not in packs:
                with response_packs.source(blocks, row, doc) as source:
                    response_release._verified_block(doc["suite"], source, row, doc.get("dataset_sha256"))
    if unseen:
        raise ValueError(f"Unindexed feature block: {min(unseen)}")


def _install_locked(bundle, suite, root, force, members):
    from decisionlift.core.utils.files import staging_directory
    from decisionlift.results import score_batches, summaries
    from decisionlift.results.artifacts import relative_member, sha256_file

    target = relative_member(root, suite)
    moves, destinations, groups = [], set(), {}
    folders, archives = set(), set()
    files = members
    for path in files:
        relative = path.relative_to(bundle)
        name = relative.relative_to("records") if relative.parts[0] == "records" else relative
        destination = relative_member(target, name.as_posix())
        if destination in destinations:
            raise ValueError(f"Duplicate install destination {name}")
        destinations.add(destination)
        if relative.parts[0] == "records":
            folder = destination.parent
            if len(name.parts) != 3 or destination.suffix != ".json" or destination.name == score_batches.NAME:
                raise ValueError(f"Unexpected score path {name}")
            if score_batches.packed(folder) or not any(folder.glob("*.json")):
                groups.setdefault(folder, []).append((path, destination))
                continue
        if name.parts[:2] == ("artifacts", "responses"):
            from decisionlift.results import response_packs

            blocks = target / "artifacts" / "responses"
            if len(name.parts) == 3 and name.suffix == ".zip":
                archives.add(name.stem)
            else:
                folders.add(Path(*name.parts[2:-1]).as_posix())
            if response_packs.contains_identical(blocks, Path(*name.parts[2:]), path):
                continue
        if destination.is_file():
            if sha256_file(destination) == sha256_file(path):
                continue
            if not force:
                raise SystemExit(f"{destination} differs from the published bundle; rerun with --force to replace it")
        moves.append((path, destination))
    # Install the index last so a first download cannot expose a partial block as complete.
    priority = {"MANIFEST.json": 1, "response-index.json": 2}
    tables = target / "summaries"
    payload = [(src, dst) for src, dst in moves if dst.parent != tables]
    if not moves and not groups:
        _check_features(target, folders, archives=archives)
        return len(files)
    from decisionlift.core.utils.files import ReplacementBlocked, atomic_replace

    # Roll back records, indexes and newly installed files together with the tables.
    # Back up changed destinations only. A first installation copies no previous data.
    with staging_directory(root) as stage:
        # Keep the wire format independently verifiable. Merge only the selected
        # datasets, then commit batches through the same all-or-rollback path.
        for i, (folder, updates) in enumerate(groups.items()):
            values = score_batches.members(folder)
            changed_group = False
            for source, logical in updates:
                data = source.read_bytes()
                if values.get(logical.stem) == data:
                    continue
                if logical.stem in values and not force:
                    raise SystemExit(f"{logical} differs from the published bundle; rerun with --force to replace it")
                score_batches.check_path(logical, data)
                values[logical.stem] = data
                changed_group = True
            if changed_group:
                staged = stage / f"batch-{i}"
                score_batches.publish(staged, values)
                entry = staged / score_batches.NAME, folder / score_batches.NAME
                payload.append(entry)
                moves.append(entry)
        reports = stage / "tables"
        reports.mkdir()
        for path, destination in moves:
            if destination.parent == tables:
                shutil.copyfile(path, reports / destination.name)
        changed, created = [], []

        def ensure_directory(folder):
            # Remember only directories created by this installation. A failed
            # first block must not leave a phantom partial block in the inventory.
            missing = []
            while folder != root and not folder.exists():
                missing.append(folder)
                folder = folder.parent
            for directory in reversed(missing):
                try:
                    directory.mkdir()
                except FileExistsError:
                    if not directory.is_dir() or directory.is_symlink() or directory.is_junction():
                        raise
                else:
                    created.append(directory)

        try:
            for i, (path, destination) in enumerate(sorted(payload, key=lambda p: priority.get(p[1].name, 0))):
                old = stage / str(i)
                if destination.is_file():
                    shutil.copyfile(destination, old)
                # Never leave .pending files in a strict four-member block.
                ensure_directory(destination.parent)
                temporary = stage / f"{i}.pending"
                shutil.copyfile(path, temporary)
                atomic_replace(temporary, destination)
                changed.append((destination, old))
            _check_features(target, folders, archives=archives, new_index=any(
                dst == target / "response-index.json" for _, dst in payload
            ))
            if len(payload) != len(moves):
                ensure_directory(tables)
                summaries.publish_tables(reports, tables)
        except BaseException:
            errors = []
            for destination, old in reversed(changed):
                try:
                    if old.is_file():
                        atomic_replace(old, destination)
                    else:
                        destination.unlink(missing_ok=True)
                except OSError as exc:
                    errors.append(exc)
            for directory in reversed(created):
                try:
                    directory.rmdir()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    import errno

                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        errors.append(exc)
            if errors:
                raise ReplacementBlocked(f"Cannot restore the entire release. Recovery files at {stage}") from errors[0]
            raise
    return len(files)


@prediction_index.session()
def _stage_record_artifacts(base, bundle, records):
    """Build fresh label-free cells. Private stores and stray working files stay on the host."""
    from decisionlift.results import ScoreRecord, packed_predictions
    from decisionlift.results import artifacts as files

    source = base / files.BUNDLE_ARTIFACTS / "predictions"
    published = bundle / files.BUNDLE_ARTIFACTS / "predictions"
    pending, size = [], 0
    for record_path in records:
        record = ScoreRecord.read(record_path)
        for key, expected in record.provenance.artifact_checksums.items():
            if not key.startswith(files.EVIDENCE + "/"):
                continue
            if key != f"{files.EVIDENCE}/{expected}" or len(expected) != 64:
                raise ValueError(f"{key}: evidence reference differs from its address")
            target = files.relative_member(bundle, key)
            if target.is_file():
                continue
            original = files.relative_member(base, key)
            if files.sha256_file(original) != expected:
                raise ValueError(f"{key}: evidence differs from its address")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        for key, expected in _prediction_refs(record):
            path = files.relative_member(source, key)
            data = files.prediction_bytes(path)
            if files.sha256_bytes(data) != expected:
                raise ValueError(f"{key}: prediction checksum differs from its record")
            # Recheck the label-free schema and identity before copying any incoming bytes.
            _, metadata = files._decode_predictions(path, data)
            if (metadata["evaluation"], metadata["component"], metadata["dataset"]) != (
                    record.evaluation, record.component.name, record.dataset.name):
                raise ValueError(f"{key}: prediction identity differs from its record")
            target = files.relative_member(published, key)
            if pending and (target.parents[2] != pending[0][0].parents[2]
                            or len(pending) >= 64 or size + len(data) > 16 << 20):
                packed_predictions.put_many(pending)
                pending, size = [], 0
            pending.append((target, data))
            size += len(data)
    packed_predictions.put_many(pending)


def stage(suite: str, root: Path, out: Path, *, artifacts: bool = False, responses: bool = False,
          stream_scores: bool = False) -> Path:
    """Arrange a local suite in the published layout under `out/<suite>/` (for upload; offline)."""
    from decisionlift.results import store
    from decisionlift.results.artifacts import BUNDLE_ARTIFACTS, relative_member

    base = store.suite_root(suite, root)
    bundle = Path(out) / suite
    if bundle.exists() and any(bundle.iterdir()):
        raise ValueError("Stage in an empty directory to avoid mixing releases")
    if stream_scores and (artifacts or responses):
        raise ValueError("Streaming scores is only for compact releases")
    records = [] if stream_scores else store.record_files(suite, root)
    for path in records:
        destination = bundle / "records" / path.relative_to(base)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(store.record_bytes(path))
    summaries = store.summaries_dir(suite, root)
    inventory = json.loads((summaries / "MANIFEST.json").read_bytes())
    (bundle / "summaries").mkdir(parents=True, exist_ok=True)
    for name in ("MANIFEST.json", *inventory["files"]):
        if "/" in name or "\\" in name or Path(name).suffix not in {".json", ".csv", ".parquet"}:
            raise ValueError(f"Unexpected summary member {name!r}")
        shutil.copyfile(relative_member(summaries, name), bundle / "summaries" / name)
    index = store.response_index_path(suite, root)
    if index.is_file():
        shutil.copyfile(index, bundle / index.name)
    if artifacts:
        _stage_record_artifacts(base, bundle, records)
    if artifacts or responses:
        blocks = base / BUNDLE_ARTIFACTS / "responses"
        if responses or blocks.is_dir() or index.is_file():
            from decisionlift.results.response_release import verify_response_release

            verify_response_release(index, blocks)
            from decisionlift.results import response_packs

            doc = json.loads(index.read_text(encoding="utf-8"))
            for entry in doc["artifacts"]:
                folder = entry["folder"]
                with response_packs.source(blocks, entry, doc) as source:
                    shutil.copytree(relative_member(source, folder), bundle / BUNDLE_ARTIFACTS / "responses" / folder)
    return bundle


def fetch_features(suite, root: Path, *, component: str, dataset: str, representation: str,
                   revision=None, repo=None, snapshot=hub_snapshot):
    """Fetch one verified block, without downloading other models, evidence or weights."""
    from decisionlift.results import artifacts, response_release

    repo = repo or (suite.hub or {}).get("dataset")
    if not repo:
        raise SystemExit("No published dataset configured for this suite. Pass --repo")
    if representation not in {"joint", "per_column"}:
        raise ValueError("Choose joint or per_column")
    for value in (suite.name, component, dataset):
        artifacts._part(value, "feature selection")
    prefix = f"{component}/{dataset}/{representation}__"
    patterns = [f"{suite.name}/response-index.json", f"{suite.name}/artifacts/responses/{prefix}*/*"]
    with tempfile.TemporaryDirectory(prefix="decisionlift-block-") as temp:
        bundle = Path(snapshot(repo, revision, patterns, Path(temp))) / suite.name
        index = bundle / "response-index.json"
        if any(p.is_symlink() or p.is_junction() for p in (bundle, index, bundle / "artifacts",
                                                           bundle / "artifacts" / "responses")):
            raise ValueError("Linked paths are not permitted in a feature bundle")
        doc = response_release._index(index)
        if doc["suite"] != suite.name or doc["suite_version"] != suite.version:
            raise ValueError("Response index belongs to a different suite or release")
        rows = [r for r in doc["artifacts"] if (r["component"], r["dataset"], r["representation"])
                == (component, dataset, representation)]
        if len(rows) != 1 or rows[0]["folder"] != prefix + rows[0]["artifact_id"][:16]:
            raise ValueError("Expected one matching response block")
        blocks = bundle / "artifacts" / "responses"
        folder, _ = response_release._verified_block(suite.name, blocks, rows[0], doc.get("dataset_sha256"))
        return install(bundle.resolve(), suite.name, root, members=[index.resolve(), *folder.iterdir()])


def _check_release(suite, local: Path, *, tables_only: bool):
    """Match the selected revision's release metadata when provided. Older exports lack this file."""
    from decisionlift.results import artifacts, distribution

    path = artifacts.relative_member(local, "release.json")
    if not path.exists():
        return
    release = json.loads(path.read_bytes())
    if not isinstance(release, dict) or not isinstance(release.get("includes_features"), bool):
        raise ValueError("Invalid release metadata")
    actual = distribution.release_snapshot(suite, local / suite.name, responses=release["includes_features"])
    if tables_only:
        # The index is intentionally absent from a tables-only download.
        from decisionlift.core.utils.serialization import digest

        actual.pop("snapshot_sha256")
        actual["response_index_sha256"] = release.get("response_index_sha256")
        actual["snapshot_sha256"] = digest(actual)
    if "resources_sha256" in release:
        from decisionlift.results.resources import bind

        actual = bind(actual, release["resources_sha256"], includes_features=release["includes_features"])
    if actual != release:
        raise ValueError("Downloaded files do not match the declared release")


def report_source(suite, root, revision, *, api=None):
    """Use one pinned download for summary verification and optional resource links."""
    from functools import partial

    hub = dict(suite.hub or {})
    downloads = {}
    reviews = {}
    fetch_summaries(suite, root, revision=revision,
                    snapshot=partial(hub_snapshot, api=api, downloads=downloads, reviews=reviews))
    return {**hub, "dataset_revision": revision, "downloads": downloads, "source_reviews": reviews}


def fetch_summaries(suite, root: Path, *, revision=None, repo=None, force=False, snapshot=hub_snapshot) -> int:
    """Download only the report tables and their inventories. No records, features or weights."""
    from decisionlift.results import artifacts, summaries

    repo = repo or (suite.hub or {}).get("dataset")
    if not repo:
        raise ValueError("Specify a published dataset ID with --repo")
    artifacts._part(suite.name, "suite")
    with tempfile.TemporaryDirectory(prefix="decisionlift-tables-") as temp:
        local = Path(snapshot(repo, revision, [f"{suite.name}/summaries/**"], Path(temp)))
        bundle = local / suite.name
        folder = bundle / "summaries"
        expected = {f"{t}.{suffix}" for t in summaries.TABLES for suffix in ("parquet", "csv")}
        expected.update({"sources.json", artifacts.MANIFEST})
        files = list(folder.iterdir())
        if (bundle.is_symlink() or folder.is_symlink() or bundle.is_junction() or folder.is_junction()
                or {p.name for p in files} != expected or any(p.is_symlink() or not p.is_file() for p in files)):
            raise ValueError("Unexpected summary layout")
        sources = summaries.load(suite.name, local)["_sources"]
        if ((sources.get("suite"), sources.get("suite_version")) != (suite.name, suite.version)
                or sources.get("records") != len(sources.get("record_sha256", {}))):
            raise ValueError("Summary inventory does not match the selected release")
        _check_release(suite, local, tables_only=True)
        if summaries.stale_records(suite.name, root, sources):
            raise ValueError("Local records differ from the release. Use a separate --root")
        return install(bundle, suite.name, Path(root), force=force, members=files)


def fetch(suite, root: Path, *, artifacts: bool = False, revision: str | None = None, repo: str | None = None,
          force: bool = False, snapshot=hub_snapshot) -> int:
    """Download one suite and return the verified file count, including unchanged files."""
    from decisionlift.results.artifacts import _part

    _part(suite.name, "suite")
    repo = repo or (suite.hub or {}).get("dataset")
    if not repo:
        raise SystemExit(f"Suite {suite.name} names no published dataset (hub: {{dataset: ...}}); pass --repo")
    patterns = [f"{suite.name}/records/**", f"{suite.name}/summaries/**", f"{suite.name}/response-index.json"]
    if artifacts:
        patterns.append(f"{suite.name}/artifacts/**")
    with tempfile.TemporaryDirectory(prefix="decisionlift-fetch-") as temp:
        local = Path(snapshot(repo, revision, patterns, Path(temp)))
        bundle = local / suite.name
        problems = bundle_problems(bundle, artifacts=artifacts, suite=suite)
        if problems:
            raise SystemExit("The published bundle failed verification:\n  " + "\n  ".join(problems[:20]))
        _check_release(suite, local, tables_only=False)
        return install(bundle, suite.name, Path(root), force=force)
