"""Publish a reviewed compact release, then project its exact Hub commit into a static Space.

The source of the live page is always a downloaded, checked revision. No credentials,
inference code, raw data or contributor-supplied scripts go into the frontend.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

from decisionlift.results import compact, fetch, hub_layout, summaries


def _check(info, parent, *, public):
    if not re.fullmatch("[0-9a-f]{40}", parent) or info.sha != parent:
        raise ValueError("Unexpected Hub commit. Review current changes before retrying.")
    if info.private is not (not public):
        raise ValueError("Unexpected Hub visibility. Both destinations must match the intended audience.")


def _matches(entry, data):
    if entry is None:
        return False
    if isinstance(data, Path):
        if entry.lfs:
            from decisionlift.results.artifacts import sha256_file

            return sha256_file(data) == entry.lfs.sha256
        data = data.read_bytes()
    if entry.lfs:
        return hashlib.sha256(data).hexdigest() == entry.lfs.sha256
    git_blob = b"blob %d\0" % len(data) + data
    return hashlib.sha1(git_blob, usedforsecurity=False).hexdigest() == entry.blob_id


def _commit(api, info, kind, files, title):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    entries = {item.rfilename: item for item in info.siblings}
    changed = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)
               for name, data in files.items() if not _matches(entries.get(name), data)]
    retired = hub_layout.superseded(entries, files) if kind == "dataset" else []
    revision = info.sha
    if len(changed) > 100:
        # Send large payloads in retryable batches before one atomic repository commit.
        for start in range(0, len(changed), 80):
            api.preupload_lfs_files(info.id, repo_type=kind, additions=changed[start:start + 80],
                                    free_memory=False, num_threads=6)
            print(f"Prepared {min(len(changed), start + 80)} of {len(changed)} files", flush=True)
        _check(api.repo_info(info.id, repo_type=kind), info.sha, public=not info.private)
    if changed or retired:
        operations = [*changed, *(CommitOperationDelete(path_in_repo=name, is_folder=False) for name in retired)]
        revision = api.create_commit(info.id, repo_type=kind, parent_commit=info.sha, operations=operations,
                                     commit_message=title).oid
    remote = api.repo_info(info.id, repo_type=kind, revision=revision, files_metadata=True)
    by_name = {item.rfilename: item for item in remote.siblings}
    if (remote.sha != revision or remote.private != info.private
            or (kind == "dataset" and set(by_name) - {".gitattributes"} != set(files))
            or any(not _matches(by_name.get(key), data) for key, data in files.items())):
        raise RuntimeError(f"Could not verify {kind} files at commit {revision}")
    return revision


def review_digest(snapshot, documents):
    """Cover both the scientific snapshot and the exact card and directory approved by a reviewer."""
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in documents.items()
              if key == "README.md" or key.startswith("catalogue/")}
    if not {"README.md", "catalogue/results.csv", "catalogue/datasets.csv"} <= hashes.keys():
        raise ValueError("A publication review needs the complete guide and catalogue")
    encoded = json.dumps([snapshot, hashes], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def stage_review(folder, snapshot, private_assets, suite, *, selection=None):
    from decisionlift.results import hub_catalogue

    names = {"README.md"} | set(hub_catalogue.paths(private_assets, suite, selection))
    return review_digest(snapshot, {name: (folder / name).read_bytes() for name in names})


def _dataset_files(folder: Path, expected: str, suite, private_assets=False, selection=None) -> dict[str, bytes | Path]:
    from decisionlift.results import artifacts, hub_catalogue, resources

    if private_assets and selection:
        raise ValueError("A private archive cannot be a public selection")
    with_resources = private_assets or bool(selection)
    with_features = private_assets or bool(selection and selection.features)
    required = {"release.json", "README.md", compact.MEASUREMENTS, *compact.TABLE_FILES}
    if with_resources:
        required.update({resources.INDEX, "response-index.json"})
    path_map = hub_layout.PATHS if hub_layout.organised(folder) else {}
    names = {path_map.get(key, key): key for key in required | {"response-index.json"}}
    files = set()
    for path in folder.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError("Expected ordinary staged files")
        if path.is_file():
            files.add(path.relative_to(folder).as_posix())
    catalogue_names = hub_catalogue.paths(private_assets, suite, selection)
    supplied = files & catalogue_names
    files -= supplied
    metadata = files & names.keys()
    if not required <= {names[key] for key in metadata} or (files != metadata and not with_resources):
        raise ValueError("A compact release can contain only scores, tables, card and optional index")
    data = {names[key]: artifacts.relative_member(folder, key).read_bytes() for key in sorted(metadata)}
    release = json.loads(data["release.json"])
    if (not re.fullmatch("[0-9a-f]{64}", expected or "") or (not supplied and release.get("snapshot_sha256") != expected)
            or release.get("includes_features") is not with_features
            or ("resources_sha256" in release) != with_resources):
        raise ValueError("Staged results differ from the approved snapshot")
    # Verify a private copy of the exact bytes that the commit will use. An old release.json
    # cannot authorize a different table, index or set of measurement records.
    with tempfile.TemporaryDirectory(prefix="decisionlift-verify-") as directory:
        root = Path(directory)
        for key, raw in data.items():
            (root / key).write_bytes(raw)
        compact.restore(root, suite.name, records=True)
        fetch._check_release(suite, root, tables_only=False)
        problems = fetch.bundle_problems(root / suite.name, artifacts=False, suite=suite)
        if problems:
            raise ValueError(f"Unverified upload: {problems[:3]}")
    if with_resources:
        doc, selected = resources.check(folder, suite.name, selection=selection)
        if set(doc["dataset_sha256"]) != set(suite.datasets) or doc["suite_version"] != suite.version:
            raise ValueError("Unexpected dataset inventory")
        if files != metadata | set(selected):
            raise ValueError("Unexpected files in the resource tree")
        if selection:
            if not supplied:
                raise ValueError("Public resources require the complete publication guide and catalogue")
            resources.verify_selection(suite, folder, selection, doc, json.loads(data["sources.json"]))
        data.update(selected)
    # Older stages have no directory. New ones must describe these exact files.
    if supplied:
        if supplied != catalogue_names:
            raise ValueError("Incomplete Hub catalogue")
        catalogue = hub_catalogue.build(suite, folder, private_assets=private_assets, selection=selection)
        if any(artifacts.relative_member(folder, key).read_bytes() != content for key, content in catalogue.items()):
            raise ValueError("Hub catalogue differs from the staged results")
        data.update(catalogue)
        if review_digest(release["snapshot_sha256"], data) != expected:
            raise ValueError("Staged content or publication guide differs from the approved review")
    return {path_map.get(k, k): v for k, v in data.items()}


def public_links(suite, *, verified=None):
    """Only public links belong on a board built from a private archive."""
    from decisionlift.results import distribution

    sources = distribution.register(suite)
    ids = sorted({entry["multabench"]["repo"] for entry in sources.values() if entry.get("multabench")})
    links = {"repository": (suite.hub or {}).get("repository"), "upstream_datasets": ids}
    # Keep mirrors tied to the exact study input, even when the archive is private.
    links["upstream_sources"] = {
        dataset: (entry["revision"], f"https://huggingface.co/datasets/{ref['repo']}/tree/{ref['revision']}")
        for dataset, entry in sources.items() if dataset in suite.datasets
        and (ref := entry.get("multabench")) and ref.get("repo") and ref.get("revision")
    }
    reviews = (verified or {}).get("source_reviews")
    if reviews:
        # Only the public fields of the revision-checked source catalogue.
        links["source_reviews"] = {
            dataset: {key: row[key] for key in ("terms", "finding", "scope", "checked")}
            for dataset, row in reviews.items() if dataset in suite.datasets
        }
    return links


def _public_destination(api, dataset, suite):
    """An archive retains private history even if the latest commit has no resource files."""
    from decisionlift.results import distribution, resources

    reserved = distribution.policy(suite).get("private_archive", "")
    if dataset.id.casefold() == reserved.casefold():
        raise ValueError("Public upload blocked while the Dataset contains private research history")
    if any(s.rfilename in {resources.INDEX, hub_layout.PATHS[resources.INDEX]} for s in dataset.siblings):
        # A previous public subset may be extended. Never treat a legacy private inventory as public.
        with tempfile.TemporaryDirectory(prefix="decisionlift-audience-") as directory:
            local = api.snapshot_download(repo_id=dataset.id, repo_type="dataset", revision=dataset.sha,
                                          allow_patterns=hub_layout.patterns(["release.json", resources.INDEX]),
                                          local_dir=directory)
            if not resources.download_index(Path(local), suite.name, public_only=True):
                raise ValueError("Missing public resource inventory")


def publish(suite, *, api, build_site, dataset_parent, space_parent, public=False, folder=None, expected=None,
            private_assets=False, public_space=False, selection=None):
    """Use a fresh compact stage from the CLI or retry just the Space at the Dataset head."""
    hub = dict(suite.hub or {})
    if not hub.get("dataset") or not hub.get("space"):
        raise ValueError("Configure both the Dataset and Space IDs before publishing")
    if selection and (not public or private_assets or folder is None):
        raise ValueError("A selection requires a reviewed public stage")
    if private_assets and (public or folder is None or api.whoami()["name"] != hub["dataset"].split("/")[0]):
        raise ValueError("Resources require the owner's private personal Dataset and a reviewed stage")
    dataset = api.repo_info(hub["dataset"], repo_type="dataset", files_metadata=True)
    space = api.repo_info(hub["space"], repo_type="space", files_metadata=True)
    _check(dataset, dataset_parent, public=public)
    _check(space, space_parent, public=public or public_space)
    if public:
        _public_destination(api, dataset, suite)
    if getattr(space, "sdk", None) != "static":
        raise ValueError("Expected a static Space")
    revision = dataset.sha
    if folder is not None:
        files = _dataset_files(folder, expected, suite, private_assets, selection)
        if "catalogue/results.csv" not in files:
            raise ValueError("Re-stage with the current publication guide and review digest")
        hub_layout.superseded({s.rfilename for s in dataset.siblings}, files)
        revision = _commit(api, dataset, "dataset", files, f"Release {suite.name} results {expected[:12]}")
    print(f"Verified Dataset revision {revision}", flush=True)
    with tempfile.TemporaryDirectory(prefix="decisionlift-publish-") as directory:
        root = Path(directory)
        source = fetch.report_source(suite, root, revision, api=api)
        # A public Space may display aggregate metrics from a private release.
        # Build from an allowlist so the browser receives no private identifiers or file URLs.
        if public_space and not public:
            source = public_links(suite, verified=source)
        build_site(summaries.load(suite.name, root), root / "site", hub=source)
        page = {name: (root / "site" / name).read_bytes() for name in ("README.md", "index.html")}
        _check(api.repo_info(dataset.id, repo_type="dataset"), revision, public=public)
        _check(api.repo_info(space.id, repo_type="space"), space_parent, public=public or public_space)
        deployed = _commit(api, space, "space", page, f"Explore {suite.name} Dataset {revision[:12]}")
        _check(api.repo_info(space.id, repo_type="space"), deployed, public=public or public_space)
        _check(api.repo_info(dataset.id, repo_type="dataset"), revision, public=public)
        return revision, deployed
