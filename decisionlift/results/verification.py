"""Verify score rows against their suite, source evidence, and released inventory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from decisionlift.core import registry
from decisionlift.core.utils.paths import fold_predictions_dir


def submitted_scores(base="HEAD^1", head="HEAD"):
    """Identify new or changed logical scores in the checked-out merge commit.

    A batch edit or a change of storage layout must not resubmit unchanged peers
    as new evidence. The complete suite is still subject to release verification.
    """
    import os
    import subprocess

    from decisionlift.results import score_batches, store

    changed = subprocess.check_output(["git", "diff", "-z", "--name-only", "--no-renames",
                                       "--diff-filter=AM", base, head, "--", "results"])
    folders = {p.parent for raw in changed.split(b"\0") if raw and len((p := Path(os.fsdecode(raw))).parts) == 5
               and p.parts[2] not in store.RESERVED and p.suffix == ".json"}
    if not folders:
        return
    tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", base, "--", "results"])
    previous = {}
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as git:
        for entry in filter(None, tree.split(b"\0")):
            meta, name = entry.split(b"\t", 1)
            path = Path(os.fsdecode(name))
            if path.parent not in folders or path.suffix != ".json":
                continue
            oid = meta.split()[2]
            git.stdin.write(oid + b"\n")
            git.stdin.flush()
            actual, kind, size = git.stdout.readline().split()
            data = git.stdout.read(int(size))
            if actual != oid or kind != b"blob" or len(data) != int(size) or git.stdout.read(1) != b"\n":
                raise ValueError(f"Cannot read the base score blob at {path}")
            previous.update(score_batches.blob_digests(path, data))
        git.stdin.close()
        if git.wait():
            raise ValueError("Cannot verify base score inventory")
    for folder in sorted(folders):
        for path in score_batches.paths(folder):
            if previous.get(path) != store.record_sha256(path):
                yield path


def _b5_archive(root, suite):
    """Only the exact historical panel remains valid under the revised study.

    Compute from the installed records, including unselected components. A bundle
    cannot approve its own stale records by regenerating a summary manifest.
    """
    from decisionlift.core.utils.serialization import digest
    from decisionlift.results import store

    identities = registry.suite_documents().get(suite, {}).get("release_identities", {})
    pinned = identities.get("archived_record_inventories", {}).get("B5.v1")
    if not pinned:
        return False
    base = store.suite_root(suite, root)
    inventory = {path.relative_to(base).as_posix(): hashlib.sha256(data).hexdigest()
                 for path, data in store.iter_record_bytes(suite, root, evaluation="B5")}
    return digest(inventory) == pinned


def checksum_problems(record, cache: dict, *, required=False, evidence=None, checked_separately=(),
                      bundle=None) -> tuple[list[str], int]:
    """Verify installed evidence. Full suite verification requires it.

    A key under `artifacts/` is a path relative to the suite bundle (`bundle`, i.e.
    `results/<suite>/`). Legacy `output/...` keys resolve against the output tier of this
    checkout (DATA or PROJECT on the cluster). Any key whose file is absent falls back to
    the content-addressed copy `evidence/<sha256>` when one is installed. A content-addressed
    key (`artifacts/evidence/sha256/<digest>`) must name the digest its record declares.
    Only fold artifacts passed to the mandatory replay may be marked `checked_separately`.
    """
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    problems, checked = [], 0
    for name, expected in record.provenance.artifact_checksums.items():
        if isinstance(name, str) and name.startswith(artifacts.EVIDENCE + "/") and name.rsplit("/", 1)[1] != expected:
            problems.append(f"{name}: content address differs from the declared checksum {expected!r}")
            continue
        if name in checked_separately:
            # Fold names are relative to the selected prediction store. The replay verifies
            # both checksums against the bytes it scores, including compact indexed folds.
            # Probing the checkout here adds two unrelated lookups per fold.
            continue
        try:
            root = paths.REPO_ROOT
            if isinstance(name, str) and name.startswith(artifacts.BUNDLE_ARTIFACTS + "/") and bundle is not None:
                root = Path(bundle)
            elif isinstance(name, str) and name.startswith(paths.OUTPUT_DIR_NAME + "/"):
                # The signed records on DATA belong to the campaign, also when the job runs
                # from a separately frozen worktree. Bulk output may live on PROJECT.
                root = paths.outputs_dir().parent
            path = artifacts.relative_member(root, name)
            if not path.is_file() and paths.on_cluster() and (durable := paths.durable_project_override()):
                path = artifacts.relative_member(paths._under(durable), name)
            if (not path.is_file() and evidence is not None and isinstance(expected, str)
                    and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected)):
                path = artifacts.relative_member(evidence, expected)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if not path.is_file():
            if required:
                problems.append(f"{name}: referenced evidence is unavailable")
            continue
        if path not in cache:
            cache[path] = artifacts.sha256_file(path)
        checked += 1
        if cache[path] != expected:
            problems.append(f"{name}: checksum differs from the record")
    return problems, checked


def provenance_problems(record) -> list[str]:
    """Every record names its 40-hex source commit; a native one also a clean working tree.

    Records converted from historical exports (`origin: historical_conversion`) may lack the
    working-tree state, because the exporting job did not record it. Metric ranges are part
    of schema validation (`decisionlift.results.metrics.METRIC_RANGES`).
    """
    import re

    provenance = record.provenance
    problems = []
    if not re.fullmatch(r"[0-9a-f]{40}", str(provenance.commit)) or provenance.commit == "0" * 40:
        problems.append(f"provenance commit {provenance.commit!r} is not a 40-hex source revision")
    if provenance.origin == "historical_conversion" and provenance.dirty is True:
        problems.append("A known dirty source cannot be treated as missing historical provenance")
    if provenance.origin != "historical_conversion" and provenance.dirty is not False:
        problems.append("a native record needs provenance.dirty = false (a clean source checkout)")
    return problems


def verify_submission(record, suite, predictions: Path, *, labels=None) -> list[str]:
    """Independently check new public scores, including export-based evaluations."""
    import re

    from decisionlift.results import scoring, summaries

    if not any(c.status == "ok" for c in record.configurations):
        return []
    evaluation = registry.evaluation(record.evaluation)
    if record.evaluation == "B5" and record.evaluation_version != evaluation.version():
        return ["New B5 submissions must use the current evaluation version"]
    reviewed = summaries._independently_reviewed(record, suite.attestations)
    partition = getattr(evaluation, "test_folds", None)
    if not callable(partition):
        export = getattr(evaluation, "score_export", None)
        if reviewed:
            return []
        if not callable(export):
            return ["A new measured result needs an independent review"]
        return [] if any(other == record for other in export(suite)) else ["Score differs from the scientific export"]
    if record.provenance.origin == "historical_conversion":
        return ["New predictive results cannot use historical conversion provenance"]
    commit = record.provenance.commit
    if not re.fullmatch(r"[a-f0-9]{40}", commit) or commit == "0" * 40 or record.provenance.dirty is not False:
        return ["New predictive results require a clean, identified source checkout"]
    if not scoring.has_predictions(record) or any(
        not c.per_fold for c in record.configurations if c.status == "ok"
    ):
        return ["Every measured predictive configuration needs fold evidence"]
    if reviewed:
        return []
    return scoring.recompute(record, predictions, labels=labels or scoring.dataset_labels, test_folds=partition)


def verify_records(root: Path, suite, component: str | None, artifacts_root: Path | None,
                   labels=None, *, records_only: bool = False) -> tuple[int, int, list[str]]:
    """`(records, failures, messages)` for every record under ROOT (or one suite)."""
    from decisionlift.results import SchemaError, ScoreRecord, artifacts, scoring, store

    root = Path(root).resolve()
    labels = labels or scoring.dataset_labels
    evaluations = registry.evaluations()
    names = (*suite.gates, *suite.evaluations) if suite else evaluations.keys()
    owners = {}
    if component:
        for name in names:
            hook = getattr(evaluations.get(name), "record_owners", None)
            owners[name] = hook(component) if hook else (component,)
    folders = [suite.name] if suite else ([p.name for p in sorted(root.iterdir()) if p.is_dir()] if root.is_dir() else [])
    files = [p for name in folders for p in store.record_files(name, root)
             if not component or p.parent.name in owners.get(p.parent.parent.name, (component,))]
    present_evaluations = {path.parent.parent.name for path in files}
    versions = {n: evaluations[n].version() for n in names if n in evaluations and n in present_evaluations}
    revisions = registry.component_revisions()
    catalogue = registry.datasets()
    datasets = {n: d.meta.revision for n, d in catalogue.items()}
    archived_b5 = None
    references, export_count = {}, 0
    failures, messages, cache, checked, recomputed = 0, [], {}, 0, 0
    invalid = set()
    missing_predictions = {}
    if not records_only:
        # Keep a dataset's components together so that labels and test partitions stay in cache.
        files.sort(key=lambda p: (p.parent.parent.name, p.stem))
    for path in files:
        problems = []
        try:
            record = ScoreRecord.read(path)
            if record.path(root).relative_to(root).as_posix() != path.relative_to(root).as_posix():
                raise SchemaError(f"stored at {path}, expected {record.path(root)}")
        except (OSError, SchemaError, ValueError, KeyError, TypeError) as exc:
            invalid.add(path)
            failures += 1
            messages.append(f"FAIL {path}: {exc}")
            continue
        if suite is not None:
            if record.evaluation not in (*suite.gates, *suite.evaluations):
                problems.append(f"evaluation {record.evaluation} is not part of {suite.name}")
            if record.dataset.name != store.ALL_DATASETS and record.dataset.name not in suite.datasets:
                problems.append(f"dataset {record.dataset.name} is not part of {suite.name}")
            scoped = evaluations.get(record.evaluation)
            if (record.dataset.name == store.ALL_DATASETS and scoped is not None and scoped.group != "gates"
                    and not getattr(scoped, "suite_record", False)):
                problems.append(f"{record.evaluation} declares no suite-wide ({store.ALL_DATASETS}) record")
            historical = (record.evaluation == "B5" and record.evaluation_version == 1
                          and versions.get("B5") in (2, 3))
            if historical and archived_b5 is None:
                try:
                    archived_b5 = _b5_archive(root, suite.name)
                except OSError as exc:
                    archived_b5 = False
                    problems.append(f"cannot verify the archived B5 inventory: {exc}")
            if versions.get(record.evaluation) != record.evaluation_version and not (historical and archived_b5):
                problems.append(f"evaluation version {record.evaluation_version} != registered "
                                f"{versions.get(record.evaluation)} (supersede the stale record)")
            if record.dataset.name in datasets and datasets[record.dataset.name] != record.dataset.revision:
                problems.append(f"dataset revision differs from the registered {datasets[record.dataset.name]!r}")
            if record.component.name not in revisions:
                problems.append(f"unregistered component {record.component.name!r}; install its plug-in to verify the suite")
            else:
                if registry.component_kind(record.component.name) != record.component.kind:
                    problems.append("component kind differs from its registered plug-in")
                if revisions[record.component.name] is None:
                    problems.append("component revision is a study-pinned recipe: verify from the study checkout")
                elif revisions[record.component.name] != record.component.revision:
                    problems.append(f"component revision differs from the registered {revisions[record.component.name]!r}")
            if any(c.status == "ok" for c in record.configurations) and not record.provenance.artifact_checksums:
                problems.append("a measured result requires checksummed evidence")
        problems += provenance_problems(record)
        if record.evaluation == "B5":
            try:
                dataset = catalogue.get(record.dataset.name)
                scoring.check_b5_record(record, dataset.meta.task_type if dataset else None)
            except (TypeError, ValueError) as exc:
                problems.append(str(exc))
        if records_only:
            if problems:
                invalid.add(path)
                failures += 1
                messages.extend(f"FAIL {path}: {p}" for p in problems)
            continue
        found, count = checksum_problems(
            record, cache, required=suite is not None,
            checked_separately={f["artifact"] for c in record.configurations if c.status == "ok"
                                for f in c.per_fold if isinstance(f, dict) and "artifact" in f},
            evidence=artifacts.evidence_dir(record.suite, root), bundle=store.suite_root(record.suite, root))
        problems += found
        checked += count
        spec = registry.evaluation(record.evaluation) if record.evaluation in evaluations else None
        export = getattr(spec, "score_export", None)
        if suite is not None and export is not None and not problems:
            if record.evaluation not in references:
                try:
                    generated = export(suite)
                    expected = {(r.component.name, r.dataset.name): r for r in generated}
                    if len(expected) != len(generated):
                        raise ValueError("the scorer returned a duplicate component and dataset")
                    references[record.evaluation] = expected
                except (OSError, ValueError, KeyError, RuntimeError, SystemExit) as exc:
                    references[record.evaluation] = f"cannot score the qualified export: {exc}"
            expected = references[record.evaluation]
            if isinstance(expected, str):
                problems.append(expected)
            elif expected.get((record.component.name, record.dataset.name)) != record:
                problems.append("record contents differ from the qualified scientific export")
            else:
                export_count += 1
        partition = getattr(spec, "test_folds", None)
        unavailable = False
        if scoring.has_predictions(record) or (suite is not None and partition and any(c.status == "ok" for c in record.configurations)):
            where = artifacts_root or store.installed_predictions(record.suite, root, record.evaluation)
            if where is None:
                try:
                    where = fold_predictions_dir(record.evaluation)
                except (KeyError, ValueError, FileNotFoundError):
                    problems.append("No prediction directory for this evaluation. Supply --artifacts.")
            if where is not None:
                folder = Path(where) / record.evaluation
                if not folder.is_dir():
                    # A portable release can omit the entire private fold tree. Fail every affected
                    # record, without loading raw labels or repeating a missing file for every arm.
                    unavailable = True
                    missing_predictions[folder] = missing_predictions.get(folder, 0) + 1
                else:
                    found = scoring.recompute(record, where, labels=labels, test_folds=partition)
                    problems += found
                    if not found:
                        recomputed += 1
        if problems or unavailable:
            invalid.add(path)
            failures += 1
            messages += [f"FAIL {path}: {p}" for p in problems]
    for folder, count in missing_predictions.items():
        messages.append(f"FAIL {folder}: missing prediction directory ({count} affected). "
                        "Supply --artifacts DIR or use --records-only to check the release without replay.")
    if suite is not None:
        base = store.suite_root(suite.name, root)
        present = {p.relative_to(base).as_posix() for p in files}
        expected_paths = {r.path(root).relative_to(base).as_posix()
                          for records in references.values() if isinstance(records, dict) for r in records.values()
                          if not component or r.component.name in owners.get(r.evaluation, (component,))}
        # A collected release can also reveal loss of an entire evaluation or component: a
        # scorer cannot be discovered by iterating missing records.
        folder = store.summaries_dir(suite.name, root)
        if (folder / "sources.json").exists() or (folder / artifacts.MANIFEST).exists():
            try:
                manifest = json.loads((folder / artifacts.MANIFEST).read_text(encoding="utf-8"))
                source_bytes = (folder / "sources.json").read_bytes()
                if (manifest["schema"] != artifacts.MANIFEST_SCHEMA or
                        artifacts.sha256_bytes(source_bytes) != manifest["files"]["sources.json"]["sha256"]):
                    raise ValueError("the summary source inventory differs from its manifest")
                sources = json.loads(source_bytes)
                inventory = sources["record_sha256"]
                if sources["suite"] != suite.name or sources["records"] != len(inventory):
                    raise ValueError("the summary source inventory has an inconsistent suite or record count")
                for name, checksum in inventory.items():
                    path = artifacts.relative_member(base, name)
                    if component and path.parent.name not in owners.get(path.parent.parent.name, (component,)):
                        continue
                    expected_paths.add(name)
                    if name in present and store.record_sha256(path) != checksum:
                        if base / name not in invalid:
                            failures += 1
                        invalid.add(base / name)
                        messages.append(f"FAIL {path}: score record differs from the collected release")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failures += 1
                messages.append(f"FAIL {folder}: cannot verify the released score inventory: {exc}")
        missing = sorted(expected_paths - present)
        failures += len(missing)
        messages.extend(f"FAIL {base / name}: missing published score record" for name in missing)
    valid = len(set(files) - invalid)
    if records_only:
        messages.append(f"{valid} schema-valid records, {failures} verification failures under {root}; "
                        "checked registered suite identities and available release inventories; source replay omitted")
        return len(files), failures, messages
    messages.append(f"{valid} valid, {failures} verification failures under {root}"
                    + (f" (suite {suite.name})" if suite else "")
                    + f"; {checked} referenced artifact checksums checked; "
                      f"{export_count} records reproduced from scientific exports; "
                      f"{recomputed} records recomputed from prediction artifacts")
    return len(files), failures, messages
