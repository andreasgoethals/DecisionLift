"""Scores from out-of-fold prediction artifacts: labels are joined here, never stored with them.

`score_artifacts` turns every prediction artifact of one evaluation into score records (one
per component and dataset; one configuration per arm, variant and predictor; one `per_fold`
entry per fold naming its artifact, checksum, rows and score). `recompute` re-derives every
stored fold score and mean from the artifacts and reports each mismatch; `verify` uses it.

Headline metrics (`HEADLINE_METRICS`): ROC-AUC for binary tasks (probability of the last class
in the recorded class order, the positive class), macro one-vs-rest ROC-AUC for multiclass
tasks and R² for regression.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core import b5
from decisionlift.results import artifacts, prediction_index
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
    hardware_names,
)

HEADLINE_METRICS = {"binary_classification": "roc_auc", "multiclass_classification": "roc_auc_ovr_macro",
                    "regression": "r2"}
#: Absolute tolerance of a recomputed score; recomputation is deterministic, so any larger
#: difference means the artifact or the record changed.
TOLERANCE = 1e-12


def metric_name(task_type: str) -> str:
    try:
        return HEADLINE_METRICS[task_type]
    except KeyError:
        raise ValueError(f"Unknown task type {task_type!r}") from None


def score(frame: pd.DataFrame, labels: pd.Series, metadata: dict) -> float:
    """The headline metric of one fold: predictions joined to labels by row id."""
    from sklearn.metrics import r2_score, roc_auc_score

    artifacts.validate_frame(frame, metadata["task_type"], metadata["class_order"])
    if not labels.index.is_unique:
        raise ValueError("Labels must be unique by source row id")
    missing = ~frame.row_id.isin(labels.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} prediction rows have no label")
    y = labels.loc[frame.row_id].to_numpy()
    task = metadata["task_type"]
    if task == "regression":
        target = y.astype(float)
        if len(target) < 2 or not np.isfinite(target).all() or np.ptp(target) == 0:
            raise ValueError("R² requires at least two finite observations and a nonconstant test target")
        return float(r2_score(target, frame["prediction"].to_numpy(float), force_finite=False))
    columns = [c for c in frame.columns if c.startswith("p_c")]
    probabilities = frame[columns].to_numpy(float)
    classes = list(metadata["class_order"])
    if len(classes) != len(columns):
        raise ValueError("Probability columns differ from the recorded class order")
    if not np.isin(y, classes).all():
        raise ValueError("Held-out labels differ from the artifact's class vocabulary")
    if task == "binary_classification":
        positive = metadata["positive_class"]
        if positive not in classes:
            raise ValueError("Unknown positive class")
        return float(roc_auc_score(y == positive, probabilities[:, classes.index(positive)]))
    # Integer indices preserve the released class identity even for nonsorted vocabularies.
    positions = {value: i for i, value in enumerate(classes)}
    encoded = np.array([positions[value] for value in y])
    return float(roc_auc_score(encoded, probabilities, multi_class="ovr", average="macro",
                               labels=np.arange(len(classes))))


@lru_cache(maxsize=32)
def dataset_labels(name: str) -> pd.Series:
    """Targets of a registered dataset indexed by source row id (`csv:<position>`)."""
    from decisionlift.core import registry

    loaded = registry.dataset(name).load(allow_download=False)
    target = loaded.frame[loaded.metadata.target].reset_index(drop=True)
    target.index = [f"csv:{i}" for i in range(len(target))]
    target.attrs.update(task_type=loaded.metadata.task_type, class_order=list(loaded.metadata.classes))
    return target


def _group(root: Path, evaluation: str, selection=None, datasets=None) -> dict:
    groups = defaultdict(list)
    directories = ([root / evaluation] if selection is None else
                   [artifacts.prediction_cell(root, evaluation, component, dataset)
                    for component, dataset in sorted(set(selection))])
    files = (path for directory in directories for path in artifacts.prediction_files(directory))
    for path in files:
        parts = path.relative_to(root).parts
        if len(parts) != 6:
            raise ValueError(f"Unexpected prediction layout: {path}")
        if datasets is None or parts[2] in datasets:
            groups[parts[1:3]].append(path)
    return groups


def _check_fold(root, path, frame, meta, evaluation, component, dataset, expected=None):
    if (meta["evaluation"], meta["component"], meta["dataset"]) != (evaluation, component, dataset):
        raise ValueError(f"{path}: artifact identity differs from its record")
    keys = {k: meta[k] for k in ("evaluation", "component", "dataset", "arm", "predictor", "variant", "fold")}
    location = artifacts.prediction_path(root, **keys)
    if meta["schema"] == artifacts.LEGACY_PREDICTION_SCHEMA:
        location = location.parents[2] / artifacts.arm_folder(meta["arm"], meta["variant"], legacy=True) / location.parent.name / location.name
    if location.resolve() != path.resolve():
        raise ValueError(f"{path}: artifact identity differs from its location")
    if expected is not None:
        test = expected.get(meta["fold"])
        if test is None or set(frame.row_id) != test:
            raise ValueError(f"{path}: rows differ from the prespecified outer test fold")


def _b5_version(arm, predictor, variant, task_type, version):
    """Expected producer for a B5 score, including fits reused from earlier editions."""
    parts = re.fullmatch(b5.VARIANT, variant or "")
    views = {"non_text": "", "non_text_plus_both": "", "non_text_plus_frozen_e5": "per_column/32+",
             "non_text_plus_supervised_probe": "probe_per_column+"}
    if not parts or (parts["view"] or "") != views.get(arm):
        raise ValueError(f"Unknown B5 prediction variant for {arm}: {variant!r}")
    size = int(parts["size"])
    # The published grids remain verifiable without a study checkout.
    draws = {32: 10, 64: 10, 128: 5, 256: 5, 512: 5, 1024: 3, 2048: 3, 4096: 1, 8192: 1, 16384: 1}
    if int(parts["draw"]) >= draws.get(size, 0) or (version == 1 and size < 128):
        raise ValueError(f"Unknown B5 v{version} budget or draw: {variant!r}")
    producer = b5.fit_version(predictor, task_type, size, version=version)
    ridge = producer > 1 and predictor == "linear" and task_type == "regression"
    if parts["ridge"] != (f"+ridge_v{producer}" if ridge else None):
        raise ValueError(f"B5 v{version} prediction has the wrong regression estimator: {variant!r}")
    return producer


def _check_revisions(meta, component_revision, dataset_revision, evaluation_version):
    if meta["evaluation"] == "B5":
        evaluation_version = _b5_version(meta["arm"], meta["predictor"], meta["variant"],
                                         meta["task_type"], evaluation_version)
        if type(meta.get("evaluation_version")) is not int:
            raise ValueError("Invalid B5 evaluation_version in the prediction artifact")
    for key, expected in (("component_revision", component_revision), ("dataset_revision", dataset_revision),
                          ("evaluation_version", evaluation_version)):
        if expected in (None, "") or meta.get(key) != expected:
            raise ValueError(f"{key} in the prediction artifact differs from the release")


def check_b5_record(record, task_type=None):
    """Verify revised producer assignments even in a portable release without predictions."""
    if record.evaluation != "B5" or record.evaluation_version == 1:
        return
    version = record.provenance.versions.get("B5")
    if type(version) is not int or version not in (2, 3) or version != record.evaluation_version:
        raise ValueError("B5 score provenance differs from the evaluation version")
    for config in record.configurations:
        if config.status != "ok":
            continue
        # Portable bundles can lack a local dataset plug-in. Only R² is a regression score.
        task = task_type or ("regression" if "r2" in config.metrics else "classification")
        expected = _b5_version(*config.key, task, version)
        if not config.per_fold or any(not isinstance(fold, dict) or type(fold.get("fit_version")) is not int
                                      or fold["fit_version"] != expected for fold in config.per_fold):
            raise ValueError(f"B5 fit_version differs from the expected producer v{expected} for {config.key}")


#: Per-fold artifact fields that must agree across the folds of one scored configuration.
COMPARISON_FIELDS = ("split_id", "predictor_checkpoint")


def comparison_identity(meta: dict) -> dict:
    """The split and predictor-checkpoint identity a fold artifact records (absent: omitted)."""
    return {key: meta[key] for key in COMPARISON_FIELDS if meta.get(key) is not None}


def _check_producer(meta):
    if (meta.get("execution") or {}).get("producer_dirty") is True:
        raise ValueError("the prediction was produced from uncommitted source (producer_dirty)")


def _single_identity(folds):
    """One comparison identity for every fold of a configuration (a partial rerun is refused)."""
    found = {tuple((k, f.get(k)) for k in COMPARISON_FIELDS) for f in folds}
    if len(found) != 1:
        raise ValueError("The folds of one configuration mix split or predictor-checkpoint identities")


def _complete(folds, ids, labels, expected):
    numbers = [f["fold"] for f in folds]
    if expected is None:
        raise ValueError("Prediction scoring needs the evaluation's independently defined outer test folds")
    required = set(expected)
    if len(numbers) != len(required) or set(numbers) != required:
        raise ValueError("A published configuration needs every prescribed outer fold exactly once")
    if len(ids) != len(set(ids)) or set(ids) != set(labels.index):
        raise ValueError("The outer folds must cover every dataset row exactly once")


@prediction_index.session()
def score_artifacts(root: Path, *, suite: str, evaluation: str, evaluation_version: int, revisions: dict,
                    dataset_revisions: dict, labels=dataset_labels, commit: str = "unknown",
                    created: str = "", test_folds=None, selection=None, dirty: bool | None = None, datasets=None) -> list[ScoreRecord]:
    """Score records of every prediction artifact below `root` for one evaluation.

    `revisions` maps component name -> revision and `dataset_revisions` dataset -> revision
    (the registry's pinned identities). Paths in `per_fold` are relative to `root`.
    """
    root = Path(root)
    records = []
    if evaluation == "B5" and (type(evaluation_version) is not int or evaluation_version not in (1, 2, 3)):
        raise ValueError(f"Unknown B5 version: {evaluation_version}")
    revised = evaluation == "B5" and evaluation_version in (2, 3)
    for (component, dataset), items in sorted(_group(root, evaluation, selection, datasets).items()):
        y = labels(dataset)
        expected = test_folds(dataset) if test_folds else None
        configurations: dict = defaultdict(list)
        ids = defaultdict(list)
        kinds, checksums = set(), {}
        executions = {}
        replacements = set()
        for path in items:
            frame, metadata, checksum = artifacts.read_predictions_with_checksum(path)
            _check_fold(root, path, frame, metadata, evaluation, component, dataset, expected)
            producer = metadata.get("evaluation_version")
            archived = (revised and producer in (1, 2) and producer < evaluation_version
                        and metadata["predictor"] == "linear" and metadata["task_type"] == "regression")
            later = evaluation == "B5" and producer in (2, 3) and producer > evaluation_version
            _check_revisions(metadata, revisions.get(component), dataset_revisions.get(dataset),
                             producer if archived or later else evaluation_version)
            try:
                _check_producer(metadata)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from None
            if metadata["task_type"] != y.attrs.get("task_type", metadata["task_type"]):
                raise ValueError(f"{path}: task type differs from the dataset")
            if list(metadata["class_order"]) != y.attrs.get("class_order", list(metadata["class_order"])):
                raise ValueError(f"{path}: class order differs from the dataset")
            if later:
                # Later fits in the same pack never enter an earlier edition's replay.
                continue
            if archived:
                # Only a complete replacement may enter this edition, its costs or its checksums.
                base = metadata["variant"].removesuffix(f"+ridge_v{producer}")
                replacements.add((metadata["arm"], metadata["predictor"], f"{base}+ridge_v{evaluation_version}"))
                continue
            kinds.add(metadata["component_kind"])
            relative = path.relative_to(root).as_posix()
            checksums[relative] = checksum
            executions[metadata.get("fold_recipe_id") or relative] = metadata.get("execution") or {}
            value = score(frame, y, metadata)
            if not np.isfinite(value):
                raise ValueError(f"{path}: undefined held-out score")
            key = metadata["arm"], metadata["predictor"], metadata.get("variant")
            ids[key].extend(frame.row_id)
            configurations[key].append(
                {"fold": metadata["fold"], "artifact": relative, "sha256": checksum, "rows": int(len(frame)),
                 "score": value, "metric": metric_name(metadata["task_type"]),
                 **({"fit_version": metadata["evaluation_version"]} if revised else {}),
                 **comparison_identity(metadata)})
        if missing := replacements - configurations.keys():
            raise ValueError(f"{component}/{dataset}: missing B5 ridge replacement for {min(missing)}")
        if evaluation == "B5" and not configurations:
            continue
        if len(kinds) != 1:
            raise ValueError(f"{component} has artifacts of several component kinds: {sorted(kinds)}")
        built = []
        for (arm, predictor, variant), folds in sorted(configurations.items(), key=lambda i: tuple(map(str, i[0]))):
            _complete(folds, ids[(arm, predictor, variant)], y, expected)
            try:
                _single_identity(folds)
            except ValueError as exc:
                raise ValueError(f"{component}/{dataset}/{arm}/{predictor}/{variant}: {exc}") from None
            folds.sort(key=lambda f: f["fold"])
            metric = folds[0]["metric"]
            built.append(Configuration(arm=arm, predictor=predictor, feature_set=variant, status="ok",
                                       metrics={metric: float(np.mean([f["score"] for f in folds])),
                                                "folds": len(folds)},
                                       per_fold=folds))
        measured = list(executions.values())
        # Totals over the folds, recorded only when every fold's execution reported the value
        # (GPU time and tokens appear when the producing cell measured them).
        times = {key: sum(m[key] for m in measured) if measured and all(m.get(key) is not None for m in measured)
                 else None for key in ("wall_seconds", "cpu_seconds", "gpu_seconds", "tokens", "requests")}
        times.update({key: int(times[key]) for key in ("tokens", "requests") if times[key] is not None})
        devices = sorted({m["hardware"] for m in measured if m.get("hardware")})
        sources = sorted({m["producer_commit"] for m in measured if m.get("producer_commit")})
        jobs = sorted({str(m["job_id"]) for m in measured if m.get("job_id")})
        record_versions = {evaluation: evaluation_version}
        if sources:
            record_versions["prediction_source_commits"] = sources
        records.append(ScoreRecord(
            evaluation=evaluation, evaluation_version=evaluation_version, suite=suite,
            component=Component(kind=kinds.pop(), name=component, revision=str(revisions.get(component, "unknown"))),
            dataset=DatasetRef(name=dataset, revision=str(dataset_revisions.get(dataset, "unknown"))),
            configurations=tuple(built), cost=Cost(hardware=hardware_names(*devices), **times),
            provenance=Provenance(commit=commit, versions=record_versions, created=created, dirty=dirty,
                                  job_ids=jobs, artifact_checksums=checksums)))
    return records


def has_predictions(record: ScoreRecord) -> bool:
    return any(isinstance(f, dict) and "artifact" in f for c in record.configurations for f in c.per_fold)


@prediction_index.session()
def recompute(record: ScoreRecord, root: Path, *, labels=dataset_labels, test_folds=None) -> list[str]:
    """Independently verify lineage, test-row membership and the recomputed fold and mean scores."""
    problems = []
    try:
        y = labels(record.dataset.name)
        expected = test_folds(record.dataset.name) if test_folds else None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return [f"{record.component.name}/{record.dataset.name}: cannot load labels or test folds: {exc}"]
    try:
        check_b5_record(record, y.attrs.get("task_type"))
    except (TypeError, ValueError) as exc:
        return [f"{record.component.name}/{record.dataset.name}: {exc}"]
    for configuration in record.configurations:
        if configuration.status != "ok":
            continue
        prefix = f"{record.component.name}/{record.dataset.name}/{configuration.key}"
        try:
            values, ids, measures = [], [], set()
            for fold in configuration.per_fold:
                name = fold["artifact"]
                path = artifacts.relative_member(root, name)
                frame, meta, _ = artifacts.read_predictions_with_checksum(
                    path, expected_checksums=(fold["sha256"], record.provenance.artifact_checksums.get(name))
                )
                _check_fold(root, path, frame, meta, record.evaluation, record.component.name,
                            record.dataset.name, expected)
                _check_revisions(meta, record.component.revision, record.dataset.revision, record.evaluation_version)
                if (meta["arm"], meta["predictor"], meta["variant"]) != configuration.key:
                    raise ValueError("artifact describes another configuration")
                _check_producer(meta)
                if any(fold.get(k) != meta.get(k) for k in COMPARISON_FIELDS):
                    raise ValueError("artifact split or predictor checkpoint differs from the record")
                if meta["component_kind"] != record.component.kind or meta["fold"] != fold["fold"] or len(frame) != fold["rows"]:
                    raise ValueError("artifact kind, fold or row count differs")
                if meta["task_type"] != y.attrs.get("task_type", meta["task_type"]) or list(meta["class_order"]) != y.attrs.get("class_order", list(meta["class_order"])):
                    raise ValueError("artifact task or class order differs from the dataset")
                metric = metric_name(meta["task_type"])
                value = score(frame, y, meta)
                if metric != fold["metric"] or not np.isclose(value, fold["score"], rtol=0, atol=TOLERANCE):
                    raise ValueError(f"fold {meta['fold']} score differs")
                values.append(value)
                ids.extend(frame.row_id)
                measures.add(metric)
            _complete(configuration.per_fold, ids, y, expected)
            _single_identity(configuration.per_fold)
            if len(measures) != 1 or configuration.metrics.get("folds") != len(values):
                raise ValueError("inconsistent metric or number of folds")
            metric = measures.pop()
            if set(configuration.metrics) != {metric, "folds"} or configuration.ci:
                raise ValueError("Additional metrics and intervals require an independent scorer")
            if not np.isclose(np.mean(values), configuration.metrics[metric], rtol=0, atol=TOLERANCE):
                raise ValueError("mean score differs")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            problems.append(f"{prefix}: {exc}")
    return problems
