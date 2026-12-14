"""Opt-in predictor contracts: real predictor fits on bounded synthetic task fixtures.

These establish adapter/task compatibility, not full-dataset resource feasibility.
Run each model in its separately prepared environment and allocated compute job.
Any registered predictor (built in or plug-in) can run them; `scores` converts a finished
report into `decisionlift.score/1` records. The study's B0 gate consumes the reports.
"""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from decisionlift.core import platform as _platform
from decisionlift.core import registry
from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json, digest, text_value, write_json
from decisionlift.evaluations.common.design import cohort_name, pca_grid
from decisionlift.evaluations.common.features import (
    add_embeddings,
    add_text_presence,
    original_features,
)
from decisionlift.evaluations.common.predictors import (
    estimator_factory,
    predictor_runtime_settings,
    predictor_settings_identity,
)
from decisionlift.evaluations.common.protocol import evaluate_cv, shared_splits
from decisionlift.features.pca.embedding_control import EmbeddingControl

FIXTURE_CLASSES = {"binary": 2, "multiclass": 3, "wide_multiclass": 30, "regression": 0}
CONTRACT_VERSION = 8
PASSED = "predictor_contracts_passed_requires_full_fold_profile"


def profile_storage_phase(report):
    """The evaluation store of a contract or profile report (historical receipts used general/0)."""
    phase = report.get("storage_phase", "0")
    if phase not in {"0", "B0"}:
        raise ValueError("Predictor qualification references a non-qualification store")
    return phase


def _identities(model):
    """Roster-independent identities of this contract (absent for uncatalogued plug-ins)."""
    from decisionlift.evaluations.common.acceptance import (
        evaluation_identity,
        predictor_identity,
        protocol_identity,
    )

    try:
        own = predictor_identity(model)
    except ValueError:
        own = None
    return {"evaluation_identity": evaluation_identity(), "protocol_identity": protocol_identity(),
            "predictor_identity": own}


def outer_scores(records, task_type):
    """Headline score of each saved outer-test fold (read back from its durable record)."""
    from decisionlift.results.scoring import metric_name

    metric = metric_name(task_type)
    scores = []
    for record in records:
        body = json.loads(record.read_text())
        meta = body["metadata"]
        if meta.get("prediction_role") != "outer_test":
            continue
        scored = body.get("scores") or {}
        value = scored.get("metrics", {}).get(metric)
        # `save_evaluation` records the held-out count as `scores.n_observations`.
        scores.append({"fold": meta["outer_fold"], "record": str(record), "rows": scored.get("n_observations"),
                       "metric": metric, "score": value})
    return sorted(scores, key=lambda s: s["fold"])


def embedding_fixture_recipes(cohort=None):
    from decisionlift.evaluations.common.components import embedders, representation_width

    encoders = embedders() if cohort_name(cohort) == "registered" else load_yaml("B2")["encoders"]
    dataset_ids = registry.datasets(selected=True)
    dimensions = sorted({representation_width(encoder, dataset_id)
                         for encoder in encoders for dataset_id in dataset_ids})
    return [
        (f"embedding_{width}_{scope}_pca_{count}", width, scope, count)
        for width in dimensions
        for scope, count in pca_grid()
    ]


def fixture_vocabulary(model):
    from decisionlift.core.class_support import class_limit

    sizes = dict(FIXTURE_CLASSES)
    if model is not None and (limit := class_limit(model)) is not None:
        sizes["wide_multiclass"] = min(limit, sizes["wide_multiclass"])
    return sizes


def rejected_class_counts(model):
    from decisionlift.core.class_support import class_limit

    limit = class_limit(model)
    return sorted({n for n in (limit + 1, 30) if n > limit}) if limit is not None else []


def required_fixture_cases(model, cohort=None):
    """The fixture cases a passed contract holds; embedding widths follow the cohort's
    embedders (`embedding_fixture_recipes`; default `DECISIONLIFT_DECISION_COHORT`)."""
    native = registry.predictor(model).family == "text"
    cases = (
        ("original_text",)
        if native
        else (
            "non_text",
            "decision_per_column",
            "decision_joint",
            "decision_both",
            *(case for case, *_ in embedding_fixture_recipes(cohort)),
        )
    )
    return {
        (task, classes, case)
        for task, classes in (
            ("binary_classification", 2),
            ("multiclass_classification", 3),
            ("multiclass_classification", fixture_vocabulary(model)["wide_multiclass"]),
            ("regression", 0),
        )
        for case in (cases + (("decision_per_column_probabilities",)
                              if task == "regression" and not native else ()))
    }


def fixtures(model=None):
    for kind, classes in fixture_vocabulary(model).items():
        # Binary inner training must have more than 64 rows after missing blocks.
        # TabSTAR reserves 10% of each outer training fold for stratified validation.
        # Give its 30-class case a separate split identity and enough rows for every class.
        wide_tabstar = model == "tabstar" and classes == 30
        count = 15 * classes if wide_tabstar else max(180, 6 * classes)
        fixture_id = f"{kind}_tabstar" if wide_tabstar else kind
        if classes != FIXTURE_CLASSES[kind]:
            fixture_id = f"{kind}_{classes}"
        values = np.arange(count)
        frame = pd.DataFrame(
            {
                "number": values.astype(float),
                "category": ["a" if i % 2 else "b" for i in values],
                "text": [f"Description of observation {i}." for i in values],
                "notes": [f"Notes on observation {i}." for i in values],
                "target": values % classes if classes else values * 0.1,
            }
        )
        frame.loc[::11, "number"] = np.nan
        frame.loc[::13, "category"] = None
        frame.loc[::17, "text"] = None
        frame.loc[::19, "notes"] = None
        frame.loc[1, "text"] = "   "
        frame.loc[2, "notes"] = "Récit 新 – observation " * 30
        frame.loc[3, "category"] = "appears in one row"
        official = {"target": "target", "task_type": "cls" if classes else "reg"}
        meta = extract_metadata(
            frame,
            official,
            dataset_id=f"EXP0_PREDICTOR_{fixture_id}",
            dataset_name=kind,
            text_columns=["text", "notes"],
        )
        yield LoadedDataset(
            frame, meta, official,
            {"data_identity": digest({"fixture": fixture_id, "version": CONTRACT_VERSION})}, [],
        )


def feature_cases(dataset, model):
    """Real adapter tests with explicitly synthetic vectors; no encoder/API execution."""
    original = original_features(dataset)
    if registry.predictor(model).family == "text":
        yield "original_text", original, None
        return
    base = add_text_presence(original.drop(columns=list(dataset.metadata.text_columns)), dataset)
    base.attrs["feature_artifact_ids"] = []
    yield "non_text", base, None
    rng = np.random.default_rng(20260929)
    recipes = embedding_fixture_recipes()
    for width in sorted({width for _, width, _, _ in recipes}):
        groups = []
        for i, text in enumerate(dataset.metadata.text_columns):
            names = [f"frozen_e5__text_{i:03d}__{j:03d}" for j in range(width)]
            vectors = rng.normal(size=(len(base), width)).astype("float32")
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors[dataset.frame[text].map(text_value).isna().to_numpy()] = np.nan
            groups.append(pd.DataFrame(vectors, index=base.index, columns=names))
        encoded = pd.concat(groups, axis=1)
        encoded.attrs.update(feature_artifact_ids=[], embedding_groups=[list(g) for g in groups])
        combined = add_embeddings(base, encoded)
        for case, expected_width, scope, count in recipes:
            if expected_width == width:
                features = combined.copy(deep=False)
                features.attrs["pca_scope"] = scope
                yield case, features, count
    # Decision-only fixtures exercise the three actual Experiment 1 augmentations.
    blocks = {}
    text_missing = np.array([dataset.frame[c].map(text_value).isna().to_numpy()
                             for c in dataset.metadata.text_columns]).T
    task = dataset.metadata.task_type
    width = 9 if task == "regression" else len(dataset.metadata.classes) if task == "multiclass_classification" else 1
    for mode in ("per_column", "joint"):
        masks = text_missing.T if mode == "per_column" else [text_missing.all(axis=1)]
        columns = {}
        for group, missing in enumerate(masks):
            values = rng.uniform(size=(len(base), width))
            if width > 1:
                values /= values.sum(axis=1, keepdims=True)
            values[missing] = np.nan
            columns.update({f"synthetic_decision__{mode}__{group}_{i}": values[:, i]
                            for i in range(width)})
        blocks[mode] = pd.DataFrame(columns, index=base.index)
        result = base.join(blocks[mode])
        result.attrs.update(feature_artifact_ids=[])
        yield "decision_" + mode, result, None
    result = base.join(blocks["per_column"]).join(blocks["joint"])
    result.attrs.update(feature_artifact_ids=[])
    yield "decision_both", result, None
    if task == "regression":
        # Exercise the standalone nine-probability fixture as well as the three production modes.
        columns = {}
        for group, missing in enumerate(text_missing.T):
            values = rng.dirichlet(np.ones(9), size=len(base))
            values[missing] = np.nan
            columns.update({f"synthetic_probabilities__{group}__p_{i}": values[:, i]
                            for i in range(9)})
        result = base.join(pd.DataFrame(columns, index=base.index))
        result.attrs.update(feature_artifact_ids=[])
        yield "decision_per_column_probabilities", result, None


def case_factory(base_factory, features, components):
    if components is None:
        return base_factory
    return lambda: EmbeddingControl(
        base_factory(),
        features.attrs["embedding_groups"],
        components=components,
        scope=features.attrs.get("pca_scope", "per_column"),
    )


def interrupt_fixture(dataset, features, factory, args):
    """Complete fold 0, then interrupt fold 1 immediately after its first durable write."""
    from unittest.mock import patch

    from decisionlift.evaluations.common import protocol

    first = evaluate_cv(dataset, features, factory, fold_numbers=[0], **args)

    class FixtureInterruption(Exception):
        pass

    save_record = protocol.save_evaluation

    def interrupt_after_outer_record(**kwargs):
        raise FixtureInterruption(save_record(**kwargs))

    try:
        with patch.object(protocol, "save_evaluation", interrupt_after_outer_record):
            evaluate_cv(dataset, features, factory, fold_numbers=[1], **args)
    except FixtureInterruption as exc:
        return first, exc.args[0]
    raise RuntimeError("Unfinished fixture fold was unexpectedly reused")


def run(model, *, execute=False):
    cfg = load_yaml("0/debug")
    if not execute or not cfg["predictor_execution_enabled"]:
        raise RuntimeError("Enable bounded predictor tests explicitly before execution")
    if _platform.on_cluster() and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Predictor tests belong in a compute allocation")
    settings = predictor_runtime_settings(model, load_yaml("B1/models")["models"])
    settings["threads"] = min(
        settings["threads"], int(os.environ.get("SLURM_CPUS_PER_TASK", settings["threads"]))
    )
    if model == "tabstar":
        settings["output_phase"] = "B0"
    run_id = f"predictor_{model}_{uuid4().hex}"
    manifest = paths.phase_path("B0", "manifests") / f"{run_id}.json"
    report = {
        "model": model,
        "settings": settings,
        "status": "running",
        "fixtures": [],
        "full_dataset_profile": False,
        "embedding_vectors": "synthetic_interface_fixtures_not_real_E5_encoding",
        "contract_version": CONTRACT_VERSION,
        "storage_phase": "B0",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "cluster": os.environ.get("SLURM_CLUSTER_NAME"),
    }
    from decisionlift.core.platform import active_identity, current_identity
    from decisionlift.core.provenance import execution_runtime

    report["execution_container"] = active_identity() or {}
    report["runtime_identity"] = execution_runtime()
    report["settings_sha256"] = digest(settings)
    report["validation_identity"] = current_identity()
    report.update(_identities(model))
    write_json(manifest, report)
    try:
        from types import SimpleNamespace

        from decisionlift.evaluations.common.predictors import PredictorAdapter

        report["unsupported_class_counts"] = []
        for count in rejected_class_counts(model):
            meta = SimpleNamespace(classes=list(range(count)), task_type="multiclass_classification",
                                   target="target", text_columns=[])
            try:
                PredictorAdapter(model, meta, settings).fit(pd.DataFrame({"n": range(count)}),
                                                            pd.Series(range(count)))
            except ValueError as exc:
                from decisionlift.core.class_support import unsupported_classes

                if str(exc) != unsupported_classes(model, meta.task_type, count):
                    raise
            else:
                raise AssertionError(f"{model} accepted {count} classes above its declared limit")
            report["unsupported_class_counts"].append(count)
        for dataset, (case, features, components) in (
            (item, case) for item in fixtures(model) for case in feature_cases(item, model)
        ):
            base_factory = estimator_factory(
                model, dataset.metadata, settings, allow_model_runs=True
            )
            factory = case_factory(base_factory, features, components)
            sync = None
            if settings["device"].startswith("cuda"):
                import torch

                sync = torch.cuda.synchronize
            args = dict(
                specification=shared_splits(dataset),
                model_id=model,
                checkpoint_id=predictor_settings_identity(settings),
                feature_set=f"predictor_fixture__{case}",
                representation_recipe={
                    "contract_version": CONTRACT_VERSION,
                    "evaluation_identity": report["evaluation_identity"],
                    "runtime_identity": report["runtime_identity"],
                    "pca_components": components,
                    "synthetic_vectors": components is not None,
                },
                allow_model_runs=True,
                phase="B0",
                estimator_settings=settings,
                feature_artifact_ids=[],
                device=settings["device"],
                synchronize=sync,
            )
            # One distinct trial per runtime tests restarting with a completed fold and an
            # interrupted next fold. A rerun must not inherit a previously completed trial.
            partial_trial = dataset.metadata.task_type == "binary_classification" and case in {
                "original_text", "non_text"
            }
            if partial_trial:
                args["representation_recipe"]["partial_resume_trial"] = run_id
                first, incomplete = interrupt_fixture(dataset, features, factory, args)
            records = evaluate_cv(dataset, features, factory, **args)
            if partial_trial and (not first or records[:len(first)] != first or incomplete in records):
                raise RuntimeError("Interrupted fixture resume changed a completed fold or reused an incomplete record")

            def forbidden_factory():
                raise AssertionError("Completed predictor fold was fitted again")

            # An explicit check, not `assert`: `python -O` must not skip the resume contract.
            if not records or evaluate_cv(dataset, features, forbidden_factory, **args) != records:
                raise RuntimeError("Completed predictor folds were not reused exactly on resume")
            report["fixtures"].append(
                {
                    "dataset_id": dataset.metadata.dataset_id,
                    "data_identity": dataset.source["data_identity"],
                    "task_type": dataset.metadata.task_type,
                    "classes": len(dataset.metadata.classes),
                    "rows": len(features),
                    "feature_case": case,
                    "pca_components": components,
                    "pca_scope": features.attrs.get("pca_scope", "per_column")
                    if components
                    else None,
                    "records": [str(p) for p in records],
                    "resume_without_refitting": True,
                    "partial_fold_resume_verified": partial_trial,
                    **({"interrupted_record_id": incomplete.key} if partial_trial else {}),
                    "outer_scores": outer_scores(records, dataset.metadata.task_type),
                }
            )
            write_json(manifest, report)
        report["status"] = PASSED
    except BaseException as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        write_json(manifest, report)
    return report


def _published_fixtures(report):
    """Reconstruct the synthetic vocabulary used when the fixtures were fitted.

    The bridged v8 contracts at 46f99dc6 predate numeric sorting (b5d49d6).
    Their 30 integer labels were ordered 0, 1, 10, ..., 2, ... . The vocabulary
    enters both the split fingerprint and the probability column order. Never
    infer it from a payload being checked or change a real dataset's metadata.
    """
    legacy = (report.get("contract_version") == 8 and report.get("evaluation_identity")
              == "e6e3cfcfa0e45618730ed2117a5c50bcc3e018828c4fe322ec79894306a1cd09")
    for data in fixtures(report["model"]):
        if legacy:
            order = tuple(sorted(data.metadata.classes, key=canonical_json))
            data = replace(data, metadata=replace(data.metadata, classes=order))
        yield data


def verify_published_fixtures(report):
    """Verify immutable fold markers, predictions and held-out identities on durable PROJECT."""
    from decisionlift.evaluations.common.metrics import classification_metrics, regression_metrics
    from decisionlift.evaluations.common.predictions import (
        RecordRef,
        completed,
        database,
        read_predictions,
        readonly,
    )
    if _platform.on_cluster() and paths.staging_override() != paths.durable_project_override():
        raise ValueError("Verify published B0 fixtures outside scratch on durable PROJECT")
    datasets = {(d.metadata.task_type, len(d.metadata.classes)): d for d in _published_fixtures(report)}
    for case in report["fixtures"]:
        task = case["task_type"]
        data = datasets[task, case["classes"]]
        split = shared_splits(data)
        dataset_id = data.metadata.dataset_id
        phase = profile_storage_phase(report)
        db = database(dataset_id, phase)
        expected = {(i, role) for i in range(len(split["folds"])) for role in
                    (("outer_test", "inner_oof_binary_threshold") if task == "binary_classification"
                     else ("outer_test",))}
        marker_records = {}
        for locator in case["records"]:
            original, sep, record_id = locator.rpartition("#")
            if not sep or not original.replace("\\", "/").endswith("/" + db.name):
                raise ValueError("B0 fixture record locator has a different dataset")
            ref = RecordRef(db, record_id)
            body = json.loads(ref.read_text())
            meta = body["metadata"]
            fold, role = meta["outer_fold"], meta["prediction_role"]
            if (fold, role) not in expected:
                raise ValueError("B0 fixture has duplicate or unexpected fold/role")
            expected.remove((fold, role))
            recipe_id = meta["fold_recipe_id"]
            if recipe_id not in marker_records:
                with readonly(db) as conn:
                    marker = conn.execute("SELECT recipe FROM folds WHERE id=?", (recipe_id,)).fetchone()
                if not marker or digest(recipe := json.loads(marker[0])) != recipe_id:
                    raise ValueError("B0 fixture lacks a current completed fold")
                saved_marker = completed(recipe, phase)
                if saved_marker is None:
                    raise ValueError("B0 fixture is missing its completed fold marker")
                marker_records[recipe_id] = set(saved_marker)
            if ref not in marker_records[recipe_id]:
                raise ValueError("B0 fixture record differs from its completed fold")
            table = read_predictions(ref)
            positions = split["folds"][fold]["test" if role == "outer_test" else "train"]
            spec = meta["representation_recipe"]
            if (meta["dataset_id"] != dataset_id or meta["data_identity"] != data.source["data_identity"]
                    or meta["split_id"] != split["split_id"] or meta["model_id"] != report["model"]
                    or meta["checkpoint_id"] != predictor_settings_identity(report["settings"])
                    or meta["feature_set"] != "predictor_fixture__" + case["feature_case"]
                    or spec.get("contract_version") != CONTRACT_VERSION
                    or spec.get("runtime_identity") != report["runtime_identity"]
                    or spec.get("evaluation_identity") != report["evaluation_identity"]
                    or (case.get("partial_fold_resume_verified") and not spec.get("partial_resume_trial"))
                    or table.row_id.tolist() != [f"csv:{i}" for i in positions]
                    or table.y_true.tolist() != data.frame[data.metadata.target].iloc[positions].tolist()):
                raise ValueError("Published B0 fixture does not match its runtime, case or expected rows")
            if task == "regression":
                scores = regression_metrics(table.y_true, table.prediction)
            else:
                columns = [f"p_c{i:03d}" for i in range(case["classes"])]
                if ([col for col in table if col.startswith("p_c")] != columns
                        or meta["class_order"] != list(data.metadata.classes)):
                    raise ValueError("Published fixture probability columns differ from its class order")
                scores = classification_metrics(table.y_true, table[columns], classes=meta["class_order"],
                                                positive_class=meta["positive_class"],
                                                selected_threshold=meta.get("selected_threshold"))
            published = body["scores"]["metrics"]
            reproduced = scores["metrics"]
            if (set(reproduced) != set(published)
                    or {k for k,v in published.items() if v is None} != {k for k,v in reproduced.items() if v is None}
                    or any(not np.isclose(value, published[k], rtol=1e-10, atol=1e-12)
                           for k, value in reproduced.items() if value is not None)):
                raise ValueError("Published fixture scores do not reproduce from its held-out predictions")
        if expected or len(marker_records) != len(split["folds"]):
            raise ValueError("B0 fixture omitted a published fold/role")
        if case.get("partial_fold_resume_verified"):
            orphan = RecordRef(db, case["interrupted_record_id"])
            interrupted = json.loads(orphan.read_text())["metadata"]
            fold_records = marker_records.get(interrupted["fold_recipe_id"])
            if (interrupted["outer_fold"] != 1 or interrupted["prediction_role"] != "outer_test"
                    or not fold_records or orphan in fold_records or len(read_predictions(orphan)) != len(split["folds"][1]["test"])):
                raise ValueError("Completed fixture fold reused an interrupted prediction record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(registry.predictors()))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--scores", type=Path, metavar="DIR",
                        help="Also write the passed contract as decisionlift.score/1 records under DIR")
    parser.add_argument("--suite", default="contracts", help="Suite name of the written score records")
    args = parser.parse_args()
    if args.execute:
        report = run(args.model, execute=True)
        if args.scores:
            from decisionlift.evaluations.contracts.scores import contract_score_records

            for record in contract_score_records(report, suite=args.suite):
                print(record.write(args.scores))
    else:
        print(
            "Disabled: four tasks; main predictors test non-text, per-column PCA32 and joint "
            "PCA64 on two text fields at each encoder width, plus decision-only features. "
            "Native-text models test original text. Five-fold CV, inner binary thresholds and "
            "resume checks. No inference performed."
        )


if __name__ == "__main__":
    main()
