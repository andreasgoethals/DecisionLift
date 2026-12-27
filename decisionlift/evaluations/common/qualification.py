"""Require complete, current B0 evidence before a benchmark arm can fit.

This is the campaign side of B0 (full-fold profiles, the B200 Kumo width check, sizing
inputs, preflight coverage and probe recovery, wired to `config/B/B0.yaml`). The reusable
predictor contracts it consumes are `decisionlift.evaluations.contracts`.

A signed acceptance names `qualified_predictors`, a subset of the B1 and B4 candidate
models; only those predictors run in Group B, and every other candidate is reported as
pending qualification (`predictor_qualification`). An acceptance may `extends:` earlier
reviewed acceptances, so a predictor can be added later without re-signing the others. A
report counts when it carries the current evaluation identity, or when a checksummed
identity bridge cited by an acceptance maps its older identity onto the current protocol
identity and the current identity of the report's predictor.
"""

import json
import math
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from uuid import uuid4

from decisionlift.core import platform as _platform
from decisionlift.core.provenance import execution_runtime as execution_runtime
from decisionlift.core.registry import load_catalog, selected_entries, semantics_catalog
from decisionlift.core.utils import paths
from decisionlift.core.utils.acceptance import evidence_path, reviewed_acceptance
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.core.utils.structure import recorded_output_path
from decisionlift.evaluations.common import components
from decisionlift.evaluations.common.acceptance import (
    evaluation_identity,
    load_bridges,
    predictor_identity,
    protocol_identity,
)
from decisionlift.evaluations.contracts.fixtures import (
    profile_storage_phase as profile_storage_phase,
)

#: How plans and summaries label a candidate predictor that no signed B0 acceptance qualifies.
PENDING_QUALIFICATION = "pending qualification"

PHASE_CONFIGS = {
    "B1": "B1",
    "B2": "B2",
    "B3": "B3",
    "B6": "B6/text_column_refits",  # text-column refits
    "B5": "B5",  # training-size curves
    "B4": "B4",
}
# Full-size shape, task and class extremes; other phases use targeted real-path profiles.
PROFILED_PHASES = ("B1", "B2", "B3", "B4")
#: Declared B0 case (23 Nov 2026): the widest Kumo arm above the default 500-column recipe
#: (Rotten Tomatoes decision + E5, 557 columns) runs a full-fold profile on a real B200 with
#: every column per estimator, recording peak GPU memory and fold time.
KUMO_OVERRIDE_PROFILE = "kumo_max_columns_override_b200_profile"


def kumo_override_arm(arms):
    """The widest planned Kumo arm whose recipe limit is widened beyond 500 columns."""
    from decisionlift.evaluations.common.predictors import KUMO_RECIPE_COLUMNS

    wide = [
        a for a in arms
        if a["model"] == "kumo_tabular" and a["phase"] in PROFILED_PHASES
        and a.get("width_status") != "unsupported_width" and a.get("predictor_columns") is not None
        and a["predictor_columns"] > KUMO_RECIPE_COLUMNS
    ]
    if not wide:
        return None
    rows = {e["id"]: e.get("paper_summary", {}).get("rows", 0) for e in load_catalog()["datasets"]}
    # First maximum in plan order, as the width extreme of profile_plan selects it: one profile.
    return max(wide, key=lambda a: (a["predictor_columns"], rows.get(a["dataset_id"], 0)))


def decision_selector(config, provider, dataset_id=None):
    from decisionlift.evaluations.common.design import decision_versions, feature_selector_recipe

    recorded = feature_selector_recipe(config, provider)
    selector = dict(recorded or {})
    settings_by_dataset = selector.pop("settings_sha256_by_dataset", {})
    if dataset_id in settings_by_dataset:
        selector["settings_sha256"] = settings_by_dataset[dataset_id]
    fields = ("model", "version", "question_bank_id", "question_variant", "settings_sha256")
    if (
        not selector
        or selector.get("provider") != provider
        or any(not selector.get(k) for k in fields)
    ):
        raise ValueError(f"Select the exact model, settings and question recipe for {provider}")
    registered, = decision_versions([provider])
    if any(selector[key] != registered[key] for key in ("model", "version")):
        raise ValueError(f"The {provider} selector differs from its registered model or version")
    return selector


def decision_artifact_pins(config, dataset_id, provider):
    return config.get("dataset_feature_artifacts", {}).get(dataset_id, {}).get(provider)


def profile_plan(arms=None, *, cohort="all"):
    """B0 profiles every Group B workload."""
    from decisionlift.evaluations.common.campaign import benchmark_plan
    from decisionlift.evaluations.common.design import decision_providers

    rows = {e["id"]: e["paper_summary"]["rows"] for e in load_catalog()["datasets"]}
    paid_providers = set(decision_providers("paid"))
    semantics = semantics_catalog()["datasets"]
    representation_width = cache(components.representation_width)
    groups, later = {}, {}
    candidates = benchmark_plan(cohort=cohort) if arms is None else arms
    for arm in candidates:
        if arm["width_status"] == "unsupported_width" or arm.get("unsupported_reason"):
            continue
        if rows.get(arm["dataset_id"]) is None or arm.get("predictor_columns") is None:
            raise ValueError(f"{arm['dataset_id']}: declare dataset rows and input widths before B0 resource profiling")
        if arm["phase"] in PROFILED_PHASES:
            key = (arm["phase"], arm["model"], arm.get("pca_scope"), arm.get("pca_components"))
            if arm["phase"] == "B4":
                # Both the raw-text control and the wider augmented input need witnesses.
                key += (arm["feature_set"],)
            groups.setdefault(key, []).append(arm)
        else:
            later.setdefault((arm["phase"], arm["model"]), []).append(arm)

    selected = {}
    for group in groups.values():

        def height(arm):
            return rows[arm["dataset_id"]]

        def width(arm):
            return arm["predictor_columns"]

        def encoder_width(arm):
            return representation_width(arm["encoder"], arm["dataset_id"]) if arm.get("encoder") else 0

        def tall(arm):
            return height(arm), width(arm), encoder_width(arm)

        extremes = [
            max(group, key=tall),
            max(group, key=lambda a: (width(a), height(a), encoder_width(a))),
        ]
        # Shape extremes alone can omit an entire prediction task. In particular,
        # regression can dominate both extrema without exercising real multiclass
        # probability ordering, or TAR's binary path (which has no inner OOF fits).
        tasks = {semantics[a["dataset_id"]]["task_type"] for a in group}
        for task in sorted(tasks):
            cases = [a for a in group if semantics[a["dataset_id"]]["task_type"] == task]
            covered = [a for a in extremes if semantics[a["dataset_id"]]["task_type"] == task]
            largest_vocabulary = max(len(semantics[a["dataset_id"]].get("classes", []))
                                     for a in cases)
            if covered and max(len(semantics[a["dataset_id"]].get("classes", []))
                               for a in covered) == largest_vocabulary:
                continue
            extremes.append(max(cases, key=lambda a: (
                len(semantics[a["dataset_id"]].get("classes", [])), *tall(a)
            )))
        for arm in extremes:
            selected[digest(arm)] = arm
    # Cover distinct input paths cheaply in addition to the stress profiles.
    # One linear predictor suffices for these path checks; every predictor retains its extremes.
    for group in groups.values():
        if group[0]["model"] != "linear":
            continue
        paths_to_check = {}
        for arm in group:
            if arm["phase"] == "B1":
                family = (arm["feature_set"], arm.get("provider") if arm["feature_set"] == "non_text_plus_both"
                          else arm.get("provider") in paid_providers)
            elif arm["phase"] == "B2":
                family = (arm["feature_set"], arm.get("encoder"))
            elif arm["phase"] == "B3" and arm.get("probe_view"):
                family = (arm["encoder"], arm["probe_view"])
            elif arm["phase"] == "B3":  # TAR alone per recipe, and TAR + decision "both"
                family = (arm["feature_set"], arm["encoder"], arm["pca_scope"])
            else:
                continue
            key = (rows[arm["dataset_id"]], arm["dataset_id"], arm.get("provider") or "")
            if family not in paths_to_check or key < paths_to_check[family][0]:
                paths_to_check[family] = (key, arm)
        for _, arm in paths_to_check.values():
            selected[digest(arm)] = arm
    # Declared, not left to the width extremes: the real-B200 memory/time check for the
    # widened Kumo recipe.
    wide = kumo_override_arm([a for group in groups.values() for a in group])
    if wide is not None:
        selected[digest(wide)] = wide
    for (phase, model), group in later.items():
        for arm in _phase_profiles(phase, model, group, rows, semantics):
            selected[digest(arm)] = arm
    return list(selected.values())


def _b5_extrapolation_witness(arm):
    """Exercise the two known rare-probability failures on their exact draws."""
    return (
        arm["phase"] == "B5" and arm.get("b5_fit_version") == 3 and arm["model"] == "linear"
        and arm["feature_set"] == "non_text_plus_both" and arm["training_size"] == 64
        and (arm["dataset_id"], arm.get("provider"), arm["draw"]) in {
            ("REG_TEXT_MONTGOMERY_SALARIES", "knowline", 7),
            ("REG_TEXT_BOOK_PRICE", "h2o", 3),
        }
    )


def _phase_profiles(phase, model, arms, rows, semantics):
    """Exercise each distinct later workload, including B6's real sparse and 30-class samples."""
    from decisionlift.evaluations.common.features import SUPERVISED_PROBE

    def small(a):
        return rows[a["dataset_id"]], a["dataset_id"]

    def task_witnesses(cases):
        if model != "linear":
            return []
        # Exercise binary threshold handling and multiclass feature shapes where the
        # cheapest or widest workload alone would select regression exclusively.
        tasks = {semantics[a["dataset_id"]]["task_type"] for a in cases}
        return [min((a for a in cases if semantics[a["dataset_id"]]["task_type"] == task),
                    key=lambda a: (-len(semantics[a["dataset_id"]].get("classes", [])), *small(a)))
                for task in sorted(tasks)]

    if phase == "B6":
        # Stress the widest retained per-column block. A second field is dropped where possible.
        widest = max(arms, key=lambda a: (a["predictor_columns"], rows[a["dataset_id"]],
                                          a["dropped_text_column"] == 1))
        cases = [widest, *task_witnesses(arms)]
        if model == "linear" and widest["dropped_text_column"] != 0:
            # Check the opposite side of the field-slot indexing on identical data and inputs.
            first_fields = [a for a in arms if a["dropped_text_column"] == 0 and all(
                a[key] == widest[key] for key in ("dataset_id", "provider")
            )]
            cases.extend(first_fields[:1])
        return cases
    if phase == "B5":
        cases = []
        revised = any(a.get("b5_fit_version") for a in arms)
        # Exercise 30 classes in 32 rows, sparse binary text, and repeated text
        # with fewer distinct vectors than the requested PCA width.
        witnesses = [
            ("MUL_TEXT_WINE_REVIEW", "non_text_plus_both", 32),
            ("MUL_TEXT_WINE_REVIEW", "non_text_plus_frozen_e5", 32),
            ("BIN_TEXT_FAKE_JOB_POSTING", SUPERVISED_PROBE, 32),
            ("REG_TEXT_BOOK_READABILITY", SUPERVISED_PROBE, 64),
            ("REG_TEXT_ROTTEN_TOMATOES", "non_text_plus_frozen_e5", 64),
        ] if revised else [
            ("REG_TEXT_BOOK_READABILITY", SUPERVISED_PROBE, 128),
            ("BIN_TEXT_FAKE_JOB_POSTING", SUPERVISED_PROBE, 128),
            ("MUL_TEXT_WINE_REVIEW", "non_text_plus_frozen_e5", 128),
            ("MUL_TEXT_WINE_REVIEW", "non_text_plus_both", 16384),
        ]
        if revised and model == "linear":
            witnesses.append(("REG_TEXT_SCIMAGOJR_IMPACT", "non_text_plus_both", 16384))
        for dataset, feature, size in witnesses:
            matching = [a for a in arms if a["dataset_id"] == dataset and a["feature_set"] == feature
                        and a["training_size"] == size and a["draw"] == 0]
            if matching:
                cases.append(next((a for a in matching if a.get("provider") == "strands"), matching[0]))
        if model == "linear":
            # The second draw includes a known rank-deficient regression sample.
            # Compare the same ridge recipe on its baseline and all representations.
            dataset, size = ("REG_TEXT_BOOK_READABILITY", 256) if revised else ("MUL_TEXT_WINE_REVIEW", 128)
            sampled = [a for a in arms if a["dataset_id"] == dataset
                       and a["training_size"] == size and a["draw"] == 1]
            families = {}
            for a in sampled:
                families.setdefault((a["feature_set"], a.get("encoder")), a)
            cases.extend(families.values())
            cases.extend(a for a in arms if _b5_extrapolation_witness(a))
        return cases
    return []


def profile_fold_number(arm):
    if _b5_extrapolation_witness(arm):
        return 3
    # Small-sample supervised probes exercise fold 0. B6 and other B5 profiles use fold 1.
    if arm["phase"] == "B6" or (arm["phase"] == "B5" and not arm.get("probe_view")):
        return 1
    return 0


def _needs_inner(arm, task_type):
    return task_type == "binary_classification" and arm["phase"] not in {"B3", "B5"}


def source_leakage_diagnostics(dataset, splits):
    """Count exact feature-row overlap and flag copies or renamed class labels."""
    import pandas as pd

    predictors = dataset.features
    target = dataset.frame[dataset.metadata.target]
    identities = pd.util.hash_pandas_object(predictors, index=False)
    overlap = [
        int(identities.iloc[fold["test"]].isin(identities.iloc[fold["train"]]).sum())
        for fold in splits["folds"]
    ]
    target_values = target.astype(object)
    classes = target.nunique() if dataset.metadata.task_type != "regression" else 0
    copies, recodings = [], []
    for name, column in predictors.items():
        if column.astype(object).eq(target_values).all():
            copies.append(str(name))
        elif (
            classes > 1
            and not column.isna().any()
            and column.nunique() == classes
            and len(pd.DataFrame({"predictor": column, "target": target}).drop_duplicates())
            == classes
        ):
            recodings.append(str(name))
    name_mentions = {}
    if getattr(dataset.metadata, "dataset_id", None) == "MUL_TEXT_WINE_REVIEW":
        import re
        for field in dataset.metadata.text_columns:
            texts = predictors[field]
            matches = sum(
                bool(re.search(r"(?<!\w)" + re.escape(str(label)) + r"(?!\w)", str(text), re.IGNORECASE))
                for text, label in zip(texts, target, strict=True) if pd.notna(text) and pd.notna(label)
            )
            name_mentions[field] = {"whole_label_mentions": matches, "rows": len(target)}
    return {
        "literal_target_mentions": name_mentions,
        "exact_target_copies": copies,
        "exact_class_target_recodings": recodings,
        "exact_feature_row_overlap_by_fold": overlap,
        "test_rows_by_fold": [len(fold["test"]) for fold in splits["folds"]],
    }


def verify_arm_recipe(metadata, arm, artifact_ids, runtime):
    """Match the saved fit to the planned arm even when two recipes have equal width."""
    recipe = metadata.get("representation_recipe")
    if not isinstance(recipe, dict):
        raise ValueError("Published B0 predictions differ: missing fold recipe")
    if "b5_fit_version" in arm:
        from decisionlift.evaluations.common.data_efficiency import regression_recipe

        ridge = (regression_recipe(load_yaml("B5"), arm["b5_fit_version"])
                 if arm.get("regression_estimator") == "ridge" else None)
        if (recipe.get("experiment_versions") != {"B5": arm["b5_fit_version"]}
                or metadata["estimator_settings"].get("b5_regression") != ridge):
            raise ValueError("Published B0 predictions differ from the planned B5 fit version or estimator")
    embedding = recipe.get("embedding") or {}
    probe = recipe.get("probe") or {}
    sample = recipe.get("subsample") or {}
    expected = (arm["model"], arm["dataset_id"], arm["feature_set"], arm.get("provider"),
                arm.get("encoder"), arm.get("pca_scope"), arm.get("pca_components"),
                arm.get("view", "main"), arm.get("probe_view"), arm.get("probe_view"),
                arm.get("dropped_text_column"), arm.get("training_size"), arm.get("draw"))
    actual = (metadata["model_id"], metadata["dataset_id"], metadata["feature_set"],
              recipe.get("provider"), embedding.get("encoder_id"), embedding.get("pca_scope"),
              embedding.get("pca_components_per_column"),
              recipe.get("view", "main"), probe.get("view"), embedding.get("probe_view"),
              recipe.get("dropped_text_column"), sample.get("training_size"), sample.get("draw"))
    if (expected != actual or (probe and probe.get("encoder_id") != arm.get("encoder"))
            or sorted(metadata["feature_artifact_ids"]) != sorted(artifact_ids)
            or metadata["estimator_settings"].get("execution_runtime") != runtime):
        raise ValueError("Published B0 predictions differ from the planned fold recipe, runtime or input artifacts")


def save_profile(arm, dataset, features, runtime, records, *, specification=None):
    """Read back the real profile fold, including the B5 training sample and full held-out rows."""
    from decisionlift.evaluations.common.predictions import read_predictions
    from decisionlift.evaluations.common.protocol import shared_splits

    cfg = load_yaml(PHASE_CONFIGS[arm["phase"]])
    split = specification or shared_splits(dataset, seed=cfg["random_seed"], folds=5)
    fold_number = profile_fold_number(arm)
    fold = split["folds"][fold_number]
    roles = {"outer_test": fold["test"]}
    if _needs_inner(arm, dataset.metadata.task_type):
        roles["inner_oof_binary_threshold"] = fold["train"]
    verified = []
    fold_ids = set()
    for record in records:
        body = json.loads(record.read_text(encoding="utf-8"))
        meta = body["metadata"]
        role = meta["prediction_role"]
        if role == "outer_test":
            outer = body
        fold_ids.add(meta["fold_recipe_id"])
        positions = roles.pop(role)
        table = read_predictions(record)
        if meta.get("representation_feature_count") != arm["predictor_columns"]:
            raise ValueError("Full-fold profile predictor width differs from the planned recipe")
        verify_arm_recipe(meta, arm, features.attrs["feature_artifact_ids"], runtime)
        if (
            meta["split_id"] != split["split_id"]
            or meta["outer_fold"] != fold_number
            or meta["n_train"] != len(fold["train"])
            or table.row_id.tolist() != [f"csv:{i}" for i in positions]
            or table.y_true.tolist()
            != dataset.frame[dataset.metadata.target].iloc[positions].tolist()
        ):
            raise ValueError(
                "Full-fold profile prediction rows/targets differ from the shared split"
            )
        verified.append(
            {
                "role": role, "rows": len(table), "record_id": record.key,
                "prediction_sha256": body["predictions"]["sha256"],
            }
        )
    if roles:
        raise ValueError("Full-fold profile lacks required prediction roles")
    if len(fold_ids) != 1:
        raise ValueError("B0 roles belong to different completed folds")
    measured = profile_resources(outer)
    overrides = kumo_overrides(records)
    from decisionlift.evaluations.common.predictors import KUMO_RECIPE_COLUMNS

    if arm["model"] == "kumo_tabular" and arm["predictor_columns"] > KUMO_RECIPE_COLUMNS and (
        not overrides or min(overrides) < arm["predictor_columns"]
    ):
        raise ValueError("Wide Kumo profile lacks its recorded kumo_max_columns_override")
    report = {
        "status": "full_fold_profile_passed",
        "storage_phase": "B0",
        "fold_recipe_id": fold_ids.pop(),
        "evaluation_identity": evaluation_identity(),
        "arm": arm,
        "runtime_identity": runtime,
        "job_id": outer["resources"].get("fit_job_id"),
        "cluster": outer["resources"].get("fit_cluster"),
        "data_identity": dataset.source["data_identity"],
        "feature_artifact_ids": features.attrs["feature_artifact_ids"],
        "decision_artifact_checksums": features.attrs["decision_artifact_checksums"],
        "split_id": split["split_id"],
        "parent_split_id": split.get("subsample", {}).get("parent_split_id", split["split_id"]),
        "outer_fold": fold_number,
        "training_rows": len(fold["train"]),
        "predictor_columns": arm["predictor_columns"],
        "roles": verified,
        "resources": measured,
        "kumo_max_columns_override": max(overrides) if overrides else None,
        "created_at": datetime.now(UTC).isoformat(),
    }
    write_json(
        paths.phase_path("B0", "manifests")
        / f"profile_{arm['model']}_{uuid4().hex}.json",
        report,
    )


def kumo_overrides(records):
    """Expanded widths recorded by KumoBackend whenever it widened SelectColumns(500)."""
    widths = []
    for record in records:
        for item in json.loads(record.read_text(encoding="utf-8")).get("warnings", []):
            message = str(item.get("message", ""))
            if message.startswith("kumo_max_columns_override="):
                widths.append(int(message.split("=", 1)[1].split(":", 1)[0]))
    return widths


def profile_resources(record):
    """Peak memory and outer-fold time of the profiled fit, plus the GPU it ran on."""
    timing, resources = record.get("timing", {}), record.get("resources", {})
    device = str(timing.get("device") or "cpu")
    return {
        "device": device,
        "gpu_name": resources.get("gpu_name"),
        "gpu_total_bytes": resources.get("gpu_total_bytes"),
        "peak_gpu_allocated_bytes": resources.get("peak_gpu_allocated_bytes"),
        "peak_gpu_reserved_bytes": resources.get("peak_gpu_reserved_bytes"),
        "peak_rss_bytes": resources.get("peak_rss_bytes"),
        "device_workers": resources.get("device_workers"),
        "fold_wall_seconds": timing.get("measured_wall_seconds"),
    }


def verify_kumo_override_profile(report, planned):
    """Require the declared GPU, every column, exclusive memory and time for five folds."""
    from decisionlift.core.platform import allocation_limits

    limits = allocation_limits()
    measured = report.get("resources") or {}
    seconds, reserved = measured.get("fold_wall_seconds"), measured.get("peak_gpu_reserved_bytes")
    total = measured.get("gpu_total_bytes")
    if (
        not isinstance(report.get("kumo_max_columns_override"), int)
        or report["kumo_max_columns_override"] < planned["predictor_columns"]
        or not limits.accepts_gpu(measured.get("gpu_name"))
        or measured.get("device_workers") != 1
        or type(reserved) is not int or type(total) is not int or not 0 < reserved <= total
        or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
        or 1.5 * 5 * seconds + 1800 > limits.time_buckets_hours[-1] * 3600
    ):
        raise ValueError(f"B0 lacks a passing {KUMO_OVERRIDE_PROFILE} for {planned['dataset_id']}")


def verify_profile_resources(report, gpu):
    """A profile qualifies a real, exclusive device and one schedulable five-fold arm."""
    from decisionlift.core.platform import allocation_limits
    from decisionlift.evaluations.common import benchmark_sizing as sizing

    limits = allocation_limits()
    measured = report.get("resources") or {}
    wall = measured.get("fold_wall_seconds")
    rss = measured.get("peak_rss_bytes")
    if (type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0
            or wall * 5 * 1.5 + 1800 > limits.time_buckets_hours[-1] * 3600
            or type(rss) is not int or rss < 1 or measured.get("device_workers") != 1
            or sizing._memory_mib({"peak_rss_bytes": rss}, 1) > sizing._memory_ceiling(gpu, limits)):
        raise ValueError("B0 profile lacks feasible measured wall time, host memory or exclusive workers")
    device = measured.get("device", "")
    if gpu:
        reserved, total = measured.get("peak_gpu_reserved_bytes"), measured.get("gpu_total_bytes")
        if (not isinstance(device, str) or not device.startswith("cuda") or not limits.accepts_gpu(measured.get("gpu_name"))
                or type(reserved) is not int or type(total) is not int or not 0 < reserved <= total):
            raise ValueError(f"B0 GPU profile lacks measured {limits.gpu_family or 'GPU'} memory or device evidence")
    elif device != "cpu":
        raise ValueError("B0 CPU profile has the wrong device")


def _complete(rows, keys, expected, label):
    seen = {tuple(row[k] for k in keys): row for row in rows}
    if (
        len(seen) != len(rows)
        or set(seen) != expected
        or any(row.get("status") != "passed" for row in rows)
    ):
        raise ValueError(f"B0 requires complete passing {label} evidence")
    return seen


def _frozen_equivalent(alias, providers, scopes):
    """A growing convenience alias can still describe its original registered edition."""
    from decisionlift.evaluations.common.design import incremental_cohort

    members = set(providers)
    if alias not in {"all", "paid"} or not members < set(scopes[alias]):
        return None
    return next((name for name, registered in scopes.items()
                 if name not in {"all", "paid"} and incremental_cohort(name) == incremental_cohort(alias)
                 and len(registered) == len(providers) and set(registered) == members), None)


def provider_scope(providers, main, *, declared=None):
    """An owner may release a registered cohort and must name its exact ordered roster."""
    from decisionlift.evaluations.common.design import decision_scopes

    if (not isinstance(providers, list) or not providers
            or any(not isinstance(p, str) or not p for p in providers) or len(set(providers)) != len(providers)):
        raise ValueError("B0 requires at least one named decision provider")
    scopes = decision_scopes(main)
    if declared is None:
        for cohort in ("all", *scopes):
            if list(scopes[cohort]) == providers:
                return cohort
    elif isinstance(declared, str) and declared in scopes:
        if list(scopes[declared]) == providers:
            return declared
        cohort = _frozen_equivalent(declared, providers, scopes)
        if cohort:
            return cohort
    raise ValueError("B0 acceptance must name the complete ordered decision providers in its cohort")


def acceptance_for(setting, provider):
    """Route the arm to its configured receipt; benchmark_evidence verifies what it signed.

    A receipt is one acceptance path or a list (primary first, then extended acceptances),
    returned as a tuple so callers can cache and deduplicate it.
    """
    if isinstance(setting, list):
        return tuple(setting)
    if not isinstance(setting, dict):
        return setting
    routed = _acceptance_for(setting, provider)
    return tuple(routed) if isinstance(routed, list) else routed


def _acceptance_for(setting, provider):
    from decisionlift.evaluations.common.design import decision_scopes, incremental_cohort

    dedicated = setting.get("providers", {})
    if not isinstance(dedicated, dict):
        raise ValueError("B0 provider receipt paths must be a mapping")
    if provider is not None and provider in dedicated:
        return dedicated[provider]
    scopes = decision_scopes()
    additions = [name for name in scopes if name.endswith("_added")]
    editions = [name for name in scopes if name not in {"open_weight", "paid", "all", *additions}]
    for name in ("open_weight", *additions, "paid", *editions, "all"):
        eligible = provider in scopes[name] if provider is not None else not incremental_cohort(name)
        if eligible and setting.get(name):
            return setting[name]
    return None


def feature_evidence(report):
    """Check coverage against the current selected grid, including all three encoders."""
    main = load_yaml("B1")
    providers = report.get("qualified_decision_providers", main["candidate_extractors"])
    cohort = provider_scope(providers, main, declared=report.get("decision_cohort"))
    frozen, trained = components.representation_scope(cohort)
    versions = {}
    artifacts = report.get("decision_artifacts", [])
    if ("decision_cohort" in report or "decision_model_versions" in report
            or any("model" in row or "version" in row for row in artifacts)):
        from decisionlift.evaluations.common.design import decision_versions
        if not report.get("decision_cohort") or "qualified_decision_providers" not in report:
            raise ValueError("B0 must name the cohort and decision providers of its versioned artifacts")
        current = decision_versions(providers)
        if report.get("decision_model_versions") != current:
            raise ValueError("B0 must record the exact registered model versions for this decision cohort")
        versions = {entry["provider"]: entry for entry in current}
    selection = {**(main.get("dataset_selection") or {}), "include": components.dataset_scope(cohort)}
    entries = selected_entries(load_catalog(), {**main, "dataset_selection": selection})
    datasets = {entry["id"] for entry in entries}
    if not datasets:
        raise ValueError("B0 requires selected datasets")
    data = _complete(
        report.get("datasets", []), ("dataset_id",), {(d,) for d in datasets}, "dataset"
    )
    tasks = {"binary_classification", "multiclass_classification", "regression"}
    for row in data.values():
        # Absent identities would otherwise compare equal (None == None) to absent profile fields.
        if (
            any(not isinstance(row.get(k), str) or not row[k]
                for k in ("data_identity", "split_id"))
            or row.get("task_type") not in tasks
            or row.get("outer_folds") != 5
            or type(row.get("rows")) is not int
            or row["rows"] < 5
        ):
            raise ValueError("B0 requires the verified identity, task, rows and five-fold split of each dataset")
    decisions = _complete(
        artifacts,
        ("dataset_id", "provider"),
        {(d, p) for d in datasets for p in providers},
        "decision feature",
    )
    embeddings = _complete(
        report.get("embedding_artifacts", []),
        ("dataset_id", "encoder_id"),
        {(d, e) for d in datasets for e in frozen},
        "encoder feature",
    )
    def valid_ids(values, count):
        return (isinstance(values, list) and len(values) == count
                and all(isinstance(v, str) and v for v in values)
                and len(set(values)) == count)

    def outer_pca_keys(dataset_id):
        row = data[dataset_id,]
        columns = row.get("text_columns")
        if type(columns) is not int or columns < 1:
            raise ValueError("B0 lacks the verified text-column count")
        from decisionlift.evaluations.common.design import pca_grid

        return 5 * sum(columns if scope == "per_column" else 1 for scope, _ in pca_grid())

    for item in decisions.values():
        if versions and any(item.get(key) != versions[item["provider"]][key] for key in ("model", "version")):
            raise ValueError("Qualified decision artifacts differ from the registered model or version")
        runtime = item.get("runtime_revision")
        if versions and runtime is not None and versions[item["provider"]].get("runtime_revision") not in (None, runtime):
            raise ValueError("Qualified decision artifacts differ from the registered runtime revision")
        ids = item.get("artifact_ids", {})
        sums = item.get("artifact_checksums", {})
        if (set(ids) != {"joint", "per_column"} or not valid_ids(list(ids.values()), 2)
                or set(sums) != set(ids.values()) or not all(sums.values())):
            raise ValueError("B0 requires exact artifact IDs and checksums for both decision modes")
    for (dataset_id, _), item in embeddings.items():
        inner = 4 if data[dataset_id,]["task_type"] == "binary_classification" else 1
        if not item.get("artifact_id") or item.get("prepared_pca_keys") != inner * outer_pca_keys(dataset_id):
            raise ValueError("B0 requires exact artifact IDs and complete frozen PCA partition counts")
        if not valid_ids(item.get("prepared_probe_keys"), 10):
            raise ValueError("B0 requires both supervised probe views for all five outer folds")
    tar = _complete(report.get("tar_artifacts", []), ("dataset_id", "encoder_id"),
                    {(d, e) for d in datasets for e in trained},
                    "TAR fold feature")
    for key, item in tar.items():
        if (not valid_ids(item.get("artifact_ids"), 5)
                or not valid_ids(item.get("prepared_pca_keys"), outer_pca_keys(key[0]))):
            raise ValueError("B0 requires all five TAR folds and their distinct PCA parameters")
        embeddings[key] = item
    return data, decisions, embeddings


def acceptance_chain(filename, *, current):
    """The primary acceptance (signed for `current`) and every reviewed acceptance it extends.

    `filename` is one acceptance or a list whose first entry is primary and whose further
    entries are extended. `extends:` lists `{"path", "sha256"}` references, resolved like
    evidence. Extended acceptances may carry an older evaluation identity: their reports
    then count only through an identity bridge (`admitted_reports`).
    """
    names = list(filename) if isinstance(filename, list | tuple) else [filename]
    if not names or not names[0]:
        raise ValueError("A reviewed B0 acceptance file is required")
    chain, seen = [], set()
    queue = [(names[0], {"evaluation_identity": current}), *((n, None) for n in names[1:])]
    while queue:
        name, expected = queue.pop(0)
        if not name:
            raise ValueError("A reviewed B0 acceptance file is required")
        key = file_sha256(recorded_output_path(name))
        if key in seen:
            continue
        seen.add(key)
        body = reviewed_acceptance(name, stage="B0", expected=expected)
        chain.append((name, body))
        extends = body.get("extends") or []
        if not isinstance(extends, list):
            raise ValueError("B0 extends must list path/sha256 references")
        for item in extends:
            if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                raise ValueError("Each extended B0 acceptance needs a path and its sha256")
            path = evidence_path(name, item)
            if not path.is_file() or file_sha256(path) != item["sha256"]:
                raise ValueError("An extended B0 acceptance is missing or changed")
            queue.append((path, None))
    return chain


def admitted_reports(filename, current, *, chain=None):
    """Evidence of the acceptance chain that is current or bridged onto the current setup."""
    chain = chain if chain is not None else acceptance_chain(filename, current=current)
    bridges = {}
    for _, body in chain:
        for old, bridge in load_bridges(body.get("identity_bridges")).items():
            if bridges.setdefault(old, bridge) != bridge:
                raise ValueError(f"Two different B0 identity bridges describe {old}")
    reports, seen = [], set()
    for name, body in chain:
        for item in body["evidence"]:
            if item["sha256"] not in seen:
                seen.add(item["sha256"])
                reports.append(json.loads(evidence_path(name, item).read_text(encoding="utf-8")))
    compatible = identity_matcher(current, bridges)
    return chain, [r for r in reports if r.get("job_id") and compatible(r)]


def identity_matcher(current, bridges):
    """Match scientific identities only. Admission also needs a signed, checked evidence chain."""
    protocol = cache(lambda: protocol_identity())
    predictor = cache(lambda model: predictor_identity(model))

    def compatible(report):
        identity = report.get("evaluation_identity")
        if identity == current:
            return True
        bridge = bridges.get(identity)
        if not bridge or not report.get("job_id") or bridge["protocol_identity"] != protocol():
            return False
        model = report.get("model") or (report.get("arm") or {}).get("model")
        if model is None:
            return report.get("phase") == "preflight"
        recorded = bridge["predictor_identities"].get(model)
        try:
            return recorded is not None and recorded == predictor(model)
        except ValueError:
            return False

    return compatible


def qualified_predictor_list(chain, allowed=None):
    """Union of the `qualified_predictors` each acceptance in the chain signs, in order."""
    names = []
    for _, body in chain:
        listed = body.get("qualified_predictors")
        if (not isinstance(listed, list) or not listed or len(set(listed)) != len(listed)
                or any(not isinstance(m, str) or not m for m in listed)):
            raise ValueError("Each B0 acceptance must name its qualified_predictors")
        names += [m for m in listed if m not in names]
    if allowed is not None and set(names) - set(allowed):
        raise ValueError(f"B0 qualified_predictors outside the B1 and B4 candidate models: "
                         f"{sorted(set(names) - set(allowed))}")
    return names


def candidate_predictors(phase=None, *, cohort="registered"):
    """B1 (structured) or B4 (native) candidate models; the registered cohort adds plug-ins."""
    phases = ("B1", "B4") if phase is None else ("B4",) if phase == "B4" else ("B1",)
    names = []
    for name in phases:
        names += [m for m in load_yaml(name)["candidate_models"] if m not in names]
        if cohort == "registered":
            from decisionlift.core.registry import predictors

            names += [m for m in predictors(family="text" if name == "B4" else "main") if m not in names]
    return names


def release_path(cohort):
    """Local copy of a reviewed cohort. Its presence alone never enables any run."""
    return paths.phase_path("B0", "manifests", "accepted", paths.output_component(cohort) + ".json")


def release_file(reference, *, phase, cohort, model, providers=()):
    """Bind this explicit launch to an immutable B0 review and its permitted scope.

    The full evidence, runtime and feature checks still run before a fit. The small
    check here also runs at array dispatch, before loading data or any model.
    """
    from decisionlift.evaluations.common.design import cohort_name

    if cohort:
        cohort = cohort_name(cohort)
    path = Path(reference["path"])
    if not path.is_absolute() or not path.is_file() or file_sha256(path) != reference["sha256"]:
        raise ValueError("The reviewed B0 release is missing or changed")
    review = json.loads(path.read_text(encoding="utf-8"))
    if (review.get("stage") != "B0" or review.get("accepted") is not True
            or not review.get("reviewed_by") or not review.get("evidence")
            or not cohort or review.get("decision_cohort") != cohort
            or not isinstance(review.get("production_phases"), list)
            or phase not in PHASE_CONFIGS or phase not in review["production_phases"]
            or not isinstance(review.get("qualified_predictors"), list)
            or model not in review["qualified_predictors"]):
        raise ValueError("Group B launch falls outside the reviewed release")
    # A pinned review covers exactly one cohort. Check *each* requested provider,
    # even when reusing one expensive full review across a bundled task.
    from decisionlift.evaluations.common.design import incremental_cohort

    signed = review.get("qualified_decision_providers", [])
    if not isinstance(signed, list) or any(
        p not in signed if p is not None else incremental_cohort(cohort) for p in providers
    ):
        raise ValueError("Provider absent from the reviewed B0 release")
    return str(path)


def predictor_qualification(phase="B1", *, cohort="registered", provider=None):
    """Qualified and pending candidates under the configured B0 acceptance of `phase`.

    Reads the signed `qualified_predictors` (checksums and identity included) without the full
    evidence review, which `benchmark_evidence` repeats before any fit. Without a configured
    or currently valid acceptance every candidate is pending, and the reason is reported.
    """
    from decisionlift.evaluations.common.design import cohort_name

    cohort = cohort_name(cohort)
    candidates = candidate_predictors(phase, cohort=cohort)
    acceptance = acceptance_for(load_yaml(PHASE_CONFIGS[phase]).get("gate_acceptance"), provider)
    if not acceptance and release_path(cohort).is_file():
        acceptance = str(release_path(cohort))
    qualified, note = [], None
    if not acceptance:
        note = "no B0 acceptance is configured"
    else:
        try:
            chain = acceptance_chain(acceptance, current=evaluation_identity())
            if chain[0][1].get("decision_cohort", cohort) != cohort and cohort != "registered":
                raise ValueError("B0 review belongs to a different cohort")
            review = chain[0][1]
            if ((review.get("production_phases") is not None and phase not in review["production_phases"])
                    or review.get("profile_scope", phase) != phase):
                raise ValueError(f"B0 review does not cover {phase}")
            qualified = qualified_predictor_list(chain)
        except (OSError, ValueError, KeyError) as exc:
            note = f"the configured B0 acceptance does not qualify predictors ({exc})"
    return {
        "phase": phase,
        "acceptance": str(acceptance) if acceptance else None,
        "qualified": [m for m in candidates if m in qualified],
        "pending_qualification": [m for m in candidates if m not in qualified],
        **({"note": note} if note else {}),
    }


def verify_published_profile(report, *, dataset=None, specification=None):
    """Reopen the durable records, including their Parquet payloads, at B0 review."""
    from decisionlift.evaluations.common.predictions import (
        RecordRef,
        database,
        read_predictions,
        readonly,
    )

    if paths.on_cluster() and paths.staging_override() != paths.durable_project_override():
        raise ValueError("Verify published B0 profiles against durable PROJECT, outside scratch")
    db = database(report["arm"]["dataset_id"], profile_storage_phase(report))
    with readonly(db) as connection:
        marker = connection.execute("SELECT recipe, records FROM folds WHERE id=?", (report.get("fold_recipe_id"),)).fetchone()
    if marker is None or digest(json.loads(marker[0])) != report["fold_recipe_id"]:
        raise ValueError("Published B0 predictions differ: missing completed fold recipe")
    registered = {r["id"]: r["sha256"] for r in json.loads(marker[1])}
    for item in report["roles"]:
        record = RecordRef(db, item["record_id"])
        saved = json.loads(record.read_text())
        if registered.get(item["record_id"]) != digest(saved) or saved["metadata"]["fold_recipe_id"] != report["fold_recipe_id"]:
            raise ValueError("Published B0 predictions differ from the completed fold")
        verify_arm_recipe(saved["metadata"], report["arm"], report["feature_artifact_ids"], report["runtime_identity"])
        table = read_predictions(record)
        if specification is not None:
            fold = specification["folds"][report["outer_fold"]]
            positions = fold["test" if item["role"] == "outer_test" else "train"]
            if "subsample" in specification:
                sample = saved["metadata"]["representation_recipe"].get("subsample", {})
                if any(sample.get(k) != specification["subsample"][k] for k in
                       ("parent_split_id", "training_size", "draw", "method")):
                    raise ValueError("Published B0 sampling recipe differs from the reconstructed split")
            if (report["split_id"] != specification["split_id"]
                    or table.row_id.tolist() != [f"csv:{i}" for i in positions]
                    or table.y_true.tolist() != dataset.frame[dataset.metadata.target].iloc[positions].tolist()):
                raise ValueError("Published B0 predictions differ from the independently reconstructed split")
        if item["role"] == "outer_test":
            measured = report.get("resources", {})
            resources = saved.get("resources", {})
            if (measured != profile_resources(saved)
                    or report.get("job_id") != resources.get("fit_job_id")
                    or report.get("cluster") != resources.get("fit_cluster")):
                raise ValueError("Published B0 resource use differs from the measured fold")
        if (
            saved["metadata"]["prediction_role"] != item["role"]
            or saved["metadata"]["outer_fold"] != profile_fold_number(report["arm"])
            or saved["metadata"]["data_identity"] != report["data_identity"]
            or saved["metadata"]["model_id"] != report["arm"]["model"]
            or saved["metadata"]["feature_set"] != report["arm"]["feature_set"]
            or saved["metadata"]["split_id"] != report["split_id"]
            or saved["metadata"]["n_train"] != report["training_rows"]
            or saved["metadata"].get("representation_feature_count") != report["predictor_columns"]
            or saved["predictions"]["sha256"] != item["prediction_sha256"]
            or len(table) != item["rows"]
        ):
            raise ValueError("Published B0 predictions differ from the profile receipt")
    if sorted(registered) != sorted(item["record_id"] for item in report["roles"]):
        raise ValueError("B0 profile omits or duplicates a completed fold record")


def _review_profiles(approval, arm, required, qualified):
    """A B5-only review cannot authorise another experiment or omit a B5 witness."""
    scoped = approval.get("profile_scope")
    if scoped is not None:
        if (scoped != "B5" or approval.get("production_phases") != ["B5"] or arm.get("phase") != "B5"
                or approval.get("extends") or approval.get("identity_bridges")):
            raise ValueError("A scoped B5 review requires fresh evidence and applies only to B5")
        required = [a for a in required if a["phase"] == scoped]
        if not qualified or not set(qualified) <= {a["model"] for a in required}:
            raise ValueError("Missing required B5 witnesses for a qualified predictor")
    return [a for a in required if a["model"] in qualified]


def benchmark_evidence(filename, arm, *, verify_publication=False, required_cohort=None):
    """Checksums alone cannot make a partial or synthetic-only report into acceptance."""
    from decisionlift.evaluations.common.design import decision_scopes, incremental_cohort
    from decisionlift.evaluations.contracts.fixtures import (
        CONTRACT_VERSION,
        required_fixture_cases,
    )

    current = evaluation_identity()
    chain, live = admitted_reports(filename, current)
    approval = chain[0][1]
    preflight = [
        r
        for r in live
        if (
            r.get("phase") == "preflight"
            and r.get("stage") == "B0"
            and _platform.reviewed_execution("preflight", r)
            and r.get("status") == "preflight_passed"
            and r.get("contract_tests", {}).get("status") == "passed"
            and r.get("runtime_parity", {}).get("matches_control") is True
        )
    ]
    if len(preflight) != 1:
        raise ValueError("B0 requires one current reviewed preflight with all offline contracts passing")
    main = load_yaml("B1")
    # Historical full-roster files predate scoped releases. New preflights must be
    # counter-signed for exactly the named providers, including an all-provider release.
    providers = approval.get("qualified_decision_providers", main["candidate_extractors"])
    if ("qualified_decision_providers" in preflight[0] and "qualified_decision_providers" not in approval
            or providers != preflight[0].get("qualified_decision_providers", main["candidate_extractors"])):
        raise ValueError("The signed B0 decision providers differ from the validated preflight")
    if "qualified_decision_providers" in preflight[0]:
        from decisionlift.evaluations.common.acceptance import decision_input_identity
        if preflight[0].get("decision_input_identity") != decision_input_identity(providers):
            raise ValueError("The qualified decision selectors and artifact pins have changed")
    original = preflight[0].get("decision_cohort")
    cohort = provider_scope(providers, main, declared=original)
    scopes = decision_scopes(main)
    members = set(providers)
    for name, signed in ((approval.get("decision_cohort"), True), (required_cohort, False)):
        if name is None:
            continue
        if (not isinstance(name, str) or name not in scopes or incremental_cohort(name) != incremental_cohort(cohort)
                or set(scopes[name]) != members and not (signed and _frozen_equivalent(name, providers, scopes))):
            raise ValueError("The signed B0 decision providers differ from the requested cohort")
    if ("decision_model_versions" in approval
            and approval["decision_model_versions"] != preflight[0].get("decision_model_versions")):
        raise ValueError("The signed model versions differ from the validated preflight")
    if (arm.get("provider") and arm["provider"] not in providers
            or not arm.get("provider") and incremental_cohort(cohort)):
        raise ValueError("This arm is outside the signed B0 decision-provider cohort")
    features = feature_evidence(preflight[0])
    if cohort == "registered":
        from decisionlift.core.registry import predictors as registered_predictors

        reviewed_models = set(registered_predictors())
    else:
        reviewed_models = set(main["candidate_models"]) | set(load_yaml("B4")["candidate_models"])
    # The signed roster, not every candidate: other candidates stay pending qualification.
    qualified = qualified_predictor_list(chain, reviewed_models)
    if arm["model"] not in qualified:
        raise ValueError(f"{arm['model']} is {PENDING_QUALIFICATION}: no signed B0 acceptance qualifies it")
    predictors = {
        r["model"]: r
        for r in live
        if (
            r.get("status") == "predictor_contracts_passed_requires_full_fold_profile"
            and r.get("model") in qualified
            and r.get("contract_version") == CONTRACT_VERSION
            and r.get("fixtures")
            and all(f.get("resume_without_refitting") for f in r["fixtures"])
        )
    }
    approved_contracts = [r for r in live if r.get("status") == "predictor_contracts_passed_requires_full_fold_profile"
                          and r.get("model") in qualified]
    if len(approved_contracts) != len(predictors) or set(predictors) != set(qualified):
        raise ValueError(f"B0 requires passing real predictor contracts for all {len(qualified)} qualified predictors")
    for model, report in predictors.items():
        from decisionlift.evaluations.contracts.fixtures import rejected_class_counts

        if report.get("unsupported_class_counts", []) != rejected_class_counts(model):
            raise ValueError(f"B0 predictor class boundary checks are incomplete for {model}")
        cases = {(f["task_type"], f["classes"], f["feature_case"]) for f in report["fixtures"]}
        # Five outer test records, plus five inner-OOF records for the binary threshold.
        if any(
            not isinstance(f.get("records"), list)
            or len(set(f["records"])) != len(f["records"])
            or len(f["records"]) != (10 if f["task_type"] == "binary_classification" else 5)
            for f in report["fixtures"]
        ):
            raise ValueError(f"B0 predictor fixtures for {model} lack their saved fold records")
        if (
            len(cases) != len(report["fixtures"])
            or cases != required_fixture_cases(model, cohort)
            or not report.get("runtime_identity", {}).get("container_id")
        ):
            raise ValueError(f"B0 predictor fixtures or sealed runtime are incomplete for {model}")
        if not any(f.get("partial_fold_resume_verified") and f.get("interrupted_record_id")
                   and f["task_type"] == "binary_classification"
                   and f["feature_case"] in {"original_text", "non_text"} for f in report["fixtures"]):
            raise ValueError(f"B0 lacks an interrupted fixture resume for {model}")
        if verify_publication:
            from decisionlift.evaluations.contracts.fixtures import (
                verify_published_fixtures,
            )
            verify_published_fixtures(report)
    profiles = {digest(r["arm"]): r for r in live if r.get("status") == "full_fold_profile_passed"}
    if len(profiles) != sum(r.get("status") == "full_fold_profile_passed" for r in live):
        raise ValueError("Select exactly one full-fold profile per planned arm")
    if original and original != cohort:
        from decisionlift.evaluations.common.campaign import benchmark_plan

        # Stress-profile ties use plan order. Restore the tested provider order before
        # selecting any witnesses from an older full or paid release.
        historical_main = {**main, "candidate_extractors": [*providers, *(p for p in main["candidate_extractors"]
                                                                         if p not in members)]}
        historical_arms = [a for a in benchmark_plan(main=historical_main, cohort=original)
                           if not a.get("provider") or a["provider"] in members]
        required = profile_plan(arms=historical_arms)
    else:
        required = profile_plan(cohort=cohort)
    # Profiles are selected per predictor, so restricting the plan to the qualified roster
    # leaves every qualified predictor's witnesses unchanged.
    required = _review_profiles(approval, arm, required, qualified)
    if approval.get("profile_scope") and (
        len(chain) != 1 or set(profiles) != {digest(a) for a in required}
        or any(report.get("evaluation_identity") != current for report in live)
    ):
        raise ValueError("A scoped B5 review requires the exact current profile set")
    wide = kumo_override_arm(required)
    previous_dataset, raw, parent, samples = None, None, None, {}
    for planned in sorted(required, key=lambda a: a["dataset_id"]):
        report = profiles.get(digest(planned))
        dataset = features[0][planned["dataset_id"],]
        if verify_publication and previous_dataset != planned["dataset_id"]:
            from decisionlift.core.registry import load_dataset
            from decisionlift.evaluations.common.protocol import shared_splits
            previous_dataset = planned["dataset_id"]
            entry = next(e for e in load_catalog()["datasets"] if e["id"] == previous_dataset)
            raw = load_dataset(entry, allow_download=False)
            parent = shared_splits(raw, seed=main["random_seed"])
            if parent["split_id"] != dataset["split_id"]:
                raise ValueError("Published B0 source or shared split differs from preflight")
            samples = {}
        expected_ids, expected_hashes = expected_artifacts(features, planned)
        roles = {"outer_test"}
        if _needs_inner(planned, dataset["task_type"]):
            roles.add("inner_oof_binary_threshold")
        sampled = planned["phase"] == "B5"
        if (
            not report or not report.get("cluster")
            or report.get("runtime_identity")
            != predictors[planned["model"]].get("runtime_identity")
            or report.get("data_identity") != dataset["data_identity"]
            or report.get("outer_fold") != profile_fold_number(planned)
            or report.get("parent_split_id") != dataset["split_id"]
            or not report.get("split_id")
            or (sampled and report["split_id"] == dataset["split_id"])
            or (not sampled and report["split_id"] != dataset["split_id"])
            or report.get("predictor_columns") != planned["predictor_columns"]
            or sorted(report.get("feature_artifact_ids", [])) != sorted(expected_ids)
            or report.get("decision_artifact_checksums") != expected_hashes
            or len(report.get("roles", [])) != len(roles)
            or {item["role"] for item in report["roles"]} != roles
            or any(
                not item.get("record_id")
                or not item.get("prediction_sha256") or item.get("rows", 0) < 1
                for item in report["roles"]
            )
        ):
            raise ValueError(
                f"B0 lacks a current full-fold profile for {planned['model']}/{planned['phase']}"
            )
        # Every profile scores its full assigned outer test fold. B5 varies the number
        # of training rows. Binary profiles with inner predictions cover all outer training rows.
        sizes = {item["role"]: item["rows"] for item in report["roles"]}
        total = dataset["rows"]
        training = planned["training_size"] if sampled else total - sizes["outer_test"]
        if (
            report.get("training_rows") != training or training > total - sizes["outer_test"]
            or not total // 5 <= sizes["outer_test"] <= -(-total // 5)
            or sizes.get("inner_oof_binary_threshold", total - sizes["outer_test"])
            != total - sizes["outer_test"]
        ):
            raise ValueError(
                f"B0 profile row counts differ from the design for {planned['model']} "
                f"on outer fold {profile_fold_number(planned)}"
            )
        if planned == wide or planned.get("kumo_max_columns_override"):
            verify_kumo_override_profile(report, planned)
        from decisionlift.evaluations.common.predictors import CPU_ONLY_MODELS
        verify_profile_resources(report, planned["model"] not in CPU_ONLY_MODELS)
        if verify_publication:
            specification = parent
            if sampled:
                from decisionlift.evaluations.common.data_efficiency import subsample_specification
                key = (planned["training_size"], planned["draw"])
                if key not in samples:
                    classification = raw.metadata.task_type != "regression"
                    samples[key] = subsample_specification(
                        parent, raw.frame[raw.metadata.target].to_numpy() if classification else None,
                        *key, seed=load_yaml(PHASE_CONFIGS[planned["phase"]])["sampling_seed"],
                        classes=list(raw.metadata.classes) if classification else None)
                specification = samples[key]
            verify_published_profile(report, dataset=raw, specification=specification)
    return features, predictors[arm["model"]]["runtime_identity"]


def verify_inputs(evidence, dataset, features, arm, runtime, *, specification):
    """Reject a changed dataset, partition, artifact or sealed predictor before fitting."""
    (data, decisions, embeddings), expected_runtime = evidence
    dataset_id = arm["dataset_id"]
    if runtime != expected_runtime or not runtime.get("container_id"):
        raise ValueError("Predictor runtime differs from the qualified B0 image")
    qualified = data[dataset_id,]
    if dataset.source["data_identity"] != qualified["data_identity"]:
        raise ValueError("Dataset differs from the qualified B0 input")
    if specification["split_id"] != qualified["split_id"]:
        raise ValueError("Split differs from the qualified B0 partition")
    ids, checksums = expected_artifacts((data, decisions, embeddings), arm)
    if (
        sorted(features.attrs["feature_artifact_ids"]) != sorted(ids)
        or features.attrs["decision_artifact_checksums"] != checksums
    ):
        raise ValueError("Feature artifacts differ from the qualified B0 inputs")


def expected_artifacts(evidence, arm):
    from decisionlift.evaluations.common.features import TAR_FEATURE_SETS, decision_feature_set

    _, decisions, embeddings = evidence
    dataset_id = arm["dataset_id"]
    ids, checksums = [], {}
    if arm.get("provider"):
        # Group B: decision + frozen uses "both"; a text-column refit uses "per_column".
        view = decision_feature_set(arm["feature_set"])
        item = decisions[dataset_id, arm["provider"]]
        ids = [v for k, v in item["artifact_ids"].items() if view.endswith(("both", k))]
        checksums = {i: item["artifact_checksums"][i] for i in ids}
    if arm["feature_set"] in TAR_FEATURE_SETS:  # five TAR folds (+ decision "both" artifacts)
        return [*ids, *embeddings[dataset_id, arm["encoder"]]["artifact_ids"]], checksums
    if arm.get("encoder"):
        ids = [*ids, embeddings[dataset_id, arm["encoder"]]["artifact_id"]]
    return ids, checksums


def main():
    import argparse

    from decisionlift.evaluations.common.design import decision_scopes, decision_versions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance", type=Path, nargs="+",
                        help="Primary B0 acceptance, then any further acceptances it extends")
    scopes = decision_scopes()
    parser.add_argument("--cohort", choices=scopes, default="open_weight")
    args = parser.parse_args()
    arms = profile_plan(cohort=args.cohort)
    release_arms = arms
    if args.acceptance:
        if not release_arms:
            parser.error("This cohort contains no predictor arms to qualify")
        chain = acceptance_chain(args.acceptance, current=evaluation_identity())
        qualified = qualified_predictor_list(chain)
        approval = chain[0][1]
        checked = _review_profiles(approval, {"phase": approval.get("profile_scope")}, release_arms, qualified)
        if not checked:
            parser.error("The acceptance qualifies no predictor of this cohort")
        benchmark_evidence(args.acceptance, checked[0], verify_publication=True, required_cohort=args.cohort)
        candidates = candidate_predictors(cohort=args.cohort)
        print(json.dumps({"status": "reviewed_0b_evidence_valid",
                          "required_profiles": len(checked),
                          "qualified_predictors": [m for m in candidates if m in qualified],
                          PENDING_QUALIFICATION.replace(" ", "_"): [m for m in candidates if m not in qualified]}))
    else:
        providers = list(scopes[args.cohort])
        print(json.dumps({"required_profiles": len(arms), "decision_cohort": args.cohort,
                          "qualified_decision_providers": providers,
                          "decision_model_versions": decision_versions(providers),
                          "predictor_qualification": {phase: predictor_qualification(phase, cohort=args.cohort)
                                                      for phase in ("B1", "B4")},
                          "arms": arms}, indent=2))


if __name__ == "__main__":
    main()
