"""Plan the paired representation benchmark; run one selected arm only after explicit approval.

No-argument CLI is a read-only plan. Execution also requires enabled config, recorded
experiment-0 acceptance, staged runtime pins and exact feature artifact selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime

from decisionlift.core import platform as _platform
from decisionlift.core.provenance import versions
from decisionlift.core.registry import (
    load_catalog,
    load_dataset,
    predictor,
    selected_entries,
    semantics_catalog,
)
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.events import append_event
from decisionlift.core.utils.serialization import digest, write_json
from decisionlift.evaluations.common.features import (
    B1_FEATURE_SETS,
    DECISION_FEATURE_SETS,
    DECISION_PLUS_EMBEDDING,
    EMBEDDING_FEATURE_SETS,
    GROUP_B_FEATURE_SETS,
    MAIN_FEATURE_SETS,
    NATIVE_FEATURE_SETS,
    NATIVE_PLUS_DECISION,
    PER_COLUMN_WITHOUT_ONE,
    STRUCTURED_ONLY,
    SUPERVISED_PROBE,
    TAR,
    TAR_FEATURE_SETS,
    TAR_PLUS_DECISION,
    add_embeddings,
    assemble_feature_set,
    augment_original_features,
    combine_representations,
    decision_feature_set,
    load_feature_selection,
    original_features,
    uses_embeddings,
    without_text_column_block,
)
from decisionlift.evaluations.common.predictors import (
    estimator_factory,
    predictor_runtime_settings,
    predictor_settings_identity,
)

#: Group B (approved 20 November 2026; one name per experiment since 26 November 2026):
#: B1 decision features, B2 frozen embeddings (and decision + frozen), B3 TAR and the
#: label-trained classifier, B6 text-column refits, B5 training-size curves, B4 native text.
GROUP_B_PHASES = {"B1": "B1", "B2": "B2", "B3": "B3", "B6": "B6", "B5": "B5", "B4": "B4"}
#: The config of each phase's arms (B6's arms are its text-column refits).
ARM_CONFIGS = {"B6": "B6/text_column_refits"}
PROBE_VIEWS = ("per_column", "joint")
B2_DECISION_EMBEDDING = {"encoder": "e5_small_v2", "pca_scope": "per_column", "pca_components": 32}


def benchmark_plan(main=None, text=None, *, cohort="registered", only_phase=None, only_model=None):
    """Validate the shared design, then materialize just the requested arms in canonical order."""
    if only_phase is not None and only_phase not in GROUP_B_PHASES:
        raise ValueError(f"Unknown benchmark phase {only_phase!r}")
    from decisionlift.evaluations.common.design import (
        cohort_name,
        decision_providers,
        incremental_cohort,
        pca_grid,
    )

    # Suite cohort names (`paper`) and an omitted cohort resolve to their stored keys.
    cohort = cohort_name(cohort)
    main = main or load_yaml("B1")
    providers = decision_providers(cohort, main)
    text = text or load_yaml("B4")
    native_recipe = load_yaml("B4/native_decisions")
    if native_recipe != {
        "feature_set": NATIVE_PLUS_DECISION,
        "views": ["per_column", "joint"],
        "extra_missingness_flags": False,
        "comparison": "same_system_checkpoint_and_outer_fold",
    }:
        raise ValueError("Unsupported native decision recipe in B4")
    native_version = versions("B4/native_decisions")
    embedding = load_yaml("B2")
    tar = load_yaml("B3")
    from decisionlift.core.registry import predictors

    def registered_models(config, family):
        names = tuple(config["candidate_models"])
        available = predictors(family=family)
        if len(set(names)) != len(names) or set(names) - available.keys():
            raise ValueError(f"Model roster differs from registered {family} predictors: {names}")
        return names

    main_models = registered_models(main, "main")
    text_models = registered_models(text, "text")
    if cohort == "registered":
        main_models = tuple(dict.fromkeys((*main_models, *predictors(family="main"))))
        text_models = tuple(dict.fromkeys((*text_models, *predictors(family="text"))))
    if tuple(main["candidate_combinations"]) != B1_FEATURE_SETS:
        raise ValueError("B1 has exactly the four decision configurations and structured_only")
    catalog = load_catalog()
    selected = selected_entries(catalog, main)
    for config in (embedding, tar, text):
        if (
            config["random_seed"] != main["random_seed"]
            or selected_entries(catalog, config) != selected
        ):
            raise ValueError("Benchmark phases must share the same datasets and split seed")
    from decisionlift.evaluations.common import components

    if (not set(tar["encoders"]) <= set(components.label_trained_encoders())
            or tar["pca_grid"] != embedding["pca_grid"]
            or tuple(tar["candidate_combinations"]) != TAR_FEATURE_SETS
            or tar["binary_threshold_policy"] != "fixed_0_5" or tar["inner_encoder_refits"] != 0):
        raise ValueError("TAR must use the reviewed encoder, matched PCA grid and fixed threshold")
    frozen, trained = components.representation_scope(cohort)
    dataset_ids = set(components.dataset_scope(cohort))
    selected = [entry for entry in selected if entry["id"] in dataset_ids]
    if cohort != "registered" and {entry["id"] for entry in selected} != dataset_ids:
        raise ValueError("The installed catalogue is missing a dataset of the release")
    semantics = semantics_catalog()["datasets"]
    rows = []
    grid = pca_grid()  # read once: the reviewed per-column PCA32 / joint PCA64 recipes

    def add(entry, model, feature_set, phase, **extra):
        rows.append(
            dict(
                dataset_id=entry["id"],
                model=model,
                feature_set=feature_set,
                provider=None,
                phase=phase,
                **extra,
            )
        )

    def arms(entry, models, combinations, phase, **extra):
        for model in models:
            add(entry, model, combinations[0], phase, **extra)
            for provider in providers:
                for feature_set in combinations[1:]:
                    add(entry, model, feature_set, phase, **extra)
                    rows[-1]["provider"] = provider

    if only_model is not None:
        main_models = tuple(name for name in main_models if name == only_model)
        text_models = tuple(name for name in text_models if name == only_model)

    for entry in selected:
        if only_phase in (None, "B1"):
            arms(entry, main_models, DECISION_FEATURE_SETS, "B1")
            for model in main_models:  # B1: non-text columns without text-presence flags.
                add(entry, model, STRUCTURED_ONLY, "B1")
        if only_phase in (None, "B2"):
            for encoder in frozen:
                for scope, count in grid:
                    for model in main_models:
                        extra = dict(encoder=encoder, pca_scope=scope, pca_components=count)
                        add(entry, model, EMBEDDING_FEATURE_SETS[0], "B2", **extra)
        if only_phase in (None, "B3"):
            for encoder in trained:
                for scope, count in grid:
                    for model in main_models:
                        add(entry, model, TAR, "B3", encoder=encoder, pca_scope=scope, pca_components=count)
        if only_phase in (None, "B4"):
            arms(entry, text_models, NATIVE_FEATURE_SETS, "B4")
        if only_phase in (None, "B2"):
            # B2: each decision model's "both" block with frozen E5-small per-column PCA32.
            for model in main_models:
                for provider in providers:
                    add(entry, model, DECISION_PLUS_EMBEDDING, "B2", **B2_DECISION_EMBEDDING)
                    rows[-1]["provider"] = provider
        if only_phase in (None, "B3"):
            # B3: each decision model's "both" block with each label-trained encoder, per-column PCA32.
            for encoder in trained:
                for model in main_models:
                    for provider in providers:
                        add(entry, model, TAR_PLUS_DECISION, "B3", encoder=encoder, **components.COMBINATION)
                        rows[-1]["provider"] = provider
            # B3: label-trained classifier on each frozen embedder, per text column and joint.
            for encoder in frozen:
                for view in PROBE_VIEWS:
                    for model in main_models:
                        add(entry, model, SUPERVISED_PROBE, "B3", encoder=encoder,
                            probe_view=view)
        # B6: per-column decision arm refitted without one text column's block.
        if only_phase in (None, "B6") and entry["paper_summary"]["text_columns"] >= 2:
            for column in range(entry["paper_summary"]["text_columns"]):
                for model in main_models:
                    for provider in providers:
                        add(entry, model, PER_COLUMN_WITHOUT_ONE, "B6",
                            dropped_text_column=column)
                        rows[-1]["provider"] = provider
    if only_phase in (None, "B5"):
        # B5: training-size curves (explicit, recorded subsamples; see data_efficiency).
        from decisionlift.evaluations.common.data_efficiency import (
            data_efficiency_arms,
            fit_version,
        )

        registered = cohort == "registered"
        samples = data_efficiency_arms(selected, main_models, providers, registered=registered,
                                       encoders=frozen if registered else None)
        edition = versions("B5")["B5"]
        for arm in samples:
            task = semantics[arm["dataset_id"]]
            producer = fit_version(arm["model"], task["task_type"], arm["training_size"], edition)
            if producer > 1:
                arm["b5_fit_version"] = producer
                if arm["model"] == "linear" and task["task_type"] == "regression":
                    arm["regression_estimator"] = "ridge"
            if arm["training_size"] < len(task.get("classes", [])):
                arm["unsupported_reason"] = "B5 training sample cannot contain every class"
        rows.extend(samples)
    if incremental_cohort(cohort):
        rows = [row for row in rows if row["phase"] in GROUP_B_PHASES and row.get("provider") in providers]
    for arm in rows:
        # A new arm is qualified through its own versioned profile. The historical
        # control and unrelated cohorts keep their existing recipe identities.
        if arm["feature_set"] == NATIVE_PLUS_DECISION:
            arm["native_decision_version"] = native_version["B4/native_decisions"]
        # Explicit view distinguishes the nine-probability regression protocol from historical
        # records whose implicit "main" view selected the mean.
        if arm.get("provider") and semantics[arm["dataset_id"]]["task_type"] == "regression":
            arm["view"] = "probabilities"
    from types import SimpleNamespace

    from decisionlift.evaluations.common.widths import width_status

    entries = {e["id"]: e for e in selected}
    for row in rows:
        entry = entries[row["dataset_id"]]
        stats, task = entry["paper_summary"], semantics[row["dataset_id"]]
        if stats["non_text_columns"] is None:
            from decisionlift.core.class_support import unsupported_classes

            row.update(predictor_columns=None, recipe_column_limit=None, width_status="deferred_until_load")
            reason = unsupported_classes(row["model"], task["task_type"], len(task.get("classes", [])))
            if reason:
                row["unsupported_reason"] = reason
            continue
        metadata = SimpleNamespace(
            text_columns=range(stats["text_columns"]),
            non_text_columns=range(stats["non_text_columns"]),
            classes=task.get("classes", []),
            task_type=task["task_type"],
        )
        row.update(width_status(metadata, row))
    return rows


# Bundled tasks run many arms of one dataset in one process. Pure, deterministic
# inputs are loaded once and every arm receives its own deep copy, so no arm can
# observe another arm's mutations. Estimators are still constructed fresh per fit.
# The cache exists only inside task_cache(); a lone run_arm call loads everything fresh.
_TASK_CACHE = None


def _cached(key, load, *, copy_result=True):
    if _TASK_CACHE is None:
        return load()
    if key not in _TASK_CACHE:
        _TASK_CACHE[key] = load()
    result = _TASK_CACHE[key]
    return copy.deepcopy(result) if copy_result else result


def _sampled_split(dataset, arm, cfg, parent):
    """Share a bounded cache only inside a single bundled campaign task."""
    from decisionlift.evaluations.common import data_efficiency

    if _TASK_CACHE is None:
        return data_efficiency.sampled_split(dataset, arm, cfg, parent)
    samples = _cached(("b5_samples",), data_efficiency.SampleCache, copy_result=False)
    return samples.get(dataset, arm, cfg, parent)


def _retain_representation(provider, encoder):
    if _TASK_CACHE is None:
        return
    for key in list(_TASK_CACHE):
        if (key[0] == "decision" and key[1] != provider) or (
            key[0] == "embeddings" and key[1] != encoder
        ):
            del _TASK_CACHE[key]


def _representation_storage():
    from decisionlift.core.platform import representation_inputs

    return representation_inputs()


@contextmanager
def task_cache():
    """Share pure inputs between the arms of one bundled task, then discard them."""
    global _TASK_CACHE
    if _TASK_CACHE is not None:
        raise RuntimeError("Bundled task caches do not nest")
    _TASK_CACHE = {}
    try:
        yield
    finally:
        _TASK_CACHE = None


def prediction_artifact_spec(arm):
    """Which component owns an arm's out-of-fold predictions, and the arm/variant names.

    The decision model when the arm has one; otherwise the label-trained encoder (TAR arms),
    the embedder (frozen-embedding and probe arms), the native-text system or the predictor
    itself (structured arms). The variant names the PCA scope and size, probe view, dropped
    text column or training-size draw, so every planned arm has its own artifact folder.
    """
    from decisionlift.core.registry import discover

    feature_set = arm["feature_set"]
    if arm.get("provider"):
        component, kind = arm["provider"], "decision"
    elif feature_set in TAR_FEATURE_SETS:
        component = arm["encoder"]
        kind = next((name for group, name in (("encoders", "encoder"), ("decision", "decision"), ("embedders", "embedder"))
                     if component in discover(group)), "encoder")
    elif arm.get("encoder"):
        component, kind = arm["encoder"], "embedder"
    elif predictor(arm["model"]).family == "text":
        component, kind = arm["model"], "native"
    else:
        component, kind = arm["model"], "predictor"
    parts = []
    if arm.get("provider") and arm.get("encoder"):
        parts.append(f"encoder-{arm['encoder']}")
    if arm.get("pca_scope"):
        parts.append(f"{arm['pca_scope']}/{arm['pca_components']}")
    if arm.get("probe_view"):
        parts.append(f"probe_{arm['probe_view']}")
    if "dropped_text_column" in arm:
        parts.append(f"without_text_{arm['dropped_text_column']}")
    if "training_size" in arm:
        parts.append(f"n{arm['training_size']}_draw{arm.get('draw', 0)}")
    if arm.get("regression_estimator") == "ridge":
        parts.append(f"ridge_v{arm['b5_fit_version']}")
    return {"evaluation": arm["phase"], "component": component, "component_kind": kind,
            "arm": feature_set, "variant": "+".join(parts) or None}


#: The experiment whose declared version identifies the predictor fit of every Group B arm.
PREDICTOR_EXPERIMENT = "B1"


def arm_predictor_settings(arm, cfg, *, profile=False):
    """Resolved predictor settings of one arm (its checkpoint identity, without the runtime).

    B2, B3 and B6 arms are paired with the B1 baselines of the same predictor, so the
    predictor identity carries the catalogue and B1 versions for every phase; the arm's own
    experiment version enters its fold recipe instead (`experiment_versions`, `run_arm`).
    """
    # A campaign arm needs the study checkout (versions below); its catalogue takes precedence.
    settings = predictor_runtime_settings(arm["model"], load_yaml("B1/models")["models"])
    allocated = _platform.allocated_cpus(default=settings["threads"])
    if allocated < settings["threads"]:
        settings["requested_threads"], settings["threads"] = settings["threads"], allocated
    settings["seed"] = cfg["random_seed"]
    if arm.get("regression_estimator") == "ridge":
        from decisionlift.evaluations.common.data_efficiency import regression_recipe

        # All B5 linear regression arms (including the baseline) share this checkpoint.
        if arm["phase"] != "B5" or arm["model"] != "linear":
            raise ValueError("Invalid B5 linear regression recipe")
        settings["b5_regression"] = regression_recipe(cfg, arm.get("b5_fit_version"))
    if arm["model"] == "tabstar":
        settings["output_phase"] = "B0" if profile else arm["phase"]
    # Declared versions of the predictor catalog and of B1 (part of the checkpoint and
    # fold-recipe identity); bump them on a scientific code change.
    settings["versions"] = versions("B1/models", PREDICTOR_EXPERIMENT)
    return settings


def experiment_versions(arm):
    """The arm's own experiment version for its fold recipe (None for B1: in its settings)."""
    if arm["phase"] == "B5":
        # Unchanged v1 plans omit the new marker, preserving their recorded fold digests.
        return {"B5": arm.get("b5_fit_version", 1)}
    if arm.get("feature_set") == NATIVE_PLUS_DECISION:
        return versions("B4/native_decisions")
    name = ARM_CONFIGS.get(arm["phase"], arm["phase"])
    return None if name == PREDICTOR_EXPERIMENT else versions(name)


def run_arm(arm, *, allow_model_runs=False, profile=False, outer_fold=None, cohort=None, replay=None,
            b0_release=None, b5_prepared=None):
    from decisionlift.core.splits import benchmark_folds

    cfg = load_yaml(ARM_CONFIGS.get(arm["phase"], arm["phase"]))
    enabled = (
        load_yaml("0/debug")["full_fold_profile_enabled"] if profile else cfg["enabled"]
    )
    if allow_model_runs is not True or (enabled is not True and b0_release is None):
        raise RuntimeError("Benchmark execution is disabled; plan only")
    if b0_release is not None and (profile or replay is not None):
        raise ValueError("A production release is only valid for a scientific benchmark arm")
    shared_sample = False
    if arm["phase"] == "B5" or b5_prepared is not None:
        from decisionlift.evaluations.common import b5_preparation

        shared_sample = b5_preparation.shared_control(arm, cfg)
        if b5_prepared is not None and (
            not shared_sample or not isinstance(b5_prepared, b5_preparation.PreparedSample)
        ):
            raise ValueError("A prepared sample is valid only for a shared B5 control")
        if shared_sample and b5_prepared is None and replay is None:
            raise ValueError("This B5 control requires a prepared sample")
    # Keep evaluation dependencies out of coverage previews in a base install.
    from decisionlift.core.platform import check_if_present
    from decisionlift.evaluations.common.protocol import evaluate_cv, shared_splits

    frozen = check_if_present()
    if not profile:
        if not frozen["frozen"]:
            raise ValueError("Freeze the reviewed source before executing a production benchmark arm")
        from decisionlift.evaluations.common.qualification import (
            acceptance_for,
            benchmark_evidence,
            release_file,
        )

        acceptance = acceptance_for(cfg.get("gate_acceptance"), arm.get("provider"))
        scope_key = arm.get("provider")
        evidence_options = {}
        if b0_release is not None:
            acceptance = release_file(b0_release, phase=arm["phase"], cohort=cohort, model=arm["model"],
                                      providers=(arm.get("provider"),))
            scope_key = (cohort, b0_release["sha256"])
            evidence_options["required_cohort"] = cohort
        qualified = _cached(
            ("evidence", acceptance, arm["phase"], arm.get("model"), scope_key),
            lambda: benchmark_evidence(acceptance, arm, **evidence_options),
            copy_result=False,
        )
    folds = benchmark_folds(cfg)
    if outer_fold is not None and (profile or type(outer_fold) is not int or outer_fold not in range(folds)):
        raise ValueError("A scientific fold must be 0 through 4 and cannot override a profile")
    scope = cohort or os.environ.get("DECISIONLIFT_DECISION_COHORT") or "registered"
    planned = _cached(
        ("plan_keys", scope, arm["phase"], arm["model"]),
        lambda: {digest(a) for a in benchmark_plan(cohort=scope, only_phase=arm["phase"], only_model=arm["model"])},
        copy_result=False,
    )
    if digest(arm) not in planned:
        raise ValueError("Arm is outside the selected datasets/models/feature combinations")
    _retain_representation(arm.get("provider"), arm.get("encoder"))
    settings = arm_predictor_settings(arm, cfg, profile=profile)
    entry = next(e for e in load_catalog()["datasets"] if e["id"] == arm["dataset_id"])
    dataset = _cached(("dataset", entry["id"]), lambda: load_dataset(entry, allow_download=False))
    from decisionlift.evaluations.common.widths import width_status

    status = width_status(dataset.metadata, arm)
    if status.get("unsupported_reason"):
        raise ValueError(status["unsupported_reason"])
    if status["width_status"] == "unsupported_width":
        raise ValueError(f"Unsupported width: {status}; no columns are silently discarded")
    decision_set = decision_feature_set(arm["feature_set"])
    providers = [arm["provider"]] if arm["provider"] else []
    from decisionlift.evaluations.common.qualification import (
        decision_artifact_pins,
        decision_selector,
    )
    from decisionlift.features.stores.portable_features import feature_source

    selectors, additions, checksums = {}, [], {}
    for provider in providers:
        selector = decision_selector(cfg, provider, entry["id"])
        pins = decision_artifact_pins(cfg, entry["id"], provider)
        modes = (
            ("per_column", "joint")
            if decision_set == "non_text_plus_both"
            else ("joint",)
            if decision_set == "non_text_plus_joint"
            else ("per_column",)
        )
        with _representation_storage():
            blocks = [
                block
                for mode in modes
                for block in _cached(
                    ("decision", provider, entry["id"], digest(selector), digest(pins), mode),
                    lambda mode=mode, selector=selector, pins=pins, provider=provider: load_feature_selection(
                        feature_source(entry["id"], provider), selector, (mode,), artifact_pins=pins,
                    ),
                )
            ]
        checksums.update({b.manifest["artifact_id"]: digest(b.manifest["sha256"]) for b in blocks})
        additions.append(
            (
                provider,
                assemble_feature_set(
                    dataset, blocks, decision_set, selector=selector, view=arm.get("view", "main")
                ),
            )
        )
        selectors[provider] = selector
    if predictor(arm["model"]).family == "text":
        features = (augment_original_features(dataset, additions)
                    if arm["feature_set"] == NATIVE_PLUS_DECISION else original_features(dataset))
    else:
        base = assemble_feature_set(
            dataset, [], STRUCTURED_ONLY if arm["feature_set"] == STRUCTURED_ONLY else "non_text")
        features = combine_representations(base, additions) if additions else base
    if arm["feature_set"] == PER_COLUMN_WITHOUT_ONE:
        features = without_text_column_block(features, arm["dropped_text_column"])
    selector = selectors.get(arm["provider"]) if arm["provider"] else selectors or None
    embedding_cfg = None
    tar_arm = arm["feature_set"] in TAR_FEATURE_SETS
    probe_arm = arm["feature_set"] == SUPERVISED_PROBE
    subsampled = arm["phase"] == "B5"
    if uses_embeddings(arm["feature_set"]) and not tar_arm:
        from decisionlift.features.extraction.text_embeddings import encoder_config, load

        embedding_cfg = encoder_config(arm["encoder"])
        with _representation_storage():
            embeddings = _cached(
                ("embeddings", arm["encoder"], entry["id"], digest(embedding_cfg)),
                lambda: load(dataset, embedding_cfg),
            )
        embedding_cfg["pca_components_per_column"] = arm.get("pca_components")
        embedding_cfg["pca_scope"] = arm.get("pca_scope")
        embedding_artifacts = embeddings.attrs["feature_artifact_ids"]
        features = add_embeddings(features, embeddings)
    from decisionlift.evaluations.common.qualification import (
        execution_runtime,
        profile_fold_number,
        verify_inputs,
    )

    features.attrs["decision_artifact_checksums"] = checksums
    settings["execution_runtime"] = _cached(("runtime",), execution_runtime)
    split_key = ("outer_split", dataset.metadata.dataset_id, dataset.source["data_identity"],
                 dataset.metadata.fingerprint, cfg["random_seed"], folds)
    specification = parent_specification = _cached(
        split_key, lambda: shared_splits(dataset, seed=cfg["random_seed"], folds=folds), copy_result=False)
    if subsampled:
        specification = _sampled_split(dataset, arm, cfg, parent_specification)
    if tar_arm:
        from decisionlift.evaluations.common.components import label_trained_encoder

        trained = label_trained_encoder(arm["encoder"])
        bundles = [_cached((trained.name, entry["id"], digest(specification["split_id"]), i),
                           lambda i=i: trained.read_bundle(dataset, specification, i)) for i in range(folds)]
        # TAR + decision keeps the decision artifacts beside the five TAR fold bundles.
        features.attrs["feature_artifact_ids"] = [
            *features.attrs.get("feature_artifact_ids", []), *(b["artifact_id"] for b in bundles)]
    if not profile:
        verify_inputs(
            qualified, dataset, features, arm, settings["execution_runtime"],
            specification=parent_specification,
        )
    factory = estimator_factory(arm["model"], dataset.metadata, settings, allow_model_runs=True)
    representation = {
        "missingness_policy": features.attrs.get("missingness_policy"),
        "uncertainty_summary": None,
        "provider": arm["provider"],
        "providers": providers,
        "selector": selector,
        "control": None,
        "view": arm.get("view", "main"),
        "embedding": embedding_cfg,
    }
    if arm["feature_set"] == PER_COLUMN_WITHOUT_ONE:
        representation["dropped_text_column"] = arm["dropped_text_column"]
    if experiment_versions(arm) is not None:  # B1 recipes keep their recorded identity
        representation["experiment_versions"] = experiment_versions(arm)
    if subsampled:
        representation["subsample"] = {
            k: specification["subsample"][k]
            for k in ("parent_split_id", "training_size", "draw", "method")
        }
        if shared_sample:
            # A fresh prediction replay can recompute the same transforms inline after
            # the temporary cache is gone. It never writes fold timings or predictions.
            representation["subsample"]["preparation"] = b5_preparation.MODE
            prepared_fold = profile_fold_number(arm) if profile else outer_fold
    if probe_arm:
        from decisionlift.evaluations.common import label_probe

        base_factory = factory
        warm_start = label_probe.warm_start_setting()
        with _representation_storage():
            probe_cache = None if subsampled else label_probe.cache_path(entry["id"], arm["encoder"],
                                                                         warm_start=warm_start)
        if b5_prepared is not None:
            probe_cache = b5_prepared.checked_path(
                arm, cfg, specification, embedding_artifacts, prepared_fold, warm_start)
        representation["probe"] = {
            "version": label_probe.probe_version(warm_start), "view": arm["probe_view"], "encoder_id": arm["encoder"],
            "c_grid": list(label_probe.C_GRID), "inner_folds": label_probe.INNER_FOLDS,
            "crossfit_folds": label_probe.CROSSFIT_FOLDS,
            "regression_bins": label_probe.REGRESSION_BINS,
            "fitted_on": "sampled_training_rows_inline" if subsampled else "cpu_prepared_outer_training",
        }
        if shared_sample:
            representation["probe"]["fitted_on"] = "cpu_prepared_sampled_training"
        if warm_start:  # Absent by default: v5 arm identities stay unchanged.
            representation["probe"]["warm_start_c_path"] = True
        representation["embedding"] = {"encoder_id": arm["encoder"], "probe_view": arm["probe_view"]}

        def factory():
            return label_probe.ProbeControl(
                base_factory(), features.attrs["embedding_groups"], view=arm["probe_view"],
                task_type=dataset.metadata.task_type, classes=list(dataset.metadata.classes),
                seed=cfg["random_seed"], prepared_cache=probe_cache,
                embedding_artifacts=embedding_artifacts, warm_start=warm_start,
            )
    elif embedding_cfg:
        from decisionlift.features.pca.embedding_control import EmbeddingControl
        from decisionlift.features.pca.pca_cache import cache_path

        base_factory = factory
        with _representation_storage():
            # Each B5 sample is a new partition. Never reuse full-data B2 parameters.
            prepared_cache = None if subsampled else cache_path(entry["id"], arm["encoder"])
        if b5_prepared is not None:
            prepared_cache = b5_prepared.checked_path(
                arm, cfg, specification, embedding_artifacts, prepared_fold)

        def factory():
            return EmbeddingControl(
                base_factory(),
                features.attrs["embedding_groups"],
                components=embedding_cfg["pca_components_per_column"],
                seed=cfg["random_seed"],
                scope=embedding_cfg["pca_scope"],
                prepared_cache=prepared_cache,
                embedding_artifacts=embedding_artifacts,
            )

    if tar_arm:
        # Every label-trained encoder applies its outer-partition bundles the same way (TAR).
        base_factory = factory

        def factory():
            return trained.control(base_factory(), dataset, specification, bundles, arm)
        representation["embedding"] = trained.representation(arm, cfg)
    synchronize = None
    if settings["device"].startswith("cuda"):
        import torch

        synchronize = torch.cuda.synchronize
    phase = "B0" if profile else arm["phase"]
    # Group B (20 November 2026) replaced permutation attribution by B6 text-column refits:
    # no shuffled re-predictions are made (protocol field_attribution.enabled is false).
    fixed_threshold = tar_arm or probe_arm or subsampled
    log = paths.logs_dir(phase) / "benchmark.log"

    def load_text_ids():
        from decisionlift.evaluations.common.text_overlap import text_identities

        key = ("text_identities", entry["id"], dataset.source["data_identity"], tuple(dataset.metadata.text_columns))
        return _cached(key, lambda: text_identities(dataset), copy_result=False)

    scope = {} if outer_fold is None else {"outer_fold": outer_fold}
    if replay is None:
        append_event(log, "arm_started" if not scope else "fold_started", **scope, **arm)
    try:
        records = evaluate_cv(
            dataset,
            features,
            factory,
            specification=specification,
            model_id=arm["model"],
            checkpoint_id=predictor_settings_identity(settings),
            feature_set=arm["feature_set"],
            allow_model_runs=True,
            inner_folds=cfg["evaluation"]["inner_validation"]["folds"],
            calibration_bins=cfg["evaluation"]["metric_conventions"]["calibration_bins"],
            binary_threshold_policy="fixed_0_5" if fixed_threshold else "inner_oof_f1",
            phase=phase,
            synchronize=synchronize,
            device=settings["device"],
            estimator_settings=settings,
            representation_recipe=representation,
            load_text_ids=load_text_ids,
            fold_numbers=([profile_fold_number(arm)] if profile else
                          [outer_fold] if outer_fold is not None else None),
            prediction_artifact=None if profile else prediction_artifact_spec(arm),
            **({"replay": replay} if replay is not None else {}),
        )
    except Exception as exc:
        if replay is not None:
            raise
        # Do not record raw text/row values from third-party exception messages.
        failure = {
            **scope,
            "arm": arm,
            "status": "failed",
            "error_type": type(exc).__name__,
            "created_utc": datetime.now(UTC).isoformat(),
            "settings": settings,
        }
        write_json(paths.manifests_dir(phase) / "failures" / f"{digest(failure)}.json", failure)
        append_event(log, "arm_failed" if not scope else "fold_failed", error_type=type(exc).__name__, **scope, **arm)
        raise
    if replay is not None:
        return records
    if profile:
        from decisionlift.evaluations.common.qualification import save_profile

        save_profile(arm, dataset, features, settings["execution_runtime"], records,
                     specification=specification)
    append_event(log, "arm_completed" if not scope else "fold_completed", records=len(records), **scope, **arm)
    return records


def reexecute_prediction(*, plan: dict):
    """Refit the original fold in its qualified runtime and return only the chosen predictions."""
    from decisionlift.core.interfaces import ReexecutionUnavailable
    from decisionlift.core.platform import check_if_present
    from decisionlift.results.artifacts import read_predictions

    phase = plan["evaluation"]
    config = load_yaml(ARM_CONFIGS.get(phase, phase))
    if not config.get("enabled") or not check_if_present().get("frozen"):
        raise ReexecutionUnavailable("Fresh benchmark verification requires an enabled experiment and its frozen runtime")
    scope = os.environ.get("DECISIONLIFT_DECISION_COHORT") or "registered"
    matching = []
    for arm in benchmark_plan(cohort=scope):
        if (arm["phase"], arm["dataset_id"], arm["model"], arm["feature_set"]) != (
            phase, plan["dataset"], plan["predictor"], plan["arm"]
        ):
            continue
        spec = prediction_artifact_spec(arm)
        if (spec["component"], spec["variant"]) == (plan["component"], plan["variant"]):
            matching.append(arm)
    if len(matching) != 1:
        raise ReexecutionUnavailable("The sampled configuration is absent or ambiguous in this execution cohort")
    _, metadata = read_predictions(plan["artifact"])
    if not metadata.get("fold_recipe_id"):
        raise ReexecutionUnavailable("The prediction predates recording the complete fold recipe")
    replay = {**plan, "fold_recipe_id": metadata["fold_recipe_id"]}
    return run_arm(matching[0], allow_model_runs=True, outer_fold=plan["fold"], cohort=scope, replay=replay)


def production_qualification(arms, *, cohort):
    """B0 qualification of each planned phase, and the planned arms per pending predictor.

    Group B runs only predictors a signed B0 acceptance qualifies. The others stay in the
    plan, counted under `pending_qualification_arms`, so nothing is dropped silently.
    """
    from decisionlift.evaluations.common.qualification import predictor_qualification

    status = {phase: predictor_qualification(phase, cohort=cohort) for phase in sorted({a["phase"] for a in arms})}
    pending, receipts = {}, {}
    for arm in arms:
        if arm["model"] not in _arm_qualified(arm, cohort, receipts):
            pending[arm["model"]] = pending.get(arm["model"], 0) + 1
    return status, dict(sorted(pending.items()))


def _arm_qualified(arm, cohort, cache=None):
    """Predictors qualified for this arm under the receipt that execution routes it to
    (`acceptance_for` by provider), not only the phase's default receipt."""
    from decisionlift.evaluations.common.qualification import predictor_qualification

    cache = {} if cache is None else cache
    key = arm["phase"], arm.get("provider")
    if key not in cache:
        cache[key] = predictor_qualification(arm["phase"], cohort=cohort, provider=arm.get("provider"))["qualified"]
    return cache[key]


def phase_qualification(phase, arms, *, cohort):
    """Plan fields of one Group B phase: qualified and pending roster members, arms per state.

    Every candidate of the phase's roster appears, labelled `qualified` or `pending
    qualification`, including members without any planned arm; pending arms stay in the plan.
    """
    from decisionlift.evaluations.common.qualification import (
        PENDING_QUALIFICATION,
        candidate_predictors,
        predictor_qualification,
    )

    status = predictor_qualification(phase, cohort=cohort)
    planned = {}
    for arm in arms:
        planned[arm["model"]] = planned.get(arm["model"], 0) + 1
    listed = {*status["qualified"], *status["pending_qualification"]}
    members = [m for m in candidate_predictors(phase, cohort=cohort) if m in listed]
    members += [m for m in (*status["qualified"], *status["pending_qualification"]) if m not in members]
    members += [m for m in planned if m not in members]
    roster = {m: {"qualification": "qualified" if m in status["qualified"] else PENDING_QUALIFICATION,
                  "planned_arms": planned.get(m, 0)} for m in members}
    from decisionlift.core.class_support import eligible_arm

    receipts = {}
    pending = sum(arm["model"] not in _arm_qualified(arm, cohort, receipts) for arm in arms)
    executable = sum(eligible_arm(arm) and arm["model"] in _arm_qualified(arm, cohort, receipts) for arm in arms)
    return {"predictor_qualification": {**status, "roster": roster},
            "executable_arm_count": executable,
            "pending_qualification_arm_count": pending}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--suite", help="Limit planned and executable arms to a registered suite")
    parser.add_argument("--cohort", metavar="COHORT",
                      help="Plan a registered full release, or use its <name>_added scope for new fits only "
                           "(default: the suite's default cohort; suite names such as paper resolve to "
                           "their stored keys).")
    parser.add_argument("--phase", choices=tuple(GROUP_B_PHASES))
    parser.add_argument("--encoder")
    parser.add_argument("--pca-components", type=int)
    parser.add_argument("--pca-scope", choices=("per_column", "joint"))
    from decisionlift.core.registry import decision_models, predictors

    parser.add_argument("--model", choices=tuple(predictors()))
    parser.add_argument(
        "--feature-set",
        choices=MAIN_FEATURE_SETS + NATIVE_FEATURE_SETS + (TAR,) + GROUP_B_FEATURE_SETS,
    )
    parser.add_argument("--probe-view", choices=PROBE_VIEWS)
    parser.add_argument("--dropped-text-column", type=int)
    parser.add_argument("--training-size", type=int)
    parser.add_argument("--draw", type=int)
    parser.add_argument("--provider", choices=tuple(decision_models()))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--profile-fold",
        action="store_true",
        help="B0: full first outer fold, no row cap",
    )
    args = parser.parse_args()
    from decisionlift.evaluations.common.design import cohort_name

    suite = None
    if args.suite:
        from decisionlift import suites

        # Resolve the suite before planning: its default cohort selects the planned components.
        suite = suites.load(args.suite)
        if args.phase and args.phase not in suite.evaluations:
            parser.error(f"{args.phase} is outside suite {suite.name}")
    resolve = getattr(suite, "cohort_key", None)
    args.cohort = resolve(args.cohort) if callable(resolve) else cohort_name(args.cohort)
    plan = benchmark_plan(cohort=args.cohort)
    if suite is not None:
        plan = [a for a in plan if a["phase"] in suite.evaluations and a["dataset_id"] in suite.datasets]
    selected = [
        a
        for a in plan
        if all(
            v is None or a.get(k) == v
            for k, v in {
                "phase": args.phase,
                "encoder": args.encoder,
                "pca_components": args.pca_components,
                "pca_scope": args.pca_scope,
                "dataset_id": args.dataset,
                "model": args.model,
                "feature_set": args.feature_set,
                "provider": args.provider,
                "probe_view": args.probe_view,
                "dropped_text_column": args.dropped_text_column,
                "training_size": args.training_size,
                "draw": args.draw,
            }.items()
        )
    ]
    if args.execute:
        if len(selected) != 1:
            parser.error("Execution requires exactly one dataset/model/feature-set/provider arm")
        # After the freeze, run_arm's benchmark_evidence refuses a predictor pending B0 qualification.
        run_arm(selected[0], allow_model_runs=True, profile=args.profile_fold, cohort=args.cohort)
    else:
        from decisionlift.core.class_support import eligible_arm

        qualification, pending = production_qualification(selected, cohort=args.cohort)
        receipts = {}
        print(
            json.dumps(
                {
                    "execution_enabled": False,
                    "datasets": len({arm["dataset_id"] for arm in plan}),
                    "main_models": sorted({a["model"] for a in plan if a["phase"] == "B1"}),
                    "group_b_study_by_phase": GROUP_B_PHASES,
                    "feature_sets_by_experiment": {
                        "B1": B1_FEATURE_SETS,
                        "B2": EMBEDDING_FEATURE_SETS + (DECISION_PLUS_EMBEDDING,),
                        "B3": (*TAR_FEATURE_SETS, SUPERVISED_PROBE),
                        "B4": NATIVE_FEATURE_SETS,
                        "B6": (PER_COLUMN_WITHOUT_ONE,),
                        "B5": ("non_text", "non_text_plus_both",
                                            "non_text_plus_frozen_e5", SUPERVISED_PROBE),
                    },
                    "configurations_by_experiment": {
                        phase: sum(a["phase"] == phase for a in selected)
                        for phase in sorted({a["phase"] for a in selected})
                    },
                    "original_text_models": sorted({a["model"] for a in plan if a["phase"] == "B4"}),
                    "outer_folds": 5,
                    "inner_binary_threshold_folds_by_phase": {
                        "B1": 3, "B2": 3, "B3": 0,
                        "B4": 3, "B6": 3, "B5": 0},
                    "selected_arm_count": len(selected),
                    # Unqualified candidates are listed, never dropped from the plan silently.
                    "predictor_qualification": qualification,
                    "executable_arm_count": sum(
                        eligible_arm(a) and a["model"] in _arm_qualified(a, args.cohort, receipts) for a in selected),
                    "pending_qualification_arms": pending,
                    "unsupported_width_arms": sum(
                        a["width_status"] == "unsupported_width" for a in selected
                    ),
                    "outer_fits": 5 * len(selected),
                    "non_text_includes_categorical": True,
                    "training_row_cap": None,
                    "explicit_training_subsamples": "B5 only (training-size design)",
                    "selected_arms": selected
                    if len(selected) <= 30
                    else "Filter with --dataset/--model/--feature-set/--provider to inspect",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
