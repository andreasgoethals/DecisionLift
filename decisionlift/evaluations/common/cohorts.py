"""Decision cohorts and arm recipes shared by every export and analysis of saved folds.

A cohort fixes the decision models a comparison must contain before any score is read
(`config/B/B1.yaml`); recipes identify one fitted arm across its outer folds.
"""

from __future__ import annotations

from decisionlift.core.utils.serialization import digest
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common.design import cohort_name, cohort_record  # noqa: F401

RECIPE_COLUMNS = ["phase", "dataset_id", "task_type", "model_id", "checkpoint_id", "feature_set",
                  "provider", "view", "encoder", "pca_scope", "pca_components", "probe_view",
                  "dropped_text_column", "training_size", "draw", "split_id", "outer_fold"]


def cohort_key(cohort=None, *, main=None):
    record = cohort_record(cohort, main=main)
    return f"{record['decision_cohort']}-{record['roster_sha256'][:16]}"


def decision_roster(cohort=None) -> list[str]:
    """The configured decision models every median must contain (never inferred from results)."""
    return cohort_record(cohort)["decision_roster"]


def scientific_settings(settings):
    """Retain the declared predictor recipe. Allocation caps live in the recorded fit settings."""
    result = dict(settings)
    result.pop("output_phase", None)
    if "requested_threads" in result:
        result["threads"] = result.pop("requested_threads")
    return result


def pairing_identity(recipe):
    body = {key: recipe.get(key) for key in
            ("data_identity", "task_schema_sha256", "protocol_versions", "estimator_settings")}
    if body["estimator_settings"] is not None:
        body["estimator_settings"] = scientific_settings(body["estimator_settings"])
    return digest(body)


def recipe_fields(recipe: dict) -> dict:
    rep = recipe.get("representation_recipe") or {}
    embedding = rep.get("embedding") or {}
    probe = rep.get("probe") or {}
    subsample = rep.get("subsample") or {}
    return {
        "dataset_id": recipe["dataset_id"], "task_type": recipe["task_type"],
        "model_id": recipe["model_id"], "checkpoint_id": recipe["checkpoint_id"],
        "feature_set": recipe["feature_set"], "provider": rep.get("provider"),
        "view": rep.get("view", "main"), "encoder": embedding.get("encoder_id"),
        "pca_scope": embedding.get("pca_scope"),
        "pca_components": embedding.get("pca_components_per_column"),
        "probe_view": probe.get("view"), "dropped_text_column": rep.get("dropped_text_column"),
        "training_size": subsample.get("training_size"), "draw": subsample.get("draw"),
        "split_id": recipe["split_id"], "outer_fold": recipe["outer_fold"],
    }


def arm_recipe_id(recipe: dict) -> str:
    """Identity of one arm's full recipe (feature artifacts, protocol, settings) across folds."""
    arm = {k: v for k, v in recipe.items() if k != "outer_fold"}
    if arm.get("estimator_settings") is not None:
        arm["estimator_settings"] = scientific_settings(arm["estimator_settings"])
    return digest(arm)


def current_b5_recipe(recipe, *, required_ridge=None):
    """Select the intended fit when archived and revised B5 records coexist.

    A named B5 export requires both a producer version and the fitted estimator
    settings. Other studies and unscoped historical imports keep their own rules.
    """
    from decisionlift.core.b5 import fit_version

    rep = recipe.get("representation_recipe") or {}
    version = (rep.get("experiment_versions") or {}).get("B5")
    if version is None:
        return required_ridge is None
    n = rep["subsample"]["training_size"]
    model, task = recipe["model_id"], recipe["task_type"]
    if type(version) is not int or version != fit_version(model, task, n):
        return False
    if required_ridge is not None:
        expected = required_ridge if model == "linear" and task == "regression" else None
        if (recipe.get("estimator_settings") or {}).get("b5_regression") != expected:
            raise ValueError("Current B5 fit has different regression settings from the study")
    return True


def cohort_recipes(recipes, scope, main, *, phase=None):
    """Select shared controls and decisions produced by this release's registered versions."""
    from decisionlift.evaluations.common.design import feature_selector_recipe
    from decisionlift.evaluations.common.features import decision_feature_set

    required_ridge = None
    if phase == "B5":
        from decisionlift.evaluations.common.data_efficiency import config

        required_ridge = config()["linear_regression"]
    selectors = {}
    for version in scope["decision_model_versions"]:
        provider = version["provider"]
        registered = {k: version[k] for k in ("provider", "model", "version")}
        explicit = feature_selector_recipe(main, provider) or {}
        if any(k in explicit and explicit[k] != v for k, v in registered.items()):
            raise ValueError(f"The {provider} feature selector differs from the registered model or version")
        selectors[provider] = {**registered, **explicit}
    pins = main.get("dataset_feature_artifacts", {})
    for recipe in recipes:
        if not current_b5_recipe(recipe, required_ridge=required_ridge):
            continue
        rep = recipe.get("representation_recipe") or {}
        provider = rep.get("provider")
        mode = group_b.MODE_LABELS.get(decision_feature_set(recipe["feature_set"]))
        if mode is None:
            if not provider and not rep.get("providers") and not rep.get("selector"):
                yield recipe
            continue
        saved = rep.get("selector")
        expected = dict(selectors.get(provider, {}))
        overrides = expected.pop("settings_sha256_by_dataset", {})
        if recipe["dataset_id"] in overrides:
            expected["settings_sha256"] = overrides[recipe["dataset_id"]]
        if (provider not in selectors or not isinstance(saved, dict)
                or rep.get("providers", [provider]) != [provider]
                or any(k not in saved or saved[k] != v for k, v in expected.items())):
            continue
        pinned = pins.get(recipe["dataset_id"], {}).get(provider)
        if pinned is not None:
            # campaign assembles per-column then joint decision blocks before adding embeddings.
            modes = ("per_column", "joint") if mode == "both" else (mode,)
            expected = [pinned.get(m) for m in modes]
            artifacts = recipe.get("feature_artifact_ids") or []
            if not all(expected) or artifacts[:len(modes)] != expected:
                continue
        yield recipe


def study_arms(arms):
    """Distinguish a requested study panel from optional executable recipes."""
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.evaluations.common.features import NATIVE_FEATURE_SETS

    native = tuple(load_yaml("B4")["candidate_combinations"])
    if native not in (NATIVE_FEATURE_SETS[:1], NATIVE_FEATURE_SETS):
        raise ValueError(f"Unknown B4 campaign selection: {native}")
    return [a for a in arms if a["phase"] != "B4" or a["feature_set"] in native]


def eligible_arms(arms):
    """Use the same study selection and feasibility rules for coverage and export."""
    return [arm for arm in study_arms(arms)
            if not arm.get("unsupported_reason") and arm.get("width_status") != "unsupported_width"]


def comparison_plan(cohort=None):
    """Arms needed to compare the selected cohort, including already fitted shared controls."""
    from decisionlift.evaluations.common.campaign import GROUP_B_PHASES, benchmark_plan
    from decisionlift.evaluations.common.design import incremental_cohort

    selected = cohort_name(cohort)
    if not incremental_cohort(selected):
        return benchmark_plan(cohort=selected)
    providers = set(decision_roster(selected))
    return [arm for arm in benchmark_plan(cohort="all")
            if arm["phase"] in GROUP_B_PHASES and (arm["provider"] is None or arm["provider"] in providers)]
