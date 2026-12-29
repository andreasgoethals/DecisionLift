"""Reviewed decision-model cohorts and frozen-embedding grid."""

import os
import re

from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest
from decisionlift.features.pca import pca_grid as pca_grid


def decision_scopes(main=None):
    """Resolve immutable first-edition membership and declared, successive additions."""
    cfg = main if main is not None else load_yaml("B1")
    members = tuple(cfg["candidate_extractors"])
    if len(set(members)) != len(members):
        raise ValueError("Duplicate decision model in the configured roster")
    candidates = load_yaml("extractors")["candidates"] if members else {}
    from decisionlift.core.registry import decision_models

    installed = decision_models()
    open_models, hosted_models = [], []
    for provider in members:
        plugin = installed.get(provider)
        delivery = candidates.get(provider, {}).get("delivery")
        if delivery is None and plugin is not None:
            delivery = "self_hosted" if plugin.access == "open_weight" else "hosted"
        if plugin is not None and (delivery == "self_hosted") != (plugin.access == "open_weight"):
            raise ValueError(f"{provider}: registry access and experiment delivery disagree")
        if delivery == "self_hosted":
            open_models.append(provider)
        elif delivery == "hosted" or isinstance(delivery, str) and delivery.startswith("hosted_"):
            hosted_models.append(provider)
        else:
            raise ValueError(f"{provider} needs a registered open-weight or hosted delivery method")
    initial = tuple(cfg.get("initial_decision_providers", open_models))
    if len(initial) != len(set(initial)) or set(initial) - set(open_models):
        raise ValueError("The initial decision providers must be distinct registered open-weight models")
    scopes = {"open_weight": initial, "all": members, "paid": tuple(hosted_models)}
    # Resolve declarations first. A missing optional plug-in disables that edition
    # and its descendants without changing any configured or historical cohort.
    unavailable = set()
    for name, edition in cfg.get("decision_extensions", {}).items():
        if (not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name)
                or name in scopes or name.endswith("_added")):
            raise ValueError(f"Invalid decision extension name {name!r}")
        parent = edition["parent"]
        if parent not in scopes or parent in {"all", "paid"} or parent.endswith("_added"):
            raise ValueError(f"{name} needs an earlier declared full release as its parent")
        added = edition["add"]
        if (not isinstance(added, list) or not added
                or not all(isinstance(p, str) and p for p in added)
                or len(added) != len(set(added)) or set(added) & set(scopes[parent])):
            raise ValueError(f"{name} must add distinct registered models outside its parent release")
        if edition.get("plugins") is True:
            if set(added) & set(members) or set(added) - set(cfg.get("feature_selectors", {})):
                raise ValueError(f"{name} needs a separate selector for each optional plug-in")
            if set(added) - set(installed):
                unavailable.add(name)
        elif set(added) - set(members):
            raise ValueError(f"{name} must add registered models")
        if parent in unavailable:
            unavailable.add(name)
        # Keep the parent's presentation order as the registered catalogue grows.
        scopes[name] = (*scopes[parent], *added)
        scopes[f"{name}_added"] = tuple(added)
    from decisionlift.core.registry import select

    # The exploratory registry cohort can grow. Named release cohorts retain their original identities.
    if "registered" in scopes:
        raise ValueError("registered is reserved for the installed component cohort")
    from decisionlift.core.registry import discover

    for name in unavailable:
        del scopes[name], scopes[f"{name}_added"]
    hosted = discover("hosted")
    scopes["registered"] = tuple(name for name, plugin in select("decision", training="zero_shot").items()
                                 if plugin.access == "open_weight" or name in hosted)
    return scopes


def incremental_cohort(name):
    return name == "paid" or isinstance(name, str) and name.endswith("_added")


def decision_providers(cohort="all", main=None):
    """Select exactly the registered members, independently of completed fits.

    Decision features come from zero-shot decision models only: a decision model that
    declares `training: label_trained` (an adapted model) is a B3 component, never a B1 feature
    source, even when a roster lists it (selection by capability, never by name).
    """
    from decisionlift.core import registry

    scopes = decision_scopes(main)
    if cohort not in scopes:
        raise ValueError(f"Unknown decision-model cohort: {cohort}")
    adapted = registry.select("decision", training="label_trained")
    return tuple(provider for provider in scopes[cohort] if provider not in adapted)


def feature_selector_recipe(config: dict, provider: str) -> dict | None:
    """Explicit study pins take precedence over a decision plug-in’s published feature recipe."""
    selectors = config.get("feature_selectors", {})
    if provider in selectors:
        return selectors[provider]
    from decisionlift.core.registry import decision_models

    recipe = getattr(decision_models().get(provider), "feature_selector", None)
    if recipe is not None and not isinstance(recipe, dict):
        raise ValueError(f"{provider} must declare its feature_selector as a mapping")
    return recipe


def decision_versions(providers):
    """Pinned producer identities for a release, including adapter/base checkpoints."""
    from decisionlift.core.registry import decision_model

    candidates = load_yaml("extractors")["candidates"]
    versions = []
    for provider in providers:
        candidate = candidates.get(provider)
        if candidate is None:
            component = decision_model(provider)
            candidate = {**getattr(component, "checkpoint_settings", {}),
                         "model": component.model, "version": component.revision,
                         "delivery": "self_hosted" if component.access == "open_weight" else "hosted"}
        version = candidate.get("revision") or candidate.get("version")
        model = candidate.get("model")
        if (not isinstance(model, str) or not model.strip() or not isinstance(version, str)
                or not version.strip() or
                re.search(r"(?:^|[-:@/])(latest|main|master|auto|default)$", version, re.IGNORECASE)):
            raise ValueError(f"{provider} needs an exact registered model and version")
        if candidate.get("delivery") == "self_hosted":
            if not re.fullmatch(r"[a-f0-9]{40}", version):
                raise ValueError(f"{provider} needs an immutable model checkpoint revision")
            for field in ("base_model_revision", "runtime_revision", "tokenizer_revision"):
                if field in candidate or (field == "base_model_revision" and candidate.get("base_model")):
                    pin = candidate.get(field)
                    if not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{40}", pin):
                        raise ValueError(f"{provider} needs an immutable {field}")
        versions.append({"provider": provider, "model": model, "version": version,
                         **{key: candidate[key] for key in ("delivery", "base_model", "base_model_revision",
                                                           "runtime_revision", "tokenizer_revision")
                            if candidate.get(key)}})
    return versions


def cohort_name(cohort=None):
    """The stored key of the selected cohort: argument, then `DECISIONLIFT_DECISION_COHORT`,
    then the default suite's default cohort. Suite names map to their record keys
    (`paper` -> `open_weight`), so a renamed cohort keeps its recorded identities."""
    from decisionlift import suites

    return suites.cohort_key(cohort or os.environ.get("DECISIONLIFT_DECISION_COHORT"))


def cohort_record(cohort=None, *, main=None):
    """The same ordered, versioned roster travels with scheduler plans and reports."""
    name = cohort_name(cohort)
    members = list(decision_providers(name, main))
    if not members:
        raise ValueError(f"The configured decision-model cohort {name} is empty")
    versions = decision_versions(members)
    return {"decision_cohort": name, "decision_roster": members, "decision_models": len(members),
            "decision_model_versions": versions, "roster_sha256": digest(versions)}
