"""The representation components an evaluation plans over, selected by capability.

Evaluations never name components. B2 plans every zero-shot embedder; B3 plans every
label-trained representation component (encoder, embedder or decision model declaring
`training: label_trained`), fitted inside each outer training partition through `fit`; B1
reads zero-shot decision models (`design.decision_providers`). A future hidden-state wrapper
registered as an embedder enters B2, and a LoRA/head-adapted decision model enters B3, without
editing evaluation code. With the release registries the plan equals the one the reviewed
configs list (`embedding_models.yaml`, `config/B/B3.yaml` `encoders`), so every recorded
identity is kept.
"""

from __future__ import annotations

from decisionlift.core import registry

#: The reference representation of the decision + embedding / decision + label-trained arms.
COMBINATION = {"pca_scope": "per_column", "pca_components": 32}
#: Kinds whose plug-ins can be label-trained text representations (B3), in planning order.
LABEL_TRAINED_KINDS = ("encoders", "embedders", "decision")


def dataset_scope(cohort: str) -> tuple[str, ...]:
    """Resolve the dataset membership of either a registered campaign or the pinned release."""
    if cohort == "registered":
        return tuple(registry.datasets(selected=True))
    from decisionlift import suites

    return tuple(suites.load().datasets)


def analysis_entries(cfg: dict, cohort: str | None = None, catalog: dict | None = None) -> list[dict]:
    """Configured catalogue entries within the cohort's dataset membership (as `benchmark_plan`).

    A configuration's exclusion list alone would admit any dataset registered later; analyses
    of the release therefore stay within its pinned datasets, and `registered` within the
    selected registered datasets.
    """
    from decisionlift.evaluations.common.design import cohort_name

    scope = set(dataset_scope(cohort_name(cohort)))
    entries = registry.selected_entries(catalog or registry.load_catalog(), cfg)
    return [entry for entry in entries if entry["id"] in scope]


def representation_scope(cohort: str) -> tuple[list[str], list[str]]:
    """Match the two lists consumed by a campaign, its preflight and its acceptance check."""
    frozen, trained = embedders(), label_trained_encoders()
    if cohort == "registered":
        return frozen, trained
    from decisionlift.core.utils.config import load_yaml

    release_frozen, release_trained = (list(load_yaml(phase)["encoders"]) for phase in ("B2", "B3"))
    if not set(release_frozen) <= set(frozen) or not set(release_trained) <= set(trained):
        raise ValueError("The release requires an unregistered encoder")
    return release_frozen, release_trained


def embedders() -> list[str]:
    """Every zero-shot embedder, in declared order (B2, B3 probes, B0 contracts)."""
    return list(registry.select("embedders", training="zero_shot"))


def frozen_encoders(configured, cohort=None) -> list[str]:
    """The frozen embedders of an evaluation: its configured list in a release cohort, every
    zero-shot embedder (built in or plug-in, declared order) in the `registered` cohort."""
    from decisionlift.evaluations.common.design import cohort_name

    if cohort_name(cohort) == "registered":
        return embedders()
    return list(configured)


def representation_width(name: str, dataset_id: str | None = None) -> int:
    """Number of output coordinates per text field before fold-fitted PCA."""
    plugin = registry.component(name, *LABEL_TRAINED_KINDS)
    width_for = getattr(plugin, "output_dimension", None)
    if dataset_id is not None and callable(width_for):
        width = width_for(dataset_id)
    else:
        width = getattr(plugin, "dimension", None)
    if type(width) is not int or width < 1:
        raise ValueError(f"{name} must return a positive integer vector dimension for {dataset_id!r}")
    return width


def label_trained_encoders() -> list[str]:
    """Every label-trained representation component, in declared order (B3)."""
    return list(registry.select(*LABEL_TRAINED_KINDS, training="label_trained"))


def label_trained_encoder(name: str):
    """The plug-in that fits, reads and applies one label-trained component's fold bundles."""
    return registry.component(name, *LABEL_TRAINED_KINDS)
