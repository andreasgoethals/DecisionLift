"""The predictor plug-in record shared by every module in `decisionlift/models/predictors/`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any, ClassVar


@dataclass(frozen=True)
class PredictorPlugin:
    """One predictor: metadata plus its builder (`build(task, settings, encoder, n_train)`).

    `family`: main (structured inputs) or text (raw text,
    end-to-end). `categories`: how categorical columns reach it, `dtype` (pandas category,
    training-fold vocabulary) or `strings` (typed JSON); None for text systems.
    `weight_license`: the licence of downloaded weights that are not under an OSI-approved
    licence (None: OSI-licensed or no pretrained weights; "unverified": not yet checked).
    It is metadata only and does not enter `revision`.
    """

    name: str
    family: str
    categories: str | None
    cpu_only: bool
    order: int
    builder: Callable[..., Any]
    max_classes: int | None = None
    release_revision: str | None = None
    runtime_settings: dict | None = None
    weight_license: str | None = None
    #: Capability flags (`decisionlift.core.capabilities`): every predictor and native system
    #: runs locally and is fitted on the training labels of each fold (through `build`).
    access: ClassVar[str] = "open_weight"
    training: ClassVar[str] = "label_trained"

    @cached_property
    def revision(self) -> str:
        """Identify the estimator and its pinned runtime recipe independently of its folds."""
        if self.release_revision:
            return self.release_revision
        from decisionlift.core.provenance import config_version
        from decisionlift.core.utils.config import load_yaml
        from decisionlift.core.utils.serialization import digest

        entry = study_catalog().get(self.name, {}) if self.runtime_settings else (
            load_yaml("B1/models")["models"].get(self.name, {}))
        runtime = entry.get("runtime")
        if not entry and self.runtime_settings:
            import inspect
            from pathlib import Path
            from decisionlift.core.provenance import source_hash

            # A package list alone cannot identify two different estimators.
            if not inspect.isfunction(self.builder) or "<" in self.builder.__qualname__:
                return ""  # Dynamic builders must supply an explicit release_revision.
            source = inspect.getsourcefile(self.builder)
            if not source or not Path(source).is_file():
                return ""
            return digest({"contract": "decisionlift.external_predictor.v1", "model": self.name,
                           "builder": self.builder.__qualname__, "source": source_hash(Path(source)),
                           "family": self.family, "categories": self.categories,
                           "max_classes": self.max_classes, "runtime": self.runtime_settings})
        if not runtime:
            return ""
        return digest({"contract": "decisionlift.predictor.v1", "model": self.name,
                       "recipe_version": config_version("B1/models"), "family": self.family, "categories": self.categories,
                       "max_classes": self.max_classes, "runtime": runtime,
                       "sources": entry.get("asset_sources", [])})

    def build(self, task, settings, encoder, n_train):
        return self.builder(task, settings, encoder, n_train)


def study_catalog() -> dict:
    """The study's predictor catalogue (`B1/models`); empty outside a study checkout, where an
    external predictor is identified and run from its own `runtime_settings`."""
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.core.utils.paths import StudyConfigurationMissing

    try:
        return load_yaml("B1/models")["models"]
    except StudyConfigurationMissing:
        return {}


def common(task, settings):
    """`(classification, suffix, seed, device, params)` exactly as every builder reads them."""
    import copy

    classification = task != "regression"
    suffix = "Classifier" if classification else "Regressor"
    return classification, suffix, settings["seed"], settings["device"], copy.deepcopy(settings.get("parameters", {}))
