"""Shared recipe and thin backends of the framework-catalogue predictors.

Catalogue predictors (`PredictorPlugin.status == UNQUALIFIED`) are registered for other
researchers. They are not members of the release study, carry no B0 evidence and declare their
own `runtime_settings`, so they never enter the study catalogue (`config/B/B1.yaml`
`sections.models`) or any release identity. Optional packages are imported only inside a build.
"""

from __future__ import annotations

import importlib

import numpy as np

from decisionlift.models.predictors._spec import CATALOGUE_SEED


def runtime(packages: dict[str, str], *, device: str = "cpu", **extra) -> dict:
    """Library defaults with an explicit seed, device and thread count (no tuning)."""
    return {"packages": dict(packages), "seed": CATALOGUE_SEED, "device": device, "threads": 8,
            "parameters": {}, "checkpoints": {}, **extra}


class PositionalFrame:
    """Rename columns positionally (order and dtypes unchanged) before a publisher estimator.

    XGBoost rejects feature names containing `[`, `]` or `<`, which JSON-derived column names
    can contain; the same positional renaming is used for LightGBM.
    """

    def __init__(self, model):
        self.model = model

    @staticmethod
    def _frame(x):
        frame = x.copy()
        frame.columns = [f"f{i:05d}" for i in range(frame.shape[1])]
        return frame

    def fit(self, x, y):
        self.model.fit(self._frame(x), np.asarray(y))
        if hasattr(self.model, "classes_"):
            self.classes_ = self.model.classes_
        return self

    def predict(self, x):
        return self.model.predict(self._frame(x))

    def predict_proba(self, x):
        return self.model.predict_proba(self._frame(x))


class TabDPTBackend:
    """TabDPT on float arrays (categorical columns as training-vocabulary codes, missing NaN).

    The publisher's estimator mean-imputes, scales and, above its feature limit, PCA-projects
    the inputs; that reduction is publisher behaviour, documented here and never applied by
    DecisionLift. The weights are read only from a staged, SHA-256-pinned checkpoint.
    """

    def __init__(self, task, settings, params, checkpoint):
        module = importlib.import_module("tabdpt")
        self.classification = task != "regression"
        cls = module.TabDPTClassifier if self.classification else module.TabDPTRegressor
        self.seed = settings["seed"]
        self.model = cls(device=settings["device"], model_weight_path=checkpoint, verbose=False, **params)

    def fit(self, x, y):
        y = np.asarray(y)
        if self.classification:
            self.classes_ = np.unique(y)
        self.model.fit(np.asarray(x, dtype=float), y)
        return self

    def predict_proba(self, x):
        return np.asarray(self.model.predict_proba(np.asarray(x, dtype=float), seed=self.seed))

    def predict(self, x):
        if self.classification:
            return self.classes_[self.predict_proba(x).argmax(axis=1)]
        return np.asarray(self.model.predict(np.asarray(x, dtype=float), seed=self.seed))
