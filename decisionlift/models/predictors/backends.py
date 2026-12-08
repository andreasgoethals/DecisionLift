"""Lazy predictor backends and integrity checks shared by the built-in model plug-ins."""
from __future__ import annotations

import contextlib
import importlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.models.predictors.checkpoint_paths import checkpoint_path, verified_sha256

KUMO_RECIPE_COLUMNS = 500


def _checkpoint(settings, task):
    pin = settings.get("checkpoints", {}).get(task, {})
    if not pin.get("path") or not pin.get("sha256"):
        raise ValueError(f"A staged checkpoint path and SHA256 are required for {task}")
    path = checkpoint_path(pin["path"])
    if not path.is_file() or verified_sha256(path) != pin["sha256"]:
        raise ValueError("Checkpoint missing or SHA256 differs from the reviewed pin")
    return str(path)


def _verify_assets(settings):
    """Native-text encoders may open several cached files: every one needs a saved hash."""
    assets = settings.get("assets", [])
    if not assets:
        raise ValueError("Native-text checkpoint and encoder assets need explicit staged hashes")
    for pin in assets:
        if not pin.get("path") or not pin.get("sha256"):
            raise ValueError("Incomplete native-text asset pin")
        path = checkpoint_path(pin["path"])
        if not path.is_file() or verified_sha256(path) != pin["sha256"]:
            raise ValueError("Native-text asset is missing or differs from its reviewed hash")


def _limix_config(path):
    """Use the publisher's V2 recipe, rejecting retrieval/context selection."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    pipelines = value if isinstance(value, list) else value.get("pipelines", [])
    if not pipelines:
        raise ValueError("LimiX inference config must contain explicit pipelines")
    for pipeline in pipelines:
        if pipeline.get("retrieval_config", {}).get("use_retrieval", False):
            raise ValueError("LimiX retrieval would violate the all-training-rows protocol")
    if not isinstance(value, dict) or value.get("feature_encoder_mode") != "train_unknown_nan":
        raise ValueError("LimiX V2 requires training-only train_unknown_nan category encoding")
    if value.get("feature_view_strategy", "disabled") != "disabled":
        raise ValueError(
            "LimiX internal feature-view selection is outside the fixed-feature protocol"
        )
    return value


class LightGBMBackend:
    """LightGBM (CPU) with library defaults; native NaN and pandas-`category` handling.

    LightGBM rejects feature names with JSON special characters, so columns are renamed
    positionally (order and dtypes unchanged). `verbose=-1` only silences logging.
    """

    def __init__(self, task, settings, params):
        lightgbm = importlib.import_module("lightgbm")
        cls = lightgbm.LGBMRegressor if task == "regression" else lightgbm.LGBMClassifier
        self.model = cls(
            random_state=settings["seed"], n_jobs=settings["threads"], verbose=-1, **params
        )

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


class KumoBackend:
    """NVIDIA SDM adapter using all context rows and its default ensemble recipe.

    Explicitly loads a local checkpoint without Hub access. Regression uses the mean
    of its 999 predicted quantiles, a documented approximation to the predictive mean.

    The default recipe keeps at most 500 columns per estimator (``SelectColumns(500)``
    after category-count expansion), a recipe default rather than an architectural
    limit. Inputs of at most 500 expanded columns use the unmodified default recipe.
    Wider inputs (owner-approved 23 Nov 2026) get a copy of that recipe whose
    ``SelectColumns.max_columns`` equals the expanded width, as the publisher's own
    ``max_columns`` wrapper parameter does, so every estimator sees every column. The
    deviation is recorded as a ``kumo_max_columns_override`` fit warning.
    """

    def __init__(self, task, settings, categorical_columns=()):
        import sdm
        import torch

        self.torch, self.sdm = torch, sdm
        self.settings, self.task = settings, task
        self.categorical_columns = set(categorical_columns)
        torch.manual_seed(settings["seed"])
        kind = "regression" if task == "regression" else "classification"
        self.model = sdm.models.KumoTabular(
            task=kind,
            size=settings.get("size", "large"),
            pretrained=False,
            device=settings["device"],
        )
        state = torch.load(
            _checkpoint(settings, task), map_location=settings["device"], weights_only=True
        )
        self.model.models[sdm.Task(kind)].load_state_dict(state)
        self.model.eval()

    def _table(self, frame, target=False):
        stypes = {c: "categorical" if c in self.categorical_columns else "numerical" for c in frame}
        if target and self.task != "regression":
            stypes = {c: "categorical" for c in frame}
        return self.sdm.TableTensor.from_pandas(
            frame.reset_index(drop=True), stypes=stypes, device=self.settings["device"]
        )

    def _recipe(self, width):
        """None (the untouched default) up to 500 columns; otherwise a widened copy."""
        if width <= KUMO_RECIPE_COLUMNS:
            return None
        recipe = self.model.default_recipe()
        selectors = [
            p for p in recipe.features.modules()
            if isinstance(p, self.sdm.processing.SelectColumns)
        ]
        if len(selectors) != 1 or selectors[0].max_columns != KUMO_RECIPE_COLUMNS:
            raise ValueError("Kumo default recipe no longer has one SelectColumns(500); review the override")
        selectors[0].max_columns = width
        return recipe

    def fit(self, x, y):
        # AddCategoryCounts(min_cardinality=50) adds one column per categorical column whose
        # fitted vocabulary (missing excluded) exceeds 50 values.
        extra_counts = sum(x[c].nunique(dropna=True) > 50 for c in self.categorical_columns)
        width = int(x.shape[1] + extra_counts)
        self.recipe_ = self._recipe(width)
        self.max_columns_override_ = width if self.recipe_ is not None else None
        if self.recipe_ is not None:
            warnings.warn(
                f"kumo_max_columns_override={width}: SelectColumns(500) widened to all "
                f"{width} expanded columns per estimator",
                UserWarning,
                stacklevel=2,
            )
        targets = np.asarray(y)
        if self.task != "regression":
            self.classes_ = np.unique(targets)
        self.x_, self.y_ = (
            self._table(x),
            self._table(pd.DataFrame({"__target__": targets}), target=True),
        )
        # Encode the training context once (sdm ``fit``) and reuse it for every query
        # batch (``predict``). The uncached path (``context_cache: false``) recomputes the
        # identical query-free context for each batch of ``prediction_batch_size`` rows.
        self.cached_ = bool(self.settings.get("context_cache", True))
        if self.cached_:
            with self._precision():
                self.model.fit(
                    self.x_,
                    self.y_,
                    num_estimators=self.settings.get("num_estimators", 8),
                    generator=self._generator(),
                    **self._recipe_kwargs(),
                )
        return self

    def _generator(self):
        return self.torch.Generator(device=self.settings["device"]).manual_seed(self.settings["seed"])

    def _recipe_kwargs(self):
        # Nothing extra is passed for inputs within the default 500 columns.
        return {} if self.recipe_ is None else {"recipe": self.recipe_}

    def _precision(self):
        torch = self.torch
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode())
        stack.enter_context(
            torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=self.settings["device"].startswith("cuda"),
            )
        )
        return stack

    def _predict(self, x):
        # Batching queries leaves the complete training context intact.
        pieces = []
        batch = self.settings.get("prediction_batch_size", 256)
        if batch < 1:
            raise ValueError("Kumo prediction_batch_size must be positive")
        for start in range(0, len(x), batch):
            query = self._table(x.iloc[start : start + batch])
            with self._precision():
                if self.cached_:
                    out = self.model.predict(query)
                else:
                    out = self.model(
                        x_context=self.x_,
                        y_context=self.y_,
                        x_query=query,
                        num_estimators=self.settings.get("num_estimators", 8),
                        generator=self._generator(),
                        **self._recipe_kwargs(),
                    )
            values = out.numerical.float().cpu().numpy()
            if self.task != "regression":
                names = list(out.columns[self.sdm.Stype.numerical])
                expected = [str(label) for label in self.classes_]
                if len(names) != len(expected) or set(names) != set(expected):
                    raise ValueError("Kumo returned a different class vocabulary from its training table")
                values = values[:, [names.index(label) for label in expected]]
            pieces.append(values)
        return np.concatenate(pieces)

    def predict_proba(self, x):
        if self.task == "regression":
            raise AttributeError("Kumo regression has no class probabilities")
        return self._predict(x) if len(x) else np.empty((0, len(self.classes_)))

    def predict(self, x):
        if not len(x):
            return np.empty(0, dtype=float if self.task == "regression" else self.classes_.dtype)
        values = self._predict(x)
        if self.task == "regression":
            return values.mean(axis=1)
        return self.classes_[values.argmax(axis=1)]
