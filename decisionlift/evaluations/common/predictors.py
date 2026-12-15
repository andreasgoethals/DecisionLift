"""Lazy, offline predictor adapters. Importing this module never loads model weights.

The factory requires explicit execution permission. Checkpoints and publisher runtimes
must be staged/verified first. Package defaults are retained except resource/seed settings
and the documented changes that prevent hidden row/feature subsampling.
"""

from __future__ import annotations

import copy
import importlib
import importlib.metadata
import json
import os

import numpy as np
import pandas as pd

from decisionlift.core import platform as _platform
from decisionlift.core import registry
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import canonical_json, digest, scalar
from decisionlift.models.predictors.backends import (
    KUMO_RECIPE_COLUMNS as KUMO_RECIPE_COLUMNS,
)
from decisionlift.models.predictors.backends import (
    KumoBackend as KumoBackend,
)
from decisionlift.models.predictors.backends import (
    LightGBMBackend as LightGBMBackend,
)
from decisionlift.models.predictors.backends import (
    _checkpoint as _checkpoint,
)
from decisionlift.models.predictors.backends import (
    _limix_config as _limix_config,
)
from decisionlift.models.predictors.backends import (
    _verify_assets as _verify_assets,
)

# These historical attributes remain available to callers that import a tuple.
# Resolve them after registry discovery, including plug-ins installed at runtime.
_PREDICTOR_GROUPS = {
    "MAIN_MODELS": ("family", "main"), "TEXT_MODELS": ("family", "text"),
    "CATEGORY_DTYPE_MODELS": ("categories", "dtype"), "STRING_CATEGORY_MODELS": ("categories", "strings"),
    "CPU_ONLY_MODELS": ("cpu_only", True),
}


def __getattr__(name: str) -> tuple[str, ...]:
    if name not in _PREDICTOR_GROUPS:
        raise AttributeError(name)
    field, value = _PREDICTOR_GROUPS[name]
    return tuple(key for key, plugin in registry.predictors().items() if getattr(plugin, field, None) == value)


def predictor_runtime_settings(model: str, catalog: dict | None = None) -> dict:
    """Copy the caller’s configured recipe, or the plug-in recipe for an external predictor."""
    if catalog is None:
        from decisionlift.core.utils.config import load_yaml
        from decisionlift.core.utils.paths import StudyConfigurationMissing

        try:
            catalog = load_yaml("B1/models")["models"]
        except StudyConfigurationMissing:
            # Outside a study checkout only a plug-in's own recipe can identify its runtime.
            if getattr(registry.predictor(model), "runtime_settings", None) is None:
                raise
            catalog = {}
    declared = catalog.get(model)
    if declared is None:
        runtime = getattr(registry.predictor(model), "runtime_settings", None)
    else:
        runtime = declared["runtime"]
    if not isinstance(runtime, dict) or not runtime.get("packages"):
        raise ValueError(f"{model} must declare pinned runtime_settings for a benchmark fit")
    if type(runtime.get("threads")) is not int or runtime["threads"] < 1:
        raise ValueError(f"{model} must declare a positive runtime thread count")
    return copy.deepcopy(runtime)


def predictor_settings_identity(settings):
    """Keep predictor/checkpoint identity independent of its diagnostic output folder."""
    from decisionlift.evaluations.common.cohorts import scientific_settings

    return digest(scientific_settings(settings))


# Exact Python types whose equal values always share one typed JSON (unlike 0.0 and -0.0).
_MEMO_TYPES = (str, bool, int, type(None))


def _typed_json(missing_as_none=False):
    """A function returning `canonical_json(scalar(v))` (None for missing `v` if
    `missing_as_none`), computed once per distinct (type, value) of the exact types above."""
    memo = {}

    def convert(v):
        kind = type(v)
        if kind in _MEMO_TYPES:
            key = (kind, v)
            if key not in memo:
                memo[key] = None if missing_as_none and pd.isna(v) else canonical_json(scalar(v))
            return memo[key]
        return None if missing_as_none and pd.isna(v) else canonical_json(scalar(v))

    return convert


class FoldInput:
    """Train-only category vocabulary; no target encoding or text detection.

    Official text selection happens before this adapter. Missing numeric values stay
    NaN here; estimators that need imputation fit that imputer on their own training fold.
    """

    def fit(self, x):
        self.columns_ = list(x.columns)
        # ISO dates are measurements, not nominal identifiers. Recognition uses only
        # this training partition; the same fixed conversion applies to unseen dates.
        self.datetime_ = [c for c in x if _is_datetime_column(x[c])]
        self.numeric_ = [
            c
            for c in x
            if c in self.datetime_
            or (
                pd.api.types.is_numeric_dtype(x[c])
                and not isinstance(x[c].dtype, pd.CategoricalDtype)
            )
        ]
        self.categorical_ = [c for c in x if c not in self.numeric_]
        convert = _typed_json()
        self.vocabulary_ = {
            c: {
                v: i
                for i, v in enumerate(sorted({convert(v) for v in x[c].dropna()}))
            }
            for c in self.categorical_
        }
        return self

    def transform(self, x, *, strings=False, categories=False):
        """Numeric columns as float (datetime -> seconds, +/-inf -> NaN); categorical columns as
        float codes (default), typed-JSON strings (`strings`) or pandas `category` dtype whose
        categories are the training vocabulary (`categories`). Unseen values become missing in
        the coded and category modes. String mode retains their typed values."""
        if strings and categories:
            raise ValueError("Choose one categorical representation")
        if list(x.columns) != self.columns_:
            raise ValueError("Predictor input column order/schema changed")
        out = pd.DataFrame(index=x.index)
        for c in self.columns_:
            if c in self.datetime_:
                parsed = pd.to_datetime(x[c], format="ISO8601", utc=True, errors="coerce")
                out[c] = parsed.dt.as_unit("ns").astype("int64").astype(float) / 1e9
                out.loc[parsed.isna(), c] = np.nan
            elif c in self.numeric_:
                out[c] = pd.to_numeric(x[c], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                out[c] = out[c].replace([np.inf, -np.inf], np.nan)
            elif strings:
                # Typed JSON preserves the distinction between literal strings and missingness.
                out[c] = x[c].map(_typed_json())
            elif categories:
                vocabulary = list(self.vocabulary_[c])
                values = x[c].map(_typed_json(missing_as_none=True))
                out[c] = pd.Categorical(
                    values.where(values.isin(vocabulary)), categories=vocabulary
                )
            else:
                convert = _typed_json()
                out[c] = (
                    x[c]
                    .map(
                        lambda v, column=c, convert=convert: self.vocabulary_[column].get(
                            convert(v), np.nan
                        )
                    )
                    .astype(float)
                )
        # Intercept-only fallback for a dataset with no non-text columns.
        if not len(out.columns):
            out["__constant_no_non_text_features__"] = 0.0
        return out


def _is_datetime_column(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return False
    values = series.dropna()
    if values.empty or not values.map(lambda v: isinstance(v, str)).all():
        return False
    # Do not reinterpret categorical year codes, ambiguous locale dates or arbitrary text.
    if not values.str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])").all():
        return False
    return bool(pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce").notna().all())



def verify_runtime(settings):
    """Verify installed distributions without importing heavy dependencies."""
    if not settings.get("packages"):
        raise ValueError("Explicit installed-package pins are required")
    verified = {}
    for package, expected in settings.get("packages", {}).items():
        distribution = importlib.metadata.distribution(package)
        if expected.startswith("git:"):
            direct = json.loads(distribution.read_text("direct_url.json") or "{}")
            actual = direct.get("vcs_info", {}).get("commit_id")
            if actual != expected[4:]:
                raise ValueError(f"{package}: expected source commit {expected[4:]}")
        elif distribution.version != expected:
            raise ValueError(f"{package}: expected {expected}, installed {distribution.version}")
        verified[package] = distribution.version
    return verified




def _backend(model_id, task, settings, encoder, n_train):
    """Verified public interfaces; optional modules are imported only inside this function."""
    from decisionlift.core import registry

    return registry.predictor(model_id).build(task, settings, encoder, n_train)




class PredictorAdapter:
    """Fresh instance per inner/outer fit; explicit class mapping and row-count checks."""

    def __init__(self, model_id, metadata, settings, *, backend_loader=_backend):
        self.model_id, self.metadata = model_id, metadata
        self.settings, self.backend_loader = copy.deepcopy(settings), backend_loader

    def fit(self, x, y):
        if len(x) != len(y) or self.metadata.target in x:
            raise ValueError("Targets must be separate and rows aligned")
        from decisionlift.core.class_support import unsupported_classes

        reason = unsupported_classes(self.model_id, self.metadata.task_type, len(self.metadata.classes))
        if reason:
            raise ValueError(reason)
        if registry.predictor(self.model_id).family == "main" and set(x.columns) & set(self.metadata.text_columns):
            raise ValueError("Original text cannot enter a numeric feature arm")
        self.encoder_ = FoldInput().fit(x)
        self.encoder_.text_columns_ = list(self.metadata.text_columns)
        task = self.metadata.task_type
        self.classes_ = np.asarray(self.metadata.classes, dtype=object)
        if task == "regression":
            encoded_y = y.to_numpy(dtype=float)
        else:
            mapping = {canonical_json(c): i for i, c in enumerate(self.metadata.classes)}
            convert = _typed_json()
            encoded_y = np.array([mapping[convert(v)] for v in y])
            if set(encoded_y) != set(range(len(mapping))):
                raise ValueError("Every class must be present in this training partition")
        self.model_ = self.backend_loader(self.model_id, task, self.settings, self.encoder_, len(x))
        converted = self._input(x)
        self.output_feature_count_ = converted.shape[1]
        if self.model_id == "limix_2":
            self.train_x_, self.train_y_ = converted.to_numpy(), encoded_y
        else:
            # Preserve source row alignment, especially for native-text models using pd.concat.
            labels = pd.Series(
                y.to_numpy() if registry.predictor(self.model_id).family == "text" else encoded_y,
                index=converted.index,
                name=y.name,
            )
            self.model_.fit(converted, labels)
        self.n_training_rows_ = len(x)
        return self

    def _input(self, x):
        if registry.predictor(self.model_id).family == "text":
            if list(x.columns) != self.encoder_.columns_:
                raise ValueError("Original feature schema changed")
            return x.copy()
        return self.encoder_.transform(
            x,
            strings=registry.predictor(self.model_id).categories == "strings",
            categories=registry.predictor(self.model_id).categories == "dtype",
        )

    def _limix(self, x):
        return np.asarray(
            self.model_.predict(
                self.train_x_,
                self.train_y_,
                self._input(x).to_numpy(),
                task_type="Regression"
                if self.metadata.task_type == "regression"
                else "Classification",
            )
        )

    def close(self):
        backend = getattr(self, "model_", None)
        cleanup = getattr(backend, "_decisionlift_close_workspace", None) or getattr(backend, "close", None)
        if callable(cleanup):
            cleanup()

    def predict(self, x):
        """Regression values, or labels from `classes_` (never the backend's integer codes)."""
        if self.model_id != "limix_2":
            output = self.model_.predict(self._input(x))
            if self.metadata.task_type == "regression" or registry.predictor(self.model_id).family == "text":
                return output
            # Numeric-arm backends were fitted on codes 0..K-1 in the declared class order;
            # some (CatBoost) return them as an (n, 1) column.
            codes = np.asarray(output).reshape(-1)
            if len(codes) != len(x) or not np.isin(codes, np.arange(len(self.classes_))).all():
                raise ValueError("Backend predicted a code outside the encoded class vocabulary")
            return self.classes_[codes.astype(int)]
        if self.metadata.task_type == "regression":
            return self._limix(x).reshape(-1)
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

    def predict_proba(self, x):
        if self.model_id == "limix_2":
            if self.metadata.task_type == "regression":
                raise ValueError("A regression model cannot return class probabilities")
            # LimiX receives integer labels 0..K-1 in the declared class order.
            values = self._limix(x)
            if (values.shape != (len(x), len(self.classes_)) or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1)) or not np.allclose(values.sum(axis=1), 1, atol=1e-5, rtol=0)):
                raise ValueError("LimiX returned invalid probabilities for the declared classes")
            return values
        output = np.asarray(self.model_.predict_proba(self._input(x)))
        if registry.predictor(self.model_id).family == "text":
            order = [canonical_json(scalar(v)) for v in self.model_.classes_]
            wanted = [canonical_json(v) for v in self.metadata.classes]
            if set(order) != set(wanted):
                raise ValueError("Native-text backend class vocabulary changed")
            return output[:, [order.index(v) for v in wanted]]
        order = list(self.model_.classes_)
        if set(order) != set(range(len(self.classes_))):
            raise ValueError("Backend probability vocabulary differs from the encoded target")
        return output[:, [order.index(i) for i in range(len(order))]]


def estimator_factory(model_id, metadata, settings, *, allow_model_runs=False):
    if allow_model_runs is not True:
        raise RuntimeError("Predictor execution is disabled")
    if paths.on_cluster() and not _platform.job_context()["job_id"]:
        raise RuntimeError("Predictor execution on a cluster requires a compute allocation")
    if settings.get("device", "cpu").startswith("cuda"):
        from decisionlift.core.platform import validate_accelerator

        validate_accelerator()
    registry.predictor(model_id)  # Validate the selected component before touching its runtime.
    verify_runtime(settings)
    # All model downloads are a separate explicit staging step, never CV side effects.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(paths.checkpoints_dir("huggingface"))
    os.environ["HF_HUB_CACHE"] = str(paths.checkpoints_dir("huggingface", "hub"))
    os.environ["HF_XET_CACHE"] = str(paths.checkpoints_dir("huggingface", "xet"))
    os.environ["TORCH_HOME"] = str(paths.checkpoints_dir("torch"))
    return lambda: PredictorAdapter(model_id, metadata, settings)
