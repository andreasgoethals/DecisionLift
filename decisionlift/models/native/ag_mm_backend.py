"""Single fixed AutoGluon-Multimodal reference; no HPO or outer-test validation.

Publisher API: AutoGluon 1.6.1 MultiModalPredictor. The runtime and all encoder
files must be staged before this lazy adapter is constructed. Real compatibility
is established by B0, not by the offline adapter tests.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.core import platform as _platform
from decisionlift.core.utils.serialization import canonical_json, scalar
from decisionlift.models.predictors.checkpoint_paths import checkpoint_path


class AutoMMBackend:
    def __init__(self, task, settings, encoder):
        from autogluon.multimodal import MultiModalPredictor

        self.task, self.settings, self.encoder = task, settings, encoder
        if settings.get("parameters"):
            raise ValueError("AG-MM uses one fixed recipe; review parameter overrides explicitly")
        checkpoint = settings.get("text_checkpoint_path")
        if not checkpoint:
            raise ValueError("AG-MM needs a staged text_checkpoint_path and hashed encoder assets")
        checkpoint = checkpoint_path(checkpoint)
        if not checkpoint.is_dir():
            raise ValueError("AG-MM text checkpoint directory is missing")
        # Refuse a supplied path outside the hash-reviewed asset tree.
        assets = []
        for pin in settings["assets"]:
            assets.append(checkpoint_path(pin["path"]))
        files = {p.resolve() for p in checkpoint.rglob("*") if p.is_file()}
        if not files or not files.issubset({p.resolve() for p in assets}):
            raise ValueError("Every AG-MM encoder file needs an explicit reviewed hash")
        self.column_types = {
            c: "text"
            if c in encoder.text_columns_
            else "numerical"
            if c in encoder.numeric_
            else "categorical"
            for c in encoder.columns_
        }
        self.label = "__jevpfn_agmm_target__"
        while self.label in encoder.columns_:
            self.label += "_"
        # Intermediate fine-tuning checkpoints are ephemeral, not thousands of
        # permanent PROJECT files. Predictions/metrics use the common result store.
        scratch = _platform.temporary_directory()
        self.workspace = tempfile.TemporaryDirectory(prefix="decisionlift-agmm-", dir=scratch)
        try:
            self.model = MultiModalPredictor(
                label=self.label,
                eval_metric={"binary_classification": "roc_auc",
                             "multiclass_classification": "roc_auc_ovr",
                             "regression": "r2"}[task],
                problem_type={
                    "binary_classification": "binary",
                    "multiclass_classification": "multiclass",
                    "regression": "regression",
                }[task],
                presets="medium_quality",
                use_ensemble=False,
                path=str(Path(self.workspace.name) / "fit"),
                verbosity=2,
                hyperparameters={
                    "model.names": ["hf_text", "numerical_mlp", "categorical_mlp", "fusion_mlp"],
                    "model.hf_text.checkpoint_name": str(checkpoint),
                    "env.num_gpus": 1 if settings["device"].startswith("cuda") else 0,
                    "env.num_workers": settings["threads"],
                },
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        self.workspace.cleanup()

    def _frame(self, x):
        if list(x.columns) != self.encoder.columns_:
            raise ValueError("AG-MM input schema changed")
        frame = x.copy()
        for column, kind in self.column_types.items():
            if kind == "text":
                frame[column] = frame[column].fillna("").astype(str)
            elif column in self.encoder.datetime_:
                parsed = pd.to_datetime(frame[column], format="ISO8601", utc=True, errors="coerce")
                frame[column] = parsed.dt.as_unit("ns").astype("int64").astype(float) / 1e9
                frame.loc[parsed.isna(), column] = np.nan
        return frame

    def fit(self, x, y):
        frame = self._frame(x)
        frame[self.label] = np.asarray(y)
        self.model.fit(
            train_data=frame,
            tuning_data=None,  # Internal validation uses only this training partition.
            column_types={
                **self.column_types,
                self.label: "numerical" if self.task == "regression" else "categorical",
            },
            seed=self.settings["seed"],
            time_limit=None,
            hyperparameter_tune_kwargs=None,
            standalone=False,
            clean_ckpts=True,
        )
        if self.task != "regression":
            self.classes_ = np.asarray(self.model.class_labels, dtype=object)
        return self

    def predict_proba(self, x):
        if getattr(self, "task", None) == "regression":
            raise AttributeError("Regression has no class probabilities")
        values = self.model.predict_proba(self._frame(x), as_pandas=True, as_multiclass=True)
        labels = [canonical_json(scalar(label)) for label in values.columns]
        wanted = [canonical_json(scalar(label)) for label in self.classes_]
        if (len(labels) != len(set(labels)) or len(wanted) != len(set(wanted))
                or set(labels) != set(wanted)):
            raise ValueError("AG-MM probability class vocabulary changed")
        if not values.index.equals(x.index):
            raise ValueError("AG-MM probability rows differ from the requested observations")
        # Boolean class labels are a mask to .loc. Align typed labels by integer position.
        probabilities = values.iloc[:, [labels.index(label) for label in wanted]].to_numpy(dtype=float)
        if (not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
                or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-5)):
            raise ValueError("AG-MM returned invalid class probabilities")
        return probabilities

    def predict(self, x):
        return np.asarray(self.model.predict(self._frame(x), as_pandas=False))
