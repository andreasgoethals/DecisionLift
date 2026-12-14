"""RealMLP-TD (pytabkit). Framework catalogue, not qualified in the release study.

pytabkit holds out part of each training partition internally for early stopping and
model selection; that is the publisher's default recipe.
"""

from __future__ import annotations

import importlib

from decisionlift.models.predictors._catalogue import runtime
from decisionlift.models.predictors._spec import UNQUALIFIED, PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    cls = getattr(importlib.import_module("pytabkit"), "RealMLP_TD_" + suffix)
    return cls(device=device, random_state=seed, n_threads=settings["threads"], verbosity=0, **params)


PREDICTOR = PredictorPlugin(
    name="realmlp",
    family="main",
    categories="dtype",
    cpu_only=False,
    order=104,
    builder=build,
    runtime_settings=runtime({"pytabkit": "1.8.0", "torch": "2.12.1"}, device="cuda"),
    status=UNQUALIFIED,
    extra="catalogue-pytabkit",
)
