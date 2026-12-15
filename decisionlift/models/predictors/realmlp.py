"""RealMLP-TD (pytabkit). Framework catalogue, not qualified in the release study.

pytabkit holds out part of each training partition internally for early stopping and
model selection; that is the publisher's default recipe.
"""

from __future__ import annotations

from decisionlift.models.predictors._catalogue import pytabkit_estimator, runtime
from decisionlift.models.predictors._spec import UNQUALIFIED, PredictorPlugin


def build(task, settings, encoder, n_train):
    return pytabkit_estimator("RealMLP_TD", task, settings)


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
