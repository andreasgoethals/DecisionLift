"""TabM-D (pytabkit). Framework catalogue, not qualified in the release study.

The study excluded TabM (`config/B/B1.yaml` `excluded_models`); this registration only makes
it available to framework users. pytabkit holds out part of each training partition
internally for early stopping; that is the publisher's default recipe.
"""

from __future__ import annotations

from decisionlift.models.predictors._catalogue import pytabkit_estimator, runtime
from decisionlift.models.predictors._spec import UNQUALIFIED, PredictorPlugin


def build(task, settings, encoder, n_train):
    return pytabkit_estimator("TabM_D", task, settings)


PREDICTOR = PredictorPlugin(
    name="tabm",
    family="main",
    categories="dtype",
    cpu_only=False,
    order=105,
    builder=build,
    runtime_settings=runtime({"pytabkit": "1.8.0", "torch": "2.12.1"}, device="cuda"),
    status=UNQUALIFIED,
    extra="catalogue-pytabkit",
)
