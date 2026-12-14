"""scikit-learn random forest (CPU). Framework catalogue, not qualified in the release study."""

from __future__ import annotations

from decisionlift.models.predictors._catalogue import runtime
from decisionlift.models.predictors._spec import UNQUALIFIED, PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from sklearn import ensemble

    # Categorical columns arrive as training-vocabulary codes; missing values use the native
    # NaN support of scikit-learn forests.
    cls = getattr(ensemble, "RandomForest" + suffix)
    return cls(random_state=seed, n_jobs=settings["threads"], **params)


PREDICTOR = PredictorPlugin(
    name="random_forest",
    family="main",
    categories=None,
    cpu_only=True,
    order=102,
    builder=build,
    runtime_settings=runtime({"scikit-learn": "1.9.1"}),
    status=UNQUALIFIED,
    extra="evaluation",
)
