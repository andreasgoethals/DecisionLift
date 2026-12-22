"""Least squares, B5 ridge regression and L2 logistic regression (CPU)."""

from __future__ import annotations

from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    scaler = StandardScaler()
    if "b5_regression" in settings:
        from decisionlift.models.predictors._ridge import RidgeScaler, TrainingRangeRidgeScaler

        recipe = settings["b5_regression"]
        ridge = {
            "estimator": "ridge", "alpha": 1.0, "solver": "lsqr", "tol": 1e-8,
            "variance_guard": "float64_epsilon",
        }
        if classification or params or recipe not in (ridge, ridge | {"input_guard": "training_range"}):
            raise ValueError("Invalid B5 ridge regression settings")
        estimator = Ridge(alpha=recipe["alpha"], solver=recipe["solver"], tol=recipe["tol"])
        scaler = TrainingRangeRidgeScaler() if "input_guard" in recipe else RidgeScaler()
    elif classification:
        estimator = LogisticRegression(random_state=seed, **params)
    else:
        estimator = LinearRegression(**params)

    numeric = encoder.numeric_ or (
        [] if encoder.categorical_ else ["__constant_no_non_text_features__"]
    )
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(SimpleImputer(keep_empty_features=True), scaler),
                numeric,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), encoder.categorical_),
        ]
    )
    return make_pipeline(preprocessor, estimator)


PREDICTOR = PredictorPlugin(
    name="linear",
    family="main",
    categories="strings",
    cpu_only=True,
    order=6,
    builder=build,
)
