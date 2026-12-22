"""Numerical scaling for the regularized B5 regression fits."""

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class RidgeScaler(StandardScaler):
    """Keep unit scale for coordinates with at most float64 roundoff variance.

    With repeated text, a centered embedding can have lower rank than the requested
    PCA width. These directions can have tiny nonzero training scores and ordinary
    held-out scores. Dividing by the former defeats even a ridge penalty. Fit the
    guard on the imputed training matrix and retain every column in the transform.
    """

    def fit(self, X, y=None, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        self.unit_scale_ = self.var_ <= np.finfo(np.float64).eps
        self.scale_[self.unit_scale_] = 1.0
        return self


class TrainingRangeRidgeScaler(RidgeScaler):
    """Prevent extrapolation beyond the imputed numeric inputs seen in this fit.

    A probability can vary genuinely but very little in a small training set.
    A new value may then be thousands of training standard deviations away.
    Compute a separate range per coordinate, using only the sampled training
    matrix. The transformation leaves training rows and target values intact.
    """

    def fit(self, X, y=None, sample_weight=None):
        super().fit(X, y, sample_weight=sample_weight)
        values = np.asarray(X)
        self.input_min_ = values.min(axis=0)
        self.input_max_ = values.max(axis=0)
        return self

    def transform(self, X, copy=None):
        check_is_fitted(self, ("input_min_", "input_max_"))
        values = np.asarray(X)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("Numeric inputs differ from the fitted B5 columns")
        if not np.isfinite(values).all():
            raise ValueError("Expected finite imputed B5 inputs")
        bounded = np.clip(values, self.input_min_, self.input_max_)
        return super().transform(bounded, copy=False)
