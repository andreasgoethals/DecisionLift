"""Numerical scaling for the regularized B5 regression fits."""

import numpy as np
from sklearn.preprocessing import StandardScaler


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
