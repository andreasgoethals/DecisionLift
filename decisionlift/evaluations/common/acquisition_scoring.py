"""Whole-fold scores for mixtures of two paired, already fitted predictors."""
from __future__ import annotations

from numbers import Integral

import numpy as np

from decisionlift.evaluations.common.metrics import observed_log_losses


class _RankPairs:
    """Pre-sort both possible negative scores once for exact tie-aware ROC-AUC."""

    def __init__(self, positive, baseline, augmented):
        self.pos = np.flatnonzero(positive)
        neg = np.flatnonzero(~positive)
        scores = np.concatenate((baseline[neg], augmented[neg]))
        order = np.argsort(scores)
        self.negative_rows = neg[order % len(neg)]
        self.from_base = order < len(neg)
        candidates = np.stack((baseline[self.pos], augmented[self.pos]))
        ordered = scores[order]
        self.left = np.searchsorted(ordered, candidates, side="left")
        right = np.searchsorted(ordered, candidates, side="right")
        self.right = right if np.any(self.left != right) else None
        self.pairs = len(self.pos) * len(neg)

    def auc(self, masks):
        # For each negative, exactly one of its two entries contributes. Prefix
        # counts at a positive's left/right insertion points count strict wins
        # and wins including ties. Their average gives each tie half a win.
        chosen = masks[:, self.negative_rows] ^ self.from_base
        counts = np.empty((len(masks), chosen.shape[1] + 1), dtype=np.int32)
        counts[:, 0] = 0
        np.cumsum(chosen, axis=1, dtype=np.int32, out=counts[:, 1:])
        before, after = self.left
        plain, added = counts[:, before], counts[:, after]
        if self.right is not None:
            before, after = self.right
            plain += counts[:, before]
            added += counts[:, after]
        credits = np.where(masks[:, self.pos], added, plain)
        return credits.sum(axis=1, dtype=np.int64) / (self.pairs * (2 if self.right is not None else 1))


class FoldScorer:
    """Score paired predictions in the frozen test-row order.

    Classification uses zero-based class indices and two (rows, classes)
    probability matrices. Pass the binary positive class's index explicitly
    when it differs from 1. Regression uses vectors and a training target
    variance. Neither metric nor outcome is available to the policy.
    """

    def __init__(self, y_true, baseline, augmented, *, positive_index=1, variance=None):
        y = np.asarray(y_true)
        a, b = np.asarray(baseline, dtype=float), np.asarray(augmented, dtype=float)
        if (y.ndim != 1 or not len(y) or a.ndim not in (1, 2)
                or a.shape != b.shape or len(a) != len(y)):
            raise ValueError("Expected paired baseline and augmented predictions on the same rows")
        self._auc = []
        self._variance = None
        self.uncertainty = None
        if a.ndim == 1:
            if variance is None or not np.isfinite(variance) or variance <= 0:
                raise ValueError("Scaled regression loss requires positive training variance")
            y = np.asarray(y, dtype=float)
            self._plain, self._added = np.square(y - a), np.square(y - b)
            self._variance = float(variance)
            # A repeated non-integer value can acquire tiny numerical variance
            # from a rounded mean. Match regression_metrics' constant check.
            self._test_variance = np.var(y) if np.ptp(y) > 0 else 0.0
            self.row_gain = (self._plain - self._added) / self._variance
        else:
            k = a.shape[1]
            if k < 2 or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= k):
                raise ValueError("Expected integer class indices in the saved probability order")
            if k == 2 and (not isinstance(positive_index, Integral)
                           or isinstance(positive_index, bool) or positive_index not in (0, 1)):
                raise ValueError("Expected a binary positive index of 0 or 1")
            self._plain = observed_log_losses(a, y)
            self._added = observed_log_losses(b, y)
            self.row_gain = self._plain - self._added
            self.uncertainty = -(a * np.log(np.maximum(a, 1e-300))).sum(axis=1) / np.log(k)
            if np.unique(y).size == k:
                columns = (positive_index,) if k == 2 else range(k)
                self._auc = [_RankPairs(y == c, a[:, c], b[:, c]) for c in columns]
        if not np.isfinite(self.row_gain).all():
            raise ValueError("Expected finite paired losses for each test row")

    def score(self, masks):
        """Return (headline scores, losses) with the final row dimension reduced.

        All rows participate in each mixed fold. Headlines are binary AUC,
        macro one-vs-rest AUC or R². Missing classes and constant regression
        targets leave the headline undefined. Secondary losses are natural
        log loss or MSE divided by training variance.
        """
        masks = np.asarray(masks)
        if masks.dtype.kind != "b" or masks.shape[-1:] != self.row_gain.shape:
            raise ValueError("Expected boolean selection masks with one entry per test row")
        shape = masks.shape[:-1]
        rows = len(self.row_gain)
        masks = masks.reshape(-1, rows)
        primary, loss = np.full(len(masks), np.nan), np.empty(len(masks))
        # Bound prefix-count workspaces independently of the number of draws.
        batch = max(1, 1_000_000 // rows)
        for start in range(0, len(masks), batch):
            index = slice(start, start + batch)
            m = masks[index]
            error = np.where(m, self._added, self._plain).mean(axis=1)
            if self._variance is not None:
                if self._test_variance > 0:
                    primary[index] = 1 - error / self._test_variance
                loss[index] = error / self._variance
            else:
                if self._auc:
                    primary[index] = np.mean([p.auc(m) for p in self._auc], axis=0)
                loss[index] = error
        return primary.reshape(shape), loss.reshape(shape)
