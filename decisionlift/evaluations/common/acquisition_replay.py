"""Replay decisions for a fixed test batch, charging each new request once.

A request identifies one provider, question, text and configuration. The caller
must supply a single fold's training cache and use the same key space at test
time. This module has no access to labels or to the acquired answers.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from numbers import Integral

import numpy as np

PERCENTAGES = (0, 5, 10, 25, 50, 75, 100)


@dataclass(frozen=True, slots=True)
class Replay:
    """`at[i]` is the cumulative call count when row i has every answer.

    Each budget buys a prefix of one ordering of complete bundles. A budget can
    be underspent by less than the next bundle's cost. Skipping an expensive
    bundle to fill one cap could break nesting across budgets.
    """

    at: np.ndarray
    limits: np.ndarray
    spent: np.ndarray

    @property
    def masks(self):
        """One augmented-predictor mask per budget, including free rows at zero."""
        return self.at <= self.limits[:, None]


def _keys(row):
    """Drop only declared missing-input sentinels."""
    if row is None:
        return
    if isinstance(row, (str, bytes, Integral)):
        row = (row,)
    for key in row:
        if key is None:
            continue
        if isinstance(key, (str, bytes)):
            if not key:
                continue
        elif isinstance(key, Integral) and not isinstance(key, bool):
            if key == -1:
                continue
            if key < 0:
                raise ValueError("Request IDs must be nonnegative or -1")
        else:
            raise ValueError("Expected text, bytes or integer request keys")
        yield key


def _limits(total, percentages):
    p = np.asarray(percentages)
    if (p.ndim != 1 or not p.size or p.dtype.kind not in "iu" or p.min() < 0
            or p.max() > 100 or np.any(p[1:] <= p[:-1])):
        raise ValueError("Expected increasing integer percentages in [0, 100]")
    return total * p.astype(np.int64) // 100


class RequestPlan:
    """Reusable fold-local request map for comparing policies on the same rows."""

    @classmethod
    def from_rows(cls, test_keys, train_keys=()):
        """Build from sequences of per-row keys, or single keys for one-view rows.

        None, empty strings and -1 denote absent slots. Bundles are grouped *after*
        removing all training keys. A row with no outstanding keys is free.
        """
        cached = {key for row in train_keys for key in _keys(row)}
        ids, bundles, rows = {}, {}, []
        for row in test_keys:
            missing = frozenset(ids.setdefault(k, len(ids)) for k in _keys(row) if k not in cached)
            rows.append(bundles.setdefault(missing, len(bundles)) if missing else -1)
        if not rows:
            raise ValueError("Expected at least one test row")
        return cls(len(cached), len(ids), np.array(rows, dtype=np.intp), tuple(bundles))

    def __init__(self, training_requests, n_requests, rows, bundles):
        self.training_requests = training_requests
        self.n_requests = n_requests
        self.free_rows = rows == -1
        self._rows = rows
        self._bundles = bundles
        self._cost = np.fromiter(map(len, bundles), dtype=np.intp)
        self._overlap = int(self._cost.sum()) != n_requests
        if self._overlap:
            # Compact incidence arrays let random permutations bypass the greedy heap.
            self._keys = np.fromiter((k for b in bundles for k in b), dtype=np.intp)
            self._owners = np.repeat(np.arange(len(bundles)), self._cost)
            self._starts = np.cumsum(self._cost) - self._cost
            counts = np.bincount(self._keys)
            self._shared = np.unique(self._owners[counts[self._keys] > 1])
            self._members = {}
            for i in self._shared.tolist():
                for k in bundles[i]:
                    self._members.setdefault(k, set()).add(i)

    def _replay(self, order, limits):
        n = len(order)
        rank = np.empty(n, dtype=np.intp)
        rank[order] = np.arange(n)
        if self._overlap:
            # Each key is bought by its earliest bundle. A bundle is complete
            # when the last of its keys arrives, even if another row bought it.
            first = np.full(self.n_requests, n, dtype=np.intp)
            np.minimum.at(first, self._keys, rank[self._owners])
            cost = np.bincount(first, minlength=n)
            rank = np.maximum.reduceat(first[self._keys], self._starts)
        else:
            cost = self._cost[order]
        cumulative = np.cumsum(cost)
        # One trailing zero handles both the free-row sentinel and empty prefixes.
        end = np.r_[cumulative, 0]
        spent = end[np.searchsorted(cumulative, limits, side="right") - 1]
        at = np.r_[cumulative[rank], 0][self._rows]
        return Replay(at, limits, spent)

    def rank(self, scores, *, seed=0, percentages=PERCENTAGES):
        """Greedily buy the greatest total row utility per missing request.

        Identical unresolved bundles aggregate the utilities of all rows they
        unlock. Overlapping bundles update their marginal prices and utilities
        after every purchase. Negative utilities are still ranked, so 100%
        always reproduces the complete augmented arm.
        """
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self._rows.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite pre-call score per test row")
        limits = _limits(self.n_requests, percentages)
        weights = np.bincount(self._rows + 1, weights=scores, minlength=len(self._cost) + 1)[1:]
        if not np.isfinite(weights).all():
            raise ValueError("Nonfinite aggregate request utility")
        ties = np.random.default_rng(seed).permutation(len(weights))
        order = (self._greedy(weights, ties) if self._overlap
                 else np.lexsort((ties, -weights / self._cost)))
        return self._replay(order, limits)

    def _greedy(self, weights, ties):
        """Update only bundles touching a purchase or sharing a changed reward."""
        remaining = list(self._bundles)
        priorities = (-weights / self._cost).tolist()
        values = weights.tolist()
        ties = ties.tolist()

        # Candidate i earns the gain of every row group j it would complete.
        # Find supersets from the rarest key, avoiding all-pairs scans for
        # common fields shared by thousands of otherwise distinct rows.
        shared = self._shared.tolist()
        completes = {i: set() for i in shared}
        sponsors = {}

        def register(j):
            keys = remaining[j]
            candidates = min((self._members[k] for k in keys), key=len)
            sponsors[j] = [i for i in candidates if keys <= remaining[i]]
            for i in sponsors[j]:
                completes[i].add(j)

        def priority(i):
            return -sum(values[j] for j in sorted(completes[i])) / len(remaining[i])

        for i in shared:
            register(i)
        for i in shared:
            priorities[i] = priority(i)
        queue = list(zip(priorities, ties, range(len(weights))))
        heapq.heapify(queue)
        order = []
        while queue:
            cost, _, i = heapq.heappop(queue)
            if not remaining[i] or cost != priorities[i]:
                continue  # stale priority or a row completed by an earlier purchase
            order.append(i)
            acquired = remaining[i]
            if next(iter(acquired)) not in self._members:
                remaining[i] = frozenset()
                continue
            changed = set().union(*(self._members[k] for k in acquired))
            refresh = changed.copy()
            for j in changed:
                # All old sponsors share a purchased key with j.
                for other in sponsors.pop(j):
                    completes[other].remove(j)
                remaining[j] = remaining[j] - acquired
            for j in changed:
                # A partially paid row can now be completed by an otherwise
                # unaffected candidate, increasing or decreasing its utility.
                if remaining[j]:
                    register(j)
                    refresh.update(sponsors[j])
            for j in refresh:
                if remaining[j]:
                    value = priority(j)
                    if value != priorities[j]:
                        priorities[j] = value
                        heapq.heappush(queue, (value, ties[j], j))
        # Fully subsidised bundles introduce no keys when appended at the end.
        # Their actual activation time comes from the earlier paying bundles.
        bought = np.zeros(len(weights), dtype=bool)
        bought[order] = True
        return np.r_[np.asarray(order, dtype=np.intp), np.flatnonzero(~bought)]

    def random(self, *, seed=0, draws=100, percentages=PERCENTAGES):
        """Yield seeded uniform permutations of distinct unresolved bundles."""
        if not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 1:
            raise ValueError("Expected a positive integer number of random draws")
        limits = _limits(self.n_requests, percentages)
        rng = np.random.default_rng(seed)
        for _ in range(draws):
            yield self._replay(rng.permutation(len(self._cost)), limits)
