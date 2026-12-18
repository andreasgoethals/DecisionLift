"""The shared outer partitions used by fitters, validators and scorers."""

import numpy as np
import pandas as pd

from decisionlift.core.utils.serialization import canonical_json, digest, scalar


def benchmark_folds(config) -> int:
    """Check the study protocol before preparing inputs for its five-fold scorers.

    Standalone callers can use shared_splits with their own fold count.
    """
    count = config["evaluation"]["outer_folds"]
    if type(count) is not int or count != 5:
        raise ValueError("This benchmark requires five outer folds for paired scoring")
    return count


def binary_validation(target, train, *, folds, seed):
    """Return labels and relative splits shared by PCA preparation and threshold fitting."""
    from sklearn.model_selection import StratifiedKFold

    encoded = np.array([canonical_json(scalar(v)) for v in target.iloc[train]])
    counts = pd.Series(encoded).value_counts()
    if len(counts) != 2 or counts.min() < folds:
        raise ValueError("Insufficient examples for binary inner stratified CV")
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return encoded, splitter.split(train, encoded)


def shared_splits(dataset, *, seed: int = 20260929, folds: int = 5) -> dict:
    """One positional partition specification shared by all feature/model comparisons."""
    from sklearn.model_selection import KFold, StratifiedKFold

    y = dataset.frame[dataset.metadata.target]
    if y.isna().any() or len(y) < folds or folds < 2:
        raise ValueError("Missing targets or insufficient rows for CV")
    classification = dataset.metadata.task_type != "regression"
    if not classification and not np.isfinite(pd.to_numeric(y).to_numpy(dtype=float)).all():
        raise ValueError("Regression targets must be finite before constructing CV folds")
    encoded = np.array([canonical_json(scalar(v)) for v in y]) if classification else None
    if classification and set(encoded) != {canonical_json(c) for c in dataset.metadata.classes}:
        raise ValueError("Every class in the declared vocabulary must be observed")
    if classification and pd.Series(encoded).value_counts().min() < folds:
        raise ValueError("Every class requires at least one observation per outer fold")
    splitter = (
        StratifiedKFold(folds, shuffle=True, random_state=seed)
        if classification
        else KFold(folds, shuffle=True, random_state=seed)
    )
    specification = {
        "dataset_id": dataset.metadata.dataset_id,
        "data_identity": dataset.source["data_identity"],
        "task_schema_sha256": dataset.metadata.fingerprint,
        "rows": len(y),
        "seed": seed,
        "strategy": "stratified_kfold" if classification else "kfold",
        "folds": [
            {"train": train.tolist(), "test": test.tolist()}
            for train, test in splitter.split(np.zeros(len(y)), encoded)
        ],
    }
    return {**specification, "split_id": digest(specification)}
