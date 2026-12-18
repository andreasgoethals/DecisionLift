"""Descriptive release overlays. These never qualify, select or train a model."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _scaled_cells(matrix, reference, higher):
    """Min–max within each dataset. Keep ties neutral and missing values missing."""
    anchors = matrix.reindex(index=reference)
    if len(anchors) < 2 or not np.isfinite(anchors.to_numpy(dtype=float)).all():
        return pd.DataFrame(np.nan, index=matrix.index, columns=matrix.columns)
    span = anchors.max() - anchors.min()
    scaled = (matrix - anchors.min()) / span.where(span > 0)
    # A flat reference is neutral only at the reference value. New entrants can still
    # fall strictly above or below every member of that reference.
    flat = span.eq(0)
    if flat.any():
        delta = matrix.loc[:, flat].sub(anchors.min()[flat])
        scaled.loc[:, flat] = (np.sign(delta) + 1) / 2
    scaled = scaled.where(np.isfinite(matrix)).clip(0, 1)
    return 100 * (scaled if higher else 1 - scaled)


def _relative(matrix, reference, higher):
    return _scaled_cells(matrix, reference, higher).mean(axis=1, skipna=False)


def profile(leaderboard, observations, metrics, models, config, dataset_types):
    """Keep A3 similarity in its own units. Only complete directional axes enter the optional mean."""
    from decisionlift.results.summaries import _axis_datasets

    spec = config["reporting"]
    if spec["version"] not in (2, 3) or spec["scale"] != "within_dataset_minmax":
        raise ValueError("Unsupported behaviour reporting specification")
    decision = models[models.kind.eq("decision")].set_index("component").revision
    out = leaderboard.set_index("component").copy()
    details = observations.copy()
    if spec["version"] >= 3:
        for field in ("reference_min", "reference_max", "relative_100"):
            details[field] = np.nan
    for group, names in spec["groups"].items():
        columns = []
        for key in names:
            axis = config["axes"][key]
            expected = sorted(_axis_datasets(axis, dataset_types))
            ref = [c for c in spec["reference"] if key != "validity" or c not in spec["omit_from_validity_reference"]]
            column = "relative_" + key
            columns.append(column)
            out[column] = np.nan
            if not expected or any(decision.get(c) != spec["reference"][c] for c in ref):
                continue
            rows = observations.loc[observations.measure == key]
            matrix = rows.pivot(index="component", columns="dataset", values="value").reindex(columns=expected)
            scaled = _scaled_cells(matrix.astype(float), ref, axis["better"] == "higher")
            out[column] = scaled.mean(axis=1, skipna=False)
            if spec["version"] >= 3 and scaled.notna().any().any():
                anchors = matrix.loc[ref]
                details.loc[rows.index, "reference_min"] = rows.dataset.map(anchors.min())
                details.loc[rows.index, "reference_max"] = rows.dataset.map(anchors.max())
                details.loc[rows.index, "relative_100"] = [
                    scaled.at[model, dataset] for model, dataset in zip(rows.component, rows.dataset, strict=True)
                ]
        out[group + "_relative"] = out[columns].mean(axis=1, skipna=False)
    out["a1_a2_relative"] = (out.a1_relative + out.a2_relative) / 2
    arms = ["geometry/" + name for name in spec["geometry"]]
    cells = metrics.loc[metrics.evaluation.eq("A3") & metrics.kind.eq("decision")
                        & metrics.metric.eq("spearman") & metrics.status.eq("ok") & metrics.arm.isin(arms)
                        & metrics.variant.isna()]
    expected = pd.MultiIndex.from_product([sorted(dataset_types), arms])
    values = cells.pivot(index="component", columns=["dataset", "arm"], values="value").reindex(columns=expected)
    out["a3_similarity"] = values.astype(float).mean(axis=1, skipna=False)
    # Lead with available measures in the Hub viewer. Retain the full schema for pending work.
    result = out.reset_index()
    if spec["version"] >= 3:
        lead = ["component", "utility", *spec["groups"]["a1"], *spec["groups"]["a2"],
                "a3_similarity", "gpu_seconds_per_1000_requests", "a1_relative", "a2_relative", "a1_a2_relative"]
        front = [key for key in lead if key in result and result[key].notna().any()]
        result = result[front + [key for key in result if key not in front]]
    return result, details
