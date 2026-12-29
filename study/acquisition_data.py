"""Private B6 replay inputs. Rows stay in disposable scratch, never in the export."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from decisionlift.api import atomic_output, digest
from decisionlift.evaluations.common.acquisition_scoring import FoldScorer
from decisionlift.evaluations.common.gains import headline

VIEWS = ("joint", "both")
FOLDS = tuple(range(5))


@dataclass(frozen=True)
class Panel:
    """The measured B1 cohort is the contract for the baseline and full endpoints."""

    datasets: dict
    models: tuple
    providers: tuple
    endpoints: dict
    b1_hash: str

    @classmethod
    def from_export(cls, frames, receipt, *, providers, models, datasets):
        rows = headline(frames["folds"])
        rows = rows[rows.feature_set.isin(["non_text", "non_text_plus_joint", "non_text_plus_both"])]
        endpoints = {}
        for r in rows.itertuples():
            view = r.feature_set.removeprefix("non_text_plus_")
            key = (r.dataset_id, r.model_id, r.outer_fold, view,
                   None if view == "non_text" else r.provider)
            if (r.phase != "B1" or key in endpoints or not np.isfinite(r.value)
                    or datasets.get(r.dataset_id) != r.task_type):
                raise ValueError(f"Invalid B1 endpoint {key}")
            endpoints[key] = (r.recipe_id, r.split_id, float(r.value))
        arms = [("non_text", None), *((v, p) for v in VIEWS for p in providers)]
        expected = {(d, m, f, v, p) for d in datasets for m in models
                    for f in FOLDS for v, p in arms}
        if not expected or set(endpoints) != expected:
            raise ValueError("Incomplete B1 prediction panel")
        return cls(datasets, tuple(models), tuple(providers), endpoints, receipt["sha256"])

    @property
    def identity(self):
        return digest({"schema": "acquisition.inputs.v1", "b1": self.b1_hash,
                       "models": list(self.models), "providers": list(self.providers),
                       "tasks": self.datasets})

    def check_fold(self, part, scorer):
        prefix = (part.dataset_id, part.predictor, part.fold)
        base = self.endpoints[(*prefix, "non_text", None)]
        added = self.endpoints[(*prefix, part.view, part.provider)]
        if (base[:2] != (part.baseline_recipe_id, part.split_id)
                or added[:2] != (part.recipe_id, part.split_id)):
            raise ValueError(f"{prefix}: B1 recipe or split mismatch")
        masks = np.broadcast_to(np.array([[False], [True]]), (2, len(part.y)))
        observed, _ = scorer.score(masks)
        if not np.allclose(observed, [base[2], added[2]], rtol=1e-8, atol=1e-10):
            raise ValueError(f"{prefix}: replay differs from saved B1 endpoints "
                             f"{observed} vs {[base[2], added[2]]}")


def _requests(keys, training):
    """Factorise only the new requests. Preserve repeated keys across test rows."""
    keys, training = np.asarray(keys), np.asarray(training)
    if (keys.ndim != 2 or training.ndim != 1 or keys.dtype.kind != "i"
            or training.dtype.kind != "i" or np.any(keys < -1) or np.any(training < 0)):
        raise ValueError("Expected integer request IDs with -1 for no request")
    training = np.unique(training)
    new = (keys >= 0) & ~np.isin(keys, training)
    result = np.full(keys.shape, -1, dtype=np.int32)
    # First occurrence determines the index, independent of provider-specific hashes.
    if new.any():
        _, first, inverse = np.unique(keys[new], return_index=True, return_inverse=True)
        result[new] = first.argsort().argsort()[inverse]
    return result, len(training)


def prepare_arrays(panel, dataset_id, parts):
    """Verify every pair before using it. Hold only one dataset in memory."""
    arrays = {"panel": panel.identity, "dataset": dataset_id}
    seen = set()
    groups = {}
    # Every provider yields one request layout per fold/view, reused by all predictors.
    # AcquisitionInputs constructs these outside its predictor loop.
    priced = {}
    layouts = {}
    task = panel.datasets[dataset_id]

    def shared(key, value):
        if key in arrays:
            if not np.array_equal(arrays[key], value):
                raise ValueError(f"{dataset_id}: inconsistent {key}")
        else:
            arrays[key] = value

    for p in parts:
        if p.dataset_id != dataset_id or p.task_type != task:
            raise ValueError("Unrelated test fold")
        f = p.fold
        m, j = panel.models.index(p.predictor), panel.providers.index(p.provider)
        view = p.view
        cell = (f, m, j, view)
        if cell in seen or f not in FOLDS or view not in VIEWS:
            raise ValueError(f"Repeated or unplanned fold {cell}")
        seen.add(cell)
        score = FoldScorer(p.y, p.baseline, p.augmented, positive_index=p.positive_index,
                           variance=p.variance)
        panel.check_fold(p, score)
        shared(f"ids{f}", p.row_ids)
        shared(f"truth{f}", p.y)
        if task == "regression":
            shared(f"variance{f}", p.variance)
        elif task == "binary_classification":
            shared("positive", p.positive_index)
        shared(f"length{f}", np.nan_to_num(p.length, nan=0.))
        shared(f"x{m}_{f}", p.features)
        shared(f"base{m}_{f}", p.baseline)
        name = f"{view}_{m}_{f}"
        arrays[f"arm_{name}_{j}"] = p.augmented
        # Identical requests across predictors. Share a plan across providers
        # only when equivalence classes and warm-cache costs actually agree.
        # A predictor may change scores, never the requests bought by a row.
        # Keep small fingerprints instead of retaining every provider's arrays.
        layout = tuple((a.shape, a.dtype.str, hashlib.sha256(np.ascontiguousarray(a)).digest())
                       for a in (p.keys, p.training_keys))
        if layouts.setdefault((view, f, j), layout) != layout:
            raise ValueError(f"{dataset_id}: inconsistent requests across predictors")
        if m == 0:
            keys, cost = _requests(p.keys, p.training_keys)
            key = (view, f, cost, keys.shape, keys.tobytes())
            group = groups.setdefault(key, len(groups))
            shared(f"keys{group}", keys)
            shared(f"train{group}", cost)
            arrays[f"group_{view}_{f}_{j}"] = group
            priced[view, f, j] = (keys >= 0).any(axis=1)
        # The typical provider supplies a single supervisory signal per row.
        # Evaluate every provider separately, including unusually large losses.
        scale = np.log(p.baseline.shape[1]) if task != "regression" else 1.
        arrays[f"benefit_{name}_{j}"] = score.row_gain / scale

    if len(seen) != len(FOLDS) * len(panel.models) * len(panel.providers) * len(VIEWS):
        raise ValueError("Missing B1 replay inputs")
    ids = np.concatenate([arrays[f"ids{f}"] for f in FOLDS])
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError("Test folds must partition all rows once")
    for m in range(len(panel.models)):
        arrays[f"x{m}"] = np.concatenate([arrays.pop(f"x{m}_{f}") for f in FOLDS])
        for view in VIEWS:
            targets, eligible = [], []
            for f in FOLDS:
                values = [arrays.pop(f"benefit_{view}_{m}_{f}_{j}")
                          for j in range(len(panel.providers))]
                pay = np.stack([priced[view, f, j] for j in range(len(panel.providers))])
                # Free observations need no ranking. Only paying providers supervise this row.
                mask = pay.any(axis=0)
                eligible.append(mask)
                targets.append(np.nanmedian(np.where(pay[:, mask], np.stack(values)[:, mask],
                                                      np.nan), axis=0))
            arrays[f"paid_{view}"] = np.concatenate(eligible)
            arrays[f"target_{view}_{m}"] = np.concatenate(targets)
    return arrays


def prepare(panel, dataset_id, workspace):
    from study.acquisition_inputs import AcquisitionInputs

    source = AcquisitionInputs(dataset_id)
    if source.providers != panel.providers or source.predictors != panel.models:
        raise ValueError(f"{dataset_id}: replay inputs differ from the measured B1 panel")
    data = prepare_arrays(panel, dataset_id, source.folds())
    path = Path(workspace) / f"{dataset_id}.npz"
    with atomic_output(path, suffix=".npz") as temp:
        np.savez(temp, **data)
    return path


def open_arrays(workspace, panel, dataset):
    """No executable objects in cached inputs. Verify identity before reuse."""
    f = np.load(Path(workspace) / f"{dataset}.npz", allow_pickle=False)
    if str(f["panel"]) != panel.identity or str(f["dataset"]) != dataset:
        f.close()
        raise ValueError(f"{dataset}: stale private input")
    return f
