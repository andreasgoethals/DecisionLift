"""Count verified outer folds of a later panel without admitting scores to the first edition."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from decisionlift.api import digest, paths

_MEMBERS = {"outer_folds.parquet", "progress.json", "selection.json"}
_PHASES = ["B1", "B2", "B3", "B5", "B6"]  # B4 uses shared native controls.


def _read_archive(source):
    with ZipFile(source) as bundle:
        names = bundle.namelist()
        if len(set(names)) != len(names) or set(names) != _MEMBERS | {"checks.json"}:
            raise ValueError("Unexpected expansion transfer inventory")
        checks = json.loads(bundle.read("checks.json"))
        payload = {name: bundle.read(name) for name in _MEMBERS}
    sha = {key: hashlib.sha256(data).hexdigest() for key, data in payload.items()}
    progress = json.loads(payload["progress.json"])
    selection = json.loads(payload["selection.json"])
    if (checks["schema"] != "decisionlift.expansion.local_checks.v1" or sha != checks["sha256"]
            or progress["schema"] != "decisionlift.expansion.scores.v1" or progress["problems"]
            or progress["selection"] != sha["selection.json"] or progress["scores"] != sha["outer_folds.parquet"]
            or source.name != f"fold_scores-{progress['scores'][:16]}.zip"
            or any(progress[k] != selection[k] for k in ("source", "run"))):
        raise ValueError("Expansion transfer does not match the reviewed snapshot")
    columns = ["provider", "model_id", "dataset_id", "phase", "commit", "fold_recipe_id", "arm_recipe_id",
               "outer_fold", "score", "verified_score", "n_rows"]
    table = pd.read_parquet(io.BytesIO(payload["outer_folds.parquet"]), columns=columns)
    return _validate(table, progress, selection)


def _validate(table, progress, selection):
    """Check receipt identities and pairing before exposing even a coverage count."""
    if (table.empty or table.isna().any(axis=None) or not table.phase.isin(_PHASES).all()
            or len(table) != progress["records"] or not table.fold_recipe_id.is_unique
            or not table.provider.map(selection["commits"]).eq(table.commit).all()
            or digest(sorted(table.fold_recipe_id)) != progress["identities"]
            or set(table.dataset_id) != {d for group in selection["groups"] for d in group}):
        raise ValueError("Expansion rows differ from the selected folds or sources")
    if (not table.n_rows.gt(0).all() or not np.isfinite(table[["score", "verified_score"]]).all(axis=None)
            or not np.allclose(table.score, table.verified_score, rtol=1e-12, atol=1e-12)):
        raise ValueError("Expansion scores differ from prediction checks")
    expected = {(dataset, phase): item for dataset, phases in progress["files"].items()
                for phase, item in phases.items() if item["folds"]}
    groups = table.groupby(["dataset_id", "phase"])
    if set(groups.groups) != set(expected):
        raise ValueError("Expansion transfer has a different dataset or phase")
    for key, part in groups:
        record = expected[key]
        if len(part) != record["folds"] or digest(sorted(part.fold_recipe_id)) != record["digest"]:
            raise ValueError("Expansion fold identities differ from the per-dataset record")
    arms = ["phase", "arm_recipe_id"]
    keys = [*arms, "dataset_id", "provider", "model_id"]
    if (not table.outer_fold.isin(range(5)).all() or table.duplicated([*arms, "outer_fold"]).any()
            or not table.groupby(keys).size().eq(5).all()):
        raise ValueError("Expansion requires five distinct folds per configuration")
    return table.groupby(["provider", "model_id", "phase"]).size().unstack(
        fill_value=0).reindex(columns=_PHASES, fill_value=0).rename_axis(columns=None).reset_index()


def coverage(folder: Path | None = None) -> pd.DataFrame:
    """Read one explicitly retained snapshot. Never sum overlapping campaign exports."""
    if folder is None:
        folder = paths.outputs_dir() / "transfers" / "group_b" / "expansion"
    matches = list(folder.glob("fold_scores-*.zip"))
    if not matches:
        return pd.DataFrame()
    if len(matches) != 1:
        raise ValueError("Keep one reviewed expansion snapshot in the active transfer directory")
    return _read_archive(matches[0])
