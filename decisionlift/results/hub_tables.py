"""Direct access to the pinned MulTaBench tables, including an offline data directory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from decisionlift.core.utils.serialization import file_sha256


def frame_fingerprint(frame):
    """Hash type, value and order. The same null has one spelling across Parquet readers."""
    state = hashlib.sha256()
    for row in [list(frame), list(frame.dtypes.astype(str))]:
        state.update(json.dumps(row, ensure_ascii=False).encode() + b"\n")
    for row in frame.astype(object).where(frame.notna(), None).itertuples(index=False, name=None):
        state.update(json.dumps(row, allow_nan=False, ensure_ascii=False).encode() + b"\n")
    return state.hexdigest()


def _restore(frame, ref):
    """Recover the types and timestamp strings of the original DecisionLift input."""
    if len(frame) != ref["rows"] or len(frame.columns) != len(ref["study_dtypes"]):
        raise ValueError("Unexpected upstream table dimensions")
    frame = frame.reset_index(drop=True)
    for name, dtype in zip(frame.columns, ref["study_dtypes"], strict=True):
        values = frame[name]
        if name in ref.get("seconds_as_nanoseconds", ()):
            # The original release represented seconds as nanoseconds. Retain the
            # original strings because the models saw those values in this study.
            seconds = values.astype("datetime64[ns]").astype("int64") // 10**9
            values = pd.to_datetime(seconds, unit="ns").where(values.notna())
        if pd.api.types.is_datetime64_any_dtype(values) and dtype == "object":
            values = values.astype(str).where(values.notna(), float("nan"))
        frame[name] = values.astype(dtype)
        if dtype == "object":
            frame[name] = frame[name].where(frame[name].notna(), float("nan"))
    if frame_fingerprint(frame) != ref["study_frame_sha256"]:
        raise ValueError("Ordered values differ from the benchmark. Do not join these features.")
    return frame


def load(dataset, *, data_dir=None, spec):
    """Read one revision from the Hub or from <data_dir>/<repo-name>/ without network access."""
    from decisionlift.core import registry
    from decisionlift.core.splits import shared_splits
    from decisionlift.results.distribution import register

    if dataset not in spec.datasets:
        raise ValueError(f"{dataset} is outside {spec.name}")
    ref = register(spec)[dataset]["multabench"]
    plugin = registry.dataset(dataset)
    entry = plugin.catalog_entry
    repo = ref["repo"]
    revision = ref["revision"]

    def member(name):
        if data_dir is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=repo, revision=revision, repo_type="dataset", filename=name))
        else:
            path = Path(data_dir) / repo.split("/")[-1] / name
        if file_sha256(path) != ref["files"][name]:
            raise ValueError(f"Incorrect pinned {repo}/{name} file")
        return path

    official = json.loads(member("metadata.json").read_bytes())
    frame = _restore(pd.read_parquet(member("data.parquet"), engine="pyarrow"), ref)
    source = {"url": f"https://huggingface.co/datasets/{repo}/tree/{revision}",
              "version": revision, "sha256": ref["files"], "original_sha256": entry["sha256"]}
    loaded = plugin.from_study_frame(frame, official, source)
    if loaded.issues or shared_splits(loaded)["split_id"] != ref["split_id"]:
        raise ValueError(f"{dataset}: task metadata or folds differ from the study")
    return loaded
