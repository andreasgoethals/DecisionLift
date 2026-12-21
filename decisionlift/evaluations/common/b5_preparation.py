"""Short-lived CPU preparation for one B5 embedding or supervised-probe comparison.

For a new, separately qualified B5 version, set `sample_preparation: shared_cpu_v1`.
The original version uses inline training. On a CPU worker, keep the context open
until every consumer of this one dataset, size, draw and representation has finished.
The immutable descriptor may be sent to workers with access to the same staging path.

    with task_cache():  # Scope a batch to one dataset and encoder.
        with prepare_sample(arms[0], scratch=work, allow_model_runs=True) as prepared:
            for arm in arms:
                run_arm(arm, allow_model_runs=True, b5_prepared=prepared)

All arms must use the same cohort and partition. Each predictor still passes its own
qualification checks. Record `prepared.seconds` once for the batch, separately from
predictor timings. Only sampled training rows enter fitting. Held-out probe features
are generated for the original test rows. The context owns and removes one temporary
directory even after a failed fit. No persistent B2 or B3 store is opened for writing.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from decisionlift.core import platform
from decisionlift.core.splits import benchmark_folds, shared_splits
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.common import data_efficiency
from decisionlift.evaluations.common.features import EMBEDDING_BASELINE, SUPERVISED_PROBE

MODE = "shared_cpu_v1"


def _version(cfg):
    # load_yaml removes run-identity versions. Explicit values also support standalone fixtures.
    from decisionlift.core.provenance import config_version

    return cfg["version"] if "version" in cfg else config_version("B5")


def shared_control(arm, cfg):
    """The opt-in is versioned so old profiles, timings and fold recipes stay distinct."""
    if arm["phase"] != "B5" or arm["feature_set"] not in (EMBEDDING_BASELINE, SUPERVISED_PROBE):
        return False
    mode = cfg.get("sample_preparation", "inline")
    if mode == "inline":
        return False
    version = _version(cfg)
    if mode != MODE or type(version) is not int or version < 2:
        raise ValueError("Shared B5 preparation requires shared_cpu_v1 and a new B5 version")
    # A new staging mode must never change an unchanged historical fit's identity.
    return arm.get("b5_fit_version", 1) == version


def control_key(arm):
    """Match one sample and representation across predictor-specific plans."""
    return digest({name: arm.get(name) for name in (
        "phase", "dataset_id", "training_size", "draw", "feature_set", "encoder",
        "probe_view", "pca_scope", "pca_components",
    )})


def _identity(arm, cfg, split, artifacts, outer_fold, warm_start):
    """Bind the whole shard, including test membership, to the consuming arm.

    PCA and probe readers also verify the ordered training row keys, implementation
    versions and payload hashes. The probe additionally verifies all training labels.
    """
    import numpy
    import scipy
    import sklearn

    return digest({
        "mode": MODE, "version": _version(cfg), "seed": cfg["random_seed"],
        "split_id": split["split_id"], "outer_fold": outer_fold,
        "embedding_artifacts": artifacts, "warm_start": warm_start,
        "control": control_key(arm),
        "packages": [numpy.__version__, scipy.__version__, sklearn.__version__],
    })


@dataclass(frozen=True)
class PreparedSample:
    path: Path
    identity: str
    sha256: str
    outer_fold: int | None
    seconds: float

    def checked_path(self, arm, cfg, split, artifacts, outer_fold, warm_start=None):
        """A full preparation supports single-fold workers. The inverse is unsafe."""
        if (self.outer_fold is not None and self.outer_fold != outer_fold
                or self.identity != _identity(arm, cfg, split, artifacts, self.outer_fold, warm_start)):
            raise ValueError("Prepared B5 sample differs from this fold or representation")
        if self.path.is_symlink() or not self.path.is_file() or file_sha256(self.path) != self.sha256:
            raise ValueError("Prepared B5 sample is missing or corrupt")
        return self.path


def _prepare(path, arm, cfg, dataset, vectors, split, outer_fold):
    from decisionlift.evaluations.common import label_probe
    from decisionlift.evaluations.common.protocol import validate_splits
    from decisionlift.features.pca.embedding_control import EmbeddingControl

    validate_splits(dataset, split)
    if list(vectors.index) != [f"csv:{i}" for i in range(len(dataset.frame))]:
        raise ValueError("B5 preparation needs the original embedding row order")
    probe = arm["feature_set"] == SUPERVISED_PROBE
    warm = label_probe.warm_start_setting() if probe else None
    artifacts = vectors.attrs["feature_artifact_ids"]
    options = dict(groups=vectors.attrs["embedding_groups"], seed=cfg["random_seed"],
                   embedding_artifacts=artifacts, prepared_cache=path, prepare=True)
    for number, fold in enumerate(split["folds"]):
        if outer_fold is not None and outer_fold != number:
            continue
        train = fold["train"]
        # Match protocol.partition_inputs, including pandas' copied numeric blocks.
        # Different matrix strides can alter floating-point reductions.
        training = vectors.iloc[train].copy()
        if probe:
            model = label_probe.ProbeControl(
                None, view=arm["probe_view"], task_type=dataset.metadata.task_type,
                classes=list(dataset.metadata.classes), warm_start=warm, **options,
            )
            model.fit(training, dataset.frame[dataset.metadata.target].iloc[train],
                      all_rows=vectors.iloc[train + fold["test"]].copy())
        else:
            EmbeddingControl(None, components=arm["pca_components"], scope=arm["pca_scope"],
                             **options).fit(training, None)
    return _identity(arm, cfg, split, artifacts, outer_fold, warm)


@contextmanager
def prepare_sample(arm, *, scratch, cohort=None, outer_fold=None, allow_model_runs=False):
    """Prepare a planned control once. Use a project working directory visible to readers."""
    from decisionlift.core.registry import load_catalog, load_dataset
    from decisionlift.evaluations.common.campaign import (
        _cached,
        _retain_representation,
        _sampled_split,
        benchmark_plan,
    )
    from decisionlift.features.extraction.text_embeddings import encoder_config, load

    cfg = data_efficiency.config()
    if allow_model_runs is not True or not shared_control(arm, cfg):
        raise RuntimeError("Shared B5 sample preparation requires explicit opt-in and a B5 control")
    if paths.on_cluster() and not platform.job_context()["job_id"]:
        raise RuntimeError("B5 preparation needs an allocation")
    platform.check_if_present()
    folds = benchmark_folds(cfg)
    if outer_fold is not None and (type(outer_fold) is not int or outer_fold not in range(folds)):
        raise ValueError("Invalid B5 outer fold")
    scope = cohort or os.environ.get("DECISIONLIFT_DECISION_COHORT") or "registered"
    planned = _cached(
        ("plan_keys", scope, "B5", arm["model"]),
        lambda: {digest(a) for a in benchmark_plan(cohort=scope, only_phase="B5", only_model=arm["model"])},
        copy_result=False,
    )
    if digest(arm) not in planned:
        raise ValueError("B5 preparation requires a planned control")
    root = paths.require_project_output(Path(scratch))
    with TemporaryDirectory(prefix="b5-", dir=root) as work:
        start = perf_counter()
        entry = next(e for e in load_catalog()["datasets"] if e["id"] == arm["dataset_id"])
        _retain_representation(None, arm["encoder"])
        # CPU preparation never mutates the source frames. Reuse a single encoder's
        # read-only inputs across adjacent samples inside campaign.task_cache().
        dataset = _cached(("dataset", entry["id"]), lambda: load_dataset(entry, allow_download=False),
                          copy_result=False)
        parent = _cached(
            ("outer_split", entry["id"], dataset.source["data_identity"], dataset.metadata.fingerprint,
             cfg["random_seed"], folds),
            lambda dataset=dataset: shared_splits(dataset, seed=cfg["random_seed"], folds=folds),
            copy_result=False,
        )
        split = _sampled_split(dataset, arm, cfg, parent)
        with platform.representation_inputs():
            encoder = encoder_config(arm["encoder"])
            vectors = _cached(("embeddings", arm["encoder"], entry["id"], digest(encoder)),
                              lambda dataset=dataset: load(dataset, encoder), copy_result=False)
        path = Path(work) / "sample.sqlite3"
        key = _prepare(path, arm, cfg, dataset, vectors, split, outer_fold)
        del dataset, vectors, parent, split
        yield PreparedSample(path, key, file_sha256(path), outer_fold, perf_counter() - start)
