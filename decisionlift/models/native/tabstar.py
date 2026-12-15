"""TabSTAR v1.1: raw text and structured inputs, end-to-end."""

from __future__ import annotations

import importlib
import tempfile
import weakref

from decisionlift.core import platform as _platform
from decisionlift.models.predictors._spec import PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.models.predictors.backends import _verify_assets
    from decisionlift.models.predictors.checkpoint_paths import model_checkpoint_argument
    if settings.get("repositories"):
        from decisionlift.models.native.tabstar_assets import verified_settings

        repository, assets = verified_settings(settings, task)
        settings = {**settings, "pretrain_dataset_or_path": repository, "assets": assets}
    _verify_assets(settings)
    cls = getattr(importlib.import_module("tabstar.tabstarv1p1_model"), "TabSTARv1p1" + suffix)
    if not settings.get("pretrain_dataset_or_path"):
        raise ValueError("TabSTAR needs its reviewed staged checkpoint identity")
    # Training files belong to this estimator and may be discarded after its final prediction.
    scratch = _platform.temporary_directory()
    work = tempfile.TemporaryDirectory(prefix="decisionlift-tabstar-", dir=scratch)
    try:
        model = cls(
            device=device,
            random_state=seed,
            keep_model=False,
            pretrain_dataset_or_path=(settings["pretrain_dataset_or_path"] if settings.get("repositories")
                                      else model_checkpoint_argument(settings["pretrain_dataset_or_path"])),
            output_dir=work.name,
            **params,
        )
    except BaseException:
        work.cleanup()
        raise
    model._decisionlift_close_workspace = weakref.finalize(model, work.cleanup)
    return model


SYSTEM = PredictorPlugin(
    name="tabstar",
    family="text",
    categories=None,
    cpu_only=False,
    order=8,
    builder=build,
)
