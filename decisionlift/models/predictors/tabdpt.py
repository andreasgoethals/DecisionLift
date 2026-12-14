"""TabDPT (Layer6, real-data-pretrained in-context model). Framework catalogue, not qualified
in the release study.

The weights (`Layer6/TabDPT` on the Hugging Face Hub, Apache-2.0 code) are never downloaded
during a fit: a user stages them and supplies `checkpoints` with path and SHA-256 per task in
the runtime settings. No staged pin ships here, so the plug-in refuses to build until one is
given. TabDPT's pretraining corpus is real OpenML data; check overlap before evaluating.
"""

from __future__ import annotations

from decisionlift.models.predictors._catalogue import runtime
from decisionlift.models.predictors._spec import UNQUALIFIED, PredictorPlugin, common


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.models.predictors._catalogue import TabDPTBackend
    from decisionlift.models.predictors.backends import _checkpoint

    checkpoint = _checkpoint(settings, task)  # refuses before importing the package
    return TabDPTBackend(task, settings, params, checkpoint)


PREDICTOR = PredictorPlugin(
    name="tabdpt",
    family="main",
    categories=None,
    cpu_only=False,
    order=106,
    builder=build,
    runtime_settings=runtime({"tabdpt": "1.3.2", "torch": "2.12.1"}, device="cuda"),
    status=UNQUALIFIED,
    extra="catalogue-tabdpt",
)
