"""ConTextTab (SAP RPT OSS): raw text and structured inputs."""

from __future__ import annotations

import importlib
from pathlib import PurePosixPath

from decisionlift.models.predictors._spec import PredictorPlugin, common


def _column_attention_forward(forward):
    """Keep the B200 cuDNN batch below its limit when each row attends to its own columns."""
    def bounded(rows, attention_mask=None):
        count = rows.shape[0]
        if count <= 65_535:
            return forward(rows, attention_mask)
        if attention_mask is not None:
            # Standard four-dimensional attention masks expose their batch axis.
            # Other publisher mask layouts need the original call to interpret them.
            shape = getattr(attention_mask, "shape", ())
            if len(shape) != 4 or shape[0] not in (1, count):
                return forward(rows, attention_mask)
        output = None
        for start in range(0, rows.shape[0], 8192):
            part = slice(start, start + 8192)
            mask = attention_mask
            if mask is not None and mask.shape[0] == count:
                mask = mask[part]
            chunk = forward(rows[part], mask)
            if not isinstance(chunk, (tuple, list)) or not chunk or chunk[0].shape[0] != len(rows[part]):
                raise ValueError("Unexpected ConTextTab column-attention output contract")
            if output is None:
                output = chunk[0].new_empty((count, *chunk[0].shape[1:]))
            output[part] = chunk[0]
        return (output,)

    return bounded


def build(task, settings, encoder, n_train):
    classification, suffix, seed, device, params = common(task, settings)
    from decisionlift.models.predictors.backends import _verify_assets
    _verify_assets(settings)
    cls = getattr(importlib.import_module("sap_rpt_oss"), "SAP_RPT_OSS_" + suffix)
    if not settings.get("checkpoint_filename"):
        raise ValueError("ConTextTab needs its staged checkpoint filename")
    # The publisher passes this argument to hf_hub_download(filename=...). Its
    # offline cache, snapshot and main revision are all covered by the asset pins.
    checkpoint = PurePosixPath(settings["checkpoint_filename"].replace("\\", "/")).name
    # The default bagging=8/max_context_size=8192 silently samples. Override both.
    # Large full contexts are an unvalidated resource requirement, never a row cap.
    model = cls(
        checkpoint=checkpoint,
        bagging=1,
        max_context_size=n_train,
        **params,
    )
    # The pinned release chooses CUDA or CPU inside its constructor. Refuse an
    # environment mismatch instead of recording a different device from the one used.
    requested = device.split(":")
    actual = str(model.device).split(":")
    if requested[0] != actual[0] or (len(requested) == 2 and requested[1] != (actual[1] if len(actual) == 2 else "0")):
        raise ValueError(f"ConTextTab loaded on {model.device}, but the recipe requested {device}")
    # SAP hard-codes 42 at construction and uses these two attributes at fit/prediction time.
    model.seed = seed
    model.tokenizer.random_seed = seed
    if device.startswith("cuda"):
        for block in model.model.in_context_encoder:
            column = block.cross_column_layer
            column.forward = _column_attention_forward(column.forward)
    return model


SYSTEM = PredictorPlugin(
    name="contexttab",
    family="text",
    categories=None,
    cpu_only=False,
    order=9,
    builder=build,
)
