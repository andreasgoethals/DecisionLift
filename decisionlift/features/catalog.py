"""Current extractor catalogue, derived from the decision-model plug-ins (`decisionlift.core.registry`).

Separate from the fingerprinted historical counters: extending the catalogue must not
invalidate completed token audits for older models. The historical registry and tokenizer
implementations remain byte-for-byte frozen; each plug-in delegates to the runtime whose
counter identity the audits recorded.
"""

import re

from decisionlift.core import registry
from decisionlift.core.utils.config import load_yaml
from decisionlift.models.decision.runtimes import registry as historical_registry

_OPEN = registry.decision_models("open_weight")
#: Every self-hosted (open-weight) decision model, in the declared catalogue order.
SELF_HOSTED = tuple(_OPEN)
#: Models served by `ExtendedRuntime`, not Liquid's native runner.
ADDED = tuple(name for name, model in _OPEN.items() if model.family == "extended")
HOSTED_UNAVAILABLE = historical_registry.HOSTED_UNAVAILABLE
PINS = {name: model.version for name, model in _OPEN.items()}


def open_models():
    return registry.decision_models("open_weight")


def checkpoint_settings(provider: str) -> dict:
    """Resolve the installed implementation and its immutable inference assets."""
    model = registry.decision_model(provider)
    if model.access != "open_weight":
        raise ValueError(f"{provider} is not an open-weight decision model")
    settings = dict(getattr(model, "checkpoint_settings", {}))
    settings.update(load_yaml("extractors")["candidates"].get(provider, {}))
    settings.setdefault("model", model.model)
    settings.setdefault("revision", model.version)
    if (settings["model"] != model.model or settings["revision"] != model.version
            or not re.fullmatch(r"[a-f0-9]{40}", model.version)):
        raise ValueError(f"{provider}: runtime and immutable checkpoint identity disagree")
    for field in ("base_model_revision", "runtime_revision", "tokenizer_revision"):
        if (field in settings or (field == "base_model_revision" and settings.get("base_model"))) and (
            not isinstance(settings.get(field), str) or not re.fullmatch(r"[a-f0-9]{40}", settings[field])
        ):
            raise ValueError(f"{provider}: invalid immutable {field}")
    return settings


def asset_urls(provider):
    return registry.decision_model(provider).asset_urls()


def stage_tokenizers(providers=None):
    for provider in open_models() if providers is None else providers:
        registry.decision_model(provider).stage_tokenizer()


def ExactCounter(provider):
    return registry.decision_model(provider).counter()
