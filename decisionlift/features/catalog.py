"""Current extractor catalogue, derived from the decision-model plug-ins (`decisionlift.core.registry`).

Separate from the fingerprinted historical counters: extending the catalogue must not
invalidate completed token audits for older models. The historical registry and tokenizer
implementations remain byte-for-byte frozen; each plug-in delegates to the runtime whose
counter identity the audits recorded.
"""

import re

from decisionlift.core import registry
from decisionlift.models.decision.runtimes import registry as historical_registry

HOSTED_UNAVAILABLE = historical_registry.HOSTED_UNAVAILABLE


def __getattr__(name):
    """Resolve compatibility views after discovery, including later plug-in registrations."""
    if name not in {"SELF_HOSTED", "ADDED", "PINS"}:
        raise AttributeError(name)
    models = open_models()
    if name == "PINS":
        return {key: model.revision for key, model in models.items()}
    return tuple(key for key, model in models.items()
                 if name == "SELF_HOSTED" or getattr(model, "family", None) == "extended")



def open_models():
    return registry.decision_models("open_weight")


def prepares_tokens(provider: str) -> bool:
    """Whether the runtime caches CPU-prepared token sequences per payload (`prepared_tokens`)."""
    return bool(getattr(registry.discover("decision").get(provider), "prepared_tokens", False))


def checkpoint_settings(provider: str) -> dict:
    """Resolve the installed implementation and its immutable inference assets."""
    model = registry.decision_model(provider)
    if model.access != "open_weight":
        raise ValueError(f"{provider} is not an open-weight decision model")
    # Pins live in the plug-in file; config/extractors.yaml keeps an identical copy only for the
    # evaluation identity (tests/test_decision_model_hierarchy.py checks that they agree).
    settings = dict(getattr(model, "checkpoint_settings", None) or {})
    if {"model", "revision"} <= settings.keys() and (settings["model"], settings["revision"]) != (model.model, model.revision):
        # `dataclasses.replace(built_in, model=..., revision=...)` re-pins a copy to another
        # checkpoint: the inherited block describes the original checkpoint, not this one.
        settings = {}
    settings.setdefault("model", model.model)
    settings.setdefault("revision", model.revision)
    if (settings["model"] != model.model or settings["revision"] != model.revision
            or not re.fullmatch(r"[a-f0-9]{40}", model.revision)):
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
    """Open and validate the counter once, before an audit or loading weights."""
    counter = registry.decision_model(provider).counter()
    identity = getattr(counter, "identity", None)
    if not callable(counter) or not callable(getattr(counter, "count_many", None)):
        raise ValueError(f"{provider}: counter must be callable and implement count_many(payloads)")
    if (not isinstance(identity, dict) or not isinstance(identity.get("counter_id"), str)
            or not identity["counter_id"].strip()):
        raise ValueError(f"{provider}: counter.identity needs a non-empty counter_id")
    limit = checkpoint_settings(provider).get("context_tokens")
    if type(limit) is not int or limit < 1 or type(getattr(counter, "limit", None)) is not int or counter.limit != limit:
        raise ValueError(f"{provider}: counter.limit must match the pinned context_tokens")
    return counter
