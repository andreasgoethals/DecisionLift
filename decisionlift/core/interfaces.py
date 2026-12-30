"""The plug-in interfaces of DecisionLift.

A plug-in is ONE module that exposes one object satisfying the matching Protocol below:

    datasets/            DATASET     Dataset (with a DatasetMeta)
    models/decision/     MODEL       OpenWeightDecisionModel | HostedDecisionModel (base DecisionModel)
    models/embedders/    EMBEDDER    Embedder (frozen)
    models/encoders/     ENCODER     LabelTrainedEncoder (fitted inside training partitions)
    models/predictors/   PREDICTOR   Predictor (structured inputs)
    models/native/       SYSTEM      NativeTextSystem (raw text end-to-end, B4)
    evaluations/{A,B,gates}/  EVALUATION  Evaluation

`decisionlift.core.registry` discovers them in these packages, in installed distributions'
`decisionlift.plugins` entry points and in include paths, so adding one never edits dispatch
code and never needs a fork. Every model component declares the uniform capability flags of
`decisionlift.core.capabilities` (`access`, `training`, optional `capabilities`), and
evaluations select components by those flags, never by name.
Metadata must equal what the stores already record (`extractors.yaml`, `embedding_models.yaml`,
predictor settings): the registry never renames a stored identity. `Executor` is the one
interface through which work reaches a hardware platform (`decisionlift.core.platform`).
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, runtime_checkable

#: Decision-model access routes, derived from the class (`DecisionModel.access`).
KINDS = ("open_weight", "api")
PREDICTOR_FAMILIES = ("main", "text")
CATEGORY_INPUTS = ("dtype", "strings", None)


@dataclass(frozen=True)
class Resources:
    """What one decision model needs from the executor; never a scientific setting.

    `cpus`: CPU cores per GPU job (large checkpoints need 14). `torch`: the reviewed PyTorch
    release of its runtime. `max_batch`: largest verified multi-input batch (1 = no batch
    adapter). `gpu`: the accelerator class, None for API models.
    """

    gpu: str | None = None
    cpus: int = 4
    torch: str | None = None
    max_batch: int = 1

    @property
    def large(self) -> bool:
        return self.cpus > 4


@dataclass(frozen=True)
class HostedBackend:
    """A provider's client factory and guarded CLI. Empty arguments must run offline.

    `request_body(request)` builds the exact provider JSON body offline (no credential, no
    network). `decode_response(request, response)` translates a provider response into the
    common response envelope (`provider`, `model`, `version`, `settings_sha256`, `answers`,
    `usage`) under `api_mapping_version`. A `native_schema` provider instead answers in the
    shared Noul/Choice/Score schema of its request body (Jev, hosted Liquid): its replies are
    validated against `request_body` and `decode_response` is `native_response`.
    `release_check(settings, evidence)` optionally verifies release evidence a transport
    attached to each reply (`response.release_evidence`) before the reply is admitted.
    """
    name: str
    open_client: Callable[..., Any]
    campaign: Callable[[Sequence[str]], int]
    # Optional translation of a versioned provider response to the common answer schema.
    decode_response: Callable[[Any, dict], dict] | None = None
    api_mapping_version: str | None = None
    preview: Callable[[Any], dict] | None = None  # Offline call shape and qualification status.
    request_body: Callable[[Any], dict] | None = None
    native_schema: bool = False
    release_check: Callable[[dict, Any], bool] | None = None
    # Mapping versions whose stored replies must pass `release_check` (default: all).
    release_checked_mappings: tuple[str, ...] | None = None
    # How the read-only version/replay report audits the stored replies (`jev_provenance`).
    provenance: HostedProvenance | None = None
    credentials: CredentialSpec | None = None
    # Non-inference account probe. Return a sanitized report, never a response body or key.
    check_account: Callable[[str], dict] | None = None


@dataclass(frozen=True)
class HostedProvenance:
    """Version evidence of a hosted model whose server-side release can change.

    `store` is the hosted cache folder under data/; `reported_model(version)` is the model a
    pinned request must be answered by; `pinned(expected_model, version)` says whether the
    request named a complete release. `match_status` labels a matching reply (a provider whose
    reply names only the model, not the release, uses a weaker label); `catalog_evidence`
    reports model-list release evidence; `replays` marks saved robustness replay rounds.
    """

    store: str
    reported_model: Callable[[str], str]
    pinned: Callable[[str, str], bool]
    match_status: str = "match"
    catalog_evidence: bool = False
    replays: bool = False


def native_response(request, response: dict) -> dict:
    """`decode_response` of a provider that already answers in the shared answer schema."""
    return response


@dataclass(frozen=True)
class CredentialSpec:
    """Where a hosted model's API key may come from (resolution: `models.decision.hosted.key_resolution`).

    `provider` names the standard variable `DECISIONLIFT_<PROVIDER>_API_KEY` and the key in
    the user secrets file (`DECISIONLIFT_SECRETS_FILE`). `env_var` is an optional
    provider-specific variable that takes precedence over the standard one (for example
    `TYPESAFE_API_KEY`). `local_file` is an optional ignored JSON file `{"api_key": ...}`
    relative to the checkout, read only off-cluster. The key itself is never stored here.
    """

    provider: str
    env_var: str | None = None
    local_file: str | None = None


@dataclass(frozen=True)
class Pricing:
    """Published per-million-token prices in USD (None when unpriced) and their evidence."""

    input_per_million_usd: float | None = None
    output_per_million_usd: float | None = None
    source: str | None = None
    checked_on: str | None = None


@dataclass(frozen=True)
class RateLimits:
    """Documented account limits; None means organisation-specific or unpublished."""

    requests_per_second: float | None = None
    input_tokens_per_second: float | None = None
    max_request_bytes: int | None = None


@dataclass
class Loaded:
    """A decision model loaded on the allocated device.

    `model` is the publisher runtime; `settings` are the extra `request_configuration` fields
    recorded with every response; `decode` and `request_class` serve runtimes that need them.
    """

    model: Any
    settings: dict = field(default_factory=dict)
    decode: Any = None
    request_class: Any = None


# -- decision models -----------------------------------------------------------------------
#: Validation policies recorded with decoded responses (`features.questions.provider`). The
#: historical default names are store identities; a model with other rounding overrides them.
DEFAULT_PROBABILITY_POLICY = "jev-two-decimal-simplex-v1"
DEFAULT_SCORE_POLICY = "jev-two-decimal-envelope-v1"


def _deprecated(old: str, new: str) -> None:
    import warnings

    warnings.warn(f"DecisionModel.{old} is deprecated; use {new}", DeprecationWarning, stacklevel=3)


class DecisionModel:
    """Base of every decision model: given a row description, a question and its admissible
    answers it returns a probability for each answer.

    A plug-in file exports `MODEL`, an instance of one of the two concrete access routes:

        DecisionModel                    name, model, revision, provider, order, task_types,
        |                                probability_decimals, predict(), presentation hooks
        +-- OpenWeightDecisionModel      access "open_weight": weights hosted on your GPU;
        |                                revision = immutable checkpoint pin, resources,
        |                                counter/load, optional hidden_states
        +-- HostedDecisionModel          access "api": a provider's endpoint; backend
                                         (client, request_body, decode_response,
                                         api_mapping_version), credentials, pricing,
                                         rate_limits, optional `serves` (the open-weight
                                         model this API route serves)

    `access` is derived from the class, never declared twice. `revision` is the one identity
    field shared with every other component kind (`version` and `kind` remain read-only,
    deprecated aliases). `name` is the store key of response stores and feature blocks.

    `predict(client, payload, question)` turns one label-free request into the publisher
    response (`answers` with the shared Noul/Choice/Score schema and `usage`); for an
    open-weight model `client` holds what `load` returned. The probability readout is
    `features.questions.provider.response_features`; `probability_decimals` declares a
    documented/observed rounding precision (None: strict sum-to-one checks).
    Declare `score_decimals` only when the scalar uses a different precision.

    Presentation hooks replace name-keyed dispatch in the evaluations: `preview(request)`
    (offline call shape), `native_input(counter, payload)` (digest of the exact model input
    used by A2), `present_fields(client, payload)` and `present_fields_in_batch(...)` (A2
    field-order intervention at the native interface), `packs_by_token_budget` (native
    length-sorted micro-batching). The defaults state that a model has no such interface.
    """

    access: ClassVar[str] = ""
    training: ClassVar[str] = "zero_shot"
    capabilities: ClassVar[frozenset] = frozenset()
    task_types: ClassVar[tuple[str, ...]] = (
        "binary_classification", "multiclass_classification", "regression")
    probability_policy: ClassVar[str] = DEFAULT_PROBABILITY_POLICY
    score_policy: ClassVar[str] = DEFAULT_SCORE_POLICY
    packs_by_token_budget: ClassVar[bool] = False
    probability_decimals: int | None = None
    provider: str = ""
    family: str = ""
    order: int = 1000
    resources: Resources = Resources()

    @property
    def version(self) -> str:
        """Deprecated alias of `revision`."""
        _deprecated("version", "revision")
        return self.revision

    @property
    def kind(self) -> str:
        """Deprecated alias of `access` (derived from the class)."""
        _deprecated("kind", "access")
        return self.access

    def predict(self, client, payload: dict, question: dict) -> dict:
        raise NotImplementedError(f"{self.name} does not implement predict")

    def predict_many(self, client, payloads: list, questions: list, counts: list) -> list[dict]:
        """A verified batch; only called when `resources.max_batch > 1`."""
        raise ValueError(f"{self.name} has no verified multi-input batch adapter")

    # -- presentation hooks -------------------------------------------------------------------
    def preview(self, request) -> dict:
        """The documented offline call shape of one request (no credential, network or weights)."""
        raise ValueError("Unknown extractor")

    def native_input(self, counter, payload: dict) -> str:
        """Digest of the exact native model input (A2 tokenizer-input observability)."""
        from decisionlift.core.utils.serialization import digest

        if callable(getattr(counter, "prepare", None)):
            return digest(counter.prepare(payload)["ids"])
        if not (callable(getattr(counter, "render_parts", None)) and callable(getattr(counter, "tokenizer", None))):
            raise ValueError("No native-input interface for A2. Implement native_input(counter, payload).")
        parts = counter.render_parts(payload)
        return digest([counter.tokenizer(s, add_special_tokens=special, truncation=False)["input_ids"]
                       for s, special in parts])

    @property
    def presents_fields(self) -> bool:
        """Whether `present_fields` reaches the native ordered-state interface."""
        return type(self).present_fields is not DecisionModel.present_fields

    def present_fields(self, client, payload: dict):
        """A `Presentation` that keeps the payload's field order at the native interface."""
        raise ValueError(f"No explicit ordered-state interface for {self.name}")

    def present_fields_in_batch(self, client, payloads, questions, counts, position, presentation):
        """Raw publisher outputs of a batch whose `position` member is `presentation`."""
        raise ValueError("Publisher has no verified ordered-field batch interface")


def validate_predictor_settings(name, settings):
    """Minimum settings consumed by the fold runner, without importing an estimator."""
    packages = settings.get("packages") if isinstance(settings, dict) else None
    if not isinstance(packages, dict) or not packages or not all(
        isinstance(x, str) and x.strip() for pair in packages.items() for x in pair
    ):
        raise ValueError(f"{name} must declare pinned packages in runtime_settings for a benchmark fit")
    if type(settings.get("threads")) is not int or settings["threads"] < 1:
        raise ValueError(f"{name} must declare a positive runtime thread count")
    if not isinstance(settings.get("device"), str) or not settings["device"].strip():
        raise ValueError(f"{name} must declare a device in runtime_settings")


def validate_embedding_settings(name, settings):
    """External frozen encoders need their own long-text policy."""
    required = {"max_tokens", "batch_size", "prefix", "pooling", "long_text", "normalization"}
    if not isinstance(settings, dict) or not required <= settings.keys():
        raise ValueError(f"{name} must declare its embedding and long-text settings: {sorted(required)}")
    if any(type(settings[k]) is not int or settings[k] < 1 for k in ("batch_size", "max_tokens")):
        raise ValueError(f"{name} needs a positive batch_size and max_tokens")


class TokenCounter(Protocol):
    """Pinned, offline tokenizer used by request audits and open-weight inference."""

    limit: int  # Same context budget as checkpoint_settings["context_tokens"].
    identity: dict  # Includes the immutable counter_id.

    def __call__(self, payload: dict) -> int: ...

    def count_many(self, payloads: list[dict]) -> Sequence[int]: ...


class OpenWeightDecisionModel(DecisionModel):
    """A decision model whose pinned weights you host (GPU by default).

    Declare `revision` (the immutable checkpoint pin, e.g. a 40-hex Hugging Face commit),
    `resources` (accelerator class, CPUs, tested PyTorch, verified batch size) and
    `checkpoint_settings` (runtime/checkpoint settings: context limit, base model and runtime
    revisions, calibration...) in the plug-in file. Implement `counter`, `asset_urls`,
    `stage_tokenizer`, `load` and `predict`. Declare `capabilities={"hidden_states"}` with a
    `HiddenStates` declaration when internal representations can be read.
    """

    access: ClassVar[str] = "open_weight"
    resources: Resources = Resources(gpu="cuda")
    hidden_states: Any = None
    checkpoint_settings: Any = MappingProxyType({})

    # Files that must agree byte for byte with the independently staged tokenizer.
    required_tokenizer_files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    audit_runtime_assets = True

    def counter(self) -> TokenCounter:
        """The exact offline token counter whose identity the token audits recorded."""
        raise NotImplementedError(f"{self.name} does not implement counter")

    def asset_urls(self) -> dict[str, str]:
        """Pinned tokenizer/source assets (never weights)."""
        return {}

    def stage_tokenizer(self) -> None:
        """Stage the pinned tokenizer/source assets; loads no weights."""
        return None

    def load(self, folder, counter, candidate: dict, torch) -> Loaded:
        """Load verified weights from `folder` on the allocated GPU."""
        raise NotImplementedError(f"{self.name} does not implement load")


class HostedDecisionModel(DecisionModel):
    """A decision model called through a provider's API (no local weights).

    `revision` is the provider's immutable release identifier. `backend` (a `HostedBackend`)
    opens the guarded client, builds the offline request body and decodes responses under its
    `api_mapping_version`. `credentials` (a `CredentialSpec`) says where the API key may come
    from; `pricing` and `rate_limits` record the documented terms. `serves` names the
    registered open-weight model this API route serves, if any, so results can be linked.
    """

    access: ClassVar[str] = "api"
    resources: Resources = Resources(gpu=None, cpus=1)
    backend: HostedBackend | None = None
    credentials: CredentialSpec | None = None
    pricing: Pricing | None = None
    rate_limits: RateLimits | None = None
    serves: str | None = None
    # Optional provider claim. A link alone says nothing about the exact deployed bytes.
    serves_revision: str | None = None

    @property
    def api_mapping_version(self) -> str | None:
        return getattr(self.backend, "api_mapping_version", None)

    def decode_response(self, request, response: dict) -> dict:
        decode = getattr(self.backend, "decode_response", None)
        if not callable(decode):
            raise ValueError(f"{self.name} has no response decoder")
        return decode(request, response)

    def preview(self, request) -> dict:
        offline = getattr(self.backend, "preview", None)
        if callable(offline):
            return offline(request)
        return super().preview(request)

    def counter(self):
        raise ValueError(f"{self.name}: the publisher tokenizer is not public; no exact counter")

    def asset_urls(self):
        return {}

    def stage_tokenizer(self):
        return None

    def load(self, folder, counter, candidate, torch):
        raise ValueError(f"{self.name} is an API model; use the hosted client")

    def predict(self, client, payload, question):
        raise ValueError(f"{self.name} is an API model; use the hosted client")


DECISION_ACCESS = {"open_weight": OpenWeightDecisionModel, "api": HostedDecisionModel}

#: Attributes the legacy adapter answers itself instead of forwarding.
_ADAPTER_OWN = frozenset({"_wrapped", "_backend", "backend", "access", "kind", "version", "revision", "presents_fields",
                          "__class__", "__dict__", "__repr__"})


class _LegacyDecisionModel:
    """Forward every attribute to an older duck-typed plug-in that declared `access`/`kind`."""

    def __init__(self, plugin):
        object.__setattr__(self, "_wrapped", plugin)

    def __getattribute__(self, name):
        if name in _ADAPTER_OWN or name.startswith("__"):
            return object.__getattribute__(self, name)
        wrapped = object.__getattribute__(self, "_wrapped")
        try:
            return getattr(wrapped, name)
        except AttributeError:
            return object.__getattribute__(self, name)

    @property
    def revision(self):
        wrapped = object.__getattribute__(self, "_wrapped")
        found = getattr(wrapped, "revision", None)
        return found if found is not None else getattr(wrapped, "version", None)

    @property
    def version(self):
        return self.revision

    @property
    def kind(self):
        return self.access

    @property
    def backend(self):
        found = getattr(object.__getattribute__(self, "_wrapped"), "backend", None)
        return found if found is not None else self.__dict__.get("_backend")

    @property
    def presents_fields(self):
        return callable(getattr(object.__getattribute__(self, "_wrapped"), "present_fields", None))

    def __repr__(self):
        return f"{type(self).__name__}({object.__getattribute__(self, '_wrapped')!r})"


class LegacyOpenWeightDecisionModel(_LegacyDecisionModel, OpenWeightDecisionModel):
    """Adapter of a pre-hierarchy open-weight plug-in (deprecated)."""


class LegacyHostedDecisionModel(_LegacyDecisionModel, HostedDecisionModel):
    """Adapter of a pre-hierarchy API plug-in (deprecated); its backend is the module's
    `HOSTED_BACKEND` of the same name when it declares none."""


def as_decision_model(plugin, *, origin: str = "a plug-in"):
    """Return `plugin` when it subclasses `DecisionModel`; adapt an older duck-typed plug-in
    that declared `access` (or `kind`) with a DeprecationWarning; refuse anything else."""
    if isinstance(plugin, DecisionModel):
        return plugin
    access = getattr(plugin, "access", None) or getattr(plugin, "kind", None)
    if access not in DECISION_ACCESS:
        raise ValueError(f"{origin}: {getattr(plugin, 'name', plugin)!r} must subclass "
                         "OpenWeightDecisionModel or HostedDecisionModel (or declare access)")
    import warnings

    warnings.warn(f"{origin}: decision model {getattr(plugin, 'name', plugin)!r} should subclass "
                  f"{DECISION_ACCESS[access].__name__}; the access={access!r} adapter is deprecated",
                  DeprecationWarning, stacklevel=2)
    adapter = LegacyOpenWeightDecisionModel if access == "open_weight" else LegacyHostedDecisionModel
    return adapter(plugin)


def decision_problems(model) -> list[str]:
    """Registration problems of a decision model (empty when it is well-formed)."""
    name = getattr(model, "name", repr(model))
    problems = []
    revision = getattr(model, "revision", None)
    if not isinstance(revision, str) or not revision.strip():
        problems.append(f"{name}: declare a non-empty revision "
                        + ("(the immutable checkpoint pin)" if model.access == "open_weight"
                           else "(the provider's release)"))
    if not callable(getattr(model, "predict", None)):
        problems.append(f"{name}: missing predict")
    serves = getattr(model, "serves", None)
    pin = getattr(model, "serves_revision", None)
    if serves is not None and (model.access != "api" or not isinstance(serves, str)
                               or not serves.strip() or serves == name):
        problems.append(f"{name}: serves must name a separate open-weight model")
    if pin is not None and (not serves or not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{40}", pin)):
        problems.append(f"{name}: serves_revision requires a model and its immutable checkpoint commit")
    if model.access == "api":
        backend = getattr(model, "backend", None)
        if backend is None:
            problems.append(f"{name}: a hosted model needs a backend (HostedBackend)")
        elif not callable(getattr(backend, "decode_response", None)):
            problems.append(f"{name}: a hosted model's backend needs decode_response")
        if backend is not None and getattr(backend, "name", name) != name:
            problems.append(f"{name}: backend name {backend.name!r} differs from the model name")
        credential = getattr(backend, "credentials", None)
        if credential is not None and getattr(model, "credentials", None) not in (None, credential):
            problems.append(f"{name}: model and backend declare different credential sources")
    unknown = set(getattr(model, "task_types", ()) or ()) - set(TASK_TYPES)
    if unknown:
        problems.append(f"{name}: unknown task types {sorted(unknown)}")
    return problems


def check_decision_model(model) -> dict:
    """Validate the adapter without loading weights, opening an API client or touching the study.

    Catalogue entries can describe an unfinished adapter. Use this stricter check before
    staging a model. Native numerical tests and permission to run remain separate.
    """
    from decisionlift.core.capabilities import validate

    model = as_decision_model(model)
    problems = decision_problems(model) + validate(model, "decision")
    name = getattr(model, "name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        problems.append("name must be a single safe store key")
    if not isinstance(getattr(model, "model", None), str) or not model.model.strip():
        problems.append("missing model identifier")
    if not getattr(model, "task_types", ()):
        problems.append("declare at least one task type")

    def require(adapter, method, count):
        callback = getattr(adapter, method, None)
        if not callable(callback) or getattr(callback, "__func__", None) in (
            DecisionModel.predict, DecisionModel.predict_many, OpenWeightDecisionModel.counter,
            OpenWeightDecisionModel.load,
        ):
            problems.append(f"implement {method}")
            return
        try:
            inspect.signature(callback).bind(*([None] * count))
        except (TypeError, ValueError):
            problems.append(f"{method} must accept {count} positional arguments")

    resources = getattr(model, "resources", None)
    for resource in ("cpus", "max_batch"):
        value = getattr(resources, resource, None)
        if type(value) is not int or value < 1:
            problems.append(f"resources.{resource} must be a positive integer")
    if model.access == "open_weight":
        if not re.fullmatch(r"[a-f0-9]{40}", str(getattr(model, "revision", ""))):
            problems.append("use an immutable 40-character checkpoint revision")
        for method, count in (("counter", 0), ("asset_urls", 0), ("stage_tokenizer", 0),
                              ("load", 4), ("predict", 3)):
            require(model, method, count)
        if isinstance(getattr(resources, "max_batch", None), int) and resources.max_batch > 1:
            require(model, "predict_many", 4)
    elif model.access == "api":
        backend = getattr(model, "backend", None)
        require(backend, "decode_response", 2)
        require(backend, "campaign", 1)
        if not callable(getattr(backend, "open_client", None)):
            problems.append("implement open_client")
    else:
        problems.append("choose OpenWeightDecisionModel or HostedDecisionModel")
    if problems:
        raise ValueError(f"{name}: " + ", ".join(problems))
    return {"name": name, "model": model.model, "revision": model.revision,
            "serves": getattr(model, "serves", None), "serves_revision": getattr(model, "serves_revision", None),
            "access": model.access, "tasks": list(model.task_types), "max_batch": resources.max_batch,
            "adapter": "checked_offline", "inference_tested": False}


class EmbeddingRuntime(Protocol):
    """Loaded once per process. Each nonempty text yields one row in the same order."""

    identity: dict

    def embed(self, texts: list[str]) -> Any: ...


@runtime_checkable
class Embedder(Protocol):
    """A text embedder; zero-shot embedders' vectors are features or PCA inputs (B2).

    A frozen encoder outside the study catalogue supplies the six settings in
    `EmbedderPlugin` for pooling, batching, token limits and handling long text.
    A label-trained embedder (`training: label_trained`) also defines `fit(dataset, fold)`
    and is planned in B3 instead.
    """

    name: str  # Encoder ID of the embedding stores (embedding_models.yaml key).
    model: str
    revision: str
    dimension: int
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained


    def open_encoder(self, settings: dict) -> EmbeddingRuntime: ...


#: Sources a label-trained encoder can adapt. An adapted decision model may instead live in
#: models/decision/ declaring `training: label_trained`; B3 selects both the same way.
ENCODER_SOURCES = ("embedder", "decision_model")


@runtime_checkable
class LabelTrainedEncoder(Protocol):
    """A text encoder fitted to dataset labels ONLY inside each outer training partition (B3).

    `source` names what is adapted: an `embedder` (TAR adapts E5-small-v2) or, once
    implemented, a `decision_model` (an adapted decision model; no implementation yet).
    `base` is the registered name of that embedder or decision model. Declare the vector
    width before PCA as a positive integer `dimension` or implement `output_dimension(dataset_id)`.
    """

    name: str  # Encoder ID of the representation stores.
    revision: str  # Immutable recipe or checkpoint identity for published records.
    source: str  # embedder | decision_model
    base: str
    order: int
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained

    def fit(self, dataset, fold, **options) -> Any:
        """Train on the outer TRAINING partition of `fold` only and save that fold's bundle."""

    def read_bundle(self, dataset, split, fold) -> Any:
        """Read a bundle bound to the exact training rows in this outer fold."""

    def control(self, estimator, dataset, split, bundles, arm) -> Any:
        """Provide the fold-specific features to the downstream predictor."""

    def representation(self, arm, cfg) -> dict:
        """Describe the scientific feature recipe saved with the predictions."""

    def validate_dataset(self, dataset) -> dict:
        """Verify every fold and its PCA evidence for B0, returning the dataset receipt."""


@runtime_checkable
class NativeTextSystem(Protocol):
    """A whole-system reference that reads raw text and structured inputs end to end (B4)."""

    name: str  # model_id of prediction stores.
    revision: str  # Immutable recipe or checkpoint identity for published records.
    family: str  # always "text"
    categories: str | None
    cpu_only: bool
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained

    def build(self, task: str, settings: dict, encoder, n_train: int) -> Any:
        """The unfitted publisher estimator; imports optional packages only here."""


@runtime_checkable
class Predictor(Protocol):
    """A learner outside the study catalogue supplies pinned runtime_settings. See PredictorPlugin."""

    name: str  # model_id of prediction stores.
    revision: str  # Immutable recipe or checkpoint identity for published records.
    family: str  # main (structured inputs) | text (raw text end-to-end)
    categories: str | None  # dtype | strings | None: how categorical columns reach it.
    cpu_only: bool
    access: str  # open_weight | api
    training: str  # zero_shot | label_trained

    def build(self, task: str, settings: dict, encoder, n_train: int) -> Any:
        """The unfitted publisher estimator; imports optional packages only here."""


# -- datasets ------------------------------------------------------------------------------
TASK_TYPES = ("binary_classification", "multiclass_classification", "regression")


@dataclass(frozen=True)
class ClassMeaning:
    """One ORIGINAL class value (typed, never renamed) and its sourced meaning."""

    value: Any
    description: str


@dataclass(frozen=True)
class DatasetMeta:
    """Everything a framework user needs to know about a dataset before loading it.

    `classes` keep the original vocabulary in its stored order with sourced meanings (empty
    for regression, and for a catalogued dataset without reviewed semantics). `licence` is
    None until the licence has been verified at the pinned source. `selected` marks
    membership of the default suite; a catalogued but unselected dataset stays loadable for
    descriptive audits.
    """

    name: str  # Dataset ID used by every store (e.g. BIN_TEXT_FAKE_JOB_POSTING).
    display_name: str
    collection: str
    source: str  # Canonical source reference (repository or archive slug).
    revision: str  # Pinned source revision (archive version / commit).
    task_type: str  # binary_classification | multiclass_classification | regression
    target: str
    text_columns: tuple[str, ...]
    classes: tuple[ClassMeaning, ...] = ()
    licence: str | None = None
    split_protocol: str = "shared_outer_folds"
    selected: bool = True
    non_text_columns: tuple[str, ...] | None = None
    rows: int | None = None
    licence_source: str | None = None


@runtime_checkable
class Dataset(Protocol):
    meta: DatasetMeta
    order: int

    def load(self, *, allow_download: bool = False) -> Any:
        """The pinned, verified dataset (frame, task metadata, source identity)."""


# -- evaluations ---------------------------------------------------------------------------
@runtime_checkable
class Evaluation(Protocol):
    """One experiment or gate: a name used literally as phase ID, config, output and notebook.

    `requires` lists the registry kinds it consumes (`datasets`, `decision`, `embedders`,
    `encoders`, `predictors`, `native`), derived from capability selections; `components()`
    lists the matching registered components; `version()` is the declared config version that
    enters every run identity.
    """

    name: str
    group: str  # A | B | gates
    title: str
    requires: tuple[str, ...]

    def version(self) -> int: ...

    def components(self) -> dict[str, list[str]]: ...

    def plan(self, **options) -> dict: ...


@runtime_checkable
class CellEvaluation(Evaluation, Protocol):
    """Compute one score record for an explicitly selected suite cell."""

    def cell(self, *, component: str, dataset: str, suite: str, root: Path) -> Any: ...


class ReexecutionUnavailable(RuntimeError):
    """The selected inference runtime or accepted data required for a fresh fit is unavailable."""


@runtime_checkable
class ReexecutableEvaluation(Evaluation, Protocol):
    """Return a DataFrame of fresh, row-keyed held-out predictions for a verification plan."""

    def reexecute(self, *, plan: dict) -> Any: ...


class _CommandCheck(type(Protocol)):
    """`isinstance` additionally requires at least one entry point.

    A runtime protocol checks only that data members exist, and every `EvaluationSpec` has
    `entry_points` (empty by default), so without this every evaluation would qualify.
    """

    def __instancecheck__(cls, instance):
        return super().__instancecheck__(instance) and bool(getattr(instance, "entry_points", ()))


@runtime_checkable
class CommandEvaluation(Evaluation, Protocol, metaclass=_CommandCheck):
    """Default module and arguments for evaluations that expose a production command."""

    entry_points: tuple[str, ...]
    entry_args: tuple[str, ...]


# -- execution -----------------------------------------------------------------------------
@runtime_checkable
class Intervention(Protocol):
    """One named A2 perturbation and its mapping back to the original answer order."""

    name: str

    def eligible(self, question: dict, fields: list[str]) -> bool: ...
    def transform(self, payload: dict) -> dict: ...
    def align(self, probabilities: list[float]) -> list[float]: ...


@runtime_checkable
class Executor(Protocol):
    """Runs one command with declared resources; returns an identifier of the submitted work."""

    name: str

    def submit(self, command: list[str], *, resources: dict | None = None,
               dependencies: list[str] | None = None) -> str: ...


@runtime_checkable
class BatchCellExecutor(Executor, Protocol):
    """Optional batch interface for packaging a component cell and showing its submission."""

    def cell_job(self, command: list[str], name: str) -> tuple[list[str], dict]: ...
    def command(self, command: list[str], *, resources: dict | None = None,
                dependencies: list[str] | None = None) -> list[str]: ...
