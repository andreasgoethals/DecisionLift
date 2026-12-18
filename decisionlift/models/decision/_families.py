"""Shared runtime families of the decision-model plug-ins (one module per model imports one).

Each family turns the identical publisher calls of the former `SelfHostedClient` branches
into the `decisionlift.core.interfaces.DecisionModel` methods. The runtimes themselves stay in
`decisionlift/models/decision/runtimes/` with their declared implementation identities, so recorded
counter IDs, settings and response identities are unchanged.
"""

from __future__ import annotations

import functools
import inspect
import json
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from decisionlift.core.interfaces import (
    DEFAULT_PROBABILITY_POLICY,
    DEFAULT_SCORE_POLICY,
    HostedBackend,
    HostedDecisionModel,
    Loaded,
    OpenWeightDecisionModel,
    Resources,
)
from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import canonical_json, file_sha256
from decisionlift.features.questions.provider import QUESTION_ID, semantic_question
from decisionlift.models._publisher import load_package


@dataclass(frozen=True)
class DecisionResources(Resources):
    """Accelerator capability and tested PyTorch release of a built-in open runtime."""

    gpu: str | None = "cuda"
    torch: str | None = "2.12.1"

#: The newer PyTorch release of the Blackwell-era runtimes (formerly in runtime_profiles).
NEW_TORCH = "2.14.0"
PERPLEXITY_SOURCE = (
    "https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b/blob/"
    "14c9d90137962d300f3de95633f7b6535e80c5ce/source/src/autojev/model.py"
)


def _questions(payload, question):
    return {"state": payload["state"], "questions": {QUESTION_ID: question}}


def _request_parts(request):
    """`(payload, state, questions)` of one label-free request, for offline previews."""
    payload = json.loads(request.payload_json)
    return payload, payload["state"], {QUESTION_ID: semantic_question(payload["question"])}


def _presentation():
    from decisionlift.models.decision.runtimes import presentation

    return presentation


@dataclass(frozen=True)
class DecisionPlugin(OpenWeightDecisionModel):
    """Metadata shared by every built-in open-weight model; families add the runtime calls.

    `revision` is the immutable checkpoint pin; `checkpoint_settings` hold the runtime and
    checkpoint settings the paper configuration records for this model (`extractors.yaml`
    must equal them; `tests/test_plugins.py` checks it).
    """

    name: str
    model: str
    revision: str
    provider: str
    order: int
    resources: Resources = field(default_factory=DecisionResources)
    family: str = ""
    probability_decimals: int | None = None
    #: Names of the bounded rounding policies recorded with validated responses.
    probability_policy: str = DEFAULT_PROBABILITY_POLICY
    score_policy: str = DEFAULT_SCORE_POLICY
    checkpoint_settings: dict = field(default_factory=dict, compare=False, hash=False)
    #: Capability flags (`decisionlift.core.capabilities`); class-level, so no recorded field
    #: of the plug-in changes. A label-trained (adapted) decision model overrides `training`.
    training: ClassVar[str] = "zero_shot"
    capabilities: ClassVar[frozenset] = frozenset()
    audit_runtime_assets: ClassVar[bool] = False


# ----------------------------------------------------------------- shared registry runtimes
@dataclass(frozen=True)
class _RegistryAssets(DecisionPlugin):
    """Counters and assets from the original registry (liquid, strands, perplexity, open, extended)."""

    def counter(self):
        from decisionlift.models.decision.runtimes import registry

        return registry.ExactCounter(self.name)

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import registry

        return registry.asset_urls(self.name)

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import registry

        registry.stage_tokenizers([self.name])


@dataclass(frozen=True)
class Arena(DecisionPlugin):
    audit_runtime_assets: ClassVar[bool] = True
    family: str = "arena"
    #: KnowLine renders one prompt through its engine; Sieve reads native multi-order units.
    engine_render: bool = False

    def native_input(self, counter, payload):
        from decisionlift.core.utils.serialization import digest

        return digest(_presentation().arena_inputs(counter, payload, engine_render=self.engine_render))

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {"transport": "self_hosted_publisher_forward",
                "arguments": {"state": state, "questions": questions},
                "reference": self.checkpoint_settings["reference"],
                "live_verified": False}

    def counter(self):
        from decisionlift.models.decision.runtimes import arena

        return arena.Counter(self.name)

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import arena

        return arena.asset_urls(self.name)

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import arena

        arena.stage_tokenizer(self.name)

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import arena

        return Loaded(arena.Runtime(self.name, folder, counter),
                      {"additional_runtime_sha256": arena.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))


@dataclass(frozen=True)
class Frontier(DecisionPlugin):
    audit_runtime_assets: ClassVar[bool] = True
    family: str = "frontier"

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {"transport": "self_hosted_publisher_forward",
                "arguments": {"state": state, "questions": questions},
                "reference": self.checkpoint_settings["reference"],
                "live_verified": False}

    def counter(self):
        from decisionlift.models.decision.runtimes import frontier

        return frontier.Counter(self.name)

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import frontier

        return frontier.asset_urls(self.name)

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import frontier

        frontier.stage_tokenizer(self.name)

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import frontier

        return Loaded(frontier.Runtime(self.name, folder, counter),
                      {"additional_runtime_sha256": frontier.INFERENCE_IDENTITIES[self.name]})

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))


@dataclass(frozen=True)
class Glide(DecisionPlugin):
    audit_runtime_assets: ClassVar[bool] = True
    family: str = "glide"
    #: The native runtime length-sorts each API batch and packs it by a token budget (A2 replay).
    packs_by_token_budget: ClassVar[bool] = True

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {
            "transport": "self_hosted_publisher_decision_readout",
            "initialization": "Runtime(staged_checkpoint, audited_counter)",
            "call": "runtime.predict(arguments)",
            "arguments": {"state": state, "questions": questions},
            "pin_requirement": "GLiDE checkpoint, native prompt/readout/recurrence sources and isolated container",
            "runtime_requirements": [
                "Text only; complete prompt at most 39992 tokens plus eight reserved positions.",
                "Native 255-way readout with pinned recurrent depth; no autoregressive generation.",
                "Keep native probabilities/confidence; map score to its weighted mean and preserve the native response.",
            ],
            "reference": "https://huggingface.co/fastino/GLiDE-27B",
            "live_verified": False,
        }

    def counter(self):
        from decisionlift.models.decision.runtimes import glide

        return glide.Counter()

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import glide

        return glide.asset_urls()

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import glide

        glide.stage_tokenizer()

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import glide

        return Loaded(glide.Runtime(folder, counter), {
            "additional_runtime_sha256": glide.IMPLEMENTATION_SHA256,
            "native_midloop": glide.MIDLOOP,
            "score_readout": "mean_from_native_probabilities_preserving_modal_response",
        })

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))

    def predict_many(self, client, payloads, questions, counts):
        return client.model.predict_many([_questions(p, q) for p, q in zip(payloads, questions, strict=True)])


@dataclass(frozen=True)
class Extended(_RegistryAssets):
    """Staged publisher code behind `ExtendedRuntime`."""

    audit_runtime_assets: ClassVar[bool] = True
    #: CPU-prepared token sequences are cached per payload (token audits and shards).
    prepared_tokens: ClassVar[bool] = True

    family: str = "extended"

    def present_fields(self, client, payload):
        return _presentation().extended(client, payload)

    def preview(self, request):
        _, _, questions = _request_parts(request)
        return {
            "transport": "self_hosted_pinned_open_weights",
            "initialization": "runtime = ExtendedRuntime(provider, staged_checkpoint, audited_counter)",
            "call": "runtime.predict_payload(arguments)",
            "arguments": json.loads(request.payload_json),
            "native_question_semantics": questions,
            "reference": self.checkpoint_settings["reference"],
            "pin_requirement": "checkpoint revision, source files, tokenizer, container and CPU-prepared-token hashes",
            "runtime_requirements": [
                "Reuse the exact publisher renderer and complete answer descriptions.",
                "Reject overflow; retain every class probability and publisher calibration.",
                "Use offline staged weights on an allocated B200; pass Experiment 0 before extraction.",
            ],
            "live_verified": False,
        }

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import extended

        return Loaded(extended.ExtendedRuntime(self.name, folder, counter),
                      {"additional_runtime_sha256": extended.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        if question != semantic_question(payload["question"]):
            raise ValueError("The explicit question differs from the audited request payload")
        return client.model.predict_payload(payload)


def _liquid_model(folder, torch):
    from transformers import AutoModel

    return (AutoModel.from_pretrained(str(folder), local_files_only=True, trust_remote_code=True,
                                      dtype=torch.bfloat16).to("cuda").eval())


@dataclass(frozen=True)
class Liquid(_RegistryAssets):
    """Liquid's native `system_one` runner with the publisher's default readout."""

    family: str = "liquid"
    #: Expected-direction `mean` score readout instead of the publisher default.
    mean_readout: ClassVar[bool] = False
    reference_model: ClassVar[str] = "d1-3B"

    def present_fields(self, client, payload):
        return _presentation().liquid(client, payload, mean_readout=self.mean_readout)

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {
            "transport": "self_hosted_python_model.system_one",
            "call": "model.system_one(**arguments)",
            "arguments": {"state": canonical_json(state), "questions": questions,
                          **({"score_readout": "mean"} if self.mean_readout else {})},
            "pin_requirement": "checkpoint revision and custom inference code hash",
            "runtime_requirements": [
                "Load the staged pinned checkpoint with the publisher's custom decision implementation."
            ],
            "reference": "https://huggingface.co/LiquidAI/" + self.reference_model,
            "live_verified": False,
        }

    def load(self, folder, counter, candidate, torch):
        return Loaded(_liquid_model(folder, torch))

    def predict(self, client, payload, question):
        return client.model.system_one(state=canonical_json(payload["state"]),
                                       questions={QUESTION_ID: question})


@dataclass(frozen=True)
class LiquidMean(Liquid):
    """Liquid's native runner with the expected-direction `mean` score readout."""

    audit_runtime_assets: ClassVar[bool] = True
    mean_readout: ClassVar[bool] = True
    reference_model: ClassVar[str] = "d1-2B"

    def counter(self):
        from decisionlift.models.decision.runtimes import liquid_lfm3

        return liquid_lfm3.Counter()

    def asset_urls(self):
        from decisionlift.models.decision.runtimes import liquid_lfm3

        return liquid_lfm3.asset_urls()

    def stage_tokenizer(self):
        from decisionlift.models.decision.runtimes import liquid_lfm3

        liquid_lfm3.stage_tokenizer()

    def load(self, folder, counter, candidate, torch):
        return Loaded(_liquid_model(folder, torch), {"score_readout": "mean"})

    def predict(self, client, payload, question):
        return client.model.system_one(state=canonical_json(payload["state"]),
                                       questions={QUESTION_ID: question}, score_readout="mean")


@dataclass(frozen=True)
class Perplexity(_RegistryAssets):
    """The publisher's `autojev` scorer, checked against the audited renderer."""

    family: str = "perplexity"

    def present_fields(self, client, payload):
        return _presentation().perplexity(client, payload)

    def present_fields_in_batch(self, client, payloads, questions, counts, position, presentation):
        # Measure the actual mask for every companion, as in ordinary inference.
        # Equal batch totals can hide two rows with swapped token counts.
        return self._predict_rows(client, payloads, questions, expected=list(counts),
                                  ordered=(position, presentation.batch_row))

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {
            "transport": "self_hosted_publisher_inference",
            "imports": "from autojev.model import DecisionModel, answer",
            "module_path": "<staged-pinned-checkpoint>/source/src",
            "initialization": "model = DecisionModel(checkpoint, device='cuda')",
            "call": "probabilities = model.predict(**arguments)[0]",
            "arguments": {
                "rows": [{"state": canonical_json(state), "question": questions[QUESTION_ID]}],
                "batch_size": 1,
            },
            "decode": "answer(arguments['rows'][0]['question'], probabilities)",
            "runtime_requirements": [
                "Use the pinned publisher runtime and checkpoint, in an isolated environment.",
                "Preserve saved noncausal attention and calibration; do not override temperature.",
                "prepare rejects inputs exceeding 8192 tokens without truncation.",
            ],
            "reference": PERPLEXITY_SOURCE,
            "live_verified": False,
        }

    def load(self, folder, counter, candidate, torch):
        source = folder / "source" / "src"
        load_package("autojev", source / "autojev")
        from autojev.model import DecisionModel, answer

        if Path(inspect.getfile(DecisionModel)).resolve() != (source / "autojev" / "model.py").resolve():
            raise ValueError("A different Perplexity runtime is already imported")
        if file_sha256(source / "autojev" / "model.py") != file_sha256(
            paths.tokenizer_dir(self.name) / "publisher_model.py"
        ):
            raise ValueError("Perplexity runtime differs from the audited renderer")
        return Loaded(DecisionModel(folder, device="cuda"), decode=answer)

    def predict(self, client, payload, question):
        return self._predict_rows(client, [payload], [question], expected=None)[0]

    def predict_many(self, client, payloads, questions, counts):
        return self._predict_rows(client, payloads, questions, expected=list(counts))

    @staticmethod
    def _predict_rows(client, payloads, questions, expected, *, ordered=None):
        rows = [{"state": canonical_json(p["state"]), "question": q}
                for p, q in zip(payloads, questions, strict=True)]
        if ordered is not None:
            position, row = ordered
            rows[position] = row
        owner = threading.get_ident()
        observed = []

        def observe_batch(_module, args):
            if threading.get_ident() == owner:
                # The pinned publisher prepares this padded batch inside predict().
                # Count the actual non-padding tokens before running the backbone.
                counts = args[0].inputs["attention_mask"].sum(1).tolist()
                if ordered is not None and sum(counts) != sum(expected):
                    raise ValueError("Ordered-field batch token count differs from the native input")
                if len(counts) != len(rows) or (expected is not None and counts != expected):
                    raise ValueError("Per-request inference token count differs from audit")
                observed.append(counts)

        handle = client.model.register_forward_pre_hook(observe_batch)
        try:
            vectors = client.model.predict(rows, batch_size=len(rows))
        finally:
            handle.remove()
        if len(observed) != 1:
            raise ValueError("Expected one native Perplexity forward for the requested batch")
        return [
            {
                "answers": {QUESTION_ID: client.decode(q, v)},
                "usage": {"input_tokens": n, "output_tokens": 0},
                "raw_probabilities": v,
            }
            for q, n, v in zip(questions, observed[0], vectors, strict=True)
        ]


@dataclass(frozen=True)
class Open(_RegistryAssets):
    """cloudflare and intern: pinned publisher modules behind `open.load_runtime`."""

    family: str = "open"

    def load(self, folder, counter, candidate, torch):
        from decisionlift.models.decision.runtimes import open as open_runtime

        return Loaded(open_runtime.load_runtime(self.name, folder, counter.limit),
                      {"additional_runtime_sha256": open_runtime.IMPLEMENTATION_SHA256})

    def predict(self, client, payload, question):
        return client.model.predict(_questions(payload, question))

    def predict_many(self, client, payloads, questions, counts):
        if self.resources.max_batch <= 1:
            return super().predict_many(client, payloads, questions, counts)
        return client.model.predict_many([_questions(p, q) for p, q in zip(payloads, questions, strict=True)])


@dataclass(frozen=True)
class Clef(Open):
    """Cloudflare Clef: joint-schema records with an ordered-field batch interface."""

    def native_input(self, counter, payload):
        if hasattr(counter, "prepare"):
            return super().native_input(counter, payload)
        return _presentation().clef_input(counter, payload)

    def present_fields(self, client, payload):
        return _presentation().clef(client, payload)

    def present_fields_in_batch(self, client, payloads, questions, counts, position, presentation):
        return _presentation().clef_batch(client, payloads, questions, position, presentation)

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {
            "transport": "self_hosted_publisher_forward",
            "call": "ClefRuntime(checkpoint, limit=16384).predict(arguments)",
            "arguments": {"state": state, "questions": questions},
            "pin_requirement": "Cloudflare/clef-flash checkpoint and joint_schema_model.py hashes",
            "runtime_requirements": [
                "Reject complete input above 16384 tokens before the publisher's default truncation.",
                "Retain full softmax precision through encode_record/collate_records/model forward.",
            ],
            "reference": "https://huggingface.co/Cloudflare/clef-flash",
            "live_verified": False,
        }


@dataclass(frozen=True)
class InternEngine(Open):
    """Intern-Decision: the publisher's calibrated `DecisionEngine` (chat-template input)."""

    def native_input(self, counter, payload):
        if hasattr(counter, "prepare"):
            return super().native_input(counter, payload)
        return _presentation().intern_input(counter, payload)

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {
            "transport": "self_hosted_publisher_inference",
            "initialization": "DecisionEngine(checkpoint, device='cuda', max_length=8192, temperature=1.99241824)",
            "call": "engine.predict(arguments)",
            "arguments": {"state": state, "questions": questions},
            "pin_requirement": "internlm/Intern-Decision-4B checkpoint and inference.py hashes",
            "runtime_requirements": [
                "At most 62 options; 8192 tokens; no truncation; retain publisher calibration."
            ],
            "reference": "https://huggingface.co/internlm/Intern-Decision-4B",
            "live_verified": False,
        }


@dataclass(frozen=True)
class Strands(_RegistryAssets):
    """The installed, source-pinned Strands decider engine."""

    family: str = "strands"

    def preview(self, request):
        _, state, questions = _request_parts(request)
        return {
            "transport": "self_hosted_SystemOneEngine.evaluate",
            "initialization": "SystemOneEngine(StrandsDeciderModel.load(checkpoint), EngineConfig(device='cuda', strict_window=True, max_batch=1, model_name=pinned_model))",
            "call": "engine.evaluate(SystemOneRequest(**arguments)).model_dump(mode='json')",
            "arguments": {"state": state, "questions": questions},
            "pin_requirement": "adapter, base checkpoint and installed inference package hashes",
            "runtime_requirements": [
                "Stage and pin both the adapter checkpoint and its separate base model.",
                "Use strict_window=True; reject overlong input without truncation.",
                "Serialize calls per engine; publisher reports shared mutable option offsets.",
            ],
            "reference": "https://github.com/strands-labs/strands-decider/blob/b9fc83626bcca822d00f822d6c2e151b8d244ee9/src/strands_decider/infer.py",
            "live_verified": False,
        }

    def load(self, folder, counter, candidate, torch):
        from strands_decider import infer, prompting
        from strands_decider.modeling import StrandsDeciderModel
        from strands_decider.schema import SystemOneRequest

        for module, name in ((infer, "infer.py"), (prompting, "prompting.py")):
            if file_sha256(Path(inspect.getfile(module))) != file_sha256(paths.tokenizer_dir(self.name) / name):
                raise ValueError("Installed Strands runtime differs from the pinned audited source")
        model = infer.SystemOneEngine(
            StrandsDeciderModel.load(str(folder)),
            infer.EngineConfig(device="cuda", strict_window=True, max_batch=1, model_name=candidate["model"]),
        )
        return Loaded(model, request_class=SystemOneRequest)

    def predict(self, client, payload, question):
        return client.model.evaluate(
            client.request_class(state=payload["state"], questions={QUESTION_ID: question})
        ).model_dump(mode="json")


# ------------------------------------------------------------------------------ API models
@dataclass(frozen=True)
class Hosted(HostedDecisionModel):
    """A built-in API decision model: requests go through its `backend` and the shared
    guarded dispatcher (`decisionlift.models.decision.hosted.client`)."""

    name: str
    model: str
    revision: str
    provider: str
    order: int
    backend: HostedBackend | None = None
    family: str = "hosted"
    probability_decimals: int | None = None
    resources: Resources = field(default_factory=lambda: Resources(gpu=None, cpus=1, torch=None))
    credentials: object = None
    pricing: object = None
    rate_limits: object = None
    serves: str | None = None
    serves_revision: str | None = None
    checkpoint_settings: dict = field(default_factory=dict, compare=False, hash=False)
    training: ClassVar[str] = "zero_shot"
    capabilities: ClassVar[frozenset] = frozenset()


# ------------------------------------------------------------- deprecated `version=` keyword
def _accept_version_keyword(cls):
    """Let older plug-ins construct (or `dataclasses.replace`) a family with `version=`."""
    init = cls.__init__

    @functools.wraps(init)
    def __init__(self, *args, version=None, **kwargs):
        if version is not None:
            warnings.warn("The `version=` keyword of decision models is deprecated; use `revision=`",
                          DeprecationWarning, stacklevel=2)
            kwargs["revision"] = version  # `replace(model, version=...)` also passes the old revision.
        init(self, *args, **kwargs)

    cls.__init__ = __init__


for _family in (DecisionPlugin, Arena, Frontier, Glide, Extended, Liquid, LiquidMean, Perplexity,
                Open, Clef, InternEngine, Strands, Hosted):
    _accept_version_keyword(_family)
