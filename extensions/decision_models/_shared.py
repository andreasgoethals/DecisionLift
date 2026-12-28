"""Opt-in adapters for the next study. Importing the catalogue never imports vendor code."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import operator
import os
import sys
import tempfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from decisionlift.core.interfaces import Loaded, Resources
from decisionlift.core.utils import paths
from decisionlift.core.utils.files import staging_parent
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.features.questions.provider import QUESTION_ID, semantic_question
from decisionlift.models._publisher import load_package
from decisionlift.models.decision._families import DecisionPlugin

_PINS = json.loads(Path(__file__).with_name("_pins.json").read_bytes())


def request_for(payload):
    return {"state": payload["state"], "questions": {QUESTION_ID: semantic_question(payload["question"])}}


def read(folder, file):
    return json.loads((folder / file).read_bytes())


def tokenizer(folder):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def module(folder, package, name):
    """Use a private namespace for a flat snapshot, or its publisher's real package name."""
    load_package(package, folder)
    return importlib.import_module(f"{package}.{name}")


def pair(raw):
    answers, usage = raw
    return {"answers": answers, "usage": usage}


def _lock(name):
    return _PINS[name]["sha256"]


def verified_base(settings):
    """Check the separately staged, offline base, including every immutable shard."""
    from huggingface_hub import snapshot_download

    from decisionlift.features.extraction.checkpoint_hashes import hashes

    name, revision = settings["base_model"], settings["base_model_revision"]
    bundle = json.loads(Path(__file__).with_name("_base.json").read_bytes())[revision]
    if bundle["model"] != name or digest(bundle) != settings["base_manifest"]:
        raise ValueError("The base model differs from its manifest")
    folder = Path(snapshot_download(name, revision=revision, local_files_only=True))
    expected = bundle["sha256"]
    found = hashes(folder)
    # Tokenizers also discover optional files (e.g. added_tokens.json). Limit
    # the snapshot to the verified runtime assets and inert publisher notices.
    if {k: v for k, v in found.items() if k not in {"README.md", "LICENSE", ".gitattributes"}} != expected:
        raise ValueError("Incomplete or modified base checkpoint")
    return folder


def _check(folder, name):
    root = folder.resolve(strict=True)
    for relative, expected in _lock(name).items():
        file = folder / relative
        if not file.is_file() or file.resolve() != root / relative or file_sha256(file) != expected:
            raise ValueError(f"{name}: missing or modified source asset {relative}")
    # Tokenizers can silently pick up an unlisted template, added vocabulary
    # or cached code. These folders are staged exclusively from the source lock.
    for file in folder.rglob("*"):
        if file.is_symlink() or getattr(file, "is_junction", lambda: False)():
            raise ValueError(f"{name}: linked path in the tokenizer snapshot")
        if file.is_file() and file.relative_to(folder).as_posix() not in _lock(name):
            raise ValueError(f"{name}: unexpected file in the tokenizer snapshot: {file.name}")


def _fetch(path, url, expected):
    import requests

    if path.exists():
        if path.is_symlink() or file_sha256(path) != expected:
            raise ValueError(f"Refusing to overwrite changed file {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=staging_parent(path.parent), delete=False) as handle:
        temp = Path(handle.name)
    try:
        with requests.get(url, timeout=(10, 90), stream=True) as response:
            response.raise_for_status()
            with temp.open("wb") as target:
                for chunk in response.iter_content(1024 * 512):
                    target.write(chunk)
        if file_sha256(temp) != expected:
            raise ValueError(f"Unexpected publisher digest for {path.name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Prepared:
    """Complete native sequences and the token count charged by the publisher."""
    sequences: tuple
    count: int

    @classmethod
    def from_ids(cls, *sequences, shared_count=None):
        # numpy and tensor scalars may be integral. Converting strings, floats
        # or truth values with int() would hash a different sequence silently.
        def token(value):
            if isinstance(value, bool):
                raise ValueError("Invalid native token id")
            try:
                return operator.index(value)
            except TypeError as exc:
                raise ValueError("Invalid native token id") from exc

        rows = tuple(tuple(token(x) for x in ids) for ids in sequences)
        total = sum(map(len, rows))
        count = total if shared_count is None else shared_count
        if (not rows or any(not row for row in rows) or type(count) is not int
                or not max(map(len, rows)) <= count <= total or any(min(row) < 0 for row in rows)):
            raise ValueError("Invalid native token plan")
        return cls(rows, count)


class Counter:
    def __init__(self, plugin, folder):
        self.provider = plugin.name
        self.folder = folder
        self.limit = plugin.checkpoint_settings["context_tokens"]
        _check(folder, plugin.name)
        self.encode = plugin.encoder(folder)
        self.identity = {
            "provider": self.provider, "limit": self.limit, "source": digest(_PINS[self.provider]),
            "implementation": plugin.implementation,
            "audit_sequence_limit": plugin.checkpoint_settings.get("per_sequence_tokens", self.limit),
            "packages": {x: importlib.metadata.version(x) for x in ("transformers", "tokenizers")},
        }
        self.identity["counter_id"] = digest(self.identity)

        # A multi-sequence request can legitimately use more tokens than one context.
        self.sequence_limit = plugin.checkpoint_settings.get("per_sequence_tokens", self.limit)

    def plan(self, request):
        result = self.encode(request)
        if result.count > self.limit or any(len(row) > self.sequence_limit for row in result.sequences):
            raise ValueError("Native context exceeded, truncation is forbidden")
        return result

    def __call__(self, payload):
        return self.plan(request_for(payload)).count

    def audit_lengths(self, payloads):
        """Measure before enforcing the context window. Never truncate a sequence."""
        for payload in payloads:
            plan = self.encode(request_for(payload))
            yield plan.count, max(map(len, plan.sequences))

    def count_many(self, payloads):
        return [total for total, _ in self.audit_lengths(payloads)]


@dataclass(frozen=True)
class Candidate(DecisionPlugin):
    """One interface for a checked source bundle, native input audit and weight-backed inference."""

    @classmethod
    def pinned(cls, name, limit, *, probability_decimals=None, **settings):
        locked = _PINS[name]
        pins = {k: v for k, v in locked.items() if k != "sha256"}
        if "base_model_revision" in pins:
            base = json.loads(Path(__file__).with_name("_base.json").read_bytes())[pins["base_model_revision"]]
            pins["base_manifest"] = digest(base)
        pins.update(context_tokens=limit, reference="https://huggingface.co/" + locked["model"]
                    + "/tree/" + locked["revision"], **settings)
        return cls(name=name, model=pins["model"], revision=pins["revision"], provider=name,
                   family="local_candidate", probability_decimals=probability_decimals, order=1000 + list(_PINS).index(name),
                   resources=Resources(gpu="cuda", cpus=14, max_batch=1), checkpoint_settings=pins)

    @cached_property
    def implementation(self):
        modules = [__file__, sys.modules[type(self).__module__].__file__]
        # Include the per-release declaration when two checkpoints share a runtime.
        declaration = Path(__file__).with_name(self.name + ".py")
        if declaration != Path(modules[1]):
            modules.append(declaration)
        return digest([file_sha256(Path(x)) for x in modules])

    def preview(self, request):
        return {"transport": "self_hosted_publisher_forward",
                "arguments": request_for(json.loads(request.payload_json)),
                "reference": self.checkpoint_settings["reference"], "live_verified": False}

    @property
    def required_tokenizer_files(self):
        # The base and independent publisher code are verified against their own revisions.
        return tuple(path for path in _lock(self.name) if not path.startswith(("source/", "base/", "service/")))

    def asset_urls(self):
        pins = _PINS[self.name]
        result = {}
        for file in _lock(self.name):
            if file.startswith("source/"):
                rel = file.removeprefix("source/")
                prefix = "src/" if rel.startswith(("strands_decider/", "karpo_decision/")) else ""
                url = f"https://raw.githubusercontent.com/{pins['runtime_repository']}/{pins['runtime_revision']}/{prefix}{rel}"
            elif file.startswith("base/"):
                url = f"https://huggingface.co/{pins['base_model']}/resolve/{pins['base_model_revision']}/{file[5:]}"
            elif file.startswith("service/"):
                url = f"https://huggingface.co/{pins['runtime_repository']}/resolve/{pins['runtime_revision']}/{file}"
            else:
                url = f"https://huggingface.co/{self.model}/resolve/{self.revision}/{file}"
            result[file] = url
        return result

    def stage_tokenizer(self):
        folder = paths.tokenizer_dir(self.name)
        for file, url in self.asset_urls().items():
            _fetch(folder / file, url, _lock(self.name)[file])
        _check(folder, self.name)

    def counter(self):
        return Counter(self, paths.tokenizer_dir(self.name))

    def native_input(self, counter, payload):
        return digest(counter.plan(request_for(payload)).sequences)

    def load(self, folder, counter, candidate, torch):
        if (counter.provider != self.name or any(candidate.get(k) != v for k, v in self.checkpoint_settings.items())
                or counter.identity.get("implementation") != self.implementation):
            raise ValueError("Incompatible checkpoint, adapter or counter")
        _check(counter.folder, self.name)
        folder = Path(folder)
        for entry in folder.rglob("*"):
            if (entry.suffix.lower() in {".py", ".so", ".pyd", ".pyc"}
                    and entry.relative_to(folder).as_posix() not in self.required_tokenizer_files):
                raise ValueError(f"{self.name}: unexpected module in the checkpoint")
        for file in self.required_tokenizer_files:
            if file_sha256(folder / file) != _lock(self.name)[file]:
                raise ValueError(f"Checkpoint differs from the tokenizer audit for {file}")
        # The framework has verified the checkpoint manifest. Only the explicit staging step may fetch.
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise ValueError("Use DecisionLift's offline inference environment to load a candidate")
        return Loaded(self.runtime(folder, counter.folder, torch), {
            "candidate_adapter": self.implementation, "asset_lock": digest(_PINS[self.name]),
        })

    def predict(self, client, payload, question):
        if question != semantic_question(payload["question"]):
            raise ValueError("Question differs from audited request")
        raw = client.model({"state": payload["state"], "questions": {QUESTION_ID: question}})
        if (not isinstance(raw, dict) or not isinstance(raw.get("answers"), dict)
                or set(raw["answers"]) != {QUESTION_ID} or not isinstance(raw["answers"][QUESTION_ID], dict)):
            raise ValueError("Expected one answer for the requested question")
        n = raw["usage"].get("input_tokens") if isinstance(raw.get("usage"), dict) else None
        if type(n) is not int or n <= 0 or raw["usage"].get("usage_estimated"):
            raise ValueError("Publisher did not report measured input tokens")
        return raw

    def encoder(self, folder):
        raise NotImplementedError

    def runtime(self, weights, folder, torch):
        raise NotImplementedError
