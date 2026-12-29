"""Score records: one JSON file per suite, evaluation, component and dataset.

    results/<suite>/<evaluation>/<component>/<dataset>.json

A record (`schema` "decisionlift.score/1") holds every configuration of one component on one
dataset under one evaluation version, with its cost and provenance. The JSON Schema in
`score.schema.json` documents the same shape for other tools; `validate` enforces it here
without a third-party dependency. Records merge only when schema, evaluation (name and
version), suite, component and dataset (name and revision) agree; a merge never overwrites
a configuration with different content.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from decisionlift.core.utils.files import atomic_text, portable_identifier
from decisionlift.results.metrics import range_problem

SCHEMA = "decisionlift.score/1"
SCHEMA_FILE = Path(__file__).with_name("score.schema.json")
STATUSES = ("ok", "error", "skipped")
COMPONENT_KINDS = ("decision", "embedder", "encoder", "predictor", "native")
ORIGINS = ("native", "historical_conversion")


def score_part(value):
    """Use one portable identifier rule for record creation and compact restoration."""
    if (not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value)
            or not portable_identifier(value)):
        raise SchemaError(f"Invalid score record path component: {value!r}")
    return value


class SchemaError(ValueError):
    """A record does not match `decisionlift.score/1`."""


class MergeError(ValueError):
    """Two records cannot be merged (different schema, evaluation, dataset or content)."""


@dataclass(frozen=True)
class Component:
    kind: str
    name: str
    revision: str


@dataclass(frozen=True)
class DatasetRef:
    name: str
    revision: str


@dataclass(frozen=True)
class Configuration:
    arm: str
    predictor: str | None
    feature_set: str | None
    status: str
    metrics: dict = field(default_factory=dict)
    per_fold: list = field(default_factory=list)
    ci: dict = field(default_factory=dict)
    source: dict | None = None

    @property
    def key(self) -> tuple:
        return (self.arm, self.predictor, self.feature_set)


def hardware_names(*values):
    """Stable set of device labels across sharded and single-pass scoring."""
    labels = {part.strip() for value in values if value for part in value.split(",") if part.strip()}
    return ", ".join(sorted(labels)) or None


@dataclass(frozen=True)
class Cost:
    gpu_seconds: float | None = None
    requests: int | None = None
    tokens: int | None = None
    hardware: str | None = None
    wall_seconds: float | None = None
    cpu_seconds: float | None = None


@dataclass(frozen=True)
class Provenance:
    """Where a score comes from.

    `commit` is the 40-hex source revision that computed it and `dirty` whether that working
    tree had uncommitted changes (absent when the producing job did not record it).
    `origin` is `native` for a record written by the evaluation's own scorer from its own
    measurements and `historical_conversion` for one converted from an export whose job
    predates the native writer (its commit then comes from `historical_sources.yaml`).
    `artifact_checksums` maps paths relative to the suite bundle (`results/<suite>/`, e.g.
    `artifacts/evidence/sha256/<digest>`) to their SHA-256.
    """
    commit: str
    versions: dict
    created: str
    job_ids: list = field(default_factory=list)
    artifact_checksums: dict = field(default_factory=dict)
    dirty: bool | None = None
    origin: str | None = None


@dataclass(frozen=True)
class ScoreRecord:
    evaluation: str
    evaluation_version: int
    suite: str
    component: Component
    dataset: DatasetRef
    configurations: tuple[Configuration, ...]
    cost: Cost
    provenance: Provenance
    schema: str = SCHEMA

    # -- serialisation -------------------------------------------------------------------
    def to_dict(self) -> dict:
        data = asdict(self)
        for name in ("dirty", "origin"):
            if data["provenance"][name] is None:
                del data["provenance"][name]
        for name in ("wall_seconds", "cpu_seconds"):
            if data["cost"][name] is None:
                del data["cost"][name]
        for item in data["configurations"]:
            if item["source"] is None:
                del item["source"]
        data["configurations"] = list(data["configurations"])
        return {"schema": data.pop("schema"), **data}

    @classmethod
    def from_dict(cls, data: dict) -> ScoreRecord:
        validate(data)
        return cls(
            schema=data["schema"],
            evaluation=data["evaluation"],
            evaluation_version=data["evaluation_version"],
            suite=data["suite"],
            component=Component(**data["component"]),
            dataset=DatasetRef(**data["dataset"]),
            configurations=tuple(Configuration(**c) for c in data["configurations"]),
            cost=Cost(**data["cost"]),
            provenance=Provenance(**data["provenance"]),
        )

    def path(self, root: Path) -> Path:
        """`<root>/<suite>/<evaluation>/<component>/<dataset>.json`."""
        for value in (self.suite, self.evaluation, self.component.name, self.dataset.name):
            score_part(value)
        return Path(root) / self.suite / self.evaluation / self.component.name / f"{self.dataset.name}.json"

    def write(self, root: Path) -> Path:
        validate(self.to_dict())
        from decisionlift.results import score_batches

        target = self.path(root)
        if score_batches.packed(target.parent):
            raise ValueError("Use store.write_record to update batched scores")
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_text(target, json.dumps(self.to_dict(), indent=1, sort_keys=False, allow_nan=False) + "\n")
        return target

    @classmethod
    def read(cls, path: Path) -> ScoreRecord:
        from decisionlift.results import score_batches

        return cls.from_dict(json.loads(score_batches.read(Path(path)).decode("utf-8")))

    # -- merging -------------------------------------------------------------------------
    @property
    def identity(self) -> tuple:
        return (self.schema, self.evaluation, self.evaluation_version, self.suite,
                self.component.kind, self.component.name, self.component.revision,
                self.dataset.name, self.dataset.revision)

    def merge(self, other: ScoreRecord) -> ScoreRecord:
        """Union of configurations; refuses records of another schema, evaluation (version),
        suite, component or dataset (revision), and conflicting configurations."""
        labels = ("schema", "evaluation", "evaluation_version", "suite", "component kind",
                  "component name", "component revision", "dataset", "dataset revision")
        for label, mine, theirs in zip(labels, self.identity, other.identity, strict=True):
            if mine != theirs:
                raise MergeError(f"Cannot merge records with different {label}: {mine!r} != {theirs!r}")
        merged = {c.key: c for c in self.configurations}
        for configuration in other.configurations:
            existing = merged.get(configuration.key)
            if existing is not None and existing != configuration:
                raise MergeError(f"Conflicting results for configuration {configuration.key}")
            merged[configuration.key] = configuration
        jobs = list(dict.fromkeys([*self.provenance.job_ids, *other.provenance.job_ids]))
        checksums = dict(self.provenance.artifact_checksums)
        for name, value in other.provenance.artifact_checksums.items():
            if checksums.setdefault(name, value) != value:
                raise MergeError(f"Conflicting checksum for artifact {name!r}")
        versions = dict(self.provenance.versions)
        for key, value in other.provenance.versions.items():
            if versions.setdefault(key, value) != value:
                raise MergeError(f"Conflicting scientific provenance for {key!r}")
        if self.provenance.dirty is not None and other.provenance.dirty is not None and self.provenance.dirty != other.provenance.dirty:
            raise MergeError("Conflicting working-tree provenance")
        if self.provenance.commit != other.provenance.commit:
            raise MergeError("Cannot merge scores from different source commits")
        if self.provenance.origin != other.provenance.origin:
            raise MergeError("Cannot merge native scores with historical conversions")
        dirty = (True if True in (self.provenance.dirty, other.provenance.dirty) else
                 False if self.provenance.dirty is other.provenance.dirty is False else None)
        provenance = Provenance(commit=self.provenance.commit, versions=versions, dirty=dirty,
                                origin=self.provenance.origin,
                                created=max(self.provenance.created, other.provenance.created),
                                job_ids=jobs, artifact_checksums=checksums)
        cost = Cost(**{k: _add(getattr(self.cost, k), getattr(other.cost, k))
                       for k in ("gpu_seconds", "requests", "tokens", "wall_seconds", "cpu_seconds")},
                    hardware=hardware_names(self.cost.hardware, other.cost.hardware))
        overlap = {c.key for c in self.configurations} & {c.key for c in other.configurations}
        if overlap:
            mine = {c.key for c in self.configurations}
            theirs = {c.key for c in other.configurations}
            if theirs == mine:
                combined = {}
                for name in vars(self.cost):
                    left, right = getattr(self.cost, name), getattr(other.cost, name)
                    if name == "hardware" and hardware_names(left) == hardware_names(right):
                        combined[name] = left
                        continue
                    if left is not None and right is not None and left != right:
                        raise MergeError(f"Conflicting {name} for the same configurations")
                    combined[name] = left if left is not None else right
                cost = Cost(**combined)
            # An aggregate belongs to that exact set of configurations. A subset
            # cannot fill missing costs for the whole run, or be added twice.
            elif theirs <= mine:
                cost = self.cost
            elif mine <= theirs:
                cost = other.cost
            elif self.cost != Cost() or other.cost != Cost():
                raise MergeError("Cannot apportion aggregate costs across partially overlapping records")
        return ScoreRecord(self.evaluation, self.evaluation_version, self.suite, self.component,
                           self.dataset, tuple(merged.values()), cost, provenance)


def _add(a, b):
    return None if a is None and b is None else (a or 0) + (b or 0)


# -- validation --------------------------------------------------------------------------
def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaError(message)


def _object(value, name: str, required: dict) -> None:
    _expect(isinstance(value, dict), f"{name} must be an object")
    missing = set(required) - set(value)
    extra = set(value) - set(required)
    _expect(not missing, f"{name} lacks {sorted(missing)}")
    _expect(not extra, f"{name} has unknown fields {sorted(extra)}")
    for key, types in required.items():
        # bool is an int subclass, but never a valid count, version or number here.
        _expect(isinstance(value[key], types) and not isinstance(value[key], bool),
                f"{name}.{key} has the wrong type")


NUMBER = (int, float, type(None))
TOP = {"schema": str, "evaluation": str, "evaluation_version": int, "suite": str,
       "component": dict, "dataset": dict, "configurations": list, "cost": dict, "provenance": dict}
CONFIGURATION = {"arm": str, "predictor": (str, type(None)), "feature_set": (str, type(None)),
                 "status": str, "metrics": dict, "per_fold": list, "ci": dict}


def validate(data: dict) -> None:
    """Raise `SchemaError` unless `data` is a valid `decisionlift.score/1` record."""
    _object(data, "record", TOP)
    _expect(data["schema"] == SCHEMA, f"Unknown schema {data['schema']!r}; expected {SCHEMA}")
    _expect(data["evaluation_version"] >= 0, "evaluation_version must be non-negative")
    _object(data["component"], "component", {"kind": str, "name": str, "revision": str})
    _expect(data["component"]["kind"] in COMPONENT_KINDS, "Unknown component kind")
    _object(data["dataset"], "dataset", {"name": str, "revision": str})
    _object(data["cost"], "cost", {"gpu_seconds": NUMBER, "requests": (int, type(None)),
                                   "tokens": (int, type(None)), "hardware": (str, type(None)),
                                   **{k: NUMBER for k in ("wall_seconds", "cpu_seconds") if k in data["cost"]}})
    provenance = dict(data["provenance"])
    if "dirty" in provenance:
        _expect(type(provenance.pop("dirty")) is bool, "provenance.dirty must be a boolean")
    if "origin" in provenance:
        _expect(provenance.pop("origin") in ORIGINS, f"provenance.origin must be one of {ORIGINS}")
    _object(provenance, "provenance", {"commit": str, "versions": dict, "created": str,
                                               "job_ids": list, "artifact_checksums": dict})
    _expect(all(isinstance(job, str) for job in provenance["job_ids"]), "Job IDs must be strings")
    _expect(all(isinstance(v, str) for v in provenance["artifact_checksums"].values()),
            "Artifact checksums must be strings")
    for key in ("gpu_seconds", "requests", "tokens", "wall_seconds", "cpu_seconds"):
        value = data["cost"].get(key)
        _expect(value is None or (math.isfinite(value) and value >= 0),
                f"Cost {key} must be finite and nonnegative or null")
    keys = set()
    for index, configuration in enumerate(data["configurations"]):
        fields = CONFIGURATION
        if "source" in configuration:
            fields = {**fields, "source": dict}
        _object(configuration, f"configurations[{index}]", fields)
        if "source" in configuration:
            ref = configuration["source"]
            _object(ref, "source", {"table": str, "row": int, "sha256": str})
            _expect(bool(ref["table"]) and ref["row"] >= 0 and len(ref["sha256"]) == 64
                    and all(c in "0123456789abcdef" for c in ref["sha256"]), "Invalid source row reference")
        _expect(configuration["status"] in STATUSES, f"Unknown status {configuration['status']!r}")
        for metric, value in configuration["metrics"].items():
            _expect(isinstance(value, NUMBER) and not isinstance(value, bool), f"Metric {metric} is not a number")
            _expect(value is None or math.isfinite(value), f"Metric {metric} must be finite or null")
            problem = range_problem(metric, value)
            _expect(problem is None, problem or "")
        key = (configuration["arm"], configuration["predictor"], configuration["feature_set"])
        _expect(key not in keys, f"Duplicate configuration {key}")
        keys.add(key)


def json_schema() -> dict:
    return json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
