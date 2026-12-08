"""Public contracts for external components, evaluations and score records."""

from pathlib import Path

from decisionlift.core.capabilities import HiddenStates
from decisionlift.core.interfaces import (
    BatchCellExecutor,
    CellEvaluation,
    ClassMeaning,
    CommandEvaluation,
    CredentialSpec,
    Dataset,
    DatasetMeta,
    DecisionModel,
    Embedder,
    EmbeddingRuntime,
    Evaluation,
    Executor,
    HostedBackend,
    HostedDecisionModel,
    Intervention,
    LabelTrainedEncoder,
    Loaded,
    NativeTextSystem,
    OpenWeightDecisionModel,
    Predictor,
    Pricing,
    RateLimits,
    ReexecutableEvaluation,
    ReexecutionUnavailable,
    Resources,
    native_response,
)
from decisionlift.core.metadata import LoadedDataset, TaskMetadata
from decisionlift.core.registry import discover, include, select
from decisionlift.core.spec import EvaluationSpec, Selection
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)


def plan(evaluation: str, **options) -> dict:
    """Preview a registered evaluation without loading or fitting the models."""
    from decisionlift.core import registry

    return registry.evaluation(evaluation).plan(**options)


def collect(suite: str, *, root: Path | None = None) -> Path:
    """Build the published tables from the records in this release."""
    from decisionlift import suites
    from decisionlift.results import summaries

    return summaries.collect(suites.load(suite), root)


def verify(suite: str, *, root: Path, component: str | None = None,
           artifacts: Path | None = None, records_only: bool = False) -> tuple[int, int, list[str]]:
    """Return the record count, failure count and diagnostics for the supplied evidence."""
    from decisionlift import suites
    from decisionlift.results.verification import verify_records

    return verify_records(Path(root), suites.load(suite), component, artifacts, records_only=records_only)


def publish_evidence(source, *, root, suite: str, name: str | None = None) -> dict[str, str]:
    """Publish a file by its SHA-256 under `results/<suite>/artifacts/evidence/sha256/` and return
    its score-record provenance mapping (key relative to the suite bundle)."""
    from decisionlift.results.artifacts import publish_evidence as publish

    return publish(source, root=root, suite=suite, name=name)


__all__ = [
    "BatchCellExecutor", "CellEvaluation", "ClassMeaning", "CommandEvaluation", "Component", "Configuration",
    "Cost", "CredentialSpec", "Dataset", "DatasetMeta", "DatasetRef", "DecisionModel", "Embedder",
    "EmbeddingRuntime", "Evaluation", "EvaluationSpec", "Selection", "Executor", "HiddenStates", "HostedBackend", "HostedDecisionModel", "Intervention",
    "LabelTrainedEncoder", "Loaded", "LoadedDataset", "TaskMetadata", "NativeTextSystem", "OpenWeightDecisionModel", "Predictor", "Pricing", "Provenance", "RateLimits",
    "ReexecutableEvaluation", "ReexecutionUnavailable", "Resources", "ScoreRecord",
    "collect", "discover", "native_response", "include", "plan", "publish_evidence", "select", "verify",
]
