"""Public contracts for external components, evaluations and score records."""

from decisionlift.core.capabilities import HiddenStates
from decisionlift.core.interfaces import (
    CellEvaluation,
    ClassMeaning,
    CommandEvaluation,
    Dataset,
    DatasetMeta,
    DecisionModel,
    Embedder,
    EmbeddingRuntime,
    Evaluation,
    Executor,
    HostedBackend,
    LabelTrainedEncoder,
    Loaded,
    NativeTextSystem,
    Predictor,
    ReexecutableEvaluation,
    ReexecutionUnavailable,
    Resources,
)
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


def publish_evidence(source, *, root, suite: str, name: str) -> dict[str, str]:
    """Publish a file by its SHA-256 and return its score-record provenance mapping."""
    from decisionlift.results.artifacts import publish_evidence as publish

    return publish(source, root=root, suite=suite, name=name)


__all__ = [
    "CellEvaluation", "ClassMeaning", "CommandEvaluation", "Component", "Configuration",
    "Cost", "Dataset", "DatasetMeta", "DatasetRef", "DecisionModel", "Embedder",
    "EmbeddingRuntime", "Evaluation", "EvaluationSpec", "Selection", "Executor", "HiddenStates", "HostedBackend",
    "LabelTrainedEncoder", "Loaded", "NativeTextSystem", "Predictor", "Provenance",
    "ReexecutableEvaluation", "ReexecutionUnavailable", "Resources", "ScoreRecord",
    "discover", "include", "publish_evidence", "select",
]
