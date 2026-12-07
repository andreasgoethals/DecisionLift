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
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)

__all__ = [
    "CellEvaluation", "ClassMeaning", "CommandEvaluation", "Component", "Configuration",
    "Cost", "Dataset", "DatasetMeta", "DatasetRef", "DecisionModel", "Embedder",
    "EmbeddingRuntime", "Evaluation", "Executor", "HiddenStates", "HostedBackend",
    "LabelTrainedEncoder", "Loaded", "NativeTextSystem", "Predictor", "Provenance",
    "ReexecutableEvaluation", "ReexecutionUnavailable", "Resources", "ScoreRecord",
    "discover", "include", "select",
]
