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
    TokenCounter,
    check_decision_model,
    native_response,
)
from decisionlift.core.metadata import LoadedDataset, TaskMetadata
from decisionlift.core.platform import Platform, check_platform
from decisionlift.core.registry import decision_routes, discover, hosted_release, include, select
from decisionlift.core.spec import EvaluationSpec, Selection
from decisionlift.core.utils import paths, structure
from decisionlift.core.utils.files import atomic_output, atomic_replace
from decisionlift.results.response_release import load_features
from decisionlift.results.schema import (
    Component,
    Configuration,
    Cost,
    DatasetRef,
    Provenance,
    ScoreRecord,
)


# Study-facing utilities: an analysis built on the framework (such as the paper's `study/`)
# reads configuration, the dataset catalogue, layout paths, checksums and run identities
# through these names. Each resolves its implementation at call time, so replacing the
# implementation (a test double, a site override) reaches every caller.
def _late(module: str, name: str):
    from importlib import import_module

    def call(*args, **kwargs):
        return getattr(import_module(module), name)(*args, **kwargs)

    call.__name__ = call.__qualname__ = name
    call.__doc__ = f"`{module}.{name}`, resolved when called."
    return call


cost_table = _late("decisionlift.results.summaries", "cost_table")
gate_digest = _late("decisionlift.results.summaries", "gate_digest")
load_suite = _late("decisionlift.suites", "load")
run_identity = _late("decisionlift.core.provenance", "run_identity")
version_label = _late("decisionlift.core.provenance", "version_label")
versions = _late("decisionlift.core.provenance", "versions")
load_catalog = _late("decisionlift.core.registry", "load_catalog")
dataset = _late("decisionlift.core.registry", "dataset")
load_dataset = _late("decisionlift.core.registry", "load_dataset")
selected_entries = _late("decisionlift.core.registry", "selected_entries")
observed_log_losses = _late("decisionlift.evaluations.common.metrics", "observed_log_losses")
shared_splits = _late("decisionlift.evaluations.common.protocol", "shared_splits")
analysis_entries = _late("decisionlift.evaluations.common.components", "analysis_entries")
dataset_scope = _late("decisionlift.evaluations.common.components", "dataset_scope")
is_gateway_error = _late("decisionlift.models.decision.hosted.client", "is_gateway_error")
semantics_catalog = _late("decisionlift.core.registry", "semantics_catalog")
evidence_path = _late("decisionlift.core.utils.acceptance", "evidence_path")
reviewed_acceptance = _late("decisionlift.core.utils.acceptance", "reviewed_acceptance")
identity_view = _late("decisionlift.core.utils.config", "identity_view")
load_config = _late("decisionlift.core.utils.config", "load_config")
load_yaml = _late("decisionlift.core.utils.config", "load_yaml")
file_lock = _late("decisionlift.core.utils.locking", "file_lock")
recover_rollback = _late("decisionlift.core.utils.locking", "recover_rollback")
canonical_json = _late("decisionlift.core.utils.serialization", "canonical_json")
digest = _late("decisionlift.core.utils.serialization", "digest")
file_sha256 = _late("decisionlift.core.utils.serialization", "file_sha256")
text_value = _late("decisionlift.core.utils.serialization", "text_value")
append_event = _late("decisionlift.core.utils.events", "append_event")
write_json = _late("decisionlift.core.utils.serialization", "write_json")
timing_journal = _late("decisionlift.core.utils.timing", "TimingJournal")
hosted_transport = _late("decisionlift.models.decision.hosted.client", "UrllibHttp")
pooled_hosted_transport = _late("decisionlift.models.decision.hosted.pool", "PooledHttp")
hosted_usage = _late("decisionlift.features.extraction.hosted_usage", "read_usage")
materialize_views = _late("decisionlift.features.stores.features", "materialize_views")
weight_inventory = _late("decisionlift.features.weights", "weight_inventory")
verify_weights = _late("decisionlift.features.weights", "verify_weights")


def feature_inventory(*, suite="decisionlift-v1", root=None, verify=False):
    """Distinguish indexed blocks from local copies, optionally verifying every local block."""
    from decisionlift.results import response_release, store

    return response_release.inventory(store.response_index_path(suite, root),
                                      store.artifacts_dir(suite, root) / "responses", suite, verify=verify)


def multabench_dataset(dataset: str, *, data_dir=None, suite="decisionlift-v1") -> LoadedDataset:
    """Load one pinned MulTaBench Parquet table and verify its original study rows and splits."""
    from decisionlift import suites
    from decisionlift.results import hub_tables

    return hub_tables.load(dataset, data_dir=data_dir, spec=suites.load(suite))


def partition_index(dataset: str, *, suite: str = "decisionlift-v1"):
    """Read the released row IDs and test folds offline. Frame attrs record the input and split identities."""
    import pandas as pd

    from decisionlift import suites
    from decisionlift.results.hub_catalogue import partition_rows

    spec = suites.load(suite)
    if dataset not in spec.datasets:
        raise ValueError(f"{dataset} is outside {suite}")
    row = partition_rows(spec)[1][dataset]
    folds = row.pop("test_fold_by_row")
    result = pd.DataFrame({"test_fold": folds}, index=pd.Index([f"csv:{i}" for i in range(len(folds))], name="row_id"))
    result.attrs["decisionlift"] = row
    return result


def released_dataset(dataset: str, *, suite: str = "decisionlift-v1", root: Path | None = None) -> LoadedDataset:
    """Open one verified, installed study table in its original row and column order."""
    from decisionlift.results import resources, store

    return resources.load_prepared(store.suite_root(suite, root), dataset)


def released_features(component: str, dataset: str, representation: str, *,
                      suite: str = "decisionlift-v1", root: Path | None = None,
                      row_ids=None, data_identity=None, revision=None):
    """Load a verified indexed feature block locally without model code or network access.

    Pass the source data fingerprint and expected model revision for a version-bound
    join. The returned DataFrame is indexed by the original row identifier.
    """
    from decisionlift.results import store

    return load_features(store.response_index_path(suite, root), store.artifacts_dir(suite, root) / "responses",
                         component=component, dataset=dataset, representation=representation,
                         row_ids=row_ids, data_identity=data_identity, revision=revision, expected_suite=suite)


def plan(evaluation: str, **options) -> dict:
    """Preview a registered evaluation without loading or fitting the models."""
    from decisionlift.core import registry

    return registry.evaluation(evaluation).plan(**options)


def aggregate_records(suite: str, evaluation: str, *, root: Path | None = None):
    """Yield the aggregate score for each measured component, without its per-dataset rows."""
    from decisionlift.results import store

    for _, record in store.iter_records(suite, root, evaluation=evaluation):
        if record.dataset.name == store.ALL_DATASETS:
            yield record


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
    "TokenCounter", "aggregate_records", "cost_table", "gate_digest", "load_suite",
    "EmbeddingRuntime", "Evaluation", "EvaluationSpec", "Selection", "Executor", "HiddenStates", "HostedBackend", "HostedDecisionModel", "Intervention",
    "LabelTrainedEncoder", "Loaded", "LoadedDataset", "TaskMetadata", "NativeTextSystem", "OpenWeightDecisionModel", "Predictor", "Pricing", "Provenance", "RateLimits",
    "ReexecutableEvaluation", "ReexecutionUnavailable", "Resources", "ScoreRecord",
    "Platform", "append_event", "atomic_output", "atomic_replace", "check_platform", "check_decision_model", "collect", "decision_routes", "discover", "load_features", "native_response",
    "feature_inventory", "include", "multabench_dataset", "partition_index", "plan", "publish_evidence", "released_dataset", "released_features", "select", "verify", "verify_weights", "weight_inventory",
    "hosted_release", "hosted_transport", "hosted_usage", "materialize_views",
    "pooled_hosted_transport", "timing_journal",
    # Study-facing utilities.
    "analysis_entries", "canonical_json", "dataset", "dataset_scope", "digest", "is_gateway_error",
    "evidence_path", "file_lock", "file_sha256", "recover_rollback", "identity_view", "load_catalog",
    "load_config", "load_dataset", "load_yaml", "observed_log_losses", "shared_splits", "paths", "reviewed_acceptance", "run_identity",
    "selected_entries", "semantics_catalog", "structure", "text_value", "version_label", "versions",
    "write_json",
]
