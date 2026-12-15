"""The one concrete `Evaluation` (decisionlift.core.interfaces) used by every gate and experiment.

An evaluation module declares `EVALUATION = EvaluationSpec(...)`; the registry discovers it
(built in, from an entry point or from an include path). The name is used literally as phase
ID, config file, output folder and notebook. `version()` reads the declared config version, so
it enters run identities exactly as before. `selects` says which components the evaluation
consumes BY CAPABILITY (`decisionlift.core.capabilities`), never by name; `entry_points` name
the existing command-line modules that do the work; `plan()` lists what would run; an
optional `cell` computes one (component, dataset) score record locally.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from decisionlift.core import provenance, registry


@dataclass(frozen=True)
class Selection:
    """One role of an evaluation: the registry kinds searched and the capability flags required."""

    role: str
    kinds: tuple[str, ...]
    flags: tuple[tuple[str, object], ...] = ()

    def names(self) -> list[str]:
        if self.kinds == ("datasets",):
            return list(registry.datasets(**dict(self.flags)))
        return list(registry.select(*self.kinds, **dict(self.flags)))


@dataclass(frozen=True)
class EvaluationSpec:
    name: str
    group: str  # gates | A | B
    title: str
    selects: tuple[Selection, ...]
    entry_points: tuple[str, ...] = ()
    order: int = 1000
    #: An explicit config is required to exist. By default use a same-name config when available.
    config: str | None = ""
    planner: Callable[..., dict] | None = field(default=None, compare=False, repr=False)
    #: Optional local cell runner `(component, dataset, suite) -> ScoreRecord` for
    #: `decisionlift run --component` on a single machine; None when the evaluation runs only
    #: through its entry points on the platform.
    cell: Callable | None = field(default=None, compare=False, repr=False)

    # Optional actual model execution on a prespecified sample of held-out row IDs.
    reexecute: Callable | None = field(default=None, compare=False, repr=False)

    gate_scope: str = "component"  # A campaign-wide gate has no per-model score record.

    # Optional independent outer-test-fold source for prediction-based evaluations.
    test_folds: Callable | None = field(default=None, compare=False, repr=False)

    # Optional scoring path for verified scientific exports that do not contain prediction folds.
    score_export: Callable | None = field(default=None, compare=False, repr=False)

    # Arguments required when the default module serves multiple evaluations, e.g. A0 and A3.
    entry_args: tuple[str, ...] = ()

    # Also one suite-wide record (`_all`) per component beside its per-dataset records,
    # e.g. the A1 compute profile. Planning, `score` and `cell` accept that scope only when declared.
    suite_record: bool = False

    # Optional component record owners when a comparison is stored once for multiple participants.
    record_owners: Callable[[str], tuple[str, ...]] | None = field(default=None, compare=False, repr=False)

    @property
    def requires(self) -> tuple[str, ...]:
        """The registry kinds this evaluation reads (from its selections)."""
        return tuple(dict.fromkeys(kind for s in self.selects for kind in s.kinds))

    release_version: int | None = None

    # Optional shared cohort plan of (evaluation, score owner, dataset) cells.
    cohort_cells: Callable | None = field(default=None, compare=False, repr=False)
    accepts_suite_argument: bool = False

    def version(self) -> int:
        """The declared config version; 0 for an evaluation without a versioned config."""
        if self.release_version is not None:
            if type(self.release_version) is not int or self.release_version < 1:
                raise ValueError("A plug-in release version must be a positive integer")
            return self.release_version
        if self.config is None:
            return 0
        from decisionlift.core.utils.paths import StudyConfigurationMissing

        try:
            return provenance.config_version(self.config or self.name)
        except StudyConfigurationMissing:
            # An installed framework outside the study: the released suite declares the version.
            released = registry.release_identity("evaluation_versions", self.name)
            if released is not None:
                return released
            # A plug-in evaluation with only an optional same-name config has no study version;
            # a required config or a built-in evaluation must come from the study checkout.
            try:
                built_in = registry.origin("evaluations", self.name).startswith("built in")
            except KeyError:  # constructed, not discovered: an external evaluation
                built_in = False
            if self.config or built_in:
                raise
            return 0
        except FileNotFoundError:
            if self.config:
                raise
            from decisionlift.core.utils import paths

            if any(e.id == self.name and e.config for e in paths.layout().entries):
                raise  # A shipped evaluation must keep its declared config.
            return 0

    def components(self) -> dict[str, list[str]]:
        """`{role: [names]}` of every registered component each selection matches."""
        return {selection.role: selection.names() for selection in self.selects}

    def plan(self, **options) -> dict:
        """What the evaluation would run, from the registries (no data, no models)."""
        from decisionlift.core.utils.paths import StudyConfigurationMissing

        try:
            return self.planner(**options) if self.planner is not None else self.components()
        except StudyConfigurationMissing as exc:
            # Preview available capabilities without inventing an executable study design.
            return {**self.components(), "plan_status": "requires_study", "reason": str(exc)}
