# The `decisionlift` framework

This package is the installable framework (`pip install decisionlift`). It contains the components, the evaluations and their records, and nothing specific to this paper or to one computing site. The study that uses it lives in [`study/`](../study) and [`config/`](../config). Site-specific execution sits behind the [platform adapters](platform/README.md).

## Packages

| Package | Contents | May import |
|---|---|---|
| [`core`](core) | Component interfaces, the registry and plug-in discovery, capabilities, evaluation specs, provenance, paths and shared utilities, and the [platform adapter interface](core/platform.py) | nothing else in `decisionlift` |
| [`datasets`](datasets) | One module per dataset (`DATASET` with its `DatasetMeta`) and the shared loader | `core` |
| [`models`](models) | Decision models (`decision/`), frozen embedders, label-trained encoders, tabular predictors and native-text systems | `core`, `features` |
| [`features`](features) | Questions, decision requests, per-dataset SQLite stores, extraction and PCA | `core`, `models`, dataset support |
| [`evaluations`](evaluations) | Gates (`gates/`), experiments (`A/`, `B/`), predictor contracts and the shared protocol (`common/`). `A` and `B` never import each other | `core`, `features`, `models`, `results` |
| [`results`](results) | Score-record schema, prediction artifacts, scoring, verification and summary tables | `core` |
| [`reporting`](reporting) | Standard figures, the static results site, figure style and notebook execution | `core`, `datasets`, `features`, `results`, `evaluations`, `suites`; never `models` or `platform` |
| [`suites`](suites) | Named, versioned suites (datasets, cohorts, metrics, release identities) | `core` |
| [`platform`](platform) | Platform adapters: `local`, generic `slurm` and the `vsc` deployment | `core` and the framework it schedules, never `evaluations.A`/`B` or `reporting` |

`api.py` is the public facade for plug-ins and the study. `cli.py` is the `decisionlift` command. [`tests/test_import_boundaries.py`](../tests/test_import_boundaries.py) enforces these rules. The framework never imports `study`, and code outside `platform/` never names a cluster.

## How the parts fit

1. `core.registry` discovers components and evaluations. It searches the built-in packages, the `decisionlift.plugins` entry points and `--include`/`DECISIONLIFT_PLUGINS` directories.
2. A suite selects datasets and components. Each evaluation (`core.spec.EvaluationSpec`) plans cells from that selection.
3. Features are created from decision models through `features`. Evaluations then fit predictors and write score records through `results`.
4. `reporting` reads only the records and summaries.
5. Hardware-dependent steps call the hooks of `core.platform`, such as storage roots, accelerator policy, job identity and the executor. The adapter selected by `DECISIONLIFT_PLATFORM` answers them.

Settings that only the study defines, such as rosters, experiment configurations and the layout registry, come from `config/` in a study checkout. An installed framework without one uses the release identities declared by the suite. A step that needs study settings raises `StudyConfigurationMissing`.
