# The `decisionlift` framework

Install the framework from this checkout with `python -m pip install .`. It includes reusable model interfaces, registered suites and methods for measuring decision behaviour and added predictive value. The [study](../study/) selects models, tasks and comparisons through its [configuration](../config/). Deployment-specific execution sits behind the [platform interfaces](platform/README.md).

A task question directs the model to the target without using row labels for extraction. Both groups read the same probability columns. Group A studies the answers themselves. Group B compares a tabular predictor with and without those columns, including when a text encoder has already seen training labels. The [shared reporting code](reporting/benchmark.py) matches the reference model revisions, datasets, predictors and input variants before computing added value for the notebook and Space.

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
| [`platform`](platform) | Local, generic Slurm and [external adapters](platform/README.md) | `core` and the framework it schedules, never `evaluations.A`/`B` or `reporting` |

`api.py` is the public facade for plug-ins and the study. `cli.py` is the `decisionlift` command. [`tests/test_import_boundaries.py`](../tests/test_import_boundaries.py) enforces these rules. The framework never imports `study`, and code outside `platform/` never names a cluster.

## How the parts fit

1. `core.registry` discovers components and evaluations. It searches the built-in packages, the `decisionlift.plugins` entry points and `--include`/`DECISIONLIFT_PLUGINS` directories.
2. A suite selects datasets and components. Each evaluation (`core.spec.EvaluationSpec`) plans cells from that selection.
3. Features are created from decision models through `features`. Evaluations then fit predictors and write score records through `results`.
4. `reporting` reads only the records and summaries.
5. Hardware-dependent steps call the hooks of `core.platform`, such as storage roots, accelerator policy, job identity and the executor. The adapter selected by `DECISIONLIFT_PLATFORM` answers them.

Settings that only the study defines, such as rosters, experiment configurations and the layout registry, come from `config/` in a study checkout. An installed framework without one uses the release identities declared by the suite. A step that needs study settings raises `StudyConfigurationMissing`.

## Component catalogue and the release study

The framework registers more components than the first study evaluates. The study selects its members in its own configuration (`config/B/B1.yaml` and `config/B/B4.yaml` `candidate_models`, the suite's `paper` cohort). Registering a component never changes the release suite, its `release_identities`, the B0 `evaluation_identity`/`protocol_identity` or the identity bridges; `tests/test_catalogue_predictors.py` checks this. *Qualified* means a signed B0 acceptance covers the component; study members without one are reported as pending qualification. Catalogue predictors (`status="unqualified"`) carry no B0 evidence, and their synthetic contract tests establish neither checkpoint nor GPU compatibility.

| Component | Kind | In release study | Required evidence |
|---|---|---|---|
| `linear`, `catboost`, `tabpfn_3_5` | predictor | yes | B0 review |
| `causilo_1_5` | predictor | yes | B0 review |
| `tabstar`, `contexttab`, `ag_mm` | native-text system | yes (B4) | B0 review |
| `kumo_tabular`, `lightgbm`, `tabicl_v2`, `limix_2` | predictor | no (study recipe kept; re-adding is a `candidate_models` edit) | Outside the study |
| `xgboost`, `random_forest`, `extra_trees`, `realmlp`, `tabm`, `tabdpt` | predictor (framework catalogue) | no | Unqualified |
| 16 open-weight decision models (`liquid` ... `sieve`) | decision model | yes (`paper` cohort) | Experiment 0 per model |
| `jev` | hosted decision model | extension `with_jev` | extraction pending |
| `e5_small_v2`, `e5_large_v2`, `qwen3_embedding_0_6b` | frozen embedder | yes (B2) | features verified; Group B requires B0 review |
| `e5_small_v2_tar` | label-trained encoder | yes (B3) | B0 review |

Catalogue predictors import optional packages only when built. Their pinned `runtime_settings` contribute to the predictor revision. The release environment identity omits every `catalogue-` extra.

| Predictors | Install extra | Input handling |
|---|---|---|
| Random forest and extra trees | `evaluation` | Use training-fold category codes and native missing-value handling. |
| XGBoost | `catalogue-xgboost` | Retain categorical columns and rename features by position. |
| RealMLP and TabM | `catalogue-pytabkit` | Fill missing numeric values with the training-fold median, using zero for an entirely missing training column. Keep categorical missingness. |
| TabDPT | `catalogue-tabdpt` | Supply the path and SHA-256 of each staged checkpoint. The adapter runs offline. |

To use catalogue components, plan with the `registered` cohort, which adds every installed component of the required kind to the study roster, or restrict to one component:

```bash
python -m pip install -e ".[evaluation,catalogue-xgboost]"
python -m decisionlift run --suite decisionlift-v1 --evaluation B1 --component xgboost --plan -- --cohort registered
```

A user suite (a `SUITE` plug-in, see the [submission guide](../CONTRIBUTING.md)) fixes its own datasets and evaluations; set `cohorts: {default: registered}` so its plans take every installed component, and give its results a new suite name so they never mix with the release records. A suite never lists models; to restrict the roster, install or include only the plug-ins you want.
