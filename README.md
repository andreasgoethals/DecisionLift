# DecisionLift

DecisionLift evaluates decision models on text-rich tables. It asks two questions. **How do decision models behave when they answer the same requests?** And **when do their probabilities improve predictions beyond the structured columns?** The framework defines both evaluations and the evidence they require. The accompanying study applies them to one fixed benchmark. Both evaluations use the same stored probabilities, so a change in downstream performance can be interpreted alongside what the model actually answered.

The study compares 16 open-weight decision models across 18 MulTaBench datasets. Each model sees a task description and the available text, once per text column and once with the available fields together. Row labels and structured predictors stay outside the request. The primary prediction comparison uses the positive-class probability for binary tasks, the class probabilities for multiclass tasks and nine ordered probabilities for regression. Empty text leaves the corresponding block missing.

[MulTaBench](https://arxiv.org/abs/2605.10616) screened for tasks where combining frozen text features with structured columns improved on either source alone and target-aware adaptation improved on that combination. These datasets give the two evaluations a useful starting point. The text has demonstrated predictive value, but how much of that information survives in a decision model's answer is an empirical question. The selection limits generalisation to other tables.

The [extractor registry](config/general/2_feature_creation/extractors.yaml) freezes checkpoint and base-model revisions for the study. The runtime checks each reviewed model and any base weights against the [packaged file hashes](decisionlift/suites/weights.json) before inference. Use `decisionlift weights strands` to inspect a model without downloading it. The [release index](results/decisionlift-v1/response-index.json) identifies the saved blocks and binds their metadata and numeric tables to checksums. [Load one block](results/README.md#reuse-a-feature-block) without weights or access to the inference service.

## Install or explore

Use Python 3.12. Run `python -m pip install .` from the checkout for the standalone package. It includes the plug-in interfaces, registered suite, result readers and reporting commands. The paper's study configuration and native runtime setup stay in the checkout. Add a model through [the contribution guide](CONTRIBUTING.md).

Run `decisionlift stage-hub --out dist/review` to build a local preview. Open `dist/review/space/index.html`. The separate Dataset folder contains the results and feature index. No public Hub repository is configured yet. See [preparing a release](results/README.md#prepare-a-release-for-hugging-face) for feature sharing and versioned downloads.

## Running and verifying a release

The repository includes compact results. If you have original measurement files, [restore the exact supporting evidence](results/README.md#restore-and-verify-a-local-evidence-bundle) before running full verification. Score records, numerical feature blocks and model checkpoints can be used independently.

From a checkout, install the evaluation and notebook extras with `python -m pip install -e ".[evaluation,notebooks]"`. Use the same environment for these commands.

```bash
python -m decisionlift list
python -m decisionlift check-model strands
python -m decisionlift run --suite decisionlift-v1 --component strands --plan
python -m decisionlift verify --suite decisionlift-v1 --records-only
python -m decisionlift collect --suite decisionlift-v1
python -m decisionlift report --suite decisionlift-v1 --site output/site
python -m decisionlift report --notebooks
```

A named suite fixes its datasets, model cohort, metrics and aggregation rules. Use the `registered` cohort to plan new components. The plan identifies which measurements already exist and which still need a qualified run.

New predictive submissions identify their clean source commit and their outer-fold predictions. Pull-request checks require an independent review tied to the exact record or reproduce the score from the available predictions and labels. Existing historical exports retain their recorded provenance.

A fresh clone can verify record schemas, component revisions and the published inventory with `--records-only`. With the original evidence available, omit the flag to reproduce Group A scores from the exports and Group B scores from saved outer-test predictions and labels joined by row ID. To rebuild one missing cell, run `python -m decisionlift cell --suite decisionlift-v1 --evaluation A2 --component strands --dataset BIN_TEXT_JIGSAW_TOXICITY`.

For a fresh inference check, `verify --plan-reexecution --suite decisionlift-v1` records its sample seed and held-out row IDs. Pass the same seed with `--seed` to repeat the selection. Use `--reexecute` in the qualified runtime to refit the original fold and compare its predictions by row ID. The full test batch is predicted before selecting the sample. Compact historical evidence can be supplied under `results/<suite>/artifacts/evidence/sha256/<digest>`.

The paper compares gains separately for each predictor. The proposed public ranking would instead average gains across the selected predictors and give each dataset equal weight. For a baseline score of 0.80 and an augmented score of 0.82, the gain is 0.02 and the share of the remaining gap closed is 10%. Baselines above 0.98 contribute only raw differences. The paired-gains table retains the raw differences. The aggregate awaits approval. Behaviour and cost remain separate. Every axis reports coverage, including incomplete submissions.

To prepare a portable copy from verified source stores, export both views and check them against the release index. The resulting tables omit raw text, outcomes and non-text predictors.

```bash
python -m decisionlift export responses --suite decisionlift-v1 --out results/decisionlift-v1/artifacts/responses
python -m decisionlift verify --suite decisionlift-v1 --responses results/decisionlift-v1/artifacts/responses
```

[Results and reuse](results/README.md) describes the record schema, file layout, validity metrics and transfer checks. The [framework notebook](notebooks/general/5_framework_results.ipynb) and static site read the same summaries. Only reviewed tables belong on a public site. Keep raw text, weights, private deployment settings and runtime receipts out of the site and release bundle.

## Layout

| Path | Contents |
|---|---|
| [`decisionlift/core`](decisionlift/core) | Interfaces, registry, capabilities, versions and provenance, shared utilities. Imports nothing else in the package. |
| [`decisionlift/datasets`](decisionlift/datasets) | One file per dataset (`DATASET`), plus the shared MulTaBench loader. |
| [`decisionlift/models`](decisionlift/models) | `decision/` (`MODEL`), `embedders/` (`EMBEDDER`), `encoders/` (label-trained, `ENCODER`), `predictors/` (`PREDICTOR`), `native/` (raw-text systems, `SYSTEM`). |
| [`decisionlift/features`](decisionlift/features) | Questions, decision requests, per-dataset SQLite stores, extraction and PCA. |
| [`decisionlift/evaluations`](decisionlift/evaluations) | `A/` (A1-A3), `B/` (B1-B6), `gates/` (0, A0, B0), `common/` (shared protocol). One `EVALUATION` per gate or experiment. |
| [`decisionlift/results`](decisionlift/results) | Prediction artifacts, versioned score records, scoring, verification and aggregate tables. |
| [`decisionlift/reporting`](decisionlift/reporting) | Public summary charts, the static site, shared figure style and notebook execution. |
| [`decisionlift/platform`](decisionlift/platform/README.md) | Local execution, generic Slurm and the interface for other sites. |
| [`deployments/adapters/vsc`](deployments/adapters/vsc) | The paper's VSC deployment. The package excludes the cluster implementation and job scripts. |
| [`decisionlift/suites`](decisionlift/suites) | Named, versioned suites (`decisionlift-v1.yaml`). |
| [`study/`](study/README.md) | This paper's audits, exports, analysis and notebook panels. It uses `decisionlift.api` and a short list of public modules; nothing in `decisionlift` imports it. |
| [`config/`](config) | The paper's study configuration (rosters, experiment settings, layout registry). It is not part of the installed package. |
| [`src/jev`](src/jev) | The two byte-frozen tokenizers only. |

[`decisionlift/README.md`](decisionlift/README.md) maps the framework packages and their dependencies. [`tests/test_import_boundaries.py`](tests/test_import_boundaries.py) enforces the dependency rules. [`config/structure.yaml`](config/structure.yaml) (layout v6) maps every gate and experiment to its config, notebook and output folder.

### Framework and study

The wheel holds the framework only: its packaged suites, the score schema and plug-in defaults. Installed outside a checkout, `decisionlift list` and `decisionlift verify --records-only` work without `config/`. The suite's `release_identities` supply the evaluation versions and study-pinned recipe revisions. A step that needs study settings raises `StudyConfigurationMissing`. `tests/test_packaging.py` builds the package tree and checks it.

Evaluations reach hardware through the platform interface. Cluster-specific behaviour, such as storage roots, export allocations, job identities, path redaction and job submission, goes through the `decisionlift.core.platform` hooks that the selected adapter implements. Another cluster can use the generic `slurm` adapter or register its own; the [platform guide](decisionlift/platform/README.md) shows how, with VSC as the worked example. Use `decisionlift check-platform mysite` to check a registered adapter without submitting jobs. The reference checkout preserves historical launcher names for reproducibility.

The suite owns the decision-model cohorts. `paper`, the 16-model roster of this study and the suite default, keeps its recorded key `open_weight`, and that name stays accepted. `registered` selects every installed decision model by capability.

`study/` imports `decisionlift.api` and the modules listed in `STUDY_PUBLIC_MODULES` of the boundary tests. Modules moved from the framework into `study/` keep a forwarding shim at the old path while frozen Slurm scripts or notebooks still import it (`STUDY_SHIMS`).

## Adding a component

The [submission guide](CONTRIBUTING.md) covers registering a plug-in, recording portable evidence and adding a participant to the results without rerunning existing models.

Import the public component interfaces and score types from `decisionlift.api`. Define a component in the matching package or an external plug-in. `python -m decisionlift list` shows its origin. Gate 0 checks the interface, capabilities and release pins. Execution also needs the component’s implementation, its inputs and any platform qualification required by the study.

Every model component declares uniform capability flags ([`capabilities.py`](decisionlift/core/capabilities.py)): `access` (`open_weight` or `api`), `training` (`zero_shot` or `label_trained`) and optional extras such as `hidden_states`. A label-trained representation exposes `fit(dataset, fold)` and is fitted inside each outer training partition. B0 reads its vector width before PCA from `dimension` or `output_dimension(dataset_id)`. B1 selects zero-shot decision models, B2 selects frozen embedders, and B3 selects label-trained representations. Each published cohort pins the members used for its comparisons. An external decision model can publish a `feature_selector` with the exact provider, model, version, question bank, question variant and settings digest of its saved features. The same recipe is used for fitting, scoring and B0 review. An explicit suite selector takes precedence.

- **Dataset**: `decisionlift/datasets/<name>.py` with `DATASET`, whose `meta` is a `DatasetMeta` (source and revision, task, target, text columns, original classes with sourced meanings, licence, split protocol) and whose `load()` returns the rows.
- **Decision model**: `decisionlift/models/decision/<name>.py` with `MODEL`, usually an instance of a shared runtime family in `_families.py`. The optional `hidden_states` capability (`decisionlift/core/capabilities.py`) declares exposed internal states; no release model declares it.
- **Embedder**: `decisionlift/models/embedders/<name>.py` with `EMBEDDER`. Implement `open_encoder(settings)` to return a runner with `embed(texts)`. The default B2 plan includes it, and B3 can train a classifier on its cached vectors.
- **Label-trained encoder**: `decisionlift/models/encoders/<name>.py` with `ENCODER` (`source` embedder or decision_model). The default B3 plan includes registered label-trained encoders and fits each through its `fit` interface inside the outer training partition. TAR is the release encoder.
- **Predictor**: `decisionlift/models/predictors/<name>.py` with `PREDICTOR`, or `decisionlift/models/native/<name>.py` with `SYSTEM` for raw-text systems.

**Without forking.** Another project adds any of these, as well as evaluations (`EVALUATION`) and suites (`SUITE`), in its own repository. It can declare an entry point in the `decisionlift.plugins` group of its package; each entry point identifies a plug-in module or package. Or it can point `--include <dir>` / `DECISIONLIFT_PLUGINS` at a directory of plug-in files. Name collisions fail loudly, and `list` shows each external component's origin.

The published suite pins its datasets, decision models, predictors and encoder recipes. The [frozen encoder configuration](config/general/2_feature_creation/embedding_models.yaml) records the release settings. Extensions can supply their own settings. Production extraction requires a signed native Experiment 0 review for the new model.

## Benchmark design

Use the [study registry](config/structure.yaml) to find each experiment's configuration, notebook and output folder. The general notebooks cover [data and questions](notebooks/general/1_data_and_questions.ipynb), [feature creation](notebooks/general/2_feature_creation.ipynb), [study coverage](notebooks/general/3_study_audit.ipynb) and [synthesis](notebooks/general/4_synthesis.ipynb).

| Research question | Experiments |
|---|---|
| **A. What do the probabilities capture?** | [A1](notebooks/A/A1.ipynb) compares model outputs on identical text. [A2](notebooks/A/A2.ipynb) measures sensitivity to rewording and field or option order against unchanged replays. A separate reversal test changes what the answer labels mean. [A3](notebooks/A/A3.ipynb) tests whether nearby texts in a frozen embedding also receive similar decisions. |
| **B. When do decision features improve prediction?** | Four fixed predictors compare [decision features](notebooks/B/B1.ipynb), [frozen embeddings and combined inputs](notebooks/B/B2.ipynb) and [supervised text representations](notebooks/B/B3.ipynb). [B4](notebooks/B/B4.ipynb) compares three native-text systems. [B5](notebooks/B/B5.ipynb) varies the amount of labelled training data. [B6](notebooks/B/B6.ipynb) relates gains to behaviour and tests whether they can be anticipated on a held-out dataset. |

In B6, the structured baseline’s remaining headroom is also the denominator of the relative gain. Its association with that gain is descriptive. The within-task raw score differences give a separate check on whether text actually helps more where the baseline is weaker.

## Evaluation design

All representations share five outer folds. Within each predictor, the structured baseline includes the same text-availability flags as the augmented arms. PCA fits only on training rows, either retaining 32 components per text column or 64 jointly. The frozen encoders are E5-small-v2, E5-large-v2 and Qwen3-Embedding-0.6B. TAR adapts E5-small-v2 on the training part of each outer fold. TabSTAR v1.1, ConTextTab and AutoGluon Multimodal provide whole-system references.

The headline scores are ROC-AUC for binary tasks, macro one-vs-rest ROC-AUC for multiclass tasks and R² for regression. The unit of comparison is a dataset. For each of four predictors, the [analysis plan](config/general/4_synthesis/analysis.yaml) compares decision features with structured inputs alone, frozen E5-small and supervised E5-small. One Holm correction covers these 12 primary contrasts. The [release configuration](config/B/B1.yaml) fixes the participating decision models before scores are examined.

The open-weight paper cohort uses linear/logistic regression, CatBoost, Causilo 1.5 and TabPFN-3.5. Its 45,474 configurations give 227,370 outer fits. A qualified Jev extension adds 2,268 configurations and reuses the shared controls. Roster members that no signed B0 acceptance qualifies yet are listed as pending qualification. The registered cohort also supports KumoTabular, LightGBM, TabICLv2 and LimiX-2; returning one to the paper roster is a configuration change. The framework catalogue adds XGBoost, random forest, extra-trees, RealMLP, TabM and TabDPT for other researchers; these are unqualified and outside the study ([component catalogue](decisionlift/README.md#component-catalogue-and-the-release-study)). External predictors can enter through a plug-in without altering the paper grid.

## Available evidence

The release contains verified joint and per-column features for 16 decision models on 18 datasets, plus three frozen encoders on all 18. A1 covers all 576 decision-feature blocks. A2 includes 192 answer-meaning comparisons on the applicable binary and regression datasets. A3 compares decision and embedding distances. The suite records link each reported number to its source. For releases whose exporter omitted a revision, the [historical source evidence](config/general/4_synthesis/historical_sources.yaml) binds the available native job evidence to the exact export checksum. A3 records identify the source used by all 18 dataset workers.

The meaning test reverses the meanings of the answer options. A nearly symmetric answer would look the same whether the model followed the new meanings or ignored them. In 11 of the 192 comparisons, none of the 500 paired requests could distinguish the two behaviours at the registered threshold. The [coverage table](results/decisionlift-v1/summaries/behaviour.csv) shows the available evidence and withholds a complete-panel rank for those four models on that measure.

A2 compares each intervention with an unchanged request executed in the same run. For three batch-sensitive models, companion requests and their order are held fixed. Strands 2B reproduced the archived probabilities exactly on 11 datasets. On seven datasets, some fresh probabilities differed by up to 0.0192. The exports retain those differences and the paired intervention effects.

The signed Strands audit counted 4,909 of 16,876 original requests above the 0.001 tolerance. Of those, 93 were at the boundary within floating-point precision. New native runs record `probability-ulp-v1` in their design and count those as ties. The [comparison code](decisionlift/evaluations/A/replay_evidence.py) reproduces the original counts for historical evidence. Keep different protocol runs in separate output roots.

[Experiment 0](notebooks/general/0.ipynb) qualifies extraction and [A0](notebooks/A/A0.ipynb) qualifies the behavioural comparisons. [B0](notebooks/B/B0.ipynb) checks seven predictor runtimes and 174 representative full-fold profiles for this roster. Synthetic cases test prediction, class order and recovery after interruption. Real-data profiles test the intended workloads. Admission requires a separate review of the saved records, including the predictions themselves.

The public release currently covers Group A. Group B benchmark scores and full hosted Jev extraction are pending. The [study-status notebook](notebooks/general/4_synthesis.ipynb) shows the evidence available at each stage.

## Local setup

From the local repository root in Windows PowerShell, initialize the pinned submodules and create a Python 3.12 environment. The editable install (distribution `decisionlift`) reads configuration from the checkout; run commands from the repository root. Model runtimes are separate.

```powershell
git submodule update --init
py -3.12 -m venv --prompt DecisionLift .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,notebooks,control]"
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name decisionlift --display-name "DecisionLift"
```

Then pin every shared package to the exact version in the VSC CPU image, so a local pass
does not fail on the cluster because of the environment. Rerun it after any other install;
`tests/test_environment_parity.py` fails with the differing packages when the venv drifts.

```powershell
.\.venv\Scripts\python.exe -m pip install @(.\.venv\Scripts\python.exe -c "from decisionlift.core.utils.config import load_yaml; [print(f'{k}=={v}') for k,v in load_yaml('0/control_runtime')['packages'].items()]")
```

Prepare the pinned data and questions, audit the inputs, and run the notebooks.

```powershell
.\.venv\Scripts\python.exe -m decisionlift.datasets.support.prepare
.\.venv\Scripts\python.exe -m decisionlift.features.questions.preparation
.\.venv\Scripts\python.exe -m decisionlift.features.questions.question_audit
.\.venv\Scripts\python.exe -m decisionlift.reporting.run_notebooks
.\.venv\Scripts\python.exe -m pytest -q
```

Check `$LASTEXITCODE` after each command and stop on failure. These commands do not launch
paid API calls or VSC inference. Preparation reuses verified downloads.
`decisionlift.features.questions.preparation --rebuild` regenerates the question stores transactionally while
preserving paid responses and features. The [CPU runtime specification](config/general/0/control_runtime.yaml) records the shared dependencies.

## Results and storage

Each notebook opens with its research question. Each group has a synthesis notebook. Decision models keep one colour family per architecture throughout, with darker shades for larger models; `decisionlift/reporting/style.py` defines every colour. The local notebook runner executes fresh kernels and ends each notebook with its full printed summary. Use `--only GROUP/NAME` to execute one notebook or `--summaries-only` to rebuild the aggregate from saved reports. Paper figures are under `output/figures/<group>/<name>/`. Captions are in `output/figures/CAPTIONS.md` and collected summaries in `output/All_Results.md`.

| Artifact | Location relative to the appropriate storage root |
|---|---|
| Pinned raw data and permanent question stores | `data/raw/`, `data/decision_inputs/` |
| Response and feature stores, portable snapshots and frozen vectors | `data/jev_cache/`, `data/decision_features/`, `data/text_embeddings/` |
| Operational logs and receipts | `output/<group>/<folder>/{logs,manifests}/` |
| Retained scientific records and compact exports | `output/<group>/<folder>/results/` |

VSC uses DATA for Git and compact records, GPFS PROJECT for persistent inputs, sealed runtimes and results, and native scratch for temporary working stores. Large joins and model runs execute on VSC. Local notebooks render verified results. [Transfer and validation tools](deployments/adapters/vsc/transfer.py)

## Sources and citation

Prior work evaluates typed decisions on full table rows, and tab-jev already feeds Jev outputs to tabular predictors. This study isolates the contribution of text-derived decisions within fixed downstream predictors and examines how those decisions behave on common inputs. MulTaBench selected datasets on which supervised text adaptation added signal. The results describe this selected population. [Typed Decision Models on Tabular Data](https://arxiv.org/abs/2610.19536) · [tab-jev](https://github.com/edamame-labs/tab-jev) · [MulTaBench](https://arxiv.org/abs/2605.10616v3)

The optional research submodules contain study notes in `dm-library/SYNTHESIS.md` and `tfm-library/SYNTHESIS.md`. A standalone checkout runs without them. Cite the software using [CITATION.cff](CITATION.cff). The [MIT licence](LICENSE) covers project code. Datasets, weights and vendored code retain their own licences.

DecisionLift follows the [research project template](https://github.com/andreasgoethals/0.-Template).
