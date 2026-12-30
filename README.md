# DecisionLift

When does asking about the target make text more useful to a tabular predictor? A generic embedding represents the passage without knowing the target. Fine-tuning teaches an encoder what matters using labelled rows. A **decision model** takes a third route. It reads a question and the row’s text, then assigns probabilities to fixed answer options. The question makes the representation target-aware without training the model on task labels.

**DecisionLift** is an open evaluation framework and [live leaderboard](https://huggingface.co/spaces/AndreasG2001/DecisionLift). One set of answers supports two investigations.

- **Group A studies model behaviour.** Known outcomes let us test which distinctions a model makes from text alone, how well its confidence reflects accuracy, what makes an answer change and which texts receive similar answers.
- **Group B measures added value.** What do those probabilities add to a tabular predictor? We compare the same predictor on the same test rows, first with structured inputs and text availability, then with generic or fine-tuned embeddings already present.

Our [first study](study/README.md) asks when these answers complement a tabular predictor, how that depends on the text representation and the number of labelled rows, and whether answer behaviour helps explain the differences. A useful answer may capture a distinction that an embedding already encodes but the predictor struggles to learn. A gain establishes usefulness under the tested conditions. It cannot establish that the information was absent from the text representation.

The study compares 16 open-weight decision models and four tabular predictors across 18 MulTaBench datasets. Each model sees a task description and the available text, once per text column and once with the available fields together. Row labels and structured predictors stay outside the request. The primary prediction comparison uses the positive-class probability for binary tasks, the class probabilities for multiclass tasks and nine ordered probabilities for regression. Empty text leaves the corresponding block missing.

[MulTaBench](https://arxiv.org/abs/2605.10616) screened for tasks where combining frozen text features with structured columns improved on either source alone and target-aware adaptation improved on that combination. These datasets give the two evaluations a useful starting point. The text has demonstrated predictive value, but how much of that information survives in a decision model's answer is an empirical question. The selection limits generalisation to other tables.

The [extractor registry](config/general/2_feature_creation/extractors.yaml) freezes checkpoint and base-model revisions for the study. The runtime checks each reviewed model and any base weights against the [packaged file hashes](decisionlift/suites/weights.json) before inference. Use `decisionlift weights strands` to inspect a model without downloading it. The [release index](results/decisionlift-v1/response-index.json) identifies the saved blocks and binds their metadata and numeric tables to checksums. [Load one block](results/README.md#reuse-a-feature-block) without weights or access to the inference service.

## Start here

| To do this | Start with |
| --- | --- |
| Load one MulTaBench table with the study's exact row order and folds | [Data access and checks](guides/reproducing.md#load-one-table) |
| See the measured behaviour and missing comparisons | [Published tables in Git](results/decisionlift-v1/summaries/) |
| Load one saved feature matrix or verify a release | [Results guide](results/README.md) |
| Write a model adapter, including a hosted service | [Contribution guide](CONTRIBUTING.md) |
| Change the framework or run the paper study | [Package map](decisionlift/README.md) · [Study setup](guides/reproducing.md) |

## Install or explore

Use the [locked analysis environment](documentation/README.md) for checkout development. One [`run_all()` call](documentation/README.md#run-the-notebooks) schedules the study notebooks, saves the outputs and rebuilds the combined reports. The [utility reference](documentation/UTILITIES.md) lists the evidence each operation needs.

Use Python 3.12. This version has not been published to PyPI. Run `python -m pip install .` from the checkout for the standalone package. This includes the plug-in interfaces, suite, result readers, site builder and `verify --records-only`. To recompute predictive scores or rebuild summaries with `collect`, install `python -m pip install '.[evaluation]'` for scikit-learn and SciPy. The paper's study configuration and native runtime setup stay in the checkout. Run `decisionlift init-model my_decider --access open_weight` to start a local adapter, or use `--access api` for a hosted model. Follow [the contribution guide](CONTRIBUTING.md) to propose and check it.

The [MulTaBench collection](https://huggingface.co/collections/multabench/multabench-6ad47e4de18e12fe3931a551) publishes one dataset per repository. DecisionLift pins those files and verifies the study representation against the [partition index](decisionlift/suites/partitions/decisionlift-v1.parquet). Each dataset retains its original terms, listed alongside its [source](decisionlift/suites/redistribution/decisionlift-v1.json). The MIT licence covers the code.

Open the [summary tables](results/decisionlift-v1/summaries/) or run `decisionlift report --site output/site` from the repository root and open `output/site/index.html`. The page works offline. **Findings** starts with the same comparison at three starting points. Add the answer probabilities to structured inputs, to those inputs with frozen text embeddings, or to those inputs with fine-tuned embeddings. Select a row to inspect the paired results. **Prediction gains** and **Answer diagnostics** explain the two parts of the study. **Models & cost** collects the ranking, efficiency frontier and pairwise comparisons. **Datasets & reuse** lists tasks and sources.

The public Space embeds the reviewed summaries. You can explore and download scores without a Hub account. The [private Dataset](https://huggingface.co/datasets/AndreasG2001/DecisionLift) holds an internal snapshot, 18 prepared tables and 576 reusable feature blocks. With access, [download a single verified block](results/README.md#fetching-a-published-bundle). The original MulTaBench tables are independently available.

## Running and verifying a release

The repository includes compact results. If you have original measurement files, [restore the exact supporting evidence](results/README.md#restore-and-verify-a-local-evidence-bundle) before running full verification. Score records, numerical feature blocks and model checkpoints can be used independently.

For the study, use the [locked checkout environment](documentation/README.md#recreate-the-local-analysis-environment). Run the following commands in that environment.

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

**How to read the scores.** Group A measures the answers themselves. Direct ROC AUC separates binary and multiclass tasks. Spearman correlation measures the ordering of regression targets. A1 also reports calibration. A2 tests whether answers follow changed meanings and how much they shift when wording, field order or option order changes. An optional [normalised comparison](results/README.md#reading-the-page) gives A1 and A2 equal weight when both are complete. A3 reports how similarly the decision model and text encoders represent the same observations. Greater similarity has no preferred direction and stays separate.

Group B measures what the same answers add to a fitted predictor. Moving from 0.80 to 0.82 closes 10% of the remaining gap to one. The primary B1 score averages this share across the four fixed predictors within a dataset and then gives each eligible dataset equal weight. Every positive gap counts. A perfect baseline leaves only the raw change. Ranking requires complete coverage and independent review. The optional 0–1 score depends on the participants in that release. The paper’s planned tests compare a typical decision model with three alternatives separately for each predictor.

The [release guide](results/README.md#update-the-space-from-a-reviewed-dataset) explains how to rebuild the public page from reviewed summaries. A contributor can submit a model without write access to either Hugging Face repository.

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
| [`src/jev`](src/jev) | Two byte-frozen tokenizers retained for reproducibility. |
| [`src/utils`](src/utils) | Local development launcher, environment and temporary workspace management. |

[`decisionlift/README.md`](decisionlift/README.md) maps the framework packages and their dependencies. [`tests/test_import_boundaries.py`](tests/test_import_boundaries.py) enforces the dependency rules. [`config/structure.yaml`](config/structure.yaml) (layout v6) maps every gate and experiment to its config, notebook and output folder.

### Framework and study

The wheel holds the framework only: its packaged suites, the score schema and plug-in defaults. Outside the checkout, `decisionlift list` needs no study configuration. To check a downloaded record tree, run `decisionlift verify --suite decisionlift-v1 --records-only /path/to/results`. The suite's `release_identities` supply the evaluation versions and study-pinned recipe revisions. A step that needs study settings raises `StudyConfigurationMissing`. `tests/test_packaging.py` builds the package tree and checks it.

Evaluations reach hardware through the platform interface. Cluster-specific behaviour, such as storage roots, export allocations, job identities, path redaction and job submission, goes through the `decisionlift.core.platform` hooks that the selected adapter implements. Another cluster can use the generic `slurm` adapter or register its own; the [platform guide](decisionlift/platform/README.md) shows how, with VSC as the worked example. Use `decisionlift check-platform mysite` to check a registered adapter without submitting jobs. The reference checkout preserves historical launcher names for reproducibility.

The suite owns the decision-model cohorts. `paper`, the 16-model roster of this study and the suite default, keeps its recorded key `open_weight`, and that name stays accepted. `registered` selects every installed decision model by capability.

`study/` imports `decisionlift.api` and the modules listed in `STUDY_PUBLIC_MODULES` of the boundary tests. Modules moved from the framework into `study/` keep a forwarding shim at the old path while frozen Slurm scripts or notebooks still import it (`STUDY_SHIMS`).

## Adding a component

Browse [open-weight candidates](extensions/decision_models/README.md) and [hosted API contracts](extensions/hosted_models/README.md) separately from the measured study. Installing an adapter does not add a row to the leaderboard.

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
| **B. When do decision features improve prediction?** | Four fixed predictors compare [decision features](notebooks/B/B1.ipynb), [frozen embeddings and combined inputs](notebooks/B/B2.ipynb) and [supervised text representations](notebooks/B/B3.ipynb). [B4](notebooks/B/B4.ipynb) shows how three systems that read raw text compare on the same test rows. [B5](notebooks/B/B5.ipynb) varies the amount of labelled training data. [B6](notebooks/B/B6.ipynb) asks where gains occur and whether we can anticipate them. It compares targeted and random calls on the same held-out rows at the same request budget. |

In B6, the structured baseline’s remaining headroom is also the denominator of the relative gain. Its association with that gain is descriptive. The within-task raw score differences give a separate check on whether text actually helps more where the baseline is weaker.

## Evaluation design

All representations share five outer folds. Within each predictor, the structured baseline includes the same text-availability flags as the augmented arms. PCA fits only on training rows, either retaining 32 components per text column or 64 jointly. The frozen encoders are E5-small-v2, E5-large-v2 and Qwen3-Embedding-0.6B. TAR adapts E5-small-v2 on the training part of each outer fold. The released B4 scores are for TabSTAR v1.1, ConTextTab and AutoGluon Multimodal on the original fields. An optional extension can add decision features to each system. Only a paired run can establish whether the features help a system that already reads the text.

The headline scores are ROC-AUC for binary tasks, macro one-vs-rest ROC-AUC for multiclass tasks and R² for regression. The unit of comparison is a dataset. For each of four predictors, the [analysis plan](config/general/4_synthesis/analysis.yaml) compares decision features with structured inputs alone, frozen E5-small and supervised E5-small. One Holm correction covers these 12 primary contrasts. The [release configuration](config/B/B1.yaml) fixes the participating decision models before scores are examined.

The open-weight paper cohort uses linear/logistic regression, CatBoost, Causilo 1.5 and TabPFN-3.5. The [record index](results/decisionlift-v1/summaries/records.csv) summarises 75,714 configurations across B1–B6 by comparison, component and dataset. Each configuration has five outer folds. B5 starts at 32 training rows and doubles to 2,048 on all datasets, then to 16,384 on seven. The original B4 comparison uses only the native systems. An optional extension adds 4,320 fits to the catalogue and stays outside the study. A further fully eligible decision model adds 3,708 configurations to the study, plus 54 if that extension is selected. Roster members that no signed B0 acceptance qualifies yet are listed as pending qualification. The registered cohort also supports KumoTabular, LightGBM, TabICLv2 and LimiX-2; returning one to the paper roster is a configuration change. The framework catalogue adds XGBoost, random forest, extra-trees, RealMLP, TabM and TabDPT for other researchers; these are unqualified and outside the study ([component catalogue](decisionlift/README.md#component-catalogue-and-the-release-study)). External predictors can enter through a plug-in without altering the paper grid.

## Available evidence

The study has verified joint and per-column features for 16 decision models on 18 datasets, plus three frozen encoders on all 18. A1 covers all 576 decision-feature blocks. A2 includes 192 answer-meaning comparisons on the applicable binary and regression datasets. A3 compares decision and embedding distances. The suite records link each reported number to its source. For releases whose exporter omitted a revision, the [historical source evidence](config/general/4_synthesis/historical_sources.yaml) binds the available native job evidence to the exact export checksum. A3 records identify the source used by all 18 dataset workers.

The meaning test reverses the meanings of the answer options. A nearly symmetric answer would look the same whether the model followed the new meanings or ignored them. In 11 of the 192 comparisons, none of the 500 paired requests could distinguish the two behaviours at the registered threshold. The [coverage table](results/decisionlift-v1/summaries/behaviour.csv) shows the available evidence and withholds a complete-panel rank for those four models on that measure.

A2 compares each intervention with an unchanged request executed in the same run. For three batch-sensitive models, companion requests and their order are held fixed. Strands 2B reproduced the archived probabilities exactly on 11 datasets. On seven datasets, some fresh probabilities differed by up to 0.0192. The exports retain those differences and the paired intervention effects.

The signed Strands audit counted 4,909 of 16,876 original requests above the 0.001 tolerance. Of those, 93 were at the boundary within floating-point precision. New native runs record `probability-ulp-v1` in their design and count those as ties. The [comparison code](decisionlift/evaluations/A/replay_evidence.py) reproduces the original counts for historical evidence. Keep different protocol runs in separate output roots.

[Experiment 0](notebooks/general/0.ipynb) qualifies extraction and [A0](notebooks/A/A0.ipynb) qualifies the behavioural comparisons. [B0](notebooks/B/B0.ipynb) qualified all seven runtimes for the original comparison using 174 full-fold profiles. The first B5 revision passed a fresh preflight, four predictor contracts and 27 measured folds. The revised linear contract covers the small-sample extrapolation checks. Each reported Group B result still requires five verified outer folds.

The [score release](results/decisionlift-v1/) covers A1–A3, B1–B4, B5 version 3 and the field comparisons from B6. The [study audit](notebooks/general/3_study_audit.ipynb) distinguishes saved folds from verified comparisons. The [synthesis](notebooks/general/4_synthesis.ipynb) uses verified exports.

**How many labels are available?** The [B5 notebook](notebooks/B/B5.ipynb) compares 63,756 configurations across 318,780 fold scores, including draws of 32 and 64 labels. Early linear regressions were unstable with low-rank embeddings or inputs far outside the small training sample. The current version uses ridge regression and limits each numeric input to its training range, including for the baseline. Negative scores remain visible.

**Which calls are worth making?** The [B6 study](notebooks/B/B6.ipynb) replays predictions from all 18 tables. At a quarter of the new joint requests, a ridge rule trained on other tables gained 0.0518 AUC over the structured baseline, compared with 0.0508 for random allocation. On regression the corresponding gains were 0.0800 and 0.0894 R². The rule beat random allocation on five of nine classification tables and three of nine regression tables. A quarter of new joint requests still uses roughly 86% of all calls once training is included.

When rows instead need both joint and per-field answers, ridge beats random allocation by 0.0074 AUC on average but trails it by 0.0205 R². These exploratory comparisons show why a useful answer alone is insufficient to decide which rows to query. The [replay reports](study/README.md#reproducing-the-selection-analysis) are study diagnostics outside the model ranking.

The revised B1 leaderboard includes all 18 datasets. On Montgomery Salaries the Causilo and TabPFN baselines exceed 0.98 R², so small changes can produce large percentages. Compare the raw scores too. We removed the original minimum gap after examining the scores. The 12 comparisons therefore use an amended analysis. Holm adjustment controls multiplicity within this family and cannot undo the decision to change the rule after seeing results. The original evidence remains available for replay.

## Sources and citation

Prior work evaluates typed decisions on full table rows, and tab-jev already feeds Jev outputs to tabular predictors. This study isolates the contribution of text-derived decisions within fixed downstream predictors and examines how those decisions behave on common inputs. MulTaBench selected datasets on which supervised text adaptation added signal. The results describe this selected population. [Typed Decision Models on Tabular Data](https://arxiv.org/abs/2610.19536) · [tab-jev](https://github.com/edamame-labs/tab-jev) · [MulTaBench](https://arxiv.org/abs/2605.10616v3)

The optional research submodules contain study notes in `dm-library/SYNTHESIS.md` and `tfm-library/SYNTHESIS.md`. A standalone checkout runs without them. Cite the software using [CITATION.cff](CITATION.cff).

## Licence

The [MIT licence](LICENSE) covers DecisionLift code. Each dataset retains its original terms, linked in the [source register](decisionlift/suites/redistribution/decisionlift-v1.json). Weights and vendored code remain under their respective licences.

DecisionLift follows the [research project template](https://github.com/andreasgoethals/0.-Template).
