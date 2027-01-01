# The DecisionLift study

The [framework](../decisionlift/README.md) defines the evaluations. This study applies them to 16 decision models on 18 MulTaBench datasets. The [configuration](../config/) fixes the roster, inputs and comparisons. A registered model enters a study only when selected. The [notebooks](../notebooks/) explain the results.

A fixed question makes the answer specific to the target before the model has seen any labelled examples from the study. Group A asks what the answers reveal and when confidence and stability are trustworthy. Group B tests whether the same answers improve predictions alongside structured features (B1), generic embeddings (B2) and embeddings fine-tuned on training labels (B3). We compare each representation with and without the answers on the same held-out rows. A gain may mean that a useful distinction is easier for the predictor to learn, even if the embedding also encodes it. B4 puts the scores of three systems that read the raw text beside these results. Comparing whole systems provides context. An optional extension can isolate the effect of adding answers by keeping each native system fixed. The original release contains the controls only.

B5 uses the same labelled rows for each input comparison. For each training draw it refits the tabular predictor, learns PCA from the training rows and trains a supervised predictor on frozen E5-small. The revised grid adds ten draws per split at both 32 and 64 rows. For every linear regression, including the matching baseline, it fits ridge and limits numeric test inputs to the range seen in that training draw. This prevents a nearly constant training feature from producing extreme extrapolations. It compares structured inputs, decision features, frozen embeddings and the supervised predictor. Only B3 evaluates a fine-tuned encoder and its combination with decision features at the full training budget.

B5 reports two comparisons, separately for classification and regression. Both use the median over the fixed decision models within each training draw. The main curve keeps all 18 datasets through 2,048 labels. The extended curve keeps the same seven larger datasets throughout.

- **Paired advantage over other text inputs.** Compare scores on the same draw and test folds. Average the differences over draws, then predictors, then datasets, with equal weights at each step. The intervals in the learning curves come from resampling datasets. A second line repeats the comparison with frozen E5 without the linear arm, keeping the same draws and datasets.
- **Gain over the structured baseline.** Compute each gain on matching folds. For the predictor average, average gains within each draw first. Pool the dataset means with DerSimonian–Laird random effects when every dataset has positive draw variance. If any variance is zero or unavailable, use equal weights and the spread across datasets. Treat intervals for the small extended cohorts as descriptive.

**B6.1 asks where the answers helped.** Compare gains across datasets, predictors, text fields and individual observations. A field's contribution is measured by omitting its decision block and refitting. On individual rows we compare held-out losses. AUC depends on pairs of rows, so no row receives its own AUC.

**B6.2 asks what we could have anticipated before making the calls.** Forecast the size and ordering of gains on unseen datasets, choose one field to omit from separate questions, and rank rows by expected loss reduction. Train the row rule on the other eight datasets of the same task family. These three forecasts support different decisions. Only the row decision has both predictions available for every observation.

The final test allocates a fixed budget within each held-out fold of each dataset. Each decision model, tabular predictor and question layout has a separate comparison. A cache starts with that fold's training requests. Count each additional distinct request once, and use the augmented prediction only for rows whose entire bundle is available. The selector can see unlabelled texts in the incoming batch. It cannot see future answers or outcomes. There is no global pool of requests across datasets.

The [notebook](../notebooks/B/B6.ipynb) compares ridge with 100 random orders at 25% of new joint requests. Coverage gives every row equal weight and uses the same greedy rule, including shared answers and changing bundle costs. Comparing ridge with coverage separates the added value of benefit estimates from the advantage of unlocking more rows per call. A rank sensitivity replaces signed estimates with positive within-fold percentiles. It tests whether a shift in the forecast level changes allocation. Report the change over the warm cache, the gain over structured inputs, and savings including training. Average within each dataset before averaging within task families. Keep the influence of individual tables, decision models and linear regression visible.

Two checks use information that would be unavailable before calling the model. The discrimination rule uses all joint answers and target outcomes, while rewording stability requires additional requests. The comparison with average rank on other tables uses their completed evaluations. We report these as retrospective diagnostics. [Product Sentiment](../results/README.md#product-sentiment) has a class-name mismatch, so the diagnostic tables also show what changes when it is omitted from both evaluation and model selection.

### Reproducing the selection analysis

Run `python -m study.acquisition_study tables` with the verified B6 export and prepared tables. This estimates gain on an unseen dataset and tests which single field to omit. The two questions have different outcomes. A rule can rank datasets correctly while estimating their gains poorly.

The row experiment uses the original B1 predictions, splits and request traces. Set `WORK` to an empty, private scratch directory. The current cohort has 18 datasets in sorted order. Finish preparing all of them before replaying any one of them, since each fit learns from other datasets.

```bash
for i in {0..17}; do
    python -m study.acquisition_study prepare --index "$i" --workspace "$WORK" || exit 1
done
for i in {0..17}; do
    python -m study.acquisition_study replay --index "$i" --workspace "$WORK" || exit 1
done
python -m study.acquisition_study collect --workspace "$WORK"
python -m study.acquisition_study verify
```

The row archive for this protocol is `b6_rows_v2.<cohort>.zip`. The reader continues to recognise the original replay when the new archive is absent. It never substitutes older data for a corrupt new file. To extend a verified original CPU replay, add `--extend` to the replay command. This reuses the 100 random orders after checking the B1 archive and reproducing every original deterministic curve and row grouping. Transfer tables keep their original identity.

Pass `--score-workers 3` to `replay` to parallelise large multiclass comparisons with three allocated CPU cores. Serial scoring is the default. Within each batch, workers reuse the two endpoint masks when they match across random draws. They restore the original order before averaging across classes.

The main comparison in B6 section 3 ranks models within a dataset and predictor. It uses joint answers for discrimination, calibration and presentation changes, and both request types for meaning reversal. Seven of the twelve eligible datasets have informative reversals for every model. The downstream predictor receives both joint and per-field answers. This comparison measures how well the diagnostic tracks the full set of features.

The original B6 tables in section 8 average presentation changes across factors and use the reversal ratio, which can be negative. The rate in section 3 instead counts how often the answer follows the reversal on informative requests. Pooled correlations include between-dataset differences. Within-dataset estimates give each eligible dataset one vote. The permutation tests shuffle models separately within each dataset. They break shared model identities across datasets, so use the dataset intervals and the task-specific estimates to assess consistency. Take care when correlating the initial gap with the fraction closed. The gap also appears in the denominator of that fraction. When two measures cover different sets of tasks, the bootstrap resamples shared datasets together and tasks unique to each measure separately.

The [B6 notebook](../notebooks/B/B6.ipynb) needs just those reports and the underlying B1 and B6 exports. The private arrays contain labels and predictions. Keep them out of public releases.

The primary row comparison uses ridge and a 25% cap on new joint requests. Gradient-boosted trees test whether nonlinear patterns help. Classification also has an uncertainty rule. Causilo 1.5 is already a downstream predictor. Its separate use as an optional selector requires its staged regressor and a full-context capacity check. Adding `--selector causilo_1_5` to replay, collection and verification produces a separate report with a matching row-weighted ridge reference.

## Where the study lives

[The study registry](../config/structure.yaml) connects configuration, notebook identifiers and output paths. The checkout follows the research template. Configuration and notebooks belong to the paper even though they have their own directories at the root.

| Purpose | Entry point |
|---|---|
| Choose the cohort, fixed predictors and protocol | [Study configuration](../config/) |
| Turn verified exports into evidence for the paper | [Notebook views](notebook_views/) and [notebooks](../notebooks/) |
| Review the transferable benchmark release | [Records, feature inventory and summary tables](../results/README.md) |
| Run on a particular computing site | [Adapter contract](../decisionlift/platform/README.md) and [reference deployment](../deployments/adapters/vsc/) |
| Explore the release in a browser | [Site builder](../decisionlift/reporting/site.py) and [browser assets](../decisionlift/reporting/assets/) |

Generated files under `output/` stay local. Dataset-level comparisons use paired folds and show coverage. When a comparison requires all four predictors or the entire decision-model cohort, a missing member leaves that comparison incomplete.

## Reading the evidence

1. Start with [the data and questions](../notebooks/general/1_data_and_questions.ipynb) and [the response bank](../notebooks/general/2_feature_creation.ipynb). The same label-free requests supply two evaluations.
2. [Group A](../notebooks/A/) examines confidence, agreement, sensitivity to changes that should or should not alter the answer, and similarity between texts. Read its synthesis independently of any downstream predictor.
3. [Group B](../notebooks/B/) measures paired changes in held-out prediction. B0 checks the inputs, predictors and recovery paths. B1–B5 vary representations, learners and label budgets. B6 asks where gains occur and whether Group A measurements help explain them.
4. [The synthesis](../notebooks/general/4_synthesis.ipynb) uses the [analysis plan](../config/general/4_synthesis/analysis.yaml). The 12 planned tests require matched datasets and the complete specified roster. The revised analysis includes every positive gap to a perfect score. Read raw differences alongside these ratios, especially for strong baselines. Only a perfect baseline leaves no ratio to calculate. The revision was made after inspecting the original results. Associations with model behaviour and leave-one-dataset-out rules provide separate evidence. Never substitute a qualification score for a production result.
5. [Framework results](../notebooks/general/5_framework_results.ipynb) compares the extra gain from answers over generic and fine-tuned E5 for every dataset. It also shows how to verify published records and reuse response features. The [format guide](../results/README.md) explains what can travel independently of the raw data.

The `src.benchmark.utility` references in [the frozen B1 configuration](../config/B/B1.yaml) are historical provenance. The corresponding predictor, campaign, metrics, records and protocol modules now live in [decisionlift.evaluations.common](../decisionlift/evaluations/common/). Keep the recorded strings intact when replaying the study.

## Reproduction

From the checkout call [`run_all()`](../documentation/README.md#run-the-notebooks) in the study environment, or run `python -m decisionlift.reporting.run_notebooks`. Each notebook uses a fresh kernel. The runner schedules independent notebooks together within the available resources. Set `--workers 1` for serial execution. The study reads compact, checksummed exports and shows missing coverage explicitly. It does not launch model fits. Figure composition lives in [notebook_views](notebook_views/) and shared visual styles live in [reporting](../decisionlift/reporting/).

`dataset_intervals.py` computes per-dataset A1 and A3 bootstrap intervals locally with the same draws and seed as the A2 meaning-swap analysis. It checks the point estimates against the export and saves resumable results and `dataset_intervals.csv` under `output/A/<A1|A3>/results/dataset_intervals/<cohort key>/`. These intervals describe variation within a dataset. The main downstream comparisons use paired differences across datasets.

In the first edition, the A1 joint view and the first text field start from the same random stream. When their sample sizes match, the draws use the same positions, which can refer to different inputs. Treat the interval for the joint minus per-column entropy shift as descriptive. This coupling affects neither the point estimates nor the intervals for the individual views.

The study imports `decisionlift.api` and the modules allowed by [the dependency tests](../tests/test_import_boundaries.py). The wheel excludes this directory. The campaign audit reads the site ledger through `decisionlift.platform.vsc.compute_ledger`. The optional [progress reader](study_audit.py) checks a dated transfer against its checksum, cohort and planned configurations. It reads only fold identities. When several experiment exports include the same baseline, the audit counts it once and flags disagreement between copies.

## Adding models to the study

`python -m study.expansion` reports the next study step and the priority queue offline. Its `parallel_features` list includes every qualified model still awaiting complete features in the progress log. Model discovery, a load test and a scored submission are separate milestones. Keep the 16-model reference cohort and its fitted controls fixed. Start a new results edition for additions. Before paying for features, review input coverage, revision and permissions, then check all supported answer types, batching, repeatability, context limits, throughput and probability calibration against the publisher's reference.

Extract features for the approved models in parallel. Each model and dataset has its own admission checks, request limit and response store. Reuse completed stores. Verify both feature views for every dataset using CPU workers. Check the replay and geometry pilots at A0 before A1–A3. Qualify the new Group B arms at B0. Reuse shared B1–B5 controls and the original B4 native systems. Only decision-dependent fits and comparisons need new work. Rebuild the B6 diagnostics and verify predictions, costs, feature blocks and scores before deciding whether to continue. Keep the candidate out of published comparisons until review. Review downstream experiments in priority order, one model at a time. Report the selection order when interpreting the extended cohort.

Use `python -m study.expansion --progress PATH` to resume from a private JSON log. Each key is an adapter name. Its value has the exact `revision` from the [candidate pins](../extensions/decision_models/_pins.json) and a `completed` list in the order of [STEPS](expansion.py). Record a step only after checking its underlying evidence. If an unstarted release is blocked, record its revision, an empty `completed` list and a nonempty `deferred_reason`. This preserves its priority and explains the omission. Resolve deferrals in a later edition. The log cannot qualify a model or submit a job.

We order additions by [JevBench capability](https://benchmarkheaven.com/jev-models) as observed on 23 December 2026. Elephant 9B entered the queue on 28 December with 70.2 on the same board. JevBench covers more proposed checkpoints than the other boards. This ordering governs downstream review. Qualified releases can extract features in parallel. The point estimate breaks scheduling ties within the leading group. Close scores carry no claim of superiority. Use the [Decision Index](https://huggingface.co/datasets/multimodalart/decision-index-leaderboard) for remaining exact model matches, then list unscored models separately. [Artificial Analysis](https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index) provides context on a smaller panel. Keep these scores separate from DecisionLift results and never use a sibling release as a proxy. All scores refer to published systems. Their serving settings can differ from our pinned adapters.

Torchcast is excluded from expansion because some intact requests exceed its context window. Keep its historical audit and pinned adapter. Bison uses an explicit two-block attention mask. Rain uses the fast-only profile with a 32,768-token window. Treat each as a separately identified implementation and requalify it before extraction.

A named addition keeps earlier comparisons reproducible. Starlord is the first example. Enable the [decision-model plug-ins](../extensions/decision_models) with `--include ./extensions/decision_models` or set `DECISIONLIFT_PLUGINS` to that directory’s absolute path. Set `DECISIONLIFT_FEATURE_STORE` to the verified folder containing the new provider’s dataset stores.

The Group B planner records the optional plug-in directories and staged feature directory with each new array. Submit the full `submission_command` from the plan, including its `env` prefix. It passes the same locations to Slurm and the predictor container. If the plan used no additional features, the command clears any feature override inherited from the submitting shell. At startup the worker checks the input paths and the model versions before fitting a fold.

| Cohort | What it selects | When to use it |
| --- | --- | --- |
| `open_weight` | Original 16 models | Reproduce the reference edition. |
| `starlord_added` | Starlord alone | Qualify new inputs and run only new model-dependent fits. |
| `starlord` | Original 16 and Starlord | Recompute comparisons whose values depend on the other models, including peer agreement. |

Karpo (`karpo`), Strands Decider v2 31B (`strands31`), Bison 1 (`bison`) and KnowLine 31B Gen2 (`knowline2`) each extend the original 16-model reference independently. Append `_added` to a cohort name to select just the new model. The scope `knowline2_added` selects Gen2 alone. The reference panel still includes the original KnowLine. These names select verified inputs. Check the release manifest for completed comparisons.

For a further addition, record its parent and new plug-in names in `decision_extensions`, mark the entry with `plugins: true`, and pin its selector and both feature IDs per dataset in [B1](../config/B/B1.yaml). Include those names in the [A1 allowlist](../config/A/A1.yaml). With a required plug-in absent, the new cohort and its descendants are unavailable. Existing cohorts stay unchanged. These declarations select inputs. A release still needs complete measurements and review.

For a new open-weight edition, pass the same `--cohort` to the paired A2 comparison, the meaning reversal and its export. The first edition retains its original paths. New rosters use separate directories keyed by the cohort and its pinned revisions. A single-model addition can use the declared `_added` cohort. Keep the source export and pilot receipts with that cohort. Never substitute a different panel when a measurement is missing.

### Hosted runs

For a hosted model, [review and run a funded queue](../documentation/HOSTED_RUNS.md) on the extraction machine. Keep grants, usage ledgers, provider replies and credentials there. Send only verified feature blocks and their transfer manifest to the compute site. The same matching and coverage rules apply to hosted and local models.
