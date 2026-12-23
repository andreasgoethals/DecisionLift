# The DecisionLift study

The [framework](../decisionlift/README.md) defines the evaluations. This study applies them to 16 decision models on 18 MulTaBench datasets. The [configuration](../config/) fixes the roster, inputs and comparisons. A registered model enters a study only when selected. The [notebooks](../notebooks/) explain the results.

A fixed question makes the answer specific to the target before the model has seen any labelled examples from the study. Group A asks what the answers reveal and when confidence and stability are trustworthy. Group B tests whether the same answers carry information beyond structured features (B1), generic embeddings (B2) and embeddings fine-tuned on training labels (B3). We compare each representation with and without the answers. B4 puts the scores of three systems that read the raw text beside these results. Comparing whole systems provides context. An optional extension can isolate the effect of adding answers by keeping each native system fixed. The original release contains the controls only.

B5 uses the same labelled rows for each input comparison. For each training draw it refits the tabular predictor, learns PCA from the training rows and trains a supervised predictor on frozen E5-small. The revised grid adds ten draws per split at both 32 and 64 rows. It uses ridge for every linear regression, including its matching baseline. It compares structured inputs, decision features, frozen embeddings and the supervised predictor. Only B3 evaluates a fine-tuned encoder and its combination with decision features at the full training budget.

**B6 asks when an answer is worth buying.** First, measure how the gain varies across datasets, predictors, fields and rows. Then hold out a dataset and forecast where the calls would help using only information available beforehand. Finally, replay the saved predictions under a limit on new requests. A call shared by several rows costs one request. Obtaining the training features has a separate cost. The verified study includes all 18 tables. The row analysis uses the same held-out predictions for every rule. A zero budget still allows cached answers. Compare each rule with random allocation at the same cap and report savings including training calls.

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

Pass `--score-workers 3` to `replay` to parallelise large multiclass comparisons with three allocated CPU cores. Serial scoring is the default. Within each batch, workers reuse the two endpoint masks when they match across random draws. They restore the original order before averaging across classes.

The B6 associations describe the observed tasks. The reversal ratio compares distances before and after option realignment and can be negative. A2 reports a different measure, the fraction of informative reversals followed. Treat correlations between the initial gap and its share closed cautiously because the gap also appears in the denominator. Model comparisons with different sets of tasks resample shared datasets together and tasks unique to each measure separately. Pooled correlations include between-dataset differences. The within-dataset estimate gives each eligible dataset one vote.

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

## Reproduction

From the checkout call [`run_all()`](../documentation/README.md#run-the-notebooks) in the study environment, or run `python -m decisionlift.reporting.run_notebooks`. Each notebook uses a fresh kernel. The runner schedules independent notebooks together within the available resources. Set `--workers 1` for serial execution. The study reads compact, checksummed exports and shows missing coverage explicitly. It does not launch model fits. Figure composition lives in [notebook_views](notebook_views/) and shared visual styles live in [reporting](../decisionlift/reporting/).

`dataset_intervals.py` computes per-dataset A1 and A3 bootstrap intervals locally with the same draws and seed as the A2 meaning-swap analysis. It checks the point estimates against the export and saves resumable results and `dataset_intervals.csv` under `output/A/<A1|A3>/results/dataset_intervals/<cohort key>/`. These intervals describe variation within a dataset. The main downstream comparisons use paired differences across datasets.

The study imports `decisionlift.api` and the modules allowed by [the dependency tests](../tests/test_import_boundaries.py). The wheel excludes this directory. The campaign audit reads the site ledger through `decisionlift.platform.vsc.compute_ledger`. The optional [progress reader](study_audit.py) checks a dated transfer against its checksum, cohort and planned configurations. It reads only fold identities. When several experiment exports include the same baseline, the audit counts it once and flags disagreement between copies.
