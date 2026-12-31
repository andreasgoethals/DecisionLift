# The DecisionLift study

The [framework](../decisionlift/README.md) defines the evaluations. This study applies them to 16 decision models on 18 MulTaBench datasets. The [configuration](../config/) fixes the roster, inputs and comparisons. A registered model enters a study only when selected. The [notebooks](../notebooks/) explain the results.

A fixed question makes the answer specific to the target before the model has seen any labelled examples from the study. Group A asks what the answers reveal and when confidence and stability are trustworthy. Group B tests whether the same answers improve predictions alongside structured features (B1), generic embeddings (B2) and embeddings fine-tuned on training labels (B3). We compare each representation with and without the answers on the same held-out rows. A gain may mean that a useful distinction is easier for the predictor to learn, even if the embedding also encodes it. B4 puts the scores of three systems that read the raw text beside these results. Comparing whole systems provides context. An optional extension can isolate the effect of adding answers by keeping each native system fixed. The original release contains the controls only.

B5 uses the same labelled rows for each input comparison. For each training draw it refits the tabular predictor, learns PCA from the training rows and trains a supervised predictor on frozen E5-small. The revised grid adds ten draws per split at both 32 and 64 rows. For every linear regression, including the matching baseline, it fits ridge and limits numeric test inputs to the range seen in that training draw. This prevents a nearly constant training feature from producing extreme extrapolations. It compares structured inputs, decision features, frozen embeddings and the supervised predictor. Only B3 evaluates a fine-tuned encoder and its combination with decision features at the full training budget.

B5 reports two comparisons, separately for classification and regression. Both use the median over the fixed decision models within each training draw. The main curve keeps all 18 datasets through 2,048 labels. The extended curve keeps the same seven larger datasets throughout.

- **Paired advantage over other text inputs.** Compare scores on the same draw and test folds. Average the differences over draws, then predictors, then datasets, with equal weights at each step. The bars show the middle half of dataset differences.
- **Gain over the structured baseline.** Compute each gain on matching folds. For the predictor average, average gains within each draw first. Pool the dataset means with DerSimonian–Laird random effects when every dataset has positive draw variance. If any variance is zero or unavailable, use equal weights and the spread across datasets. Treat intervals for the small extended cohorts as descriptive.

**B6.1 asks where the answers helped.** Compare gains across datasets, predictors, text fields and individual observations. A field's contribution is measured by omitting its decision block and refitting. On individual rows we compare held-out losses. AUC depends on pairs of rows, so no row receives its own AUC.

**B6.2 asks what we could have anticipated before making the calls.** Forecast the size and ordering of gains on unseen datasets, choose one field to omit from separate questions, and rank rows by expected loss reduction. Train the row rule on the other eight datasets of the same task family. These three forecasts support different decisions. Only the row decision has both predictions available for every observation.

The final test allocates a fixed budget within each held-out fold of each dataset. Each decision model, tabular predictor and question layout has a separate comparison. A cache starts with that fold's training requests. Count each additional distinct request once, and use the augmented prediction only for rows whose entire bundle is available. The selector can see unlabelled texts in the incoming batch. It cannot see future answers or outcomes. There is no global pool of requests across datasets.

The [notebook](../notebooks/B/B6.ipynb) compares ridge with 100 random orders at 25% of new joint requests. Coverage gives every row equal weight and uses the same greedy rule, including shared answers and changing bundle costs. Comparing ridge with coverage separates the added value of benefit estimates from the advantage of unlocking more rows per call. A rank sensitivity replaces signed estimates with positive within-fold percentiles. It tests whether a shift in the forecast level changes allocation. Report the change over the warm cache, the gain over structured inputs, and savings including training. Average within each dataset before averaging within task families. Keep the influence of individual tables, decision models and linear regression visible.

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

A hosted model answers the same questions on the extraction machine. The compute site receives verified features. Keep the local response stores, receipts, token counts, provider evidence and credentials private. Never pass a key as a command argument. The [adapter guide](../extensions/hosted_models/README.md) explains how to verify the release and configure credentials.

#### Set up local storage

On a synchronized checkout, run these commands through [the development launcher](../documentation/README.md). Stop all extraction and recovery processes and run `python -m study.hosted_workspace activate` once. The launcher supplies `PROJECT_WORK_DIR`. Activation verifies the checkout, copies existing ledgers and receipts, checks SQLite integrity and binds the checkout to `PROJECT_WORK_DIR/campaigns/`. The original files stay untouched.

Run only the activated version after this switch. Older checkouts do not recognize the binding and could repeat paid requests. Recover a missing or mismatched binding before dispatch.

Within that folder, `hosted/` holds identified replies, `hosted_unverified/` isolates request-only observations, and `timings/` holds the corresponding journals and summaries. Prepared inputs stay in the checkout. The offline `inspect` action prints the active release root. Never copy a live SQLite file from another writer.

#### Review the plan

Use a separate private JSON plan for each pinned release. This example is disabled and illustrates the fields. Replace its dates, bounds, allowance and rates with reviewed values. The expiry date is the first **excluded** day in UTC. Set `expires_on` to `"no_expiry"` only if the provider confirms that the grant never expires. An unknown expiry blocks dispatch. The runner supports a fixed positive input price in USD per million tokens and zero output charge. It cannot bill a tiered tariff or a service with output fees.

```json
{
  "provider": "subq_snap",
  "pin": {"release": "1.3", "checked_on": "2026-12-24"},
  "price_source": "https://docs.subq.ai/using-the-api/release-notes",
  "price_checked_on": "2026-12-24",
  "input_usd_per_million": 0.04, "output_usd_per_million": 0,
  "credit_limit_usd": 1, "expires_on": "2026-12-25",
  "max_billed_input_tokens": 393216, "max_request_bytes": 33554432,
  "requests_per_second": 1, "tokens_per_second": 100000, "workers": 1,
  "terms_and_inputs_reviewed": false, "provider_hard_stop": false
}
```

Check `minimum_interval_seconds` in `inspect`. The default pacing reserves the worst-case input for each time slot. In the example above, a 393,216-token bound at 100,000 tokens per second spaces requests at least 3.93 seconds apart, even with multiple workers. If the provider enforces a token rate with documented unbilled refusals, a reviewed plan may add `"provider_enforced_tokens": true`. The client still enforces the request rate and full monetary reservations. The setting affects pacing alone. A route must explicitly classify an unbilled response before shared backoff can retry it. An ambiguous HTTP 429 stops dispatch and holds the reservation. Choose this before the pilot and verify throttling on a small sample.

The default plan covers the entire panel. To review sources individually, set `"review_scope": "dataset"` **before the first pilot**. Add `--dataset ID` to `inspect`, `pilot`, `extract` and replay commands. Each dataset has its own approval and one-request pilot. All share a single grant and usage ledger. For a bounded first batch, add `--first-n 100` to `extract`. The bound counts distinct requests from the beginning, including the pilot. Repeating the same command only fills gaps. Increase the bound to extend the batch. Partial batches stay out of benchmark comparisons. For step 5 use the global `campaign_approval` from inspection and omit `--dataset`.

For a dataset-scoped run, you can adjust throughput after the pilot without replacing the approved plan. Put only `workers`, `requests_per_second`, `checked_on` (YYYY-MM-DD) and `source` (the provider's rate-limit URL) in a private JSON file. Use `--pacing FILE` with `inspect` and then with `extract`. Confirm the new dataset approval and supply the original pilot receipt. The dispatch log records the rate change. The release, inputs, request identities, token limits, grant and cumulative charges stay the same. Omit the option and use the original approval to resume at the original rate.

Repeated hosted batches append to one timing journal per approved plan, dataset and phase. The saved summary covers the whole journal. Each dispatch log entry covers just that invocation. A resumed prefix records its length and the SHA-256 of the concatenated 64-character request keys in prepared order. When there are gaps, `pending_offsets` lists their zero-based positions in the checked request stream and `reused_keys_sha256` covers just the reused keys in order. The ledger retains each request, raw reply and charge. Only the repeated list of already verified keys is omitted. Earlier per-run journals remain separate and count once.

When a reviewed dataset is complete, you can build and check both feature views locally with `python -m study.hosted_campaign plan.json materialize-dataset --dataset ID --approval "$APPROVAL" --pilot-receipt "$RECEIPT"`. This optional offline check uses the dataset-specific approval and pilot. It reuses the same private SQLite file, sends no requests and produces no transfer receipt. If a different dataset has a reserved call, use a fresh `--continuation` review covering those exact requests. The selected dataset and all replay ledgers must be clear. Step 5 still requires all datasets and resolution of every outstanding charge.

For several completed tables, call `campaign.materialize_datasets(approvals=..., pilot_receipts=...)` with two mappings keyed by the same dataset IDs. It checks every approval and pilot, scans the shared usage ledger once and compares each cached reply with the original provider record before writing any views. This is also a local check.

#### Continue a funded queue

Use one local process for each provider. If several models share a balance or rate limit, divide it between them before starting. Import `DatasetApproval`, `run_window`, `run_to_completion` and `run_replays` from [study.hosted_queue](hosted_queue.py). Import `UnavailableHolds` and `reservation_snapshot` from [study.hosted_continuation](hosted_continuation.py). The queue accepts two campaigns with the same grant and inputs, one for pilots and one for paced extraction. Each `DatasetApproval(dataset_id, pilot, extraction)` binds both offline previews. Pass these approvals in order and supply a transport factory.

- `run_window(..., max_new=N)` stops after at most N new answers.
- `run_to_completion(...)` covers the reviewed datasets without a window. It runs each missing one-request pilot, reuses accepted replies and moves on without a manual restart. As the balance falls, workers finish outstanding calls before reserving the last credits. A grant limit, billing failure, conflicting reply or missing pilot receipt stops that provider.
- To continue past an HTTP 502, 503 or 504 during extraction, share one `UnavailableHolds(maximum=N)` instance between the two campaigns. Each missing reply retains its full reservation. The queue backs off, skips that question and reports an incomplete dataset.
- Set `continue_unaffected=True` on that instance **before reviewing the approvals** to handle connection drops, read timeouts, incomplete overload responses and fully metered refusals. A route that recognises HTTP 529 can isolate a missing error envelope or an overload message with only a `detail` field. A billing conflict still stops dispatch. The full reservation stays in place. Only a verified unbilled rejection can be retried automatically. Every new gap counts against the same limit. A failed pilot, an account error, an unfamiliar response or an interruption over the limit still stops the run.
- A funded queue with `continue_unaffected=True` can also request `isolate_score_conflicts=True` at approval. This covers a paid score at most one unit in its last reported decimal place beyond the range implied by rounded probabilities. It uses the same limit on missing requests. The queue checks the exact model, recorded charge, request and reply hash. It keeps the original response and charge, skips the input and leaves the dataset incomplete. Larger disagreements stop the queue. No tolerance for accepted answers changes.

If the process stopped after saving a reply, stop the writers and call `Campaign.finalize_received(dataset_id)` on the original [study.hosted_campaign](hosted_campaign.py) plan without pacing, holds or a continuation. Under lock, it finishes saved primary replies offline, even if other requests remain unresolved. It has no client or spending allowance.

To resume a partially answered table, record the exact missing keys with `reservation_snapshot` in a fresh continuation review. Use the same signed full-table queue with `continue_unaffected=True`. The queue checks the original evidence under lock, skips only those keys and verifies the counts after dispatch. It never retries a possibly paid call. A refusal keeps its charge and supplies no probabilities. A separately reviewed, fully metered invalid score can be isolated with `excluded_scores`, a mapping from the saved reply's SHA-256 to its exact returned model ID. This authorises work on other inputs only. The invalid reply remains charged and missing. Keep the table out of the results until all answers are available.

Workers share a SQLite connection per dataset and commit each reservation and response separately.

For repeated calls to a single provider, use [`pooled_hosted_transport`](../decisionlift/api.py) from `decisionlift.api` as the transport factory. Install `httpx` (tested with 0.28.1) and use `--pool` for the same transport on the command line. Connections use direct TLS without environment proxies, cookies or redirects. Only failures while establishing the connection can be retried by this transport. The ledger controls all later failures.

A grant increase or a restart with unresolved charges needs a [reviewed continuation](hosted_continuation.py). Use `--continuation FILE` for both offline previews and the matching pilot or extraction. Bind the original campaign digest and provider to the new **cumulative** ceiling, evidence of the hard stop and the exact outstanding reservations, including their digests. Both past charges and reserved amounts count against the ceiling. This cannot increase an individual dataset limit, change the tariff, reset an expiry, unlock a held request or cover an unverified charge. Use the original plan for materialization and transfer after all holds are resolved.

#### Run and verify a release

The runner uses the machine’s normal network settings. If a provider is unreachable through IPv6, add `--ipv4` to `pilot`, `extract`, `replay-pilot` or `replay`. This selects `decisionlift.api.hosted_transport(ipv4=True)` for that run only. The endpoint, TLS checks, budget and treatment of uncertain charges stay the same.

1. Run `python -m study.hosted_campaign plan.json inspect` offline. Check all input sources, the endpoint, the release proof, the rate limits and which outputs may be reused. Confirm the provider stops at the remaining grant with no paid fallback. Only then change the two review flags and inspect again. Save the printed root and approval digest independently.
2. Run `python -m study.hosted_campaign plan.json pilot --approval "$APPROVAL"`. This sends the first distinct input of each nonempty dataset. Compare the returned version, answers, token counts and debit with the provider. Keep the pilot receipt digest. This transport check is separate from study acceptance.
3. After approval, use `extract --approval "$APPROVAL" --pilot-receipt "$PILOT"` with the same command prefix and plan. Existing answers are reused. The `usage` action is offline. It reports attempts, completed requests, input and reported output tokens, missing counters, cost at the reviewed price and unresolved reservations. Compare the estimated charge with the provider statement. Stop on discrepancies. The `observed_releases` entries count replies by reported model and version. A missing version means the provider supplied no version evidence. Restore the complete ledger and receipts together after interruption. Rerunning the pilot returns its original receipt. Stop all writers before [reconciling a held request](../decisionlift/features/extraction/recovery.py) against provider evidence. For a hosted ledger use `python -m decisionlift.features.extraction.recovery DATASET_ID --hosted PROVIDER SETTINGS_SHA256 stores` with the last directory name of the printed campaign root as the digest. Use `replays` for A2. A confirmed charge without a token count remains part of spend and is reported separately as `unmetered_usd`.
4. For A2, use `replay-pilot` with the same digests and `--dataset ID`. The full `replay` also needs `--acceptance PATH`. Deliberate repeats have separate request identities and share the same grant. Do not start a second workspace against that allowance.
5. Use `materialize --approval "$APPROVAL"` after all datasets are complete. Review the two artifact IDs per dataset in `transfer.json`. Set `ROOT` to the printed campaign root. Pack only the features. Transfer the reviewed manifest and archive privately and verify their identity against the trusted source digest before staging in a fresh workspace.

```sh
python -m deployments.adapters.vsc.hosted_features "$ROOT/transfer.json" release.zip pack "$ROOT/stores"
# On the compute site
python -m deployments.adapters.vsc.hosted_features transfer.json release.zip stage "$SHA256" "$NEW_WORKSPACE"
```

Staging checks the two views and their provenance. Study admission and public release each require their own review.

Set `DECISIONLIFT_FEATURE_STORE` to the absolute directory printed by `stage`. Keep the job’s normal working and durable storage settings. The added provider is read from this directory. Other providers still use their original stores. The version 2 archive carries both sets of features, their row and request identifiers, the manifests and one 32-byte semantic hash per distinct request. Group A can verify that the same questions were asked without transferring the text. Group B reads the pinned blocks. Register the same release and exact feature selectors in a separate study cohort before either evaluation.

Run `run_replays(..., cohort=..., acceptance=..., transport=...)` on the extraction machine for a single verified hosted addition. It requires the complete panel, its paid pilot receipts, zero unresolved charges and matching B0 acceptance. It checks the three presentation pilots and builds the paired A2 export before assessing the two meaning pilots and the eligible datasets. Native tokenization and the paired evidence must support the requested intervention. A missing prerequisite leaves that comparison unmeasured.

During the replay queue, completed primary databases stay in their original SQLite rollback mode under read locks. Each dispatch checks the original files and audits the separate replay ledgers. A restart or final check rereads both sets of ledgers. Keep the private ledgers and replay outputs in the local workspace. Transfer only the verified artifacts.

`python -m study.expansion --usd-per-million 0.042` estimates an input allowance for one model. The first 16 tokenizers measured 1,698,127 distinct inputs. Pricing another 72,876 presentation trials and 12,000 meaning trials at the original input lengths gives a median of 947.5 million tokens and a high of 1,877,046,047. Adding 10% and rounding up gives 2.1 billion input tokens. This estimate excludes output fees, retries and pilots. This is a planning allowance for a single pass. A model that evaluates several sequences for the same question can use substantially more. Check its counter before a run and cap actual spend at the smaller of the authorised amount and remaining grant.

To size a quota request, run `python -m study.expansion --target-hours 24 --requests-per-day 100000 --usd-per-million 0.10`. The 1,783,003 planned calls need 18 daily allocations at this limit. A 24-hour run would need to average at least 1,239 requests per minute and, at the full token allowance, 1,458,334 input tokens per minute. Allow room for longer inputs and pauses. The number of daily allocations is independent of when the provider resets them. Check whether parallel releases share any of these limits. This offline estimate never changes dispatch rates or grant limits.

#### Checkpoint and restore a release

A **private checkpoint** holds responses, ledgers and billing evidence for recovery. The **feature transfer** above carries only the information the compute site needs. Keep the two separate.

1. Pause the provider’s dispatches at a verified boundary. Run `python -m study.hosted_archive PROVIDER SETTINGS_SHA256` using the provider directory and the full settings digest printed by `inspect`. Add `--request-only` for unverified observations.
2. The command locks the campaign, checks the usage receipt and verifies every ZIP member before installation under `data/hosted-results/`. It includes older per-dispatch timings when the log, summary and SQLite measurements agree. Compare `timed_api_requests` with `attempts`. A missing measurement gives no evidence about latency.
3. Save the printed SHA-256 separately. Keep one current checkpoint per release. Updating it requires `--prior-sha256`, an intact previous archive with the same approval, and counts at least as high as before. Each completed answer in the cache must match the original provider reply. If all files and usage records still match the archive, the command verifies it in place without rewriting it.

**Restore with all writers stopped.** Compare the ZIP hashes with the independently retained digests. Check the contents with `study.hosted_archive.verify` and extract into a new private staging directory outside sync. Member paths are relative to `campaigns/`. Keep a single matching `activation.json` across providers and verify its SHA-256 against `data/.hosted-workspace`. Each `archive.json` describes its own ZIP and stays out of the working ledgers. Reconcile any newer attempts with the provider before resuming. Never overlay a live directory or dispatch from a recovery copy.

### Recovering metered requests

Stop all writers before changing a ledger. Inspect it offline with the recovery module. A reviewed record must identify the exact dataset, request state and checksummed provider evidence. Preview with `--review FILE` and add `--apply --writers-stopped` only after comparing the effect with the provider statement. A timeout alone does not establish a zero charge. Existing raw answers are recovered locally.

After reconciliation or an interrupted write, run `python -m study.hosted_campaign plan.json refresh-receipts` with the original plan. This offline step works after grant expiry. Under the writer locks it lets SQLite roll back interrupted transactions and checks the ledger against the pilot, earlier counts and the last archive. It rebuilds usage and timing summaries from committed observations. If it reports outstanding charges, reconcile them first and repeat the command. No request is sent or reservation released by this step.

A leftover `.pending` file can be the only copy of a receipt. Before activation or archiving, stop the writers and compare the file with its destination, the ledger and the recovery record. If it is redundant, move it outside the release for review, then verify the receipts again. Keep conflicting copies until the discrepancy is resolved. Never remove a database or SQLite journal to make a check pass.

If an input-only provider confirms one total for several unanswered requests, use `action: reconcile_group` in the review. Include `jobs` mapping each request key to its inspected `expected_job_sha256`, the provider, the exact `policy` from the ledger, `billed_requests`, `input_tokens` and explicit `retry_if_response_missing: true`. First subtract every other metered call in the same billing window, including validation requests. Use this only when the entire residual belongs to one dataset under the same price and all affected requests are known. Applying the review is atomic. `usage` includes the shared tokens and their cost once in the totals and marks their contribution in `group_input_tokens` and `group_billed_requests`. No lost response receives an invented token count. Preserve the statement and review with the ledger.

If the endpoint omits its model ID, the default response check stops extraction. Only adapters that explicitly support a request-only identity may run with that restriction. The separate `hosted_unverified` store cannot produce study features or A2 replays. Use `--request-only` when inspecting it. A known zero charge with unknown usage counts as an unmetered reconciliation. For a verified free service, `cost_basis` distinguishes the conservative list-price estimate from the account debit.
