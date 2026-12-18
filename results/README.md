# Results bundles

This repository contains score records, derived summaries and a response index. The [public leaderboard](https://huggingface.co/spaces/AndreasG2001/DecisionLift) embeds the summaries needed for its charts. The larger research files live in a separate private Dataset. The following table describes the expanded local layout.

| Content | Under `results/<suite>/` | When shared under `<suite>/` | Tracked |
| --- | --- | --- | --- |
| Score records | `<evaluation>/<component>/<dataset>.json` | `records/<evaluation>/<component>/<dataset>.json` | Yes |
| Tables and checksums | `summaries/` | `summaries/` | Yes |
| Portable block inventory | `response-index.json` | `response-index.json` | Yes |
| Prepared tables and metadata | `prepared/<dataset>/` | `prepared/<dataset>/` in the private Dataset | No |
| Responses, evidence and predictions | `artifacts/` | `artifacts/` | No |

Previous score records live under `superseded/`. Locks stay outside the release. The [framework notebook](../notebooks/general/5_framework_results.ipynb) reads the published tables on a CPU.

## Choose the smallest download

Use **Download** on the leaderboard for scores and comparison tables. The [input guide](../guides/reproducing.md#load-one-table) explains how to read an original MulTaBench table without an account. For an authorised user who needs the study’s processed inputs or decision features, the [private inventory](https://huggingface.co/datasets/AndreasG2001/DecisionLift/tree/main) identifies each file.

For local analysis, read `summaries/leaderboard.csv` for the overview. The complete `summaries/` folder is enough to reconstruct the report, including coverage and the paired comparisons. Download the score records to audit individual measurements or add a component locally. Download a feature block to train a new predictor without paying for inference again. Only a reproduction of the original extraction needs model access.

## Reuse a feature block

Use `decisionlift.api.feature_inventory(verify=True)` to see which indexed blocks are local. It verifies files that exist and raises on corrupt or incomplete copies. Without verification the states are `absent`, `partial` and `present`. An entry in the index alone does not mean the bytes have been shared.

Select a component, dataset and view in the [index](decisionlift-v1/response-index.json). Use [selective download](#fetching-a-published-bundle) or copy its `folder` without renaming it under `artifacts/responses/`. That one directory and the trusted index are enough. No extraction service or model weights are needed.

```python
from decisionlift.api import released_features

block = released_features(
    component="cloudflare",
    dataset="BIN_TEXT_FAKE_JOB_POSTING",
    representation="joint",
)
study_inputs = block.loc[:, [c for c in block if c.rsplit("__", 1)[-1].startswith("p_")]]
print(study_inputs.shape, block.attrs["decisionlift"]["class_labels"])
```

`features.parquet` stores numerical features indexed by `row_id`. `requests.parquet` maps each row and field group to a request key and status. Repeated inputs can share an answer. Missing text remains missing. `identity.json` records the input fingerprint, class order, feature columns, model revision and settings digest. `MANIFEST.json` checks the directory contents. The trusted index independently checks both Parquet payloads and the metadata.

The reader returns the complete stored block. The primary study uses the probability columns selected above. Each binary request contributes one probability, each multiclass request one per class and each regression request nine probabilities on the ordered scale. Multiclass and regression blocks also retain confidence. Regression blocks retain the expected direction. These extra columns support diagnostics and stay outside the primary input view.

When joining a verified dataset, pass `data_identity=dataset.source["data_identity"]` and `row_ids` with the complete original row IDs in the desired order. A reordered view must carry its original IDs. Row positions recreated after sorting cannot be validated by matching counts. The loader rejects different fingerprints, missing IDs and duplicates. Use `revision=` to require a specific model version. The current index binds the dataset fingerprint, typed class order and complete set of row IDs across participants. A mismatched block cannot replace that index. The lower-level `load_features` accepts explicit index and block directories. A legacy block without an authenticated metadata digest needs a new, reviewed export.

A complete local release contains 576 blocks for 16 models, 18 datasets and two views. The combined view is assembled from the joint and per-column blocks. It requires no additional inference. To restore missing portable files from the exact stored artifacts in `data/decision_features/<dataset>.sqlite3`, run the following in a study checkout.

```sh
python -m decisionlift export responses --suite decisionlift-v1 --out results/decisionlift-v1/artifacts/responses
python -m decisionlift verify --suite decisionlift-v1 --responses results/decisionlift-v1/artifacts/responses
```

The exporter matches the recorded artifact ID and checksums. It refuses to overwrite a changed block. If neither source blocks nor a portable copy are available, the index alone cannot reconstruct probabilities. A changed input, question, model revision or inference setting requires its own compatible response.

## Weights and working stores

The storage adapter resolves the durable root. On VSC, use the project's GPFS PROJECT directory. Every path below is relative to that root.

| Path | Purpose |
| --- | --- |
| `data/decision_inputs/<dataset>.sqlite3` | Questions, exact distinct inputs and row map |
| `data/jev_cache/<dataset>.sqlite3` | Resumable extraction responses, provenance, failures and materialised features |
| `data/decision_features/<dataset>.sqlite3` | Verified feature snapshots for the study and export |
| `data/text_embeddings/` | Frozen vectors shared across predictors and folds |
| `checkpoints/decision_models/<provider>/` | One pinned open-weight checkpoint with `_JEVPFN_CHECKPOINT.json` |
| `checkpoints/decision_models/<provider>_base/` | An adapter's base snapshot, with links to the shared cache where supported |
| `checkpoints/decision_model_receipts/<provider>/<checkpoint digest>/` | One checksummed UTC receipt per successful acquisition |
| `checkpoints/predictors/` | Task-specific predictor checkpoints under the registered recipe |
| `output/B/<phase>/results/evaluation/<dataset>.sqlite3` | Fold recipes, completion markers, metrics and prediction payloads |

The wheel includes a [small weight index](../decisionlift/suites/weights.json) for the 16 study models. Inspect a model with `decisionlift weights liquid`. Verify an existing local directory with `decisionlift weights liquid --verify /path/to/liquid`. For an adapter, also pass `--base /path/to/base`. These checks read every file without a network connection. Other participants can supply `--inventory trusted.json` from an independently trusted source. The registry still fixes the model and revision.

Stage weights once on a connected CPU host with `python -m decisionlift.features.extraction.checkpoints --provider NAME`. Add `--verify` for an offline check of installed files, base revision, tokenizer and runtime assets. The staging lock serialises concurrent requests. A sealed checkpoint is verified before reuse. For study pins the actual file hashes must also match the independent packaged inventory. A wrong file and an equally wrong local marker cannot validate each other. Original adapter manifests pin the base by its exact revision and all file digests. New manifests also record its model name. A mismatched revision needs a separate versioned installation. Preserve the old checkpoint for any active or reproducible run. Hosted models pin their service version and need no local weights.

Print the verified provenance for a single model with `python -m decisionlift.features.extraction.checkpoints --provider liquid --inventory`. This includes the repository, exact commit, every file digest, any base model and the available runtime and tokenizer revisions. New retrieval receipts record the UTC start and completion time, client version and possible Hub cache reuse. A verified cache hit leaves the receipt unchanged. A retrieval timestamp records local acquisition, which may reuse cached bytes. `verified_at` is the latest check. A missing historical acquisition date stays null. Keep multiple revisions under separate versioned component IDs. Never replace a pinned checkpoint in place.

Share the index and approved numeric blocks. Keep working databases private. Working stores may contain input text, outcomes, local paths and run history. The portable response format excludes raw text, outcomes and structured predictors. Check dataset and model terms before distributing derived features. Keep credentials, caches and weights outside the bundle. A collaborator can use a reviewed block directly or obtain the pinned weights under the applicable licence to repeat inference.

## Reusing held-out predictions

The private evaluation store includes outcomes. For scoring and exchange, each outer fold also produces a label-free Parquet table with the original row ID, predictions, class order, split identity and recipe metadata. A score record names the logical path and the SHA-256 of those exact Parquet bytes.

On VSC the path starts at `output/B/<phase>/results/predictions/` on GPFS PROJECT. For each evaluation, component and dataset, `predictions.sqlite3` contains the Parquet bytes and checksums for all arms, predictors and folds. This keeps the file count manageable. Local runs can keep loose Parquet files. The same readers handle both layouts and reject conflicting copies.

A retry can reuse a published fold if it reproduces the same rows, predictions and scientific metadata from the same clean source revision. In that case the first publication keeps its checksum, job ID and measured cost. A conflicting prediction requires review. Different CPU allocations can contribute different folds under one requested configuration. Two distinct attempts at the same fold must be reconciled before aggregation.

To share one completed, verified cell, supply its three identifiers from the score record. The destination must be fresh. This writes standalone Parquet files and checksum manifests without running a model.

```python
from pathlib import Path
from decisionlift.core.utils.paths import fold_predictions_dir
from decisionlift.results.artifacts import export_prediction_cell

export_prediction_cell(
    fold_predictions_dir(record.evaluation), Path("share"),
    evaluation=record.evaluation, component=record.component.name,
    dataset=record.dataset.name,
)
```

Include the matching score record and check the dataset terms. To recompute a metric, collaborators join their own matching labels by row ID. A subset can reproduce only the comparisons for which it has all required folds and arms.

## Records

A record (`decisionlift.score/1`, `decisionlift/results/score.schema.json`) holds per-dataset
summaries of one component on one dataset. Its provenance names:

- `commit`: the 40-hex revision that computed the values;
- `dirty`: whether that working tree had uncommitted changes (absent only for a historical
  conversion whose job did not record it);
- `origin`: `native` (written by the evaluation's scorer from its own measurements) or
  `historical_conversion` (converted from an export written before jobs recorded their
  revision; the revision then comes from
  [`historical_sources.yaml`](../config/general/4_synthesis/historical_sources.yaml));
- `artifact_checksums`: content-addressed keys relative to the suite bundle,
  `artifacts/evidence/sha256/<sha256>` → `<sha256>`. A legacy key `output/...` names a file
  on the campaign storage.

Group A records are written by one native writer
(`decisionlift/evaluations/A/score_exports.py`). The records keep summaries only. Each A1,
A2 and A3 export, together with the A2 meaning-swap receipts and request stores, is a checksummed
evidence file. A1 consensus agreement is keyed by its fixed reference cohort
(`consensus/<cohort>-<roster digest>`). Earlier records were converted by
`python -m decisionlift migrate --suite <suite>`. This command is idempotent and
refuses to write if any value differs. Git history keeps the replaced files.

Metric ranges are declared in `decisionlift/results/metrics.py` (`METRIC_RANGES`) and checked
whenever a record is read.

### Validity: bounded meaning-following

The A2 answer-meaning swap asks each request a second time with the answer meanings reversed.
For each request, the meaning-following target is the original answer realigned to the swapped
order.

- `meaning_following_rate` (the validity axis, in [0, 1]): among *informative* requests,
  where the target differs from the original answer by a total variation of at least 0.1, the
  share whose swapped answer is closer (in total variation) to the target than to the original
  answer. Ties count one half. 1 means the model follows the meaning, 0.5 means no preference
  and 0 means it ignores the swap. `informative_requests` and `informative_rate` show how
  much of the panel could reveal the behaviour. The record's `ci` holds a per-dataset
  percentile bootstrap over informative requests (2,000 draws, seed 0).
- `meaning_following_ratio`: the paper's unbounded summary,
  `1 - sum(TV(swapped, target)) / sum(TV(swapped, original))` over all requests. It is undefined
  when no answer moves. It becomes strongly negative when answers barely move, because then
  any distance from the target dominates.

## Summaries

`decisionlift collect --suite <suite>` rebuilds every table from the records only.
`MANIFEST.json` checksums the tables and `sources.json` lists the SHA-256 of every record
read. The tables are described in `decisionlift/results/summaries.py`, including the paired
model-versus-model differences in `model_differences`.

## Artifacts

- `artifacts/evidence/sha256/<sha256>`: immutable evidence files (exports, receipts, request
  stores), installed with `decisionlift.api.publish_evidence(path, root=..., suite=...)`, which
  returns the `artifact_checksums` entry.
- `artifacts/predictions/`: label-free out-of-fold predictions (Group B).
- `artifacts/responses/`: the portable response bundle.

### Restore and verify a local evidence bundle

A clean checkout can verify record structure with `python -m decisionlift verify --suite decisionlift-v1 --records-only`. Full verification also needs the files that support the numbers. If you have the original exports, restore the missing files from their exact bytes. For the open-weight release, run this from the checkout root.

```bash
python -m decisionlift restore-evidence --suite decisionlift-v1 \
  --from output/general/0/manifests/before_extraction \
  --from output/A/A1/results/outputs --from output/A/A1/results/response_bias \
  --from output/A/A2/results/robustness --from output/A/A2/results/meaning_swap \
  --from output/A/A3/results/geometry
python -m decisionlift verify --suite decisionlift-v1
```

Repeat `--from` for the files or directories you want to search. The command matches SHA-256 values from the records, so a renamed file still works. It refuses to overwrite a changed object and leaves scores, source files and summaries untouched. An absent digest means the exact source still needs to be recovered. The command never fits a model. Keep the full evidence bundle private until the contents have been reviewed for sharing. A feature consumer can use the much smaller [block and index](#reuse-a-feature-block) independently.

## Release policy

A **suite** declares the evaluation protocol. A **snapshot** fixes the records available under that protocol. A **package version** identifies the software. A new component can enter a later snapshot without changing the suite. A change to a task, split, score definition, eligibility rule or headline aggregation needs a new protocol identity. Keep the earlier snapshots available for comparison.

Accept contributions continuously. Review a release candidate after a meaningful addition or correction. A monthly check is enough when there are few submissions. For a paper, freeze the exact snapshot before analysis and record the Dataset and Space commit IDs alongside the software commit. Corrections get a new snapshot and a description of the affected records. Keep historical figures linked to their original snapshot.

The [private Dataset](https://huggingface.co/datasets/AndreasG2001/DecisionLift) and [public Space](https://huggingface.co/spaces/AndreasG2001/DecisionLift) have independent revisions. The Space serves a reviewed snapshot and makes no live requests for private data. A change to a Dataset file cannot change the published scores until the board is rebuilt.

Start in `catalogue/`. Its small indexes refer to files in the same commit. `results.csv` lists measured tables and row counts. `datasets.csv` traces each input to its source. `partitions.parquet` gives the ordered fingerprints and folds. When included, `features.csv` lets you select a block by dataset, model, revision and input view and check its SHA-256.

Use `results/csv/` for spreadsheets or `results/parquet/` for typed analysis. Both folders hold the same 12 summaries. `metadata/` holds the release, source manifest, checksums and any resource inventories. The private release adds `prepared/` and `features/` for selective downloads. The table names below are relative to the chosen format folder.

| What you need | Smallest useful download |
|---|---|
| Compare models | `leaderboard` gives the model overview. `behaviour` gives the individual Group A measures, coverage and intervals. |
| Inspect an individual result | `per_dataset` covers individual tests. `metric_intervals` contains the within-dataset intervals available in the records. `model_differences` compares matched models. |
| Check a normalised score | `site_per_dataset` gives the raw value, fixed reference minimum and maximum, and `relative_100` for each eligible A1 or A2 cell. |
| Check prediction gains | `paired_gains` gives both five-fold scores and their changes on matched tasks. `predictor_matrix` and `rank_agreement` compare predictors. |
| Add one model | Download `results/measurements.parquet` and the release inventory, run missing cells and submit [only the new records](../CONTRIBUTING.md). `record_json` preserves the original measurements. |
| Reuse decision features | `metadata/response-index.json` identifies the blocks. Select `features/<component>/<dataset>/<joint or per_column>.zip`. Each archive holds the original four files. |
| Reuse the prepared inputs | `prepared/<dataset>/data.parquet` preserves column and row order, values and missing data. `metadata.json` records task, class order, upstream hashes and each row’s outer test fold. |

The private copy includes the actual study columns and targets, plus per-row model responses and request identifiers. It excludes question payloads, weight files, job logs and downstream prediction folds. The charts use only the summary tables. A pinned explorer reads source reviews from `catalogue/datasets.csv` when present. Earlier releases show the labels at collection. The download picker uses the file inventory in `metadata/resources.json`. Neither step requires downloading row-level data. Independent verification from original predictions requires the corresponding evidence bundle.

For public distribution, review source terms, attribution, privacy and model outputs separately. Never change this private repository to public, since its history would be accessible. Create a clean release containing only cleared material. To reproduce a restricted dataset from its original source, fetch the pinned version, verify its input hashes and use the registered loader.

## Input tables

Each [upstream repository](https://huggingface.co/collections/multabench/multabench-6ad47e4de18e12fe3931a551) serves one dataset. [Load it directly](../guides/reproducing.md#load-one-table) or use `decisionlift stage-inputs --out dist/inputs` to prepare an independent processed edition per dataset. This command runs locally and never uploads.

- `data.parquet` contains the exact study columns, labels, types, missing values and row order.
- `metadata.json` preserves task metadata and adds the source identifiers, integrity checks and five-fold assignment.
- `README.md` identifies the original source, the upstream study input and the MulTaBench repository. The source terms apply to the dataset.

The small [partition index](../decisionlift/suites/partitions/decisionlift-v1.parquet) also ships with the package and compact catalogue. It contains no observations or targets. One table, one feature block and one score record are separate units of reuse. The private bulk backup remains a complete inventory. A table can be prepared independently without changing it or copying a user's prediction files.

## Prepare a release for Hugging Face

Build a preview in a new directory. This is an offline operation.

```bash
decisionlift stage-hub --suite decisionlift-v1 --out dist/review --compact
```

A Dataset holds one suite. `--compact` writes `results/measurements.parquet` with evaluation, component, dataset and the complete JSON record. `results/parquet/records.parquet` is the smaller record inventory. The download overview lists only tables with rows. Empty schemas stay in the verified bundle so existing readers can load it. The client also reads older flat compact releases by commit. The publisher moves recognised flat files to the new layout in one commit and refuses to replace unknown files. Older Dataset commits remain unchanged.

Omit `--compact` for a directory tree with individual JSON files, including when staging a separate release of approved features. Use different destinations for the two layouts. Never make a private archive public by changing its visibility.

The Space can serve just `index.html` and its card. The HTML embeds the records used for charts and table downloads. The local `space/data/` exports and `space/MANIFEST.json` also let a maintainer audit the build offline.

`dataset/metadata/release.json` in compact releases or `dataset/release.json` in directory releases identifies the snapshot by its SHA-256 digest. It binds the suite, score inventory, summary manifest, index and feature availability. A published board identifies the pinned Dataset commit. A local preview identifies its embedded data by a digest, so changed panels or approvals are distinguishable even with identical score records. The full snapshot digest also changes if the same scores ship with a different feature inventory.

Open `dist/review/space/index.html`. The Space includes the static page, downloadable tables, a card and checksums. The separate `dataset/` directory holds compact score records, summary tables and the feature index. By default neither directory includes the numerical feature files, fold predictions, private evidence or weights. A publisher can set `--dataset-id OWNER/NAME` to identify the Dataset in the Space card.

For a private owner copy, add `--private-assets` to both `stage-hub --compact` and `publish-hub --snapshot`. Use the same flags for updates so the publisher checks the existing resources. This mode requires a complete response index, source tables and all blocks. It rebuilds and checks the original study splits, then binds every prepared file and archive to `metadata/resources.json`. The private publisher verifies the personal owner and destination and refuses to publish those resources with `--public`. Summary-only staging remains the default.

Run `decisionlift rights` before staging numerical features for redistribution. The [review register](../decisionlift/suites/redistribution/decisionlift-v1.json) lists the available source evidence and the next check for each dataset. A source licence label alone cannot clear the output of a hosted service or the row identifiers.

1. Match the exact upstream version to the dataset terms. Check the original source, competition terms, privacy obligations and the model provider's terms. Obtain written permission when the grant is unclear. Record any attribution language.
2. A reviewer must record `reviewer`, `reviewed` (ISO date), `evidence`, `terms`, `attribution` and the reported `panel_sha256` in the dataset's `approval`. Confirm `features`, `request_identifiers`, `privacy` and `model_terms` individually. A source revision or block change invalidates the approval.
3. Use `--responses` in a new destination only after every panel passes. To test packaging locally use `--responses --private-preview` and keep those files private. For a partially cleared collection, prepare a separately reviewed subset with its own index. Never remove blocks silently from a complete release.
4. Review the compact results separately for rights, sensitive information, coverage and the scoring rule. Publish only the approved `dataset/` contents to the intended Dataset. Record the full commit hash. The Space is a separate repository. Use the paired command below to refresh the charts at publication.

### Update the Space from a reviewed Dataset

Use the suite’s configured `hub.dataset` and a fresh destination. Install the optional Hub client as described [below](#fetching-a-published-bundle). Replace `DATASET_COMMIT` with all 40 lowercase hexadecimal characters of the approved Dataset revision.

```sh
decisionlift report --suite decisionlift-v1 --site dist/space-review --dataset-revision DATASET_COMMIT
```

This command verifies the summaries and inventories in a temporary directory and builds the site from that Dataset commit. When the release includes research files, it checks `metadata/resources.json` for download paths and checksums. It leaves the prepared tables and features on the Hub. The command ignores local results and never writes to the Hub. Omit `--dataset-revision` to preview local summaries without the private file picker.

Review the staged card and results, including the inventory and release digest. For the private release including the prepared tables and feature blocks, run the first command below from the trusted maintainer checkout. For a separate results-only destination omit `--private-assets`. Replace `DATASET_COMMIT` and `SPACE_COMMIT` with the respective current heads. Use the `publication_sha256` from `dist/review/review.json` as `PUBLICATION_SHA256`. It covers the data snapshot and the exact Dataset card and catalogue files. A change to sources, attribution or download metadata requires a new review even if every score is unchanged. Use an account with permission to write those two repositories.

```sh
decisionlift publish-hub --dataset-parent DATASET_COMMIT --space-parent SPACE_COMMIT --snapshot PUBLICATION_SHA256 --private-assets --public-space
```

The command stages the local records again, checks the approved digest, commits and verifies the Dataset, then builds the Space from its summaries. Only `index.html` and `README.md` go to the Space. With `--public-space` the archive stays private and the code omits its links and download inventory. Without visibility flags both destinations must be private. Use `--public` for two public repositories with no private history. The publisher leaves visibility unchanged and stops on a competing update. Keep write credentials in trusted maintainer sessions.

For a retry after the Dataset succeeded, read both current heads and use the new Dataset commit. Verify the served summaries and record both commits. To build the public page from reviewed local results only, run `decisionlift report --public-space --site output/site`. The release fingerprint identifies the embedded values.

```sh
decisionlift publish-hub --dataset-parent DATASET_COMMIT --space-parent SPACE_COMMIT --space-only --public-space
```

## Reading the page

The [builder](../decisionlift/reporting/site.py) assembles the [page assets](../decisionlift/reporting/assets/). **Summary** ranks models on a chosen measure. **Data** lists tasks and sources. **Group A · Behaviour** separates answer quality, sensitivity to wording, order and meaning, and similarity. **Group B · Added value** compares paired gains. **Synthesis** connects behaviour, gains and cost. Download CSV or JSON for selected rows. The [Git tables](decisionlift-v1/summaries/) include Parquet. Missing estimates stay blank. Only complete reviewed utility enters the ranking.

Select two models in **Model overview** for a paired dataset view. The chart keeps an unmeasurable reversal separate from a measured zero. A complete-panel bootstrap interval appears only for its original comparison. Filtering the chart never estimates a new interval. **Link to view** saves the selected filters and a release fingerprint. A link from another snapshot opens the current defaults with a warning.

**Results by predictor** optionally rescales a raw change within one dataset and predictor. It assigns 0 to the lowest and 1 to the highest change among ranked participants in that snapshot. Every participant needs an eligible pair with the same baseline. A tie across the entire range or a missing pair leaves the relative value undefined. Display filters keep the comparison set fixed. A later snapshot can change that set, so compare raw gains and headroom shares across releases. A relative 1 can still mean a loss. The optional A1/A2 view uses a separate reference set.

**Model overview** opens the full table in original units, with extraction cost alongside A1, A2 and A3. Each card opens the evidence for that group. Select a measure for the underlying datasets or select two models for a paired comparison. A1 measures how the answers relate to observed outcomes. A2 checks changes under controlled interventions. A3 averages Spearman correlations of pairwise distances across the three specified encoders and 18 datasets. Its sign and magnitude describe agreement. They do not measure predictive utility.

**Normalised** is an exploratory summary. On each eligible dataset convert each measure to 0–100 using the weakest and strongest reference values. Reverse calibration error and each of the three sensitivity measures. A constant reference receives 50. Clip out-of-range values. Average datasets per measure and measures per group. A1 averages binary AUC, multiclass AUC, regression rank correlation and calibration. A2 averages meaning-following (12 datasets), wording stability (18), field-order stability (16) and option-order stability (6). The three stability measures subtract replay variation from total variation on joint requests. Field order needs multiple fields and option order applies to multiclass tasks. Replay and averaging diagnostics remain separate. The final score is the mean of A1 and A2. A missing input leaves the affected group and final result undefined. Cost, A3 and B stay separate.

**Ranks** orders each directional column across the full release before filtering. The toggle works in original or normalised units. Tied values share rank and the next rank counts all preceding values. A3 has no preferred direction. Rank costs only on the same recorded hardware. Ranks can change with new submissions. Filters do not recompute the comparison.

Reporting specification 3 in `metadata/sources.json` pins the 16 reference model revisions, including the 12 complete references for meaning-following. Adding a participant leaves existing scales unchanged. A change to the references or formula requires a new reporting version. Version 2 averaged meaning-following and wording alone. Version 3 adds both order interventions to A2 and publishes the per-dataset scale inputs. The previous revision remains available by commit. Study protocol 1 and the original measurements remain fixed. Very small differences can span 100 points. Check the original intervals and paired differences before interpreting a gap.

## Fetching a published bundle

Install the optional Hub client using `python -m pip install ".[staging]"` from the checkout. Substitute its Dataset identifier and immutable commit. The first two commands work with either layout. The last two commands require the corresponding resources in the selected release and authorised read access.

```bash
decisionlift fetch --suite decisionlift-v1 --repo OWNER/NAME --revision COMMIT --summaries-only
decisionlift fetch --suite decisionlift-v1 --repo OWNER/NAME --revision COMMIT
decisionlift fetch --suite decisionlift-v1 --repo OWNER/NAME --revision COMMIT --features cloudflare BIN_TEXT_FAKE_JOB_POSTING joint
decisionlift fetch --suite decisionlift-v1 --repo OWNER/NAME --revision COMMIT --prepared BIN_TEXT_FAKE_JOB_POSTING
```

Read the original frame and align the features before reordering or splitting rows. In this example the release index supplies the model revision to pin. Use the reviewed commit for both downloads.

```python
import json
from pathlib import Path
from decisionlift.api import released_dataset, released_features

name = "BIN_TEXT_FAKE_JOB_POSTING"
data = released_dataset(name)
index = json.loads(Path("results/decisionlift-v1/response-index.json").read_bytes())
entry = next(r for r in index["artifacts"] if (r["component"], r["dataset"], r["representation"])
             == ("cloudflare", name, "joint"))
block = released_features("cloudflare", name, "joint", revision=entry["revision"],
                          data_identity=data.source["data_identity"],
                          row_ids=[f"csv:{i}" for i in range(len(data.frame))])
```

Fit each learner’s imputers, encoders and scaling steps inside its training fold. Only the common input table is shared.

Both summary and full downloads check the suite, version and record count. The full download also checks each record against `sources.json` and matches any response index to the release. The third and fourth commands retrieve the relevant inventories and only the selected block or table. A manifest is installed after its data files, and the response index follows the verified blocks. Use [the reader](#reuse-a-feature-block) above. Keep different releases in separate roots with `decisionlift --root DIRECTORY fetch ...`. An existing index that differs prevents a partial install. The suite can supply a default repository through `hub.dataset`. A digest checks file integrity. To establish provenance, obtain the commit and index from a trusted publisher.

A complete evidence release is a separate choice. Prepare approved prediction cells under `results/<suite>/artifacts/predictions/` and use `decisionlift.results.fetch.stage` with `artifacts=True` after inspecting evidence for redistribution rights. The full installer uses `fetch --artifacts` and also checks the evidence digests, response inventory and every prediction fold. Missing or unreferenced folds block installation. Full metric verification requires matching local data. Verification and re-execution prefer installed predictions unless you pass `--artifacts DIR`.

## Review and branch protection

The [results workflow](../.github/workflows/results.yml) checks schemas, source commits, evidence and metric ranges. It independently rebuilds each suite's summary tables. A [separate check](../.github/workflows/result-ownership.yml) runs the base branch's ownership code with read-only access. It reads the pull request creator's numeric GitHub ID and examines Git changes without executing the contributor's code. A contributor can add a new component. An existing or reserved component needs a grant in [the base branch registry](../.github/result-owners.json), keyed by component name with an array of numeric account IDs. Only the repository owner can grant access, delete records or edit attestations.

Before accepting independent submissions, enforce these rules on `main` through GitHub repository settings.

1. Limit writes and merges to the owner. Block branch deletion, force pushes and bypasses. Require review of externally submitted changes and dismiss stale reviews. Contributors use forks and provide references to reviewable evidence. They need no write permission on the project or either Hub repository.
2. Require `quality`, `verify` and the `decisionlift/ownership` commit status from GitHub Actions. The trusted `pull_request_target` workflow evaluates base-branch code. A second job has only status-write permission, reads no repository files and posts the outcome to the candidate commit. Test this on a genuine fork PR before making the rules mandatory. Never give the contributor's runner private credentials.
3. Rehearse a new component, an existing component without a grant and a changed summary. Only the first should pass the ownership check. For restricted evidence, a maintainer independently reproduces the score and records the reviewed digest on the trusted base. Recheck the contributor change against that base.
4. Use the submitted records as input to a maintainer release PR. Regenerate the summaries using `decisionlift collect --suite decisionlift-v1`, verify the release and include both records and tables together. Close the original proposal after incorporating it. Publishing to the Hub is a separate, reviewed step.

A workflow file or a `CODEOWNERS` entry by itself does not activate repository protection.
