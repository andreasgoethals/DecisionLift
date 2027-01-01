# Results bundles

This repository contains score records, derived summaries and a response index. The [public leaderboard](https://huggingface.co/spaces/AndreasG2001/DecisionLift) embeds the summaries needed for its charts. The single private Dataset holds the larger research files alongside the scores. The table compares local storage with the expanded interchange format. The [compact release](#choose-the-smallest-download) on the Hub stores the original score JSON in one Parquet table.

| Content | Under `results/<suite>/` | When shared under `<suite>/` | Tracked |
| --- | --- | --- | --- |
| Score records | `<evaluation>/<component>/@scores.json` | `records/<evaluation>/<component>/<dataset>.json` | Yes |
| Tables and checksums | `summaries/` | `summaries/` | Yes |
| Portable block inventory | `response-index.json` | `response-index.json` | Yes |
| Prepared tables and metadata | `prepared/<dataset>/` | `prepared/<dataset>/` in the private Dataset | No |
| Responses, evidence and predictions | `artifacts/` | `artifacts/` | No |

Previous score records live under `superseded/`. Locks stay outside the release. The [framework notebook](../notebooks/general/5_framework_results.ipynb) reads the published tables on a CPU.

## Read or update one score

Each evaluation keeps one indexed JSON file per component. The first line lists each dataset, the byte length of its score and its SHA-256 digest. The following array stores the original score documents verbatim. Each dataset keeps its own identity, revision and provenance. The reader can seek to one score without parsing the other scores.

`store.record_files` returns logical paths such as `A2/strands/BIN_TEXT_JIGSAW_TOXICITY.json`. Read them through `ScoreRecord.read` or `store.record_bytes`. Use `store.write_record` for additions. It locks just that component and atomically replaces its batch. Previous directories with loose scores remain readable and writable. Do not mix the two layouts in a component.

```python
from decisionlift.results import store

for path, score in store.iter_records("decisionlift-v1", evaluation="A2", component="strands"):
    print(score.dataset.name, store.record_sha256(path))
```

To migrate another checkout, stop writers first. Run `decisionlift.results.score_batches.migrate(suite, source_root, empty_staging_root)` with separate results roots. It copies current scores only and checks every member. Keep summaries, history, indexes and evidence. Verify the complete staged suite against the original inventory before switching readers. Retain an independent recovery copy until the switch has been verified.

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

### Convert older expanded blocks

The export command above already writes one `<component>.zip` per model. Verify those ZIPs directly. A single downloaded block can stay expanded. Both layouts keep the index at the suite root. Each archive preserves the Parquet files, identities and manifests byte for byte. Raw provider logs and checkpoints stay separate.

Only use the converter for an existing **expanded** collection with every indexed block of the selected model. Point `EXPANDED` to the root containing `<component>/<dataset>/<view>__<id prefix>/`. Choose a separate, unused private directory outside the checkout for `STAGING`. For example, to pack Cloudflare, run

```sh
python -m decisionlift.results.response_packs results/decisionlift-v1/response-index.json "$EXPANDED" "$STAGING" cloudflare
```

Repeat for every indexed component before verifying the complete set with `python -m decisionlift verify --suite decisionlift-v1 --responses "$STAGING"`. A retry checks the existing archive against the original. Preserve the previous generation and its recovery copy. Use a separate, inactive release root. Switch new readers to the verified release with writers stopped. Keep the previous root intact until every old reader has finished. Mixing an archive and an expanded copy of the same block in a single directory is ambiguous and fails validation. The download protocol still supports one block at a time.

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

The logical paths start at `output/B/<phase>/results/predictions/`. A writer can keep loose Parquet files or append them to one `predictions.sqlite3` per component and dataset. In the private evaluation database the writer compresses eligible prediction payloads and shares identical row IDs and labels across folds. The digest covers the original Parquet bytes.

An idle study can store all components of one dataset as a pair under the same phase's `results/` directory.

| Private file | What it holds |
|---|---|
| `evaluation/<dataset>.sqlite3` | Complete evaluation records, including labels, timings, splits and predictions |
| `predictions/<phase>/@<dataset>.folds.sqlite3` | Export names, checksums and the metadata needed to reconstruct each label-free fold. A fold that cannot be reconstructed byte for byte is stored in full. |

Keep the pair together. The index depends on the private store. Use `prediction_files` and `read_predictions_with_checksum` from `decisionlift.results.artifacts` for all three layouts. The readers reject duplicate publications. A new component can add a working cell beside an earlier index. Once the study is idle, run `python -m decisionlift.evaluations.common.seal_predictions ROOT TARGET PHASE DATASET` with the phase’s `results` directory as ROOT and a new staging directory as TARGET. It combines old and new cells and verifies the result without replacing the source. Use `--expand` on a complete pair to recover independent stores. To exchange predictions, export standalone files using the example below. Never upload the private pair.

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

Install `python -m pip install '.[evaluation]'` and run `decisionlift collect --suite <suite>`. This rebuilds the tables from the score records and the suite's pinned inputs. `sources.json` identifies the records and allocation review by SHA-256. `MANIFEST.json` checksums the outputs. See [the table builder](../decisionlift/results/summaries.py) for paired comparisons in `model_differences` and the other tables.

For the original 16 models, [the allocation review](../decisionlift/suites/decisionlift-v1.allocations.json) binds each correction to the exact compute record. In `cost`, `gpu_seconds` adds successful and interrupted extraction allocations. The rate divides that total by distinct requests and multiplies by 1,000. It includes startup and I/O while the GPU was allocated. `inference_gpu_seconds` covers only the `timed_requests` captured by the journals. Use the separate columns to check coverage. The historical records and their per-dataset metrics retain the original successful-job accounting.

## Artifacts

- `artifacts/evidence/sha256/<sha256>`: immutable evidence files (exports, receipts, request
  stores), installed with `decisionlift.api.publish_evidence(path, root=..., suite=...)`, which
  returns the `artifact_checksums` entry.
- `artifacts/predictions/`: label-free out-of-fold predictions (Group B).
- `artifacts/responses/`: the portable response bundle.

### Restore and verify a local evidence bundle

A clean checkout can verify record structure with `python -m decisionlift verify --suite decisionlift-v1 --records-only`. Full verification also needs the files that support the numbers. If you have the original exports, restore the missing files from their exact bytes. For the open-weight release, the command below restores the Group A exports and other checksummed evidence. Full verification also reads the original labels and [private prediction files](#reusing-held-out-predictions) for Group B. Keep the compact index and its backing store together. A missing prediction directory fails the affected records as a group. Use `--records-only` for a portable score release.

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

Use `results/csv/` for spreadsheets or `results/parquet/` for typed analysis. Both folders hold the same 12 summaries. `metadata/` holds the release, source manifest, checksums and any resource inventories. The private archive includes all tables under `prepared/` and all blocks under `features/`. An approved subset may contain either or both directories. The table names below are relative to the chosen format folder.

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

For public distribution, review source terms, attribution, privacy and model outputs separately. A visibility change would expose earlier revisions too. Keep this Dataset private until all accessible history has been reviewed and any uncleared files have been removed from public reach. To reproduce a restricted dataset from its original source, fetch the pinned version, verify its input hashes and use the registered loader.

## Input tables

Each [upstream repository](https://huggingface.co/collections/multabench/multabench-6ad47e4de18e12fe3931a551) serves one dataset. [Load it directly](../guides/reproducing.md#load-one-table) or use `decisionlift stage-inputs --out dist/inputs` to prepare an independent processed edition per dataset. This command runs locally and never uploads.

- `data.parquet` contains the exact study columns, labels, types, missing values and row order.
- `metadata.json` preserves task metadata and adds the source identifiers, integrity checks and five-fold assignment.
- `README.md` identifies the original source, the upstream study input and the MulTaBench repository. The source terms apply to the dataset.

The [partition index](../decisionlift/suites/partitions/decisionlift-v1.parquet) ships with the package and the compact catalogue. [Read it offline](../guides/reproducing.md#load-one-table) with `decisionlift.api.partition_index(dataset_id)` to check row IDs, held-out folds and fingerprints without observations or targets. A table, a feature block and a score record can be reused separately.

## Prepare a release for Hugging Face

Build a preview in a new directory. This is an offline operation.

```bash
decisionlift stage-hub --suite decisionlift-v1 --out dist/review --compact
```

A Dataset holds one suite. `--compact` writes `results/measurements.parquet` with evaluation, component, dataset and the complete JSON record. `results/parquet/records.parquet` is the smaller record inventory. The download overview lists only tables with rows. Empty schemas stay in the verified bundle so existing readers can load it. The client also reads older flat compact releases by commit. The publisher moves recognised flat files to the new layout in one commit and refuses to replace unknown files. Older Dataset commits remain unchanged.

Omit `--compact` for a directory tree with individual JSON files, including when staging a separate release of approved features. Use different destinations for the two layouts. Never make a private archive public by changing its visibility.

The Space can serve just `index.html` and its card. The HTML embeds the records used for charts and table downloads. Large tables use gzip and base64 inside the HTML. Source terms and release metadata remain plain JSON. A current browser opens the page offline and unpacks the same numbers for the charts and downloads. The original summary files and snapshot identity are unchanged. The local `space/data/` exports and `space/MANIFEST.json` also let a maintainer audit the build offline.

`dataset/metadata/release.json` in compact releases or `dataset/release.json` in directory releases identifies the snapshot by its SHA-256 digest. It binds the suite, score inventory, summary manifest, index and feature availability. A board linked to a public Dataset identifies the pinned commit. A standalone board uses a digest of its embedded data, which also changes when a panel changes. The full snapshot digest also changes if the same scores ship with a different feature inventory.

Open `dist/review/space/index.html`. The Space includes the static page, downloadable tables, a card and checksums. The separate `dataset/` directory holds compact score records, summary tables and the feature index. By default neither directory includes the numerical feature files, fold predictions, private evidence or weights. A publisher can set `--dataset-id OWNER/NAME` to identify the Dataset in the Space card.

For a private owner copy, add `--private-assets` to both `stage-hub --compact` and `publish-hub --snapshot`. Use the same flags for updates so the publisher checks the existing resources. This mode requires a complete response index, source tables and all blocks. It rebuilds and checks the original study splits, then binds every prepared file and archive to `metadata/resources.json`. The private publisher verifies the personal owner and destination and refuses to publish those resources with `--public`. Summary-only staging remains the default.

### Review a single table or feature block

The current Dataset is a private archive. The following workflow supports later public releases. The [review register](../decisionlift/suites/redistribution/decisionlift-v1.json) records the source evidence for each dataset. Review the exact version, terms, attribution and privacy of each requested item. A table and a model's responses have separate permissions.

```sh
decisionlift rights --table REG_TEXT_BOOK_PRICE
decisionlift rights --feature cloudflare BIN_TEXT_FAKE_JOB_POSTING joint
```

These examples report review status and an `asset_sha256`. They grant no permission. In the corresponding dataset's `asset_approvals` map, key an entry by `table` or `MODEL/VIEW` (for example `cloudflare/joint`). Record the reported fingerprint, `reviewer`, `reviewed` (ISO date), `evidence`, `terms`, `attribution` and `privacy: true`. Use a public evidence reference. A table requires `prepared_table: true`. Each feature ZIP requires `features: true`, `request_identifiers: true` and `model_terms: true`. A changed source, row identity, model revision or file invalidates the corresponding approval. Adding an unrelated block leaves the existing approvals intact.

After review, repeat the selected flags on `stage-hub --compact`. For example, an approved block can be staged on its own.

```sh
decisionlift stage-hub --compact --out dist/approved --feature cloudflare BIN_TEXT_FAKE_JOB_POSTING joint
```

Review the results, catalogue, attributions and checksums. The full response index still identifies every measured block. Only the files listed in `metadata/resources.json` are downloadable in that edition. For a public destination with no private history, repeat the same flags on `publish-hub --public --snapshot ...`. The publisher rechecks the selection and blocks public uploads while the register reserves the Dataset ID as `private_archive`. Keep using the single private Dataset and public Space below. Before changing that designation, review the entire accessible history, including any earlier versions of the files.

The older expanded `--responses` option exports every block. It requires the complete panel approvals reported by `decisionlift rights` without selectors. For local verification only, `--responses --private-preview` creates a private copy.

### Update the Space from a reviewed Dataset

Use the suite’s configured `hub.dataset` and a fresh destination. Install the optional Hub client as described [below](#fetching-a-published-bundle). Replace `DATASET_COMMIT` with all 40 lowercase hexadecimal characters of the approved Dataset revision.

```sh
decisionlift report --suite decisionlift-v1 --site dist/space-review --dataset-revision DATASET_COMMIT
```

This command verifies the summaries and inventories in a temporary directory and builds the site from that Dataset commit. When the release includes research files, it checks `metadata/resources.json` for download paths and checksums. It leaves the prepared tables and features on the Hub. The command ignores local results and never writes to the Hub. Omit `--dataset-revision` to preview local summaries. Include `--public-space` whenever the Dataset is private and the page is intended for public visitors.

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

The [builder](../decisionlift/reporting/site.py) assembles the [page assets](../decisionlift/reporting/assets/) from the checked summaries. Five views answer different questions.

- **Findings** starts with the gain from adding decision features to three different sets of inputs. Within each dataset and predictor, the default is the median change across the fixed roster of decision models. Switch to the mean to see how individual models affect the result. Average across predictors within each dataset, then across datasets of the same task type. AUC and R² stay separate. Counts use dataset–predictor pairs, with changes within ±0.001 counted as ties.
- **Prediction gains (Group B)** compares the same predictor on the same held-out rows. The three baselines are structured inputs with text availability (B1), the same inputs with frozen E5-small (B2) and the same inputs with fine-tuned E5-small (B3). B3 replaces the frozen embeddings. Systems that read text directly use their own predictors (B4). In B5, the study takes the median across models within each matched training draw before averaging draws. A single-model curve uses only that model. B6 compares text fields. Follow its notebook link to the held-out call allocation study.
- **Answer diagnostics (Group A)** asks what answers reveal about outcomes (A1), which interventions change them (A2) and whether nearby texts receive similar answers (A3). In A2, inspect rewording, field order, option order and changes in meaning separately. A model without enough informative reversals has coverage in place of a rank. In A3, choose a reference encoder to compare pairwise distances and nearest neighbours.
- **Models & cost** groups the leaderboard, efficiency frontier and head-to-head comparison. B1 uses the share of the remaining gap to one. A perfect baseline leaves only the raw change defined. Even a small gain can close a large share of a small gap. B3 uses raw gains within each task type. The frontier shows the best observed value at or below each time budget. The optional market estimate multiplies B200 seconds per 1,000 distinct requests by an adjustable hourly USD rate and divides by 3,600. It includes all reviewed feature extraction attempts and excludes downstream training. Use the provider's metered price for hosted inference.
- **Datasets & reuse** lists targets, text fields and upstream sources. Use the filters to find tasks with a particular outcome type or number of fields.

The exploratory rank correlations compare decision models within each task and predictor. They require a complete reference panel and use raw gains. Average across predictors first and then datasets. A diagnostic that requires outcomes can help interpret a result but cannot select a model before seeing those outcomes.

The default predictor in **Compare inputs** has the best mean baseline rank when the baseline panel is complete. The initial decision model leads the overall lift ranking. These are descriptive choices across the benchmark. Each remains fixed across tasks until you change it.

Open a model profile to inspect estimates, coverage and paired comparisons. Extraction time is GPU seconds per 1,000 distinct requests. It excludes training the downstream predictor. Compare times on the same recorded hardware. Intervals describe their original comparisons. Filtering never estimates a new interval. **Copy view link** saves the main filters and a release fingerprint. Opening a link from another snapshot restores the current defaults with a warning.

**Download** offers CSV and JSON. Individual charts and tables also offer downloads. The [Git tables](decisionlift-v1/summaries/) include Parquet.

### Comparing ranks and scales

In **Prediction gains**, the normalised scale places raw gains within one dataset and predictor between the lowest (0) and highest (100) in the ranked roster. All participants need eligible pairs with the same baseline. A constant range or a missing pair leaves the value undefined. Display filters keep the comparison set fixed. A later release may change that set. Even the highest relative score can represent a loss. Compare raw changes and shares of the gap closed across releases.

In **Answer diagnostics**, **Normalised** is an exploratory summary. On each eligible dataset convert each measure to 0–100 using the weakest and strongest reference values. Reverse calibration error and each of the three sensitivity measures. A constant reference receives 50. Clip out-of-range values. Average datasets per measure and measures per group. A1 averages binary AUC, multiclass AUC, regression rank correlation and calibration. A2 averages meaning-following (12 datasets), wording stability (18), field-order stability (16) and option-order stability (6). The three stability measures subtract replay variation from total variation on joint requests. Field order needs multiple fields and option order applies to multiclass tasks. Replay and averaging diagnostics remain separate. The final score is the mean of A1 and A2. A missing input leaves the affected group and final result undefined. Cost, A3 and B stay separate.

The historical `tar_gain_share` column in `leaderboard` divides two averages that mix raw AUC and R² gains. It remains available for reproducing older reports. For the added value of answers alongside fine-tuned text, use the matched B3 changes in AUC and R² shown separately in the explorer.

**Ranks** uses unrounded values. Ties share a rank and the next rank counts all preceding values. Incomplete panels stay unranked. A3 measures agreement with encoder distances and has no preferred direction.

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

## What the first edition covers

The [study audit](../notebooks/general/3_study_audit.ipynb) distinguishes saved folds from verified comparisons. The [framework notebook](../notebooks/general/5_framework_results.ipynb) reads the published records independently of the original prediction databases.

### Answer behaviour

The study has verified joint and per-column features for 16 decision models on 18 datasets, plus three frozen encoders on all 18. A1 covers all 576 decision-feature blocks. A2 includes 192 answer-meaning comparisons on the applicable binary and regression datasets. A3 compares decision and embedding distances. The suite records link each reported number to its source. For releases whose exporter omitted a revision, the [historical source evidence](../config/general/4_synthesis/historical_sources.yaml) binds the available native job evidence to the exact export checksum. A3 records identify the source used by all 18 dataset workers.

The meaning test reverses the meanings of the answer options. A nearly symmetric answer would look the same whether the model followed the new meanings or ignored them. In 11 of the 192 comparisons, none of the 500 paired requests could distinguish the two behaviours at the registered threshold. The [coverage table](../results/decisionlift-v1/summaries/behaviour.csv) shows the available evidence and withholds a complete-panel rank for those four models on that measure.

A2 compares each intervention with an unchanged request executed in the same run. For three batch-sensitive models, companion requests and their order are held fixed. Strands 2B reproduced the archived probabilities exactly on 11 datasets. On seven datasets, some fresh probabilities differed by up to 0.0192. The exports retain those differences and the paired intervention effects.

The signed Strands audit counted 4,909 of 16,876 original requests above the 0.001 tolerance. Of those, 93 were at the boundary within floating-point precision. New native runs record `probability-ulp-v1` in their design and count those as ties. The [comparison code](../decisionlift/evaluations/A/replay_evidence.py) reproduces the original counts for historical evidence. Keep different protocol runs in separate output roots.

### Product Sentiment

Interpret the direct scores for this dataset with care. The [published MulTaBench mapping](https://github.com/alanarazi7/MulTaBench/blob/3bb95079a6146ed35d45187e98bcad5b063273a1/multabench/datasets/annotated/MUL_TEXT_CONSUMER_PRODUCT_SENTIMENT.py) follows the [competition description](https://analyticsindiamag.com/deep-tech/product-sentiment-classification-weekend-hackathon-19). Codes 2 and 3 mean “Positive” and “No Sentiment” in that description. Earlier annotations of the same posts suggest the reverse.

We compared [the published table](https://huggingface.co/datasets/multabench/core-text-cls-product-sentiment) with [a 2021 copy of the SXSW annotations](https://github.com/lauravlad/Twitter-Sentiment-Analysis-Apple-Google/blob/42c620a9278645462060fdad2880bd0fdeb6f61d/list.csv) and [a second copy](https://huggingface.co/datasets/rahmaabusalma/Product_Tweets_Dataset/blob/3e5ca2d797b48ee8b68ab8bc2a11f289cbc992fe/final_data.csv). Both copies give the same counts and share a source. Each exact text counts once. We excluded conflicting labels in either file. We could match 5,079 of the 5,084 distinct texts unambiguously.

| Released name | Earlier annotation | Distinct texts |
| --- | --- | ---: |
| Positive | No emotion toward brand or product | 3,009 |
| No Sentiment | Positive emotion | 1,649 |
| Negative | Negative emotion | 324 |
| Cannot Say | I can't tell | 97 |

**Effect on interpretation.** We reproduced the released joint scores on all 5,091 rows before testing a hypothetical exchange of the two names for scoring only. Median macro AUC across the 16 models rose from 0.540 to 0.800. Median calibration error fell from 0.504 to 0.102. A trained predictor can learn a mapping between probability columns and the published codes. Direct scoring instead assumes that the columns and names agree.

The benchmark keeps the published labels, questions, splits and scores. The [direct comparison](../notebooks/A/A1.ipynb) and [model choice analysis](../notebooks/B/B6.ipynb) also report a sensitivity check that omits this dataset. The mean classification gain over tuned E5 changes from 0.0059 to 0.0053 AUC. Its average within-task rank correlation with direct discrimination rounds to 0.78 either way.

To check the counts, download either linked reference CSV as published and run `python -m study.sentiment_audit PATH_TO_CSV` with the study table installed. Add `--scores` to repeat the scoring check with the verified A1 export and its local joint feature blocks. The [audit](../study/sentiment_audit.py) verifies the file hashes and prints aggregates only.

### Predictive comparisons

[Experiment 0](../notebooks/general/0.ipynb) qualifies extraction and [A0](../notebooks/A/A0.ipynb) qualifies the behavioural comparisons. [B0](../notebooks/B/B0.ipynb) qualified all seven runtimes for the original comparison using 174 full-fold profiles. The first B5 revision passed a fresh preflight, four predictor contracts and 27 measured folds. The revised linear contract covers the small-sample extrapolation checks. Each reported Group B result still requires five verified outer folds.

Those 174 profiles refer to the original qualification. A fresh launch checks the current implementation against its own requirements. The catalogue now includes revised low-label checks and the optional native-system extension. A pending check on new code does not revoke a recorded qualification.

**How many labels are available?** The [B5 notebook](../notebooks/B/B5.ipynb) compares 63,756 configurations across 318,780 fold scores, including draws of 32 and 64 labels. Early linear regressions were unstable with low-rank embeddings or inputs far outside the small training sample. The current version uses ridge regression and limits each numeric input to its training range, including for the baseline. Negative scores remain visible.

**Which calls are worth making?** The [B6 study](../notebooks/B/B6.ipynb) replays predictions from all 18 tables. At a quarter of the new joint requests, a ridge rule trained on other tables gained 0.0518 AUC over the structured baseline, compared with 0.0508 for random allocation. On regression the corresponding gains were 0.0800 and 0.0894 R². The rule beat random allocation on five of nine classification tables and three of nine regression tables. A quarter of new joint requests still uses roughly 86% of all calls once training is included.

When rows instead need both joint and per-field answers, ridge beats random allocation by 0.0074 AUC on average but trails it by 0.0205 R². These exploratory comparisons show why a useful answer alone is insufficient to decide which rows to query. The [replay reports](../study/README.md#reproducing-the-selection-analysis) are study diagnostics outside the model ranking.

The revised B1 leaderboard includes all 18 datasets. On Montgomery Salaries the Causilo and TabPFN baselines exceed 0.98 R², so small changes can produce large percentages. Compare the raw scores too. We removed the original minimum gap after examining the scores. The 12 comparisons therefore use an amended analysis. Holm adjustment controls multiplicity within this family and cannot undo the decision to change the rule after seeing results. The original evidence remains available for replay.

The current explorer accompanies the primary B1 mean with the median over datasets and a separate mean excluding the linear or logistic predictor. The sensitivity views retain the same datasets. Neither changes the official order. In the first edition the Intern 4B and linear regression combination on Video Games Sales has a very negative R². A finite negative score is a possible outcome on held-out data and remains in the primary mean.

### Checking the original evidence

A fresh clone can verify record schemas, component revisions and the published inventory with `--records-only`. With the original evidence available, omit the flag to reproduce Group A scores from the exports and Group B scores from saved outer-test predictions and labels joined by row ID. To rebuild one missing cell, run `python -m decisionlift cell --suite decisionlift-v1 --evaluation A2 --component strands --dataset BIN_TEXT_JIGSAW_TOXICITY`.

For a fresh inference check, `decisionlift verify --plan-reexecution --suite decisionlift-v1` records the seed and sampled row IDs. Without the matching evidence the command reports what is unavailable and exits with status 2. Repeat a selection with `--seed`. In the qualified runtime, use `--reexecute` to refit the original fold and compare predictions by row ID. The full test batch is predicted before selecting the sample. Place compact historical evidence under `results/<suite>/artifacts/evidence/sha256/<digest>`.

To prepare a portable copy from verified source stores, export both views and check them against the release index. The resulting tables omit raw text, outcomes and non-text predictors.

```bash
python -m decisionlift export responses --suite decisionlift-v1 --out results/decisionlift-v1/artifacts/responses
python -m decisionlift verify --suite decisionlift-v1 --responses results/decisionlift-v1/artifacts/responses
```

## Review and branch protection

The [results workflow](../.github/workflows/results.yml) checks schemas, source commits, evidence and metric ranges. It independently rebuilds each suite's summary tables. A [separate check](../.github/workflows/result-ownership.yml) runs the base branch's ownership code with read-only access. It reads the pull request creator's numeric GitHub ID and examines Git changes without executing the contributor's code. A contributor can add a new component. An existing or reserved component needs a grant in [the base branch registry](../.github/result-owners.json), keyed by component name with an array of numeric account IDs. Only the repository owner can grant access, delete records or edit attestations.

Before accepting independent submissions, enforce these rules on `main` through GitHub repository settings.

1. Limit writes and merges to the owner. Block branch deletion, force pushes and bypasses. Require review of externally submitted changes and dismiss stale reviews. Contributors use forks and provide references to reviewable evidence. They need no write permission on the project or either Hub repository.
2. Require `quality`, `installation (ubuntu-latest)`, `installation (windows-latest)`, `verify` and the `decisionlift/ownership` commit status from GitHub Actions. The trusted `pull_request_target` workflow evaluates base-branch code. A second job has only status-write permission, reads no repository files and posts the outcome to the candidate commit. Test this on a genuine fork PR before making the rules mandatory. Never give the contributor's runner private credentials.
3. Rehearse a new component, an existing component without a grant and a changed summary. Only the first should pass the ownership check. For restricted evidence, a maintainer independently reproduces the score and records the reviewed digest on the trusted base. Recheck the contributor change against that base.
4. Use the submitted records as input to a maintainer release PR. Regenerate the summaries using `decisionlift collect --suite decisionlift-v1`, verify the release and include both records and tables together. Close the original proposal after incorporating it. Publishing to the Hub is a separate, reviewed step.

A workflow file or a `CODEOWNERS` entry by itself does not activate repository protection.
