# Results bundles

The versioned suite separates small, reviewable results from the larger files needed to reuse or reproduce them. The repository holds the records, summaries and response index. A downloadable dataset is an optional distribution channel. The current suite has no published Hub repository configured.

| Content | Under `results/<suite>/` | When shared under `<suite>/` | Tracked |
| --- | --- | --- | --- |
| Score records | `<evaluation>/<component>/<dataset>.json` | `records/<evaluation>/<component>/<dataset>.json` | Yes |
| Tables and checksums | `summaries/` | `summaries/` | Yes |
| Portable block inventory | `response-index.json` | `response-index.json` | Yes |
| Responses, evidence and predictions | `artifacts/` | `artifacts/` | No |

Previous score records live under `superseded/`. Locks stay outside the release. The [framework notebook](../notebooks/general/5_framework_results.ipynb) reads the published tables on a CPU.

## Reuse a feature block

Select a component, dataset and view in the [index](decisionlift-v1/response-index.json). Copy its `folder` without renaming it under `artifacts/responses/`. That one directory and the trusted index are enough. No extraction service or model weights are needed.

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

## Prepare a release for Hugging Face

Build a preview in a new directory. This is an offline operation.

```bash
decisionlift stage-hub --suite decisionlift-v1 --out dist/review
```

Open `dist/review/space/index.html`. The Space includes the static page, downloadable tables, a card and checksums. The separate `dataset/` directory holds compact score records, summary tables and the feature index. By default neither directory includes the numerical feature files, fold predictions, private evidence or weights. A publisher can set `--dataset-id OWNER/NAME` to identify the Dataset in the Space card.

After reviewing every model and dataset licence, add `--responses` in a fresh output directory to include the verified response blocks. If any block lacks clearance, keep the compact release and share permitted blocks separately. A release must omit text, labels, credentials, private paths and runtime logs. Inspect the files and the review status of the proposed headline metric before publication. Publish the contents of `dataset/` to a Dataset repository and the contents of `space/` to a separate static Space. Record the Dataset commit. The preparation command never uploads anything.

## Fetching a published bundle

Install the optional Hub client using `python -m pip install ".[staging]"` from the checkout. Once a release exists, substitute its Dataset identifier and immutable commit. These commands illustrate two independent downloads.

```bash
decisionlift fetch --suite decisionlift-v1 --repo OWNER/NAME --revision COMMIT
decisionlift fetch --suite decisionlift-v1 --repo OWNER/NAME --revision COMMIT --features cloudflare BIN_TEXT_FAKE_JOB_POSTING joint
```

The first verifies the summary manifest and every record against `sources.json`. The second requests only the index and one feature block. Use [the reader](#reuse-a-feature-block) above. Keep different releases in separate roots with `decisionlift --root DIRECTORY fetch ...`. An existing index that differs prevents a partial install. The suite can supply a default repository through `hub.dataset`. A digest checks file integrity. To establish provenance, obtain the commit and index from a trusted publisher.

A complete evidence release is a separate choice. Prepare approved prediction cells under `results/<suite>/artifacts/predictions/` and use `decisionlift.results.fetch.stage` with `artifacts=True` after inspecting evidence for redistribution rights. The full installer uses `fetch --artifacts` and also checks the evidence digests, response inventory and every prediction fold. Missing or unreferenced folds block installation. Full metric verification requires matching local data. Verification and re-execution prefer installed predictions unless you pass `--artifacts DIR`.

## Review and branch protection

The [results workflow](../.github/workflows/results.yml) checks schemas, source commits, evidence and metric ranges. It independently rebuilds each suite's summary tables. A [separate check](../.github/workflows/result-ownership.yml) runs the base branch's ownership code with read-only access. It reads the pull request creator's numeric GitHub ID and examines Git changes without executing the contributor's code. A contributor can add a new component. An existing or reserved component needs a grant in [the base branch registry](../.github/result-owners.json), keyed by component name with an array of numeric account IDs. Only the repository owner can grant access, delete records or edit attestations.

Require pull requests, up-to-date checks, code-owner review and both workflows in GitHub branch protection. The owner should review the data rights, source and verification report before merging a contribution. Rebuild the public summaries and create a fresh, versioned Hub release after a merge. A merge alone does not publish to the Hub. Full evidence staging copies only the content addresses referenced by current records. Private logs and superseded files stay out. Verify the derived data rights separately before uploading.
