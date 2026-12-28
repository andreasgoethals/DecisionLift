# Reproduce the study

For an initial look, use the [summary tables](../results/decisionlift-v1/summaries/) or [build the results page](../README.md#install-or-explore). Neither requires the original tables, model weights, an API key or a cluster account. A fresh run of the study notebooks also needs the pinned source data and the local evidence described below.

To reproduce the question about information beyond text embeddings, call `decisionlift.reporting.benchmark.matched_text_gains` on the loaded summaries. It pairs each predictor and task with generic E5-small and with the same encoder fine-tuned inside the training fold. It first takes the median gain of the reference decision models, then averages over predictors. The paired figure uses raw units separately for classification and regression. No near-perfect baseline is excluded from that raw comparison. `within_task_links` uses the same fixed panel and ranks the decision models against each other on each dataset and predictor. Both tables are displayed in [the framework notebook](../notebooks/general/5_framework_results.ipynb).

## Load one table

Use Python 3.12 and install `python -m pip install ".[staging,evaluation]"` from the checkout. The following example downloads only the named MulTaBench table and metadata from the version used for verification.

```python
from decisionlift import api
from decisionlift.core.splits import shared_splits

table = api.multabench_dataset("BIN_TEXT_KICKSTARTER_FUNDING")
print(table.frame.shape, shared_splits(table)["split_id"])
```

For offline access, pass `data_dir=...` pointing to the parent of the original MulTaBench repository folders. Each folder needs `data.parquet` and `metadata.json` from the [pinned revision](../decisionlift/suites/redistribution/decisionlift-v1.json). The loader checks both files, restores the exact types and timestamp strings seen in the study, and verifies the ordered values and folds. The study's original inputs remain valid.

You can inspect the study splits offline without downloading any observations, labels or features.

```python
from decisionlift import api

folds = api.partition_index("BIN_TEXT_KICKSTARTER_FUNDING")
print(folds.head())  # test_fold indexed by csv:0, csv:1, ...
print(folds.attrs["decisionlift"]["ordered_values_sha256"])
print(folds.attrs["decisionlift"]["split_id"])
```

The packaged [partition index](../decisionlift/suites/partitions/decisionlift-v1.parquet) and `catalogue/partitions.parquet` on the Hub use the same bytes. Position `i` in `test_fold_by_row` gives the held-out fold for row `csv:i`. The table fingerprint covers values, column order, types and row order. Match this fingerprint before joining predictions or features. Equal row counts alone cannot detect a reordered table.

To prepare the processed tables from a study checkout with local inputs, run `decisionlift stage-inputs --out dist/inputs` in a fresh directory. Repeat `--dataset ID` to select specific tables. Each output folder is self-contained and follows MulTaBench's layout. The [release guide](../results/README.md#input-tables) describes the files.

## Reproduce the full study

Run these commands from the checkout root with Python 3.12 and uv installed. The [development launcher](../documentation/README.md) creates an external environment, checks the lock and matches the CPU controller's package versions. The library submodules are optional background reading. The environment is independent of them.

Use a separate environment for each model runtime. Native models can require incompatible Torch or Transformers versions. The checkout contains four pinned source dependencies in dependency groups (`strands`, `contexttab`, `kumo` and `limix`). In the appropriate runtime, use a recent pip with `python -m pip install --group strands`, substituting the group name as needed. The standalone package excludes Git dependencies and the VSC adapter.

```powershell
py -3.12 -B -m src.utils.dev sync --extra dev
py -3.12 -B -m src.utils.dev run --extra dev python -m pytest -q tests/test_environment_parity.py
```

Prepare the pinned data and questions, audit the inputs, and run the notebooks.

```powershell
py -3.12 -B -m src.utils.dev run --extra dev python -m decisionlift.datasets.support.prepare
py -3.12 -B -m src.utils.dev run --extra dev python -m decisionlift.features.questions.preparation
py -3.12 -B -m src.utils.dev run --extra dev python -m decisionlift.features.questions.question_audit
py -3.12 -B -m src.utils.dev run --extra dev python -m decisionlift.reporting.run_notebooks --workers 1
py -3.12 -B -m src.utils.dev run --extra dev python -m pytest -q
```

Check `$LASTEXITCODE` after each command and stop on failure. These commands never submit inference jobs.
Dataset preparation does require access to the original sources. Preparation reuses verified downloads.
`decisionlift.features.questions.preparation --rebuild` regenerates the question stores transactionally while
preserving paid responses and features. The [CPU runtime specification](../config/general/0/control_runtime.yaml) records the shared dependencies.

## Refresh all notebooks

With the study environment active, one function runs the notebooks against existing local results.

```python
from decisionlift.reporting.run_notebooks import run_all

runs = run_all()
failed = [run.name for run in runs if not run.ok]
if failed:
    raise RuntimeError(f"Check these notebooks before using the reports: {failed}")
```

The runner uses available CPU and memory, starts longer independent notebooks first and limits threads inside each kernel. Pass `max_workers=2` to cap concurrency. For a shared machine, use `run_all(max_workers=1)` or the `--workers 1` command in the setup sequence. Each notebook gets a fresh kernel. The cross-study synthesis waits for the other notebooks to succeed. Review `output/All_Results.md` and `output/CAPTIONS.md` after completion.

For separate one-notebook invocations, `--defer-summaries` saves rebuilding the combined files after every run. When all the runs succeed, use `python -m decisionlift.reporting.run_notebooks --summaries-only` once. This final step reads the existing reports and figure manifests without starting any kernels.

Each notebook saves PDF hashes in `_figures.json`. A rerun clears only files that still match its manifest. If an edited PDF or an older file without a recorded hash occupies a new figure's name, move that file to a safe location before retrying. Failed or skipped runs withhold their captions until a successful rerun.

## Check the runtime

`decisionlift check-platform local` verifies the adapter's call signatures without executing jobs. The [adapter guide](../decisionlift/platform/README.md) explains how to add a site. Choose the reference deployment only inside a checkout on the corresponding cluster. Saved data and results keep the same relative names when their physical roots change.

## Results and storage

Each notebook opens with its research question. Each group has a synthesis notebook. Read colours against the legend for each experiment. Paired gains, model identity and compute cost use different scales. The local notebook runner executes fresh kernels and ends each notebook with its full printed summary. Use `--only GROUP/NAME` to execute one notebook or `--summaries-only` to rebuild the aggregate from saved reports. Paper figures are under `output/figures/<group>/<name>/`. Captions are in `output/CAPTIONS.md` and collected summaries in `output/All_Results.md`.

| Artifact | Location relative to the appropriate storage root |
|---|---|
| Pinned raw data and permanent question stores | `data/raw/`, `data/decision_inputs/` |
| Response and feature stores, portable snapshots and frozen vectors | `data/jev_cache/`, `data/decision_features/`, `data/text_embeddings/` |
| Operational logs and receipts | `output/<group>/<folder>/{logs,manifests}/` |
| Retained scientific records and compact exports | `output/<group>/<folder>/results/` |
| Portable release for a suite | `results/<suite>/` |
| Model files and verified retrieval receipts | `checkpoints/` in the selected store |
| Local website and paper charts | `output/site/` and `output/figures/` |

VSC uses DATA for Git and compact records, GPFS PROJECT for persistent inputs, sealed runtimes and results, and native scratch for temporary working stores. Large joins and model runs execute on VSC. Local notebooks render verified results. [Transfer and validation tools](../deployments/adapters/vsc/transfer.py)

## Check the evidence

Read [the evidence notes](../README.md#available-evidence) before comparing experiments. The [study audit](../notebooks/general/3_study_audit.ipynb) can show a dated count of stored folds when a private progress snapshot is available. The [Group B notebooks](../notebooks/B/) require verified experiment exports. A panel stays empty until its inputs are available. Fold counts alone tell you neither the performance of a model nor how much compute time remains. Use [the release guide](../results/README.md) to distinguish locally computed results, public score records and the evidence required for independent verification.
