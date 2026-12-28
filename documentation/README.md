# Working with DecisionLift

Use [the introduction](../README.md) to compare decision models. [Reproducing the study](../guides/reproducing.md) covers the inputs and scientific checks. For an extension see [contributing](../CONTRIBUTING.md). The [release guide](../results/README.md) explains how to verify published measurements without loading a model.

## Recreate the local analysis environment

Use Git, uv and an installed CPython 3.12. Run commands from the checkout root. Check the planned locations first.

```sh
python -B -m src.utils.dev paths
python -B -m src.utils.dev sync --extra dev
python -B -m src.utils.dev tree --extra dev
python -B -m src.utils.dev run --extra dev -- python -m decisionlift verify --suite decisionlift-v1 --records-only results
python -B -m src.utils.dev check
```

The development environment runs the local source tree. Its [lock](../development/uv.lock) covers the offline CPU checks, token accounting and notebook tools. The [development manifest](../development/pyproject.toml) keeps those dependencies separate from the mutually incompatible checkpoint runtimes in the distribution. Scientific packages must match the [controller pins](../config/general/0/control_runtime.yaml). The evaluation package remains independently installable.

Select the external Python interpreter and its kernel in the editor. Each checkout owns one work directory. Set `PROJECT_WORK_DIR` to an absolute, private directory outside the checkout for a second clone. Its `.project-root` marker identifies its owner. Only uv's package cache is shared. On Windows the default interpreter is `~/Project Work/DecisionLift/.venv/Scripts/python.exe`. No project credentials are needed to run the offline tests.

## Run the notebooks

From the checkout in the development environment, one call runs the whole study and saves each executed notebook with its figures.

```python
from decisionlift.reporting.run_notebooks import run_all

runs = run_all()
if failed := [run.name for run in runs if not run.ok]:
    raise RuntimeError(f"Check the notebook logs for {failed}")
```

The runner starts longer analyses first using previous successful timings. Each notebook runs in a fresh kernel from its own directory. A successful run saves outputs inline. The runner stages the PDFs until the final cell succeeds. A failed cell leaves the last complete notebook, figures and captions intact. If only kernel timestamps changed, the runner updates its execution receipt and leaves the notebook file alone. Check `_failure.txt` and `stderr.log` in that notebook’s `logs/notebook/` directory. The same directory holds `_stdout.txt` after a successful run. The analysis processes share a temporary cache of verified fold summaries. The final synthesis reads the other notebooks’ figures and runs only after its prerequisites succeed. The runner writes `output/All_Results.md` and `output/CAPTIONS.md` once, in notebook ID order.

The default limit respects CPU affinity, scheduler allocation and available memory. It reserves 1 GiB and estimates 2 GiB per worker. Use `run_all(max_workers=2)` or the command-line option `--workers 2` for a lower cap on a shared machine. Use a single worker when required by the host. For separately scheduled runs, pass `--defer-summaries` to each `--only` invocation, finish with `general/4_synthesis` after the others succeed and run `--summaries-only` once. The synthesis checks the executed notebook, report, ordered manifest and PDF hashes for the producers in the figure plan. If the receipt is incomplete, missing or predates these checks, rerun the listed producer first.

## Transfer and recovery

For [hosted runs](../study/README.md#hosted-runs), keep the live ledgers, working files and timings outside sync. With all providers stopped, run `python -B -m src.utils.dev run --extra dev -- python -m study.hosted_workspace activate` once per checkout. Keep using the launcher. Each provider can then save one private, verified ZIP in `data/hosted-results/`. Store the returned digest separately. Do not start a fresh run from the old copy.

The development launcher sets `DECISIONLIFT_RELEASE_STAGING` outside the checkout. Local downloads, atomic writes, input packing, cache rebuilds, result transfers, portable feature imports and prediction exports use that directory for temporary files. For direct use, choose an absolute, unlinked directory on the destination filesystem. A failed replacement can leave a completed recovery copy there. Check the reported paths before cleaning it.

For a result transfer, budget for the original bundle, one uncompressed member, the final data and any database journals or recovery copies. The importer validates all members before the first merge. If a later merge fails, resolve the cause and resume from the same bundle. Keep the bundle and its checksum until the imported results have been checked.

A sealed prediction index needs its matching private evaluation store. Use `python -m decisionlift.evaluations.common.seal_predictions ROOT EMPTY_DESTINATION PHASE DATASET --expand` to restore an independent copy. Use `--private-only` only when the original staging receipt lists no export index. A missing index from a paired snapshot is a recovery error.

## Rebuild a report

The notebooks require the corresponding study inputs and verified exports. A source checkout alone supports the released score tables. To rerun a single notebook with its study artifacts available, use

```sh
python -B -m src.utils.dev run --extra dev -- python -m decisionlift.reporting.run_notebooks --only B/B6 --workers 1
```

The B6 procedure is in [the study guide](../study/README.md#reproducing-the-selection-analysis). A missing export means the estimate is unavailable. Neither a missing measurement nor a failed model call counts as zero. Keep the large evidence and individual predictions out of Git.

## Change dependencies deliberately

Update the matching requirements in both manifests when a selected package requirement changes. Update the development control group and the recorded checksum only after reviewing a controller change. Use `python -B -m src.utils.dev lock --python 3.12` to regenerate the lock. Inspect its diff, then run the checks above. Only the explicit lock command can change resolution. Keep model-specific installers, container receipts and historical source hashes with their study versions.

[Utility reference](UTILITIES.md)
