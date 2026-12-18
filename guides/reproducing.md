# Reproduce the study

For an initial look, use the [summary tables](../results/decisionlift-v1/summaries/) or [build the results page](../README.md#install-or-explore). Neither requires the original tables, model weights, an API key or a cluster account. A fresh run of the study notebooks also needs the pinned source data and the local evidence described below.

From the local repository root in Windows PowerShell, create a Python 3.12 environment. The editable install (distribution `decisionlift`) reads configuration from the checkout; run commands from the repository root. The library submodules are optional background material. They are unnecessary for installing the package or running the tests.

Use a separate environment for each model runtime. Native models can require incompatible Torch or Transformers versions. The checkout contains four pinned source dependencies in dependency groups (`strands`, `contexttab`, `kumo` and `limix`). In the appropriate runtime, use a recent pip with `python -m pip install --group strands`, substituting the group name as needed. The standalone package excludes Git dependencies and the VSC adapter.

```powershell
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

Check `$LASTEXITCODE` after each command and stop on failure. These commands never submit inference jobs.
Dataset preparation does require access to the original sources. Preparation reuses verified downloads.
`decisionlift.features.questions.preparation --rebuild` regenerates the question stores transactionally while
preserving paid responses and features. The [CPU runtime specification](../config/general/0/control_runtime.yaml) records the shared dependencies.

## Check the runtime

`decisionlift check-platform local` verifies the adapter's call signatures without executing jobs. The [adapter guide](../decisionlift/platform/README.md) explains how to add a site. Choose the reference deployment only inside a checkout on the corresponding cluster. Saved data and results keep the same relative names when their physical roots change.

## Results and storage

Each notebook opens with its research question. Each group has a synthesis notebook. Decision models keep one colour family per architecture throughout, with darker shades for larger models; `decisionlift/reporting/style.py` defines every colour. The local notebook runner executes fresh kernels and ends each notebook with its full printed summary. Use `--only GROUP/NAME` to execute one notebook or `--summaries-only` to rebuild the aggregate from saved reports. Paper figures are under `output/figures/<group>/<name>/`. Captions are in `output/figures/CAPTIONS.md` and collected summaries in `output/All_Results.md`.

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
