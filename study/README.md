# The study

This folder holds the paper's analysis built on the [`decisionlift`](../decisionlift/README.md) framework: the campaign audit, the declared Group A and B analyses, the synthesis, the paper figures and the notebook panels (`notebook_views/`). The study's settings are in [`config/`](../config), and its notebooks are in [`notebooks/`](../notebooks).

The study uses `decisionlift.api` and the public modules listed in `STUDY_PUBLIC_MODULES` of [`tests/test_import_boundaries.py`](../tests/test_import_boundaries.py). Nothing in `decisionlift` imports `study`, and the wheel does not contain it. The VSC campaign audit reads the job ledger through `decisionlift.platform.vsc.compute_ledger`. That is the one place where the study names its computing site.

`dataset_intervals.py` computes the per-dataset A1 and A3 bootstrap intervals locally (same draws and seed as the A2 meaning-swap intervals; rules in `decisionlift.evaluations.A.dataset_intervals`). It writes one resumable result per dataset and a combined `dataset_intervals.csv` under `output/A/<A1|A3>/results/dataset_intervals/<cohort key>/`, after checking every recomputed point estimate against the export.
