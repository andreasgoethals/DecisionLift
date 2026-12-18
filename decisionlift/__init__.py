"""DecisionLift evaluates decision model behaviour and the added value of answers in tables.

A question makes the representation target-aware without training on task labels.
Group A studies the resulting probability vectors. Group B adds them to predictors
with structured inputs, generic embeddings or fine-tuned embeddings on matched folds.

    core/         interfaces, registry/discovery, versions/provenance, shared utilities
    datasets/     one file per dataset (`DATASET`)
    models/       decision/, embedders/, encoders/, predictors/, native/ (one file per model)
    features/     questions, decision requests, per-dataset SQLite stores, extraction, PCA
    evaluations/  A/ (A1-A3), B/ (B1-B6), gates/ (0, A0, B0), common/ (shared protocol)
    results/      score-record schema
    reporting/    style, FigureSaver, generic figures, notebook runner
    platform/     local execution and contracts for external deployment adapters
    suites/       named, pinned suites (YAML)

`core` imports nothing else in the package; `tests/test_import_boundaries.py` enforces the
dependency rules. Nothing here imports `study` (the DecisionLift paper).
"""
