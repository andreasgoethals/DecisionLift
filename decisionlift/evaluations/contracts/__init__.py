"""Predictor contracts: a framework evaluation any registered predictor can run.

    checks     static interface, name, capability and dataset-metadata checks per registry kind
    fixtures   real fits of one predictor on bounded synthetic task fixtures: four tasks,
               non-text, decision and embedding feature cases, five outer folds, inner binary
               thresholds, class-limit boundaries and an interrupted-fold resume
    scores     the fixture folds as `decisionlift.score/1` records

    python -m decisionlift.evaluations.contracts --model <name> [--execute] [--scores DIR]

Contracts establish adapter and task compatibility, not full-dataset feasibility. A plug-in
predictor registered through `decisionlift.plugins` or `--include` runs the same contract.
Campaign-specific qualification (full-fold profiles, B200 widths, sizing, preflight) stays in
`decisionlift.evaluations.common.qualification`, driven by the study's B0 acceptance.
"""
