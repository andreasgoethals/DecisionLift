# Contributing a benchmark result

DecisionLift accepts one versioned result per suite, evaluation, component and dataset. You can measure a new component without repeating earlier models. Keep the release's original splits, task definitions and comparison arms when submitting to an existing suite.

## Register and preview

Define the component in a Python module using the contracts in [decisionlift.api](decisionlift/api.py). Export `MODEL` for a decision model, `EMBEDDER` for a frozen text encoder, `ENCODER` for a supervised encoder, `PREDICTOR` for a structured learner or `SYSTEM` for a native-text learner. A hosted provider supplies a `HOSTED_BACKEND` with its own client and guarded campaign. An empty argument list must run offline. Pin the model revision and identify the prepared inputs.

Use the `decisionlift.plugins` package entry-point group or pass a plug-in directory. The first command checks discovery and the second previews the missing cells.

```sh
decisionlift --include ./my_plugins list --json
decisionlift --include ./my_plugins run --component my_decider --suite decisionlift-v1 --evaluation B1 --plan
```

Default B plans include registered components. `decisionlift run B1 --suite my_suite --plan` restricts the plan to that suite’s datasets. The paper’s `open_weight` cohort preserves its signed datasets, decision models, encoders and predictors. B0 checks the same roster. A new component needs its own feature evidence before it can enter that cohort. A dataset declares its task, source, revision, text fields and class meanings through `DatasetMeta`. Supply row counts and structured column names when requesting cluster sizing.

## Publish and verify

A custom evaluation exports an `EvaluationSpec` and declares a `Selection`. Its `cell` returns a `ScoreRecord` for the requested component and dataset. Use the registered component kind and revision, the dataset revision and the evaluation version. Predictors and trained encoders identify their pinned recipe across folds. Each fitted fold also records its own checkpoint and feature artifacts. Include a measured quantity, its units and its source. For local measurements, include the Git revision and dirty state when available. Specify the sampling unit and method for confidence intervals.

Use `decisionlift.api.publish_evidence(path, root=results_root, suite=suite_name, name="evidence/measurement.json")` to install a portable copy of a measurement and obtain the mapping for `Provenance.artifact_checksums`. Distribute the suite's evidence directory with the records. For a prediction task, publish the label-free, row-keyed out-of-fold predictions for all prescribed folds. The scorer joins the labels and verifies the row assignments. Share raw or derived data only under the applicable source terms.

```sh
decisionlift verify --suite decisionlift-v1 --component my_decider
decisionlift collect --suite decisionlift-v1
decisionlift report --suite decisionlift-v1 --site output/site
```

The verifier checks evidence installed on the machine. The separate `--records-only` check can run on a public checkout with the compact records. Missing measurements stay visible as partial coverage and do not enter a complete-panel ranking. Independent verification requires a suite-maintainer attestation for the exact record digest. A contributor's own gate result is labelled self-reported.

To extend an existing portable response release, run `decisionlift export responses --suite decisionlift-v1 --component my_decider --out PATH` against the installed feature stores. The export validates that model across all suite datasets and preserves the earlier participants' files.
