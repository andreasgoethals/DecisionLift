# Contributing a benchmark result

DecisionLift accepts one versioned result per suite, evaluation, component and dataset. You can measure a new component without repeating earlier models. Keep the release's original splits, task definitions and comparison arms when submitting to an existing suite.

## Register and preview

Define the component in a Python module using the contracts in [decisionlift.api](decisionlift/api.py). Export `MODEL` for a decision model, `EMBEDDER` for a frozen text encoder, `ENCODER` for a supervised encoder, `PREDICTOR` for a structured learner or `SYSTEM` for a native-text learner. A hosted provider supplies a `HOSTED_BACKEND` with its own client and guarded campaign. An empty argument list must run offline. Pin the model revision and identify the prepared inputs. Python callers can preview an evaluation with `decisionlift.api.plan`, rebuild summaries with `collect` and inspect the evidence with `verify`.

A frozen text encoder supplies `open_encoder(settings)`. The returned runtime implements `embed(texts)` and records its checkpoint identity. For a Transformer with mean or last-token pooling, the bundled encoder checks the declared width and token limit against the pinned checkpoint. A model with a different pooling procedure can implement its own runtime.

Use the `decisionlift.plugins` package entry-point group or pass a plug-in directory. The first command checks discovery and the second previews the missing cells.

```sh
decisionlift --include ./my_plugins list --json
decisionlift --include ./my_plugins run --component my_decider --suite decisionlift-v1 --evaluation B1 --plan -- --cohort registered
```

Use `decisionlift run B1 --plan` to preview all installed predictors. With `--suite decisionlift-v1`, the paper grid uses linear/logistic regression, CatBoost, Causilo 1.5, KumoTabular and TabPFN-3.5. B4 has three native-text references. Other predictors, including LimiX, remain available in the registered cohort. A new structured predictor supplies a builder, a reproducible revision and its class/column limits. It can participate in another suite independently of the paper. A model listed only for future implementation cannot produce a score. A dataset declares its task, source, revision, text fields and class meanings through `DatasetMeta`. Supply row counts and structured column names when requesting cluster sizing.

## Publish and verify

A custom evaluation exports an `EvaluationSpec` and declares a `Selection`. Set `release_version` to a positive integer when publishing an evaluation without a versioned YAML configuration. Its `cell(component=..., dataset=..., suite=..., root=...)` computes a `ScoreRecord` and publishes verifiable evidence beneath the supplied results root. For the built-in A and B experiments, run their qualified measurement jobs first. Their component-cell commands score existing measurements and identify missing measurements. Use the registered component kind and revision, the dataset revision and the evaluation version. Predictors and trained encoders identify their pinned recipe across folds. Each fitted fold also records its own checkpoint and feature artifacts. Include a measured quantity, its units and its source. For local measurements, include the Git revision and dirty state when available. Specify the sampling unit and method for confidence intervals.

Use `decisionlift.api.publish_evidence(path, root=results_root, suite=suite_name)` to install a portable, content-addressed copy of a measurement (`results/<suite>/artifacts/evidence/sha256/<digest>`) and obtain the mapping for `Provenance.artifact_checksums`. Its key is relative to the suite bundle. Distribute the suite's `artifacts/` with the records; [results/README.md](results/README.md) describes the bundle layout, the published dataset and `decisionlift fetch`. A native record names its 40-hex source commit with `dirty: false`; a rerun at a new commit replaces the stored record only with `--supersede`. For a prediction task, publish the label-free, row-keyed out-of-fold predictions for all prescribed folds. An evaluation supplies `test_folds(dataset)`, mapping each fold number to its held-out row IDs. The scorer joins the labels and checks every prediction against this independent split. Share raw or derived data only under the applicable source terms.

```sh
decisionlift verify --suite decisionlift-v1 --component my_decider
decisionlift collect --suite decisionlift-v1
decisionlift report --suite decisionlift-v1 --site output/site
```

The verifier checks evidence installed on the machine. The separate `--records-only` check can run on a public checkout with the compact records. Missing measurements stay visible as partial coverage and do not enter a complete-panel ranking. A verified paper utility requires separate review of the method's qualification, its scores and the reference scores. Each review applies to the exact record it names. The predictor matrix, rank agreement and per-dataset utility use the same reviewed evidence. A qualified method with complete coverage can show a provisional utility while its score awaits review. Partial submissions show dataset counts. New predictive records require a clean source commit and traceable outer-fold evidence. If the underlying data cannot be redistributed, have a maintainer verify the exact record against the original evidence. Otherwise the pull-request verifier can replay available evidence under `results/<suite>/artifacts/predictions/` with the original labels and folds installed. Re-execution plans record their sampling seed so another reviewer can reproduce the selected rows. A contributor's pull request may add or modify records only under its own component folders; it never deletes records, edits another component's records or touches the attestations (`decisionlift/results/ownership.py`, checked in CI). Protect the suite attestations and release workflow using required code-owner reviews on the default GitHub branch, as described in [results/README.md](results/README.md#review-and-branch-protection).

To extend an existing portable response release, run `decisionlift export responses --suite decisionlift-v1 --component my_decider --out PATH` against the installed feature stores. The export validates that model across all suite datasets and preserves the earlier participants' files.
