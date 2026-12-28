# Study utilities

## Choose a reader

| Need | Entry point | Required evidence |
| --- | --- | --- |
| Compare models without running them | `python -m decisionlift report --site PATH` | [Published summaries](../results/decisionlift-v1/summaries/) |
| Check the released score records | `python -m decisionlift verify --suite decisionlift-v1 --records-only results` | [Record tree](../results/README.md) |
| Inspect which inputs exist on this machine | `decisionlift.api.feature_inventory(verify=True)` | Release index and installed feature files |
| Join an existing feature block to a table | `decisionlift.api.released_features` | Model revision, dataset identity and matching row IDs |
| Reproduce an experiment figure | `python -m decisionlift.reporting.run_notebooks --only B/B6 --workers 1` | [Verified study exports](../study/README.md) |
| Rebuild the text reports from saved runs | `python -m decisionlift.reporting.run_notebooks --summaries-only` | Per-notebook reports and figure manifests |

Use the [locked development launcher](README.md) for checkout commands. The public package exposes the evaluation interfaces. The study owns the model roster, experiment settings and views. A deployment supplies the runtime. No study command should rely on a workstation-specific drive letter or a scheduler installation to read scores locally.

## Keep the evidence portable

Keep the original order, typed columns, split identities and versioned request keys. Use the same feature block for every downstream fit that needs it. Match on the complete block identity, even when two revisions have identical row counts. A rerun that uses different splits, questions or model weights needs a separate identity.

The public JSON score records are the units reviewed in a contribution. The compact transport preserves their exact bytes in a Parquet column. Download the summary tables for a chart, the affected records for a score audit and individual decision feature blocks only for fits that use them. A raw provider response, prompt, internal prediction or private audit database does not belong in a public contribution.

Study reports use one checked archive per analysis and cohort. Historical receipts may point to earlier layouts. Preserve those identities, and never let a newly generated report overwrite the only surviving copy of a different experiment. Follow the [release checks](../results/README.md) before publishing.
