# Results bundles

Every suite has one bundle. In the repository it is `results/<suite>/`; the published copy
on Hugging Face is a dataset with the same three parts.

| Part | Repository | Published dataset | Tracked in Git |
| --- | --- | --- | --- |
| Records | `results/<suite>/<evaluation>/<component>/<dataset>.json` | `<suite>/records/<evaluation>/<component>/<dataset>.json` | yes |
| Summaries | `results/<suite>/summaries/` (CSV, Parquet, `sources.json`, `MANIFEST.json`) | `<suite>/summaries/` | yes |
| Artifacts | `results/<suite>/artifacts/` | `<suite>/artifacts/` | no (published separately) |

`results/<suite>/response-index.json` is the one checksum index of a portable response
bundle (`decisionlift export responses --suite`). Superseded records move to
`results/<suite>/superseded/`. Lock files live in the ignored `results/.locks/`, never inside a
bundle.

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
`python -m decisionlift.results.migrate --suite <suite>`. This command is idempotent and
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

## Fetching a published bundle

```bash
pip install huggingface_hub          # optional; only `fetch` uses it
decisionlift fetch --suite decisionlift-v1               # records and summaries
decisionlift fetch --suite decisionlift-v1 --artifacts   # plus evidence and artifacts
```

The suite YAML names the dataset (`hub: {dataset: <owner>/<name>}`; `--repo` overrides it).
Nothing is installed unless the summary manifest, every record checksum in `sources.json` and,
with `--artifacts`, every evidence file and every evidence key named by a record all check
out. `decisionlift.results.fetch.stage` arranges a local bundle in the published layout
for upload.

## Review and branch protection

`.github/workflows/results.yml` verifies every published suite with `--records-only`, which
checks the schema, metric ranges, a 40-hex commit and, for native records, `dirty: false`.
It also rebuilds and compares the summaries. On a contributor's pull request it checks path
ownership (`decisionlift/results/ownership.py`). A pull request may add or modify records only
under component folders it owns: folders new in the pull request, or folders whose existing
records were all added by authors of its commits. It may never delete a record, edit another
component's records or touch `decisionlift/suites/attestations/`.

Protect the default branch with **Require a pull request before merging**, **Require review
from Code Owners** and the results workflow as a required status check. `.github/CODEOWNERS`
assigns `results/`, `decisionlift/results/`, `decisionlift/evaluations/`,
`decisionlift/reporting/` and `decisionlift/suites/attestations/` to the suite maintainers.
