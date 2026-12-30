# Contributing a benchmark result

DecisionLift accepts one versioned result per suite, evaluation, component and dataset. You can measure a new component without repeating earlier models. Keep the release's original splits, task definitions and comparison arms when submitting to an existing suite.

Use your own fork and storage. The maintainer alone writes to the canonical branch, Dataset and Space. A submission never needs a project write token.

## Start with a proposal

Choose [a decision model](https://github.com/andreasgoethals/DecisionLift/issues/new?template=decision_model.yml) or [a tabular predictor](https://github.com/andreasgoethals/DecisionLift/issues/new?template=predictor.yml). Describe what it adds, the exact version, supported tasks and how to verify it. Agree on coverage before spending compute. An issue is useful for coordination. You can also send a small adapter pull request directly.

## A contribution in five steps

1. Choose a suite and pin its snapshot. Inspect the roster and available measurements.
2. Register one stable component name and revision. Have the adapter and its tests merged first. Measure from a clean, reachable commit so that the results check can find the exact implementation.
3. Preview the missing cells. Complete the applicable qualification checks and run only the new measurements. Reuse matching feature blocks when evaluating a new predictor.
4. Verify the records locally. Submit the score records in a separate pull request with reproduction instructions and a reference to the reviewable evidence. Keep credentials, inputs, weights and private logs out of the request.
5. The maintainer checks ownership and evidence, records an independent review when applicable and rebuilds the [next snapshot](results/README.md#release-policy). Review and inclusion in a ranking are separate decisions.

## Register and preview

An installed `decisionlift` carries the framework without this paper's `config/` or `study/`. A plug-in project needs only the API and the packaged suite. Define the component in a Python module using the contracts in [decisionlift.api](decisionlift/api.py). Export `MODEL` for a decision model, `EMBEDDER` for a frozen text encoder, `ENCODER` for a supervised encoder, `PREDICTOR` for a structured learner or `SYSTEM` for a native-text learner. For a hosted model, attach a `HostedBackend` to `MODEL.backend`. The registry discovers it there. A standalone provider route can export `HOSTED_BACKEND` before a specific release is registered. An empty argument list must run offline. Pin the model revision and identify the prepared inputs. Python callers can preview an evaluation with `decisionlift.api.plan`, rebuild summaries with `collect` and inspect the evidence with `verify`.

For directory discovery, put the export in a public Python file as a top-level declaration, for example `MODEL = ExampleDecider()`. A named `from … import MODEL` also works. The scanner reads these declarations before importing a file. It skips conditional assignments, tuple unpacking and files or folders whose names start with `_` or `.`.

Import `EmbedderPlugin` from `decisionlift.models.embedders`. An external encoder supplies `open_encoder(settings)`. Include `batch_size`, `max_tokens`, `pooling`, `prefix`, `normalization` and `long_text` in its `settings`. Both sizes must be positive integers. The returned runtime implements `embed(texts)` and records its checkpoint identity. For a Transformer with mean or last-token pooling, the bundled encoder checks the declared width and token limit against the pinned checkpoint. A model with a different pooling procedure can implement its own runtime.

For a decision model, start with `decisionlift init-model my_decider --access open_weight` or `decisionlift init-model my_decider --access api`. Both routes create a single `my_plugins/my_decider.py` without overwriting existing files. Set the publisher ID and revision, implement the marked methods and test them. Use a distinct identifier for each route. An unfinished starter fails registration until its identifiers are supplied. Offline checks validate declarations and call signatures only.

Use the `decisionlift.plugins` package entry-point group or pass a plug-in directory. These commands discover the adapter, check its contract offline and preview the missing measurements.

```sh
decisionlift --include ./my_plugins list --json
decisionlift --include ./my_plugins check-model my_decider
decisionlift --include ./my_plugins run --component my_decider --suite decisionlift-v1 --evaluation B1 --plan -- --cohort registered
```

Cohorts come from the suite. `--cohort paper` (the default, recorded as `open_weight`) is the paper's 16 decision models, and `--cohort registered` selects every installed model by capability. Use `decisionlift run B1 --plan` to preview all installed predictors. With `--suite decisionlift-v1`, the paper grid uses linear/logistic regression, CatBoost, Causilo 1.5 and TabPFN-3.5. B4 compares three systems that read the raw text. Pairing each of them with decision features is an optional extension outside the study. Other predictors, including KumoTabular, LightGBM, TabICL and LimiX, remain available in the registered cohort. A new `PredictorPlugin` from `decisionlift.models.predictors` supplies a builder and any `max_classes` limit. It can participate in another suite independently of the paper. A model listed only for future implementation cannot produce a score. A dataset declares its task, source, revision, text fields and class meanings through `DatasetMeta`. Supply row counts and structured column names when requesting cluster sizing.

For a predictor outside the catalogue, set `runtime_settings` with a positive thread count, device and pinned packages. For example, `{"threads": 2, "device": "cpu", "packages": {"scikit-learn": "1.9.1"}}`. The fold runner records the plug-in revision. Set `release_revision` explicitly if the builder is dynamic or relies on code in other files. Update the revision whenever that implementation changes.

For a benchmark addition, tell the reviewers which existing edition your results extend. The [worked example](study/README.md#adding-models-to-the-study) shows how the study runs new fits once and updates comparisons that depend on the full model list. Contributors need no write access to the leaderboard or the shared Dataset.

## One contract for decision models

Export one `MODEL` instance under a unique name. The registry resolves the instance. Its access type selects the transport. Every model receives the same frozen request and must produce probabilities aligned with the documented answer order. Keep provider-specific payloads and decoding inside the adapter. The shared extractor validates the response, records provenance and reuses a saved answer for the same request and settings. Avoid adding model-name branches to evaluators, runners or notebooks.

Use `decisionlift check-model NAME` or `decisionlift.api.check_decision_model(MODEL)` before staging. This checks declarations, resources, revision and method signatures without downloading weights or contacting a service. Test the actual adapter on its declared hardware, including class order, token limits, replay and any batch path. A batch is an ordered collection of the same single-request contract. A failed component remains visible as unqualified. Adding it to an existing study requires an explicit roster change and the corresponding evidence.

For a model available through two routes, register a separate component for each route. For example, an API adapter can set `serves = "liquid"` to link to the local implementation. Only declare `serves_revision` when the service identifies the exact checkpoint commit. Discovery checks the link and rejects conflicting pins. The link documents a relationship. Each route keeps its own version, requests, costs, native checks and scores. Inspect both with `decisionlift.api.decision_routes("liquid")`. A hosted provider's advertised release cannot independently establish the bytes running on its servers.

## Adding an API decision model

An API decision model subclasses `HostedDecisionModel`. Put the client, the response decoder and the model in one file. Set `revision` to the immutable provider release when available. For a changing service, identify the [reviewed API contract](extensions/hosted_models/README.md) and record exactly what the service reports. A review date alone cannot identify model weights.

`HostedBackend.request_body` builds the exact JSON body offline. `decode_response` turns the provider's reply into the common envelope (`provider`, `model`, `version`, `settings_sha256`, `answers`, `usage`) under `api_mapping_version`. The [shared client](decisionlift/models/decision/hosted/client.py) requires `allow_network=True` before sending requests. It retries only the statuses you declare unbilled, stops on credit errors and redacts the key. The shared extractor adds the reservations, spending ledger, rate gate and resumable cache.

```python
"""Acme Decide: an API decision model in one file (my_plugins/acme_api.py)."""
import json

from decisionlift.api import CredentialSpec, HostedBackend, HostedDecisionModel, Pricing, RateLimits
from decisionlift.core.utils.serialization import digest
from decisionlift.features.questions.provider import QUESTION_ID, semantic_question
from decisionlift.models.decision.hosted.client import HostedClient

CREDENTIALS = CredentialSpec(provider="acme_api")  # Reads DECISIONLIFT_ACME_API_API_KEY.


def body(request):
    payload, settings = json.loads(request.payload_json), json.loads(request.settings_json)
    return {"model": settings["model"], "version": settings["version"], "state": payload["state"],
            "question": semantic_question(payload["question"])}


class AcmeClient(HostedClient):
    provider_label = "Acme"
    credentials = CREDENTIALS
    endpoint = "https://api.acme.example/v1/decide"
    retryable_statuses = frozenset({429})  # Only statuses the provider documents as unbilled.

    def __init__(self, settings, *, allow_network=False, http=None):
        super().__init__(allow_network=allow_network, http=http)
        self.authorize()


def decode(request, reply):
    settings = json.loads(request.settings_json)
    # This example service exposes the release in every reply.
    if reply.get("model") != settings["model"] or reply.get("version") != settings["version"]:
        raise ValueError("Unexpected provider release")
    return {"provider": "acme_api", "model": reply["model"], "version": reply["version"],
            "settings_sha256": digest(settings), "answers": {QUESTION_ID: reply["answer"]},
            "usage": reply["usage"]}


def campaign(argv):
    if argv:
        raise NotImplementedError("Connect the reviewed campaign runner before using this adapter")
    return 0  # Offline discovery only.


class AcmeDecide(HostedDecisionModel):
    name = "acme_api"
    model = "acme/decide-1"
    revision = "2026-12-01"
    provider = "Acme"
    backend = HostedBackend("acme_api", AcmeClient, campaign, decode_response=decode,
                            api_mapping_version="acme-decide-v1", request_body=body)
    credentials = CREDENTIALS
    pricing = Pricing(input_per_million_usd=0.1, output_per_million_usd=0.0)
    rate_limits = RateLimits(requests_per_second=5, max_request_bytes=100_000)
    serves = "liquid"  # The same open model, served through an API.


MODEL = AcmeDecide()
```

### Credentials and version checks

Run `decisionlift auth --init` on your workstation. It creates `~/.config/decisionlift/credentials.json` once, with help text and one empty `api_key` entry for each registered hosted model. Fill in the required provider only. Keep the file private and outside the checkout. Use `decisionlift auth jev` for an offline presence check. The explicit `decisionlift auth jev --check-account` performs one authenticated model-list request. It does not submit text or prove access to a particular inference version.

The resolver uses the first configured source in this order.

1. An explicit `api_key=` argument supplied in memory.
2. The provider variable, for example `TYPESAFE_API_KEY` for Jev.
3. `DECISIONLIFT_<PROVIDER>_API_KEY`.
4. The JSON file named by `DECISIONLIFT_SECRETS_FILE`, or the default user file off-cluster. The default template skips unused entries such as `{"acme_api": {"api_key": null}}`. In an explicitly selected file, omit unused providers. An entry with a null key there stops resolution so a run cannot silently use a different account.
5. The legacy `CredentialSpec.local_file`, off-cluster only.

An invalid value in a higher-priority source stops resolution. On a cluster, supply the variable or a protected path through the site's secret mechanism. Never copy a workstation file into a job bundle or put keys in a notebook, command argument, manifest or issue. Rotate any exposed key.

Give each provider route an immutable model version where available. Record the request digest, requested and returned version, UTC timestamp and original response. Preserve the observed result even when a replay differs. Before releasing scores, compare a fixed set of control requests at both ends of each authorised batch. Separate a changed version or a failed control check for review. Where a provider supplies no version evidence, label the run as an observation of that service on that date. A mutable alias cannot establish weight identity. [The offline transport test](tests/test_hosted_decision_plugin.py) demonstrates how to exercise a plug-in without a paid request.

## Adding an open-weight decision model

An open-weight decision model subclasses `OpenWeightDecisionModel` and runs pinned weights that you host. Declare the immutable checkpoint `revision` (a 40-hex Hugging Face commit), the executor `resources` and the checkpoint settings that runtimes need (`checkpoint_settings`) in the same file. Implement the exact offline token `counter`, the weight loader and `predict`, which returns the publisher's native answers and the token usage. The optional hooks are `native_input` (the digest of the exact native input that A2 records), `present_fields` (the native ordered-field interface for A2 field order), `preview` (an offline call shape) and `predict_many` (a verified batch when `resources.max_batch > 1`). Without a hook, A2 reports that the model has no such interface rather than guessing.

```python
"""Example Decider: an open-weight decision model in one file (my_plugins/example_decider.py)."""
from decisionlift.api import OpenWeightDecisionModel
from decisionlift.core.interfaces import Loaded, Resources


class ExampleDecider(OpenWeightDecisionModel):
    name = "example_decider"
    model = "example/decider-1b"
    revision = "0123456789abcdef0123456789abcdef01234567"  # Immutable checkpoint commit.
    provider = "Example Lab"
    resources = Resources(gpu="cuda", cpus=4, torch="2.14.0", max_batch=1)  # No verified batch adapter.
    required_tokenizer_files = ("tokenizer.json", "tokenizer_config.json")
    checkpoint_settings = {"model": "example/decider-1b",
                           "revision": "0123456789abcdef0123456789abcdef01234567",
                           "context_tokens": 8192, "license": "Apache-2.0"}

    def stage_tokenizer(self):
        from decisionlift.api import paths
        from example_decider.tokens import stage

        stage(self.model, self.revision, paths.tokenizer_dir(self.name))

    def counter(self):
        from example_decider.tokens import Counter  # Lazy: the runtime is imported only on use.

        return Counter(self.model, self.revision)

    def load(self, folder, counter, candidate, torch):
        from example_decider.runtime import Runtime

        return Loaded(Runtime.from_pretrained(folder, device="cuda"))

    def predict(self, client, payload, question):
        reply = client.model.decide(state=payload["state"], question=question)
        return {"answers": reply.answers, "usage": {"input_tokens": reply.input_tokens, "output_tokens": 0}}


MODEL = ExampleDecider()
```

Replace the placeholder imports with the publisher's runtime. The returned `TokenCounter` must be callable on a single payload, implement `count_many(payloads)`, expose a stable `identity["counter_id"]` and set `limit` to the checkpoint's `context_tokens`. Its counts must match the exact inputs the model sees.

Stage the tokenizer independently of the weights. The default `required_tokenizer_files` also includes `chat_template.jinja`. List the files your release actually uses. Supply `asset_urls()` for additional source files. The loader receives a verified directory with the audited assets. Keep `resources.max_batch=1` until `predict_many` has been checked against the single-request path.

The execution environment is separate from the model API. For a sealed image built by the included [VSC adapter](decisionlift/platform/README.md), declare a reviewed PyTorch release in `resources.torch`. Add the pinned dependencies to a project extra named after the adapter with underscores replaced by hyphens, for example `example-decider`. Make the plug-in discoverable in the controller and image. The builder checks the extra before installation. New models run the offline token counter and inference in that same image. Shared environments for the original token audits keep their historical versions.

For the built-in study only, [the frozen extraction configuration](config/general/2_feature_creation/extractors.yaml) records the release pins. Tests compare them with the declarations in the plug-ins. To run a new model with this study, add its name to `providers` in [self_hosted.yaml](config/general/0/self_hosted.yaml), run the native qualification and bind its signed review in `accepted_before_extraction_manifests`. Enable full extraction only for approved releases. Leave the per-provider batch override unset until the native batch test passes. An independent plug-in can use its own suite without changing the paper roster. See the [weight and feature storage contract](results/README.md#weights-and-working-stores).

## Publish and verify

A custom evaluation exports an `EvaluationSpec` and declares a `Selection`. Set `release_version` to a positive integer when publishing an evaluation without a versioned YAML configuration. Its `cell(component=..., dataset=..., suite=..., root=...)` computes a `ScoreRecord` and publishes verifiable evidence beneath the supplied results root. For the built-in A and B experiments, run their qualified measurement jobs first. Their component-cell commands score existing measurements and identify missing measurements. Use the registered component kind and revision, the dataset revision and the evaluation version. Predictors and trained encoders identify their pinned recipe across folds. Each fitted fold also records its own checkpoint and feature artifacts. Include a measured quantity, its units and its source. For local measurements, include the Git revision and dirty state when available. Specify the sampling unit and method for confidence intervals.

Use `decisionlift.api.publish_evidence(path, root=results_root, suite=suite_name)` to install a portable, content-addressed copy of a measurement (`results/<suite>/artifacts/evidence/sha256/<digest>`) and obtain the mapping for `Provenance.artifact_checksums`. Its key is relative to the suite bundle. Distribute the suite's `artifacts/` with the records; [results/README.md](results/README.md) describes the bundle layout, the published dataset and `decisionlift fetch`. A native record names its 40-hex source commit with `dirty: false`; a rerun at a new commit replaces the stored record only with `--supersede`. For a prediction task, publish the label-free, row-keyed out-of-fold predictions for all prescribed folds. An evaluation supplies `test_folds(dataset)`, mapping each fold number to its held-out row IDs. The scorer joins the labels and checks every prediction against this independent split. Share raw or derived data only under the applicable source terms.

Install `python -m pip install '.[evaluation]'` to recompute scores and rebuild tables. Use the same plug-ins for measurement and verification. Pass `--include` before each command or set `DECISIONLIFT_PLUGINS` to an absolute directory. The repository's unprivileged result checker loads [the study's decision adapters](extensions/decision_models/). Arrange discovery of any additional package in that check before submitting results.

```sh
decisionlift --include ./my_plugins verify --suite decisionlift-v1 --component my_decider
decisionlift --include ./my_plugins collect --suite decisionlift-v1
decisionlift --include ./my_plugins report --suite decisionlift-v1 --site output/site
```

Use `decisionlift verify --suite decisionlift-v1 --records-only` to check record structure without installing evidence. The full verifier needs the evidence on your machine. Predictive records need a clean source commit and traceable test folds. A maintainer can reproduce restricted evidence privately and attest to the exact record. Keep the originals available for that review.

## Submit the files

Fork the repository on GitHub and work on a branch of your fork. A private repository requires access and may restrict forks. If you already have write access, you can use a contributor branch in the repository. The example below assumes that `origin` is your fork, the adapter is already registered and the verified A1 records for `my_decider` are on disk.

```sh
git switch -c results-my-decider
git add -- results/decisionlift-v1/A1/my_decider/@scores.json
git diff --cached --name-only
git commit -m "Submit A1 records for my_decider"
git push -u origin results-my-decider
```

Stage each additional evaluation folder the same way. Inspect the staged paths before committing. Submit only the canonical score JSON files for your component. The [score writer](results/README.md#read-or-update-one-score) stores each new evaluation and component in one `@scores.json` file. Each cell remains independently verifiable. Use a fresh results root or keep an existing legacy component in its original layout. Keep generated summaries, inputs, features, weights and evidence outside the pull request.

Open a pull request from that branch to the benchmark’s `main` branch. In the description give the suite and Dataset snapshot, component revision, command, coverage, known failures and how the reviewer can reproduce the evidence. Ask the maintainer for a grant to your numeric GitHub account ID before changing records for an existing component. Submit a new adapter in a separate code review.

For a large evidence package, ask the maintainer which restricted archive to use. When sharing is allowed, upload to your own access-controlled Dataset and include the immutable commit, filenames, byte counts and SHA-256 hashes in the pull request. Arrange reviewer access separately. Keep restricted data with its original provider. If reviewers already have legitimate access, give the upstream IDs and exact reproduction commands. Do not send API keys, raw requests or local caches. A Hub upload on its own does not put a result on the board.

The maintainer checks the evidence and regenerates the canonical tables for the [next release](results/README.md#release-policy). Partial coverage remains visible. Ranking requires complete coverage and independent review of qualification, scores and reference scores. A complete qualifying submission can display an unranked provisional utility while awaiting review. See [review and branch protection](results/README.md#review-and-branch-protection).

Code changes follow the layout rules in [README.md](README.md#framework-and-study). Framework modules reach a cluster only through `decisionlift.core.platform` hooks. New platform behaviour adds a hook and implements it in `decisionlift/platform/local.py` and the platform module. Study code imports `decisionlift.api`. Extend the API, or justify a new entry in `STUDY_PUBLIC_MODULES`, instead of importing framework internals.

To extend an existing portable response release, run `decisionlift export responses --suite decisionlift-v1 --component my_decider --out PATH` against the installed feature stores. The export validates that model across all suite datasets and preserves the earlier participants' files.
