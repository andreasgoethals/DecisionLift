# Hosted decision models

These optional adapters translate one text-only study request into the provider's native binary, categorical or ordered question. They retain the full answer distribution for the shared decoder. Installation, listing and previews require neither keys nor inference. A preview has no results and cannot enter a ranking. The [open-weight adapters](../decision_models/README.md) use the same questions.

## Inspect without sending

Run from the checkout with the development environment active.

```sh
python -m pytest -q tests/test_hosted_candidates.py
```

A module exports a route named `SPEC` and a preview-only backend. Call `SPEC.preview(request)` with a label-free `IntendedRequest` to see the JSON body. Registering the preview directory alone never installs a measured model. To contribute a release, first verify its identity with the provider. A local plug-in can then export `MODEL = SPEC.pin(release, checked_on)`, where `checked_on` is the ISO date of that check. The release must be distinct from the service alias. For a service that echoes a versioned identifier, set `reported_model` to the exact expected reply identity. Keep the provider's dated confirmation with the experiment. A matching alias alone cannot establish that the weights stayed fixed.

The new plug-in uses the standard `HostedDecisionModel` interface and joins the same guarded extraction path. The provider, canonical request, request mapping, release, endpoint and deployment identify a paid request. The check date and expected reply ID describe verification. They do not change the paid request identity. The runner requires the original review on resume. Reconcile any changes with the retained responses before authorising another run. A new release always needs a new revision. A response that echoes only a service name remains distinguishable from one that reports the exact version. Each route fixes its service host. A gateway and a direct provider always have separate credentials and request identities. Put credentials in the existing secret store or environment. Never include a key in a plug-in, request settings, notebook or report.

Open a client only after readiness checks. Call `client.authorize()` explicitly after those checks. Use `MODEL.body_limit(max_request_bytes)` with a documented limit to test the exact wire body, including a named deployment. For Sqwish, supply a persisted `dispatch_scope` to `open_client`. Keep it for recovery of the same dispatch and change it for every intentional replay. An idempotency key cannot settle an ambiguous charge. Stop and reconcile it with the provider.

Sage, Gemini and HeyGen keep the parsed original in `provider_response` alongside the billing fields. Contradictory counts leave the charge reserved and halt extraction. When the provider confirms the exact input count and price, a billing review can explicitly set `release_saved_answer: true` and `retry_if_response_missing: false`. This authorises a local recheck of the original answer, with the usage conflict recorded in the ledger. It neither resends the request nor waives the model, version or probability checks. A missing model ID prevents verification. The v1 fixtures cover every wire format. Version the mapping before changing a request body.

Luna uses [Decisions](https://developers.openai.com/api/docs/guides/decisions) with explicit caching and no breakpoints. DecisionLift already deduplicates identical inputs. The `v2-uncached` mapping avoids cache writes and their separate tariff. Check that the reply reports zero cached tokens and zero cache writes. Price Decisions at its input rate with no output fee. Record the dated service release and the observed model separately. An API release date alone says nothing about the exact weights behind an alias.

Keep strict validation when the provider promises that probabilities sum to one. For example, [Celeris](https://docs.celeris.ai/decisions) reports two decimal places and guarantees a unit sum for choice and score questions. Preserve the reported probabilities, including ties. Reject a total of 0.99 or 1.01. Record the documented precision with the experiment.

Only enable a rounding allowance when the release permits a discrepancy in the sum. Pass both `probability_decimals` and `precision_evidence` to `pin` and keep the original reply. These settings affect validation. Keep them fixed when resuming an existing campaign.

Google [excludes HTTP errors from billing](https://aistudio.google.com/docs/billing#am-i-charged-for-failed-requests) and counts requests against quota. A Google 429 stops dispatch, records the attempt and releases the reservation. Where Google includes a structured quota violation, the local log distinguishes token and request limits by minute or day. A bare 429 leaves the cause unknown. Check project quota before explicitly resuming. [Nace](https://console.nace.ai/docs/drex/reference/pricing) and [Celeris](https://docs.celeris.ai/errors) document unbilled 429 responses. The corresponding pilot ledgers also show no charge. [TypeSafe](https://help.typesafe.ai/articles/2769560962-what-is-the-difference-between-429-and-529) identifies 529 as an overload rejection. Our reconciled 529s consumed no tokens, consistent with the [billing terms](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost). The adapters back off only for verified rejections and honour `Retry-After`. An empty 529 or an overload notice with only a `detail` field does not prove that the request was free. Keep its full reservation. The [local queue](../../study/README.md) can skip an interrupted call and continue with other inputs under a reviewed limit. A billing conflict still stops the provider.

## Provider contracts

| Service and reference | Module | Service ID to verify | Environment key |
|---|---|---|---|
| [TypeSafe](https://docs.typesafe.ai/api) | `jev_116` | `jev-1.16.0` | `TYPESAFE_API_KEY` |
| [OpenAI](https://developers.openai.com/api/reference/resources/decisions/methods/create) | `luna` | `gpt-6-luna` | `OPENAI_API_KEY` |
| [Google](https://aistudio.google.com/docs/models/gemini-decision-1) | `gemini_decision_1` | `gemini-decision-1` | `GEMINI_API_KEY` |
| [Google](https://aistudio.google.com/docs/models/gemini-decision-2) | `gemini_decision_2` | `gemini-decision-2` | `GEMINI_API_KEY` |
| [OpenRouter, Google AI Studio](https://openrouter.ai/google/gemini-decision-1) | `gemini_decision_1_openrouter` | `google/gemini-decision-1` | `OPENROUTER_API_KEY` |
| [OpenRouter, Google AI Studio](https://openrouter.ai/google/gemini-decision-2) | `gemini_decision_2_openrouter` | `google/gemini-decision-2` | `OPENROUTER_API_KEY` |
| [Inception, retired](https://docs.inceptionlabs.ai/support/wind-down) | `mercury_decide` | `mercury-decide` | `INCEPTION_API_KEY` |
| [Celeris](https://docs.celeris.ai/decisions) | `celeris_11` | `celeris-1.1-decision` | `CELERIS_API_KEY` |
| [SubQ](https://docs.subq.ai/endpoints/decisions-api) | `subq_snap` | `subq-snap-1.3` | `SUBQ_API_KEY` |
| [Sqwish](https://docs.sqwish.ai/quickstart) | `kettei_fat` | `kettei-fat` | `SQWISH_API_KEY` |
| [Sqwish](https://docs.sqwish.ai/guides/models-and-fallback) | `kettei_chub` | `kettei-chub` | `SQWISH_API_KEY` |
| [Levanto](https://docs.levanto.ai/systemone) | `sage` | `levanto-sage-2.1` | `LEVANTO_API_KEY` |
| [Cadentic](https://decide.sh/docs) | `decide_11` | `decide-1.1` | `DECIDE_API_KEY` |
| [Upstage](https://console.upstage.ai/api/systemone) | `solar_decide` | `solar-decide` | `UPSTAGE_API_KEY` |
| [Liquid AI](https://docs.liquid.ai/lfm/models/decision-models) | `liquid_d13` | `d1.3` | `LIQUID_API_KEY` |
| [Liquid AI](https://docs.liquid.ai/api/reference/decision-models/make-decisions) | `liquid_d13_ultra` | `d1.3-ultra` | `LIQUID_API_KEY` |
| [Sciforium](https://www.sciforium.ai/models/solon-1-0) | `solon` | `Sciforium/Solon-1.0` | `SCIFORIUM_API_KEY` |
| [Alibaba](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/decision-model-api) | `bailian` | `decision-model` | `DASHSCOPE_API_KEY` |
| [Microsoft](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision) | `microsoft_11` | `microsoft-decision-1.1` | `AZURE_API_KEY` |
| [Nace](https://console.nace.ai/docs/drex/guides/reading-answers) | `drex_max_25` | `drex-max-v2.5` | `NACE_API_KEY` |
| [ScaleDown](https://docs.scaledown.ai/api-reference/decisions) | `scaledown_classify_1` | `classify-1` | `SCALEDOWN_API_KEY` |
| [Perplexity](https://docs.perplexity.ai/docs/decisions/decisions) | `pplx_decider_13` | `pplx-decider-v1.3` | `PERPLEXITY_API_KEY` |
| [OpenRouter, free Perplexity](https://openrouter.ai/perplexity/pplx-decider-v1.3:free) | `pplx_decider_13_free` | `perplexity/pplx-decider-v1.3:free` | `OPENROUTER_API_KEY` |
| [Morph](https://docs.morphllm.com/models/reflex) | `morph_reflex` | `reflex` | `MORPH_API_KEY` |
| [HeyGen](https://developers.heygen.com/docs/models/heygen-decision) | `heygen_decision_1` | `heygen-decision-1` | `HEYGEN_API_KEY` |

Liquid's two d1.3 routes share a workspace balance. Reserve a separate cap for each and verify their names and release dates against `GET /decisions/v1/models`. Keep their stores distinct from the earlier [d1.2-ultra adapter](../../decisionlift/models/decision/liquid_ultra.py). Check [the service terms](https://www.liquid.ai/terms-conditions) §§7 and 9 before using replies to train another predictor or publishing named results. Limit use to internal behaviour checks until permission covers those steps.

Inception [retired the Mercury API](https://docs.inceptionlabs.ai/support/wind-down) after 28 December 2026. Keep the direct adapter for offline inspection of the original request format. Do not send it a key. Another provider would need its own route and fresh release evidence.

Jev 1.16 stays separate from the benchmark's Jev 1.14 route.

Jev 1.16 returned two-decimal probabilities and a score of 5.53 for a distribution whose displayed mean was 5.54. The adapter records this observation. It uses the shared rounding check only when the values lie on that decimal grid and could come from a single underlying distribution. The original reply is retained. The downstream direction always comes from the probability vector.

- For Alibaba, supply the Frankfurt workspace label as `resource`. Microsoft requires a resource label and `deployment`. The latter selects the deployment while the reply identifies its underlying model.
- Sciforium expects `/deployments/serverless/Sciforium/Solon-1.0` and reports `Sciforium/Solon-1.0`. Keep the deployment path in the cache identity and confirm publication rights before releasing named scores.
- Google can return answers without an identifier. A strict pin rejects such a reply. For local checks only, use `request_only: true` on Google. The separate `hosted_unverified/` store records the requested name and leaves the reported identity empty. A newly returned identity stops collection. No replay, transfers or rankings use these observations.
- Nace must echo the requested release name. Request an object legend with `X-Nace-Legend`. Verify every scale label and retain reported output tokens even when only inputs are charged. Use `free_tier: true` only on a confirmed zero-rate account. The ledger still caps usage at the published positive reference price and labels USD totals as list-price equivalents. The account rate is recorded separately.
- ScaleDown reads only `state.text` for text. Serialize the entire row there so no field disappears. Direct Perplexity requests use the same serialization in `state`. Morph reports cached inputs separately. Check the original usage record for any discount before reporting actual charges.
- The [OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions-schema) uses the submitted order for ordinal probabilities. Missing probabilities or conflicting labels invalidate the feature. Our routes pin one upstream, disable fallback, request the provider data filter and reject charges to a linked provider key.
- The free Perplexity route requests zero data retention and requires a zero reported charge. Confirm the free route and set `free_tier: true` with the direct list price as reference.
- The two Gemini gateway candidates require separate funded plans. They select Google AI Studio and require the expected model, provider, usage counters and an input-only charge of $0.10 per million tokens. Direct Google responses never populate these stores. Check the [retention rules](https://openrouter.ai/docs/guides/privacy/provider-logging) and the grant before any dispatch. The data filter does not guarantee zero retention. For a shared grant, split the available balance between the two plans in advance. Qualify the route on synthetic questions first. An account with a zero balance or a free-model key cannot fund these calls.
- HeyGen requires an explicit model to avoid a different default. Validate its nested `data` response. Levanto can send model and usage at the top level or in `meta`. Conflicting fields fail validation. A credit rejection stops dispatch.
- Both Sqwish routes turn off [automatic model substitution](https://docs.sqwish.ai/guides/models-and-fallback). A response that reports a fallback is ineligible. Pin the releases separately. When both use the same OneHot balance, split the available credit across the two plans before dispatch. Each cap applies to one campaign.
- A model name can identify the responding service without identifying a frozen checkpoint. For Luna Decisions, keep the returned model, request time, mapping version and review date. The date describes the reviewed API contract. It cannot certify which weights served a request. Explicit cache mode without breakpoints keeps the input-only tariff auditable.
- The protocols differ. OpenAI returns a list with named answers. Sqwish reports a top probability and a separate expected ordinal level. Missing, ambiguous and mismatched answers must stay out of verified features. Providers without a verified price have no cost estimate.

## Before admitting a release

The fixtures test JSON translation, version checks, cache identity, credentials and malformed responses. They cannot establish production availability, token limits, billing, numerical agreement or benchmark results. Confirm evaluation rights, version evidence, context and pricing, enforce spending and rate limits, and check a separately authorised pilot against the provider reference. Run the normal qualification and [submission](../../CONTRIBUTING.md) checks before adding a participant. The [local campaign runner](../../documentation/HOSTED_RUNS.md) binds the reviewed plan to one release and provides the only study dispatch path for these adapters. Store credentials outside the checkout in `~/.config/decisionlift/credentials.json` or the documented environment variable. SubQ Snap uses `store: false`. Its versioned request mapping keeps earlier responses distinct.
