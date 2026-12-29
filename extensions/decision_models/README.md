# Candidate decision models

The 18 open-weight adapters are optional. The study considers 17 for expansion. Torchcast remains available to reproduce its audit. Four requests exceed its 16,384-token limit, and the wide-choice route needs earlier answers to plan later passes. The study excludes it rather than shortening the common inputs. The [hosted adapters](../hosted_models/README.md) use a separate credential and release check. They leave the registered benchmark, its feature cache and the cluster launch roster unchanged. Each public module exports one `MODEL` that implements the same open-weight interface. The shared layer checks the source, renders the publisher's input, enforces context limits and validates the response. `_pins.json` fixes the repository revisions and SHA-256 digests of the source and tokenizer files.

[Elephant 9B](https://huggingface.co/baselabs/elephant-1/tree/2e80345f1e41b2c1eaff8ae2538c0ac657210c44) shares the reviewed OneJev engine and serving patch with Mammoth. Its adapter checks the attention settings, uses the checkpoint's own tokenizer and keeps every input intact. Each request contains one study question with a 32,768-token limit. Record the pinned weight digest, license and notice alongside the local checkpoint.

From the project checkout, use an environment with DecisionLift installed.

```sh
decisionlift --include ./extensions/decision_models list --json
decisionlift --include ./extensions/decision_models check-model nemotron_decision_8b
python -m pytest -q tests/test_local_decision_candidates.py
```

Discovery and contract checks run without model downloads. The optional CPU test below executes pinned publisher code. Use an isolated environment with the publisher dependencies. Input checks for the original 13 adapters used Python 3.12, CPU PyTorch 2.16 and Transformers 5.27.1. The test reads binary questions, choices and ordered scores from both single text and structured inputs. It checks repeatability and sensitivity to a changed row. The CPU check also reverses two named fields in the study's structured input. `preserves_order` means the native token signature changed on this probe. `needs_presenter` means the publisher erased the change. Before the GPU pilot, verify an ordered-field presenter against that exact checkpoint and confirm that it leaves the original tokens intact. The pilot still tests the real inputs.

```sh
python -B -m extensions.decision_models._audit --stage --model nemotron_decision_8b
python -B -m extensions.decision_models._audit --model nemotron_decision_8b
```

Omit `--model` for the whole candidate list. Only `--stage` downloads publisher source and tokenizer assets. Use `--root DIR` to check previously staged files stored in `DIR/<adapter_name>/`. The test never requests model weights, paid inference or a GPU. Disable bytecode generation with `-B` or `PYTHONDONTWRITEBYTECODE=1` for all processes importing the pinned source. A tokenizer folder containing unlisted files fails verification, including cached bytecode and stray templates. Use a fresh process for each release that imports a publisher package by its original name.

## Four additional checkpoints

These Apache-2.0 adapters are outside the measured cohort. Reports never require their weights. The `verified_on` date in the pin file records the metadata review. Record the actual download date, checkpoint hashes and runtime versions in a separate staging receipt.

- [Rev Mini](https://huggingface.co/delip/Rev-gen1-mini) and [Rev Midi](https://huggingface.co/delip/Rev-gen1-midi) score one prompted sequence per option. Count every sequence, including repeated context. Their confidence field is the largest probability. The position limit is an architectural ceiling, not a measured serving budget.
- [Decision 1.0 Lux](https://huggingface.co/vllm-sr/Decision-1.0-Lux-9B) and [Decision 2.0 Vega](https://huggingface.co/vllm-sr/Decision-2.0-Vega-27B) are distinct predecessors of the study's d3-turbo. Lux uses the publisher's segmented Qwen input. Vega additionally requires the exact Qwen base in the offline Hub cache and disables shared-context approximations.

## What remains before a benchmark run

Input checks cannot establish output parity. Review each model's usage terms, stage the pinned weights, check their manifest and the exact runtime, and run the real fixture, replay, token-accounting and performance checks. Verify class order and score anchors against the publisher. Admit the model to a new study cohort only after these checks pass. Preserve the existing release and its comparison set.

- Bison 1 uses a compatibility implementation of the slot readout. Read the publisher's `baseten_modeling_overrides` from the pinned configuration. Full attention must be block-bidirectional and sliding attention causal. Pass the masks directly to a single uncached forward. A helper installed on the outer model can be skipped inside its language backbone. The local 32,768-token bound limits dense mask memory. Verify slot probabilities and the selected option against an independent full-input calculation and a causal-only control before admission.
- Clef 2 rounds class probabilities and scalar expectations to four decimals. Mapika rounds its class probabilities to four decimals and its scalar expectation to two. The shared decoder checks both rounding intervals against a single possible distribution. Never apply this tolerance to an unverified model.
- Vega verifies **all** files in `MODEL_MANIFEST.json`, including its README and five illustrations. Retain the complete pinned package in the weights directory. Keep the smaller, separately checked tokenizer directory free of unlisted assets.
- Match the publisher runtime to the adapter. Starlord expects the decoder interface in Transformers 5.3.0 and compatible FlashAttention kernels. The Rain profile requires vLLM 0.31.0. Karpo uses cuDNN frontend kernels for its global attention on Blackwell. Stage wheels on CPU for the **inference interpreter's** ABI. The node's system Python can differ.
- T-Decision requires the pinned New256 profile and a local SGLang server on port 30000. The adapter verifies its checkpoint path. On Mindwell, start a single server on `127.0.0.1` in the same Slurm step as the client. Pass the PID of that job's listening process as `DECISIONLIFT_SGLANG_PID`. A busy port, a missing or foreign listener, and a server exit must stop the run. Never connect to a server inherited from another job.
- [Open-Jev](https://github.com/Zefan-Cai/Open-Jev/blob/bd4118882f733574a3250a4b65fe4d884130c08b/jev/model.py) and Vega share a [pinned Qwen base](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0). Stage the entire snapshot on CPU before loading either adapter. Both verify its index, auxiliary files (including `crc32.txt`), tokenizer assets and 18 weight shards against [the same manifest](_base.json). Precompute those hashes with `decisionlift.features.extraction.checkpoint_hashes.hashes` on the same filesystem to avoid a cold read on the GPU node. MetaDecision Rain also requires its secondary assets. Rain uses the fast path consistently across rows. The benchmark profile raises the serving window from 6,656 to 32,768 tokens while preserving three readout positions. The planner and engine use the same limit. Reject compressed prompts and shorter retries after allocation failure. This profile is distinct from the publisher's default. Budget-dependent routing would define a different experiment.
- Check all licence restrictions before sharing artifacts. Starlord's published terms include non-commercial and no-derivatives conditions.
