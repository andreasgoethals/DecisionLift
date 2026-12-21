# Candidate decision models

These 13 open-weight adapters are available for local evaluation. They leave the registered benchmark, its feature cache and the cluster launch roster unchanged. Each public module exports one `MODEL` that implements the same open-weight interface. The shared layer checks the source, renders the publisher's input, enforces context limits and validates the response. `_pins.json` fixes the repository revisions and SHA-256 digests of the source and tokenizer files.

From the project checkout, use an environment with DecisionLift installed.

```sh
decisionlift --include ./extensions/decision_models list --json
decisionlift --include ./extensions/decision_models check-model nemotron_decision_8b
python -m pytest -q tests/test_local_decision_candidates.py
```

Discovery and contract checks run without model downloads. The optional CPU test below executes pinned publisher code. Use an isolated environment with the publisher dependencies. The local input checks used Python 3.12, CPU PyTorch 2.16 and Transformers 5.27.1. The test reads binary questions, choices and ordered scores from both single text and structured inputs. It checks repeatability and sensitivity to a changed row.

```sh
python -m extensions.decision_models._audit --stage --model nemotron_decision_8b
python -m extensions.decision_models._audit --model nemotron_decision_8b
```

Omit `--model` for the whole candidate list. Only `--stage` downloads publisher source and tokenizer assets. Use `--root DIR` to check previously staged files stored in `DIR/<adapter_name>/`. The test never requests model weights, paid inference or a GPU.

## What remains before a benchmark run

Input checks cannot establish output parity. Review each model's usage terms, stage the pinned weights, check their manifest and the exact runtime, and run the real fixture, replay, token-accounting and performance checks. Verify class order and score anchors against the publisher. Admit the model to a new study cohort only after these checks pass. Preserve the existing release and its comparison set.

- Bison 1 uses a compatibility implementation of the slot readout. Verify predictions against an independent reference before admitting it.
- T-Decision requires the pinned New256 profile and a local SGLang server on port 30000. The adapter verifies its checkpoint path.
- Open-Jev and MetaDecision Rain require their pinned secondary assets. Rain uses the fast path consistently across rows. Budget-dependent routing would define a different experiment.
- Check all licence restrictions before sharing artifacts. Starlord's published terms include non-commercial and no-derivatives conditions.
