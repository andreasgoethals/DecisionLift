"""A2. Fresh, paired one-factor interventions on the frozen question bank."""

import argparse
import csv
import json
import sqlite3
from contextlib import ExitStack, closing
from copy import deepcopy
from pathlib import Path

import numpy as np

from decisionlift.core.provenance import run_identity, version_label
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, write_json
from decisionlift.evaluations.A import field_presentation, replay_batches, replay_evidence
from decisionlift.evaluations.common.research_questions import random_probe_requests
from decisionlift.features.questions.provider import response_features
from decisionlift.features.questions.requests import IntendedRequest
from decisionlift.features.stores.inputs import _read_set, iter_prepared_inputs

#: The reviewed A2 presentation studies executed by built-in intervention plug-ins
#: (`decisionlift.evaluations.A.interventions`); the replay study is their baseline.
BUILT_IN_STUDIES = ("wording", "option_order", "field_order")


def intervention(name):
    """A registered intervention plug-in (built-in or external)."""
    from decisionlift.core.registry import discover

    found = discover("interventions").get(name)
    if found is None and name in BUILT_IN_STUDIES:
        # The reviewed studies always run their built-in plug-in, even under a narrowed registry.
        import importlib

        found = importlib.import_module(f"decisionlift.evaluations.A.interventions.{name}").INTERVENTION
    if found is None:
        raise KeyError(name)
    return found


def replay_names(variants):
    """Unchanged executions, in numeric order, from the frozen sample."""
    return tuple(sorted({name for name in variants if name.startswith("repeat_")
                         and name[7:].isdigit() and int(name[7:]) > 0},
                        key=lambda name: int(name[7:])))


def extension_handlers(studies):
    """External interventions participate only when explicitly selected in the study protocol."""
    from decisionlift.core.registry import discover

    available = discover("interventions")
    selected = {}
    for name, cfg in studies.items():
        handler_id = cfg.get("handler")
        if handler_id is None:
            continue
        if handler_id not in available or cfg.get("transformation") != handler_id or cfg.get("reviewed_alternatives"):
            raise ValueError(f"{name}: select one installed presentation transformation")
        if name == "original" or name.startswith(("paraphrase_", "repeat_")):
            raise ValueError(f"Reserved A2 variant {name!r}")
        selected[name] = available[handler_id]
    return selected


def a2_studies() -> dict:
    """The A2 study registry (config/A/A2.yaml `studies`), in declared order."""
    studies = load_yaml("A2")["studies"]
    supported = {"replay": None, **{n: intervention(n).transformation for n in BUILT_IN_STUDIES}}
    extensions = extension_handlers(studies)
    for name, settings in studies.items():
        if name in extensions and name not in supported:
            continue
        if name in extensions or name not in supported or settings.get("transformation") != supported[name]:
            raise ValueError(f"A2 has no reviewed execution handler for {name!r} with {settings.get('transformation')!r}")
    if not set(supported) <= set(studies):
        raise ValueError("A2 requires its four reviewed presentation studies")
    return studies


def _variants(name, study):
    """Reviewed paraphrases are `paraphrase_<k>`; a transformation is its own variant."""
    if study.get("reviewed_alternatives"):
        return tuple(f"paraphrase_{k}" for k in range(1, study["reviewed_alternatives"] + 1))
    return (name,)


#: A2 factors (the variants of each factor in A2 stores and exports): every study that changes the presentation (reviewed alternatives or
#: a transformation); the replay study is the baseline, not a factor.
def presentation_factors(studies):
    return {name: _variants(name, study) for name, study in studies.items()
            if study.get("reviewed_alternatives") or study.get("transformation")}


def variant_factors():
    return {variant: factor for factor, variants in presentation_factors(a2_studies()).items()
            for variant in variants}


def __getattr__(name):
    if name == "A2_FACTORS":
        return presentation_factors(a2_studies())
    if name == "A2_VARIANT_FACTOR":
        return variant_factors()
    raise AttributeError(name)



def catalogue():
    with paths.config_file("A2_question_versions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    by = {r["dataset"]: r for r in rows}
    if len(by) != len(rows):
        raise ValueError("Duplicate reviewed question")
    return by


def sample(path, dataset, limit):
    cfg = load_yaml("A2")
    factors = presentation_factors(cfg["studies"])
    wording = catalogue()[dataset]
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        identity, recipe, _, entry = _read_set(db, None)
        question = entry["variants"][recipe["question_variant"]]["question"]
        if (
            question["text"] != wording["original"]
            or len(
                {wording[k] for k in ("original", *factors["wording"])}
            )
            != 1 + len(factors["wording"])
        ):
            raise ValueError("Reviewed sentences differ from the frozen bank or each other")
        handlers = extension_handlers(cfg["studies"])
        candidates = {name: [] for name in handlers}
        field_order, option_order = intervention("field_order"), intervention("option_order")
        all_ids, field = {}, []
        for n, key, text in db.execute(
            "SELECT input_no,payload_sha256,text_json FROM unique_inputs WHERE input_set_id=?",
            (identity,),
        ):
            all_ids[key] = n
            fields = json.loads(text)
            for name, handler in handlers.items():
                if handler.eligible(question, fields):
                    candidates[name].append(key)
            if field_order.eligible(question, fields):
                field.append(key)

    def draw(keys, stream):
        return (
            set(
                random_probe_requests(
                    keys, dataset_id=dataset, limit=limit, seed=cfg["seed"], study=stream
                )
            )
            if keys
            else set()
        )

    words, fields = draw(all_ids, "wording"), draw(field, "field_order")
    replay = draw(words | fields, "replay")
    trials = {}
    extra = {name: draw(keys, name) for name, keys in candidates.items()}
    for keys in extra.values():
        replay.update(keys)
    for key in sorted(set.union(words, fields, *extra.values())):
        variants = ["original"]
        if key in replay:
            variants += [f"repeat_{n + 1}" for n in range(cfg["studies"]["replay"]["additional_repeats_after_reference"])]
        if key in words:
            variants += list(factors["wording"])
            if option_order.eligible(question, None):
                variants += list(factors["option_order"])
        if key in fields:
            variants += list(factors["field_order"])
        variants.extend(name for name, chosen in extra.items() if key in chosen)
        trials[all_ids[key]] = {"key": key, "variants": variants}
    return identity, wording, trials


def intervene(original, variant, wording, *, studies=None):
    payload = deepcopy(original)
    q = payload["question"]
    if q["text"] != wording["original"]:
        raise ValueError("Reference sentence differs from its reviewed original")
    if variant.startswith(intervention("wording").variant_prefix):
        payload = intervention("wording").transform(payload, text=wording[variant])
    elif variant in BUILT_IN_STUDIES:
        payload = intervention(variant).transform(payload)
    elif variant != "original":
        studies = a2_studies() if studies is None else studies
        if variant in {f"repeat_{i+1}" for i in range(studies["replay"]["additional_repeats_after_reference"])}:
            return payload
        handler = extension_handlers(studies).get(variant)
        if handler is None:
            raise ValueError("Unknown intervention")
        payload = handler.transform(payload)
    return payload


def _counter_model(counter):
    """The decision model whose runtime produced `counter`, if it is registered."""
    from decisionlift.core import registry

    return registry.discover("decision").get(getattr(counter, "provider", None))


def arena_inputs(counter, payload):
    from decisionlift.models.decision.runtimes.presentation import arena_inputs as native

    return native(counter, payload, engine_render=getattr(_counter_model(counter), "engine_render", False))


def model_input(counter, payload, *, provider=None):
    """Digest of the exact native input; each decision model declares its own (`native_input`)."""
    from decisionlift.core import registry
    from decisionlift.core.interfaces import DecisionModel

    model = registry.decision_model(provider) if provider is not None else _counter_model(counter)
    if model is None:  # An unregistered runtime: the generic prepared-ids / render-parts digest.
        return DecisionModel.native_input(None, counter, payload)
    return model.native_input(counter, payload)


def trial_evidence(client, request, variant, response):
    """Use reviewed metering only for a saved hosted reply with incomplete native usage."""
    usage = response.get("usage")
    if (getattr(client, "hosted_replay", False) and (
            "decisionlift_usage_review" in response or not isinstance(usage, dict)
            or type(usage.get("input_tokens")) is not int)):
        return client.reviewed_trial(request, variant, response)
    return request, response


def readout(request, response, variant, *, studies=None):
    values = response_features(request, response)
    probabilities = ([1 - values["p_positive"], values["p_positive"]] if "p_positive" in values else
                     [v for k, v in sorted(values.items()) if k.startswith("p_")])
    studies = a2_studies() if studies is None else studies
    if studies.get(variant, {}).get("handler"):
        return extension_handlers(studies)[variant].align(probabilities)
    if variant in BUILT_IN_STUDIES:
        return intervention(variant).align(probabilities)
    return probabilities


def effect(reference, result, regression):
    p, q = map(np.asarray, (reference, result))
    diff = q - p
    both_unique = (p == p.max()).sum() == 1 and (q == q.max()).sum() == 1
    out = dict(
        tv=float(np.abs(diff).sum() / 2),
        signed=diff.tolist(),
        flip=bool(np.argmax(p) != np.argmax(q)) if both_unique else None,
    )
    if regression:
        levels = np.arange(-4, 5)
        out.update(
            mean_change=float(diff @ levels),
            variance_change=float(diff @ (levels**2) - (q @ levels) ** 2 + (p @ levels) ** 2),
        )
    return out


def write_trial_receipt(path, body):
    """Preserve the proof cited by downstream exports when a paid run resumes."""
    if body["design"].get("observability") == "outbound_request_body" and path.exists():
        saved = json.loads(path.read_bytes())
        # Starting a fresh process changes the run timestamp, not the experiment.
        def scientific(record):
            # SQLite sample numbers are integers in memory and JSON keys on disk.
            return json.loads(canonical_json({k: v for k, v in record.items() if k != "run"}))

        if (path.is_symlink() or not saved.get("run") or saved.get("completed") is not True
                or scientific(saved) != scientific(body)):
            raise ValueError("The completed hosted trial differs from its existing receipt")
        return path
    return write_json(path, body)


def prepare_hosted(records, db, client, trials, transform):
    """Warm a bounded group of independent API calls, then score in the frozen order.

    This hook is optional. Native providers retain the original batch composition.
    Rebuild the same intervention the sequential readout will see. Never purchase
    a field-order variant when the wire format canonicalises the two orders.
    """
    from itertools import islice

    iterator = iter(records)
    settings = canonical_json(client.settings)
    while batch := list(islice(iterator, 32)):
        calls = []
        for record in batch:
            n = record["input_no"]
            if record["payload_sha256"] != trials[n]["key"]:
                raise ValueError("Sample fingerprint changed")
            original = json.loads(canonical_json(record["payload"]))
            reference = client.input_signature(original)
            saved = {v: json.loads(raw) for v, raw in db.execute(
                "SELECT variant,data FROM results WHERE input_no=?", (n,))}
            for variant in trials[n]["variants"]:
                payload = transform(original, variant, n)
                signature = client.input_signature(payload)
                last = saved.get(variant)
                if variant == "field_order" and signature == reference:
                    if last is not None and (last["status"] != "canonicalized_by_runtime"
                                             or last["native"] != signature):
                        raise ValueError("Saved field order differs from the current API representation")
                    continue
                if variant != "original" and not replay_names([variant]) and signature == reference:
                    raise ValueError("The intervention did not change the outbound request")
                if last is not None and (last["status"] != "measured" or last["native"] != signature
                                         or not last.get("response_sha256")):
                    raise ValueError("Saved replay differs from the current API representation")
                request = IntendedRequest(json.dumps(payload, ensure_ascii=False), settings, "{}")
                calls.append((request, variant, last["response_sha256"] if last else None))
        client.prepare_trials(calls)
        yield from batch


def run(dataset, provider, *, pilot, acceptance, client=None, archive_audit=False):
    from decisionlift.core import registry
    from decisionlift.core.interfaces import HostedDecisionModel
    from decisionlift.features.catalog import SELF_HOSTED
    from decisionlift.features.extraction.self_hosted import SelfHostedClient

    # A hosted model is replayed only through a separately budgeted client that declares itself
    # (`hosted_replay = True`, with `settings`, `input_signature`, `start` and `evaluate_trial`);
    # the paper's Jev client is `study.hosted_robustness.HostedReplay`.
    hosted = (isinstance(registry.discover("decision").get(provider), HostedDecisionModel)
              and getattr(client, "hosted_replay", False) is True)
    if archive_audit and (not pilot or acceptance is not None or provider != "strands" or not paths.on_cluster()):
        raise ValueError("A full archive audit requires a native Strands diagnostic")
    if provider not in SELF_HOSTED and not hosted:
        raise ValueError("Use a separately budgeted hosted protocol for Jev")
    cfg = load_yaml("A2")
    factors = presentation_factors(cfg["studies"])
    limit = cfg["requests_per_dataset"]
    if pilot and not archive_audit:
        limit = min(3, limit)
    path = paths.dataset_question_path(dataset)
    identity, wording, trials = sample(path, dataset, limit)
    a0_review = False
    if not pilot and acceptance:
        from decisionlift.core.utils.structure import recorded_output_path

        acceptance = recorded_output_path(acceptance)
        a0_review = not hosted and json.loads(acceptance.read_text(encoding="utf-8")).get("stage") == "A0"
    if not pilot and not a0_review:
        from decisionlift.evaluations.common.qualification import benchmark_evidence

        benchmark_evidence(acceptance, {"phase": "B1", "dataset_id": dataset,
                                        "model": "linear", "feature_set": "non_text_plus_joint",
                                        "provider": provider})
    client = client or SelfHostedClient(provider, allow_model_runs=True)
    native_signature = (
        client.input_signature if hosted else lambda payload: model_input(client.counter, payload, provider=provider)
    )
    design = dict(
        observability="outbound_request_body" if hosted else "tokenizer_input",
        dataset=dataset,
        provider=provider,
        settings=digest(client.settings),
        source=identity,
        experiment_code=version_label("A2"),
        parity_tolerance=load_yaml("0/gpu_contracts")["batch_probability_tolerance"],
        wording=digest(wording),
        sample=digest(trials),
        pilot=pilot,
        config=digest(identity_view(cfg)),
    )
    if not hosted:
        # A hosted replay has no archive comparison and may resume a paid ledger.
        design["parity_rule"] = replay_evidence.PARITY_RULE
        if presenter := field_presentation.presenter_hash(provider):
            design["field_presenter_sha256"] = presenter
    if archive_audit:
        # Capture the registered paired measurements while investigating drift. The
        # primary exporter and the A0 review only consume their own stores and receipts.
        design["purpose"] = "strands_full_sample_archive_audit"
    if a0_review:
        from decisionlift.evaluations.common.qualification import decision_selector

        extraction_id = decision_selector(load_yaml("B1"), provider, dataset)["settings_sha256"]
        replay_evidence.approved_pilots(acceptance, provider, design, replay_evidence.qualifying_inputs(provider),
                                       extraction_id)
        design.update(extraction_settings=extraction_id, a0_review_sha256=file_sha256(acceptance))
    elif not pilot:
        from decisionlift.evaluations.common.qualification import decision_selector

        selector = decision_selector(load_yaml("B1"), provider, dataset)
        if selector["settings_sha256"] != design["settings"]:
            raise ValueError("Robustness settings differ from the frozen RQ2 extractor")
        passed = set()
        for dataset_id in cfg["qualifying_datasets"]:
            historical = (None if hosted else
                          decision_selector(load_yaml("B1"), provider, dataset_id)["settings_sha256"])
            with closing(
                sqlite3.connect(
                    paths.dataset_question_path(dataset_id).resolve().as_uri() + "?mode=ro",
                    uri=True,
                )
            ) as bank:
                frozen_id, _, _, _ = _read_set(bank, None)
            for file in paths.manifests_dir("A0").joinpath(
                "robustness", dataset_id, provider
            ).glob("*.json"):
                receipt = json.loads(file.read_text(encoding="utf-8"))
                tested = receipt.get("design", {})
                if (
                    tested.get("pilot") is True
                    and tested.get("dataset") == dataset_id
                    and receipt.get("completed") is True
                    and tested.get("source") == frozen_id
                    and tested.get("wording") == digest(catalogue()[dataset_id])
                    and tested.get("field_presenter_sha256") == design.get("field_presenter_sha256")
                    and (hosted or (tested.get("parity_rule") == design["parity_rule"]
                                    and tested.get("parity_tolerance") == design["parity_tolerance"]))
                    and all(
                        tested.get(k) == design[k]
                        for k in ("settings", "experiment_code", "config", "provider")
                    )
                    and (hosted or replay_evidence.native_pilot_matches(
                        receipt, historical, design["parity_tolerance"]))
                ):
                    passed.add(dataset_id)
        if passed != set(cfg["qualifying_datasets"]):
            raise ValueError(
                "Require matching real robustness pilots across the registered datasets"
            )
    if hosted:
        client.start(design)
    result_kind = "robustness_archive_audit" if archive_audit else "robustness"
    folder = paths.results_dir(result_kind, dataset, provider, phase="A0" if pilot else "A2")
    folder.mkdir(parents=True, exist_ok=True)
    store = folder / (digest(design) + ".sqlite3")
    with file_lock(store.with_suffix(".lock"), timeout=1), closing(sqlite3.connect(store)) as db, ExitStack() as stack:
        archive = None
        deviations = []
        if not hosted and (not pilot or archive_audit or provider in replay_batches.PROVIDERS
                           or (pilot and isinstance(client, SelfHostedClient) and paths.on_cluster())):
            archive = replay_evidence.Archive(stack, dataset, identity, client.settings)
        batches = (replay_batches.recover(archive, path, identity, dataset, trials, client.settings)
                   if provider in replay_batches.PROVIDERS else {})
        db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (input_no INTEGER, variant TEXT, status TEXT, detail TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS results (input_no INTEGER, variant TEXT, data TEXT, PRIMARY KEY(input_no,variant))"
        )
        db.commit()
        numbers = sorted(trials)
        counts = {}
        for start in range(0, len(numbers), 500):
            records = iter_prepared_inputs(
                path, input_set_id=identity, input_numbers=numbers[start : start + 500]
            )
            if hosted and callable(getattr(client, "prepare_trials", None)):
                def transform(original, variant, _n):
                    return intervene(original, variant, wording, studies=cfg["studies"])

                records = prepare_hosted(records, db, client, trials, transform)
            for record in records:
                n = record["input_no"]
                if record["payload_sha256"] != trials[n]["key"]:
                    raise ValueError("Sample fingerprint changed")
                original = json.loads(canonical_json(record["payload"]))
                reference_input = native_signature(original)
                reference = None
                batch = batches.get(n)
                if batch:
                    batch.bind(client)
                context_id = digest(batch.evidence) if batch else None
                for variant in trials[n]["variants"]:
                    found = db.execute(
                        "SELECT data FROM results WHERE input_no=? AND variant=?", (n, variant)
                    ).fetchone()
                    if found:
                        result = json.loads(found[0])
                        if result.get("batch_context_sha256") != context_id:
                            raise ValueError("Saved replay uses a different historical batch context")
                    else:
                        payload = intervene(original, variant, wording, studies=cfg["studies"])
                        presentation = None
                        if (variant == "field_order" and not hosted
                                and getattr(client.counter, "provider", None) in field_presentation.PROVIDERS):
                            if field_presentation.prepare(client, original).signature != reference_input:
                                raise ValueError("Ordered-state renderer changes the original native input")
                            presentation = field_presentation.prepare(client, payload)
                        native = presentation.signature if presentation else native_signature(payload)
                        if variant == "field_order" and native == reference_input:
                            result = dict(status="canonicalized_by_runtime", native=native)
                        else:
                            changed_input = variant == "option_order" or variant in factors["wording"] or bool(
                                cfg["studies"].get(variant, {}).get("handler"))
                            if changed_input and native == reference_input:
                                raise ValueError(
                                    "Intended intervention did not reach the tokenizer"
                                )
                            # Preserve insertion order for the field intervention. No production response cache.
                            request = IntendedRequest(
                                json.dumps(payload, ensure_ascii=False),
                                canonical_json(client.settings),
                                "{}",
                            )
                            try:
                                if batch:
                                    response = batch.evaluate(client, request, presentation)
                                elif presentation:
                                    response = presentation.evaluate(client)
                                elif hosted:
                                    response = client.evaluate_trial(request, variant)
                                else:
                                    response = client.evaluate(request)
                                request, receipt = trial_evidence(client, request, variant, response)
                                probs = readout(request, response, variant, studies=cfg["studies"])
                            except Exception as exc:
                                with db:
                                    db.execute(
                                        "INSERT INTO attempts VALUES(?,?,?,?)",
                                        (n, variant, "failed", type(exc).__name__),
                                    )
                                raise
                            result = dict(
                                status="measured",
                                native=native,
                                probabilities=probs,
                                response_sha256=digest(response),
                                reported_model=receipt.get("model"),
                                reported_version=receipt.get("version"),
                                input_tokens=(receipt["usage"].get("input_tokens")
                                              if isinstance(receipt.get("usage"), dict) else None),
                            )
                            if variant != "original":
                                result["effect"] = effect(
                                    reference,
                                    probs,
                                    payload["question"]["kind"] == "ordered_choice",
                                )
                        if batch:
                            result["batch_context_sha256"] = context_id
                        with db:
                            db.execute(
                                "INSERT INTO results VALUES(?,?,?)",
                                (n, variant, canonical_json(result)),
                            )
                            db.execute(
                                "INSERT INTO attempts VALUES(?,?,?,?)",
                                (n, variant, result["status"], None),
                            )
                    if variant == "original":
                        reference = result["probabilities"]
                        if archive is not None:
                            deviation = archive.compare(record, result)
                            deviations.append(deviation)
                            if not pilot and not replay_evidence.within_tolerance(
                                deviation, design["parity_tolerance"], design
                            ):
                                raise ValueError("Original replay exceeds the registered extraction parity tolerance")
                    label = (variant, result["status"])
                    counts[label] = counts.get(label, 0) + 1
        if sum(counts.values()) != sum(len(v["variants"]) for v in trials.values()):
            raise ValueError("Incomplete frozen sample")
        # Keep raw text out of analysis outputs. Native-equivalent interventions
        # have separate coverage and never enter effect averages as observed zeroes.
        measures, paired = {}, {}
        for number, var, raw in db.execute("SELECT input_no,variant,data FROM results"):
            e = json.loads(raw).get("effect")
            if e:
                measures.setdefault(var, []).append(e)
                paired.setdefault(number, {})[var] = e["tv"]
        summary = {}
        for var, items in measures.items():
            flips = [x["flip"] for x in items if x["flip"] is not None]
            summary[var] = dict(
                measured=len(items),
                mean_tv=float(np.mean([x["tv"] for x in items])),
                median_tv=float(np.median([x["tv"] for x in items])),
                unique_argmax_pairs=len(flips),
                flip_rate=float(np.mean(flips)) if flips else None,
                mean_absolute_shift=np.mean(np.abs([x["signed"] for x in items]), axis=0).tolist(),
                mean_signed=np.mean([x["signed"] for x in items], axis=0).tolist(),
            )
            for key in ("mean_change", "variance_change"):
                if key in items[0]:
                    summary[var][key] = float(np.mean([x[key] for x in items]))
        contrasts = {}
        repeats = replay_names(v for trial in trials.values() for v in trial["variants"])
        for variant in sorted(measures.keys() - set(repeats)):
            differences = [item[variant] - np.mean([item[r] for r in repeats])
                           for item in paired.values() if repeats and {variant, *repeats} <= item.keys()]
            contrasts[variant] = dict(matched_requests=len(differences),
                                      excess_tv=float(np.mean(differences)) if differences else None)
        receipt = store.with_suffix(".json")
        if pilot:
            receipt = paths.manifests_dir("A0") / result_kind / dataset / provider / receipt.name
        comparison = None
        if archive:
            comparison = dict(extraction_settings=archive.fingerprint, changed_settings=archive.changes,
                              checked=len(deviations), exact=sum(d == 0 for d in deviations),
                              max_abs_difference=max(deviations),
                              passed=len(deviations) == len(trials) and replay_evidence.within_tolerance(
                                  max(deviations), design["parity_tolerance"], design))
        if archive_audit:
            if comparison is None or comparison["checked"] != len(trials):
                raise ValueError("Every sampled original must be compared with the extraction archive")
            comparison["above_tolerance"] = sum(
                not replay_evidence.within_tolerance(d, design["parity_tolerance"], design) for d in deviations
            )
        return write_trial_receipt(
            receipt,
            dict(
                design=design,
                decision_settings=client.settings,
                extraction_comparison=comparison,
                batch_contexts={str(n): b.evidence for n, b in batches.items()},
                a0_review=str(acceptance) if a0_review else None,
                completed=True,
                sample=trials,
                counts=[dict(variant=v, status=s, count=n) for (v, s), n in counts.items()],
                effects=summary,
                replay_contrasts=contrasts,
                run=run_identity("A2"),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dataset")
    mode.add_argument("--pilot-suite", action="store_true")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--archive-audit", action="store_true",
                        help="Measure the full frozen Strands sample in the separate A0 diagnostics store")
    parser.add_argument("--acceptance", type=Path)
    args = parser.parse_args()
    if args.archive_audit and (not args.dataset or args.pilot_suite or args.acceptance):
        parser.error("--archive-audit requires a dataset and writes diagnostic evidence only")
    if args.pilot_suite:
        from decisionlift.features.extraction.self_hosted import SelfHostedClient

        client = SelfHostedClient(args.provider, allow_model_runs=True)
        for dataset in load_yaml("A2")["qualifying_datasets"]:
            print(
                run(dataset, args.provider, pilot=True, acceptance=None, client=client), flush=True
            )
    else:
        print(run(args.dataset, args.provider, pilot=args.pilot or args.archive_audit,
                  acceptance=args.acceptance, archive_audit=args.archive_audit))
