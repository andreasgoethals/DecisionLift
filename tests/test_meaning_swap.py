import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift.core.registry import dataset as dataset_plugin
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, write_json
from decisionlift.evaluations.A import meaning_swap as ms
from decisionlift.features.questions.provider import semantic_question
from decisionlift.features.questions.templates import REGRESSION_LABELS


def _binary():
    text = ('For the dataset row described by the supplied text, does the evidence support '
            '"toxic comment" rather than "non-toxic comment" as the value of "comment toxicity"? '
            'All supplied text fields belong to that one row.')
    return {"state": {"text": {"comment": "hello"}, "task": {"classes": ["non-toxic comment", "toxic comment"]}},
            "question": {"kind": "binary_probability", "text": text, "positive_class": "toxic comment",
                         "other_class": "non-toxic comment"}}


def _regression():
    return {"state": {"text": {"title": "a book"}},
            "question": {"kind": "ordered_choice", "text": "lower or higher?",
                         "allowed_answers": [{"score": v, "meaning": REGRESSION_LABELS[v]} for v in range(-4, 5)]}}


def test_binary_swap_reverses_question_polarity_only():
    original = _binary()
    swapped = ms.swap(original)
    q = swapped["question"]
    assert q["positive_class"] == "non-toxic comment" and q["other_class"] == "toxic comment"
    assert 'support "non-toxic comment" rather than "toxic comment"' in q["text"]
    assert swapped["state"] == original["state"]
    assert original["question"]["positive_class"] == "toxic comment"  # input untouched
    assert ms.swap(swapped) == original  # an involution


@pytest.mark.parametrize("dataset,negative,positive", [
    ("BIN_TEXT_FAKE_JOB_POSTING", "legitimate job advertisement", "fraudulent job advertisement"),
    ("BIN_TEXT_JIGSAW_TOXICITY", "non-toxic comment", "toxic comment"),
    ("BIN_TEXT_KICKSTARTER_FUNDING", "funding goal not achieved", "funding goal achieved")])
def test_registered_binary_questions_follow_documented_names_and_retain_typed_codes(dataset, negative, positive):
    classes = dataset_plugin(dataset).meta.classes
    raw = _binary()
    raw["state"]["task"] = dict(class_labels=[c.value for c in classes],
                                documentary_definition={"class_definitions": {
                                    f"c{i:03d}": c.description for i, c in enumerate(classes)}})
    original = ms.robustness.catalogue()[dataset]["original"]
    raw["question"].update(text=original, other_class=classes[0].value, positive_class=classes[1].value)
    changed = ms.swap(raw)
    before = f'"{positive}" rather than "{negative}"'
    after = f'"{negative}" rather than "{positive}"'
    assert before in original
    assert semantic_question(changed["question"])["instructions"] == original.replace(before, after)
    assert canonical_json(changed["question"]["positive_class"]) == canonical_json(classes[0].value)
    assert canonical_json(changed["question"]["other_class"]) == canonical_json(classes[1].value)
    assert changed["state"] == raw["state"] and ms.swap(changed) == raw
    if dataset == "BIN_TEXT_JIGSAW_TOXICITY":
        raw["question"]["positive_class"] = 1  # True == 1 in Python, but these are different class identities.
        with pytest.raises(ValueError, match="codes and documentary"):
            ms.swap(raw)


def test_regression_swap_mirrors_meanings_and_keeps_scores():
    swapped = ms.swap(_regression())
    levels = swapped["question"]["allowed_answers"]
    assert [x["score"] for x in levels] == list(range(-4, 5))
    assert [x["meaning"] for x in levels] == [REGRESSION_LABELS[-v] for v in range(-4, 5)]
    criteria = semantic_question(swapped["question"])["criteria"]
    assert criteria[0] == REGRESSION_LABELS[4]  # the change reaches the model-facing semantics


def test_multiclass_and_ambiguous_binary_are_rejected():
    with pytest.raises(ValueError):
        ms.swap({"state": {}, "question": {"kind": "choice", "text": "x", "allowed_answers": ["a", "b"]}})
    bad = _binary()
    bad["question"]["text"] += ' Not "toxic comment".'
    with pytest.raises(ValueError):
        ms.swap(bad)


def test_effect_distinguishes_following_from_ignoring():
    reference = [0.2, 0.8]
    follows = ms.effect(reference, [0.8, 0.2], "binary_probability")
    ignores = ms.effect(reference, [0.2, 0.8], "binary_probability")
    assert follows["tv_realigned"] == pytest.approx(0) and follows["tv_unrealigned"] == pytest.approx(0.6)
    assert ignores["tv_realigned"] == pytest.approx(0.6) and ignores["tv_unrealigned"] == pytest.approx(0)
    assert ms.summarize([follows])["meaning_following"] == pytest.approx(1)
    assert ms.summarize([ignores])["meaning_following"] is None  # no unrealigned movement at all
    assert ms.summarize([follows, ignores])["meaning_following"] == pytest.approx(0)
    level = ms.effect([0] * 6 + [1, 0, 0], [0, 0, 1] + [0] * 6, "ordered_choice")
    assert level["tv_realigned"] == pytest.approx(0)
    assert level["expected_level_realigned"] == pytest.approx(2)
    moved = ms.effect([0, 1], [.8, .2], "binary_probability", .03)
    summary = ms.summarize([moved, follows])
    assert summary["replay_matched"] == 1
    assert summary["excess_over_a2_replay_tv"] == pytest.approx(.17)
    assert ms.summarize([level])["mean_absolute_expected_level_shift_realigned"] == 0


def test_pilot_is_a_deterministic_subset_of_selected_wording_requests():
    full = ms._wording_sample({str(n): {"key": digest(n), "variants": ["original", "paraphrase_1"]}
                               for n in range(500)} | {"999": {"key": "other", "variants": ["original", "field_order"]}})
    first = ms._pilot_sample("D", full, 3)
    assert len(first) == 3 and first.keys() <= full.keys() and 999 not in full
    assert ms._pilot_sample("D", dict(reversed(list(full.items()))), 3) == first


def test_within_run_admission_only_accepts_the_sealed_strands_purpose(tmp_path, monkeypatch):
    dataset, provider = "D", "strands"
    monkeypatch.setattr(ms.paths, "manifests_dir", lambda phase: tmp_path / phase / "manifests")
    monkeypatch.setattr(ms.paths, "results_dir", lambda *parts, phase: tmp_path / phase / "results" / "/".join(parts))
    settings = {"provider": provider, "model": "m", "version": "r"}
    sample = {1: {"key": digest("row"), "variants": ["original", "paraphrase_1"]}}
    purpose = "strands_full_sample_archive_audit"
    review = ms.paths.manifests_dir("A2") / "verified.json"

    def seal(selected_purpose):
        design = dict(dataset=dataset, provider=provider, settings=digest(settings), pilot=True,
                      purpose=selected_purpose, sample=digest(sample), observability="tokenizer_input")
        file = ms.paths.manifests_dir("A0") / "robustness_archive_audit" / dataset / provider / (digest(design) + ".json")
        write_json(file, dict(design=design, decision_settings=settings, completed=True, sample=sample))
        store = ms.paths.results_dir("robustness_archive_audit", dataset, provider, phase="A0") / file.with_suffix(".sqlite3").name
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_bytes(b"sealed native records")
        write_json(review, dict(status="all_measurements_verified", incomplete=[], valid={
            dataset: dict(receipt_sha256=file_sha256(file), sqlite_sha256=file_sha256(store))}))
        rows = pd.DataFrame([dict(dataset=dataset, provider=provider, settings_sha256=digest(settings),
                                  file=file.name, design_sha256=file.stem, json_sha256=file_sha256(file),
                                  release_evidence="verified_within_run")])
        monkeypatch.setattr(ms, "load_yaml", lambda key: {"within_run": dict(
            provider=provider, purpose=purpose, verification=review.name, verification_sha256=file_sha256(review))})
        return rows, store

    rows, store = seal(purpose)
    _, checked, evidence = ms._admitted_a2_run(rows, dataset, provider, digest(settings))
    assert checked == store and evidence["a2_release_evidence"] == "verified_within_run"
    store.write_bytes(b"modified")
    with pytest.raises(ValueError, match="native verifier"):
        ms._admitted_a2_run(rows, dataset, provider, digest(settings))
    rows, _ = seal("a different diagnostic")
    with pytest.raises(ValueError, match="expected full-sample"):
        ms._admitted_a2_run(rows, dataset, provider, digest(settings))


def test_completion_flag_cannot_qualify_an_unmeasured_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(ms.paths, "manifests_dir", lambda phase: tmp_path / phase)
    old = {"design": {"source": "frozen"}, "sample": {"1": {"key": "x", "variants": ["original", "paraphrase_1"]}}}
    monkeypatch.setattr(ms, "_admitted_a2_run", lambda *args: (old, None, {}))
    design = dict(settings="s", experiment_code="v", config="c", provider="m")
    cfg = {"qualifying_datasets": ["d"], "pilot_requests": 3}
    with pytest.raises(ValueError, match="matching native"):
        ms._qualifying_pilots(cfg, "m", design, None)
    pilot = dict(**design, pilot=True, dataset="d", source="frozen", study=ms.STUDY,
                 observability="tokenizer_input", sample=digest({}))
    write_json(tmp_path / "A0" / ms.RESULT_KIND / "d" / "m" / (digest(pilot) + ".json"),
               dict(completed=True, design=pilot, sample={}))
    with pytest.raises(ValueError, match="inconsistent A0"):
        ms._qualifying_pilots(cfg, "m", design, None)
    # A legacy pilot cannot qualify a current run, even with identical model settings.
    with pytest.raises(ValueError, match="matching native"):
        ms._qualifying_pilots(cfg, "m", dict(design, parity_rule=ms.replay_evidence.PARITY_RULE), None)


def test_pilot_cache_separates_parity_rules(tmp_path, monkeypatch):
    prior = {"sample": {"1": {"key": "x", "variants": ["original", "paraphrase_1"]}}}
    monkeypatch.setattr(ms, "_admitted_a2_run", lambda *args: (prior, None, {}))
    calls = []

    def qualify(cfg, provider, design, sources):
        calls.append(design.get("parity_rule"))
        return {}

    monkeypatch.setattr(ms, "_qualifying_pilots", qualify)
    pilots = {}
    design = dict(dataset="d", provider="m", settings="weights", config="c", experiment_code="v")
    rule = ms.replay_evidence.PARITY_RULE
    for run in (design, dict(design, parity_rule=rule), design, dict(design, parity_tolerance=0.1)):
        # The sample is deliberately empty so validation stops after pilot selection.
        body = {"design": run, "sample": {}, "extraction_comparison": {}}
        with pytest.raises(ValueError, match="qualification differs"):
            ms._validate_scientific(tmp_path / "r.json", body, None, "source", pilots, {})
    assert calls == [None, rule, None]


def test_interrupted_pair_replays_original_and_rejects_mixed_native_jobs(tmp_path, monkeypatch):
    original = _binary()
    payloads = {"original": original, ms.STUDY: ms.swap(original)}
    native = {v: digest([p]) for v, p in payloads.items()}
    settings = {"provider": "fixture", "model": "m", "version": "r"}
    calls = []

    def evaluate(request):
        payload = json.loads(request.payload_json)
        calls.append(payload == original)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return dict(model="m", version="r", usage={"input_tokens": 25}, probs=[.1, .9] if payload == original else [.9, .1])

    monkeypatch.setattr(ms.robustness, "readout", lambda _, r, __: r["probs"])
    client = SimpleNamespace(settings=settings, evaluate=evaluate)
    archive = SimpleNamespace(compare=lambda *a: 0.)
    execution = dict(cluster="mindwell", partition="gpu_b200", job_id="321")
    record = {"payload": original}
    path = tmp_path / "pairs.sqlite3"
    sample = {1: {"key": digest(original), "variants": list(payloads)}}
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE results (input_no INTEGER, variant TEXT, data TEXT, PRIMARY KEY(input_no,variant))")
        db.execute("CREATE TABLE attempts (input_no INTEGER, variant TEXT, status TEXT, detail TEXT)")
        args = (db, 1, payloads, native, client, None, None, archive, record, "binary_probability", .1, execution)
        with pytest.raises(RuntimeError, match="interrupted"):
            ms._measure_pair(*args)
        assert db.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 0
        assert calls == [True, False]
        assert ms._measure_pair(*args) == 0 and ms._measure_pair(*args) == 0
        assert calls == [True, False, True, False]
        controls = {1: (native["original"], .1)}
        measured = ms._verified_pairs(path, sample, settings, "binary_probability", {}, controls)
        assert ms.summarize(measured)["excess_over_a2_replay_tv"] == pytest.approx(-.1)
        with pytest.raises(ValueError, match="effect differs"):
            ms._verified_pairs(path, sample, settings, "binary_probability", {}, {1: (native["original"], 0.)})
        raw, = db.execute("SELECT data FROM results WHERE variant=?", (ms.STUDY,)).fetchone()
        modified = json.loads(raw)
        modified["execution"]["job_id"] = "322"
        with db:
            db.execute("UPDATE results SET data=? WHERE variant=?", (canonical_json(modified), ms.STUDY))
        with pytest.raises(ValueError, match="shared native execution"):
            ms._verified_pairs(path, sample, settings, "binary_probability", {}, controls)


def test_compact_export_checks_full_membership_and_retains_undefined_scores(tmp_path, monkeypatch):
    from decisionlift.evaluations.A.score_exports import _attach_meaning_receipts
    from decisionlift.evaluations.common import study_export
    from decisionlift.results.schema import Component, Cost, DatasetRef, Provenance, ScoreRecord

    monkeypatch.setattr(ms, "_scope", lambda cohort: (["m"], ["d", "f"]))
    target = tmp_path / "meaning_swap.zip"
    monkeypatch.setattr(ms, "export_path", lambda cohort: target)
    cells = pd.DataFrame([dict(dataset=d, provider="m", meaning_following=None, measured=3) for d in ("d", "f")])
    # One paired request store per cell: request 0 follows the reversed meaning, request 1
    # ignores it, request 2 is uninformative (a near-uniform original barely changes).
    pairs = [([.9, .1], [.2, .8]), ([.8, .2], [.8, .2]), ([.52, .48], [.48, .52])]
    stores = {}
    for d in ("d", "f"):
        design = {"dataset": d, "provider": "m"}
        store = tmp_path / d / "m" / f"{digest(design)}.sqlite3"
        store.parent.mkdir(parents=True)
        with sqlite3.connect(store) as db:
            db.execute("CREATE TABLE results (input_no INTEGER, variant TEXT, data TEXT)")
            for n, (original, swapped) in enumerate(pairs):
                db.execute("INSERT INTO results VALUES (?, 'original', ?)", (n, json.dumps({"probabilities": original})))
                db.execute("INSERT INTO results VALUES (?, 'meaning_swap', ?)", (n, json.dumps({"probabilities": swapped})))
        db.close()
        stores[d] = file_sha256(store)
    summary = {"meaning_following": None, "measured": 3}
    sources = pd.DataFrame([dict(dataset=d, provider="m", model_revision="model-r", dataset_revision="data-r",
                                 receipt_sha256=digest([d, "receipt"]), store_sha256=stores[d],
                                 receipt_json=canonical_json({
                                     "design": {"dataset": d, "provider": "m"}, "summary": summary,
                                     "native_jobs": ["100"], "run": {"versions": {"A2/meaning_swap": 2},
                                                                     "commit": "new-commit"}})) for d in ("d", "f")])

    def write(source):
        return study_export.write_export(target, {"cells": cells, "sources": source}, schema="decisionlift.meaning_swap.v2",
                                         identity=ms._export_identity(), origin="mindwell:101")

    write(sources)
    out, receipt = ms.read_export()
    assert receipt["status"] == "verified_export" and len(out["cells"]) == 2
    assert [(p, b["summary"]) for p, b in ms.completed_receipts(["m"], ["f"])] == [
        (target, summary)]
    record = ScoreRecord(evaluation="A2", evaluation_version=1, suite="test",
                         component=Component("decision", "m", "model-r"), dataset=DatasetRef("f", "data-r"),
                         configurations=(), cost=Cost(), provenance=Provenance("old", {}, "then", ["99"]))
    qualified, = _attach_meaning_receipts([record], {"m"}, {"f"})
    assert qualified.configurations[0].feature_set == "all_requests"
    # The unbounded ratio stays (renamed, still undefined); the bounded rate counts the two
    # informative requests: one follows (1), one stays with the original answer (0).
    metrics = qualified.configurations[0].metrics
    assert metrics["meaning_following_ratio"] is None and metrics["measured"] == 3
    assert metrics["meaning_following_rate"] == .5 and metrics["informative_requests"] == 2
    assert metrics["informative_rate"] == pytest.approx(2 / 3)
    assert qualified.configurations[0].ci["meaning_following_rate"]["unit"] == "informative_request"
    assert qualified.provenance.job_ids == ["99", "100", "101"]
    assert set(qualified.provenance.artifact_checksums.values()) == {
        receipt["sha256"], digest(["f", "receipt"]), stores["f"]}
    assert all(key.startswith("artifacts/evidence/sha256/") for key in qualified.provenance.artifact_checksums)
    assert qualified.provenance.versions["run:A2/meaning_swap"] == 2
    write(sources.iloc[:1])
    with pytest.raises(ValueError, match="Incomplete or duplicated"):
        ms.read_export()


def test_section_leaves_the_registered_a2_identity_unchanged():
    top = load_yaml("A2")
    assert "sections" not in top and "meaning_swap" not in top["studies"]
    section = load_yaml("A2/meaning_swap")
    assert set(section["qualifying_datasets"]) <= set(top["qualifying_datasets"])
    assert section["requests_per_dataset"] == top["requests_per_dataset"]
    assert digest(top) == digest(load_yaml("A2"))
    assert canonical_json(section)


def test_later_roster_does_not_read_original_meaning_evidence(monkeypatch, tmp_path):
    from decisionlift.evaluations.A import robustness_export

    monkeypatch.setattr(ms.paths, "results_dir", lambda *args, **kw: tmp_path)
    assert ms.export_path("paper") == ms.export_path("open_weight") == ms.export_path()
    assert ms.export_path("registered").parent != ms.export_path().parent
    calls = []

    def read(*, cohort):
        calls.append(cohort)
        return {"sources": []}, {"status": "verified_export", "sha256": "pinned"}

    monkeypatch.setattr(robustness_export, "read_export", read)
    assert ms._prior_export("registered") == ([], "pinned")
    assert calls == ["registered"]


def test_score_hooks_do_not_share_or_retain_other_exports(tmp_path):
    from decisionlift.evaluations.A import score_exports

    def converter(key, checks):
        score_exports._evidence(key * 64, tmp_path / key)
        checks.append({"equal": True})
        return []

    first, second = map(score_exports.checked_export, (converter, converter))
    first("a")
    second("b")
    first("c")
    assert first.evidence == {"c" * 64: tmp_path / "c"}
    assert second.evidence == {"b" * 64: tmp_path / "b"}


def test_meaning_swap_export_route_is_the_platform_allocation_hook(monkeypatch):
    """Site and partition checks belong to `core.platform.require_export_allocation`."""
    from decisionlift.evaluations.A import meaning_swap as swap
    from decisionlift.evaluations.common import study_export

    monkeypatch.setattr(study_export, "require_export_allocation", lambda study: None)
    monkeypatch.delenv("SLURM_JOB_PARTITION", raising=False)
    monkeypatch.setattr(swap, "_raw_receipts", lambda roster, datasets, *, cohort: iter(()))
    with pytest.raises(ValueError, match="Require every registered meaning-swap cell"):
        swap.build_export()
