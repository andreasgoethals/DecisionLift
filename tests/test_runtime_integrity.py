"""Offline regression checks for reviewed runtimes, budgets and cache durability."""

import copy
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from decisionlift.core.metadata import LoadedDataset, extract_metadata
from decisionlift.core.utils import acceptance, files, paths
from decisionlift.core.utils.config import load_config, load_yaml
from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.features.extraction import hosted, token_audit
from decisionlift.features.extraction.extraction import (
    DatasetExtractor,
    ExtractionLimits,
    campaign_limits,
)
from decisionlift.features.extraction.self_hosted import prepared_token_cache
from decisionlift.features.questions.provider import score_consistency
from decisionlift.features.questions.question_bank import build_question_bank, save_question_bank
from decisionlift.features.questions.requests import IntendedRequest, build_requests
from decisionlift.features.stores import features, inputs
from decisionlift.features.stores.cache import ResponseCache
from decisionlift.models.decision.runtimes import liquid_hosted as liquid
from decisionlift.models.decision.runtimes import open as open_runtime
from decisionlift.models.decision.runtimes import registry


def _request(value, origin):
    return IntendedRequest(
        canonical_json({"text": value}), canonical_json({"model": "m", "version": "v1"}),
        canonical_json({"dataset_id": "fixture", "row": origin}),
    )


@pytest.fixture
def dataset(isolated_output):
    frame = pd.DataFrame({"t": ["café", "beta", "café", None], "y": [0, 1, 0, 1]})
    metadata = extract_metadata(frame, {"task_type": "cls", "target": "y"},
                                dataset_id="fixture", dataset_name="Fixture", text_columns=["t"])
    return LoadedDataset(frame, metadata, {}, {"data_identity": "fixture"}, [])


def test_missing_prepared_input_cannot_pass_as_missing_text_or_finished_selection(dataset):
    bank = build_question_bank([dataset.metadata], load_yaml("question_design"))
    save_question_bank(bank)
    path = inputs.prepare_dataset_inputs(dataset, bank, variant="accepted")["path"]
    assert [r["input_no"] for r in inputs.iter_prepared_inputs(path, after_input_no=0)] == [1]
    with pytest.raises(ValueError, match="outside"):
        list(inputs.iter_prepared_inputs(path, input_numbers=[2]))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM unique_inputs WHERE input_no=1")
    assert all(r["status"] == "missing_no_request" for r in inputs.prepared_row(path, 3))
    with pytest.raises(ValueError, match="missing input"):
        inputs.prepared_row(path, 1)
    for selection in (None, [1]):
        with pytest.raises(ValueError, match="incomplete"):
            list(inputs.iter_prepared_inputs(path, input_numbers=selection))


def test_repeated_row_feature_materialization_uses_one_version_lookup(dataset, tmp_path, monkeypatch):
    cfg = load_config("feature_creation")
    cfg["jev"]["representation"] = "per_column"
    cache = ResponseCache(tmp_path / "cache.sqlite3", "fixture")
    requests = [build_requests(dataset.features, dataset.metadata, i, cfg)[0] for i in (0, 1)]
    response = {"model": cfg["jev"]["model"], "answers": {"semantic": {"type": "noul", "noul": 0.3}}}
    cache.put_many([(r, response) for r in requests], kind="verified_response")
    lookup = Mock(wraps=features.version_label)
    monkeypatch.setattr(features, "version_label", lookup)
    block = features.materialize_cached_block(dataset, cfg, cache)
    lookup.assert_called_once_with("feature_creation")
    assert block.requests.request_key[:3].tolist() == [r.cache_key for r in (*requests, requests[0])]
    assert block.requests.status.iloc[-1] == "missing_text"


def test_batch_cache_traces_every_origin_and_rolls_back_conflicts(tmp_path):
    cache = ResponseCache(tmp_path / "responses.sqlite3", "fixture")
    first, same, other = _request("A", 0), _request("A", 1), _request("B", 2)
    kind = "verified_response"
    cache.put_many([(first, {"p": 0.1})], kind=kind)
    assert cache.get_many([same]) == {first.cache_key: {"p": 0.1}}
    with cache._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM origins").fetchone() == (1,)
    assert cache.get_many([first, same, other], record_origins=True) == {first.cache_key: {"p": 0.1}}
    with pytest.raises(ValueError, match="Refusing to replace"):
        cache.put_many([(other, {"p": 0.2}), (first, {"p": 0.9})], kind=kind)
    with cache._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM origins").fetchone() == (2,)
    assert cache.get_many([first, other]) == {first.cache_key: {"p": 0.1}}


@pytest.mark.parametrize("fail", [False, True])
def test_token_database_is_read_only_and_closed_after_run(tmp_path, fail):
    path = tmp_path / "tokens.sqlite3"
    path.touch()
    counter = object.__new__(registry.ExtendedCounter)
    counter._prepared = lru_cache(maxsize=1)(counter._prepared)
    try:
        with prepared_token_cache(counter, path):
            db = counter.cache_db
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                db.execute("CREATE TABLE forbidden (x)")
            if fail:
                raise RuntimeError("interrupted")
    except RuntimeError as error:
        assert fail and str(error) == "interrupted"
    assert counter.cache_db is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        db.execute("SELECT 1")


@pytest.mark.parametrize("values,score", [([0.60, 0.60], 0.60), ([0.60, 0.60], 0.59),
                                          ([0.40, 0.40], 0.40)])
def test_impossible_rounded_scores_fail_even_if_the_weighted_sum_matches(values, score):
    with pytest.raises(ValueError, match="cannot represent a distribution"):
        score_consistency(score, values, "jev")
    assert score_consistency(7.99, [0.0] * 8 + [1.0], "jev")["rounding_envelope_used"]


def test_failed_publisher_import_restores_module_and_leaves_no_bytecode(tmp_path, monkeypatch):
    name = "jevpfn_pinned_test_runtime"
    previous = object()
    monkeypatch.setitem(sys.modules, name, previous)
    monkeypatch.setattr(paths, "tokenizer_dir", lambda provider: tmp_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    source = tmp_path / "runtime.py"
    source.write_text("raise RuntimeError('interrupted')", encoding="utf-8")
    with pytest.raises(RuntimeError, match="interrupted"):
        open_runtime._module("test", tmp_path, source.name)
    assert sys.modules[name] is previous
    assert sys.dont_write_bytecode is False
    source.write_text("value = 7", encoding="utf-8")
    module = open_runtime._module("test", tmp_path, source.name)
    assert module.value == 7 and sys.modules[name] is module
    assert sys.dont_write_bytecode is False
    assert not (tmp_path / "__pycache__").exists()


def test_failed_package_import_discards_partly_loaded_children(tmp_path, monkeypatch):
    name = "jevpfn_nimble_schema"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delitem(sys.modules, name + ".parallel_schema", raising=False)
    (tmp_path / "parallel_schema.py").write_text("value = 1", encoding="utf-8")
    counter = object.__new__(registry.ExtendedCounter)
    counter.folder, counter.provider = tmp_path, "nimble"
    with pytest.raises(FileNotFoundError):
        counter._load_renderer()
    assert name not in sys.modules and name + ".parallel_schema" not in sys.modules


def test_atomic_text_discards_incomplete_output_and_preserves_original(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    files.atomic_text(path, "old")
    with pytest.raises(UnicodeEncodeError):
        files.atomic_text(path, "\ud800")
    assert not list(tmp_path.glob("*.pending"))

    def fail_replace(*args):
        raise OSError("disk failed")

    monkeypatch.setattr(files, "atomic_replace", fail_replace)
    with pytest.raises(OSError, match="disk failed"):
        files.atomic_text(path, "new")
    assert path.read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob("*.pending"))


def test_boolean_budget_and_price_are_not_numbers():
    with pytest.raises(ValueError, match="campaign limit"):
        campaign_limits({"live_extraction": {"campaign_spending_limit_usd": True,
                                             "dataset_budget_allocations_usd": {"fixture": 0.1}}})
    with pytest.raises(ValueError, match="verified price"):
        ExtractionLimits(1, True, 128, 1, 1000)


def test_liquid_retired_dataset_reservation_still_limits_the_next_run(tmp_path, monkeypatch):
    """A new dataset allocation cannot erase a previous possibly billed dispatch."""
    monkeypatch.setattr(paths, "jev_cache_path", lambda part="": tmp_path / "cache" / part)
    monkeypatch.setattr(liquid, "credentials_available", lambda: True)
    monkeypatch.setattr(acceptance, "reviewed_acceptance", lambda *args, **kwargs: None)
    candidate = copy.deepcopy(liquid.candidate())
    candidate.update(enabled=True, account_created=True, budget_authorised=True,
                     version=candidate["model"] + "@2026-11-01")
    review = candidate["live_extraction"]
    # One reservation costs ~0.00275 USD. This allocation permits only one across both datasets.
    review.update(enabled=True, pilot_authorization_manifest="fixture.json", max_pilot_requests=1,
                  dataset_budget_allocations_usd={"new": 0.004}, campaign_spending_limit_usd=0.004,
                  max_billed_input_tokens_per_attempt=65536, requests_per_second=1,
                  input_tokens_per_second=100000)
    review.update({flag: True for flag in liquid.READINESS_FLAGS})
    client = SimpleNamespace(release="2026-11-01", close=lambda: None,
                             evaluate=lambda _: pytest.fail("over-budget dispatch"))
    payload = {"state": {"text": {"t": "fixture"}}, "question": {"kind": "binary_probability", "text": "OK?"}}
    row = {"payload": payload, "payload_sha256": digest(payload), "input_no": 0, "input_set_id": "set"}
    request = inputs.prepared_request(row, settings=liquid.settings(candidate), provenance={"dataset_id": "old"})
    old = DatasetExtractor(ResponseCache(liquid.dataset_store("old"), "old"), client,
                           liquid.require_ready(candidate)["new"],
                           validate_context=liquid.LiquidContextEnvelope(candidate))
    assert old._reserve(request) == "claimed"
    monkeypatch.setattr(token_audit, "selected_inputs", lambda: [{"dataset_id": "new", "input_set_id": "set"}])
    monkeypatch.setattr(hosted, "pilot_input_numbers", lambda *args: [0])
    monkeypatch.setattr(inputs, "iter_prepared_inputs", lambda *args, **kwargs: iter([row]))
    result = liquid.run({"hosted_candidates": {liquid.PROVIDER: candidate}}, execute=True,
                        transport_factory=lambda *args, **kwargs: client)
    assert result["datasets"][0]["counts"] == {"budget_stop": 1}
    assert result["datasets"][0]["campaign_committed_usd"] > 0
    assert result["datasets"][0]["ledger_usd"] == 0
