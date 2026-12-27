"""The offline pilot, crash recovery, paid ledger, and VSC feature handoff agree."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from decisionlift.core import registry
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.features.extraction.recovery import inspect, resolve
from decisionlift.features.extraction.spending import committed_for_admission, running_commitment
from decisionlift.features.questions.provider import QUESTION_ID
from decisionlift.features.questions.question_bank import build_question_bank, save_question_bank
from decisionlift.features.stores.inputs import prepare_dataset_inputs
from decisionlift.platform.vsc.gpu_contracts import synthetic_datasets
from deployments.adapters.vsc.hosted_features import pack, stage
from extensions.decision_models.metadecision_rain import _Session
from study.hosted_campaign import Campaign, read_plan


class Provider:
    def __init__(self):
        self.calls = []
        self.usage = dict(input_tokens=50, output_tokens=0)

    def request(self, method, url, headers, body):
        self.calls.append(body)
        return 200, {}, json.dumps({
            "model": "subq-snap-1.3", "usage": self.usage,
            "answers": {QUESTION_ID: {"type": "noul", "noul": 0.81}},
        }).encode()

    def close(self):
        pass


@pytest.fixture
def local(isolated_output, monkeypatch):
    dataset = next(synthetic_datasets())
    key = dataset.metadata.dataset_id
    monkeypatch.setattr(paths, "on_cluster", lambda: False)
    monkeypatch.setattr(paths, "jev_cache_path", lambda name="jev_cache": isolated_output / name)
    monkeypatch.setattr(paths, "require_project_output", lambda path: path)
    monkeypatch.setattr("decisionlift.features.stores.features.load_catalog", lambda: {"datasets": [{"id": key}]})
    monkeypatch.setattr(registry, "load_dataset", lambda *a, **k: dataset)
    monkeypatch.setenv("SUBQ_API_KEY", "fixture-key")
    bank = build_question_bank([dataset.metadata], load_yaml("question_design"))
    save_question_bank(bank)
    record = prepare_dataset_inputs(dataset, bank, variant="accepted")
    record["input_file_sha256"] = file_sha256(Path(record["path"]))
    return [record]


@contextmanager
def runner(panel, **overrides):
    cfg = dict(provider="subq_snap", pin=dict(release="1.3", checked_on="2026-01-01"),
               price_source="https://example.org/prices", price_checked_on="2026-01-01",
               credit_limit_usd=1, input_usd_per_million=1, output_usd_per_million=0,
               max_billed_input_tokens=100, max_request_bytes=40960, requests_per_second=1000,
               tokens_per_second=1_000_000, workers=2, provider_hard_stop=True,
               terms_and_inputs_reviewed=True, expires_on="2099-01-01")
    cfg.update(overrides)
    model, limits = read_plan(cfg)
    with registry.hosted_release(model):
        yield Campaign(cfg, model, limits, panel)


@pytest.mark.parametrize("body", [
    {"code": "INSUFFICIENT_QUOTA"},
    {"error": {"code": "insufficient_credits"}},
    {"error": {"type": "insufficient_balance", "code": "other"}},
])
def test_credit_stop_precedes_retry(local, body):
    from decisionlift.features.extraction.extraction import AccountCreditError, RejectedRetryable

    with runner(local) as c, closing(c.model.backend.open_client(
        c.settings, allow_network=True, http=Provider(), dispatch_scope=digest(c.settings)
    )) as client:
        client.retryable_statuses = frozenset({429})
        with pytest.raises(AccountCreditError) as err:
            client.raise_for_status(429, {}, json.dumps(body).encode())
        assert err.value.code in AccountCreditError.CODES
        with pytest.raises(RejectedRetryable):
            client.raise_for_status(429, {}, b'{"error":{"message":"insufficient_balance"}}')


def test_malformed_price_source(local):
    with pytest.raises(ValueError, match="price source"), runner(local, price_source=[]):
        pytest.fail("accepted invalid tariff")


def test_staged_inputs_cannot_spend_on_a_second_dataset(local):
    api = Provider()
    one = local[0]["dataset_id"]
    other = dict(local[0], dataset_id="second")
    with runner([*local, other], review_scope="dataset") as c:
        with pytest.raises(ValueError, match="exactly one"):
            c.execute("inspect")
        view = c.execute("inspect", dataset_id=one)
        second = c.execute("inspect", dataset_id="second")
        assert view["campaign_approval"] == second["campaign_approval"]
        assert view["approval"] != second["approval"]
        assert view["pilot_requests"] == 1
        kwargs = dict(approval=view["approval"], http=api)
        with pytest.raises(ValueError, match="approval"):
            c.execute("pilot", dataset_id="second", **kwargs)
        with pytest.raises(ValueError, match="exactly one"):
            c.execute("pilot", **kwargs)
        assert not api.calls
        proof = c.execute("pilot", dataset_id=one, **kwargs)["pilot_receipt"]
        assert len(api.calls) == 1
        with pytest.raises(ValueError, match="pilot"):
            c.execute("extract", dataset_id="second", approval=second["approval"], http=api, pilot_receipt=proof)
        for bad in (False, 0, "2", local[0]["unique_inputs"] + 1):
            with pytest.raises(ValueError, match="prefix"):
                c.execute("extract", dataset_id=one, first_n=bad, pilot_receipt=proof, **kwargs)
        for n in (2, 2, 3):
            usage = c.execute("extract", dataset_id=one, first_n=n, pilot_receipt=proof, **kwargs)
            assert usage["completed"] == len(api.calls) == n
            assert c.report()["datasets"]["second"]["attempts"] == 0
        with pytest.raises(ValueError, match="full panel"):
            c.execute("materialize", approval=view["campaign_approval"])


def test_pilot_reuse_accounting_and_transfer(local, tmp_path, monkeypatch):
    api = Provider()
    with runner(local) as c:
        summary = c.execute("inspect")
        approval = summary["approval"]
        assert not c.root.exists() and not api.calls
        with pytest.raises(ValueError, match="pilot"):
            c.execute("extract", approval=approval, http=api)
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        assert len(api.calls) == 1
        assert json.loads(api.calls[0])["store"] is False
        assert "-v2-no-store-" in c.model.api_mapping_version
        with pytest.raises(ValueError, match="pilot"):
            c.execute("extract", approval=approval, pilot_receipt="wrong", http=api)
        with pytest.raises(ValueError, match="full panel"):
            c.execute("materialize", approval=approval)
        for _ in range(2):
            usage = c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
            assert usage["completed"] == len(api.calls) == summary["distinct_inputs"]
            assert usage["input_tokens"] == len(api.calls) * 50
            assert usage["spent_usd"] == pytest.approx(usage["input_tokens"] / 1e6)
            assert usage["held_usd"] == usage["unresolved"] == usage["missing_output_counts"] == 0
        from decisionlift.features.extraction.recovery import ledger_path

        path = c.store(local[0])
        assert ledger_path(path.stem, [c.model.name, c.root.name, "stores"]) == path.resolve()
        with pytest.raises(ValueError):
            ledger_path(path.stem, [c.model.name, c.root.name, "../stores"])
        assert c.report()["observed_releases"] == [
            dict(model="subq-snap-1.3", version=None, replies=len(api.calls))
        ]
        assert c.execute("pilot", approval=approval, http=api)["pilot_receipt"] == receipt
        assert len(api.calls) == summary["distinct_inputs"]
        with closing(sqlite3.connect(c.store(local[0]))) as db:
            from decisionlift.features.stores.compact import check_tables

            assert "responses" in check_tables(db)
            assert running_commitment(db) == pytest.approx(committed_for_admission(db))
        c.execute("materialize", approval=approval)
        plan = json.loads((c.root / "transfer.json").read_bytes())
        bundle = tmp_path / "bundle.zip"
        sha = pack(plan, c.root / "stores", bundle)
        workspace = tmp_path / "worker"
        workspace.mkdir()
        dest = stage(plan, bundle, sha, workspace)
        assert b"fixture-key" not in bundle.read_bytes()
        with closing(sqlite3.connect(next(dest.glob("*.sqlite3")))) as db:
            assert db.execute("SELECT COUNT(*) FROM feature_artifacts").fetchone()[0] == 2
            assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
                ("feature_artifacts",), ("payload_hashes",)]

        from decisionlift.evaluations.common.campaign import _representation_storage
        from decisionlift.evaluations.common.decision_comparison import payload_hashes
        from decisionlift.evaluations.common.features import load_feature_selection
        from decisionlift.features.stores.portable_features import (
            feature_source,
            notebook_inventory,
            verified_payload_hashes,
        )

        monkeypatch.setenv("DECISIONLIFT_FEATURE_STORE", str(dest))
        key = local[0]["dataset_id"]
        with _representation_storage():
            source = feature_source(key, "subq_snap")
            assert source == dest / f"{key}.sqlite3"
            assert feature_source(key, "other") == paths.dataset_cache_path(key)
            inventory = notebook_inventory(key)
            assert len(inventory) == 2 and inventory.portable.all()
            for block in load_feature_selection(source, c.pin, artifact_pins=plan["datasets"][key]):
                expected = payload_hashes(c.store(local[0]), block)
                assert expected == verified_payload_hashes(source, expected)
    assert "subq_snap" not in registry.decision_models()


def test_unknown_usage_retains_reservation_and_stops(local):
    api = Provider()
    api.usage = {}
    with runner(local) as c:
        approval = c.preview()["approval"]
        with pytest.raises(RuntimeError, match="Stopped"):
            c.execute("pilot", approval=approval, http=api)
        with pytest.raises(ValueError, match="Reconcile"):
            c.execute("pilot", approval=approval, http=api)
        counts = c.report()["totals"]
        assert counts["unresolved"] == len(api.calls) == 1
        assert counts["held_usd"] == pytest.approx(100 / 1e6)
        assert counts["missing_output_counts"] == 1


@pytest.mark.parametrize("tokens", [50, None])
def test_reviewed_charge_retains_attempts_and_recovers_without_rebilling(local, tmp_path, tokens):
    api = Provider()
    api.usage = {}
    with runner(local) as c:
        approval = c.preview()["approval"]
        with pytest.raises(RuntimeError, match="Stopped"):
            c.execute("pilot", approval=approval, http=api)
        ledger = c.store(local[0])
        job, = inspect(ledger)
        evidence = write_json(tmp_path / "receipt.json", {"billed": True})
        review = write_json(tmp_path / "review.json", {
            "stage": "jev_request_recovery", "accepted": True, "reviewed_by": "test reviewer",
            "evidence": [{"path": str(evidence), "sha256": file_sha256(evidence)}],
            "request_key": job["request_key"], "expected_job_sha256": job["expected_job_sha256"],
            "dataset_id": local[0]["dataset_id"], "action": "reconcile_billing",
            "charged_usd": 50e-6, "input_tokens": tokens, "retry_if_response_missing": False,
        })
        resolve(ledger, review, apply=True, writers_stopped=True)
        totals = c.report()["totals"]
        assert totals["attempts"] == 1 and totals["unresolved"] == 0
        assert totals["input_tokens"] == (tokens or 0)
        assert totals["unmetered_usd"] == (0 if tokens else 50e-6)
        assert totals["spent_usd"] == 50e-6
        assert c.execute("pilot", approval=approval, http=api)["totals"]["completed"] == 1
        assert len(api.calls) == 1


def test_crash_after_cache_write_finishes_without_resending(local, monkeypatch):
    from decisionlift.features.extraction.extraction import DatasetExtractor

    api = Provider()
    with runner(local) as c:
        approval = c.preview()["approval"]
        update = DatasetExtractor._update

        def interrupted(self, request, status, **changes):
            if status == "completed":
                raise OSError("interrupted")
            return update(self, request, status, **changes)

        with monkeypatch.context() as patch:
            patch.setattr(DatasetExtractor, "_update", interrupted)
            with pytest.raises(OSError, match="interrupted"):
                c.execute("pilot", approval=approval, http=api)
        totals = c.execute("pilot", approval=approval, http=api)["totals"]
        assert totals["completed"] == totals["attempts"] == len(api.calls) == 1


@pytest.mark.parametrize("body", [b"null", b"[]", b'{"value":NaN}'])
def test_non_object_and_nonfinite_replies_remain_on_hold(local, body):
    api = Provider()
    api.request = Mock(return_value=(200, {}, body))
    with runner(local) as c:
        with pytest.raises(RuntimeError, match="Stopped"):
            c.execute("pilot", approval=c.preview()["approval"], http=api)
        totals = c.report()["totals"]
        assert totals["unresolved"] == totals["attempts"] == api.request.call_count == 1
        assert totals["held_usd"] > 0


def test_only_confirmed_non_expiring_grant_bypasses_date_check(local):
    api = Provider()
    for missing in (None, False, "", "unknown"):
        with pytest.raises(ValueError), runner(local, expires_on=missing):
            pass
    with runner(local, expires_on="2000-01-01") as c:
        with pytest.raises(ValueError, match="expiry"):
            c.execute("pilot", approval=c.preview()["approval"], http=api)
        with pytest.raises(ValueError, match="window closed"):
            c.gate.acquire()
    assert not api.calls
    with (
        runner(local, expires_on="no_expiry", provider_hard_stop=False) as c,
        pytest.raises(ValueError, match="hard stop"),
    ):
        c.execute("pilot", approval=c.preview()["approval"], http=api)
    assert not api.calls
    with runner(local, expires_on="no_expiry") as c:
        c.execute("pilot", approval=c.preview()["approval"], http=api)
    assert len(api.calls) == 1


def test_bad_cap_or_missing_review_cannot_charge(local):
    api = Provider()
    with runner(local, credit_limit_usd=0.000099) as c, pytest.raises(RuntimeError, match="budget_stop"):
        c.execute("pilot", approval=c.preview()["approval"], http=api)
    with runner(local, provider_hard_stop=False) as c, pytest.raises(ValueError, match="hard stop"):
        c.execute("pilot", approval=c.preview()["approval"], http=api)
    with runner(local) as c, pytest.raises(ValueError, match="original reviewed plan"):
        c.execute("pilot", approval=c.preview()["approval"], http=api)
    with pytest.raises(ValueError, match="input-only"), runner(local, output_usd_per_million=1):
        pass
    assert not api.calls


def test_missing_store_never_reissues_a_paid_request(local):
    api = Provider()
    with runner(local) as c:
        approval = c.preview()["approval"]
        c.execute("pilot", approval=approval, http=api)
        c.store(local[0]).unlink()
        with pytest.raises(ValueError, match="missing campaign ledger"):
            c.execute("pilot", approval=approval, http=api)
    assert len(api.calls) == 1


def test_replays_have_distinct_keys_and_share_the_grant(local, monkeypatch):
    from decisionlift.evaluations.A import robustness
    from study.hosted_campaign import _requests

    api = Provider()

    def run(dataset, name, *, pilot, acceptance, client):
        client.start(dict(settings=digest(client.settings), provider=name, dataset=dataset,
                          source=local[0]["input_set_id"], pilot=pilot))
        request = next(_requests(local[0], client.settings, first_only=True))
        for variant in ["original", "repeat_1", "repeat_1"]:
            client.evaluate_trial(request, variant)

    monkeypatch.setattr(robustness, "run", run)
    with runner(local, credit_limit_usd=.0002) as c:
        approval = c.preview()["approval"]
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        for _ in range(2):
            c.execute("replay-pilot", approval=approval, pilot_receipt=receipt,
                      dataset_id=local[0]["dataset_id"], http=api)
        assert len(api.calls) == 3 and len(set(api.calls)) == 1
        assert c.report()["totals"]["input_tokens"] == 150
        with pytest.raises(RuntimeError, match="budget_stop"):
            c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        assert len(api.calls) == 3


def test_receipts_block_ledger_rollback_and_false_prices(local, tmp_path):
    api = Provider()
    with runner(local) as c:
        approval = c.preview()["approval"]
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        db_file = c.store(local[0])
        backup = tmp_path / "before.sqlite3"
        with closing(sqlite3.connect(db_file)) as src, closing(sqlite3.connect(backup)) as dst:
            src.backup(dst)
        c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        count = len(api.calls)
        with closing(sqlite3.connect(backup)) as src, closing(sqlite3.connect(db_file)) as dst:
            src.backup(dst)
        with pytest.raises(ValueError, match="latest usage"):
            c.execute("pilot", approval=approval, http=api)
        assert len(api.calls) == count
    with (runner(local, price_source="https://example.org/other") as changed,
          pytest.raises(ValueError, match="original reviewed plan")):
        changed.execute("usage")


def test_provider_pacing_never_reduces_the_reservation(local):
    with runner(local, tokens_per_second=10) as slow:
        assert slow.gate.interval == 10
        preview = slow.preview()
    with runner(local, tokens_per_second=10, provider_enforced_tokens=True) as fast:
        assert fast.gate.interval == 0.001
        assert fast.preview()["approval"] != preview["approval"]
        assert fast.preview()["pilot_reservation_usd"] == preview["pilot_reservation_usd"]
    with pytest.raises(ValueError, match="pacing"), runner(local, provider_enforced_tokens="false"):
        pass


def test_rain_close_is_idempotent():
    core, state = Mock(), Mock()
    session = _Session(SimpleNamespace(engine=SimpleNamespace(
        llm_engine=SimpleNamespace(engine_core=core))), state)
    session.close()
    session.close()
    core.shutdown.assert_called_once_with(timeout=60)
    state.cleanup.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        session({})
