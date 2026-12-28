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


def test_google_quota_stops_without_an_automatic_retry_or_charge(local, monkeypatch):
    class Quota(Provider):
        def request(self, method, url, headers, body):
            self.calls.append(body)
            return 429, {}, b'{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}'

    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    pin = dict(release="2", checked_on="2026-01-01", request_only=True)
    api = Quota()
    with runner(local, provider="gemini_decision_2", pin=pin, free_tier=True, workers=1) as c:
        summary = c.execute("inspect")
        with pytest.raises(RuntimeError, match="quota_stop"):
            c.execute("pilot", approval=summary["approval"], http=api)
        assert len(api.calls) == 1
        totals = c.report()["totals"]
        assert totals["attempts"] == 1 and totals["completed"] == 0
        assert totals["held_usd"] == totals["spent_usd"] == totals["unresolved"] == 0
        assert not (c.root / "pilot.json").exists()
        events = [json.loads(row) for row in (c.root / "dispatch.log").read_text().splitlines()]
        assert [e["http_status"] for e in events if e["event"] == "quota_stop"] == [429]
    # The same status from another service is still ambiguous.
    other = Quota()
    with runner(local, workers=1) as c:
        with pytest.raises(RuntimeError, match="ambiguous"):
            c.execute("pilot", approval=c.execute("inspect")["approval"], http=other)
        totals = c.report()["totals"]
        assert totals["held_usd"] > 0 and totals["unresolved"] == 1
        assert len(other.calls) == 1


def test_request_only_pilot_preserves_missing_identity_and_isolates_cost(local, monkeypatch):
    class Anonymous(Provider):
        def request(self, method, url, headers, body):
            status, headers, data = super().request(method, url, headers, body)
            reply = json.loads(data)
            del reply["model"]
            reply["usage"] = {"total_input_tokens": 50, "total_output_tokens": 0}
            return status, headers, json.dumps(reply).encode()

    monkeypatch.setenv("GEMINI_API_KEY", "fixture-key")
    api = Anonymous()
    pin = dict(release="2", checked_on="2026-01-01")
    with runner(local, provider="gemini_decision_2", pin=pin) as strict:
        strict_key = strict.settings["api_mapping_version"]
    with runner(local, provider="gemini_decision_2", pin=dict(pin, request_only=True), free_tier=True) as c:
        summary = c.execute("inspect")
        assert "hosted_unverified" in c.root.parts
        assert summary["identity"] == "request_only" and not summary["transferable"]
        assert c.settings["api_mapping_version"] != strict_key
        proof = c.execute("pilot", approval=summary["approval"], http=api)["pilot_receipt"]
        result = c.execute("usage")
        assert result["observed_releases"] == [{"model": None, "version": None, "replies": 1}]
        assert result["account_input_usd_per_million"] == 0
        assert result["cost_basis"] == "list_price_equivalent"
        from decisionlift.features.extraction.recovery import ledger_path

        path = c.store(local[0])
        scope = [c.model.name, c.root.name, "stores"]
        assert ledger_path(path.stem, scope, request_only=True) == path.resolve()
        with pytest.raises(FileNotFoundError):
            ledger_path(path.stem, scope)
        with pytest.raises(ValueError, match="require --hosted"):
            ledger_path(path.stem, request_only=True)
        assert result["totals"]["input_tokens"] == 50 and result["totals"]["spent_usd"] > 0
        for action in ("replay-pilot", "replay", "materialize", "materialize-dataset"):
            with pytest.raises(ValueError, match="Request-only"):
                c.execute(action, approval=summary["approval"], pilot_receipt=proof, http=api)
        assert not (c.root / "transfer.json").exists() and len(api.calls) == 1
    with pytest.raises(ValueError, match="Request-only"), runner(local, pin=dict(pin, request_only=True)):
        pytest.fail("accepted missing identity on an unrelated route")
    with pytest.raises(ValueError, match="Free tier"), runner(local, free_tier="true"):
        pytest.fail("accepted an ambiguous tariff")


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


def test_complete_dataset_views_are_local_reusable_and_cannot_release_a_partial_panel(local, monkeypatch):
    api = Provider()
    one = local[0]["dataset_id"]
    other = dict(local[0], dataset_id="second")
    with runner([*local, other], review_scope="dataset") as c:
        info = c.execute("inspect", dataset_id=one)
        args = dict(approval=info["approval"], dataset_id=one, http=api)
        proof = c.execute("pilot", **args)["pilot_receipt"]
        with pytest.raises(ValueError, match="pilot"):
            c.execute("materialize-dataset", **args)
        args["pilot_receipt"] = proof
        with pytest.raises(ValueError, match="Complete the reviewed dataset"):
            c.execute("materialize-dataset", **args)
        c.execute("extract", **args)
        before = c.report()
        monkeypatch.setattr(c, "_verify_grant", Mock(side_effect=AssertionError("offline only")))
        first = c.execute("materialize-dataset", **args)
        assert set(first["views"]) == {"per_column", "joint"} and first["dataset_id"] == one
        assert first == c.execute("materialize-dataset", **args)
        assert before == c.report() and len(api.calls) == local[0]["unique_inputs"]
        with closing(sqlite3.connect(c.store(local[0]))) as db:
            ids = {i for i, in db.execute("SELECT artifact_id FROM feature_artifacts")}
            assert len(ids) == 2 and ids == set(first["views"].values())
        assert not (c.root / "transfer.json").exists()
        with pytest.raises(ValueError, match="full panel"):
            c.execute("materialize", approval=info["campaign_approval"])


def test_pilot_reuse_accounting_and_transfer(local, tmp_path, monkeypatch):
    api = Provider()
    with runner(local) as c:
        summary = c.execute("inspect")
        approval = summary["approval"]
        assert not c.root.exists() and not api.calls
        with pytest.raises(ValueError, match="dataset-scoped"):
            c.execute("materialize-dataset", approval=approval, dataset_id=local[0]["dataset_id"])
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
        assert totals["unmetered_reconciliations"] == int(tokens is None)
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


def test_lost_replies_share_one_metered_total_without_row_attribution(local, tmp_path):
    from threading import Barrier

    from decisionlift.features.extraction.prefix_pilot import ledger_balances
    from decisionlift.features.extraction.spending import (
        committed_for_admission,
        policy_settings,
        running_commitment,
    )

    class Disconnect(Provider):
        ready = Barrier(2)

        def request(self, method, url, headers, body):
            self.ready.wait(timeout=10)
            raise TimeoutError

    with runner(local, review_scope="dataset") as c:
        dataset = local[0]["dataset_id"]
        approval = c.preview(dataset_id=dataset)["approval"]
        calls = dict(dataset_id=dataset, approval=approval)
        pilot = c.execute("pilot", http=Provider(), **calls)["pilot_receipt"]
        extract = dict(**calls, first_n=3, pilot_receipt=pilot)
        with pytest.raises(RuntimeError, match="Stopped"):
            c.execute("extract", http=Disconnect(), **extract)
        ledger = c.store(local[0])
        jobs = {j["request_key"]: j["expected_job_sha256"] for j in inspect(ledger)}
        assert len(jobs) == 2
        evidence = write_json(tmp_path / "report.json", dict(requests=2, input_tokens=95))
        review = dict(stage="jev_request_recovery", accepted=True, reviewed_by="test reviewer",
                      evidence=[dict(path=str(evidence), sha256=file_sha256(evidence))],
                      dataset_id=dataset, provider=c.model.name, policy=policy_settings(c.limits),
                      action="reconcile_group", retry_if_response_missing=True,
                      jobs=jobs, billed_requests=1, input_tokens=45)

        def apply(**changes):
            path = write_json(tmp_path / "review.json", review | changes)
            return resolve(ledger, path, apply=True, writers_stopped=True)

        with pytest.raises(ValueError, match="group bounds"):
            apply(input_tokens=101)
        with pytest.raises(ValueError, match="matching"):
            apply(provider="different")
        with pytest.raises(ValueError, match="admission policy"):
            apply(policy=review["policy"] | {"price": 0.1})
        with pytest.raises(ValueError, match="Job state"):
            apply(jobs=jobs | {max(jobs): "0" * 64})
        assert c.report()["totals"]["unresolved"] == 2  # No partial release.
        assert apply()["status"] == "applied"
        assert apply()["status"] == "already_applied"
        assert ledger_balances(ledger) == pytest.approx((95e-6, 0))
        with closing(sqlite3.connect(ledger)) as db:
            assert committed_for_admission(db) == pytest.approx(95e-6)
            assert running_commitment(db) == pytest.approx(95e-6)
            assert db.execute("SELECT COUNT(*) FROM extraction_jobs WHERE status='pending' "
                              "AND spent_usd=0 AND input_tokens IS NULL").fetchone() == (2,)
        fresh = Provider()
        c.execute("extract", http=fresh, **extract)
        totals = c.report()["totals"]
        assert len(fresh.calls) == 2
        assert totals["attempts"] == 5 and totals["completed"] == 3
        assert totals["group_input_tokens"] == 45 and totals["group_billed_requests"] == 1
        assert totals["input_tokens"] == 195 and totals["spent_usd"] == pytest.approx(195e-6)
        assert ledger_balances(ledger) == pytest.approx((195e-6, 0))
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("DELETE FROM extraction_recoveries WHERE request_key=?", (min(jobs),))
        with pytest.raises(ValueError, match="Incomplete group"):
            c.report()


def test_resuming_a_completed_prefix_checks_cached_replies_together(local, monkeypatch):
    from decisionlift.features.extraction.extraction import DatasetExtractor

    api = Provider()
    with runner(local, review_scope="dataset") as c:
        name = local[0]["dataset_id"]
        kwargs = dict(http=api, dataset_id=name, approval=c.preview(dataset_id=name)["approval"])
        proof = c.execute("pilot", **kwargs)["pilot_receipt"]
        original = DatasetExtractor.evaluate
        singles = []

        def observed(self, request, **opts):
            singles.append(request.cache_key)
            return original(self, request, **opts)

        monkeypatch.setattr(DatasetExtractor, "evaluate", observed)
        for limit in (3, 3, 4):
            c.execute("extract", **kwargs, first_n=limit, pilot_receipt=proof)
            assert len(singles) == limit - 1
            assert len(api.calls) == limit
        assert c.report()["totals"]["attempts"] == 4
        # A stale cache object cannot silently pass as the matching raw reply.
        with closing(sqlite3.connect(c.store(local[0]))) as db, db:
            db.execute("UPDATE extraction_jobs SET raw_response_json='{}' WHERE request_key=?", (singles[0],))
        with pytest.raises(ValueError, match="original hosted reply"):
            c.execute("extract", **kwargs, first_n=4, pilot_receipt=proof)
        assert len(api.calls) == 4


def test_prefix_restarts_reuse_one_journal_and_keep_exact_dispatch_counts(local):
    import hashlib

    from study.hosted_campaign import _requests

    api = Provider()
    with runner(local, review_scope="dataset") as c:
        name = local[0]["dataset_id"]
        kwargs = dict(http=api, dataset_id=name, approval=c.preview(name)["approval"])
        proof = c.execute("pilot", **kwargs)["pilot_receipt"]
        for limit in (3, 3, 4):
            c.execute("extract", **kwargs, first_n=limit, pilot_receipt=proof)
        assert len(api.calls) == 4
        events = [json.loads(row) for row in (c.root / "dispatch.log").read_text().splitlines()]
        hits = [e for e in events if e["event"] == "cache_reuse"]
        assert [e["items"] for e in hits] == [1, 3, 3]
        keys = [r.cache_key for r in _requests(local[0], c.settings, first_only=False)]
        for row in hits:
            assert "request_keys" not in row and row["dataset_id"] == name
            assert row["prefix_keys_sha256"] == hashlib.sha256("".join(keys[:row["items"]]).encode()).hexdigest()
        runs = [e["timing"] for e in events if e["event"] == "dispatch_finished"]
        assert len(runs) == 4 and len({run["run_id"] for run in runs}) == 1
        assert runs[0]["after_measurement_id"] == 0
        assert [sum(t["items"] for t in run["stages"] if t["stage"] == "api_request")
                for run in runs] == [1, 2, 0, 1]
        folder = paths.manifests_dir("feature_creation") / "timings"
        summary, = folder.glob("subq_snap_*.json")
        total = json.loads(summary.read_bytes())
        assert {k["stage"]: k["items"] for k in total["stages"] if k["stage"] != "rate_limit_wait"} == {
            "api_request": 4, "cache_reuse": 7,
        }
        with closing(sqlite3.connect(runs[0]["database"])) as db:
            cached = db.execute("SELECT item_keys_json FROM measurements WHERE stage='cache_reuse'")
            assert [r[0] for r in cached] == ["[]"] * 3
            measured = db.execute("SELECT item_keys_json FROM measurements WHERE stage='api_request'")
            assert {k for r in measured for k in json.loads(r[0])} == set(keys[:4])
