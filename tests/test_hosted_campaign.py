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
from decisionlift.core.utils.files import atomic_replace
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
def local(isolated_output, monkeypatch, request):
    dataset = next(d for i, d in enumerate(synthetic_datasets()) if i == getattr(request, "param", 0))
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
    monkeypatch.delenv("PROJECT_WORK_DIR", raising=False)
    # Isolate the activation marker as well as output, but read the real study configuration.
    config = paths.structure.config_directory(paths.REPO_ROOT)
    monkeypatch.setattr(paths.structure, "config_directory", lambda root: config)
    monkeypatch.setattr(paths, "REPO_ROOT", isolated_output)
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
            violation = {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}
            detail = {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [None, violation]}
            return 429, {"retry-after": "4"}, json.dumps({
                "error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "private-value",
                          "details": [detail, {}, None]},
            }).encode()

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
        stop, = [e for e in events if e["event"] == "quota_stop"]
        assert stop["http_status"] == 429 and stop["retry_after_seconds"] == 4
        assert stop["quota_scopes"] == ["requests_per_minute"]
        assert "private-value" not in str(events) and "PerProject" not in str(events)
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


def test_private_views_scan_once_and_check_all_dataset_pilots(local, monkeypatch):
    from study import hosted_campaign

    api = Provider()
    panel = [*local, dict(local[0], dataset_id="second")]
    with runner(panel, review_scope="dataset") as c:
        approvals, pilots = {}, {}
        for item in panel:
            name = item["dataset_id"]
            approvals[name] = c.preview(name)["approval"]
            args = dict(approval=approvals[name], dataset_id=name, http=api)
            pilots[name] = c.execute("pilot", **args)["pilot_receipt"]
            c.execute("extract", pilot_receipt=pilots[name], **args)
        monkeypatch.setattr(c, "_verify_grant", Mock(side_effect=AssertionError("offline only")))
        make = Mock(return_value={"joint": "one", "per_column": "two"})
        monkeypatch.setattr(hosted_campaign, "materialize_views", make)
        with pytest.raises(ValueError, match="Match each"):
            c.materialize_datasets(approvals=approvals, pilot_receipts={})
        with pytest.raises(ValueError, match="exact approval"):
            c.materialize_datasets(approvals=dict(approvals, second="wrong"), pilot_receipts=pilots)
        with pytest.raises(ValueError, match="pilot"):
            c.materialize_datasets(approvals=approvals, pilot_receipts=dict(pilots, second="wrong"))
        make.assert_not_called()
        report = Mock(wraps=c.report)
        monkeypatch.setattr(c, "report", report)
        assert c.materialize_datasets(approvals=approvals, pilot_receipts=pilots) == dict.fromkeys(
            approvals, make.return_value
        )
        report.assert_called_once_with()
        assert make.call_count == len(panel)
        assert len(api.calls) == sum(row["unique_inputs"] for row in panel)
        assert not (c.root / "transfer.json").exists()
        make.reset_mock()
        with closing(sqlite3.connect(c.store(panel[1]))) as db, db:
            db.execute("UPDATE responses SET response_json='{}'")
        with pytest.raises(ValueError, match="original hosted reply"):
            c.materialize_datasets(approvals=approvals, pilot_receipts=pilots)
        make.assert_not_called()


@pytest.mark.parametrize("full", [True, False])
def test_hosted_views_reject_changed_cached_answers(local, full):
    api = Provider()
    with runner(local, review_scope="dataset") as c:
        name = local[0]["dataset_id"]
        info = c.preview(name)
        args = dict(approval=info["approval"], dataset_id=name)
        args["pilot_receipt"] = c.execute("pilot", http=api, **args)["pilot_receipt"]
        c.execute("extract", http=api, **args)
        with closing(sqlite3.connect(c.store(local[0]))) as db, db:
            key, raw = db.execute("SELECT request_key,response_json FROM responses LIMIT 1").fetchone()
            reply = json.loads(raw)
            reply["answers"][QUESTION_ID]["noul"] = 0.17  # Still admissible on its own.
            db.execute("UPDATE responses SET response_json=? WHERE request_key=?", (json.dumps(reply), key))
        with pytest.raises(ValueError, match="original hosted reply"):
            if full:
                c.execute("materialize", approval=info["campaign_approval"])
            else:
                c.execute("materialize-dataset", **args)
        assert not (c.root / "transfer.json").exists()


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
        if tokens is not None:
            bad = write_json(tmp_path / "rounded.json", {
                **json.loads(review.read_bytes()), "charged_usd": 49e-6,
            })
            before = file_sha256(ledger)
            for apply in (False, True):
                with pytest.raises(ValueError, match="campaign price"):
                    resolve(ledger, bad, apply=apply, writers_stopped=True)
                assert file_sha256(ledger) == before
        resolve(ledger, review, apply=True, writers_stopped=True)
        totals = c.report()["totals"]
        assert totals["attempts"] == 1 and totals["unresolved"] == 0
        assert totals["input_tokens"] == (tokens or 0)
        assert totals["unmetered_usd"] == (0 if tokens else 50e-6)
        assert totals["unmetered_reconciliations"] == int(tokens is None)
        assert totals["spent_usd"] == 50e-6
        assert c.execute("pilot", approval=approval, http=api)["totals"]["completed"] == 1
        assert len(api.calls) == 1


def test_confirmed_input_bound_is_per_attempt_when_the_retry_lacks_usage(local, tmp_path):
    class TwoAttempts(Provider):
        def request(self, method, url, headers, body):
            if not self.calls:
                self.calls.append(body)
                raise TimeoutError("interrupted")
            return super().request(method, url, headers, body)

    api = TwoAttempts()
    api.usage = {}
    evidence = write_json(tmp_path / "receipt.json", {"billed": True})
    with runner(local, workers=1) as c:
        approval = c.preview()["approval"]
        ledger = c.store(local[0])
        for attempt in (1, 2):
            with pytest.raises(RuntimeError, match="Stopped"):
                c.execute("pilot", approval=approval, http=api)
            job, = inspect(ledger)
            review = {
                "stage": "jev_request_recovery", "accepted": True, "reviewed_by": "test reviewer",
                "evidence": [{"path": str(evidence), "sha256": file_sha256(evidence)}],
                "request_key": job["request_key"], "expected_job_sha256": job["expected_job_sha256"],
                "dataset_id": local[0]["dataset_id"], "action": "reconcile_billing",
                "charged_usd": 60e-6, "input_tokens": 60, "retry_if_response_missing": attempt == 1,
            }
            excessive = write_json(tmp_path / "excess.json", dict(review, input_tokens=101, charged_usd=101e-6))
            with pytest.raises(ValueError, match="token bound"):
                resolve(ledger, excessive, apply=True, writers_stopped=True)
            signed = write_json(tmp_path / f"confirmed-{attempt}.json", review)
            resolve(ledger, signed, apply=True, writers_stopped=True)
        total = c.execute("pilot", approval=approval, http=api)["totals"]
        assert total["completed"] == 1 and total["input_tokens"] == 120
        assert total["attempts"] == len(api.calls) == 2


def test_saved_answer_can_finish_offline_alongside_a_separate_held_request(local, monkeypatch):
    from decisionlift.features.extraction.extraction import DatasetExtractor
    from study.hosted_continuation import reservation_snapshot

    api = Provider()
    with runner(local, review_scope="dataset", workers=1) as c:
        name = local[0]["dataset_id"]
        approval = c.preview(name)["approval"]
        receipt = c.execute("pilot", approval=approval, dataset_id=name, http=api)["pilot_receipt"]
        original = DatasetExtractor._update

        def pause(self, request, status, **changes):
            if status == "completed":
                raise OSError("interrupted")
            return original(self, request, status, **changes)

        with monkeypatch.context() as patch:
            patch.setattr(DatasetExtractor, "_update", pause)
            with pytest.raises(OSError, match="interrupted"):
                c.execute("extract", approval=approval, dataset_id=name, pilot_receipt=receipt, http=api)
        store = c.store(local[0])
        with closing(sqlite3.connect(store)) as db:
            db.execute("INSERT INTO extraction_jobs (request_key,request_json,status,attempts,reserved_usd,error_type) "
                       "VALUES ('timeout','{}','ambiguous',1,0.0001,'HostedAPIError')")
            db.commit()
        calls = len(api.calls)
        held = c.report()["datasets"][name]
        with pytest.raises(ValueError, match="fully reserved"):
            reservation_snapshot(store, held, c.limits)
        monkeypatch.delenv("SUBQ_API_KEY")
        monkeypatch.setattr(DatasetExtractor, "_reserve", Mock(side_effect=AssertionError))
        recovered = c.finalize_received(name)
        assert recovered == c.finalize_received(name)
        row = recovered["datasets"][name]
        assert row["completed"] == calls == len(api.calls) == 2
        assert row["spent_usd"] == held["spent_usd"]
        assert row["held_usd"] == held["held_usd"] == .0001
        assert reservation_snapshot(store, row, c.limits, expected={"timeout"})["count"] == 1


def test_usage_projection_preserves_missing_explicit_and_unobserved_releases(local):
    from decisionlift.features.extraction.hosted_usage import read_usage

    with runner(local) as c:
        with c.locked():
            c._bind()
        item = local[0]
        store = c.store(item)
        rows = [("0", "pending", None, "malformed-but-unused")]
        outputs = (0, 3, 5, None, False, -1, 0.1, "7")
        for i, count in enumerate(outputs, 1):
            evidence = json.dumps(dict(reported_model="a", reported_version=str(i % 2))) if i <= 6 else None
            rows.append((str(i), "completed", json.dumps({"usage": {"output_tokens": count}}), evidence))
        with closing(sqlite3.connect(store)) as db:
            db.executemany("INSERT INTO extraction_jobs (request_key, request_json, status, raw_response_json, "
                           "release_evidence_json) VALUES (?, '{}', ?, ?, ?)", rows)
            db.commit()
            versions = {}
            totals = read_usage(store, item["dataset_id"], c.limits, releases=versions)
            assert read_usage(store, item["dataset_id"], c.limits) == totals
            assert versions == {("a", "1"): 3, ("a", "0"): 3, (None, None): 2}
            assert totals["completed"] == 8 and totals["output_tokens"] == 8
            assert totals["missing_output_counts"] == 5
            if sqlite3.sqlite_version_info >= (3, 35, 0):
                db.execute("ALTER TABLE extraction_jobs DROP COLUMN release_evidence_json")
                db.commit()
                versions.clear()
                assert read_usage(store, item["dataset_id"], c.limits, releases=versions) == totals
                assert not versions
            db.execute("UPDATE extraction_jobs SET raw_response_json='invalid' WHERE request_key='3'")
            db.commit()
            with pytest.raises(sqlite3.OperationalError, match="malformed"):
                read_usage(store, item["dataset_id"], c.limits)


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


@pytest.mark.parametrize("workers", [1, 3, 12])
def test_parallel_tail_uses_remaining_grant_without_gambling_on_a_refund(local, workers):
    # A reservation is twice the measured charge. Six replies fit safely and the
    # last half-reservation must never start another HTTP request.
    api = Provider()
    with runner(local, credit_limit_usd=0.00035, workers=workers) as campaign:
        assert local[0]["unique_inputs"] > 6
        approval = campaign.preview()["approval"]
        receipt = campaign.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        for _ in range(2):
            with pytest.raises(RuntimeError, match="budget_stop"):
                campaign.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
            totals = campaign.report()["totals"]
            assert totals["completed"] == len(api.calls) == 6
            assert totals["held_usd"] == totals["unresolved"] == 0
            assert totals["spent_usd"] == pytest.approx(0.0003)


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


def _hosted_probe(local, monkeypatch):
    from decisionlift.evaluations.A import meaning_swap as swap

    api = Provider()
    key = local[0]["dataset_id"]
    cfg = dict(swap.config(), qualifying_datasets=[key])
    monkeypatch.setattr(swap, "config", lambda: cfg)
    payload = {
        "state": {"text": {"text_a": "synthetic note"}, "task": {"class_labels": ["no", "yes"]}},
        "question": {"kind": "binary_probability", "positive_class": "yes", "other_class": "no",
                     "text": 'Does this support "yes" rather than "no"?'},
    }
    word = {"original": payload["question"]["text"]}
    frozen = {"input_no": 1, "payload_sha256": digest(payload), "payload": payload}
    sample = {1: {"key": digest(payload), "variants": ["original", "paraphrase_1"]}}
    monkeypatch.setattr(swap.robustness, "sample", lambda *args: (local[0]["input_set_id"], word, sample))
    monkeypatch.setattr(swap.robustness, "catalogue", lambda: {key: word})
    monkeypatch.setattr(swap, "iter_prepared_inputs", lambda *a, **k: iter([frozen]))
    monkeypatch.setattr(swap.robustness, "iter_prepared_inputs", lambda *a, **k: iter([frozen]))
    return api, key, swap, word, sample


def test_hosted_repeats_and_reversals_use_separate_paid_keys(local, monkeypatch):
    api, key, swap, word, sample = _hosted_probe(local, monkeypatch)
    word["paraphrase_1"] = "Are the facts consistent with a positive outcome?"
    sample[1]["variants"] = ["original", "repeat_1", "repeat_2", "paraphrase_1"]
    with runner(local, review_scope="dataset") as c:
        receipt = c.execute("pilot", approval=c.preview(key)["approval"], dataset_id=key, http=api)["pilot_receipt"]
        args = dict(approval=c.preview(key)["approval"], dataset_id=key, pilot_receipt=receipt, http=api)
        c.execute("extract", **args)
        before = len(api.calls)
        for attempt in range(2):
            c.execute("replay-pilot", **args)
            c.execute("meaning-pilot", **args)
            proofs = {p: file_sha256(p) for p in paths.manifests_dir("A0").rglob("*.json")}
            if not attempt:
                initial = proofs
            assert proofs == initial and len(proofs) >= 2
        assert len(api.calls) == before + 6
        assert len(set(api.calls[before:])) == 3
        assert c.report()["replays"][key]["completed"] == 6
        assert c.report()["totals"]["input_tokens"] == (before + 6) * 50
        ledgers = c.root / "trials" / key
        assert {file.name for file in ledgers.glob("*.json")} == {"pilot.json", "meaning_swap.pilot.json"}
        # A saved scientific result must still have its exact paid answer.
        store, = paths.results_dir("robustness", key, c.model.name, phase="A0").glob("*.sqlite3")
        with closing(sqlite3.connect(store)) as db:
            data, = db.execute("SELECT data FROM results WHERE variant='original'").fetchone()
            db.execute("UPDATE results SET data=? WHERE variant='original'",
                       (json.dumps(dict(json.loads(data), response_sha256="0" * 64)),))
            db.commit()
        with pytest.raises(ValueError, match="Restore the paid reply"):
            c.execute("replay-pilot", **args)
        assert len(api.calls) == before + 6


@pytest.mark.parametrize("reported", [None, "dated-snapshot"])
def test_meaning_pilot_charges_two_fresh_variants_once_and_verifies_wire_inputs(local, monkeypatch, reported):
    api, key, swap, _, _ = _hosted_probe(local, monkeypatch)
    pin = dict(release="1.3", checked_on="2026-01-01", reported_model=reported)
    if reported:
        original = api.request

        def dated(*args):
            code, headers, raw = original(*args)
            return code, headers, json.dumps(dict(json.loads(raw), model=reported)).encode()

        api.request = dated
    with runner(local, review_scope="dataset", pin=pin) as c:
        receipt = c.execute("pilot", approval=c.preview(key)["approval"], dataset_id=key, http=api)["pilot_receipt"]
        args = dict(approval=c.preview(key)["approval"], dataset_id=key, pilot_receipt=receipt, http=api)
        with pytest.raises(ValueError, match="Complete the selected"):
            c.execute("meaning-pilot", **args)
        c.execute("extract", **args)
        before = len(api.calls)
        with pytest.raises(ValueError, match="cohort"):
            c.execute("meaning", **args)
        for _ in range(2):
            c.execute("meaning-pilot", **args)
        assert len(api.calls) == before + 2 and api.calls[-1] != api.calls[-2]
        usage = c.report()
        assert usage["replays"][key]["input_tokens"] == 100
        assert usage["totals"]["input_tokens"] == before * 50 + 100
        design = json.loads((c.root / "trials" / key / "meaning_swap.pilot.json").read_bytes())
        assert design["study"] == "meaning_swap" and design["observability"] == "outbound_request_body"
        folder = paths.manifests_dir("A0") / swap.RESULT_KIND / key / c.model.name
        body = json.loads((folder / (digest(design) + ".json")).read_bytes())
        assert body["native_jobs"] == [] and body["extraction_comparison"] is None
        prior = {"design": {"observability": "outbound_request_body"}}
        proof = swap._check_delivery(body, prior)
        rows = {int(n): t for n, t in body["sample"].items()}
        wire = {}
        kind = body["question_kind"]
        expected = swap._expected_swaps(key, design["source"], rows, kind, wire=wire, settings=c.settings)
        db = paths.results_dir(swap.RESULT_KIND, key, c.model.name, phase="A0") / (digest(design) + ".sqlite3")
        assert len(swap._verified_pairs(db, rows, c.settings, kind, {}, proof=proof, wire=wire, swaps=expected)) == 1
        wire[1]["meaning_swap"] = wire[1]["original"]
        with pytest.raises(ValueError, match="outbound request"):
            swap._verified_pairs(db, rows, c.settings, kind, {}, proof=proof, wire=wire, swaps=expected)
        with pytest.raises(ValueError, match="observable controls"):
            swap._check_delivery(body, {"design": {"observability": "tokenizer_input"}})


def test_replay_snapshot_protects_only_primary_and_releases_it_on_failure(local):
    from study.hosted_campaign import _fixed_primary_usage

    with runner(local) as c:
        c.execute("pilot", approval=c.execute("inspect")["approval"], http=Provider())
        primary, replay = c.store(local[0]), c.store(local[0], "replays")
        expected = c.report()
        with closing(sqlite3.connect(primary, timeout=0)) as writer, closing(sqlite3.connect(replay, timeout=0)) as other:
            with pytest.raises(RuntimeError, match="simulated interruption"), _fixed_primary_usage():
                actual = c.report()
                assert actual == expected
                actual["datasets"][local[0]["dataset_id"]]["attempts"] += 1
                assert c.report() == expected
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    writer.execute("BEGIN EXCLUSIVE")
                other.execute("BEGIN EXCLUSIVE")
                other.rollback()
                raise RuntimeError("simulated interruption")
            writer.execute("BEGIN EXCLUSIVE")
            writer.rollback()
            assert c.report() == expected


def test_replay_snapshot_refuses_concurrent_wal_writes(local):
    from study.hosted_campaign import _fixed_primary_usage

    with runner(local) as c:
        c.execute("pilot", approval=c.execute("inspect")["approval"], http=Provider())
        with closing(sqlite3.connect(c.store(local[0]))) as writer:
            assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
            with pytest.raises(ValueError, match="rollback-mode"), _fixed_primary_usage():
                c.report()
            assert writer.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
        assert c.report()["totals"]["attempts"] == 1


def test_replay_snapshot_rejects_changes_to_original_file(local):
    import os

    from study.hosted_campaign import _fixed_primary_usage

    with runner(local) as c:
        c.execute("pilot", approval=c.execute("inspect")["approval"], http=Provider())
        path = c.store(local[0])
        with _fixed_primary_usage():
            c.report()
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
            with pytest.raises(ValueError, match="Primary ledger changed"):
                c.report()


def test_reviewed_hosted_queue_runs_primary_and_reversal_once(local, monkeypatch, tmp_path):
    """Real signed ledgers and A2 pairing, with a tiny synthetic roster and stand-in publication."""
    import pandas as pd

    from decisionlift.core.utils import config
    from decisionlift.evaluations.A import robustness_export
    from decisionlift.evaluations.common import components, qualification, study_export
    from study.hosted_queue import DatasetApproval, run_replays

    api, key, swap, word, sample = _hosted_probe(local, monkeypatch)
    word["paraphrase_1"] = "Are the facts consistent with a positive outcome?"
    sample[1]["variants"] = ["original", "repeat_1", "repeat_2", "paraphrase_1"]
    cfg = dict(load_yaml("A2"), qualifying_datasets=[key])

    def configuration(name, **kwargs):
        return cfg if name == "A2" else load_yaml(name, **kwargs)

    monkeypatch.setattr(config, "load_yaml", configuration)
    monkeypatch.setattr(swap.robustness, "load_yaml", configuration)
    monkeypatch.setattr(components, "dataset_scope", lambda cohort: [key])
    monkeypatch.setattr(study_export, "require_export_allocation", lambda phase: None)
    monkeypatch.setattr(swap, "_scope", lambda cohort: (["subq_snap"], [key]))
    monkeypatch.setattr(swap, "_result_root", lambda cohort: tmp_path / "paired-measurements")
    primary, reversal = tmp_path / "paired.zip", tmp_path / "meaning.zip"
    monkeypatch.setattr(robustness_export, "export_path", lambda cohort: primary)
    monkeypatch.setattr(swap, "export_path", lambda cohort: reversal)
    monkeypatch.setattr(swap, "build_export", lambda *, cohort: reversal.touch(exist_ok=False))
    monkeypatch.setattr(swap, "read_export", lambda *, cohort: (
        {}, {"status": "verified_export", "sha256": file_sha256(reversal)}))
    with runner(local, review_scope="dataset") as c:
        approved = c.preview(key)["approval"]
        steps = [DatasetApproval(key, approved, approved)]
        settings = digest(c.settings)
        monkeypatch.setattr(qualification, "decision_selector", lambda *a: {"settings_sha256": settings})

        def seal(*, cohort):
            receipt, = paths.results_dir("robustness", key, c.model.name, phase="A2").glob("*.json")
            primary.write_text(json.dumps(dict(dataset=key, provider=c.model.name, file=receipt.name,
                                               json_sha256=file_sha256(receipt), design_sha256=receipt.stem,
                                               settings_sha256=settings, release_evidence="recorded_settings")))

        monkeypatch.setattr(robustness_export, "build", seal)
        monkeypatch.setattr(swap, "_prior_export", lambda _: (
            pd.DataFrame([json.loads(primary.read_text())]), file_sha256(primary)))
        args = dict(transport=lambda: api, cohort="example_added", acceptance=tmp_path / "approval")
        pilot = c.execute("pilot", approval=approved, dataset_id=key, http=api)["pilot_receipt"]
        with pytest.raises(ValueError, match="complete panel"):
            run_replays(c, c, steps, **args)
        c.execute("extract", approval=approved, dataset_id=key, http=api, pilot_receipt=pilot)
        before = len(api.calls)
        denied = Mock(side_effect=ValueError("not qualified"))
        monkeypatch.setattr(qualification, "benchmark_evidence", denied)
        with pytest.raises(ValueError, match="not qualified"):
            run_replays(c, c, steps, **args)
        assert len(api.calls) == before
        monkeypatch.setattr(qualification, "benchmark_evidence", Mock())
        # Each A2 call still audits the changing replay ledgers. Every primary
        # row has already been paid for and can stay read-locked for this run.
        from study import hosted_campaign

        scans = []
        inspect_usage = hosted_campaign.hosted_usage

        def counted(path, *args, **kwargs):
            scans.append(path.parent.name)
            return inspect_usage(path, *args, **kwargs)

        monkeypatch.setattr(hosted_campaign, "hosted_usage", counted)
        first = run_replays(c, c, steps, **args)
        assert first["new"] == 2 * (4 + 2)
        assert scans.count("stores") == 2  # initial snapshot and independent final check
        assert scans.count("replays") == 10  # before and after each of four actions, plus both checks
        assert c.report()["totals"] == first["totals"]
        assert scans.count("stores") == 3
        scans.clear()
        second = run_replays(c, c, steps, **args)
        assert second == dict(first, new=0)
        assert scans.count("stores") == 2 and scans.count("replays") == 10
        assert len(api.calls) == before + 12


def test_hosted_replay_workspace_is_local_and_scoped(local, hosted_work):
    from study.hosted_workspace import activate

    with runner(local) as c:
        c.execute("pilot", approval=c.preview()["approval"], http=Provider())
    activate()
    normal = paths.results_dir("robustness", phase="A2")
    rest = paths.results_dir("metrics", phase="B1")
    with paths.hosted_replay_workspace() as root:
        assert root == hosted_work / "campaigns" / "replay-output"
        assert paths.manifests_dir("A0").is_relative_to(root)
        assert paths.results_dir("robustness", phase="A2").is_relative_to(root)
        assert paths.results_dir("metrics", phase="B1") == rest
        with pytest.raises(ValueError, match="workspace"):
            paths.results_dir("../outside", phase="A2")
    assert paths.results_dir("robustness", phase="A2") == normal


def test_provenance_never_forwards_the_inference_key(monkeypatch):
    from decisionlift.core import provenance

    def fake_git(*args, env, **kwargs):
        assert "DECISIONLIFT_FIXTURE_API_KEY" not in env and "CUSTOM_SECRET" not in env
        assert "PATH" in env
        return SimpleNamespace(returncode=0, stdout="revision")

    monkeypatch.setenv("DECISIONLIFT_FIXTURE_API_KEY", "fixture-key")
    monkeypatch.setenv("CUSTOM_SECRET", "test-token")
    monkeypatch.setattr(provenance.subprocess, "run", fake_git)
    assert provenance._git("rev-parse", "HEAD") == "revision"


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
        assert preview["minimum_interval_seconds"] == 10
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


@pytest.mark.parametrize("quota_first", [False, True])
def test_lost_replies_share_one_metered_total_without_row_attribution(local, tmp_path, quota_first):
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
        if quota_first:
            from decisionlift.features.extraction.extraction import RejectedRetryable

            class Quota(Provider):
                def request(self, method, url, headers, body):
                    Disconnect.ready.wait(timeout=10)
                    raise RejectedRetryable(pause_status=429)

            with pytest.raises(RuntimeError, match="quota_stop"):
                c.execute("extract", http=Quota(), **extract)
            assert c.report()["totals"]["attempts"] == 3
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
        assert totals["attempts"] == (7 if quota_first else 5) and totals["completed"] == 3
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


@pytest.mark.parametrize("damage", ["none", "after_gap", "after_new"])
def test_sparse_resume_rechecks_cached_tail_before_retry(local, tmp_path, monkeypatch, damage):
    """Only the cleared request is sent again. Later replies still have to match the ledger."""
    import hashlib

    from decisionlift.features.extraction.extraction import DatasetExtractor
    from study import hosted_campaign

    class Disconnect(Provider):
        def request(self, *args, **kwargs):
            raise TimeoutError

    api = Provider()
    with runner(local, review_scope="dataset", workers=1) as c:
        name = local[0]["dataset_id"]
        args = dict(dataset_id=name, approval=c.preview(name)["approval"])
        args["pilot_receipt"] = c.execute("pilot", http=api, **args)["pilot_receipt"]
        requests = list(hosted_campaign._requests(local[0], c.settings, first_only=False))[:4]
        keys = [r.cache_key for r in requests]
        # Reproduce two replies arriving after an earlier missing request.
        with monkeypatch.context() as patch:
            def saved(item, settings, *, first_only):
                yield requests[0]
                if not first_only:
                    yield from requests[2:]

            patch.setattr(hosted_campaign, "_requests", saved)
            c.execute("extract", http=api, first_n=3, **args)
        path = c.store(local[0])
        if damage != "after_new":
            with pytest.raises(RuntimeError, match="Stopped"):
                c.execute("extract", http=Disconnect(), first_n=2, **args)
            job, = inspect(path)
            assert job["request_key"] == keys[1]
            evidence = write_json(tmp_path / "report.json", dict(charged=False))
            review = write_json(tmp_path / "review.json", dict(
                stage="jev_request_recovery", accepted=True, reviewed_by="test reviewer",
                evidence=[dict(path=str(evidence), sha256=file_sha256(evidence))],
                dataset_id=name, request_key=keys[1], expected_job_sha256=job["expected_job_sha256"],
                action="reconcile_billing", charged_usd=0, input_tokens=0, retry_if_response_missing=True,
            ))
            resolve(path, review, apply=True, writers_stopped=True)

        original = DatasetExtractor.evaluate
        singles = []

        def observed(self, request, **opts):
            singles.append(request.cache_key)
            return original(self, request, **opts)

        monkeypatch.setattr(DatasetExtractor, "evaluate", observed)
        if damage != "none":
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE extraction_jobs SET raw_response_json='{}' WHERE request_key=?", (keys[-1],))
            with pytest.raises(ValueError, match="original hosted reply"):
                c.execute("extract", http=api, first_n=4, **args)
            if damage == "after_gap":
                assert len(api.calls) == 3
            return
        c.execute("extract", http=api, first_n=4, **args)
        assert singles == [keys[1]]
        assert len(api.calls) == c.report()["totals"]["completed"] == 4
        events = (c.root / "dispatch.log").read_text().splitlines()
        hits = [e for line in events if (e := json.loads(line))["event"] == "cache_reuse"]
        assert hits[-1]["items"] == 3 and hits[-1]["pending_offsets"] == [1]
        assert hits[-1]["reused_keys_sha256"] == hashlib.sha256((keys[0] + keys[2] + keys[3]).encode()).hexdigest()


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


def test_pacing_change_reuses_grant_and_pilot_but_requires_its_own_scope(local):
    api = Provider()
    name = local[0]["dataset_id"]
    pacing = dict(workers=1, requests_per_second=100, checked_on="2026-01-02",
                  source="https://example.org/rates")
    with runner(local, review_scope="dataset") as original:
        plan = original.review["plan"]
        preview = original.preview(name)
        kwargs = dict(http=api, dataset_id=name, approval=preview["approval"])
        proof = original.execute("pilot", **kwargs)["pilot_receipt"]
        updated = Campaign(plan, original.model, original.limits, local, pacing=pacing)
        inspect = updated.execute("inspect", dataset_id=name)
        assert inspect["pacing"] == pacing
        assert inspect["approval"] != preview["approval"]
        assert inspect["campaign_approval"] == preview["campaign_approval"]
        assert inspect["pilot_reservation_usd"] == preview["pilot_reservation_usd"]
        assert updated.root == original.root
        assert updated.gate.interval == .01 and updated.limits.workers == 1
        with pytest.raises(ValueError, match="approval"):
            updated.execute("extract", **kwargs, first_n=2, pilot_receipt=proof)
        kwargs["approval"] = inspect["approval"]
        with pytest.raises(ValueError, match="pacing"):
            updated.execute("pilot", **kwargs)
        with pytest.raises(ValueError, match="pilot"):
            updated.execute("extract", **kwargs, first_n=2)
        assert len(api.calls) == 1
        updated.execute("extract", **kwargs, first_n=2, pilot_receipt=proof)
        assert len(api.calls) == 2
        assert updated.report() == original.report()
        assert original.report()["totals"]["input_tokens"] == 100
        events = [json.loads(row) for row in (original.root / "dispatch.log").read_text().splitlines()]
        changed, = [e for e in events if e["event"] == "reviewed_pacing"]
        assert changed["pacing"] == pacing and changed["approval"] == inspect["approval"]
        assert changed["first_n"] == 2 and changed["dataset_id"] == name
        for change in ({"credit_limit_usd": 20}, {"source": "https://example.org/rates?key=test"},
                       {"workers": False}, {"requests_per_second": 0}, {"checked_on": "2099-01-01"},
                       {"tokens_per_second": 200}, {"provider_enforced_tokens": True}):
            with pytest.raises(ValueError):
                Campaign(plan, original.model, original.limits, local, pacing=pacing | change)


@pytest.mark.parametrize("body", [None, {}, {"error": 429}, {"error": {"details": "requestsPerDay"}},
                                  {"error": {"message": "TokensPerMinute", "details": [{}]}}])
def test_generic_exhaustion_does_not_invent_a_quota_reason(body):
    from extensions.hosted_models.gemini_decision_2 import quota_scopes

    assert not quota_scopes(body)


def test_campaign_rejects_mixed_plan_and_worker_arguments_before_first_use(local):
    from dataclasses import replace

    with runner(local) as c:
        plan = c.review["plan"]
        with pytest.raises(ValueError, match="match the reviewed plan"):
            Campaign(plan, c.model, replace(c.limits, dataset_budget_usd=2), local)
        changed = dict(plan, pin=dict(plan["pin"], release="1.2"))
        with pytest.raises(ValueError, match="match the reviewed plan"):
            Campaign(changed, c.model, c.limits, local)
        assert not c.root.exists()


def test_quota_evidence_uses_only_structured_violations():
    from extensions.hosted_models.gemini_decision_2 import quota_scopes

    detail = {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
              "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"},
                             {"quotaId": "InputTokensPerModelPerMinute"}, {"quotaId": 4}]}
    assert quota_scopes({"error": {"details": [detail]}}) == ("requests_per_day", "tokens_per_minute")


@pytest.fixture
def hosted_work(local, tmp_path, monkeypatch):
    home = tmp_path / "checkout"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / ".project-root").write_text(str(home), encoding="utf-8")
    monkeypatch.setattr(paths, "REPO_ROOT", home)
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    monkeypatch.delenv("DECISIONLIFT_STAGING_ROOT", raising=False)
    default = paths.jev_cache_path
    monkeypatch.setattr(paths, "jev_cache_path", lambda name="jev_cache": (
        home / "data" / name if name.startswith("hosted") else default(name)
    ))
    return work


def test_move_hosted_campaign_is_lossless_and_resume_is_idempotent(local, hosted_work, monkeypatch):
    from decisionlift.features.extraction.recovery import ledger_path
    from study.hosted_workspace import activate

    api = Provider()
    with runner(local) as c:
        summary = c.execute("inspect")
        approval = summary["approval"]
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        original = c.store(local[0])
        before = file_sha256(original)
        account = c.report()
        activation = activate()
        assert activation["files"] >= 6
        with pytest.raises(ValueError, match="workspace changed"):
            c.execute("pilot", approval=approval, http=api)
    with runner(local) as c:
        moved = c.store(local[0])
        assert original != moved and moved.is_relative_to(hosted_work)
        assert before == file_sha256(moved) and c.report() == account
        assert ledger_path(moved.stem, [c.model.name, c.root.name, "stores"]) == moved
        assert c.execute("pilot", approval=approval, http=api)["pilot_receipt"] == receipt
        assert len(api.calls) == 1
        for _ in range(2):
            c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        assert len(api.calls) == summary["distinct_inputs"]
        assert file_sha256(original) == before
        reports = list(c.timings.rglob("*.json"))
        assert len(reports) == 1
        assert json.loads(reports[0].read_bytes())["database"] == str(reports[0].with_suffix(".sqlite3"))
        with pytest.raises(ValueError, match="already exists"):
            activate()
        monkeypatch.delenv("PROJECT_WORK_DIR")
        with pytest.raises(ValueError, match="activated workspace"):
            c.execute("pilot", approval=approval, http=api)


def test_activation_retries_transient_directory_sharing_conflict(local, hosted_work, monkeypatch):
    import os

    from study.hosted_workspace import activate

    rename = os.rename
    attempts = []

    def blocked_once(source, destination, *args, **kwargs):
        if destination == hosted_work / "campaigns":
            attempts.append(source)
            if len(attempts) == 1:
                raise PermissionError("Temporary directory sharing conflict")
        return rename(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "rename", blocked_once)
    receipt = activate()
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert (paths.REPO_ROOT / "data" / ".hosted-workspace").read_text() == receipt["receipt"]


def test_wrong_or_incomplete_workspace_fails_before_network(local, hosted_work):
    from study.hosted_workspace import activate

    owner = hosted_work / ".project-root"
    owner.write_text("wrong", encoding="utf-8")
    with pytest.raises(ValueError, match="another checkout"):
        activate()
    owner.write_text(str(paths.REPO_ROOT), encoding="utf-8")
    activate()
    (hosted_work / "campaigns" / "activation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="activation receipt"), runner(local):
        pytest.fail("A mismatched workspace must not enter the campaign")
    (paths.REPO_ROOT / "data" / ".hosted-workspace").unlink()
    with pytest.raises(ValueError, match="workspace binding"), runner(local):
        pytest.fail("No silent fallback to the old ledger")


def test_incomplete_sqlite_cannot_be_activated(local, hosted_work):
    from study.hosted_workspace import activate

    with runner(local) as c:
        original = c.store(local[0])
        original.parent.mkdir(parents=True)
        original.write_bytes(b"not a database")
        with pytest.raises(sqlite3.DatabaseError):
            activate()
        assert not (hosted_work / "campaigns").exists()
        assert not (paths.REPO_ROOT / "data" / ".hosted-workspace").exists()
        assert original.read_bytes() == b"not a database"


def test_private_checkpoint_streams_every_file_and_preserves_previous(local, hosted_work, monkeypatch):
    from study.hosted_archive import publish, verify
    from study.hosted_workspace import activate

    activate()
    api = Provider()
    with runner(local) as c:
        summary = c.execute("inspect")
        approval = summary["approval"]
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        first = publish(c)
        dest = Path(first["path"])
        assert dest.parent == paths.REPO_ROOT / "data" / "hosted-results"
        assert first["sha256"] == file_sha256(dest)
        manifest = verify(dest)
        assert manifest["usage"] == c.report() and first["completed"] == 1
        assert first["files"] == len(manifest["files"])
        marker = paths.REPO_ROOT / "data" / ".hosted-workspace"
        assert manifest["files"]["activation.json"]["sha256"] == marker.read_text(encoding="ascii")
        assert not any(name.endswith(".lock") for name in manifest["files"])
        assert any(name.startswith("timings/") for name in manifest["files"])
        for name, info in manifest["files"].items():
            assert info["sha256"] == file_sha256(hosted_work / "campaigns" / name)
        with pytest.raises(FileExistsError):
            publish(c)
        with pytest.raises(FileExistsError):
            publish(c, prior_sha="a" * 64)
        c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        newer = publish(c, prior_sha=first["sha256"])
        assert newer["completed"] == summary["distinct_inputs"] and newer["path"] == first["path"]
        assert newer["sha256"] != first["sha256"]
        assert len(list(dest.parent.iterdir())) == 1

        # Change the inventory to require a new stage. A verification failure
        # must leave the last confirmed archive intact.
        write_json(c.root / "audit.json", {"round": 1})
        def reject_new(p, **kwargs):
            if p != dest:
                raise ValueError("unverified")
            return verify(p, **kwargs)

        monkeypatch.setattr("study.hosted_archive.verify", reject_new)
        with pytest.raises(ValueError, match="unverified"):
            publish(c, prior_sha=newer["sha256"])
        assert file_sha256(dest) == newer["sha256"]
        assert verify(dest)["usage"] == c.report()


def test_checkpoint_rejects_mismatched_hash_and_unsafe_names(tmp_path):
    import zipfile

    from study.hosted_archive import verify

    for n, name in enumerate(("data.sqlite3", "../file", "C:/file", r"folder\file")):
        path = tmp_path / f"bad-{n}.zip"
        info = {"schema": "decisionlift.hosted-archive.v1", "files": {name: {"size": 1, "sha256": "0" * 64}}}
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(name, "x")
            archive.writestr("archive.json", json.dumps(info))
        with pytest.raises(ValueError, match="checksum mismatch|Invalid archive entry"):
            verify(path)


def test_mutated_route_or_plan_stops_before_transport(local):
    api = Provider()
    with runner(local) as c:
        approval = c.execute("inspect")["approval"]
        c.model.endpoint = "https://example.org/different"
        with pytest.raises(ValueError, match="route changed"):
            c.execute("pilot", approval=approval, http=api)
        assert not c.root.exists() and not api.calls
    with runner(local) as c:
        c.review["plan"]["credit_limit_usd"] = 2
        with pytest.raises(ValueError, match="reviewed plan"):
            c.execute("inspect")
        assert not c.root.exists() and not api.calls


def test_active_ledger_cannot_be_bypassed_by_staging(local, hosted_work, monkeypatch):
    from study.hosted_workspace import activate

    activate()
    monkeypatch.setattr(paths, "jev_cache_path", lambda name="jev_cache": hosted_work / "other" / name)
    with pytest.raises(ValueError, match="activated workspace"), runner(local):
        pytest.fail("A staging override must not start a parallel billing ledger")


@pytest.mark.parametrize("witness", ["migration", "archive", "journal"])
def test_lost_release_never_restarts_billing(local, hosted_work, witness):
    from study.hosted_archive import publish
    from study.hosted_workspace import activate

    api = Provider()
    if witness != "migration":
        activate()
    with runner(local) as c:
        approval = c.execute("inspect")["approval"]
        c.execute("pilot", approval=approval, http=api)
        if witness == "archive":
            publish(c)
        if witness == "migration":
            activate()
    with runner(local) as c:
        atomic_replace(c.root, hosted_work / "missing", fresh_directory=True)
        with pytest.raises(ValueError, match="missing release"):
            c.report()
        with pytest.raises(ValueError, match="missing release"):
            c.execute("pilot", approval=approval, http=api)
        assert len(api.calls) == 1


def test_bind_can_resume_only_an_empty_interrupted_setup(local, monkeypatch):
    from study import hosted_campaign

    original = hosted_campaign.register_policy
    with runner(local) as c:
        calls = []
        api = Provider()

        def interrupted(cache, *args, **kwargs):
            calls.append(cache.path)
            if len(calls) == 2:
                raise OSError("setup interrupted")
            return original(cache, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(hosted_campaign, "register_policy", interrupted)
            with pytest.raises(OSError, match="setup interrupted"):
                c.execute("pilot", approval=c.preview()["approval"], http=api)
        assert not api.calls
        assert c.execute("pilot", approval=c.preview()["approval"], http=api)["totals"]["completed"] == 1
        assert len(api.calls) == 1


def test_bind_refuses_unreviewed_jobs_even_in_an_interrupted_setup(local, monkeypatch):
    from study import hosted_campaign

    with runner(local) as c:
        api = Provider()
        with monkeypatch.context() as patch:
            patch.setattr(hosted_campaign, "write_json", Mock(side_effect=OSError("interrupted")))
            with pytest.raises(OSError):
                c.execute("pilot", approval=c.preview()["approval"], http=api)
        with closing(sqlite3.connect(c.store(local[0]))) as db, db:
            db.execute("INSERT INTO extraction_jobs (request_key,request_json,status) VALUES ('x','{}','pending')")
        with pytest.raises(ValueError, match="recovery"):
            c.execute("pilot", approval=c.preview()["approval"], http=api)
        assert not api.calls


def test_missing_or_changed_billing_evidence_preserves_archive(local, hosted_work):
    from study.hosted_archive import publish
    from study.hosted_workspace import activate

    activate()
    with runner(local) as c:
        c.execute("pilot", approval=c.execute("inspect")["approval"], http=Provider())
        evidence = c.root / "reconciliations" / "provider.csv"
        evidence.parent.mkdir()
        evidence.write_bytes(b"count\n1\n")
        receipt = publish(c)
        evidence.write_bytes(b"count\n0\n")
        with pytest.raises(ValueError, match="receipt changed"):
            publish(c, prior_sha=receipt["sha256"])
        evidence.unlink()
        with pytest.raises(ValueError, match="missing"):
            publish(c, prior_sha=receipt["sha256"])
        assert file_sha256(Path(receipt["path"])) == receipt["sha256"]


def test_full_rollback_cannot_repeat_calls_after_newer_checkpoint(local, hosted_work):
    import shutil

    from study.hosted_archive import publish
    from study.hosted_workspace import activate

    activate()
    api = Provider()
    with runner(local) as c:
        summary = c.execute("inspect")
        approval = summary["approval"]
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        prior = hosted_work / "pilot-copy"
        shutil.copytree(c.root, prior)
        c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        publish(c)
        sent = len(api.calls)
        atomic_replace(c.root, hosted_work / "latest", fresh_directory=True)
        atomic_replace(prior, c.root, fresh_directory=True)
        with pytest.raises(ValueError, match="latest usage receipt"):
            c.execute("refresh-receipts")
        with pytest.raises(ValueError, match="latest usage receipt"):
            c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        assert len(api.calls) == sent


def test_checkpoint_blocks_fallback_without_binding_or_active_environment(local, hosted_work, monkeypatch):
    from study.hosted_archive import publish
    from study.hosted_workspace import activate

    api = Provider()
    with runner(local) as c:
        summary = c.execute("inspect")
        approval = summary["approval"]
        receipt = c.execute("pilot", approval=approval, http=api)["pilot_receipt"]
        original = c.root
    activate()
    with runner(local) as c:
        c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
        checkpoint = publish(c)

    sent = len(api.calls)
    (paths.REPO_ROOT / "data" / ".hosted-workspace").unlink()
    atomic_replace(hosted_work / "campaigns", hosted_work / "offline", fresh_directory=True)
    assert original.is_dir()
    with monkeypatch.context() as sandbox:
        sandbox.delenv("PROJECT_WORK_DIR")
        with pytest.raises(ValueError, match="Restore the hosted workspace binding"), runner(local) as c:
            c.execute("extract", approval=approval, pilot_receipt=receipt, http=api)
    assert len(api.calls) == sent
    with pytest.raises(ValueError, match="Restore the hosted workspace binding"):
        activate()
    assert file_sha256(Path(checkpoint["path"])) == checkpoint["sha256"]


def test_offline_refresh_after_billing_review_and_expiry(local, hosted_work, tmp_path, monkeypatch):
    from study.hosted_archive import publish, verify
    from study.hosted_workspace import activate

    class Disconnect(Provider):
        def request(self, *args, **kwargs):
            raise TimeoutError

    activate()
    with runner(local, review_scope="dataset") as c:
        dataset = local[0]["dataset_id"]
        calls = dict(dataset_id=dataset, approval=c.preview(dataset_id=dataset)["approval"])
        pilot = c.execute("pilot", http=Provider(), **calls)["pilot_receipt"]
        with pytest.raises(RuntimeError, match="Stopped"):
            c.execute("extract", http=Disconnect(), first_n=2, pilot_receipt=pilot, **calls)
        ledger = c.store(local[0])
        job, = inspect(ledger)
        with pytest.raises(ValueError, match="outstanding"):
            publish(c)
        with pytest.raises(ValueError, match="outstanding"):
            c.execute("refresh-receipts")
        assert inspect(ledger) == [job]
        evidence = write_json(tmp_path / "report.json", dict(charged=False))
        review = write_json(tmp_path / "review.json", dict(
            stage="jev_request_recovery", accepted=True, reviewed_by="test reviewer",
            evidence=[dict(path=str(evidence), sha256=file_sha256(evidence))],
            dataset_id=dataset, request_key=job["request_key"], expected_job_sha256=job["expected_job_sha256"],
            action="reconcile_billing", charged_usd=0, input_tokens=0, retry_if_response_missing=True,
        ))
        resolve(ledger, review, apply=True, writers_stopped=True)
        monkeypatch.setattr(c.gate, "expired", lambda: True)
        monkeypatch.delenv("SUBQ_API_KEY")
        with pytest.raises(ValueError, match="usage receipt"):
            publish(c)

        journal, = c.timings.rglob("*.sqlite3")
        journal.with_suffix(".json").unlink()
        with pytest.raises(ValueError, match="offline"):
            c.execute("refresh-receipts", http=Provider())
        report = c.execute("refresh-receipts")
        assert report["totals"]["attempts"] == 2 and report["totals"]["completed"] == 1
        assert report == c.execute("refresh-receipts")
        assert verify(Path(publish(c)["path"]))["usage"] == report


def test_recover_interrupted_databases_with_rollback_journals(local, hosted_work):
    import subprocess
    import sys

    from study.hosted_archive import publish, verify
    from study.hosted_workspace import activate

    activate()
    api = Provider()
    with runner(local) as c:
        approval = c.preview()["approval"]
        c.execute("pilot", approval=approval, http=api)
        accepted = c.report()
        journal, = c.timings.rglob("*.sqlite3")
        old_timing = json.loads(journal.with_suffix(".json").read_bytes())
        for path, table in [(c.store(local[0]), "extraction_jobs"), (journal, "measurements")]:
            # Leave a genuine uncommitted on-disk change, as after a hard process stop.
            status = subprocess.run([sys.executable, "-IB", "-c", """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute("PRAGMA journal_mode=delete")
db.execute("PRAGMA cache_size=3")
db.execute("BEGIN IMMEDIATE")
db.execute("DELETE FROM " + sys.argv[2])
db.execute("CREATE TABLE transient(x)")
db.execute("INSERT INTO transient VALUES (zeroblob(2097152))")
os._exit(27)
""", str(path), table])
            assert status.returncode == 27 and Path(str(path) + "-journal").stat().st_size
            uri = path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db, pytest.raises(sqlite3.OperationalError):
                db.execute("SELECT name FROM sqlite_master").fetchall()
        assert c.execute("refresh-receipts") == accepted
        assert json.loads(journal.with_suffix(".json").read_bytes()) == old_timing
        c.execute("pilot", approval=approval, http=api)
        assert len(api.calls) == 1
        assert verify(Path(publish(c)["path"]))["usage"] == accepted


def test_dispatch_error_preserves_paid_timing_and_response(local, hosted_work, monkeypatch):
    from study.hosted_campaign import ResponseCache
    from study.hosted_workspace import activate

    activate()
    api = Provider()

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted storage")

    with runner(local) as c:
        approval = c.preview()["approval"]
        with monkeypatch.context() as patch:
            patch.setattr(ResponseCache, "put", fail)
            with pytest.raises(RuntimeError, match="interrupted storage"):
                c.execute("pilot", approval=approval, http=api)
        assert c.report()["totals"]["attempts"] == 1
        manifest, = c.timings.rglob("*.json")
        timing = json.loads(manifest.read_bytes())["stages"]
        assert sum(row["observations"] for row in timing if row["stage"] == "api_request") == 1
        c.execute("pilot", approval=approval, http=api)
        assert len(api.calls) == 1 and c.report()["totals"]["completed"] == 1


def test_archive_retries_transient_lock_and_preserves_permanently_blocked_stage(local, hosted_work, monkeypatch):
    import os

    from decisionlift.core.utils.files import ReplacementBlocked
    from study.hosted_archive import publish, verify
    from study.hosted_workspace import activate

    activate()
    with runner(local) as c:
        c.execute("pilot", approval=c.preview()["approval"], http=Provider())
        first = publish(c)
        target = Path(first["path"])
        replace, attempts = os.replace, []

        def locked(src, dst):
            if Path(dst) == target:
                attempts.append(Path(src))
                if len(attempts) != 2:
                    raise PermissionError("locked")
            return replace(src, dst)

        monkeypatch.setattr("decisionlift.core.utils.files.time.sleep", lambda _: None)
        monkeypatch.setattr(os, "replace", locked)
        write_json(c.root / "audit.json", {"round": 1})
        saved = publish(c, prior_sha=first["sha256"])
        assert len(attempts) == 2 and file_sha256(target) == saved["sha256"]
        write_json(c.root / "audit.json", {"round": 2})
        with pytest.raises(ReplacementBlocked) as exc:
            publish(c, prior_sha=saved["sha256"])
        assert file_sha256(target) == saved["sha256"]
        assert str(attempts[-1]) in str(exc.value)
        assert verify(attempts[-1])["usage"] == c.report()


def test_checkpoint_preserves_only_release_bound_historical_timings(local, hosted_work, monkeypatch):
    from study.hosted_archive import publish, verify
    from study.hosted_campaign import timing_journal
    from study.hosted_workspace import activate

    activate()
    with runner(local) as c:
        # Simulate the single-use journal of an older hosted pilot and a
        # similarly named synthetic run that must never enter this release.
        pilot, other = (timing_journal(c.model.name) for _ in range(2))
        other.record("api_request", seconds=0.1, dataset_id="synthetic")
        other.write_summary()
        with monkeypatch.context() as patch:
            patch.setattr(c, "journal", lambda *a, **k: pilot)
            c.execute("pilot", approval=c.preview()["approval"], http=Provider())
        result = publish(c)
        assert result["timed_api_requests"] == result["attempts"] == 1
        members = verify(Path(result["path"]))["files"]
        legacy = {key: info for key, info in members.items() if key.startswith("timings/history/")}
        assert len(legacy) == 2 and all(pilot.run_id in key for key in legacy)
        assert all(other.run_id not in key for key in members)
        summary = paths.manifests_dir("feature_creation") / "timings" / pilot.path.with_suffix(".json").name

        # A restore supplies both under Project Work. Old absolute paths in
        # the log remain historical evidence even when the source has moved.
        for path in (pilot.path, summary):
            name, = (key for key, meta in legacy.items() if meta["sha256"] == file_sha256(path))
            restored = hosted_work / "campaigns" / name
            restored.parent.mkdir(exist_ok=True, parents=True)
            path.rename(restored)
        newer = publish(c, prior_sha=result["sha256"])
        assert newer["timed_api_requests"] == 1
        restored.write_text("{}", encoding="utf-8")
        with pytest.raises((KeyError, ValueError)):
            publish(c, prior_sha=newer["sha256"])
        assert file_sha256(Path(newer["path"])) == newer["sha256"]


def test_checkpoint_rejects_misdirected_historical_timing(local, hosted_work):
    from decisionlift.api import append_event
    from study.hosted_archive import publish
    from study.hosted_workspace import activate

    activate()
    with runner(local) as c:
        c.execute("pilot", approval=c.preview()["approval"], http=Provider())
        attempted = dict(run_id="../unrelated", context={}, database="irrelevant", name=c.model.name, stages=[])
        append_event(c.root / "dispatch.log", "dispatch_finished", timing=attempted)
        with pytest.raises(ValueError, match="historical timing identity"):
            publish(c)


def test_checkpoint_rejects_an_edited_answer_even_when_totals_match(local, hosted_work):
    from study.hosted_archive import publish
    from study.hosted_workspace import activate

    activate()
    with runner(local) as c:
        approval = c.preview()["approval"]
        c.execute("pilot", approval=approval, http=Provider())
        initial = publish(c)
        with closing(sqlite3.connect(c.store(local[0]))) as db, db:
            cursor = db.execute("UPDATE responses SET response_json='{}'")
            assert cursor.rowcount == 1
        with pytest.raises(ValueError, match="original hosted reply"):
            publish(c, prior_sha=initial["sha256"])
        assert file_sha256(Path(initial["path"])) == initial["sha256"]


def test_repeated_publication_preserves_the_file_when_no_answers_change(local, hosted_work, monkeypatch):
    from study import hosted_archive
    from study.hosted_workspace import activate

    activate()
    with runner(local) as c:
        c.execute("pilot", approval=c.preview()["approval"], http=Provider())
        initial = hosted_archive.publish(c)
        replace = Mock(side_effect=AssertionError("identical checkpoint rewritten"))
        monkeypatch.setattr(hosted_archive, "atomic_replace", replace)
        repeated = hosted_archive.publish(c, prior_sha=initial["sha256"])
        assert repeated == initial
        replace.assert_not_called()


def _continuation(tmp_path, c, *, reserved=None, amount=1):
    proof = tmp_path / "receipt.json"
    write_json(proof, {"confirmed": True})
    path = tmp_path / "review.json"
    write_json(path, dict(
        stage="hosted_continuation", accepted=True, reviewed_by="offline fixture",
        evidence=[dict(path=proof.name, sha256=file_sha256(proof))],
        provider=c.model.name, campaign_approval=digest(c.review),
        original_limit_usd=c.limits.dataset_budget_usd, total_grant_usd=amount,
        provider_hard_stop=True, reserved_datasets=reserved or {},
    ))
    return path


@pytest.mark.parametrize("event", [
    "disconnect", "connect_error", "connect_timeout", "timeout", "read_timeout", "read_error",
    "refused", "gateway", "overload", "interrupted",
])
def test_continue_other_rows_does_not_buy_an_interrupted_or_refused_request_twice(
    local, tmp_path, monkeypatch, event
):
    from study.hosted_continuation import UnavailableHolds, reservation_snapshot
    from study.hosted_queue import DatasetApproval, run_to_completion

    monkeypatch.setenv("DECISIONLIFT_LUNA_API_KEY", "fixture-key")
    if event in {"disconnect", "connect_error", "connect_timeout", "read_timeout", "read_error"}:
        httpx = pytest.importorskip("httpx")
    dataset = local[0]["dataset_id"]
    api, sent = Provider(), []
    count = local[0]["unique_inputs"]
    assert count > 3

    def request(method, url, headers, body):
        assert body not in sent
        sent.append(body)
        ans = {"name": QUESTION_ID, "type": "predicate", "probability": .81}
        if len(sent) == 2:
            if event == "connect_error":
                raise httpx.ConnectError("no connection")
            if event == "connect_timeout":
                raise httpx.ConnectTimeout("connection timed out")
            if event in {"timeout", "interrupted"}:
                raise TimeoutError("no response")
            if event == "disconnect":
                raise httpx.RemoteProtocolError("server disconnected")
            if event == "read_timeout":
                raise httpx.ReadTimeout("no response")
            if event == "read_error":
                raise httpx.ReadError("connection reset")
            if event == "gateway":
                return 502, {}, b"{}"
            if event == "overload":
                return 503, {}, b""
            ans = {"name": QUESTION_ID, "type": "refusal"}
        elif len(sent) == 3:
            if event == "overload":
                from decisionlift.models.decision.hosted.client import HostedAPIError

                raise HostedAPIError(529, incomplete_overload=True)
            if event == "read_timeout":
                raise httpx.ReadTimeout("late reply")
            if event == "read_error":
                raise httpx.ReadError("read interrupted")
            return 503, {}, b'{"error":{"code":"service_unavailable"}}'
        return 200, {}, json.dumps({
            "model": "gpt-6-luna", "usage": api.usage, "answers": [ans],
        }).encode()

    def run(c):
        monkeypatch.setattr(c.gate, "defer", lambda n: None)
        approval = c.preview(dataset)["approval"]
        scope = DatasetApproval(dataset, approval, approval)
        return run_to_completion(c, c, [scope], transport=lambda: api)

    api.request = request
    with runner(local, provider="luna", workers=1, review_scope="dataset") as base:
        with pytest.raises(RuntimeError, match="invalid_response|ambiguous"):
            run(base)
        assert len(sent) == 2
        store = base.store(local[0])
        usage = base.report()["datasets"][dataset]
        if event == "interrupted":
            with closing(sqlite3.connect(store)) as db:
                # Simulate termination before the worker recorded the timeout.
                db.execute("UPDATE extraction_jobs SET status='sending',error_type=NULL WHERE status='ambiguous'")
                key, = db.execute("SELECT request_key FROM extraction_jobs WHERE status='sending'").fetchone()
                db.commit()
            with pytest.raises(ValueError, match="fully reserved"):
                reservation_snapshot(store, usage, base.limits)
            with pytest.raises(ValueError, match="exact reserved"):
                reservation_snapshot(store, usage, base.limits, writers_stopped=True)
            snap = reservation_snapshot(store, usage, base.limits, expected={key}, writers_stopped=True)
        else:
            snap = reservation_snapshot(store, usage, base.limits)
        path = _continuation(tmp_path, base, reserved={dataset: snap})
        args = (base.review["plan"], base.model, base.limits, local)
        limited = Campaign(*args, continuation=path, holds=UnavailableHolds(1))
        resume = Campaign(*args, continuation=path, holds=UnavailableHolds(1, continue_unaffected=True))
        assert limited.preview(dataset)["approval"] != resume.preview(dataset)["approval"]
        with pytest.raises(ValueError, match="selected dataset"):
            run(limited)
        assert len(sent) == 2
        outcome = run(resume)
        assert not outcome["complete"]
        assert outcome["new"] == count - 3 and len(sent) == count
        assert outcome["totals"]["completed"] == count - 2
        held = 1 if event == "refused" else 2
        assert outcome["totals"]["unresolved"] == held
        assert outcome["totals"]["held_usd"] == pytest.approx(.0001 * held)
        assert outcome["totals"]["spent_usd"] == pytest.approx(.00005 * (count - held))
        assert resume.holds.count(dataset) == held
        assert resume.holds.missing(dataset) == 2
        with pytest.raises(ValueError, match="since review"):
            run(Campaign(*args, continuation=path, holds=UnavailableHolds(1, continue_unaffected=True)))
        assert len(sent) == count


@pytest.mark.parametrize("local", [2], indirect=True)
@pytest.mark.parametrize("isolate, conflict, stop", [
    (True, .81, False), (False, .81, True), (True, 3.99, True),
])
def test_score_isolation_requires_approval_metering_and_a_bounded_conflict(local, monkeypatch, isolate, conflict, stop):
    from study.hosted_continuation import UnavailableHolds, reservation_snapshot
    from study.hosted_queue import DatasetApproval, run_to_completion

    monkeypatch.setenv("TYPESAFE_API_KEY", "fixture-key")
    api = Provider()

    def request(method, url, headers, body):
        api.calls.append(body)
        wire = body if isinstance(body, dict) else json.loads(body)
        keys = [str(x) for x in range(9)]
        probabilities = [.49, .35, .13, .03, 0., 0., 0., 0., 0.]
        ans = dict(type="score", score=conflict if len(api.calls) == 2 else .70, confidence=.61,
                   legend=dict(zip(keys, wire["questions"][QUESTION_ID]["criteria"])),
                   probabilities=dict(zip(keys, probabilities)))
        reply = dict(model="jev-1.16.0", answers={QUESTION_ID: ans}, usage=dict(input_tokens=50, output_tokens=17))
        return 200, {}, json.dumps(reply).encode()

    api.request = request
    name = local[0]["dataset_id"]
    pin = dict(release="1.16.0", checked_on="2026-12-28")
    with runner(local, provider="jev_116", pin=pin, workers=1, review_scope="dataset") as base:
        with pytest.raises(ValueError, match="explicit continuation"):
            UnavailableHolds(1, isolate_score_conflicts=True)
        policy = UnavailableHolds(1, continue_unaffected=True, isolate_score_conflicts=isolate)
        args = (base.review["plan"], base.model, base.limits, local)
        c = Campaign(*args, holds=policy)
        approval = c.preview(name)["approval"]
        default = Campaign(*args, holds=UnavailableHolds(1, continue_unaffected=True))
        assert (default.preview(name)["approval"] != approval) == isolate
        scope = DatasetApproval(name, approval, approval)
        if stop:
            with pytest.raises(RuntimeError, match="invalid_response"):
                run_to_completion(c, c, [scope], transport=lambda: api)
            assert len(api.calls) == 2
            return
        out = run_to_completion(c, c, [scope], transport=lambda: api)
        count = local[0]["unique_inputs"]
        assert not out["complete"] and out["new"] == count - 1
        assert out["totals"]["spent_usd"] == pytest.approx(.00005 * count)
        assert not out["totals"]["unresolved"] and len(api.calls) == count
        assert policy.missing(name) == policy.excluded(name) == 1
        snap = policy.review(None)["reserved_datasets"][name]
        assert list(snap["excluded_scores"].values()) == ["jev-1.16.0"]
        store, usage = c.store(local[0]), c.report()["datasets"][name]
        with pytest.raises(ValueError, match="metered refusals"):
            reservation_snapshot(store, usage, c.limits)
        assert reservation_snapshot(store, usage, c.limits, excluded_scores=snap["excluded_scores"]) == snap
        with closing(sqlite3.connect(store)) as db:
            db.execute("UPDATE extraction_jobs SET input_tokens=49 WHERE status='invalid_response'")
            db.commit()
        with pytest.raises(ValueError, match="metered refusals"):
            reservation_snapshot(store, usage, c.limits, excluded_scores=snap["excluded_scores"])


def test_new_metered_refusal_stays_invalid_when_other_rows_are_processed(local, monkeypatch):
    from study.hosted_continuation import UnavailableHolds
    from study.hosted_queue import DatasetApproval, run_to_completion

    monkeypatch.setenv("DECISIONLIFT_LUNA_API_KEY", "fixture-key")
    api = Provider()

    def request(method, url, headers, body):
        api.calls.append(body)
        ans = {"name": QUESTION_ID, "type": "predicate", "probability": .81}
        if len(api.calls) == 2:
            ans = {"name": QUESTION_ID, "type": "refusal"}
        return 200, {}, json.dumps({
            "model": "gpt-6-luna", "usage": api.usage, "answers": [ans],
        }).encode()

    api.request = request
    name = local[0]["dataset_id"]
    with runner(local, provider="luna", workers=1, review_scope="dataset") as base:
        policy = UnavailableHolds(1, continue_unaffected=True)
        c = Campaign(base.review["plan"], base.model, base.limits, local, holds=policy)
        approval = c.preview(name)["approval"]
        scope = DatasetApproval(name, approval, approval)
        out = run_to_completion(c, c, [scope], transport=lambda: api)
        count = local[0]["unique_inputs"]
        assert not out["complete"] and out["new"] == count - 1
        assert policy.missing(name) == 1 and policy.count(name) == 0
        assert out["totals"]["spent_usd"] == pytest.approx(.00005 * count)
        receipt = digest(json.loads((c.root / "pilots" / (name + ".json")).read_bytes()))
        with pytest.raises(ValueError, match="Complete the reviewed dataset"):
            base.execute("materialize-dataset", dataset_id=name, approval=base.preview(name)["approval"],
                         pilot_receipt=receipt)
        assert len(api.calls) == count


def test_continuation_ring_fences_other_datasets_and_never_redispatches(local, tmp_path):
    from study.hosted_continuation import reservation_snapshot

    name, other = local[0]["dataset_id"], "second"
    panel = [*local, dict(local[0], dataset_id=other)]
    api = Provider()
    with runner(panel, credit_limit_usd=0.00024, review_scope="dataset") as c:
        with c.locked():
            c._bind()
        store = c.store(panel[1])
        with closing(sqlite3.connect(store)) as db:
            db.execute(
                "INSERT INTO extraction_jobs (request_key,request_json,status,attempts,reserved_usd,error_type) "
                "VALUES ('interruption','{}','ambiguous',1,0.0001,'HostedAPIError')"
            )
            db.commit()
        base = c.preview(name)["approval"]
        with pytest.raises(ValueError, match="outstanding"):
            c.execute("pilot", dataset_id=name, approval=base, http=api)
        saved = c.report()["datasets"][other]
        snapshot = reservation_snapshot(store, saved, c.limits)
        path = _continuation(tmp_path, c, reserved={other: snapshot}, amount=0.00024)
        scoped = Campaign(c.review["plan"], c.model, c.limits, panel, continuation=path)
        with pytest.raises(ValueError, match="approval"):
            scoped.execute("pilot", dataset_id=name, approval=base, http=api)
        with pytest.raises(ValueError, match="selected dataset"):
            scoped.execute("pilot", dataset_id=other, approval=scoped.preview(other)["approval"], http=api)
        assert not api.calls
        kwargs = dict(dataset_id=name, approval=scoped.preview(name)["approval"], http=api)
        pilot = scoped.execute("pilot", **kwargs)["pilot_receipt"]
        # The second request costs at most 0.0001. Only 0.00009 is unreserved now.
        with pytest.raises(RuntimeError, match="budget_stop"):
            scoped.execute("extract", pilot_receipt=pilot, first_n=2, **kwargs)
        assert len(api.calls) == 1
        assert c.report()["datasets"][other] == saved
        path = _continuation(tmp_path, c, reserved={other: snapshot}, amount=0.0005)
        funded = Campaign(c.review["plan"], c.model, c.limits, panel, continuation=path)
        kwargs["approval"] = funded.preview(name)["approval"]
        assert funded.panel_limit == 0.0005 and funded.limits == c.limits
        usage = funded.execute("extract", pilot_receipt=pilot, first_n=2, **kwargs)
        assert len(api.calls) == usage["completed"] == 2
        assert usage["unresolved"] == 1 and usage["held_usd"] == 0.0001
        assert c.report()["datasets"][other] == saved
        with closing(sqlite3.connect(store)) as db:
            db.execute("UPDATE extraction_jobs SET error_type='AccountCreditError'")
            db.commit()
        with pytest.raises(ValueError, match="fully reserved"):
            funded.execute("extract", pilot_receipt=pilot, first_n=3, **kwargs)
        assert len(api.calls) == 2


def test_offline_views_require_exact_review_of_holds_on_other_tables(local, tmp_path):
    from study.hosted_continuation import reservation_snapshot

    name, other = local[0]["dataset_id"], "second"
    panel = [*local, dict(local[0], dataset_id=other)]
    api = Provider()
    with runner(panel, review_scope="dataset") as c:
        args = dict(dataset_id=name, approval=c.preview(name)["approval"])
        pilot = c.execute("pilot", http=api, **args)["pilot_receipt"]
        args["pilot_receipt"] = pilot
        c.execute("extract", http=api, **args)
        store = c.store(panel[1])
        with closing(sqlite3.connect(store)) as db:
            db.execute(
                "INSERT INTO extraction_jobs (request_key,request_json,status,attempts,reserved_usd,error_type) "
                "VALUES ('interruption','{}','ambiguous',1,0.0001,'HostedAPIError')"
            )
            db.commit()
        before = c.report()
        with pytest.raises(ValueError, match="outstanding"):
            c.execute("materialize-dataset", **args)
        snap = reservation_snapshot(store, before["datasets"][other], c.limits)
        path = _continuation(tmp_path, c, reserved={other: snap}, amount=max(1, c.panel_limit))
        reviewed = Campaign(c.review["plan"], c.model, c.limits, panel, continuation=path)
        with pytest.raises(ValueError, match="approval"):
            reviewed.execute("materialize-dataset", **args)
        info = reviewed.preview(name)
        args["approval"] = info["approval"]
        assert set(reviewed.execute("materialize-dataset", **args)["views"]) == {"per_column", "joint"}
        assert c.report() == before and len(api.calls) == local[0]["unique_inputs"]
        with pytest.raises(ValueError, match="Continuations apply only"):
            reviewed.execute("materialize", approval=info["campaign_approval"])
        with pytest.raises(ValueError, match="outstanding"):
            c.execute("materialize", approval=info["campaign_approval"])
        assert not (c.root / "transfer.json").exists()
        with closing(sqlite3.connect(store)) as db:
            db.execute("UPDATE extraction_jobs SET request_key='swapped'")
            db.commit()
        with pytest.raises(ValueError, match="changed since review"):
            reviewed.execute("materialize-dataset", **args)
        assert not (c.root / "transfer.json").exists()


def test_only_a_reviewed_and_fully_paid_bad_score_can_be_excluded(local, tmp_path):
    import hashlib

    from study.hosted_continuation import (
        UnavailableHolds,
        check_reservations,
        reservation_snapshot,
    )

    with runner(local, review_scope="dataset") as c:
        with c.locked():
            c._bind()
        dataset = local[0]["dataset_id"]
        store = c.store(local[0])
        usage = dict(unresolved=0, held_usd=0.0)
        model = c.model.reported_model
        bad = dict(model=model, answers={"semantic": {"type": "score", "score": 1, "probabilities": {"0": 1}}},
                   usage=dict(input_tokens=50, output_tokens=5))
        raw = json.dumps(bad)
        sha = hashlib.sha256(raw.encode()).hexdigest()

        def snapshot(allowed):
            return reservation_snapshot(store, usage, c.limits, excluded_scores=allowed)

        with closing(sqlite3.connect(store)) as db:
            db.execute(
                "INSERT INTO extraction_jobs (request_key,request_json,status,attempts,spent_usd,error_type,"
                "raw_response_json,input_tokens,policy_sha256) "
                "VALUES ('bad','{}','invalid_response',1,0.00005,'ValueError',?,50,'policy')", (raw,),
            )
            db.commit()
            for unreviewed in [None, {"other": model}, {sha: "wrong"}]:
                with pytest.raises(ValueError, match="metered refusals"):
                    snapshot(unreviewed)
            with pytest.raises(ValueError, match="missing"):
                snapshot({sha: model, "extra": model})
            snap = snapshot({sha: model})
            assert not snap["count"] and snap["excluded_scores"] == {sha: model}
            path = _continuation(tmp_path, c, reserved={dataset: snap})
            holds = UnavailableHolds(1, continue_unaffected=True)
            served = Campaign(c.review["plan"], c.model, c.limits, local, continuation=path, holds=holds)
            holds.bind(served)
            prior = check_reservations(served, served.report(), dataset, served._continuation, resume=True)
            assert prior.keys == {"bad"} and not prior.refused
            assert holds.verify(store, dataset, usage, served.limits, prior) == 0
            assert holds.missing(dataset) == holds.excluded(dataset) == 1
            assert served.report()["datasets"][dataset]["completed"] == 0
            for field, altered in (("input_tokens", 51), ("spent_usd", 0), ("attempts", 2),
                                   ("raw_response_json", raw + " ")):
                db.execute(f"UPDATE extraction_jobs SET {field}=?", (altered,))
                db.commit()
                with pytest.raises(ValueError, match="metered refusals"):
                    snapshot({sha: model})
                db.execute("UPDATE extraction_jobs SET input_tokens=50, spent_usd=.00005, attempts=1, "
                           "raw_response_json=?", (raw,))
                db.commit()


def test_review_may_isolate_a_timeout_and_a_separate_paid_refusal(local):
    from study.hosted_continuation import reservation_snapshot

    with runner(local) as c:
        with c.locked():
            c._bind()
        store = c.store(local[0])
        usage = dict(unresolved=1, held_usd=0.0001)
        raw = dict(model="fixture", answers=[{"name": "semantic", "type": "refusal"}],
                   usage={"input_tokens": 50, "output_tokens": 0})
        with closing(sqlite3.connect(store)) as db:
            db.execute(
                "INSERT INTO extraction_jobs (request_key,request_json,status,attempts,reserved_usd,error_type) "
                "VALUES ('timeout','{}','ambiguous',1,0.0001,'HostedAPIError')"
            )
            db.commit()
            original = reservation_snapshot(store, usage, c.limits)
            db.execute(
                "INSERT INTO extraction_jobs (request_key,request_json,status,attempts,spent_usd,error_type,"
                "raw_response_json,input_tokens) VALUES ('refused','{}','invalid_response',1,0.00005,'ValueError',?,50)",
                (json.dumps(raw),),
            )
            db.commit()
            held = reservation_snapshot(store, usage, c.limits, expected={"timeout"})
            assert held["count"] == 1 and held["held_usd"] == usage["held_usd"]
            assert original["sha256"] != held["sha256"]
            with pytest.raises(ValueError, match="differ"):
                reservation_snapshot(store, usage, c.limits, expected={"refused"})
            for bad in [dict(raw, answers=[]), dict(raw, usage=dict(input_tokens=49, output_tokens=0)),
                        dict(raw, error="quota"), dict(raw, usage=dict(input_tokens=50, output_tokens=1))]:
                db.execute("UPDATE extraction_jobs SET raw_response_json=? WHERE request_key='refused'", (json.dumps(bad),))
                db.commit()
                with pytest.raises(ValueError, match="metered refusals"):
                    reservation_snapshot(store, usage, c.limits)


def test_continuation_binds_to_review_and_rechecks_evidence(local, tmp_path):
    api = Provider()
    name = local[0]["dataset_id"]
    with runner(local, review_scope="dataset") as c:
        path = _continuation(tmp_path, c, amount=2)
        backed = Campaign(c.review["plan"], c.model, c.limits, local, continuation=path)
        kwargs = dict(approval=backed.preview(name)["approval"], dataset_id=name, http=api)
        write_json(tmp_path / "receipt.json", {"confirmed": False})
        with pytest.raises(ValueError, match="evidence"):
            backed.execute("pilot", **kwargs)
        _continuation(tmp_path, c, amount=3)
        with pytest.raises(ValueError, match="Continuation changed"):
            backed.execute("pilot", **kwargs)
        with pytest.raises(ValueError, match="cumulative"):
            Campaign(c.review["plan"], c.model, c.limits, local,
                     continuation=_continuation(tmp_path, c, amount=False))
        assert not api.calls


def test_pooled_http_reuses_connection_and_never_retries_uncertain_posts(monkeypatch):
    httpx = pytest.importorskip("httpx")
    from decisionlift.api import pooled_hosted_transport

    backend = Mock()
    first = httpx.Response(307, headers={"Location": "https://other.invalid"}, content=b"")
    backend.handle_request.side_effect = [first, httpx.ReadTimeout("missing reply")]
    create = Mock(return_value=backend)
    monkeypatch.setattr(httpx, "HTTPTransport", create)
    with closing(pooled_hosted_transport(ipv4=True)) as http:
        for invalid in ("http://provider.invalid", "https://user@provider.invalid", "https:///empty"):
            with pytest.raises(ValueError):
                http.request("POST", invalid, {})
        status, headers, raw = http.request("POST", "https://provider.invalid/", {}, b"x")
        assert status == 307 and headers["location"] == "https://other.invalid" and raw == b""
        with pytest.raises(ValueError, match="one provider"):
            http.request("POST", "https://other.invalid/", {})
        with pytest.raises(httpx.ReadTimeout):
            http.request("POST", "https://provider.invalid/", {}, b"y")
    create.assert_called_once_with(trust_env=False, local_address="0.0.0.0", retries=2)
    assert backend.handle_request.call_count == 2
    backend.close.assert_called_once()


def test_luna_refusal_stays_charged_without_creating_a_feature_or_buying_it_twice(local, monkeypatch):
    class Refused(Provider):
        def request(self, method, url, headers, body):
            self.calls.append(body)
            return 200, {}, json.dumps({
                "model": "gpt-6-luna", "usage": self.usage,
                "answers": [{"name": QUESTION_ID, "type": "refusal"}],
            }).encode()

    monkeypatch.setenv("DECISIONLIFT_LUNA_API_KEY", "fixture-key")
    api = Refused()
    dataset = local[0]["dataset_id"]
    with runner(local, provider="luna", review_scope="dataset") as c:
        pin = c.preview(dataset)["approval"]
        for _ in range(2):
            with pytest.raises(RuntimeError, match="invalid_response"):
                c.execute("pilot", dataset_id=dataset, approval=pin, http=api)
        assert len(api.calls) == 1
        counts = c.report()["datasets"][dataset]
        assert counts["attempts"] == 1 and counts["input_tokens"] == 50
        assert counts["spent_usd"] == pytest.approx(50 / 1e6)
        assert counts["completed"] == counts["held_usd"] == 0
        assert not (c.root / "pilots" / (dataset + ".json")).exists()
        assert not (c.root / "transfer.json").exists()


def test_explicit_free_rate_rejections_back_off_without_charging_twice(local, monkeypatch):
    from dataclasses import replace

    from extensions.hosted_models import subq_snap

    # Synthetic route with the documented rate refusal, no network or sleeps.
    monkeypatch.setattr(subq_snap, "SPEC", replace(subq_snap.SPEC, retryable_statuses=frozenset({429})))
    api = Provider()
    received = []
    accepted = api.request

    def request(method, url, headers, body):
        received.append(body)
        if len(received) <= 3:
            return 429, {"retry-after": "5"}, b'{"error":{"code":"rate_limit_error"}}'
        return accepted(method, url, headers, body)

    api.request = request
    with runner(local) as c:
        delays = []
        monkeypatch.setattr(c.gate, "defer", delays.append)
        receipt = c.execute("pilot", approval=c.preview()["approval"], http=api)
        assert len(received) == 4 and len(set(received)) == 1
        assert delays == [5, 8, 16]
        assert receipt["totals"]["attempts"] == 4
        assert receipt["totals"]["input_tokens"] == 50 and receipt["totals"]["completed"] == 1
        assert receipt["totals"]["held_usd"] == 0
        assert receipt["totals"]["spent_usd"] == pytest.approx(.00005)


def test_window_uses_one_pilot_and_resumes_without_duplicate_calls(local):
    from study.hosted_queue import DatasetApproval, run_window

    api = Provider()
    name = local[0]["dataset_id"]
    with runner(local, review_scope="dataset") as c:
        signature = c.preview(name)["approval"]
        scope = DatasetApproval(name, signature, signature)
        with pytest.raises(ValueError, match="exactly once"):
            run_window(c, c, [scope, scope], max_new=2, transport=Provider)
        with pytest.raises(ValueError, match="approvals"):
            wrong = DatasetApproval(name, signature, "wrong")
            run_window(c, c, [wrong], max_new=1, transport=Provider)
        assert not api.calls
        partial = run_window(c, c, [scope], max_new=2, transport=lambda: api)
        assert not partial["complete"] and partial["new"] == len(api.calls) == 2
        n = local[0]["unique_inputs"]
        result = run_window(c, c, [scope], max_new=n + 2, transport=lambda: api)
        assert result["complete"] and result["new"] == n - 2
        last = run_window(c, c, [scope], max_new=1, transport=lambda: api)
        assert last["complete"] and not last["new"] and len(api.calls) == n


def test_queue_reuses_only_the_locked_final_check_and_rechecks_before_more_calls(local, monkeypatch):
    from study.hosted_queue import DatasetApproval, run_window

    api = Provider()
    name = local[0]["dataset_id"]
    with runner(local, review_scope="dataset") as c:
        approval = c.preview(name)["approval"]
        scope = DatasetApproval(name, approval, approval)
        first = c.execute("pilot", dataset_id=name, approval=approval, http=api)
        assert len(api.calls) == 1
        with pytest.raises(ValueError, match="Only extraction"):
            c.execute("pilot", dataset_id=name, approval=approval, http=api, return_report=True)
        checks = []
        report = c.report

        def observe():
            snapshot = report()
            checks.append((len(api.calls), snapshot["totals"]))
            return snapshot

        monkeypatch.setattr(c, "report", observe)
        result = run_window(c, c, [scope], max_new=1, transport=lambda: api)
        # One initial queue check, a fresh check before spending, one final scan.
        assert [calls for calls, _ in checks] == [1, 1, 2]
        assert result["totals"] == checks[-1][1] == report()["totals"]
        assert first["totals"]["completed"] == 1 and result["new"] == 1

        # A previous good report cannot authorise the next request.
        usage = c.root / "usage.json"
        saved = json.loads(usage.read_bytes())
        saved["datasets"][name]["completed"] += 1
        usage.write_text(json.dumps(saved), encoding="utf-8")
        with pytest.raises(ValueError, match="latest usage receipt"):
            run_window(c, c, [scope], max_new=1, transport=lambda: api)
        assert len(api.calls) == 2


@pytest.mark.parametrize("unavailable", [502, 503, 504])
def test_single_unavailable_reply_preserves_charge_and_continues_other_inputs(local, monkeypatch, unavailable):
    from study.hosted_continuation import UnavailableHolds
    from study.hosted_queue import DatasetApproval, run_to_completion, run_window

    api = Provider()
    calls = []
    accepted = api.request

    def request(method, url, headers, body):
        calls.append(body)
        if len(calls) == 2:
            return unavailable, {}, b'{"error":{"code":"service_unavailable"}}'
        return accepted(method, url, headers, body)

    api.request = request
    one = local[0]["dataset_id"]
    panel = [*local, dict(local[0], dataset_id="second")]
    with runner(panel, review_scope="dataset", workers=1) as base:
        holds = UnavailableHolds(1)
        plan = base.review["plan"]
        c = Campaign(plan, base.model, base.limits, panel, holds=holds)
        delays = []
        monkeypatch.setattr(c.gate, "defer", delays.append)
        steps = []
        for dataset in (one, "second"):
            approval = c.preview(dataset)["approval"]
            assert approval != base.preview(dataset)["approval"]
            steps.append(DatasetApproval(dataset, approval, approval))
        with pytest.raises(ValueError, match="outage policy"):
            run_window(c, c, steps, max_new=2, transport=lambda: api)
        receipt = run_to_completion(c, c, steps, transport=lambda: api)
        assert not receipt["complete"] and receipt["new"] == len(calls) - 1
        assert delays == [10]
        assert len(calls) == local[0]["unique_inputs"] * 2
        report = c.report()
        assert report["totals"]["held_usd"] == pytest.approx(.0001)
        assert report["totals"]["spent_usd"] == pytest.approx(.00005 * (len(calls) - 1))
        assert report["datasets"][one]["unresolved"] == 1
        assert report["datasets"]["second"]["completed"] == local[0]["unique_inputs"]
        with pytest.raises(ValueError, match="selected dataset"):
            run_to_completion(c, c, steps, transport=lambda: api)
        with pytest.raises(ValueError, match="outstanding"):
            proof = digest(json.loads((c.root / "pilots" / "second.json").read_bytes()))
            base.execute("extract", dataset_id="second", approval=base.preview("second")["approval"],
                         pilot_receipt=proof, http=api)
        assert len(calls) == local[0]["unique_inputs"] * 2


@pytest.mark.parametrize("event", ["pilot", "other_status", "too_many", "wrong_hash"])
def test_holds_never_clear_unreviewed_or_excess_failures(local, event, monkeypatch):
    from study.hosted_continuation import UnavailableHolds
    from study.hosted_queue import DatasetApproval, run_to_completion

    api = Provider()
    calls = []
    accepted = api.request

    def request(method, url, headers, body):
        calls.append(body)
        if len(calls) == 1 and event != "pilot":
            return accepted(method, url, headers, body)
        return (500 if event == "other_status" else 503), {}, b"{}"

    api.request = request
    with runner(local, review_scope="dataset", workers=1) as base:
        holds = UnavailableHolds(1)
        c = Campaign(base.review["plan"], base.model, base.limits, local, holds=holds)
        monkeypatch.setattr(c.gate, "defer", lambda n: None)
        approval = c.preview(local[0]["dataset_id"])["approval"]
        scope = DatasetApproval(local[0]["dataset_id"], approval, approval)
        if event == "wrong_hash":
            scope = DatasetApproval(scope.dataset_id, base.preview(scope.dataset_id)["approval"], approval)
            with pytest.raises(ValueError, match="approvals"):
                run_to_completion(c, c, [scope], transport=lambda: api)
            assert not calls
            return
        with pytest.raises(RuntimeError, match="ambiguous"):
            run_to_completion(c, c, [scope], transport=lambda: api)
        assert len(calls) == {"pilot": 1, "other_status": 2, "too_many": 3}[event]
        assert c.report()["totals"]["unresolved"] == (2 if event == "too_many" else 1)


def test_continuous_queue_resumes_one_signed_panel_and_stops_at_its_end(local):
    from study.hosted_queue import DatasetApproval, run_to_completion, run_window

    api = Provider()
    with runner(local, review_scope="dataset") as c:
        name = local[0]["dataset_id"]
        approval = c.preview(name)["approval"]
        scope = DatasetApproval(name, approval, approval)
        with pytest.raises(ValueError, match="positive window"):
            run_window(c, c, [scope], max_new=None, transport=lambda: api)
        with pytest.raises(ValueError, match="exactly once"):
            run_to_completion(c, c, [], transport=lambda: api)
        assert not api.calls
        partial = run_window(c, c, [scope], max_new=1, transport=lambda: api)
        assert partial["new"] == len(api.calls) == 1
        result = run_to_completion(c, c, iter([scope]), transport=lambda: api)
        assert result["complete"] and result["new"] == local[0]["unique_inputs"] - 1
        assert run_to_completion(c, c, [scope], transport=lambda: api)["new"] == 0
        assert len(api.calls) == local[0]["unique_inputs"]
        assert c.report()["datasets"][name]["completed"] == len(api.calls)


def test_gateway_price_must_match_the_reviewed_plan(local):
    with runner(local, provider="gemini_decision_2_openrouter", input_usd_per_million=0.1):
        pass
    for overrides in [dict(input_usd_per_million=0.01), dict(input_usd_per_million=0.1, free_tier=True)]:
        with pytest.raises(ValueError, match="routed input tariff"), runner(
            local, provider="gemini_decision_2_openrouter", **overrides
        ):
            pass
    with pytest.raises(ValueError, match="free-tier plan"), runner(local, provider="pplx_decider_13_free"):
        pass
    with runner(local, provider="pplx_decider_13_free", free_tier=True):
        pass


def test_window_counts_gaps_before_a_later_paid_reply(local, monkeypatch):
    from study import hosted_campaign
    from study.hosted_queue import DatasetApproval, run_window

    api = Provider()
    name = local[0]["dataset_id"]
    with runner(local, review_scope="dataset") as c:
        signature = c.preview(name)["approval"]
        scope = DatasetApproval(name, signature, signature)
        original = hosted_campaign._requests
        requests = list(original(local[0], c.settings, first_only=False))
        assert len(requests) >= 4
        pilot = c.execute("pilot", dataset_id=name, approval=signature, http=api)
        # Reproduce a paid fourth answer arriving before answers two and three.
        with monkeypatch.context() as patch:
            def out_of_order(item, settings, *, first_only):
                yield requests[0]
                if not first_only:
                    yield requests[3]

            patch.setattr(hosted_campaign, "_requests", out_of_order)
            c.execute("extract", dataset_id=name, approval=signature,
                      pilot_receipt=pilot["pilot_receipt"], first_n=2, http=api)
        assert len(api.calls) == 2
        for expected in [3, 4]:
            result = run_window(c, c, [scope], max_new=1, transport=lambda: api)
            assert result["new"] == 1
            assert len(api.calls) == result["totals"]["completed"] == expected
        with pytest.raises(ValueError, match="without a prefix"):
            c.execute("extract", dataset_id=name, approval=signature, first_n=1, through=2, http=api)
        assert len(api.calls) == 4


def test_handoff_inherits_a_server_backoff_in_either_direction(local):
    from study.hosted_queue import _handoff

    with runner(local, review_scope="dataset") as pilot:
        fast = Campaign(pilot.review["plan"], pilot.model, pilot.limits, local)
        pilot.gate.clock, fast.gate.clock = lambda: 10, lambda: 100
        fast.gate.defer(60)
        _handoff(fast, pilot)
        assert pilot.gate.next_start == 70
        pilot.gate.defer(90)
        _handoff(pilot, fast)
        assert fast.gate.next_start == 190


def test_window_paces_the_first_request_after_a_separate_pilot(local, monkeypatch):
    from study.hosted_queue import DatasetApproval, run_window

    name = local[0]["dataset_id"]
    with runner(local, review_scope="dataset") as c:
        pace = dict(workers=1, requests_per_second=100, checked_on="2026-01-02",
                    source="https://example.org/account")
        fast = Campaign(c.review["plan"], c.model, c.limits, local, pacing=pace)
        wait = Mock(wraps=fast.gate.defer)
        monkeypatch.setattr(fast.gate, "defer", wait)
        scope = DatasetApproval(name, c.preview(name)["approval"], fast.preview(name)["approval"])
        assert run_window(c, fast, [scope], max_new=2, transport=Provider)["new"] == 2
        wait.assert_called_once_with(c.gate.interval)
