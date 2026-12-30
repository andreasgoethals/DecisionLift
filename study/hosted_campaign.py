"""Run one reviewed hosted decision model locally. The default action is offline."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime
from itertools import islice
from pathlib import Path

from decisionlift.api import (
    append_event,
    digest,
    file_lock,
    hosted_release,
    hosted_transport,
    hosted_usage,
    materialize_views,
    paths,
    pooled_hosted_transport,
    recover_rollback,
    timing_journal,
    write_json,
)
from decisionlift.features.extraction.extraction import DatasetExtractor, ExtractionLimits, RateGate
from decisionlift.features.extraction.hosted import iter_prepared_inputs, prepared_request
from decisionlift.features.extraction.spending import policy_settings, register_policy
from decisionlift.features.extraction.token_audit import selected_inputs
from decisionlift.features.questions.templates import TEMPLATE_VERSION
from decisionlift.features.stores.cache import ResponseCache
from study.hosted_continuation import (
    UnavailableHolds,
    check_reservations,
    read_continuation,
    unaffected,
)
from study.hosted_workspace import archive_path, archived_usage

_OK = {"completed", "cache_hit", "recovered_response"}
_REPLAYS = ("replay-pilot", "replay", "meaning-pilot", "meaning")
_MEANING = ("meaning-pilot", "meaning")
_FIELDS = {
    "provider", "pin", "price_checked_on", "price_source", "input_usd_per_million",
    "output_usd_per_million", "credit_limit_usd", "max_billed_input_tokens",
    "max_request_bytes", "requests_per_second", "tokens_per_second", "workers",
    "terms_and_inputs_reviewed", "provider_hard_stop", "expires_on",
}


# Scoped to run_replays. A standalone report and all changing replay ledgers
# always use a fresh audit. A new run always starts with an empty snapshot.
_primary_reader = ContextVar("decisionlift_primary_reader", default=None)


@contextmanager
def _fixed_primary_usage():
    """Keep completed primary ledgers read-locked while A2 writes to separate databases."""
    with ExitStack() as locks:
        checked = {}

        def read(path, dataset_id, limits, *, releases):
            def identity():
                current = path.stat()
                return current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns

            key = path, dataset_id, limits
            if key not in checked:
                if not path.is_file() or path.resolve(strict=True) != path:
                    raise ValueError("Restore the original primary ledger before replay")
                before = identity()
                db = locks.enter_context(closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)))
                db.execute("BEGIN")
                db.execute("SELECT name FROM sqlite_schema LIMIT 1").fetchone()
                # A rollback-mode SHARED lock prevents commits until this context ends.
                # WAL would allow a concurrent writer to publish a new balance.
                if db.execute("PRAGMA journal_mode").fetchone()[0] not in {"delete", "truncate", "persist"}:
                    raise ValueError("Use the original rollback-mode primary ledger for A2")
                models = {}
                counts = hosted_usage(path, dataset_id, limits, releases=models)
                checked[key] = db, before, counts, models
            db, original, counts, models = checked[key]
            if not db.in_transaction or path.resolve(strict=True) != path or identity() != original:
                raise ValueError("Primary ledger changed during replay. Verify the campaign before resuming")
            for version, count in models.items():
                releases[version] = releases.get(version, 0) + count
            return dict(counts)

        token = _primary_reader.set(read)
        try:
            yield
        finally:
            _primary_reader.reset(token)


def _expiry(value):
    """Only explicit provider confirmation can replace an end date."""
    if value == "no_expiry":
        return None
    if not isinstance(value, str):
        raise ValueError("Confirm the grant expiry date or explicit no_expiry status")
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError("Use YYYY-MM-DD for grant expiry")
    return result


def read_plan(plan):
    """Only explicit publisher routes. Credentials and arbitrary endpoints have no place here."""
    if not isinstance(plan, dict) or set(plan) - {"provider_enforced_tokens", "review_scope", "free_tier"} != _FIELDS:
        raise ValueError("Missing or unexpected hosted campaign fields")
    if plan.get("review_scope", "panel") not in ("dataset", "panel"):
        raise ValueError("Invalid input review scope")
    if type(plan.get("provider_enforced_tokens", False)) is not bool:
        raise ValueError("Token pacing must be an explicit boolean")
    if type(plan.get("free_tier", False)) is not bool:
        raise ValueError("Free tier must be explicitly confirmed")
    if not isinstance(plan["pin"], dict):
        raise ValueError("A hosted release pin must be a mapping")
    checked = plan["price_checked_on"]
    if not isinstance(checked, str) or date.fromisoformat(checked).isoformat() != checked:
        raise ValueError("Use YYYY-MM-DD for price verification")
    name = plan["provider"]
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("Invalid provider name")
    spec = importlib.import_module("extensions.hosted_models." + name).SPEC
    model = spec.pin(**plan["pin"])
    # Do not let a grant run at a lower ledger price than the one the route accepts.
    rate = getattr(spec, "max_input_rate", None)
    if rate is not None:
        if rate == 0 and not plan.get("free_tier"):
            raise ValueError("A zero-cost route needs an explicit free-tier plan")
        if rate != 0 and (plan.get("free_tier") or plan["input_usd_per_million"] != rate):
            raise ValueError("The funded plan must match the routed input tariff")
    if model.name != name:
        raise ValueError("Hosted route does not match the plan")
    today = datetime.now(UTC).date()
    if any(date.fromisoformat(d) > today for d in [model.checked_on, plan["price_checked_on"]]):
        raise ValueError("A verification date is in the future")
    _expiry(plan["expires_on"])
    if not isinstance(plan["price_source"], str) or not re.fullmatch(r"https://[^\s?#@]+", plan["price_source"]):
        raise ValueError("Expected a published price source")
    if type(plan["output_usd_per_million"]) not in (int, float) or plan["output_usd_per_million"] != 0:
        raise ValueError("This runner supports only verified input-only tariffs")
    limits = ExtractionLimits(plan["credit_limit_usd"], plan["input_usd_per_million"],
                              plan["max_billed_input_tokens"], plan["requests_per_second"],
                              plan["tokens_per_second"], workers=plan["workers"])
    # Retry only explicit, unbilled rate/capacity refusals identified by the route.
    # Short bursts on shared endpoints can last longer than three rapid attempts.
    # The ledger counts attempts across restarts. A quota pause, billing conflict
    # or missing reply still stops immediately.
    if getattr(spec, "retryable_statuses", None):
        limits = replace(limits, max_attempts=8, backoff_initial_seconds=4.0)
    model.body_limit(plan["max_request_bytes"])
    return model, limits


def _requests(item, settings, *, first_only):
    with closing(iter_prepared_inputs(
        Path(item["path"]), input_set_id=item["input_set_id"],
        input_numbers=[0] if first_only and item["unique_inputs"] else None,
    )) as rows:
        for record in rows:
            yield prepared_request(record, settings=settings, provenance={"dataset_id": item["dataset_id"]})


def _up_to_total(stream, store, target):
    """Stop when the reviewed number of distinct answers is within reach.

    A previous parallel extraction can leave a gap before a completed response.
    Counting a prefix as if it were the same number of *new* calls would pay for
    extra requests while filling that gap. Snapshot only keys under the ledger lock.
    """
    with closing(sqlite3.connect(store.as_uri() + "?mode=ro", uri=True)) as db:
        known = {bytes.fromhex(k) for k, in db.execute(
            "SELECT request_key FROM extraction_jobs WHERE status = 'completed'"
        )}
    if len(known) >= target:
        raise ValueError("The reviewed completion target is already reached")
    for request in stream:
        known.add(bytes.fromhex(request.cache_key))
        yield request
        if len(known) == target:
            return


def totals(rows):
    summary = {}
    for row in rows:
        for key, value in row.items():
            summary[key] = summary.get(key, 0) + value
    return summary


class GrantGate(RateGate):
    def __init__(self, limits, expires_on, *, provider_enforced_tokens=False):
        super().__init__(limits, provider_enforced_tokens=provider_enforced_tokens)
        self.expiry = _expiry(expires_on)

    def expired(self):
        return self.expiry is not None and datetime.now(UTC).date() >= self.expiry

    def acquire(self, *, stopped=None):
        super().acquire(stopped=stopped)
        if self.expired():
            raise ValueError("Credit window closed during the run")


def _reviewed_pacing(limits, plan, pacing):
    """Only the request rate and worker count may change. The grant, tariff and token bound stay frozen."""
    if (plan.get("review_scope") != "dataset" or not isinstance(pacing, dict)
            or set(pacing) != {"workers", "requests_per_second", "source", "checked_on"}):
        raise ValueError("A pacing review requires one dataset, worker count, request rate, source and date")
    checked = pacing["checked_on"]
    if (not isinstance(checked, str) or date.fromisoformat(checked).isoformat() != checked
            or not plan["price_checked_on"] <= checked <= datetime.now(UTC).date().isoformat()
            or not isinstance(pacing["source"], str)
            or not re.fullmatch(r"https://[^\s?#@]+", pacing["source"])):
        raise ValueError("Verify the current pacing date and provider limits URL")
    return replace(limits, workers=pacing["workers"], requests_per_second=pacing["requests_per_second"])


def _check_saved_answers(path, expected):
    """Match every cached answer to its paid ledger row before building either view."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        total, matched = db.execute(
            "SELECT count(*), count(CASE WHEN j.status='completed' AND j.reserved_usd=0 "
            "AND r.response_json=j.raw_response_json THEN 1 END) "
            "FROM responses AS r LEFT JOIN extraction_jobs AS j USING (request_key) "
            "WHERE r.kind='verified_response'"
        ).fetchone()
    if total != expected or matched != total:
        raise ValueError(f"{path.stem}: missing verified response or mismatch with the original hosted reply")


class Campaign:
    """One local ledger per dataset and paid request identity. Never spend on a cluster."""

    def __init__(self, plan, model, limits, panel, *, pacing=None, continuation=None, holds=None):
        plan, panel = deepcopy(plan), deepcopy(panel)
        expected, reviewed_limits = read_plan(plan)
        self._route = self._route_identity(expected)
        if limits != reviewed_limits or self._route_identity(model) != self._route:
            raise ValueError("The model and spending limits must match the reviewed plan")
        if pacing is not None:
            limits = _reviewed_pacing(limits, plan, pacing)
        self._pacing = None if pacing is None else dict(pacing)
        self.model, self.limits, self.panel = model, limits, panel
        self.settings = dict(provider=model.name, model=model.model, version=model.revision,
                             template_version=TEMPLATE_VERSION, api_mapping_version=model.api_mapping_version,
                             request_configuration={})
        self.pin = {key: self.settings[key] for key in ("provider", "model", "version")}
        if model.request_only:
            self.pin.update(identity="request_only", transferable=False)
        self.account_basis = {}
        if plan.get("free_tier"):
            # Keep positive list-price reservations, even on an account with no billing.
            self.account_basis.update(cost_basis="list_price_equivalent", account_input_usd_per_million=0)
        self.review = dict(plan=plan, settings=self.settings, inputs=[
            {k: item[k] for k in ("dataset_id", "input_set_id", "input_file_sha256", "unique_inputs")}
            for item in panel
        ])
        if not panel or len({i["dataset_id"] for i in panel}) != len(panel):
            raise ValueError("Expected a nonempty panel of distinct datasets")
        self._binding = digest(self.review)
        self._continuation_path = continuation
        self._continuation = self._read_continuation()
        self._continuation_digest = digest(self._continuation) if self._continuation else None
        base, self.timings = paths.hosted_paths(request_only=model.request_only)
        expected = base / model.name / digest(self.settings)
        self.root = paths.require_project_output(expected)
        if self.root != expected:
            raise ValueError("Hosted campaign storage must not use links")
        self.holds = holds
        if holds is not None:
            if type(holds) is not UnavailableHolds:
                raise ValueError("Use a bounded service hold policy")
            holds.bind(self)
        self.validate = model.body_limit(plan["max_request_bytes"])
        self.gate = GrantGate(limits, plan["expires_on"],
                              provider_enforced_tokens=plan.get("provider_enforced_tokens", False))

    def _read_continuation(self):
        if self._continuation_path is None:
            return None
        return read_continuation(self._continuation_path, self.review)

    def _checked_continuation(self):
        if self._continuation_digest is None:
            return None
        review = self._read_continuation()
        if digest(review) != self._continuation_digest or self._continuation != review:
            raise ValueError("Continuation changed since review")
        return review

    @property
    def panel_limit(self):
        if self._continuation is None:
            return self.limits.dataset_budget_usd
        return self._continuation["total_grant_usd"]

    @staticmethod
    def _route_identity(model):
        return (model.name, model.model, model.revision, model.api_mapping_version, model.request_only,
                model.reported_model, model.checked_on, model.probability_decimals, model.precision_evidence,
                model.spec, model.endpoint, model.deployment, model.credentials)

    def store(self, item, group="stores"):
        return self.root / group / (paths.output_component(item["dataset_id"]) + ".sqlite3")

    def _scope(self, dataset_id):
        """Keep all ledgers under one grant, but authorize just the selected inputs."""
        if self.review["plan"].get("review_scope") != "dataset":
            if dataset_id is not None:
                raise ValueError("This plan requires full-panel review")
            return self.panel, digest(self.review)
        selected = [item for item in self.panel if item["dataset_id"] == dataset_id]
        if len(selected) != 1:
            raise ValueError("Select exactly one dataset for review")
        scope = {"review": digest(self.review), "dataset_id": dataset_id}
        if self._pacing is not None:
            scope["pacing"] = self._pacing
        if self._continuation_digest:
            scope["continuation"] = self._continuation_digest
        if self.holds is not None:
            scope.update(self.holds.options)
        return selected, digest(scope)

    def preview(self, dataset_id=None):
        scope, approval = self._scope(dataset_id)
        kinds = set()
        for item in scope:
            for request in _requests(item, self.settings, first_only=True):
                self.validate(request)
                kinds.add(json.loads(request.payload_json)["question"]["kind"])
        n = sum(bool(i["unique_inputs"]) for i in scope)
        options = {"pacing": dict(self._pacing)} if self._pacing is not None else {}
        if self._continuation_digest:
            options.update(continuation=self._continuation_digest, panel_limit_usd=self.panel_limit)
        if self.holds is not None:
            options.update(self.holds.options)
        return dict(**self.pin, **self.account_basis, **options, root=str(self.root), approval=approval,
                    dataset_id=dataset_id, minimum_interval_seconds=self.gate.interval,
                    campaign_approval=digest(self.review), datasets=len(scope),
                    distinct_inputs=sum(i["unique_inputs"] for i in scope),
                    pilot_requests=n, question_types=sorted(kinds),
                    pilot_reservation_usd=n * self.limits.max_billed_input_tokens
                    * self.limits.input_price_per_million / 1e6)

    def _ledgers(self):
        for group in ("stores", "replays"):
            for item in self.panel:
                yield group, item, self.store(item, group)

    def _review_path(self):
        path = self.root / "review.json"
        if self.timings is not None and not path.is_file():
            work = self.timings.parent
            migrated = json.loads((work / "activation.json").read_bytes())["files"]
            archive = archive_path(self.root)
            if path.relative_to(work).as_posix() in migrated or archive.exists():
                raise ValueError("Restore the missing release before resuming the campaign")
        # Newly created campaigns may have no archive or migration receipt.
        # A journal for this reviewed panel still proves that dispatch began.
        if not path.is_file() and any(
            self.journal(group, item).path.exists() for group, item, _ in self._ledgers()
        ):
            raise ValueError("Restore the missing release before resuming the campaign")
        return path

    def _prior_usage(self):
        for receipt in (self.root / "pilot.json", self.root / "usage.json", *self.root.glob("pilots/*.json")):
            if receipt.exists():
                yield json.loads(receipt.read_bytes())
        if self.timings is not None:
            checkpoint = archived_usage(self.root)
            if checkpoint is not None:
                yield checkpoint

    def report(self):
        rows = {"stores": {}, "replays": {}}
        releases = {}
        review = self._review_path()
        bound = review.is_file()
        # A concurrent dispatch may publish a newer receipt during this scan.
        prior_usage = list(self._prior_usage())
        if bound and json.loads(review.read_bytes()) != self.review:
            raise ValueError("Restore the original reviewed plan and prepared inputs")
        for group, item, path in self._ledgers():
            if bound and (not path.is_file() or path.is_symlink()):
                raise ValueError("Restore the missing campaign ledger before resuming")
            if not bound and path.exists():
                raise ValueError("Existing ledgers without a review require recovery")
            key = item["dataset_id"]
            reader = _primary_reader.get() if group == "stores" else None
            rows[group][key] = (reader or hosted_usage)(path, key, self.limits, releases=releases)
        # A restored, older database can look perfectly healthy by itself.
        # Neither the paid pilot nor later dispatches may disappear on resume.
        for saved in prior_usage:
            if not bound or saved.get("approval") != digest(self.review):
                raise ValueError("Restore the original reviewed plan and prepared inputs")
            for group, section in (("stores", "datasets"), ("replays", "replays")):
                for key, current in rows[group].items():
                    prior = saved[section][key]
                    if (any(current[k] < prior[k] for k in ("attempts", "completed", "input_tokens", "output_tokens"))
                            or current["spent_usd"] + 1e-10 < prior["spent_usd"]):
                        raise ValueError("Restore campaign ledgers matching the latest usage receipt")
        return dict(**self.pin, **self.account_basis, approval=digest(self.review), price={
            k: self.review["plan"][k] for k in ("price_source", "price_checked_on",
                                               "input_usd_per_million", "output_usd_per_million")
        }, datasets=rows["stores"], replays=rows["replays"],
            observed_releases=[dict(model=m, version=v, replies=n)
                               for (m, v), n in sorted(releases.items(), key=lambda entry: str(entry[0]))],
            totals=totals(v for group in rows.values() for v in group.values()))

    def _check_unused(self, store, item):
        """Recognize only an interrupted setup, before any dispatch or response."""
        if not store.is_file() or store.resolve() != store:
            raise ValueError("Missing or linked campaign ledger requires recovery")
        with closing(sqlite3.connect(store.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            names = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
            empty = {"responses", "origins", "failures", "extraction_jobs"}
            if (names - empty - {"dataset_identity", "extraction_policy", "extraction_policy_history"}
                    or "dataset_identity" not in names
                    or db.execute("SELECT dataset_id FROM dataset_identity").fetchall() != [(item["dataset_id"],)]
                    or any(db.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in empty & names)):
                raise ValueError("Existing ledgers without a review require recovery")
            if "extraction_policy" in names:
                row = db.execute("SELECT settings_json FROM extraction_policy WHERE id=1").fetchone()
                if row and json.loads(row[0]) != policy_settings(self.limits):
                    raise ValueError("Restore the original reviewed plan before continuing setup")

    def _bind(self):
        path = self._review_path()
        if path.exists():
            if json.loads(path.read_bytes()) != self.review:
                raise ValueError("Restore the original reviewed plan and prepared inputs")
        else:
            expected = {store: item for _, item, store in self._ledgers()}
            folders = {p.parent for p in expected}
            for entry in self.root.rglob("*"):
                if entry in expected:
                    self._check_unused(entry, expected[entry])
                elif entry.is_symlink() or entry.is_junction() or not (
                    entry.is_dir() and entry in folders or entry.is_file() and entry.suffix == ".lock"
                ):
                    raise ValueError("Existing receipts without a review require recovery")
            for store, item in expected.items():
                register_policy(ResponseCache(store, item["dataset_id"]), self.limits)
            write_json(path, self.review)

    @contextmanager
    def locked(self):
        """One provider writer, including recovery tools that take only a dataset lock."""
        if paths.on_cluster():
            raise ValueError("Hosted ledgers can only be updated locally")
        with file_lock(self.root.parent / "campaign.lock", timeout=1), ExitStack() as locks:
            if paths.hosted_paths(request_only=self.model.request_only) != (self.root.parents[1], self.timings):
                raise ValueError("Hosted workspace changed, reload the campaign")
            # Recovery uses the dataset lock. Hold all of them while calculating
            # and spending the shared balance, including the separate A2 stores.
            for _, _, path in self._ledgers():
                locks.enter_context(file_lock(path.with_suffix(".extraction.lock"), timeout=1))
            yield

    def _recover_ledgers(self):
        """Rollback is an SQLite operation only. No pending charge is released."""
        for _, _, path in self._ledgers():
            if path.resolve() != path or not path.is_file():
                raise ValueError("Restore the missing campaign ledger before resuming")
            recover_rollback(path)

    def journal(self, group, item, *, recover=False):
        phase = "feature_creation" if group == "stores" else "A2"
        scope = {"hosted_review": digest(self.review), "dataset_id": item["dataset_id"], "phase": phase}
        return timing_journal(self.model.name, phase=phase, run_id=digest(scope)[:32], context=scope,
                              resume=True, workspace=self.timings, recover=recover)

    def finalize_received(self, dataset_id):
        """Finish saved primary replies offline, including alongside unrelated unresolved charges."""
        if (self._route_identity(self.model) != self._route or digest(self.review) != self._binding
                or self._pacing is not None or self._continuation_digest or self.holds is not None):
            raise ValueError("Use the original reviewed plan without pacing or continuations")
        item = next((i for i in self.panel if i["dataset_id"] == dataset_id), None)
        if item is None:
            raise ValueError("Select one reviewed dataset")
        with self.locked():
            path = self._review_path()
            if not path.is_file() or path.is_symlink() or json.loads(path.read_bytes()) != self.review:
                raise ValueError("Restore the original reviewed plan and prepared inputs")
            self._recover_ledgers()
            before = self.report()
            store = self.store(item)
            with closing(sqlite3.connect(store.as_uri() + "?mode=ro", uri=True)) as db:
                pending = {key for key, in db.execute(
                    "SELECT request_key FROM extraction_jobs WHERE status='received' "
                    "AND raw_response_json IS NOT NULL AND reserved_usd=0"
                )}
            if not pending:
                return before
            # Reconstruct the exact paid inputs. No client, no API credentials and no available budget.
            saved = {}
            with closing(_requests(item, self.settings, first_only=False)) as requests:
                for req in requests:
                    if req.cache_key in pending:
                        saved[req.cache_key] = req
                        if len(saved) == len(pending):
                            break
            if saved.keys() != pending:
                raise ValueError("A received reply is outside the reviewed inputs")
            worker = self._extractor(None, item, 0)
            try:
                for req in saved.values():
                    if worker.evaluate(req) not in {"cache_hit", "recovered_response"}:
                        raise ValueError("Saved reply failed offline validation")
            finally:
                worker.timings.write_summary()
            report = self.report()
            counts = dict(before["totals"])
            counts["completed"] += len(saved)
            if any(not math.isclose(report["totals"][k], value, rel_tol=1e-12, abs_tol=1e-12)
                   for k, value in counts.items()):
                raise ValueError("Recheck recovered replies against the original metering")
            write_json(self.root / "usage.json", report)
            return report

    def _refresh_receipts(self):
        """Finish interrupted local bookkeeping without opening a client, even after expiry."""
        with self.locked():
            path = self._review_path()
            if not path.is_file() or path.is_symlink() or json.loads(path.read_bytes()) != self.review:
                raise ValueError("Restore the original reviewed plan and prepared inputs")
            self._recover_ledgers()
            report = self.report()  # Includes monotonic checks against prior receipts and the archive.
            if report["totals"]["unresolved"] or report["totals"]["held_usd"]:
                raise ValueError("Reconcile outstanding charges before refreshing receipts")
            for group, item, _ in self._ledgers():
                journal = self.journal(group, item, recover=True)
                if journal.path.exists():
                    journal.write_summary()
            write_json(self.root / "usage.json", report)
            return report

    def _extractor(self, client, item, available, *, replay=False, holds=None):
        group = "replays" if replay else "stores"
        cache = ResponseCache(self.store(item, group), item["dataset_id"])
        phase = "A2" if replay else "feature_creation"
        return DatasetExtractor(
            cache, client, self.limits, gate=self.gate, validate_context=self.validate,
            campaign_available_usd=available, phase=phase,
            defer_missing=holds.defer if holds else None, defer_refusal=holds.refusal if holds else None,
            defer_score_conflict=holds.score_conflict if holds else None,
            timings=self.journal(group, item, recover=True),
            log=self.root / "dispatch.log", fast_admission=True,
        )

    def _dispatch(self, client, item, *, pilot, available, first_n, through, skipped=()):
        dataset = item["dataset_id"]
        isolate = self.holds is not None and not pilot
        extractor = self._extractor(client, item, available, holds=self.holds if isolate else None)
        # This extractor is local to the dispatch. run() joins the workers even on errors.
        with (
            extractor.cache.threaded_session() as cache,
            closing(_requests(item, self.settings, first_only=pilot)) as stream,
        ):
            extractor.cache = cache
            if skipped:
                counts = extractor.run(unaffected(stream, skipped))
            elif through is not None and through < item["unique_inputs"]:
                counts = extractor.run(_up_to_total(stream, self.store(item), through))
            else:
                counts = extractor.run(stream if first_n is None else islice(stream, first_n))
        expected = min(1, item["unique_inputs"]) if pilot else (first_n or item["unique_inputs"])
        # A non-contiguous resume is checked by total completed, below, after draining workers.
        allowed = _OK | {"unavailable_held", "refusal_held", "score_held"} if isolate else _OK
        if counts.keys() - allowed or (through is None and sum(counts.values()) != expected):
            raise RuntimeError(f"Stopped on {dataset}. Check usage and reservations before retrying: {counts}")

    def _verify_grant(self):
        plan = self.review["plan"]
        if (plan["terms_and_inputs_reviewed"] is not True or plan["provider_hard_stop"] is not True
                or self.gate.expired()):
            raise ValueError("Verify input permissions, grant expiry and provider hard stop before dispatch")

    def _run(self, action, http, dataset_id, acceptance, first_n, through, cohort=None):
        replay = action in _REPLAYS
        pilot = action in {"pilot", "replay-pilot", "meaning-pilot"}
        report = self.report()
        if action in _MEANING:
            item = next(i for i in self.panel if i["dataset_id"] == dataset_id)
            if report["datasets"][dataset_id]["completed"] != item["unique_inputs"]:
                raise ValueError("Complete the selected feature set before running meaning reversals")
        rows = report["replays" if replay else "datasets"]
        fixed = totals(report["datasets" if replay else "replays"].values())
        review = self._checked_continuation()
        if review is not None:
            append_event(self.root / "dispatch.log", "reviewed_continuation", dataset_id=dataset_id,
                         continuation=self._continuation_digest, panel_limit_usd=self.panel_limit,
                         held_usd=report["totals"]["held_usd"])
        if self.holds is not None:
            self.holds.bind(self)
            review = self.holds.review(review)
        previous = None
        if review is not None:
            resume = action == "extract" and self.holds is not None and self.holds.may_resume(dataset_id)
            previous = check_reservations(self, report, dataset_id, review, resume=resume)
        elif report["totals"]["unresolved"] or report["totals"]["held_usd"]:
            raise ValueError("Reconcile all outstanding charges before sending more requests")
        with closing(self.model.backend.open_client(
            self.settings, allow_network=True, http=http, dispatch_scope=digest(self.settings),
        )) as client:
            client.authorize()
            for item in self.panel:
                dataset = item["dataset_id"]
                if dataset_id is not None and dataset != dataset_id:
                    continue
                other = totals(v for k, v in rows.items() if k != dataset)
                available = (self.panel_limit - fixed["spent_usd"] - fixed["held_usd"]
                             - other.get("spent_usd", 0) - other.get("held_usd", 0))
                if replay:
                    from decisionlift.evaluations.A import meaning_swap, robustness
                    from study.hosted_trials import HostedTrials

                    worker = self._extractor(client, item, available, replay=True)
                    trials = HostedTrials(self, item, pilot, worker, meaning=action in _MEANING)
                    try:
                        with paths.hosted_replay_workspace(), worker.cache.threaded_session() as cache:
                            worker.cache = cache
                            if action in _MEANING:
                                meaning_swap.run(dataset, self.model.name, pilot=pilot, client=trials,
                                                 cohort=cohort)
                            else:
                                robustness.run(dataset, self.model.name, pilot=pilot, client=trials,
                                               acceptance=acceptance)
                    finally:
                        worker.timings.write_summary()
                    return
                if self._pacing is not None:
                    append_event(self.root / "dispatch.log", "reviewed_pacing", dataset_id=dataset,
                                 approval=self._scope(dataset)[1], pacing=self._pacing, first_n=first_n, through=through)
                self._dispatch(client, item, pilot=pilot, available=available, first_n=first_n, through=through,
                               skipped=previous.keys if previous else ())
                rows[dataset] = hosted_usage(self.store(item), dataset, self.limits)
                held = missing = 0
                if self.holds is not None and not pilot:
                    held = self.holds.verify(self.store(item), dataset, rows[dataset], self.limits, previous)
                    missing = self.holds.missing(dataset)
                    if missing:
                        excluded = self.holds.excluded(dataset)
                        append_event(self.root / "dispatch.log", "deferred_unavailable", dataset_id=dataset,
                                     held=held, refused=missing - held - excluded, excluded_scores=excluded,
                                     held_usd=rows[dataset]["held_usd"],
                                     approval=self._scope(dataset)[1])
                if through is not None and rows[dataset]["completed"] + missing != through:
                    raise RuntimeError("The number of completed requests differs from the reviewed target")
                if rows[dataset]["unresolved"] != held:
                    raise ValueError("Unresolved charge after extraction")

    def _check_binding(self):
        if self._route_identity(self.model) != self._route or digest(self.review) != self._binding:
            raise ValueError("The reviewed plan or route changed, reload the campaign")

    def _open_ledgers(self, *, pilot=False):
        if not pilot and not (self.root / "review.json").is_file():
            raise ValueError("Start with a reviewed pilot")
        self._bind()
        self._recover_ledgers()

    def _pilot(self, selected, signature, *, creating=False):
        path = (self.root / "pilots" / (paths.output_component(selected) + ".json")
                if selected is not None else self.root / "pilot.json")
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("Restore the original pilot receipt")
        receipt = json.loads(path.read_bytes()) if path.is_file() else {}
        if receipt and (receipt.get("dataset_id") != selected or receipt.get("approval") != digest(self.review)):
            raise ValueError("Review the matching dataset pilot")
        if not creating and (
            not receipt or signature != digest(receipt)
            or receipt["datasets"].keys() != {item["dataset_id"] for item in self.panel}
        ):
            raise ValueError("Review and confirm this release's pilot before full dispatch")
        return path, receipt

    def materialize_datasets(self, *, approvals: dict[str, str], pilot_receipts: dict[str, str]):
        """Build private views for completed tables in one locked, offline pass.

        Each mapping is keyed by dataset ID. This validates every pilot and the
        shared usage report before writing any view. Only a separate, complete
        panel review can authorize transfer.
        """
        self._check_binding()
        if (self.review["plan"].get("review_scope") != "dataset" or self.model.request_only
                or self.holds is not None or self._pacing is not None):
            raise ValueError("Use an identified, dataset-scoped campaign without dispatch options")
        if (not isinstance(approvals, dict) or not approvals or not isinstance(pilot_receipts, dict)
                or approvals.keys() != pilot_receipts.keys()):
            raise ValueError("Match each selected approval to its pilot receipt")
        items = []
        for key, approval in approvals.items():
            (item,), expected = self._scope(key)
            if approval != expected:
                raise ValueError("Local execution requires the exact approval from inspect")
            items.append(item)
        with self.locked():
            self._open_ledgers()
            for item in items:
                key = item["dataset_id"]
                self._pilot(key, pilot_receipts[key])
                self.preview(key)
            return self._views(items)

    def _views(self, items, *, for_transfer=False):
        """Persist only complete answer sets in their existing, private ledgers."""
        report = self.report()
        rows = report["datasets"]
        if not for_transfer and self._continuation_digest:
            review = self._checked_continuation()
            # A single check verifies the entire set of reserved datasets. None
            # of the other selected datasets may belong to that set either.
            check_reservations(self, report, items[0]["dataset_id"], review)
            if any(item["dataset_id"] in review["reserved_datasets"] for item in items[1:]):
                raise ValueError("Reconcile all outstanding charges for the selected dataset and replays")
        elif report["totals"]["unresolved"] or report["totals"]["held_usd"]:
            raise ValueError("Resolve outstanding charges before building features")
        if any(rows[i["dataset_id"]]["completed"] != i["unique_inputs"] for i in items):
            if for_transfer:
                raise ValueError("Complete the full panel before building a transfer")
            raise ValueError("Complete the reviewed dataset before building its features")
        for item in items:
            _check_saved_answers(self.store(item), item["unique_inputs"])
        views = {}
        for item in items:
            key = item["dataset_id"]
            cache = ResponseCache(self.store(item), key)
            views[key] = materialize_views(key, self.settings, cache, item["input_set_id"],
                                           destination=cache.path, record_manifest=False)
        return views

    def execute(self, action, *, approval=None, pilot_receipt=None, dataset_id=None, acceptance=None,
                http=None, first_n=None, through=None, cohort=None, return_report=False):
        """Execute one approved action. Extraction queues can use the full final usage check.

        The detailed result is the same snapshot written under all ledger locks. It is
        never used to authorise spending. Each new dispatch checks the ledgers again.
        """
        if type(return_report) is not bool or (return_report and action != "extract"):
            raise ValueError("Only extraction can return the full final usage report")
        self._check_binding()
        if first_n is not None and (action != "extract" or type(first_n) is not int or first_n <= 0):
            raise ValueError("Only extraction supports a positive prefix length")
        if through is not None and (
            action != "extract" or type(through) is not int or through <= 0 or first_n is not None
        ):
            raise ValueError("Use a positive completion target for extraction without a prefix")
        if (action == "meaning" and (not isinstance(cohort, str) or not cohort.strip())) or (
            action != "meaning" and cohort is not None
        ):
            raise ValueError("Name the exact primary A2 cohort for a full meaning reversal only")
        if self.holds is not None and (action not in {"inspect", "usage", "pilot", "extract"}
                or action == "extract" and (first_n is not None or through is None)):
            raise ValueError("Use bounded service holds only with a full signed dataset queue")
        if self._continuation_digest and action not in {
            "inspect", "usage", "pilot", "extract", "materialize-dataset", *_REPLAYS,
        }:
            raise ValueError("Continuations apply only to pilots, extraction, reviewed replays and local dataset checks")
        if action == "refresh-receipts":
            if self._pacing is not None or any(x is not None for x in
                                               (http, approval, dataset_id, pilot_receipt, acceptance)):
                raise ValueError("Refresh the existing release offline without dispatch arguments")
            return self._refresh_receipts()
        if action == "inspect":
            return self.preview(dataset_id)
        if action not in {"usage", "pilot", "extract", "materialize", "materialize-dataset", *_REPLAYS}:
            raise ValueError("Unknown action")
        if action == "usage":
            return self.report()
        if self._pacing is not None and action not in {"extract", "replay", "meaning"}:
            raise ValueError("Use reviewed pacing only for full extraction or replays after a standard pilot")
        if self.model.request_only and action not in {"pilot", "extract"}:
            raise ValueError("Request-only observations cannot enter feature views, a study replay or a transfer")
        scoped = self.review["plan"].get("review_scope") == "dataset" and action != "materialize"
        if action == "materialize-dataset" and not scoped:
            raise ValueError("Single-dataset views require a dataset-scoped review")
        selected = dataset_id if scoped else None
        if action == "materialize" and dataset_id is not None:
            raise ValueError("Materialize the full panel only")
        items, expected = self._scope(selected) if scoped else (self.panel, digest(self.review))
        if through is not None and (not scoped or through > items[0]["unique_inputs"]):
            raise ValueError("Use a completion target within one reviewed dataset")
        if self.holds is not None and through is not None and through != items[0]["unique_inputs"]:
            raise ValueError("Do not defer requests in a partial window")
        if first_n is not None and (not scoped or first_n > items[0]["unique_inputs"]):
            raise ValueError("Use a prefix within one reviewed dataset")
        if paths.on_cluster() or approval != expected:
            raise ValueError("Local execution requires the exact approval from inspect")
        if action in _REPLAYS:
            if action in _MEANING and (not scoped or acceptance is not None):
                raise ValueError("Meaning reversals use dataset approval and the verified primary A2 evidence")
            if dataset_id not in {i["dataset_id"] for i in self.panel}:
                raise ValueError("Select exactly one reviewed replay dataset")
            if action == "replay" and acceptance is None:
                raise ValueError("A full replay requires the study acceptance")
        elif (not scoped and dataset_id is not None) or acceptance is not None:
            raise ValueError("Dataset selection and study acceptance apply only to replays")
        if action == "materialize-dataset":
            views = self.materialize_datasets(approvals={selected: approval}, pilot_receipts={selected: pilot_receipt})
            return {"dataset_id": selected, "views": views[selected]}
        if action != "materialize":
            self._verify_grant()
        with self.locked():
            self._open_ledgers(pilot=action == "pilot")
            if action == "materialize":
                views = self._views(self.panel, for_transfer=True)
                write_json(self.root / "transfer.json", dict(**self.pin, datasets=views))
                return {"transfer": str(self.root / "transfer.json")}
            pilot_path, receipt = self._pilot(selected, pilot_receipt, creating=action == "pilot")
            if action == "pilot" and receipt:
                # The approved pilot is immutable even after the campaign grows.
                self.report()
                return dict(totals=receipt["totals"], pilot_receipt=digest(receipt))
            self.preview(selected)
            try:
                self._run(action, http, dataset_id, acceptance, first_n, through, cohort)
            finally:
                report = self.report()
                write_json(self.root / "usage.json", report)
            if action == "pilot":
                if scoped:
                    report["dataset_id"] = selected
                write_json(pilot_path, report)
                return dict(totals=report["totals"], pilot_receipt=digest(report))
            return report if return_report else report["totals"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument(
        "action", choices=["inspect", "pilot", "extract", "usage", "refresh-receipts", "materialize-dataset", "materialize",
                           *_REPLAYS], default="inspect", nargs="?",
    )
    parser.add_argument("--pacing", type=Path, help="Reviewed JSON rate change for a dataset after its pilot")
    parser.add_argument("--continuation", type=Path, help="Checksummed grant or reservation review")
    parser.add_argument("--pool", action="store_true", help="Reuse HTTPS connections with optional httpx")
    parser.add_argument("--ipv4", action="store_true", help="Use IPv4 for this run on hosts with broken IPv6 routing")
    parser.add_argument("--approval")
    parser.add_argument("--pilot-receipt")
    parser.add_argument("--dataset")
    parser.add_argument("--first-n", type=int, help="Stop at this cumulative prefix, including cached replies")
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--cohort", help="Verified primary A2 roster for the full meaning reversal")
    args = parser.parse_args()
    transport = None
    if args.ipv4 or args.pool:
        if args.action not in {"pilot", "extract", *_REPLAYS}:
            parser.error("Transport options only apply to actions that contact the provider")
        if args.pool:
            transport = pooled_hosted_transport(ipv4=args.ipv4)
        else:
            transport = hosted_transport(ipv4=True)
    plan = json.loads(args.plan.read_bytes())
    model, limits = read_plan(plan)
    with hosted_release(model):
        pacing = json.loads(args.pacing.read_bytes()) if args.pacing is not None else None
        if args.pacing is not None and pacing is None:
            raise ValueError("Expected a reviewed pacing object")
        campaign = Campaign(plan, model, limits, selected_inputs(), pacing=pacing,
                            continuation=args.continuation)
        result = campaign.execute(args.action, http=transport, approval=args.approval, pilot_receipt=args.pilot_receipt,
                                  dataset_id=args.dataset, acceptance=args.acceptance, first_n=args.first_n,
                                  cohort=args.cohort)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
