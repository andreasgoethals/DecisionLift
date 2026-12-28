"""Run one reviewed hosted decision model locally. The default action is offline."""

from __future__ import annotations

import argparse
import importlib
import json
import re
from contextlib import ExitStack, closing
from datetime import UTC, date, datetime
from itertools import islice
from pathlib import Path

from decisionlift.api import (
    digest,
    file_lock,
    hosted_release,
    hosted_usage,
    materialize_views,
    paths,
    timing_journal,
    write_json,
)
from decisionlift.features.extraction.extraction import DatasetExtractor, ExtractionLimits, RateGate
from decisionlift.features.extraction.hosted import iter_prepared_inputs, prepared_request
from decisionlift.features.extraction.spending import register_policy
from decisionlift.features.extraction.token_audit import selected_inputs
from decisionlift.features.questions.templates import TEMPLATE_VERSION
from decisionlift.features.stores.cache import ResponseCache

_OK = {"completed", "cache_hit", "recovered_response"}
_FIELDS = {
    "provider", "pin", "price_checked_on", "price_source", "input_usd_per_million",
    "output_usd_per_million", "credit_limit_usd", "max_billed_input_tokens",
    "max_request_bytes", "requests_per_second", "tokens_per_second", "workers",
    "terms_and_inputs_reviewed", "provider_hard_stop", "expires_on",
}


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
    model.body_limit(plan["max_request_bytes"])
    return model, limits


def _requests(item, settings, *, first_only):
    with closing(iter_prepared_inputs(
        Path(item["path"]), input_set_id=item["input_set_id"],
        input_numbers=[0] if first_only and item["unique_inputs"] else None,
    )) as rows:
        for record in rows:
            yield prepared_request(record, settings=settings, provenance={"dataset_id": item["dataset_id"]})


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


class Campaign:
    """One local ledger per dataset and paid request identity. Never spend on a cluster."""

    def __init__(self, plan, model, limits, panel):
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
        namespace = "hosted_unverified" if model.request_only else "hosted"
        self.root = paths.require_project_output(
            paths.jev_cache_path(namespace) / model.name / digest(self.settings)
        )
        self.validate = model.body_limit(plan["max_request_bytes"])
        self.gate = GrantGate(limits, plan["expires_on"],
                              provider_enforced_tokens=plan.get("provider_enforced_tokens", False))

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
        return selected, digest({"review": digest(self.review), "dataset_id": dataset_id})

    def preview(self, dataset_id=None):
        scope, approval = self._scope(dataset_id)
        kinds = set()
        for item in scope:
            for request in _requests(item, self.settings, first_only=True):
                self.validate(request)
                kinds.add(json.loads(request.payload_json)["question"]["kind"])
        n = sum(bool(i["unique_inputs"]) for i in scope)
        return dict(**self.pin, **self.account_basis, root=str(self.root), approval=approval, dataset_id=dataset_id,
                    campaign_approval=digest(self.review), datasets=len(scope),
                    distinct_inputs=sum(i["unique_inputs"] for i in scope),
                    pilot_requests=n, question_types=sorted(kinds),
                    pilot_reservation_usd=n * self.limits.max_billed_input_tokens
                    * self.limits.input_price_per_million / 1e6)

    def _ledgers(self):
        for group in ("stores", "replays"):
            for item in self.panel:
                yield group, item, self.store(item, group)

    def report(self):
        rows = {"stores": {}, "replays": {}}
        releases = {}
        review = self.root / "review.json"
        bound = review.is_file()
        if bound and json.loads(review.read_bytes()) != self.review:
            raise ValueError("Restore the original reviewed plan and prepared inputs")
        for group, item, path in self._ledgers():
            if bound and (not path.is_file() or path.is_symlink()):
                raise ValueError("Restore the missing campaign ledger before resuming")
            if not bound and path.exists():
                raise ValueError("Existing ledgers without a review require recovery")
            key = item["dataset_id"]
            rows[group][key] = hosted_usage(path, key, self.limits, releases=releases)
        # A restored, older database can look perfectly healthy by itself.
        # Neither the paid pilot nor later dispatches may disappear on resume.
        for receipt in (self.root / "pilot.json", self.root / "usage.json", *self.root.glob("pilots/*.json")):
            if not receipt.exists():
                continue
            saved = json.loads(receipt.read_bytes())
            if not bound or saved.get("approval") != digest(self.review):
                raise ValueError("Restore the original reviewed plan and prepared inputs")
            for group, section in (("stores", "datasets"), ("replays", "replays")):
                for key, current in rows[group].items():
                    prior = saved[section][key]
                    if (any(current[k] < prior[k] for k in ("attempts", "completed", "input_tokens"))
                            or current["spent_usd"] + 1e-10 < prior["spent_usd"]):
                        raise ValueError("Restore campaign ledgers matching the latest usage receipt")
        return dict(**self.pin, **self.account_basis, approval=digest(self.review), price={
            k: self.review["plan"][k] for k in ("price_source", "price_checked_on",
                                               "input_usd_per_million", "output_usd_per_million")
        }, datasets=rows["stores"], replays=rows["replays"],
            observed_releases=[dict(model=m, version=v, replies=n)
                               for (m, v), n in sorted(releases.items(), key=lambda entry: str(entry[0]))],
            totals=totals(v for group in rows.values() for v in group.values()))

    def _bind(self):
        path = self.root / "review.json"
        if path.exists():
            if json.loads(path.read_bytes()) != self.review:
                raise ValueError("Restore the original reviewed plan and prepared inputs")
        else:
            if any((self.root / x).exists() for x in ("pilot.json", "pilots", "usage.json", "transfer.json")):
                raise ValueError("Existing receipts without a review require recovery")
            for _, item, store in self._ledgers():
                if store.exists() or store.is_symlink():
                    raise ValueError("Existing ledgers without a review require recovery")
                register_policy(ResponseCache(store, item["dataset_id"]), self.limits)
            write_json(path, self.review)

    def _extractor(self, client, item, available, *, replay=False):
        cache = ResponseCache(self.store(item, "replays" if replay else "stores"), item["dataset_id"])
        phase = "A2" if replay else "feature_creation"
        # execute() serializes the whole campaign. Appending a dataset's next
        # prefix to its journal keeps evidence separate across releases and phases.
        scope = {"hosted_review": digest(self.review), "dataset_id": item["dataset_id"], "phase": phase}
        return DatasetExtractor(
            cache, client, self.limits, gate=self.gate, validate_context=self.validate,
            campaign_available_usd=available, phase=phase,
            timings=timing_journal(self.model.name, phase=phase, run_id=digest(scope)[:32],
                                   context=scope, resume=True),
            log=self.root / "dispatch.log", fast_admission=True,
        )

    def _dispatch(self, client, item, *, pilot, available, first_n):
        dataset = item["dataset_id"]
        extractor = self._extractor(client, item, available)
        with closing(_requests(item, self.settings, first_only=pilot)) as stream:
            counts = extractor.run(stream if first_n is None else islice(stream, first_n))
        expected = min(1, item["unique_inputs"]) if pilot else (first_n or item["unique_inputs"])
        if counts.keys() - _OK or sum(counts.values()) != expected:
            raise RuntimeError(f"Stopped on {dataset}. Check usage and reservations before retrying: {counts}")

    def _verify_grant(self):
        plan = self.review["plan"]
        if (plan["terms_and_inputs_reviewed"] is not True or plan["provider_hard_stop"] is not True
                or self.gate.expired()):
            raise ValueError("Verify input permissions, grant expiry and provider hard stop before dispatch")

    def _run(self, action, http, dataset_id, acceptance, first_n):
        replay = action in {"replay-pilot", "replay"}
        pilot = action in {"pilot", "replay-pilot"}
        report = self.report()
        rows = report["replays" if replay else "datasets"]
        fixed = totals(report["datasets" if replay else "replays"].values())
        if report["totals"]["unresolved"]:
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
                available = self.limits.dataset_budget_usd - fixed["spent_usd"] - other.get("spent_usd", 0)
                if replay:
                    from decisionlift.evaluations.A.robustness import run
                    from study.hosted_trials import HostedTrials

                    worker = self._extractor(client, item, available, replay=True)
                    trials = HostedTrials(self, item, pilot, worker)
                    try:
                        run(dataset, self.model.name, pilot=pilot, acceptance=acceptance, client=trials)
                    finally:
                        worker.timings.write_summary()
                    return
                self._dispatch(client, item, pilot=pilot, available=available, first_n=first_n)
                rows[dataset] = hosted_usage(self.store(item), dataset, self.limits)
                if rows[dataset]["unresolved"]:
                    raise ValueError("Unresolved charge after extraction")

    def _views(self, items, *, for_transfer=False):
        """Persist only complete answer sets in their existing, private ledgers."""
        report = self.report()
        rows = report["datasets"]
        if report["totals"]["unresolved"] or report["totals"]["held_usd"]:
            raise ValueError("Resolve outstanding charges before building features")
        if any(rows[i["dataset_id"]]["completed"] != i["unique_inputs"] for i in items):
            if for_transfer:
                raise ValueError("Complete the full panel before building a transfer")
            raise ValueError("Complete the reviewed dataset before building its features")
        views = {}
        for item in items:
            key = item["dataset_id"]
            cache = ResponseCache(self.store(item), key)
            views[key] = materialize_views(key, self.settings, cache, item["input_set_id"],
                                           destination=cache.path, record_manifest=False)
        return views

    def execute(self, action, *, approval=None, pilot_receipt=None, dataset_id=None, acceptance=None,
                http=None, first_n=None):
        if first_n is not None and (action != "extract" or type(first_n) is not int or first_n <= 0):
            raise ValueError("Only extraction supports a positive prefix length")
        if action == "inspect":
            return self.preview(dataset_id)
        if action not in {"usage", "pilot", "extract", "materialize", "materialize-dataset", "replay-pilot", "replay"}:
            raise ValueError("Unknown action")
        if action == "usage":
            return self.report()
        if self.model.request_only and action not in {"pilot", "extract"}:
            raise ValueError("Request-only observations cannot enter feature views, a study replay or a transfer")
        scoped = self.review["plan"].get("review_scope") == "dataset" and action != "materialize"
        if action == "materialize-dataset" and not scoped:
            raise ValueError("Single-dataset views require a dataset-scoped review")
        selected = dataset_id if scoped else None
        if action == "materialize" and dataset_id is not None:
            raise ValueError("Materialize the full panel only")
        items, expected = self._scope(selected) if scoped else (self.panel, digest(self.review))
        if first_n is not None and (not scoped or first_n > items[0]["unique_inputs"]):
            raise ValueError("Use a prefix within one reviewed dataset")
        if paths.on_cluster() or approval != expected:
            raise ValueError("Local execution requires the exact approval from inspect")
        if action in {"replay-pilot", "replay"}:
            if dataset_id not in {i["dataset_id"] for i in self.panel}:
                raise ValueError("Select exactly one reviewed replay dataset")
            if action == "replay" and acceptance is None:
                raise ValueError("A full replay requires the study acceptance")
        elif (not scoped and dataset_id is not None) or acceptance is not None:
            raise ValueError("Dataset selection and study acceptance apply only to replays")
        if action not in {"materialize", "materialize-dataset"}:
            self._verify_grant()
        with file_lock(self.root.parent / "campaign.lock", timeout=1), ExitStack() as locks:
            # Recovery uses the dataset lock. Hold all of them while calculating
            # and spending the shared balance, including the separate A2 stores.
            for _, _, path in self._ledgers():
                locks.enter_context(file_lock(path.with_suffix(".extraction.lock"), timeout=1))
            if action != "pilot" and not (self.root / "review.json").is_file():
                raise ValueError("Start with a reviewed pilot")
            self._bind()
            pilot_path = (self.root / "pilots" / (paths.output_component(selected) + ".json")
                          if scoped else self.root / "pilot.json")
            if action == "materialize":
                views = self._views(self.panel, for_transfer=True)
                write_json(self.root / "transfer.json", dict(**self.pin, datasets=views))
                return {"transfer": str(self.root / "transfer.json")}
            receipt = json.loads(pilot_path.read_bytes()) if pilot_path.is_file() else {}
            if receipt and (receipt.get("dataset_id") != selected
                            or receipt.get("approval") != digest(self.review)):
                raise ValueError("Review the matching dataset pilot")
            if action == "pilot" and receipt:
                # The approved pilot is immutable even after the campaign grows.
                self.report()
                return dict(totals=receipt["totals"], pilot_receipt=digest(receipt))
            if action != "pilot" and (
                not receipt or pilot_receipt != digest(receipt)
                or receipt["datasets"].keys() != {item["dataset_id"] for item in self.panel}
            ):
                raise ValueError("Review and confirm this release's pilot before full dispatch")
            self.preview(selected)
            if action == "materialize-dataset":
                # A private dataset check never creates a study transfer receipt.
                return {"dataset_id": selected, "views": self._views(items)[selected]}
            try:
                self._run(action, http, dataset_id, acceptance, first_n)
            finally:
                report = self.report()
                write_json(self.root / "usage.json", report)
            if action == "pilot":
                if scoped:
                    report["dataset_id"] = selected
                write_json(pilot_path, report)
                return dict(totals=report["totals"], pilot_receipt=digest(report))
            return report["totals"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument(
        "action", choices=["inspect", "pilot", "extract", "usage", "materialize-dataset", "materialize",
                           "replay-pilot", "replay"], default="inspect", nargs="?",
    )
    parser.add_argument("--approval")
    parser.add_argument("--pilot-receipt")
    parser.add_argument("--dataset")
    parser.add_argument("--first-n", type=int, help="Stop at this cumulative prefix, including cached replies")
    parser.add_argument("--acceptance", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    model, limits = read_plan(plan)
    with hosted_release(model):
        campaign = Campaign(plan, model, limits, selected_inputs())
        result = campaign.execute(args.action, approval=args.approval, pilot_receipt=args.pilot_receipt,
                                  dataset_id=args.dataset, acceptance=args.acceptance, first_n=args.first_n)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
