"""Count paid calls once, even after a crash. Keep unconfirmed charges separate."""

import json
import math
import sqlite3
from contextlib import closing

from .spending import group_charges, policy_settings, verified_recoveries


def check_token_charge(tokens, price, charge):
    """Apply the same price test to a proposed settlement and every subsequent audit."""
    if not math.isclose(tokens * price / 1e6, charge, abs_tol=1e-10):
        raise ValueError("Reviewed token cost disagrees with the campaign price")


def read_usage(path, dataset_id, limits, *, releases=None):
    """Report one local campaign ledger. No requests, cache writes or disclosure of raw answers."""
    result = dict(completed=0, attempts=0, input_tokens=0, output_tokens=0,
                  missing_output_counts=0, group_input_tokens=0, group_billed_requests=0,
                  unmetered_reconciliations=0, unmetered_usd=0.0,
                  spent_usd=0.0, held_usd=0.0, unresolved=0)
    if not path.exists():
        return result
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("SELECT dataset_id FROM dataset_identity").fetchall() != [(dataset_id,)]:
            raise ValueError("Unexpected dataset in the campaign ledger")
        policy = db.execute("SELECT settings_json FROM extraction_policy WHERE id=1").fetchone()
        if not policy or json.loads(policy[0]) != policy_settings(limits):
            raise ValueError("Campaign ledger has a different price, budget or reservation bound")
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='imported_extraction_records'").fetchone():
            raise ValueError("Use the original local ledger to verify charges")
        # Recovery resets the retry counter, never the number of paid or
        # rejected dispatches. A provider can confirm a charge without a count.
        for record in verified_recoveries(db):
            result["attempts"] += record["before"]["attempts"] - record["after"]["attempts"]
            approval = record["approval"]
            if approval["action"] != "reconcile_billing":
                continue
            charge = approval["charged_usd"]
            if approval.get("input_tokens") is None:
                # A verified zero charge still says nothing about tokens delivered.
                result["unmetered_reconciliations"] += 1
                result["unmetered_usd"] += charge
            else:
                check_token_charge(approval["input_tokens"], limits.input_price_per_million, charge)
        for tokens, charge, count in group_charges(db):
            result["input_tokens"] += tokens
            result["group_input_tokens"] += tokens
            result["group_billed_requests"] += count
            result["spent_usd"] += charge
        if releases is not None:
            # Keep an absent observed version distinct from the version requested.
            # Older ledgers without this column still support cost reconciliation.
            columns = {r[1] for r in db.execute("PRAGMA table_info(extraction_jobs)")}
            if "release_evidence_json" in columns:
                for model, version, n in db.execute("""
                    SELECT json_extract(release_evidence_json,'$.reported_model'),
                           json_extract(release_evidence_json,'$.reported_version'), COUNT(*)
                    FROM extraction_jobs WHERE raw_response_json IS NOT NULL GROUP BY 1, 2
                """):
                    key = (model, version)
                    releases[key] = releases.get(key, 0) + n
        query = """
            SELECT status,COUNT(*),SUM(attempts),SUM(COALESCE(input_tokens,0)),
                   SUM(spent_usd),SUM(reserved_usd),
                   SUM(CASE WHEN json_type(raw_response_json,'$.usage.output_tokens')='integer'
                         AND json_extract(raw_response_json,'$.usage.output_tokens')>=0
                         THEN json_extract(raw_response_json,'$.usage.output_tokens') ELSE 0 END),
                   SUM(CASE WHEN raw_response_json IS NULL THEN 0
                         WHEN json_type(raw_response_json,'$.usage.output_tokens')='integer'
                         AND json_extract(raw_response_json,'$.usage.output_tokens')>=0 THEN 0 ELSE 1 END)
            FROM extraction_jobs GROUP BY status
        """
        for status, n, attempts, inputs, spent, held, outputs, missing in db.execute(query):
            if status == "completed":
                result["completed"] += n
            if held or status not in {"pending", "received", "completed", "invalid_response", "resolved_no_response"}:
                result["unresolved"] += n
            result["input_tokens"] += inputs
            result["output_tokens"] += outputs
            result["missing_output_counts"] += missing
            result["attempts"] += attempts
            result["spent_usd"] += spent
            result["held_usd"] += held
    cost = result["input_tokens"] * limits.input_price_per_million / 1e6
    if not math.isclose(cost + result["unmetered_usd"], result["spent_usd"], abs_tol=1e-10):
        raise ValueError("Reported tokens disagree with cumulative charges")
    return result
