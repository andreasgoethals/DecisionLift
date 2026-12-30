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
        # Project the two small release fields and token counts before grouping.
        # Sorting entire provider replies here would spill them to SQLite scratch.
        releases_available = releases is not None and any(
            row[1] == "release_evidence_json" for row in db.execute("PRAGMA table_info(extraction_jobs)")
        )
        evidence = "release_evidence_json" if releases_available else "NULL"
        # LIMIT/OFFSET keeps SQLite from flattening this projection and sorting the
        # large JSON replies. Group costs by status only, even when a release changes.
        query = f"""
            WITH entries AS (
                SELECT status, attempts, input_tokens, spent_usd, reserved_usd,
                       raw_response_json IS NOT NULL AS received,
                       CASE WHEN raw_response_json IS NOT NULL
                            THEN json_extract({evidence}, '$.reported_model') END AS model,
                       CASE WHEN raw_response_json IS NOT NULL
                            THEN json_extract({evidence}, '$.reported_version') END AS version,
                       CASE WHEN json_type(raw_response_json, '$.usage.output_tokens')='integer'
                             AND json_extract(raw_response_json, '$.usage.output_tokens')>=0
                            THEN json_extract(raw_response_json, '$.usage.output_tokens') END AS outputs
                FROM extraction_jobs
                LIMIT -1 OFFSET 0
            )
            SELECT status, COUNT(*), SUM(attempts), SUM(COALESCE(input_tokens, 0)),
                   SUM(spent_usd), SUM(reserved_usd), SUM(COALESCE(outputs, 0)),
                   SUM(received AND outputs IS NULL), 0, NULL, NULL
            FROM entries GROUP BY status
            UNION ALL
            SELECT NULL, COUNT(*), NULL, NULL, NULL, NULL, NULL, NULL, 1, model, version
            FROM entries WHERE received GROUP BY model, version
        """
        for status, n, attempts, inputs, spent, held, outputs, missing, identity, model, version in db.execute(query):
            if identity:
                if releases_available:
                    key = (model, version)
                    releases[key] = releases.get(key, 0) + n
                continue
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
