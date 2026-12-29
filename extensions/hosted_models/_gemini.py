"""Interpret quota signals consistently across both Gemini Decision releases."""

import re


def quota_scopes(body):
    """Distinguish a structured Google quota violation from a generic 429."""
    error = body.get("error") if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    if not isinstance(details, list):
        return ()
    scopes = set()
    for entry in details:
        if not isinstance(entry, dict) or entry.get("@type") != "type.googleapis.com/google.rpc.QuotaFailure":
            continue
        violations = entry.get("violations")
        if not isinstance(violations, list):
            continue
        for item in violations:
            limit = item.get("quotaId") if isinstance(item, dict) else None
            if isinstance(limit, str):
                match = re.search(r"(requests|tokens)(?:per(?:project|model|region|user))*per(day|minute)",
                                  limit.lower())
                if match:
                    scopes.add(f"{match[1]}_per_{match[2]}")
    return tuple(sorted(scopes))
