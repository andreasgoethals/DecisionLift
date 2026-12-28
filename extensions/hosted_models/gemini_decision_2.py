"""Google gemini-decision-2. See README for the wire contract and qualification status."""

import re

from ._shared import Route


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


SPEC = Route(
    "gemini_decision_2", "Google", "gemini-decision-2",
    "https://generativelanguage.googleapis.com/v1beta/decisions", "GEMINI_API_KEY",
    protocol="gemini", auth="x-goog-api-key", supports_request_only=True,
    # Google excludes HTTP 4xx responses from billing but still counts quota.
    unbilled_pause_statuses=frozenset({429}), quota_decoder=quota_scopes,
)
HOSTED_BACKEND = SPEC.candidate()
