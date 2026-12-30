"""TypeSafe jev-1.16.0. See README for the wire contract and qualification status."""

from ._shared import Route

SPEC = Route(
    "jev_116", "TypeSafe", "jev-1.16.0",
    "https://api.typesafe.ai/v1/systemone", "TYPESAFE_API_KEY",
    # An explicit overload rejection, verified against metered usage. Never retry a lost reply.
    retryable_statuses=frozenset({529}),
    # The returned score and the per-level probabilities are rounded separately.
    # This is observed output precision, not a guarantee about future responses.
    observed_rounding=(2, "jev-1.16.0, 2026-12-28: score 5.53, mean of displayed probabilities 5.54"),
)
HOSTED_BACKEND = SPEC.candidate()
