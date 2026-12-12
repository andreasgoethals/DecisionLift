"""Offline feasibility keeps each hosted model's own price."""
import pandas as pd

from decisionlift.features.questions import feasibility


def test_configured_price_applies_only_to_the_configured_hosted_model(monkeypatch):
    monkeypatch.setattr(feasibility, "_hosted", lambda name: True)
    estimates = pd.DataFrame([{"characters_per_token": r, "requests_for_combined_build": 10,
                               "wire_tokens_combined_approx": 1_000_000,
                               "combined_requests_above_100_approx": 0} for r in (3, 4, 5)])
    catalog = {"candidates": {"jev": {"input_price_per_million_usd": 0.042, "context_tokens": 100},
                              "other_api": {"input_price_per_million_usd": 1.5, "context_tokens": 100}}}
    cfg = {"jev": {"model": "jev"}, "cost": {"input_price_per_million": 0.05}}
    prices = feasibility.comparison_feasibility(estimates, catalog, cfg).set_index("extractor")
    assert prices.input_price_usd_per_million.to_dict() == {"jev": 0.05, "other_api": 1.5}
