"""Group A dataset lists stay within the release when another dataset is registered."""

from decisionlift.core.registry import load_catalog, selected_entries
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common.components import analysis_entries


def test_a_analyses_ignore_datasets_outside_the_release():
    cfg = load_yaml("A1")
    catalog = load_catalog(cfg["catalog"])
    release = [e["id"] for e in analysis_entries(cfg, None, catalog)]
    extra = {**catalog["datasets"][0], "id": "THIRD_PARTY_EXTRA"}
    grown = {**catalog, "datasets": [*catalog["datasets"], extra]}
    assert "THIRD_PARTY_EXTRA" in [e["id"] for e in selected_entries(grown, cfg)]
    assert [e["id"] for e in analysis_entries(cfg, None, grown)] == release
    assert len(release) == 18
