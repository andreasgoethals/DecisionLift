"""Group A score writers read the exports of the suite's own campaign cohort."""
from types import SimpleNamespace

import pytest

from decisionlift.evaluations.A import comparison_report, score_exports, study_reports


@pytest.mark.parametrize("converter, reader", [
    ("convert_a2", "robustness_export_tables"),
    ("convert_a3", "geometry_export_tables"),
])
def test_a2_a3_writers_read_the_suite_campaign_cohort(monkeypatch, converter, reader):
    seen = []
    monkeypatch.setattr(study_reports, reader, lambda **kw: (seen.append(kw.get("cohort")), ({}, {"status": "awaiting"}))[1])
    suite = SimpleNamespace(name="fixture", campaign_cohort="registered", datasets=())
    with pytest.raises(SystemExit):
        getattr(score_exports, converter)(suite, [])
    assert seen == ["registered"]


def test_a1_writer_reads_the_suite_campaign_cohort(monkeypatch):
    seen = []
    monkeypatch.setattr(comparison_report, "report_config", lambda cohort=None: seen.append(cohort) or {})
    monkeypatch.setattr(comparison_report, "read_report", lambda cfg, **kw: (None, {"status": "awaiting"}))
    suite = SimpleNamespace(name="fixture", campaign_cohort="registered", datasets=())
    with pytest.raises(SystemExit):
        score_exports.convert_a1(suite, [])
    assert seen == ["registered"]
