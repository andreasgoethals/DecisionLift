"""Framework reporting works without the study layout and takes links from metadata."""
import json

import pytest

from decisionlift import suites
from decisionlift.core.utils import structure
from decisionlift.reporting import benchmark, site
from decisionlift.results import store, summaries


@pytest.fixture
def tables():
    return summaries.build(suites.load(), store.default_root())


def test_report_passes_the_suite_hub_to_the_site(tmp_path, monkeypatch):
    from dataclasses import replace

    seen = {}
    monkeypatch.setattr(site, "build", lambda tables, out, **kw: seen.update(kw) or out / "index.html")
    suite = replace(suites.load(), hub={"dataset": "owner/results"})
    benchmark.report(suite, store.default_root(), site=tmp_path / "site", out=tmp_path / "figures")
    assert seen.get("hub") == {"dataset": "owner/results"}


def test_report_without_study_layout_writes_to_an_explicit_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(structure, "registry", lambda path=None: structure.EMPTY)
    out = tmp_path / "figures"
    text = benchmark.report(suites.load(), store.default_root(), out=out)
    pdfs = sorted(out.glob("*.pdf"))
    assert pdfs and str(out) in text
    captions = json.loads((out / "_figures.json").read_text(encoding="utf-8"))
    assert [c["stem"] + ".pdf" for c in captions] == [p.name for p in pdfs]
    assert all(c["caption"] for c in captions)


def test_report_without_study_layout_falls_back_to_a_named_folder(tmp_path, monkeypatch):
    from decisionlift.core.utils import paths

    monkeypatch.setattr(structure, "registry", lambda path=None: structure.EMPTY)
    monkeypatch.setattr(paths, "notebook_outputs_dir", lambda: tmp_path / "output")
    text = benchmark.report(suites.load(), store.default_root())
    folder = tmp_path / "output" / "figures" / benchmark.FALLBACK_FOLDER
    assert list(folder.glob("*.pdf")) and str(folder) in text


def test_site_links_come_from_metadata_not_a_personal_url(tables, tmp_path):
    index = site.build(tables, tmp_path / "a", hub={"repository": "https://example.org/fork"})
    card = (index.parent / "README.md").read_text(encoding="utf-8")
    assert "https://example.org/fork/blob/main/LICENSE" in card and "andreasgoethals" not in card
    index = site.build(tables, tmp_path / "b")
    card = (index.parent / "README.md").read_text(encoding="utf-8")
    assert site.repository_url() is None or site.repository_url() + "/blob/main/LICENSE" in card

def test_csv_excludes_unmeasured_candidates(tables, tmp_path):
    import pandas as pd

    fixture = dict(tables)
    for name in ("models", "behaviour"):
        extra = {"component": "future_candidate", "status": "missing", "kind": "decision"}
        row = pd.DataFrame([extra], columns=tables[name].columns)
        fixture[name] = pd.concat([tables[name], row], ignore_index=True)
    raw = pd.DataFrame([dict(component="future_candidate", kind="decision", status="ok",
                             evaluation="B1", metric="roc_auc", value=.95, arm="non_text_plus_both",
                             dataset="never", variant="")])
    fixture["per_dataset"] = pd.concat([tables["per_dataset"], raw], ignore_index=True)
    index = site.build(fixture, tmp_path / "csv-site")
    for filename in ("models.csv", "behaviour.csv"):
        frame = pd.read_csv(index.parent / "data" / filename)
        assert not frame.component.eq("future_candidate").any()
    assert "future_candidate" not in index.read_text(encoding="utf-8")
    stale = index.parent / "data/obsolete.csv"
    stale.write_text("obsolete")
    with pytest.raises(ValueError, match="Unexpected site entry"):
        site.build(fixture, index.parent)
    assert stale.read_text() == "obsolete"
