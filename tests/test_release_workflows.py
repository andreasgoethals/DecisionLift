"""Portable workflows that need no accounts, study data, paid calls or GPUs."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decisionlift import suites
from decisionlift.core import credentials
from decisionlift.evaluations.A.robustness_export import outcome_levels
from decisionlift.evaluations.common import cohorts, gains
from decisionlift.evaluations.common.predictors import predictor_settings_identity
from decisionlift.models.decision import jev
from decisionlift.results import fetch, store, summaries


def test_private_template_is_exclusive_reloadable_and_local(monkeypatch):
    monkeypatch.setattr(credentials.paths, "on_cluster", lambda: False)
    path = credentials.init_file(["jev", "other"])
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        credentials.init_file(["other"])
    doc = json.loads(path.read_bytes())
    assert doc["_help"] and doc["jev"]["api_key"] is None
    doc["jev"]["api_key"] = "fixture-only"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert credentials.resolve_api_key(jev.CREDENTIALS) == "fixture-only"
    monkeypatch.setattr(credentials.paths, "on_cluster", lambda: True)
    assert not credentials.present(jev.CREDENTIALS)


def test_jev_catalogue_probe_never_invokes_inference_or_emits_credentials():
    class Transport:
        def request(self, method, url, headers):
            assert (method, url) == ("GET", "https://api.typesafe.ai/v1/models")
            assert headers["Authorization"] == "Bearer fixture-only"
            return 200, {}, b'{"models":[{"name":"jev-latest","description":"fixture-only"}]}'

    report = jev.HOSTED_BACKEND.check_account("fixture-only", Transport())
    assert report["authenticated"] and not report["inference_performed"]
    assert not report["pinned_version_access_verified"] and "fixture-only" not in str(report)


def test_same_recipe_can_pair_across_allocations_without_losing_declared_policy():
    settings = {"threads": 8, "seed": 17}
    reduced = dict(settings, threads=2, requested_threads=8)
    assert predictor_settings_identity(settings) == predictor_settings_identity(reduced)
    identity = lambda s: cohorts.pairing_identity({"estimator_settings": s})  # noqa: E731
    assert identity(settings) == identity(reduced)
    assert reduced["threads"] == 2 and identity(settings) != identity(dict(settings, threads=2))
    assert identity(reduced) != identity(dict(reduced, seed=18))


def test_summary_intervals_are_independent_of_other_arms_and_row_order():
    panel = pd.DataFrame(dict(dataset_id=list("abcdef"), task_type="regression", model_id="linear",
                              representation="z", raw_gain=np.arange(6), headroom_share=np.arange(6) / 10))
    expected = gains.summarize(panel, n_boot=101)
    mixed = gains.summarize(pd.concat([panel.iloc[::-1], panel.assign(representation="a")]), n_boot=101)
    pd.testing.assert_frame_equal(expected, mixed[mixed.representation.eq("z")].reset_index(drop=True))


def test_nonfinite_targets_cannot_be_binned_as_high_or_low():
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            outcome_levels([0, 1], [bad])
        with pytest.raises(ValueError):
            outcome_levels([0, bad], [0])


def test_report_only_download_uses_a_single_pattern_and_verifies_before_install(disposable_tree):
    import shutil

    suite = suites.load()
    remote = disposable_tree / "source"
    origin = store.summaries_dir(suite.name, store.default_root())
    folder = shutil.copytree(origin, remote / suite.name / "summaries")

    def snapshot(repo, revision, patterns, target):
        assert patterns == [f"{suite.name}/summaries/**"]
        return remote

    dest = disposable_tree / "summaries"
    options = dict(repo="owner/toy", revision="a"*40, snapshot=snapshot)
    assert fetch.fetch_summaries(suite, dest, **options) == 2 * len(summaries.TABLES) + 2
    assert {p.name for p in (dest / suite.name).iterdir()} == {"summaries"}
    assert summaries.load(suite.name, dest)["_stale"] == []
    (folder / "cost.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="manifest"):
        fetch.fetch_summaries(suite, disposable_tree / "bad", **options)
    assert not Path(disposable_tree / "bad").exists()


def test_redistribution_requires_approval_for_the_actual_panel(monkeypatch):
    from types import SimpleNamespace

    from decisionlift.results import distribution

    suite = SimpleNamespace(name="toy", version="1", datasets=["d"])
    release = dict(suite=suite.name, suite_version=suite.version)
    dataset = dict(id="d", revision="123", source="fixture")
    sources = dict(**release, datasets=[dataset])
    index = dict(**release, artifacts=[dict(dataset="d", folder="model/joint", sha256="abcd")])
    entry = dict(dataset)
    monkeypatch.setattr(distribution, "register", lambda _: {"d": entry})

    def status():
        return next(distribution.review(suite, index, sources))

    assert not status()["approved"]
    approval = entry["approval"] = dict(panel_sha256=status()["panel_sha256"], features=True,
        request_identifiers=True, privacy=True, model_terms=True, reviewer="reviewer", reviewed="2026-12-15",
        terms="agreement", evidence="reference", attribution="citation")
    assert status()["approved"]
    for key in ("features", "request_identifiers", "model_terms", "privacy"):
        approval[key] = False
        assert not status()["approved"]
        approval[key] = True
    index["artifacts"][0]["sha256"] = "changed"
    assert not status()["approved"]
    index["artifacts"].clear()
    with pytest.raises(ValueError, match="coverage"):
        status()


def test_reviewed_model_id_cannot_be_reused_for_another_revision():
    from decisionlift.features.weights import reference_manifest

    assert reference_manifest("fresh-plugin", {"revision": "new"}) is None
    with pytest.raises(ValueError, match="reviewed"):
        reference_manifest("strands", {"revision": "new"})


def test_hosted_gate_covers_every_request_including_release_checks():
    from decisionlift.models.decision.hosted.client import PacedHttp

    calls = []

    class Transport:
        def acquire(self):
            calls.append("gate")

        def request(self, method, url):
            calls.append(method)
            return 200

        def close(self):
            calls.append("close")

    gate = Transport()
    http = PacedHttp(gate, gate)
    assert http.request("GET", "version") == http.request("POST", "answer") == 200
    http.close()
    assert calls == ["gate", "GET", "gate", "POST", "close"]
