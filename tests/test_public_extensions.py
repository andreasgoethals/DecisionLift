"""Extension contracts which must work outside the study checkout and frozen model roster."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from decisionlift.core import registry
from decisionlift.evaluations.A.score_exports import flip_interval
from decisionlift.results import artifacts


def test_external_package_enters_registered_fits_and_keeps_release_stable(tmp_path, monkeypatch):
    from decisionlift.evaluations.B.B1 import plan
    from decisionlift.features.catalog import checkpoint_settings

    (tmp_path / "setup.py").write_text("raise RuntimeError('not a plug-in')", encoding="utf-8")
    (tmp_path / "helper.py").write_text("VERSION = 'a' * 40", encoding="utf-8")
    (tmp_path / "extension.py").write_text(
        "from dataclasses import replace\n"
        "from .helper import VERSION\n"
        "from decisionlift.models.decision.liquid import MODEL as base\n"
        "from decisionlift.models.predictors.lightgbm import PREDICTOR as learner\n"
        "MODEL = replace(base, name='extra_decision', model='example/open', version=VERSION)\n"
        "PREDICTOR = replace(learner, name='extra_predictor')\n", encoding="utf-8")
    monkeypatch.setattr(registry, "_INCLUDE", [])
    try:
        registry.include(tmp_path)
        published = plan("open_weight")
        exploratory = plan("registered")
        assert published["registered_outside_cohort"]["decision"] == ["extra_decision", "jev"]
        assert all(a["model"] != "extra_predictor" and a["provider"] != "extra_decision"
                   for a in published["arms"])
        assert any(a["model"] == "extra_predictor" and a["provider"] == "extra_decision"
                   for a in exploratory["arms"])
        from decisionlift.cli import plan_cells

        assert not plan_cells("decisionlift-v1", "extra_decision", tmp_path, "B1")
        assert len(plan_cells("decisionlift-v1", "extra_decision", tmp_path, "B1", cohort="registered")) == 18
        assert checkpoint_settings("extra_decision")["revision"] == "a" * 40
    finally:
        registry._INCLUDE.clear()
        registry.refresh()


def test_external_encoder_processes_text_under_its_own_namespace(monkeypatch):
    from decisionlift.features.extraction import text_embeddings as embeddings

    runtime = SimpleNamespace(embed=lambda texts: [[len(s)] for s in texts], identity={"runtime": "test"})
    plugin = SimpleNamespace(name="external", model="example/encoder", revision="c" * 40,
                             dimension=1, open_encoder=lambda cfg: runtime,
                             settings={"max_tokens": 64, "batch_size": 4, "prefix": "",
                                       "pooling": "custom", "long_text": "chunks", "normalization": "none"})
    monkeypatch.setattr(registry, "embedder", lambda _: plugin)
    monkeypatch.setattr(registry, "select", lambda *_, **kw: {plugin.name: plugin})
    config = embeddings.encoder_config("external")
    assert embeddings.encoder_id_for_model(plugin.model, plugin.revision) == "external"
    assert plugin.open_encoder(config).embed(["a", "longer"]) == [[1], [6]]


def test_request_intervals_use_only_eligible_independent_comparisons():
    assert flip_interval("mode_effects", {"unique_argmax_pairs": 0, "flip_rate": None}) == {}
    assert flip_interval("averaging_quality", {"unique_argmax_pairs": 9, "flip_rate": .5}) == {}
    interval = flip_interval("mode_effects", {"unique_argmax_pairs": 20, "flip_rate": 0})["flip_rate"]
    assert interval["lower"] == 0 and interval["upper"] == pytest.approx(.161125, abs=1e-5)
    assert interval["unit"] == "eligible_request"
    with pytest.raises(ValueError, match="disagree"):
        flip_interval("effects", {"unique_argmax_pairs": 3, "flip_rate": .5})


def test_frozen_counters_match_their_published_source_ids():
    root = Path(__file__).resolve().parents[1] / "src" / "jev"
    expected = {
        "tokenization.py": "517c0980996cf85a6e7324dae5c325d47f85a407b4943ba64935e450788adff1",
        "decision_tokenization.py": "9c70f3c06c284f682bd8236a0ab57e15f23712e1149349736c3319f73f5c11f7",
    }
    for name, checksum in expected.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum


def test_response_bundle_rejects_raw_text_in_its_request_map():
    import pandas as pd

    identity = {"provider": "p", "version": "pin", "dataset_id": "d", "representation": "joint",
                "include_non_text_features": False}
    source = {"identity": identity, "status": "complete", "row_count": 1, "feature_columns": ["p"]}
    release = {"suite": "s", "dataset": "d", "revisions": {"p": "pin"}}
    tables = {"features.parquet": pd.DataFrame({"row_id": ["1"], "p": [.4]}).to_parquet(),
              "requests.parquet": pd.DataFrame({"row_id": ["1"], "text": ["raw"]}).to_parquet()}
    with pytest.raises(ValueError, match="publication contract"):
        artifacts._portable_response(source, tables, release)


@pytest.mark.parametrize(("change", "code"), [("reordered", 0), ("values", 1), ("rows", 1), ("columns", 1)])
def test_reexecution_checks_the_fresh_prediction_by_row_id(tmp_path, monkeypatch, change, code):
    import pandas as pd

    from decisionlift import cli

    frame = pd.DataFrame({"row_id": ["r3", "r1", "r2"], "prediction": [.3, .1, .2]})
    path = artifacts.write_predictions(tmp_path, frame, evaluation="X", component="toy",
                                       component_kind="decision", dataset="d", arm="x",
                                       predictor="p", fold=0, task_type="regression")
    plan = {"evaluation": "X", "request_ids": ["r1", "r2"], "artifact": str(path)}
    monkeypatch.setattr(cli, "verify_records", lambda *a, **k: (1, 0, []))
    monkeypatch.setattr(cli, "reexecution_plan", lambda *a, **k: plan)
    fresh = frame.iloc[[2, 1]].copy()
    if change == "values":
        fresh.loc[fresh.index[0], "prediction"] += .001
    elif change == "rows":
        fresh.loc[fresh.index[0], "row_id"] = "r3"
    elif change == "columns":
        fresh = fresh.drop(columns="row_id")
    monkeypatch.setattr(registry, "evaluation", lambda _: SimpleNamespace(reexecute=lambda **k: fresh))
    args = SimpleNamespace(path=None, root=tmp_path, responses=None, suite="s", component="toy",
                           reexecute=True, plan_reexecution=False, artifacts=None, seed=2)
    assert cli._verify(args) == code


def test_public_api_and_local_durable_directory(tmp_path, monkeypatch):
    from decisionlift import api
    from decisionlift.core.utils import paths

    for key in ("DECISIONLIFT_PLATFORM", "SLURM_CLUSTER_NAME", "VSC_DATA", "VSC_SCRATCH_GPFS1",
                "VSC_PROJECT_ROOT", "VSC_STAGING_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DECISIONLIFT_DURABLE_ROOT", str(tmp_path))
    assert paths.platform_module().__name__ == "decisionlift.platform.local"
    assert paths.durable_project_override() == tmp_path
    assert all(getattr(api, name) is not None for name in api.__all__)
    assert api.discover("decision")["strands"].name == "strands"


def test_a2_rejects_an_unimplemented_transformation(monkeypatch):
    from decisionlift.evaluations.A import robustness

    studies = robustness.a2_studies()
    studies["option_order"]["transformation"] = "unreviewed"
    monkeypatch.setattr(robustness, "load_yaml", lambda name: {"studies": studies})
    with pytest.raises(ValueError, match="execution handler"):
        robustness.a2_studies()


def test_study_panels_are_available_to_earlier_checkout_notebooks():
    import importlib

    module = importlib.import_module("decisionlift.reporting.geometry")
    assert Path(module.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "study" / "notebook_views"


def test_combined_predictor_artifacts_keep_each_contributing_encoder(tmp_path):
    from decisionlift.evaluations.common.campaign import prediction_artifact_spec
    from decisionlift.evaluations.common.features import TAR_PLUS_DECISION

    arm = dict(model="linear", phase="B3", feature_set=TAR_PLUS_DECISION, provider="strands",
               pca_scope="per_column", pca_components=32)
    a = prediction_artifact_spec({**arm, "encoder": "e5_small_v2_tar"})
    b = prediction_artifact_spec({**arm, "encoder": "other_trained_encoder"})
    assert a["component"] == b["component"] == "strands"
    assert a["variant"] != b["variant"]
    def directory(spec):
        return artifacts.prediction_folder(tmp_path, evaluation="B3", component=spec["component"], dataset="d",
                                           arm=spec["arm"], predictor="linear", variant=spec["variant"])
    assert directory(a) != directory(b)
