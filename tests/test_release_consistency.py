"""Regression coverage for independent deployments, paired science and portable exports."""
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from decisionlift import api
from decisionlift.evaluations.B.representation_views import _complete_headlines
from decisionlift.evaluations.common import gains, predictions
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.evaluations.common.records import completed_fold
from decisionlift.platform import local
from decisionlift.results import artifacts
from tests.test_compact_results import save


def test_platform_checks_optional_signatures_and_missing_plugins(monkeypatch):
    with pytest.raises(ValueError, match="Cannot load platform"):
        api.check_platform("nonexistent_decisionlift_test_module")
    monkeypatch.setattr(local, "job_context", lambda unexpected: {}, raising=False)
    with pytest.raises(ValueError, match="job_context"):
        api.check_platform(local)


def test_thread_cap_uses_existing_predictions(isolated_output):
    recipe, ref, _ = save(0, settings={"threads": 8})
    retry = dict(recipe, estimator_settings={"threads": 3, "requested_threads": 8})
    matched = predictions.resume_recipe(retry, "B1")
    assert matched == recipe and completed_fold(matched, "B1") == [ref]
    changed = dict(recipe, estimator_settings={"threads": 3})
    assert predictions.resume_recipe(changed, "B1") == changed
    second, ref, _ = save(1, settings={"threads": 2, "requested_threads": 8})
    assert predictions.resume_recipe(dict(second, estimator_settings={"threads": 8}), "B1") == second


def test_phase_not_confused_with_shared_arm_and_null_metric():
    data = pd.DataFrame([dict(arm_id="same", task_type="regression", metric=HEADLINES["regression"],
                              phase=p, outer_fold=k, value="0.5" if p == "B1" else None)
                         for k in range(5) for p in ("B1", "B2")])
    complete = _complete_headlines(data, ("B1", "B2"))
    assert complete.phase.tolist() == ["B1"] * 5 and complete.value.eq(.5).all()
    assert _complete_headlines(data, ("B2",)).empty


def test_planned_cell_can_be_totally_absent():
    plan = pd.DataFrame([dict(dataset_id="d", model_id="linear", task_type="regression", mode="decision/both")])
    missing = gains.roster_gaps(pd.DataFrame(columns=["family"]), roster=["a", "b"], planned=plan)
    assert missing.missing_decision_models.tolist() == ["a", "b"]
    assert missing.decision_models.eq(0).all()


def test_intervals_do_not_depend_on_whether_raw_gain_can_be_pooled():
    frame = pd.DataFrame(dict(model_id="p", representation="decision/both/m",
                              raw_gain=[1, 3, 5, 6], headroom_share=[.1, .2, .5, .8],
                              dataset_id=list("abcd"), task_type="regression"))
    mixed = frame.copy()
    mixed.loc[0,"task_type"] = "binary_classification"
    fields = ["share_ci_low", "share_ci_high", "median_share_ci_low", "median_share_ci_high"]
    left, right = [gains.summarize(f, n_boot=127, expected_datasets=6) for f in (frame, mixed)]
    pd.testing.assert_frame_equal(left[fields], right[fields])
    assert left.expected_datasets.item() == 6 and left.datasets.item() == 4


def test_bundle_member_rejects_an_internal_link(tmp_path):
    (tmp_path / "real").mkdir()
    try:
        (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("This account cannot create a test symlink")
    with pytest.raises(ValueError, match="Linked paths"):
        artifacts.relative_member(tmp_path, "alias/data/file.parquet")


def test_staged_file_can_recover_after_windows_sharing_failure(monkeypatch, tmp_path):
    from decisionlift.core.utils import files

    assert "DECISIONLIFT_RELEASE_STAGING" not in os.environ
    result = tmp_path / "output"
    result.write_bytes(b"old")
    monkeypatch.setattr(files.time, "sleep", lambda _: None)

    def blocked(*args):
        raise PermissionError("locked")

    with monkeypatch.context() as patch:
        patch.setattr(files, "os", SimpleNamespace(replace=blocked))
        def publish():
            with files.staging_directory(tmp_path) as stage:
                saved = stage / "output"
                saved.write_bytes(b"new")
                files.atomic_replace(saved, result)

        with pytest.raises(files.ReplacementBlocked, match="saved at"):
            publish()
        saved, = tmp_path.glob(".export-*/output")
    assert result.read_bytes() == b"old" and saved.read_bytes() == b"new"


def test_release_staging_uses_a_private_workspace_and_keeps_recovery(tmp_path, monkeypatch):
    from decisionlift.core.utils import files

    out = tmp_path / "published"
    out.mkdir()
    scratch = tmp_path / "external"
    monkeypatch.setenv("DECISIONLIFT_RELEASE_STAGING", str(scratch))
    with files.staging_directory(out) as staged:
        assert staged.parent == scratch and not list(out.iterdir())
        (staged / "complete").write_bytes(b"ready")
        files.atomic_replace(staged / "complete", out / "complete")
    assert not list(scratch.iterdir())
    assert (out / "complete").read_bytes() == b"ready"
    with pytest.raises(files.ReplacementBlocked), files.staging_directory(out) as staged:
        (staged / "replacement").write_bytes(b"retry")
        raise files.ReplacementBlocked("busy")
    assert (staged / "replacement").read_bytes() == b"retry"
    monkeypatch.setenv("DECISIONLIFT_RELEASE_STAGING", "relative")
    with pytest.raises(ValueError, match="absolute"), files.staging_directory(out):
        pytest.fail("unvalidated location")


def test_atomic_file_work_and_blocked_writes_stay_in_external_staging(tmp_path, monkeypatch):
    from decisionlift.core.utils import files

    scratch = tmp_path / "work"
    dest = tmp_path / "study" / "results.json"
    monkeypatch.setenv("DECISIONLIFT_RELEASE_STAGING", str(scratch))
    with files.atomic_output(dest) as staged:
        assert staged.parent == scratch and not list(dest.parent.iterdir())
        staged.write_text("verified", encoding="utf-8")
    assert dest.read_text("utf-8") == "verified" and not list(scratch.iterdir())

    def busy(source, target):
        raise files.ReplacementBlocked("busy")

    monkeypatch.setattr(files, "atomic_replace", busy)
    with pytest.raises(files.ReplacementBlocked), files.atomic_output(dest) as pending:
        pending.write_text("second", encoding="utf-8")
    assert pending.parent == scratch and pending.read_text("utf-8") == "second"
    assert list(dest.parent.iterdir()) == [dest] and dest.read_text("utf-8") == "verified"
    monkeypatch.setenv("DECISIONLIFT_RELEASE_STAGING", "relative")
    with pytest.raises(ValueError, match="absolute external"):
        files.atomic_text(dest, "different")
