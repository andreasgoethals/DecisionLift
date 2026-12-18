import hashlib
import json
from pathlib import Path

import pytest

from decisionlift.platform.vsc.probe_recovery import (
    accounting_rows,
    afterok_dependencies,
    fold_task,
    required_retries,
)


def test_original_fold_mapping_and_seal(tmp_path):
    p = tmp_path / "scope.json"
    p.write_text(json.dumps({"datasets": ["a", "b"], "encoders": ["small", "large", "qwen"]}))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    assert fold_task(p, sha, 27) == ("b", "qwen", 2)
    assert fold_task(p, sha, 28) == ("b", "qwen", 3)
    for outside in (-1, 30):
        with pytest.raises(ValueError, match="outside"):
            fold_task(p, sha, outside)
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        fold_task(p, sha, 27)


def test_accounting_uses_exact_allocation_and_latest_attempt():
    rows = accounting_rows("10_0|COMPLETED|0:0\n10_1|TIMEOUT|0:0\n10_1.batch|FAILED|1:0\n"
                           "10_2|NODE_FAIL|1:0\n10_3|PREEMPTED|0:0\n100_0|FAILED|2:0", "10")
    attempts = accounting_rows("11|COMPLETED|0:0\n11.batch|COMPLETED|0:0", "11", single_index=1)
    assert required_retries(rows, attempts, 4) == [2, 3]
    with pytest.raises(ValueError, match="Incomplete"):
        required_retries(rows, attempts, 5)
    with pytest.raises(ValueError, match="Unexpected second attempt"):
        required_retries(rows, {0: ("COMPLETED", "0:0")}, 4)
    with pytest.raises(ValueError, match="Duplicate"):
        accounting_rows("10_0|COMPLETED|0:0\n10_0|COMPLETED|0:0", "10")


@pytest.mark.parametrize("state,code", [("RUNNING", "0:0"), ("FAILED", "1:0"), ("CANCELLED", "0:0"),
                                         ("OUT_OF_MEMORY", "0:125"), ("COMPLETED", "1:0")])
def test_unexpected_states_do_not_release_preflight(state, code):
    with pytest.raises(ValueError, match="needs review"):
        required_retries({0: (state, code)}, {}, 1)


def test_whole_array_dependency_readback_and_individual_tasks_are_distinct():
    assert afterok_dependencies("afterok:11(unfulfilled),afterok:12_*(unfulfilled)") == {"11", "12"}
    assert afterok_dependencies("afterok:11:12_103") == {"11", "12_103"}
    with pytest.raises(ValueError, match="Unexpected"):
        afterok_dependencies("afterany:12")


def test_study_submission_runs_one_fold_and_caps_blas_after_activation():
    wrapper = (Path(__file__).resolve().parents[1] / "scripts/slurm/prepare_probe.slurm").read_text()
    assert "#SBATCH --array=0-4" in wrapper and "#SBATCH --cpus-per-task=8" in wrapper
    assert "#SBATCH --mem" not in wrapper  # Use 4,000 MiB per core on Granite Rapids.
    assert "#SBATCH --time=48:00:00" in wrapper
    assert wrapper.index("source scripts/slurm/_activate_env.sh") < wrapper.index("threads=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))")
    assert 'OPENBLAS_NUM_THREADS="$threads"' in wrapper and "--fold" in wrapper and "--progress" in wrapper
    assert 'exec "${DECISIONLIFT_PYTHON' not in wrapper  # The shell must run its EXIT cleanup.


def test_final_probe_wins_over_late_partial_and_conflicts_are_atomic(tmp_path, monkeypatch):
    import pandas as pd

    from decisionlift.core.utils import paths
    from decisionlift.evaluations.common import label_probe as probe

    monkeypatch.setattr(paths, "on_cluster", lambda: True)
    path = tmp_path / "cache.sqlite3"
    table = pd.DataFrame({"p": [0.2, 0.3]}, index=["a", "b"])
    probe.write(path, "fold:field", table, {}, part=True)
    assert (tmp_path / ".cache.sqlite3.transactions.lock").exists()
    probe.write(path, "fold", table, {}, completed_parts=["fold:field"])
    probe.write(path, "fold:field", table, {}, part=True)
    assert probe.read(path, "fold:field", part=True) is None
    with pytest.raises(ValueError, match="Conflicting"):
        probe.write(path, "fold", table * 2, {})
    pd.testing.assert_frame_equal(probe.read(path, "fold")[0], table)


def test_parallel_probe_parent_never_materializes_dense_vectors(monkeypatch):
    from types import SimpleNamespace

    from decisionlift.core import platform
    from decisionlift.evaluations.common import label_probe as probe

    dataset = SimpleNamespace(metadata=SimpleNamespace(text_columns=["a", "b"]))
    calls = []
    monkeypatch.setattr(platform, "check_if_present", lambda: None)
    monkeypatch.setattr(probe, "_fold_plan", lambda *args: (dataset, [{}, {}], 1))
    monkeypatch.setattr(probe, "_fold_inputs", lambda *args: pytest.fail("unnecessary dense read"))
    monkeypatch.setattr(probe, "run_views", lambda func, tasks, **kw: calls.append((tasks, kw["processes"])))
    probe.run("example", "small", outer_fold=1, cpus=4)
    assert len(calls) == 1 and calls[0][1] == 2
    assert {task[2:4] for task in calls[0][0]} == {(1, view) for view in probe.VIEWS}
