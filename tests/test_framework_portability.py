"""The framework outside the study checkout and outside VSC: platform adapters, no layout.

Each test simulates an installed framework (no `config/structure.yaml`) or a non-VSC platform.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from decisionlift import cli
from decisionlift.core.utils import paths, structure


@pytest.fixture
def installed(monkeypatch):
    """An installed framework outside a study checkout: the layout registry is EMPTY."""
    monkeypatch.setattr(structure, "INSTALLED", True)
    monkeypatch.setattr(structure, "REGISTRY", Path("absent") / "structure.yaml")
    assert paths.layout() is structure.EMPTY


# -- finding: EvaluationSpec.version() outside the study ---------------------------------------
def test_an_external_evaluation_is_unversioned_in_an_installed_framework(installed):
    from dataclasses import replace

    from decisionlift.core.spec import EvaluationSpec

    plugin = EvaluationSpec(name="example_external_installed", group="B", title="Example", selects=())
    assert plugin.version() == 0
    with pytest.raises(paths.StudyConfigurationMissing):
        replace(plugin, config="example_required_config").version()


def test_a_built_in_evaluation_without_a_released_version_still_needs_the_study(installed, monkeypatch):
    from decisionlift.core import registry

    evaluation = registry.evaluation("B1")
    monkeypatch.setattr(registry, "release_identity", lambda section, name: None)
    with pytest.raises(paths.StudyConfigurationMissing):
        evaluation.version()


# -- finding: cluster executors and the CLI with an EMPTY layout ---------------------------------
def test_the_vsc_cell_job_has_a_log_folder_without_the_study_layout(installed, monkeypatch, tmp_path):
    from decisionlift.platform.vsc import cell_executor as executor

    monkeypatch.setattr(paths, "outputs_dir", lambda: tmp_path)
    _, resources = executor.SlurmExecutor().cell_job([
        "python", "-m", "decisionlift", "cell", "--suite", "s"], "example")
    assert Path(resources["output"]) == tmp_path / "logs" / "%x_%j.log"
    assert resources["clusters"] == "mindwell"


def test_default_prediction_artifacts_need_an_explicit_folder_outside_the_study(installed, tmp_path):
    with pytest.raises(SystemExit, match="--artifacts"):
        cli._default_artifacts("B1")
    assert cli._default_artifacts("B1", tmp_path) == tmp_path


def test_cell_and_component_runs_accept_and_forward_artifacts(tmp_path):
    args = cli.parser().parse_args(["cell", "--suite", "s", "--evaluation", "B1", "--component", "c",
                                    "--dataset", "d", "--artifacts", str(tmp_path)])
    assert args.artifacts == str(tmp_path)
    args = cli.parser().parse_args(["run", "--component", "c", "--submit", "--artifacts", str(tmp_path)])
    assert args.artifacts == str(tmp_path)
    command = cli.cell_command({"evaluation": "B1", "component": "c", "dataset": "d"}, "s", tmp_path, [],
                               tmp_path / "folds")
    assert command[-2:] == ["--artifacts", str((tmp_path / "folds").resolve())]
    with pytest.raises(SystemExit, match="--component"):
        cli.main(["run", "B1", "--artifacts", str(tmp_path)])


# -- the platform adapter interface ------------------------------------------------------------
@pytest.mark.parametrize("name", ["local", "slurm", "vsc"])
def test_bundled_platforms_resolve_by_short_name_and_provide_every_hook(monkeypatch, name):
    from decisionlift.core import platform as interface

    monkeypatch.setenv("DECISIONLIFT_PLATFORM", name)
    adapter = paths.platform_module()
    assert adapter.__name__ == f"decisionlift.platform.{name}"
    assert not [hook for hook in interface.HOOKS if not callable(getattr(adapter, hook, None))]
    assert set(interface.HOOKS) <= {n for n in dir(interface.Platform) if not n.startswith("_")}


def test_an_entry_point_can_register_an_external_platform(monkeypatch):
    import importlib.metadata
    from types import SimpleNamespace

    import decisionlift.platform as registry

    adapter = SimpleNamespace(name="external")
    point = SimpleNamespace(name="site", load=lambda: adapter)
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda group: [point] if group == registry.ENTRY_POINT_GROUP else [])
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "site")
    assert registry.selected() is adapter
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "decisionlift.platform.local")
    assert registry.selected().__name__ == "decisionlift.platform.local"


def test_relative_plugin_environment_survives_cell_submission(tmp_path, monkeypatch, capsys):
    import json
    import os

    from decisionlift.core import registry
    from decisionlift.platform import executors

    plugin = tmp_path / "plugins"
    plugin.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(registry, "_INCLUDE", [])
    monkeypatch.setenv(registry.INCLUDE_ENV, "plugins")
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "local")
    monkeypatch.setattr(cli, "plan_cells", lambda *a, **k: [
        {"evaluation": "B1", "component": "example", "dataset": "example", "present": False}])
    assert cli.main(["run", "--component", "example", "--plan"]) == 0
    command = json.loads(capsys.readouterr().out)["missing"][0]["submission"]
    assert command[command.index("--include") + 1] == str(plugin.resolve())
    captured = {}
    monkeypatch.setattr(executors.subprocess, "run", lambda *a, **kw: captured.update(kw))
    executors.LocalExecutor().submit(command)
    assert captured["env"][registry.INCLUDE_ENV] == str(plugin.resolve())
    assert os.environ[registry.INCLUDE_ENV] == "plugins"


def test_the_generic_slurm_executor_wraps_the_cell_command(monkeypatch, tmp_path):
    from decisionlift.platform import slurm

    monkeypatch.setattr(paths, "outputs_dir", lambda: tmp_path)
    monkeypatch.setenv("DECISIONLIFT_SLURM_PARTITION", "batch")
    executor = slurm.SlurmExecutor()
    argv, resources = executor.cell_job(["python", "-m", "decisionlift", "--root", "a b", "cell"], "job")
    command = executor.command(argv, resources=resources)
    assert command[:2] == ["sbatch", "--parsable"]
    assert "--partition=batch" in command and "--job-name=job" in command
    assert "--wrap=python -m decisionlift --root 'a b' cell" in command
    assert "--clusters=mindwell" not in command


def test_job_context_comes_from_the_selected_platform(monkeypatch):
    from decisionlift.core import platform

    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "site")
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "local")
    assert platform.job_context() == {"cluster": None, "job_id": None}
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "slurm")
    assert platform.job_context() == {"cluster": "site", "job_id": "42"}
    assert platform.job_origin() == "site:42"


# -- finding: packaged frozen sources ---------------------------------------------------------
def test_training_requires_a_platform_authorization_and_offline_review_stays_strict(monkeypatch):
    from types import SimpleNamespace

    from decisionlift.core import platform

    monkeypatch.setattr(platform, "platform_module", lambda: SimpleNamespace())
    with pytest.raises(RuntimeError, match="reviewed allocation"):
        platform.require_training_allocation("encoder", {})
    custom = SimpleNamespace(require_training_allocation=lambda provider, runtime: "task-123")
    monkeypatch.setattr(platform, "platform_module", lambda: custom)
    assert platform.require_training_allocation("encoder", {}) == "task-123"
    job = dict(job_id="1", cluster="mindwell", partition="gpu_b200")
    assert platform.reviewed_execution("meaning_swap", job)
    assert not platform.reviewed_execution("meaning_swap", job | {"cluster": "other"})
    assert not platform.reviewed_execution("meaning_swap", job | {"job_id": None})


def test_runtimes_hash_the_loaded_frozen_tokenizer_not_a_checkout_path():
    from decisionlift.models.decision.runtimes import frozen_tokenizers
    from decisionlift.models.decision.runtimes._packaged_counters import CHECKSUMS

    content = frozen_tokenizers.TOKENIZATION_FILE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(content).hexdigest() == CHECKSUMS["tokenization"]
    folder = Path(frozen_tokenizers.__file__).parent
    for name in ("frontier", "glide", "liquid_lfm3"):
        source = (folder / f"{name}.py").read_text(encoding="utf-8")
        assert '"src/jev/' not in source, name


def test_the_vsc_executor_hook_survives_repeated_calls():
    # A sub-module named `executor` once replaced this hook after its first call, so the
    # second `submission()` of `run --component --submit` called a module.
    from decisionlift.platform import vsc

    first, second = vsc.executor("batch"), vsc.executor("batch")
    assert type(first) is type(second) and callable(vsc.executor)
