"""The wheel holds the framework, never the study: no `config/`, and it runs without one.

`config/` is the paper's study configuration. An installed framework works from its own package
data (suite YAMLs, the score schema, plug-in defaults); the released suite declares the
identities that the study configuration would otherwise supply.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from decisionlift.core.utils import paths

ROOT = paths.REPO_ROOT


def test_the_package_data_configuration_names_no_study_configuration():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "config" not in manifest
    setup = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert '/ "config"' not in setup and "_config" not in setup
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    assert tool["packages"]["find"]["include"] == ["decisionlift*"]
    for patterns in tool["package-data"].values():
        assert not any("config" in pattern for pattern in patterns)
    assert not (ROOT / "decisionlift" / "suites" / "_config").exists()


@pytest.fixture(scope="module")
def built_package(tmp_path_factory):
    """The files `build_py` puts in the wheel (the wheel's package tree), built off the checkout."""
    base = tmp_path_factory.mktemp("wheel")
    (base / "egg").mkdir()
    subprocess.run([sys.executable, "setup.py", "-q", "egg_info", "--egg-base", str(base / "egg"),
                    "build_py", "--build-lib", str(base / "lib")], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    from email.parser import BytesParser

    metadata, = (base / "egg").glob("*.egg-info/PKG-INFO")
    package = BytesParser().parsebytes(metadata.read_bytes())
    assert package["License-Expression"] == "MIT"
    assert "LICENSE" in package.get_all("License-File", [])
    return base / "lib"


@pytest.mark.slow
def test_the_built_wheel_contains_no_study_configuration(built_package):
    files = sorted(p.relative_to(built_package).as_posix() for p in built_package.rglob("*") if p.is_file())
    assert files and all(f.startswith("decisionlift/") for f in files)
    data = [f for f in files if f.endswith((".yaml", ".yml", ".csv"))]
    assert data == ["decisionlift/suites/decisionlift-v1.yaml"]
    assert not [f for f in files if "/_config/" in f or f.startswith("config/")]
    assert "decisionlift/results/score.schema.json" in files
    assert "decisionlift/suites/weights.json" in files
    assert "decisionlift/suites/reference.json" in files
    assert "decisionlift/suites/decisionlift-v1.allocations.json" in files
    assert not [f for f in files if "/vsc/" in f or f.endswith(".slurm")]
    assert "decisionlift/evaluations/B/group_b_views.py" not in files
    assert not [f for f in files if f.startswith("decisionlift/study") or "/study/" in f]


@pytest.mark.slow
def test_the_installed_framework_lists_and_verifies_without_the_study(built_package, tmp_path):
    environment = os.environ.copy()
    for name in ("DECISIONLIFT_PLATFORM", "DECISIONLIFT_PLUGINS"):
        environment.pop(name, None)

    # Reproduce a base install even when the test runner has the evaluation extras.
    (tmp_path / "sitecustomize.py").write_text(
        'import sys\nsys.modules.update({"sklearn": None, "scipy": None})\n', encoding="utf-8"
    )
    environment["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(built_package)))

    def run(*args):
        return subprocess.run([sys.executable, "-m", "decisionlift", *args], cwd=tmp_path, env=environment,
                              capture_output=True, text=True, check=False)

    preview = run("run", "--component", "strands", "--suite", "decisionlift-v1", "--plan")
    assert preview.returncode == 0, preview.stderr
    plan = json.loads(preview.stdout)
    assert plan["plan_status"] == "requires_study" and "B1" in plan["unavailable"]
    assert {c["evaluation"] for c in plan["missing"]} >= {"A1", "A2", "A3"}
    phase = run("run", "B1", "--plan")
    assert phase.returncode == 0, phase.stderr
    assert json.loads(phase.stdout)["plan_status"] == "requires_study"
    requested = run("run", "B1", "--component", "strands", "--submit")
    assert requested.returncode != 0 and "No cells were submitted" in requested.stderr
    listed = run("list", "--json")
    assert listed.returncode == 0, listed.stderr
    found = json.loads(listed.stdout)
    assert {"decisionlift-v1"} <= {row["name"] for row in found["suites"]}
    assert not [row for rows in found.values() for row in rows if "needs_study_configuration" in row]
    checks = ["verify", "--suite", "decisionlift-v1", "--records-only", str(ROOT / "results")]
    # The wheel alone must verify the built-in reference. An extended release also
    # requires the corresponding reviewed adapters, outside the installed package.
    baseline = run(*checks, "--component", "strands")
    assert baseline.returncode == 0, baseline.stdout[-2000:] + baseline.stderr[-2000:]
    verified = run("--include", str(ROOT / "extensions" / "decision_models"), *checks)
    assert verified.returncode == 0, verified.stdout[-2000:] + verified.stderr[-2000:]
    assert " 0 verification failures" in verified.stdout


def test_the_suite_release_identities_equal_the_study_configuration():
    from decisionlift import suites
    from decisionlift.core import registry

    document = yaml.safe_load((suites.SUITES_DIR / "decisionlift-v1.yaml").read_text(encoding="utf-8"))
    declared = document["release_identities"]
    suite = suites.load()
    evaluations = registry.evaluations()
    expected = {name: evaluations[name].version() for name in (*suite.gates, *suite.evaluations)
                if evaluations[name].version()}
    assert declared["evaluation_versions"] == expected
    revisions = registry.component_revisions()
    for name, revision in declared["component_revisions"].items():
        assert revisions[name] == revision, name


def test_an_installed_framework_reports_missing_study_configuration(monkeypatch):
    from decisionlift.core.utils import structure

    monkeypatch.setattr(structure, "INSTALLED", True)
    monkeypatch.setattr(structure, "REGISTRY", Path("absent") / "structure.yaml")
    assert structure.registry() is structure.EMPTY
    with pytest.raises(paths.StudyConfigurationMissing, match="study configuration"):
        paths.config_path("B1")


@pytest.mark.slow
def test_the_installed_framework_imports_study_readers_lazily_and_finds_its_frozen_sources(built_package, tmp_path):
    """Modules that read the study roster do so on use; runtimes hash the packaged tokenizers."""
    environment = {**os.environ, "PYTHONPATH": str(built_package)}
    environment.pop("DECISIONLIFT_PLATFORM", None)
    script = "\n".join((
        "import hashlib, json",
        "import decisionlift.features.extraction.token_audit as audit",
        "import decisionlift.features.questions.context as context",
        "import decisionlift.features.extraction.hosted",
        "import decisionlift.features.extraction.smoke",
        "import decisionlift.evaluations.common.campaign",
        "from decisionlift.models.decision.runtimes.frontier import vendor_files",
        "assert vendor_files()[1]['files']",
        "from decisionlift.core.utils.paths import StudyConfigurationMissing",
        "from decisionlift.models.decision.runtimes import frozen_tokenizers as frozen",
        "from decisionlift.models.decision.runtimes._packaged_counters import CHECKSUMS",
        "missing = []",
        "for read in (lambda: audit.HOSTED_UNAVAILABLE, lambda: context.CONTEXT_LIMITS):",
        "    try:",
        "        read()",
        "    except StudyConfigurationMissing:",
        "        missing.append(True)",
        "data = frozen.TOKENIZATION_FILE.read_bytes().replace(b'\\r\\n', b'\\n')",
        "print(json.dumps({'file': str(frozen.TOKENIZATION_FILE), 'missing': missing,",
        "                  'ok': hashlib.sha256(data).hexdigest() == CHECKSUMS['tokenization']}))",
    ))
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-3000:]
    found = json.loads(result.stdout.strip().splitlines()[-1])
    assert found["ok"] and found["missing"] == [True, True]
    assert Path(found["file"]).resolve().is_relative_to(built_package.resolve())


def test_the_wheel_ships_the_generic_platform_adapters():
    from decisionlift import platform

    assert set(platform.BUNDLED) == {"local", "slurm"}
    assert Path(platform.resolve("vsc").__file__).resolve().is_relative_to(ROOT / "deployments/adapters/vsc")
    for module in platform.BUNDLED.values():
        assert (ROOT / (module.replace(".", "/") + ".py")).is_file() or (
            ROOT / module.replace(".", "/") / "__init__.py").is_file()


def _external_builder(task, settings, encoder, n_train):
    return None


def test_an_external_predictor_needs_no_study_catalogue(monkeypatch):
    """Outside a study checkout an external predictor's own runtime settings identify and run it."""
    from decisionlift.core.utils import structure
    from decisionlift.evaluations.common import predictors
    from decisionlift.models.predictors._spec import PredictorPlugin

    plugin = PredictorPlugin(name="external_predictor", family="main", categories="strings",
                             cpu_only=True, order=999, builder=_external_builder,
                             runtime_settings={"device": "cpu", "threads": 2, "packages": {"numpy": "1"}})
    monkeypatch.setattr(structure, "INSTALLED", True)
    monkeypatch.setattr(structure, "REGISTRY", Path("absent") / "structure.yaml")
    builtin = predictors.registry.predictor
    monkeypatch.setattr(predictors.registry, "predictor",
                        lambda name: plugin if name == plugin.name else builtin(name))
    assert len(plugin.revision) == 64
    assert predictors.predictor_runtime_settings("external_predictor")["threads"] == 2
    with pytest.raises(paths.StudyConfigurationMissing):
        predictors.predictor_runtime_settings("linear")
