"""Framework-catalogue predictors: registered for framework users, outside the release study.

The contract fits use tiny synthetic data and are skipped when the optional package is not
installed. They establish the adapter interface only, never checkpoint or GPU compatibility:
every catalogue predictor stays `unqualified`.
"""

from __future__ import annotations

import copy
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from packaging.requirements import Requirement

from decisionlift.core import capabilities, registry
from decisionlift.core.provenance import environment_identity
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common import acceptance
from decisionlift.models.predictors._spec import CATALOGUE_EXTRA_PREFIX, UNQUALIFIED
from tests.test_b0_identity_bridge import (
    BRIDGE,
    BRIDGE_81D689F,
    EVALUATION_IDENTITY,
    FROZEN_PROTOCOL,
    NATIVE_SYSTEMS,
    PAPER_PREDICTORS,
    PROTOCOL_IDENTITY,
    REGISTERED_EXTENSIONS,
    frozen_build,  # noqa: F401
)

CATALOGUE = ("xgboost", "random_forest", "extra_trees", "realmlp", "tabm", "tabdpt")
#: Optional package imported by each catalogue builder (None: core evaluation extra).
MODULES = {"xgboost": "xgboost", "random_forest": "sklearn", "extra_trees": "sklearn",
           "realmlp": "pytabkit", "tabm": "pytabkit", "tabdpt": "tabdpt"}


def _pyproject():
    return tomllib.loads((paths.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_catalogue_is_registered_and_marked_unqualified():
    found = registry.predictors(family="main")
    study = load_yaml("B1/models")["models"]
    assert set(CATALOGUE) <= set(found)
    assert {n for n, p in registry.predictors().items() if p.status == UNQUALIFIED} == set(CATALOGUE)
    optional = _pyproject()["project"]["optional-dependencies"]
    for name in CATALOGUE:
        plugin = found[name]
        assert name not in study, name  # never a study recipe
        assert capabilities.flags(plugin) == {"access": "open_weight", "training": "label_trained",
                                              "hidden_states": False}
        assert len(plugin.revision) == 64 and plugin.runtime_settings["packages"]
        assert plugin.extra in optional, name
        # The extra pins exactly the packages the runtime recipe verifies.
        pins = {r.name: str(r.specifier)[2:] for r in map(Requirement, optional[plugin.extra])
                if str(r.specifier).startswith("==")}
        assert {k: pins.get(k) for k in plugin.runtime_settings["packages"]} == plugin.runtime_settings["packages"]
    # Study predictors keep their B0-governed status.
    assert all(registry.predictor(n).status is None for n in (*PAPER_PREDICTORS, *REGISTERED_EXTENSIONS,
                                                                 *NATIVE_SYSTEMS))


def test_catalogue_plugins_never_change_the_release_suite_or_identities():
    assert acceptance.evaluation_identity() == EVALUATION_IDENTITY
    assert acceptance.protocol_identity() == PROTOCOL_IDENTITY
    assert tuple(load_yaml("B1")["candidate_models"]) == PAPER_PREDICTORS
    assert tuple(load_yaml("B4")["candidate_models"]) == NATIVE_SYSTEMS
    from decisionlift import suites

    document = yaml.safe_load((suites.SUITES_DIR / "decisionlift-v1.yaml").read_text(encoding="utf-8"))
    assert not set(CATALOGUE) & set(document["release_identities"]["component_revisions"])
    assert document["headline"]["strong_predictors"]["candidates"] == list(PAPER_PREDICTORS)
    revisions = registry.component_revisions()
    for name, revision in document["release_identities"]["component_revisions"].items():
        assert revisions[name] == revision, name


def test_catalogue_plugins_stay_out_of_both_frozen_bridges(frozen_build):  # noqa: F811
    import json

    for path in (BRIDGE, BRIDGE_81D689F):
        bridge = json.loads(path.read_text(encoding="utf-8"))
        assert bridge["protocol_identity"] == FROZEN_PROTOCOL
        assert not set(CATALOGUE) & set(bridge["predictor_identities"])
        for model in REGISTERED_EXTENSIONS:
            assert bridge["predictor_identities"][model] == acceptance.predictor_identity(model), model


def test_the_paper_cohort_excludes_and_the_registered_cohort_includes_the_catalogue():
    from decisionlift.evaluations.common import qualification as q

    assert not set(CATALOGUE) & set(q.candidate_predictors("B1", cohort="open_weight"))
    assert set(CATALOGUE) <= set(q.candidate_predictors("B1", cohort="registered"))


def test_catalogue_extras_stay_outside_the_environment_identity(tmp_path):
    project = _pyproject()
    original = paths.REPO_ROOT / "pyproject.toml"

    text = original.read_text(encoding="utf-8")
    baseline = environment_identity(original)
    stripped = "\n".join(line for line in text.splitlines() if not line.startswith(CATALOGUE_EXTRA_PREFIX))
    path = tmp_path / "pyproject.toml"
    path.write_text(stripped, encoding="utf-8")
    assert environment_identity(path) == baseline
    path.write_text(text.replace('catalogue-xgboost = ["xgboost==3.4.1"]', 'catalogue-xgboost = ["xgboost==9"]'),
                    encoding="utf-8")
    assert environment_identity(path) == baseline
    path.write_text(text.replace('"lightgbm==4.7.0"', '"lightgbm==9"'), encoding="utf-8")
    assert environment_identity(path) != baseline
    assert any(name.startswith(CATALOGUE_EXTRA_PREFIX) for name in project["project"]["optional-dependencies"])
    # The exclusion is sound only while no study recipe installs a catalogue extra.
    for name, entry in load_yaml("B1/models")["models"].items():
        extras = entry.get("extra")
        extras = [extras] if isinstance(extras, str) else list(extras or [])
        assert not any(e.startswith(CATALOGUE_EXTRA_PREFIX) for e in extras), name


def test_registering_the_catalogue_imports_no_optional_package():
    code = ("import sys; from decisionlift.core import registry; registry.predictors(); "
            "print(sorted(m for m in ('xgboost', 'pytabkit', 'tabdpt', 'torch') if m in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], cwd=paths.REPO_ROOT, capture_output=True,
                            text=True, check=True)
    assert result.stdout.strip() == "[]"


def _data(task, n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": rng.choice(["red", "green", None], size=n)})
    x.loc[::7, "a"] = np.nan
    if task == "regression":
        return x, pd.Series(x["b"] * 2 + rng.normal(scale=0.1, size=n)), []
    classes = [0, 1] if task == "binary_classification" else ["x", "y", "z"]
    y = pd.Series([classes[i % len(classes)] for i in range(n)])
    return x, y, classes


@pytest.mark.parametrize("task", ["binary_classification", "multiclass_classification", "regression"])
@pytest.mark.parametrize("name", [n for n in CATALOGUE if n != "tabdpt"])
def test_catalogue_contract_on_synthetic_data(name, task):
    pytest.importorskip(MODULES[name])
    from decisionlift.evaluations.common.predictors import PredictorAdapter

    x, y, classes = _data(task)
    metadata = SimpleNamespace(task_type=task, classes=classes, target="target", text_columns=[])
    settings = copy.deepcopy(registry.predictor(name).runtime_settings) | {"device": "cpu", "threads": 1}
    adapter = PredictorAdapter(name, metadata, settings).fit(x.iloc[:45], y.iloc[:45])
    test = x.iloc[45:]
    predicted = adapter.predict(test)
    assert len(predicted) == len(test)
    if task == "regression":
        assert np.isfinite(np.asarray(predicted, dtype=float)).all()
    else:
        assert set(predicted) <= set(classes)
        proba = adapter.predict_proba(test)
        assert proba.shape == (len(test), len(classes))
        assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("name", ["realmlp", "tabm"])
def test_pytabkit_imputation_uses_only_training_rows_and_keeps_categories(monkeypatch, name):
    from sklearn.base import BaseEstimator

    from decisionlift.evaluations.common.predictors import PredictorAdapter

    frames = []

    class ObserveInputs(BaseEstimator):
        def fit(self, x, y):
            frames.append(x.copy())
            self.fitted_ = True
            return self

        def predict(self, x):
            frames.append(x.copy())
            return np.zeros(len(x))

    def build(**kwargs):
        return ObserveInputs()

    monkeypatch.setitem(sys.modules, "pytabkit", SimpleNamespace(RealMLP_TD_Regressor=build, TabM_D_Regressor=build))
    metadata = SimpleNamespace(task_type="regression", classes=[], target="target", text_columns=[])
    train = pd.DataFrame({"n": [2., np.nan, 4., 30.], "cat": ["a", None, "b", "a"], "empty": np.nan},
                         index=[8, 3, 5, 1])
    query = pd.DataFrame({"n": [np.nan, 500.], "cat": ["new", "a"], "empty": [8., np.nan]}, index=[4, 6])
    settings = registry.predictor(name).runtime_settings
    fitted = PredictorAdapter(name, metadata, settings).fit(train, pd.Series([1., 2., 3., 4.], index=train.index))
    fitted.predict(query)
    seen, predicted = frames
    assert seen.index.equals(train.index) and predicted.index.equals(query.index)
    assert seen["n"].tolist() == [2., 4., 4., 30.]
    assert predicted["n"].tolist() == [4., 500.]
    assert seen["empty"].tolist() == [0.] * 4 and predicted["empty"].tolist() == [8., 0.]
    assert isinstance(seen["cat"].dtype, pd.CategoricalDtype)
    assert seen["cat"].dtype == predicted["cat"].dtype
    assert seen["cat"].isna().tolist() == [False, True, False, False]
    assert predicted["cat"].isna().tolist() == [True, False]
    assert pd.isna(train.at[3, "n"]) and pd.isna(query.at[4, "n"])


def test_tabdpt_refuses_without_a_staged_checkpoint():
    settings = copy.deepcopy(registry.predictor("tabdpt").runtime_settings)
    with pytest.raises(ValueError, match="staged checkpoint"):
        registry.predictor("tabdpt").build("regression", settings, None, 10)
