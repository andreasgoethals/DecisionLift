"""DecisionLift framework contracts: registries, gate checks, extension without dispatch edits,
evaluations, suites, the CLI and the local platform. No data, weights, network or paid calls.

Toy plug-ins are written to a temporary folder that is appended to the registered package's
`__path__`; nothing under `decisionlift/` is edited, which is the point of these tests.
"""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from decisionlift import cli, suites
from decisionlift.core import capabilities, interfaces, registry
from decisionlift.core.utils import structure
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.gates import checks

KINDS = ("datasets", "decision", "embedders", "encoders", "predictors", "native", "evaluations")

TOY_DATASET = '''
from decisionlift.core.interfaces import ClassMeaning, DatasetMeta


class ToyDataset:
    order = 999
    meta = DatasetMeta(
        name="BIN_TEXT_TOY_REVIEWS", display_name="Toy reviews", collection="toy",
        source="tests", revision="1", task_type="binary_classification", target="label",
        text_columns=("review",),
        classes=(ClassMeaning(0, "negative review"), ClassMeaning(1, "positive review")),
        licence="CC0-1.0", selected=False)

    def load(self, *, allow_download=False):
        raise RuntimeError("toy dataset has no rows")


DATASET = ToyDataset()
'''

TOY_DECISION_MODEL = '''
from decisionlift.core.capabilities import HiddenStates
from decisionlift.core.interfaces import OpenWeightDecisionModel, Resources


class ToyDecisionModel(OpenWeightDecisionModel):
    name = "toy_decider"
    family = "toy"
    provider = "Tests"
    model = "tests/toy-decider"
    revision = "0" * 40
    resources = Resources(gpu=None, torch=None)
    order = 999
    training = "zero_shot"
    capabilities = frozenset({"hidden_states"})
    hidden_states = HiddenStates(layers="last", token="last", pooling="none", dimension=8)

    def counter(self):
        return None

    def asset_urls(self):
        return {}

    def stage_tokenizer(self):
        return None

    def load(self, folder, counter, candidate, torch):
        raise RuntimeError("toy model has no weights")

    def predict(self, client, payload, question):
        return {}

    def predict_many(self, client, payloads, questions, counts):
        return [{} for _ in payloads]


MODEL = ToyDecisionModel()
'''

TOY_EMBEDDER = '''
class ToyEmbedder:
    name = "toy_embedder"
    settings = {"prefix": "", "pooling": "mean", "max_tokens": 64, "batch_size": 2,
                "long_text": "chunks", "normalization": "l2"}
    model = "tests/toy-embedder"
    revision = "0" * 40
    dimension = 8
    order = 999
    access = "open_weight"
    training = "zero_shot"

    def open_encoder(self, settings):
        return self

    def embed(self, texts):
        return [[float(len(text))] * self.dimension for text in texts]


EMBEDDER = ToyEmbedder()
'''

TOY_ENCODER = '''
class ToyAdaptedDecisionModel:
    """A label-trained encoder built on a decision model (the future adapted-decision slot)."""

    name = "toy_adapted_decider"
    revision = "test-adapter-v1"
    source = "decision_model"
    base = "toy_decider"

    def output_dimension(self, dataset_id):
        return 2 if dataset_id.startswith("BIN_") else 9

    order = 999
    access = "open_weight"
    training = "label_trained"
    variants = ("head", "lora", "head_lora")

    def fit(self, dataset, fold):
        raise RuntimeError("toy encoder is never fitted in tests")

    def read_bundle(self, dataset, split, fold):
        raise RuntimeError("toy encoder has no trained bundle")

    def control(self, estimator, dataset, split, bundles, arm):
        return estimator

    def representation(self, arm, cfg):
        return {"encoder_id": self.name}

    def validate_dataset(self, dataset):
        return {"encoder_id": self.name, "dataset_id": dataset.metadata.dataset_id}


ENCODER = ToyAdaptedDecisionModel()
'''


@pytest.fixture
def plugin_folder(tmp_path, monkeypatch):
    """Add toy plug-in modules to registered packages without touching their source."""
    added = []

    def add(kind: str, module: str, source: str):
        package_name = registry.PACKAGES[kind][0]
        package = sys.modules.get(package_name) or __import__(package_name, fromlist=["_"])
        folder = tmp_path / kind
        folder.mkdir(exist_ok=True)
        (folder / f"{module}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        if str(folder) not in package.__path__:
            monkeypatch.setattr(package, "__path__", [*package.__path__, str(folder)])
        added.append(f"{package_name}.{module}")
        registry.refresh()

    yield add
    for name in added:
        sys.modules.pop(name, None)
    registry.refresh()


# -- registries and gate checks -------------------------------------------------------------
def test_every_registered_plugin_satisfies_its_interface_and_names_are_unique():
    assert checks.run(KINDS) == []
    for kind in KINDS:
        found = registry.discover(kind)
        assert found, kind
        assert len(found) == len(set(found)), kind


def test_predictor_qualification_accepts_a_legacy_version_and_rejects_an_empty_pin():
    from types import SimpleNamespace

    linear = registry.component("linear", "predictors")
    fields = {key: getattr(linear, key) for key in ("name", "family", "categories", "cpu_only",
                                                     "access", "training", "build")}
    assert not checks.conformance("predictors", [SimpleNamespace(**fields, version="v1")])
    problems = checks.conformance("predictors", [SimpleNamespace(**fields, revision="")])
    assert len(problems) == 1 and "non-empty component revision" in problems[0]


def test_static_checks_reject_missing_external_execution_settings():
    from decisionlift.models.embedders import EmbedderPlugin
    from decisionlift.models.predictors import PredictorPlugin

    p = PredictorPlugin(name="unconfigured", family="main", cpu_only=True, order=100,
                        categories=None, builder=lambda *a: None, release_revision="v1")
    e = EmbedderPlugin("unconfigured_text", "publisher/model", "a" * 40, 4, "mean", 100)
    problems = checks.run(("predictors", "embedders"), plugins={"predictors": [p], "embedders": [e]})
    assert any("unconfigured" in msg and "runtime_settings" in msg for msg in problems)
    assert any("unconfigured_text" in msg and "long-text settings" in msg for msg in problems)
    with pytest.raises(ValueError, match="device"):
        interfaces.validate_predictor_settings(p.name, {"threads": 1, "packages": {"p": "1"}})


def test_the_release_registries():
    assert len(registry.datasets()) == 20 and len(registry.datasets(selected=True)) == 18
    assert list(registry.embedders()) == list(load_yaml("feature_creation/embedding_models")["models"])
    assert list(registry.encoders()) == load_yaml("B3")["encoders"] == ["e5_small_v2_tar"]
    assert registry.encoder("e5_small_v2_tar").source in interfaces.ENCODER_SOURCES
    assert set(registry.predictors("text")) == set(registry.native_systems())


def test_no_release_decision_model_declares_hidden_states():
    assert not [n for n, m in registry.decision_models().items() if capabilities.declared(m)]


def test_capability_declarations_are_validated():
    class Bad:
        name = "bad"
        capabilities = frozenset({"hidden_states", "telepathy"})

    problems = capabilities.validate(Bad(), "decision")
    assert any("telepathy" in p for p in problems)
    assert any("without a HiddenStates declaration" in p for p in problems)
    assert capabilities.validate(Bad(), "embedder")
    with pytest.raises(ValueError):
        capabilities.HiddenStates(layers="explicit", token="last", pooling="mean", dimension=4)


def test_gate_checks_reject_inconsistent_dataset_metadata():
    from decisionlift.core.interfaces import ClassMeaning, DatasetMeta

    class Broken:
        order = 1
        meta = DatasetMeta(name="X", display_name="X", collection="c", source="s", revision="r",
                           task_type="binary_classification", target="y", text_columns=("t", "t"),
                           classes=(ClassMeaning(0, "a"), ClassMeaning(1, ""), ClassMeaning(2, "c")))

        def load(self, *, allow_download=False):
            return None

    problems = checks.dataset_metadata([Broken()])
    assert any("duplicate text columns" in p for p in problems)
    assert any("3 classes" in p for p in problems)
    assert any("sourced meaning" in p for p in problems)
    assert checks.unique_names("datasets", [Broken(), Broken()])


def test_a_toy_dataset_and_decision_model_are_discovered_and_pass_the_gates(plugin_folder):
    plugin_folder("datasets", "toy_reviews", TOY_DATASET)
    plugin_folder("decision", "toy_decider", TOY_DECISION_MODEL)
    assert "BIN_TEXT_TOY_REVIEWS" in registry.datasets()
    assert "BIN_TEXT_TOY_REVIEWS" not in registry.datasets(selected=True)
    assert registry.decision_model("toy_decider").hidden_states.dimension == 8
    for gate in ("0", "A0"):
        assert not registry.evaluation(gate).plan()["problems"]
    assert "toy_decider" in registry.evaluation("0").plan()["registered_outside_release"]
    assert "toy_decider" in registry.evaluation("A1").components()["decision"]


def test_external_standalone_dataset_and_model_get_b1_arms_without_mutating_the_signed_contract(plugin_folder):
    from decisionlift.evaluations.B.B1 import plan
    from decisionlift.evaluations.common.acceptance import evaluation_identity

    frozen_identity = evaluation_identity()
    plugin_folder("datasets", "toy_reviews", TOY_DATASET.replace("selected=False", "selected=True"))
    plugin_folder("decision", "toy_decider", TOY_DECISION_MODEL)
    assert frozen_identity == evaluation_identity()
    from decisionlift.evaluations.common import components

    assert "BIN_TEXT_TOY_REVIEWS" not in components.dataset_scope("open_weight")
    assert "BIN_TEXT_TOY_REVIEWS" in components.dataset_scope("registered")
    selected = [a for a in plan()["arms"] if a.get("provider") == "toy_decider" and a["dataset_id"] == "BIN_TEXT_TOY_REVIEWS"]
    assert selected and all(a["width_status"] == "deferred_until_load" for a in selected)
    assert all(a["dataset_id"] != "BIN_TEXT_TOY_REVIEWS" for a in plan("open_weight")["arms"])


def test_a_broken_toy_decision_model_fails_the_gates(plugin_folder):
    plugin_folder("decision", "toy_broken", "class Broken:\n    name = 'toy_broken'\n\n\nMODEL = Broken()\n")
    problems = registry.evaluation("0").plan()["problems"]
    assert any("toy_broken" in p for p in problems)


def test_duplicate_plugin_names_are_refused(plugin_folder):
    plugin_folder("embedders", "toy_copy", TOY_EMBEDDER.replace("toy_embedder", "e5_small_v2"))
    with pytest.raises(ValueError, match="share the name"):
        registry.embedders()


# -- B2 / B3 iterate over the registries ----------------------------------------------------
def test_a_toy_embedder_and_label_trained_encoder_enter_b2_and_b3_without_dispatch_edits(plugin_folder):
    plugin_folder("embedders", "toy_embedder", TOY_EMBEDDER)
    plugin_folder("encoders", "toy_adapted_decider", TOY_ENCODER)
    assert checks.run(("embedders", "encoders")) == []
    from decisionlift.evaluations.B import B2, B3
    from decisionlift.evaluations.common import features

    assert "toy_embedder" not in {a.get("encoder") for a in B2.plan("all")["arms"]}
    b2 = B2.plan()
    b3 = B3.plan("registered")
    assert "toy_embedder" in b2["embedders"] and "toy_adapted_decider" in b3["label_trained"]
    b2_embedders = {a.get("encoder") for a in b2["arms"] if a["feature_set"] in features.EMBEDDING_FEATURE_SETS}
    assert "toy_embedder" in b2_embedders
    b3_trained = {a.get("encoder") for a in b3["arms"] if a["feature_set"] == features.TAR}
    assert b3_trained == {"e5_small_v2_tar", "toy_adapted_decider"}
    combined = {a.get("encoder") for a in b3["arms"] if a["feature_set"] == features.TAR_PLUS_DECISION}
    assert combined == {"e5_small_v2_tar", "toy_adapted_decider"}
    probes = {a.get("encoder") for a in b3["arms"] if a["feature_set"] == features.SUPERVISED_PROBE}
    assert "toy_embedder" in probes

    from decisionlift.evaluations.common import components, predictor_contracts, qualification

    release_frozen, release_trained = components.representation_scope("open_weight")
    assert "toy_embedder" not in release_frozen and "toy_adapted_decider" not in release_trained
    extended_frozen, extended_trained = components.representation_scope("registered")
    assert "toy_embedder" in extended_frozen and "toy_adapted_decider" in extended_trained
    dataset_id = "BIN_TEXT_FAKE_JOB_POSTING"
    arms = [arm for arm in b2["arms"] + b3["arms"] if arm["model"] == "linear" and arm["dataset_id"] == dataset_id]
    profiles = qualification.profile_plan(arms, cohort="registered")
    assert {arm["encoder"] for arm in profiles if arm["feature_set"] == features.TAR} == b3_trained
    assert any(arm["encoder"] == "toy_embedder" for arm in profiles)
    assert components.representation_width("toy_adapted_decider", dataset_id) == 2
    assert components.representation_width("toy_adapted_decider", "MUL_TEXT_WINE_REVIEW") == 9
    assert 8 in {width for _, width, _, _ in predictor_contracts.embedding_fixture_recipes("registered")}
    assert 8 not in {width for _, width, _, _ in predictor_contracts.embedding_fixture_recipes("open_weight")}


def test_an_external_decision_recipe_binds_saved_features_and_scientific_review(plugin_folder):
    from decisionlift.evaluations.common.acceptance import decision_input_identity
    from decisionlift.evaluations.common.qualification import decision_selector

    plugin_folder("decision", "toy_decider", TOY_DECISION_MODEL)
    component = registry.decision_model("toy_decider")
    recipe = {"provider": component.name, "model": component.model, "version": component.revision,
              "question_bank_id": "bank", "question_variant": "original", "settings_sha256": "a" * 64,
              "settings_sha256_by_dataset": {"an_example": "b" * 64}}
    component.feature_selector = recipe
    assert decision_selector({}, component.name, "an_example")["settings_sha256"] == "b" * 64
    assert decision_selector({}, component.name, "another")["settings_sha256"] == "a" * 64
    before = decision_input_identity((component.name,))
    component.feature_selector = {**recipe, "settings_sha256": "c" * 64}
    assert decision_input_identity((component.name,)) != before
    pinned = {"feature_selectors": {component.name: recipe}}
    assert decision_selector(pinned, component.name)["settings_sha256"] == "a" * 64
    component.feature_selector = {**recipe, "version": "f" * 40}
    with pytest.raises(ValueError, match="registered model or version"):
        decision_selector({}, component.name)


def test_b0_rejects_an_invalid_vector_width_before_execution(plugin_folder):
    plugin_folder("embedders", "toy_embedder", TOY_EMBEDDER.replace("dimension = 8", "dimension = True"))
    assert any("positive vector dimension" in problem for problem in checks.run(("embedders",)))


def test_b0_uses_an_external_native_predictors_own_runtime_and_raw_text_contract(plugin_folder):
    from decisionlift.evaluations.common import predictor_contracts, predictors

    plugin_folder("native", "new_native", """
from types import SimpleNamespace
SYSTEM = SimpleNamespace(name="new_native", family="text", categories=None, cpu_only=True,
                         order=201, access="open_weight", training="label_trained",
                         revision="fixture-v1", runtime_settings={"device": "cpu", "threads": 2,
                                                                  "packages": {"example": "1.0"}},
                         build=lambda task, settings, encoder, n_train: None)
""")
    settings = predictors.predictor_runtime_settings("new_native")
    settings["packages"].clear()
    assert predictors.predictor_runtime_settings("new_native")["packages"] == {"example": "1.0"}
    assert {case for _, _, case in predictor_contracts.required_fixture_cases("new_native")} == {"original_text"}


def test_the_release_b2_and_b3_plans_use_exactly_the_reviewed_components():
    b2 = registry.evaluation("B2").plan()
    b3 = registry.evaluation("B3").plan()
    assert b2["embedders"] == list(load_yaml("feature_creation/embedding_models")["models"])
    assert b3["label_trained"] == load_yaml("B3")["encoders"]
    assert {a["encoder"] for a in b3["arms"] if a["feature_set"] == "non_text_plus_tar"} == {"e5_small_v2_tar"}


def test_evaluation_code_hard_codes_no_embedder_or_encoder_lists():
    from decisionlift.core.utils import paths

    roots = [paths.REPO_ROOT / "decisionlift" / "evaluations"]
    names = [*registry.embedders(), *registry.encoders()]
    offenders = []
    for root in roots:
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                quoted = [n for n in names if f'"{n}"' in line or f"'{n}'" in line]
                if len(quoted) >= 2:  # a literal list/tuple of components
                    offenders.append(f"{path.name}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


# -- evaluations, A2 studies, suites --------------------------------------------------------
def test_every_gate_and_experiment_is_one_registered_evaluation():
    reg = structure.registry()
    expected = {e.id for e in reg.entries if e.group in {"A", "B"} and e.config} | {"0"}
    found = registry.evaluations()
    assert set(found) == expected
    titles = {e.id: e.title for e in reg.entries}
    for name, evaluation in found.items():
        assert isinstance(evaluation, interfaces.Evaluation)
        assert evaluation.title == titles[name]
        assert evaluation.group == ("gates" if name in {"0", "A0", "B0"} else name[0])
        assert set(evaluation.requires) <= set(registry.PACKAGES) - {"evaluations"}
    from decisionlift.core import provenance

    declared = provenance.declared_versions()
    assert {n: e.version() for n, e in found.items() if n != "0"} == declared


def test_the_a2_study_registry():
    from decisionlift.evaluations.A import A2, robustness

    assert list(A2.studies()) == ["replay", "wording", "field_order", "option_order", "meaning_swap"]
    assert list(robustness.A2_FACTORS) == ["wording", "field_order", "option_order"]
    assert registry.evaluation("A2").plan()["studies"] == list(A2.studies())


def test_the_default_suite_matches_the_selected_datasets():
    suite = suites.load()
    assert suite.name == "decisionlift-v1" and suite.schema == "decisionlift.score/1"
    assert list(suite.datasets) == list(registry.datasets(selected=True))
    assert set(suite.gates) | set(suite.evaluations) == set(registry.evaluations())
    with pytest.raises(ValueError, match="Unknown suite"):
        suites.load("nope")


def test_a_suite_refuses_unregistered_datasets(tmp_path, monkeypatch):
    text = (suites.SUITES_DIR / "decisionlift-v1.yaml").read_text(encoding="utf-8")
    (tmp_path / "broken.yaml").write_text(
        text.replace("name: decisionlift-v1", "name: broken").replace("BIN_TEXT_FAKE_JOB_POSTING", "MISSING"),
        encoding="utf-8")
    monkeypatch.setattr(suites, "SUITES_DIR", tmp_path)
    with pytest.raises(ValueError, match="unregistered or duplicate datasets"):
        suites.load("broken")


# -- uniform capabilities ------------------------------------------------------------------
FOLD_METHODS = TOY_ENCODER[TOY_ENCODER.index("    def fit("):TOY_ENCODER.index("ENCODER =")]
ADAPTED_DECISION_MODEL = TOY_DECISION_MODEL.replace('name = "toy_decider"', 'name = "toy_lora_decider"').replace(
    'training = "zero_shot"', 'training = "label_trained"\n    dimension = 8').replace(
    "    def counter(self):", FOLD_METHODS + "    def counter(self):")


def test_every_model_component_declares_access_and_training():
    for kind in ("decision", "embedders", "encoders", "predictors", "native"):
        for name, plugin in registry.discover(kind).items():
            assert capabilities.flags(plugin)["access"] in capabilities.ACCESS, name
            assert capabilities.flags(plugin)["training"] in capabilities.TRAINING, name
    assert registry.decision_model("jev").access == "api"
    assert set(registry.select("encoders", training="label_trained")) == {"e5_small_v2_tar"}
    assert not registry.select("decision", training="label_trained")
    assert not registry.select("decision", hidden_states=True)


def test_a_label_trained_decision_model_enters_b3_and_leaves_b1(plugin_folder):
    from decisionlift.evaluations.common import design, features

    plugin_folder("decision", "toy_lora_decider", ADAPTED_DECISION_MODEL)
    assert checks.run(("decision",)) == []
    assert "toy_lora_decider" in registry.evaluation("B3").components()["label_trained"]
    assert "toy_lora_decider" not in registry.evaluation("B1").components()["decision"]
    assert "toy_lora_decider" not in design.decision_providers("all")
    from decisionlift.evaluations.B.B3 import plan

    arms = plan("registered")["arms"]
    assert "toy_lora_decider" in {a.get("encoder") for a in arms if a["feature_set"] == features.TAR}


def test_a_label_trained_component_without_fit_fails_the_gates(plugin_folder):
    plugin_folder("encoders", "toy_unfit", TOY_ENCODER.replace("toy_adapted_decider", "toy_unfit").replace(
        "    def fit(self, dataset, fold):", "    def unused(self, dataset, fold):"))
    assert any("needs fit" in p for p in checks.run(("encoders",)))


# -- external plug-ins (no edits inside decisionlift/) --------------------------------------
EXTERNAL_EVALUATION = """
from decisionlift.evaluations.common import spec
from decisionlift.evaluations.common.spec import EvaluationSpec

EVALUATION = EvaluationSpec(name="X1", group="X", title="X1: toy external evaluation",
                            selects=(spec.DATASETS, spec.ZERO_SHOT_DECISION), config=None)
"""
EXTERNAL_SUITE = """
SUITE = {"name": "toy-suite", "version": 1, "schema": "decisionlift.score/1", "gates": ["0"],
         "evaluations": ["X1"], "datasets": ["BIN_TEXT_TOY_REVIEWS"]}
"""


def _external(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "toy_reviews.py").write_text(textwrap.dedent(TOY_DATASET), encoding="utf-8")
    (folder / "toy_decider.py").write_text(textwrap.dedent(TOY_DECISION_MODEL), encoding="utf-8")
    (folder / "toy_evaluation.py").write_text(textwrap.dedent(EXTERNAL_EVALUATION), encoding="utf-8")
    (folder / "toy_suite.py").write_text(textwrap.dedent(EXTERNAL_SUITE), encoding="utf-8")
    (folder / "_helper.py").write_text("MODEL = None\n", encoding="utf-8")  # private: ignored
    return folder


@pytest.fixture
def clean_registry():
    registry.refresh()
    yield
    registry.refresh()


def _assert_toys_registered():
    assert "BIN_TEXT_TOY_REVIEWS" in registry.datasets()
    assert "toy_decider" in registry.decision_models()
    assert registry.evaluation("X1").components()["decision"][-1] == "toy_decider"
    assert suites.load("toy-suite").evaluations == ("X1",)
    assert checks.run(KINDS) == []
    assert registry.evaluation("0").plan()["problems"] == []


def test_include_path_plugins_via_the_environment(tmp_path, monkeypatch, clean_registry):
    folder = _external(tmp_path / "ext")
    monkeypatch.setenv(registry.INCLUDE_ENV, str(folder))
    registry.refresh()
    _assert_toys_registered()
    assert registry.origin("decision", "toy_decider").startswith("include path")


def test_include_path_plugins_end_to_end_through_the_cli(tmp_path):
    import subprocess

    from decisionlift.core.utils import paths

    folder = _external(tmp_path / "ext")
    env = {k: v for k, v in __import__("os").environ.items() if k != registry.INCLUDE_ENV}
    result = subprocess.run([sys.executable, "-m", "decisionlift", "--include", str(folder), "list", "--json"],
                            cwd=paths.REPO_ROOT, env=env, capture_output=True, text=True, check=True)
    listing = json.loads(result.stdout)
    assert "BIN_TEXT_TOY_REVIEWS" in {r["name"] for r in listing["datasets"]}
    toy = next(r for r in listing["decision"] if r["name"] == "toy_decider")
    assert toy["origin"].startswith("include path") and toy["training"] == "zero_shot"
    assert "X1" in {r["name"] for r in listing["evaluations"]}
    assert {"name": "toy-suite"} in listing["suites"]
    gate = subprocess.run([sys.executable, "-m", "decisionlift", "--include", str(folder), "run", "0", "--plan"],
                          cwd=paths.REPO_ROOT, env=env, capture_output=True, text=True, check=True)
    assert json.loads(gate.stdout)["problems"] == []


def test_entry_point_plugins_from_an_installed_distribution(tmp_path, monkeypatch, clean_registry, capsys):
    site = tmp_path / "site"
    _external(site / "toy_subtext")
    (site / "toy_subtext" / "__init__.py").write_text("", encoding="utf-8")
    info = site / "toy_subtext-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: toy-subtext\nVersion: 0.1\n", encoding="utf-8")
    (info / "entry_points.txt").write_text("[decisionlift.plugins]\ntoy = toy_subtext\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    registry.refresh()
    try:
        _assert_toys_registered()
        assert registry.origin("datasets", "BIN_TEXT_TOY_REVIEWS").startswith("entry point toy")
        assert cli.main(["list", "--json"]) == 0
        listing = json.loads(capsys.readouterr().out)
        assert "toy_decider" in {r["name"] for r in listing["decision"]}
    finally:
        for name in [m for m in sys.modules if m == "toy_subtext" or m.startswith("toy_subtext.")]:
            sys.modules.pop(name)


def test_external_name_collisions_fail_loudly(tmp_path, monkeypatch, clean_registry):
    folder = tmp_path / "ext"
    folder.mkdir()
    (folder / "liquid_copy.py").write_text(
        textwrap.dedent(TOY_DECISION_MODEL).replace('name = "toy_decider"', 'name = "liquid"'), encoding="utf-8")
    monkeypatch.setenv(registry.INCLUDE_ENV, str(folder))
    registry.refresh()
    with pytest.raises(ValueError, match="share the name 'liquid'.*built in.*include path"):
        registry.decision_models()


# -- CLI and local platform -----------------------------------------------------------------
def test_cli_list_reports_every_kind(capsys):
    assert cli.main(["list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert set(listing) == set(cli.LIST_KINDS)
    assert {r["name"] for r in listing["encoders"]} == {"e5_small_v2_tar"}
    assert len(listing["datasets"]) == 20 and listing["suites"] == [{"name": "decisionlift-v1"}]
    assert cli.main(["list", "evaluations"]) == 0
    assert "B3 " in capsys.readouterr().out


def test_cli_run_plan_runs_nothing(capsys, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("run --plan must not execute"))
    assert cli.main(["run", "A2", "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["studies"][-1] == "meaning_swap"


def test_cli_run_passes_arguments_after_the_separator(monkeypatch):
    import subprocess

    seen = {}

    class Done:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda command, check: seen.setdefault("c", command) and Done())
    assert cli.main(["run", "A2", "--", "--pilot", "--plan"]) == 0
    assert seen["c"][1:] == ["-m", "decisionlift.evaluations.A.robustness", "--pilot", "--plan"]
    seen.clear()
    assert cli.main(["run", "A2", "--entry", "meaning_swap", "--", "--pilot"]) == 0
    assert seen["c"][2] == "decisionlift.evaluations.A.meaning_swap"


def test_cli_collect_on_fresh_results_root(tmp_path):
    import json

    assert cli.main(["--root", str(tmp_path), "collect", "--suite", "decisionlift-v1"]) == 0
    receipt = tmp_path / "decisionlift-v1" / "summaries" / "sources.json"
    assert json.loads(receipt.read_text(encoding="utf-8"))["records"] == 0


def test_the_local_platform_runs_without_a_cluster(monkeypatch):
    from decisionlift.core import platform
    from decisionlift.core.utils import paths

    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "decisionlift.platform.local")
    assert paths.platform_module().__name__ == "decisionlift.platform.local"
    assert platform.executor().name == "local"
    assert platform.check_if_present() == {"frozen": False, "stage": "local"}
    assert platform.storage_policy_failures() == []
    with platform.staging_environment("x") as root:
        assert root == "x"


def test_group_a_exports_are_first_class_scoring_inputs():
    from decisionlift.core import registry
    from decisionlift.evaluations.A.score_exports import checked_export

    assert all(callable(registry.evaluation(name).score_export) for name in ("A1", "A2", "A3"))
    assert registry.evaluation("B1").score_export is None

    def incomplete(suite, checks):
        checks.append({"check": "frozen comparison", "equal": False})
        return []

    with pytest.raises(ValueError, match="frozen comparison"):
        checked_export(incomplete)("decisionlift-v1")


def test_component_plan_distinguishes_stale_failed_and_current_cells(tmp_path):
    from dataclasses import replace

    from decisionlift.results.schema import Component, DatasetRef
    from tests.test_results_schema import record

    dataset = "BIN_TEXT_FAKE_JOB_POSTING"
    row = record(component=Component("decision", "liquid", registry.decision_models()["liquid"].revision),
                 dataset=DatasetRef(dataset, registry.datasets()[dataset].meta.revision))

    def cell():
        return next(c for c in cli.plan_cells("decisionlift-v1", "liquid", tmp_path, "B1")
                    if c["dataset"] == dataset)

    assert cell()["state"] == "missing"
    row.write(tmp_path)
    # One configuration of the planned B1 grid: partial, so incremental runs rescore it.
    assert cell()["state"] == "partial" and not cell()["present"]
    replace(row, evaluation_version=0).write(tmp_path)
    assert cell()["state"] == "stale" and not cell()["present"]
    replace(row, configurations=(replace(row.configurations[0], status="error"),)).write(tmp_path)
    assert cell()["state"] == "incomplete" and not cell()["present"]


def test_slurm_dependencies_use_the_numeric_id_of_the_selected_cluster():
    from decisionlift.platform.vsc.cell_executor import SlurmExecutor

    executor = SlurmExecutor()
    flags = executor.command(["run.slurm"], resources={"exclusive": False, "mem": None, "nice": 0})
    assert flags == ["sbatch", "--parsable", "--nice=0", "run.slurm"]
    assert "--dependency=afterok:42:43_2" in executor.command(
        ["run.slurm"], resources={"clusters": "mindwell"}, dependencies=["42;mindwell", "43_2"])
    with pytest.raises(ValueError, match="selected cluster"):
        executor.command(["run.slurm"], resources={"clusters": "mindwell"}, dependencies=["42;wice"])


def test_vsc_custom_cell_uses_sealed_cpu_wrapper_and_preserves_args(tmp_path, monkeypatch):
    from decisionlift.platform.vsc import cell_executor as executor

    monkeypatch.setattr(executor.paths, "outputs_dir", lambda: tmp_path)
    argv, resources = executor.SlurmExecutor().cell_job(
        ["/container/internal/python", "-m", "decisionlift", "--root", "/folder with spaces", "cell"], "example")
    assert argv[0].endswith("framework_cell.slurm")
    assert argv[1:] == [str(executor.paths.REPO_ROOT.resolve()), "--root", "/folder with spaces", "cell"]
    assert resources["job_name"] == "example" and resources["output"].endswith("%x_%j.log")
    assert not list(tmp_path.iterdir())


def test_the_suite_owns_the_cohorts_and_paper_keeps_the_open_weight_records(monkeypatch):
    from decisionlift.evaluations.common import design

    suite = suites.load()
    assert suite.cohorts["default"] == "paper" and suite.cohort_key() == "open_weight"
    assert suite.campaign_cohort == "open_weight"
    monkeypatch.delenv("DECISIONLIFT_DECISION_COHORT", raising=False)
    assert design.cohort_name() == design.cohort_name("paper") == design.cohort_name("open_weight") == "open_weight"
    assert design.cohort_name("registered") == "registered" and design.cohort_name("all") == "all"
    monkeypatch.setenv("DECISIONLIFT_DECISION_COHORT", "paper")
    assert design.cohort_name() == "open_weight"
    assert design.cohort_record("paper") == design.cohort_record("open_weight")
    assert design.cohort_record("paper")["decision_models"] == 16


def test_a_registered_standalone_dataset_keeps_the_built_in_question_semantics(plugin_folder):
    from decisionlift.core.metadata import TaskMetadata
    from decisionlift.datasets import multabench
    from decisionlift.features.questions.question_bank import build_question_bank

    before = registry.semantics_catalog()
    plugin_folder("datasets", "toy_reviews", TOY_DATASET)
    catalog = registry.semantics_catalog()
    entries = {e["id"]: e for e in registry.load_catalog()["datasets"]}
    key = next(iter(before["datasets"]))
    item = catalog["datasets"][key]
    builtin = TaskMetadata(key, entries[key]["name"], item["raw_target"], item["task_type"],
                           tuple(c["value"] for c in item["classes"]), tuple(entries[key]["text_columns"]), ())
    toy = TaskMetadata("BIN_TEXT_TOY_REVIEWS", "Toy reviews", "label", "binary_classification", (0, 1),
                       ("review",), ())
    bank = build_question_bank([builtin, toy], load_yaml("question_design"))
    assert bank["datasets"][key]["semantics"]["semantics_version"] == multabench.semantics_catalog()["version"]
    # A dataset without source-backed meanings simply has no documented variant.
    assert "documented" not in bank["datasets"]["BIN_TEXT_TOY_REVIEWS"]["variants"]


def test_a_registered_dataset_leaves_the_meaning_swap_export_identity_unchanged(plugin_folder):
    from decisionlift.evaluations.A import meaning_swap

    before = meaning_swap._export_identity()
    plugin_folder("datasets", "toy_reviews", TOY_DATASET.replace("selected=False", "selected=True"))
    assert "BIN_TEXT_TOY_REVIEWS" in registry.datasets(selected=True)
    assert meaning_swap._export_identity() == before


def test_the_registered_a1_cohort_accepts_an_external_decision_model(plugin_folder):
    from decisionlift.evaluations.A import comparison_report

    plugin_folder("decision", "toy_decider", TOY_DECISION_MODEL)
    cfg = comparison_report.report_config("registered")
    assert "toy_decider" in cfg["comparison"]["providers"]
    released = comparison_report.report_config("open_weight")
    assert "toy_decider" not in released["comparison"]["providers"]


def test_group_a_model_tables_keep_an_external_decision_model(plugin_folder):
    """A registered model without static properties appears with missing properties."""
    import pandas as pd

    from decisionlift.evaluations.A import group_a, model_properties, synthesis

    plugin_folder("decision", "toy_decider", TOY_DECISION_MODEL)
    properties = model_properties.profile_table()
    compute = pd.DataFrame([{"provider": p, "gpu_hours_per_1000_requests": 1.0, "compute_status": "measured"}
                            for p in ("liquid", "toy_decider")])
    profile = model_properties.profile_table(compute)
    assert list(profile.provider) == [*properties.provider, "toy_decider"]
    assert profile.set_index("provider").loc["toy_decider"].isna()["parameters_billion"]
    a1 = pd.DataFrame([{"provider": p, "dataset_id": "D", "task": "classification", "metric": "classification_auc",
                        "value": 0.7}
                       for p in ("liquid", "toy_decider", "not_a_model")])
    table = group_a.model_map_table(a1, pd.DataFrame(), properties)
    assert list(table.provider) == [*properties.provider, "toy_decider"]
    assert table.set_index("provider").classification_auc["toy_decider"] == 0.7
    measures = synthesis.model_measures(a1, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), properties)
    assert list(measures.provider) == [*properties.provider, "toy_decider"]
    assert measures.set_index("provider").classification_auc["toy_decider"] == 0.7


def test_an_embedder_plugin_carries_its_own_embedding_settings(monkeypatch):
    """`encoder_config` reads `settings` from an uncatalogued embedder; the record declares it."""
    from decisionlift.features.extraction import text_embeddings
    from decisionlift.models.embedders._spec import EmbedderPlugin

    settings = {"max_tokens": 128, "batch_size": 4, "prefix": "", "pooling": "mean",
                "long_text": "chunk_mean", "normalization": "l2"}
    plugin = EmbedderPlugin(name="external_embedder", model="tests/external", revision="0" * 40,
                            dimension=8, pooling="mean", order=999, settings=settings)
    assert hash(plugin) == hash(EmbedderPlugin(name="external_embedder", model="tests/external",
                                               revision="0" * 40, dimension=8, pooling="mean", order=999))
    assert registry.embedder("e5_small_v2").settings is None
    monkeypatch.setattr(registry, "embedder", lambda name: plugin)
    cfg = text_embeddings.encoder_config("external_embedder")
    assert cfg["max_tokens"] == 128 and cfg["dimensions"] == 8 and cfg["encoder_id"] == "external_embedder"


def test_a_toy_embedder_enters_registered_b5_and_a3_and_keeps_its_own_combined_label(plugin_folder):
    plugin_folder("embedders", "toy_embedder", TOY_EMBEDDER)
    from decisionlift.evaluations.A.geometry_study import geometry_config
    from decisionlift.evaluations.common import components, gains
    from decisionlift.evaluations.common.campaign import benchmark_plan

    assert "toy_embedder" in components.frozen_encoders(["e5_small_v2"], "registered")
    assert components.frozen_encoders(["e5_small_v2"], "open_weight") == ["e5_small_v2"]
    assert "toy_embedder" in geometry_config("registered")["encoders"]
    assert geometry_config("open_weight")["encoders"] == load_yaml("A3")["encoders"]

    def b5_encoders(cohort):
        return {a.get("encoder") for a in benchmark_plan(cohort=cohort)
                if a["phase"] == "B5" and a["feature_set"] == "non_text_plus_frozen_e5"}

    assert "toy_embedder" in b5_encoders("registered")
    assert b5_encoders("open_weight") == set(load_yaml("B5")["arms"]["encoders"])
    row = {"feature_set": "non_text_plus_both_plus_frozen_e5", "provider": "m"}
    assert gains.representation({**row, "encoder": "e5_small_v2"}) == "decision+frozen/both/m"
    assert gains.representation({**row, "encoder": "toy_embedder"}) == "decision+frozen/both/toy_embedder/m"


def test_only_an_evaluation_with_entry_points_is_a_command_evaluation():
    from decisionlift.core.spec import EvaluationSpec

    common = dict(name="X1", group="A", title="x", selects=(), config=None)
    assert not isinstance(EvaluationSpec(**common), interfaces.CommandEvaluation)
    assert isinstance(EvaluationSpec(**common, entry_points=("m",)), interfaces.CommandEvaluation)
    assert isinstance(registry.evaluation("B1"), interfaces.CommandEvaluation)
    assert not isinstance(EvaluationSpec(**common), interfaces.CellEvaluation)
    assert isinstance(EvaluationSpec(**common, cell=lambda **kw: None), interfaces.CellEvaluation)
