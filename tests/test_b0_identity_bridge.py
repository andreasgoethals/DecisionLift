"""Roster-independent B0 identities, the 46f99dc identity bridge and qualified predictors.

Synthetic acceptances exercise the real gate code; they never stand in for VSC evidence.
"""

import copy
import json
from copy import deepcopy

import pytest

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import file_sha256, write_json
from decisionlift.evaluations.common import acceptance
from decisionlift.evaluations.common import qualification as q
from decisionlift.evaluations.common.predictors import MAIN_MODELS, TEXT_MODELS
from tests.test_benchmark_qualification import reports  # noqa: F401 (fixture)

BRIDGE = (paths.REPO_ROOT / "study/qualification/bridges"
          / "evaluation_identity_e6e3cfcfa0e45618730ed2117a5c50bcc3e018828c4fe322ec79894306a1cd09.json")
#: Reviewed bridge checksum (CRLF read as LF); an edited bridge fails here and in `load_bridges`.
BRIDGE_SHA256 = "1eee095c1c61a54e152952c66cc5994f419df4db128b3fa4c0f361d09fdd92a8"
#: The 81d689f bridge: the five-predictor roster before KumoTabular left it (9 December 2026).
BRIDGE_81D689F = (paths.REPO_ROOT / "study/qualification/bridges"
                  / "evaluation_identity_a546fd4cea47604e47c02a2e9811a14f8288c9b947d83869ca098a224ec3d5c2.json")
BRIDGE_81D689F_SHA256 = "b75cd2fcb46fa67e17ea2f1f50ef7c3ee3374f5c7a6a0fd4ff7dd3a7278048ab"
#: Evaluation identity of the four-predictor paper roster (owner decision 9 December 2026).
FROZEN_EVALUATION = "075114a7e0ce47d6394df50e0cca899c60ea23e9d130899cf5425ae8eefd3fd3"
FROZEN_PROTOCOL = "645d1eae0c8220edca8691d291e840cec27f6c397e1cbb468ac94595bcd38e62"
B5_V2_EVALUATION = "f29d6fae92b51f204e0b8223d4ee18e1de72a19843f12ef72a98b031c2517e9a"
B5_V2_PROTOCOL = "4a228af423ea745ed31766c9795d7df8d2132793762f5b73d2cace1f7d93cba4"
EVALUATION_IDENTITY = "a2ae83ec9eab7e0e965915d5374982f2681e2535c364fb97b16677621a31c358"
PROTOCOL_IDENTITY = "2ca444cb7b3dc0f301c1caf0ed2891b3dd2905a7d93f7fa88944e4468b14e328"
PAPER_PREDICTORS = ("linear", "catboost", "causilo_1_5", "tabpfn_3_5")
SHARED_PREDICTORS = ("linear", "catboost", "tabpfn_3_5")
NATIVE_SYSTEMS = ("tabstar", "contexttab", "ag_mm")
REGISTERED_EXTENSIONS = ("kumo_tabular", "tabicl_v2", "limix_2", "lightgbm")


@pytest.fixture
def configuration(monkeypatch):
    original = acceptance.load_yaml
    names = ["B1", "B1/models", "B1/protocol", "B2", "B3", "B3/supervised_probe", "B4",
             "feature_creation/embedding_models",
             "A2", "A3", "A0", "B0", *acceptance.GROUP_B_CONFIGS]
    configs = {name: copy.deepcopy(original(name)) for name in names}
    monkeypatch.setattr(acceptance, "load_yaml", lambda name: configs[name])
    pyproject = copy.deepcopy(acceptance._pyproject())
    monkeypatch.setattr(acceptance, "_pyproject", lambda: pyproject)
    return configs, pyproject


def test_evaluation_identity_of_the_four_predictor_roster():
    assert tuple(acceptance.load_yaml("B1")["candidate_models"]) == PAPER_PREDICTORS
    assert tuple(acceptance.load_yaml("B4")["candidate_models"]) == NATIVE_SYSTEMS
    assert acceptance.evaluation_identity() == EVALUATION_IDENTITY
    assert acceptance.protocol_identity() == PROTOCOL_IDENTITY


def test_archived_v2_and_current_v3_differ_only_in_b5(monkeypatch):
    """Rolling back just the B5 recipe and version restores the v2 fingerprints."""
    from decisionlift.evaluations.common.data_efficiency import legacy_config

    previous_versions = acceptance.versions
    previous_loader = acceptance.load_yaml
    monkeypatch.setattr(acceptance, "versions", lambda *names: {
        k: 2 if k == "B5" else v for k, v in previous_versions(*names).items()})
    monkeypatch.setattr(acceptance, "load_yaml", lambda name: (
        legacy_config(previous_loader(name), version=2) if name == "B5" else previous_loader(name)))
    assert acceptance.evaluation_identity() == B5_V2_EVALUATION
    assert acceptance.protocol_identity() == B5_V2_PROTOCOL


@pytest.fixture
def frozen_build(tmp_path, monkeypatch):
    """Replay the archived bridges with their original build requirement and B5 grid."""
    from decisionlift.core.provenance import environment_identity
    from decisionlift.evaluations.common.data_efficiency import legacy_config

    previous_versions = acceptance.versions
    previous_loader = acceptance.load_yaml
    monkeypatch.setattr(acceptance, "versions", lambda *names: {
        k: 1 if k == "B5" else v for k, v in previous_versions(*names).items()})
    monkeypatch.setattr(acceptance, "load_yaml", lambda name: (
        legacy_config(previous_loader(name)) if name == "B5" else previous_loader(name)))

    source = (paths.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    old = tmp_path / "pyproject.toml"
    old.write_text(source.replace("setuptools>=77.0.3", "setuptools>=68"), encoding="utf-8")
    legacy = acceptance._pyproject()
    legacy["build-system"]["requires"] = ["setuptools>=68", "wheel"]
    monkeypatch.setattr(acceptance, "environment_identity", lambda path: environment_identity(old))
    monkeypatch.setattr(acceptance, "_pyproject", lambda: legacy)
    assert acceptance.evaluation_identity() == FROZEN_EVALUATION
    assert acceptance.protocol_identity() == FROZEN_PROTOCOL


def test_new_build_cannot_reuse_frozen_bridge_evidence():
    for path in (BRIDGE, BRIDGE_81D689F):
        bridge = json.loads(path.read_text(encoding="utf-8"))
        before = bridge["evaluation_identity"]
        match = q.identity_matcher(acceptance.evaluation_identity(), {before: bridge})
        for identity in (before, FROZEN_EVALUATION):
            assert not match({"evaluation_identity": identity, "job_id": "42", "model": "linear"})
        assert bridge["protocol_identity"] != acceptance.protocol_identity()
        assert bridge["predictor_identities"]["linear"] != acceptance.predictor_identity("linear")


def test_re_adding_kumo_is_a_configuration_change(frozen_build, configuration):
    """KumoTabular keeps its catalogue entry and plug-in; one roster edit restores its arms."""
    from decisionlift.core.registry import predictors
    from decisionlift.evaluations.common.campaign import benchmark_plan

    configs, _ = configuration
    assert "kumo_tabular" in predictors(family="main")
    assert "kumo_tabular" in configs["B1/models"]["models"]
    before = acceptance.predictor_identity("kumo_tabular")
    main = copy.deepcopy(configs["B1"])
    main["candidate_models"] = [*main["candidate_models"], "kumo_tabular"]
    arms = benchmark_plan(main=main, cohort="open_weight")
    paper = benchmark_plan(cohort="open_weight")
    kumo = [a for a in arms if a["model"] == "kumo_tabular"]
    assert len(kumo) == sum(a["model"] == "linear" for a in paper) and len(arms) == len(paper) + len(kumo)
    assert not any(a["model"] == "kumo_tabular" for a in paper)
    # Phases inheriting the B1 roster see the same edit; the result is the 81d689f identity.
    for name in ("B1", "B2", "B3", *acceptance.GROUP_B_CONFIGS):
        configs[name]["candidate_models"] = ["linear", "catboost", "causilo_1_5", "kumo_tabular", "tabpfn_3_5"]
    assert acceptance.predictor_identity("kumo_tabular") == before
    assert acceptance.evaluation_identity() == "a546fd4cea47604e47c02a2e9811a14f8288c9b947d83869ca098a224ec3d5c2"


def test_protocol_identity_ignores_roster_edits_but_not_protocol_edits(configuration):
    configs, pyproject = configuration
    evaluation, protocol = acceptance.evaluation_identity(), acceptance.protocol_identity()
    for name in ("B1", "B2", "B3", *acceptance.GROUP_B_CONFIGS):
        configs[name]["candidate_models"] = ["linear", "catboost"]
        if "roster_note" in configs[name]:
            configs[name]["roster_note"] = "edited"
    configs["B4"]["candidate_models"] = ["tabstar"]
    configs["B1/models"]["models"]["new_predictor"] = {"runtime": {"device": "cpu"}, "extra": "baselines"}
    pyproject["project"]["optional-dependencies"]["new-extra"] = ["new-package==1.0"]
    assert acceptance.evaluation_identity() != evaluation
    assert acceptance.protocol_identity() == protocol
    configs["B2"]["random_seed"] = 4
    assert acceptance.protocol_identity() != protocol
    configs["B2"]["random_seed"] = configuration[0]["B1"]["random_seed"]


def test_protocol_identity_binds_the_core_environment(configuration):
    _, pyproject = configuration
    protocol = acceptance.protocol_identity()
    pyproject["project"]["dependencies"] = [*pyproject["project"]["dependencies"], "extra-core==1"]
    assert acceptance.protocol_identity() != protocol


def test_predictor_identity_changes_only_for_the_edited_predictor(configuration):
    configs, pyproject = configuration
    catalog = configs["B1/models"]["models"]
    before = {name: acceptance.predictor_identity(name) for name in catalog}
    catalog["tabpfn_3_5"]["runtime"]["checkpoints"]["binary_classification"]["sha256"] = "different"
    after = {name: acceptance.predictor_identity(name) for name in catalog}
    assert {name for name in catalog if after[name] != before[name]} == {"tabpfn_3_5"}
    # An extra installs every predictor that names it; Causilo's own extra moves only Causilo.
    pyproject["project"]["optional-dependencies"]["causilo"] = ["causilo==9.9"]
    changed = {name for name in catalog if acceptance.predictor_identity(name) != after[name]}
    assert changed == {"causilo_1_5"}
    # Catalogue fields outside runtime/interface/model_generation are descriptive only.
    catalog["catboost"]["source"] = "https://example.invalid"
    assert acceptance.predictor_identity("catboost") == before["catboost"]
    with pytest.raises(ValueError, match="no catalogue entry"):
        acceptance.predictor_identity("unknown_model")
    assert acceptance.native_identity("tabstar") == acceptance.predictor_identity("tabstar")
    with pytest.raises(ValueError, match="native-text"):
        acceptance.native_identity("catboost")


def test_the_46f99dc_bridge_matches_the_frozen_protocol_and_unchanged_predictors(frozen_build):
    bridge = json.loads(BRIDGE.read_text(encoding="utf-8"))
    assert acceptance.bridge_checksum(BRIDGE) == BRIDGE_SHA256
    assert bridge["source_commit"] == "46f99dc6ccee5f532d8059b987f0dcc62cba99a2"
    assert bridge["evaluation_identity"] != acceptance.evaluation_identity()
    assert bridge["protocol_identity"] == acceptance.protocol_identity()
    for model in (*SHARED_PREDICTORS, *REGISTERED_EXTENSIONS):
        assert bridge["predictor_identities"][model] == acceptance.predictor_identity(model), model
    for model in NATIVE_SYSTEMS:
        assert bridge["predictor_identities"][model] == acceptance.native_identity(model), model
    # Causilo had no setup at 46f99dc, so no historical evidence can stand in for it.
    assert "causilo_1_5" not in bridge["predictor_identities"]
    relative = BRIDGE.relative_to(paths.REPO_ROOT).as_posix()
    assert acceptance.load_bridges([{"path": relative, "sha256": BRIDGE_SHA256}]) == {
        bridge["evaluation_identity"]: bridge}
    with pytest.raises(ValueError, match="missing or changed"):
        acceptance.load_bridges([{"path": relative, "sha256": "0" * 64}])



def test_the_81d689f_bridge_admits_five_predictor_evidence_under_the_four_predictor_roster(frozen_build):
    bridge = json.loads(BRIDGE_81D689F.read_text(encoding="utf-8"))
    assert acceptance.bridge_checksum(BRIDGE_81D689F) == BRIDGE_81D689F_SHA256
    assert bridge["source_commit"] == "81d689fc633ef25066c4c808f5aaf9529c597951"
    assert bridge["evaluation_identity"] != acceptance.evaluation_identity()
    assert bridge["protocol_identity"] == acceptance.protocol_identity()
    assert bridge["roster_at_source"]["paper_predictors"] == [*PAPER_PREDICTORS[:3], "kumo_tabular", "tabpfn_3_5"]
    for model in (*PAPER_PREDICTORS, *REGISTERED_EXTENSIONS, *NATIVE_SYSTEMS):
        assert bridge["predictor_identities"][model] == acceptance.predictor_identity(model), model
    relative = BRIDGE_81D689F.relative_to(paths.REPO_ROOT).as_posix()
    assert acceptance.load_bridges([{"path": relative, "sha256": BRIDGE_81D689F_SHA256}]) == {
        bridge["evaluation_identity"]: bridge}

def test_the_bridge_record_is_the_projection_of_a_captured_body(monkeypatch):
    """The study tool applies the current projection to an archived body; replay it on HEAD."""
    from study.qualification import bridge as tool

    body, pyproject = acceptance.evaluation_body(), acceptance._pyproject()
    catalog = acceptance.load_yaml("B1/models")["models"]
    captured = {"identity": acceptance.evaluation_identity(), "commit": "f" * 40,
                "body": json.loads(json.dumps(body)), "pyproject": pyproject,
                "catalog": json.loads(json.dumps(catalog))}
    monkeypatch.setattr(tool, "capture", lambda commit: captured)
    record = tool.bridge_record("HEAD")
    assert record["protocol_identity"] == acceptance.protocol_identity()
    assert record["predictor_identities"] == {m: acceptance.predictor_identity(m) for m in sorted(catalog)}
    assert record["roster_at_source"]["paper_predictors"] == list(acceptance.load_yaml("B1")["candidate_models"])


# ------------------------------------------------------------------ gate admission and roster

def _write(tmp_path, bodies, *, identity="current", name="review.json", **scope):
    tmp_path.mkdir(parents=True, exist_ok=True)
    evidence = []
    for i, body in enumerate(bodies):
        path = tmp_path / f"{name}_report_{i}.json"
        write_json(path, {"evaluation_identity": identity, "job_id": str(i + 1), **body})
        evidence.append({"path": path.name, "sha256": file_sha256(path)})
    accepted = tmp_path / name
    write_json(accepted, {"accepted": True, "stage": "B0", "reviewed_by": "reviewer",
                          "evaluation_identity": scope.pop("acceptance_identity", "current"),
                          "evidence": evidence, **scope})
    return accepted


def _bridge(tmp_path, *, protocol="protocol", predictors=None):
    record = {"schema": acceptance.BRIDGE_SCHEMA, "evaluation_identity": "a" * 64,
              "source_commit": "b" * 40, "protocol_identity": protocol.ljust(64, "0"),
              "predictor_identities": predictors or {m: f"id-{m}" for m in (*MAIN_MODELS, *TEXT_MODELS)}}
    path = tmp_path / "bridge.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return [{"path": str(path), "sha256": acceptance.bridge_checksum(path)}]


@pytest.fixture
def bridged_identities(monkeypatch):
    monkeypatch.setattr(q, "protocol_identity", lambda: "protocol".ljust(64, "0"))
    monkeypatch.setattr(q, "predictor_identity", lambda model: f"id-{model}")


def test_evidence_under_an_old_identity_counts_only_through_a_matching_bridge(
        tmp_path, reports, bridged_identities, monkeypatch):  # noqa: F811
    arm, bodies = deepcopy(reports)
    everyone = [*MAIN_MODELS, *TEXT_MODELS]
    old = _write(tmp_path / "unbridged", bodies, identity="a" * 64, qualified_predictors=everyone)
    with pytest.raises(ValueError, match="preflight"):
        q.benchmark_evidence(old, arm)
    signed = _write(tmp_path / "bridged", bodies, identity="a" * 64, qualified_predictors=everyone,
                    identity_bridges=_bridge(tmp_path))
    features, runtime = q.benchmark_evidence(signed, arm)
    assert runtime == {"container_id": "seal"}
    # A changed setup of the arm's predictor invalidates only that predictor's old evidence.
    monkeypatch.setattr(q, "predictor_identity", lambda model: "changed" if model == arm["model"] else f"id-{model}")
    with pytest.raises(ValueError, match="real predictor contracts"):
        q.benchmark_evidence(signed, arm)
    monkeypatch.setattr(q, "predictor_identity", lambda model: f"id-{model}")
    monkeypatch.setattr(q, "protocol_identity", lambda: "other".ljust(64, "0"))
    with pytest.raises(ValueError, match="preflight"):
        q.benchmark_evidence(signed, arm)


def test_only_signed_predictors_run_and_the_others_are_pending(tmp_path, reports):  # noqa: F811
    arm, bodies = deepcopy(reports)
    others = [m for m in (*MAIN_MODELS, *TEXT_MODELS) if m != arm["model"]]
    # The base acceptance holds the preflight and the other predictors' contracts only.
    contracts = [b for b in bodies if b.get("model") != arm["model"] and b.get("status") != "full_fold_profile_passed"]
    signed = _write(tmp_path / "partial", contracts, qualified_predictors=others)
    with pytest.raises(ValueError, match="pending qualification"):
        q.benchmark_evidence(signed, arm)
    with pytest.raises(ValueError, match="qualified_predictors"):
        q.benchmark_evidence(_write(tmp_path / "unnamed", bodies), arm)
    with pytest.raises(ValueError, match="outside the B1 and B4 candidate models"):
        q.benchmark_evidence(_write(tmp_path / "foreign", bodies,
                                    qualified_predictors=[*MAIN_MODELS, *TEXT_MODELS, "unknown"]), arm)
    # A later acceptance adds the arm's predictor without re-signing the others.
    added = [b for b in bodies if b.get("model") == arm["model"] or b.get("status") == "full_fold_profile_passed"]
    extension = _write(tmp_path / "extension", added, name="extension.json", qualified_predictors=[arm["model"]],
                       extends=[{"path": str(signed), "sha256": file_sha256(signed)}])
    features, runtime = q.benchmark_evidence(extension, arm)
    assert runtime == {"container_id": "seal"}
    # The same chain given as a list of acceptance files.
    plain = _write(tmp_path / "listed", added, name="listed.json", qualified_predictors=[arm["model"]])
    q.benchmark_evidence((plain, signed), arm)
    with pytest.raises(ValueError, match="extended B0 acceptance"):
        q.benchmark_evidence(_write(tmp_path / "changed", added, name="changed.json",
                                    qualified_predictors=[arm["model"]],
                                    extends=[{"path": str(signed), "sha256": "0" * 64}]), arm)


def test_production_manifest_pins_release_scope_without_changing_defaults(tmp_path, reports, monkeypatch):  # noqa: F811
    from decisionlift.core import platform
    from decisionlift.evaluations.common import campaign
    from decisionlift.platform.vsc import benchmark_jobs

    arm, bodies = deepcopy(reports)
    signed = _write(tmp_path, bodies, qualified_predictors=[arm["model"]],
                    decision_cohort="open_weight", production_phases=["B1"], qualified_decision_providers=["intern"])
    ref = {"path": str(signed), "sha256": file_sha256(signed)}
    example = {"phase": "B1", "model": arm["model"], "cohort": "open_weight", "b0_release": ref}
    assert benchmark_jobs._review(example) == str(signed)
    members = [{"provider": None}, {"provider": "intern"}]
    assert benchmark_jobs._review({**example, "arms": members}) == str(signed)
    with pytest.raises(ValueError, match="Provider absent"):
        benchmark_jobs._review({**example, "arms": [*members, {"provider": "alien"}]})
    for changed in ({"cohort": "paid"}, {"phase": "B2"}, {"model": "other"}, {"profile_fold": True}):
        with pytest.raises(ValueError):
            benchmark_jobs._review({**example, **changed})
    monkeypatch.setattr(campaign, "load_yaml", lambda *a: {"enabled": False})
    monkeypatch.setattr(platform, "check_if_present", lambda: {"frozen": True})
    with pytest.raises(RuntimeError, match="disabled"):
        campaign.run_arm(example, b0_release=ref)
    with pytest.raises(RuntimeError, match="disabled"):
        campaign.run_arm(example, allow_model_runs=True)
    proof = next(tmp_path.glob("review.json_report_*.json"))
    proof.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="evidence is missing or changed"):
        campaign.run_arm(example, allow_model_runs=True, cohort="open_weight", b0_release=ref)
    signed.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing or changed"):
        benchmark_jobs._review(example)


def test_plans_report_unqualified_candidates_as_pending(tmp_path, reports, monkeypatch):  # noqa: F811
    arm, bodies = deepcopy(reports)
    monkeypatch.setattr(q, "release_path", lambda name: tmp_path / (name + ".json"))
    signed = _write(tmp_path, bodies, qualified_predictors=[arm["model"]])
    monkeypatch.setattr(q, "acceptance_for", lambda setting, provider: signed)
    status = q.predictor_qualification("B1", cohort="open_weight")
    assert status["qualified"] == [arm["model"]]
    assert status["pending_qualification"] == [m for m in MAIN_MODELS if m != arm["model"]]
    monkeypatch.setattr(q, "acceptance_for", lambda setting, provider: None)
    status = q.predictor_qualification("B4", cohort="open_weight")
    assert status["qualified"] == [] and status["pending_qualification"] == list(TEXT_MODELS)
    assert "no B0 acceptance" in status["note"]

    from decisionlift.evaluations.common import campaign

    monkeypatch.setattr(q, "acceptance_for", lambda setting, provider: signed)
    planned = [{"phase": "B1", "model": m} for m in MAIN_MODELS] + [{"phase": "B4", "model": TEXT_MODELS[0]}]
    phases, pending = campaign.production_qualification(planned, cohort="open_weight")
    assert set(phases) == {"B1", "B4"}
    assert pending == {m: 1 for m in (*MAIN_MODELS, TEXT_MODELS[0]) if m != arm["model"]}


def test_sizing_reads_bridged_profiles_of_unchanged_predictors(tmp_path, bridged_identities, monkeypatch):
    from decisionlift.evaluations.common import benchmark_sizing
    from decisionlift.evaluations.common import predictions as store

    monkeypatch.setattr(acceptance, "evaluation_identity", lambda: "current")
    profile = dict(status="full_fold_profile_passed", cluster="mindwell", split_id="s", training_rows=8000,
                   predictor_columns=4, arm={"phase": "B1", "model": "catboost", "dataset_id": "d"},
                   roles=[{"role": "outer_test", "record_id": "0", "prediction_sha256": "prediction"}])
    review = _write(tmp_path, [profile], identity="a" * 64, identity_bridges=_bridge(tmp_path))
    body = dict(metadata=dict(model_id="catboost", dataset_id="d", prediction_role="outer_test", split_id="s",
                              outer_fold=0, n_train=8000, representation_feature_count=4),
                predictions={"sha256": "prediction"}, timing={"measured_wall_seconds": 100},
                resources={"peak_rss_bytes": 1, "fit_job_id": "1", "fit_cluster": "mindwell"})
    monkeypatch.setattr(store.RecordRef, "read_text", lambda self: json.dumps(body))
    assert len(benchmark_sizing.profile_records("catboost", phase="B1", cluster="mindwell", acceptance=review)) == 1
    monkeypatch.setattr(q, "predictor_identity", lambda model: "changed")
    assert benchmark_sizing.profile_records("catboost", phase="B1", cluster="mindwell", acceptance=review) == []


def test_contract_reports_become_score_records():
    from decisionlift.evaluations.contracts import scores
    from decisionlift.evaluations.contracts.fixtures import CONTRACT_VERSION, PASSED
    from decisionlift.results.schema import ScoreRecord

    folds = [{"fold": i, "record": f"store#r{i}", "rows": 36, "metric": "roc_auc", "score": 0.5 + i / 100}
             for i in range(5)]
    report = {"model": "linear", "status": PASSED, "contract_version": CONTRACT_VERSION, "job_id": 7,
              "evaluation_identity": "e", "protocol_identity": "p", "predictor_identity": "l",
              "settings": {"device": "cpu"},
              "fixtures": [{"dataset_id": "EXP0_PREDICTOR_binary", "data_identity": "fixture", "feature_case": case,
                            "outer_scores": folds} for case in ("non_text", "decision_joint")]}
    record, = scores.contract_score_records(report, commit="c" * 40, dirty=False, created="2026-12-09T00:00:00+00:00")
    assert ScoreRecord.from_dict(record.to_dict()) == record
    assert record.evaluation == "contracts" and record.evaluation_version == CONTRACT_VERSION
    assert record.component.kind == "predictor" and record.provenance.job_ids == ["7"]
    assert [c.arm for c in record.configurations] == ["decision_joint", "non_text"]
    assert record.configurations[0].metrics["roc_auc"] == pytest.approx(0.52)
    with pytest.raises(ValueError, match="passed"):
        scores.contract_score_records(report | {"status": "failed"}, commit="c" * 40)


def test_null_dataset_selection_fields_keep_the_catalogue():
    from decisionlift.core.registry import selected_entries

    catalog = {"datasets": [{"id": "a"}, {"id": "b"}]}
    for selection in (None, {"exclude": None}, {"include": None, "exclude": None}):
        assert selected_entries(catalog, {"dataset_selection": selection}) == catalog["datasets"]
    assert selected_entries(catalog, {"dataset_selection": {"include": None, "exclude": ["a"]}}) == [{"id": "b"}]
    assert selected_entries(catalog, {"dataset_selection": {"include": []}}) == []


def test_campaign_gate_cells_explain_their_scope(monkeypatch):
    from types import SimpleNamespace

    from decisionlift import cli
    from decisionlift.core import registry

    gate = SimpleNamespace(group="gates", gate_scope="campaign", components=lambda: {"predictors": ["linear"]})
    monkeypatch.setattr(registry, "evaluation", lambda name: gate)
    monkeypatch.setattr(cli.suites, "load", lambda name: SimpleNamespace(evaluations=(), gates=("B0",)))
    args = SimpleNamespace(evaluation="B0", suite="s", component="linear", dataset="all")
    with pytest.raises(ValueError, match="campaign gate"):
        cli._cell(args)


def test_old_contract_and_check_paths_are_the_framework_modules():
    from decisionlift.evaluations.common import predictor_contracts
    from decisionlift.evaluations.contracts import checks, fixtures
    from decisionlift.evaluations.gates import checks as gate_checks

    assert predictor_contracts is fixtures and gate_checks is checks
    assert (paths.REPO_ROOT / "decisionlift/evaluations/contracts/__main__.py").is_file()


def test_contract_outer_scores_record_the_held_out_row_count(tmp_path):
    """Records store the held-out count as `scores.n_observations`, not `metadata.n_test`."""
    from decisionlift.evaluations.contracts.fixtures import outer_scores

    paths = []
    for fold in (1, 0):
        path = tmp_path / f"fold{fold}.json"
        path.write_text(json.dumps({
            "metadata": {"prediction_role": "outer_test", "outer_fold": fold},
            "scores": {"n_observations": 36 + fold, "metrics": {"r2": 0.5}}}))
        paths.append(path)
    inner = tmp_path / "inner.json"
    inner.write_text(json.dumps({"metadata": {"prediction_role": "inner_validation", "outer_fold": 0},
                                 "scores": {"n_observations": 9, "metrics": {}}}))
    scores = outer_scores([*paths, inner], "regression")
    assert [(s["fold"], s["rows"], s["metric"], s["score"]) for s in scores] == [
        (0, 36, "r2", 0.5), (1, 37, "r2", 0.5)]


def test_group_b_planners_label_unqualified_roster_members_as_pending(monkeypatch):
    """Each B1-B6 plan lists every roster member as qualified or pending; no arm disappears."""
    from decisionlift.evaluations.B import B1, B4, B6

    def status(phase, *, cohort="registered", provider=None):
        candidates = q.candidate_predictors(phase, cohort=cohort)
        qualified = [m for m in candidates if m != "causilo_1_5"]
        return {"phase": phase, "acceptance": "review.json", "qualified": qualified,
                "pending_qualification": [m for m in candidates if m not in qualified]}

    # Restore just the mock, leaving the temporary storage and credential fixtures active.
    with monkeypatch.context() as planned:
        planned.setattr(q, "predictor_qualification", status)
        plan = B1.plan(cohort="open_weight")
        roster = plan["predictor_qualification"]["roster"]
        assert list(roster) == list(PAPER_PREDICTORS)
        assert roster["causilo_1_5"]["qualification"] == q.PENDING_QUALIFICATION
        causilo = sum(a["model"] == "causilo_1_5" for a in plan["arms"])
        assert causilo == roster["causilo_1_5"]["planned_arms"] > 0
        assert plan["pending_qualification_arm_count"] == causilo
        assert plan["executable_arm_count"] == len(plan["arms"]) - causilo
        assert {row["qualification"] for m, row in roster.items() if m != "causilo_1_5"} == {"qualified"}
        assert B6.plan(cohort="open_weight")["predictor_qualification"]["roster"]["causilo_1_5"]["qualification"] \
            == q.PENDING_QUALIFICATION
        native = B4.plan(cohort="open_weight")
        assert native["pending_qualification_arm_count"] == 0 and list(native["predictor_qualification"]["roster"]) == list(
            NATIVE_SYSTEMS)
    # Without any acceptance every member is pending, with the reason.
    assert not q.release_path("open_weight").is_file()
    monkeypatch.setattr(q, "acceptance_for", lambda setting, provider: None)
    plan = B1.plan(cohort="open_weight")
    assert plan["executable_arm_count"] == 0 and plan["pending_qualification_arm_count"] == len(plan["arms"])
    assert "no B0 acceptance" in plan["predictor_qualification"]["note"]
