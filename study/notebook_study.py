"""Read-only, phase-specific notebook tables; planned work is never predictive evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift.api import load_yaml, paths
from decisionlift.evaluations.common.campaign import benchmark_plan
from decisionlift.evaluations.common.endpoints import HEADLINES
from decisionlift.evaluations.common.features import DECISION_FEATURE_SETS
from decisionlift.evaluations.common.gains import validate_outer_folds

RECIPE = ["phase", "dataset_id", "model_id", "feature_set", "provider", "encoder",
          "pca_scope", "pca_components", "view"]
IDENTITY = ["arm_id", "phase", "dataset_id", "task_type", "model_id", "checkpoint_id",
            "feature_set", "provider", "encoder", "pca_scope", "pca_components", "split_id"]


def planned_coverage(folds, phase):
    plan = pd.DataFrame(benchmark_plan())
    plan = plan[plan.phase.eq(phase)].rename(columns={"model": "model_id"}).copy()
    for name in RECIPE:
        if name not in plan:
            plan[name] = None
    plan = plan[RECIPE].copy()
    plan["view"] = plan["view"].fillna("main")
    plan["complete"] = False
    if not folds.empty:
        observed = folds[folds.phase.isin(plan.phase.unique()) & folds.metric.eq(folds.task_type.map(HEADLINES))]
        observed = observed.copy()
        if "view" not in observed:
            observed["view"] = "main"
        observed["view"] = observed["view"].fillna("main")
        validate_outer_folds(observed.outer_fold)
        if observed.duplicated(["arm_id", "outer_fold"]).any():
            raise ValueError("Duplicate headline record within a fold")
        observed["defined"] = np.isfinite(observed.value.to_numpy(dtype=float, na_value=np.nan))
        by_arm = observed.groupby(RECIPE + ["arm_id"], dropna=False).agg(
            outer_folds=("outer_fold", "nunique"), defined_folds=("defined", "sum")
        ).reset_index()
        if by_arm.duplicated(RECIPE).any():
            raise ValueError("Multiple campaigns match a planned recipe; select one campaign")
        # groupby turns all-null object keys into floats. Match nullable recipe
        # fields explicitly instead of making completion depend on pandas dtypes.
        for name in RECIPE:
            if name == "pca_components":
                plan[name] = pd.to_numeric(plan[name], errors="raise").astype(float)
                by_arm[name] = pd.to_numeric(by_arm[name], errors="raise").astype(float)
            else:
                plan[name] = plan[name].astype("string")
                by_arm[name] = by_arm[name].astype("string")
        plan = plan.drop(columns="complete").merge(by_arm, on=RECIPE, how="left", validate="many_to_one")
        plan["complete"] = plan.outer_folds.eq(5) & plan.defined_folds.eq(5)
    return plan.groupby(["dataset_id", "model_id"], dropna=False).agg(
        planned=("complete", "size"), completed=("complete", "sum")
    ).reset_index()


def headline_summary(folds):
    if folds.empty:
        return pd.DataFrame(columns=IDENTITY + ["metric", "mean", "descriptive_fold_sd", "defined_folds"])
    table = folds[folds.metric.eq(folds.task_type.map(HEADLINES))]
    validate_outer_folds(table.outer_fold)
    if table.duplicated(["arm_id", "outer_fold", "metric"]).any():
        raise ValueError("Duplicate headline record within a fold")
    finite = np.isfinite(table.value.to_numpy(dtype=float, na_value=np.nan))
    return table.loc[finite].groupby(IDENTITY + ["metric"], dropna=False, observed=True).value.agg(
        mean="mean", descriptive_fold_sd="std", defined_folds="count"
    ).reset_index().loc[lambda x: x.defined_folds.eq(5)]


def artifact_coverage():
    from decisionlift.api import analysis_entries
    from decisionlift.features.stores.portable_features import notebook_inventory

    main = load_yaml("B1")
    rows = []
    for entry in analysis_entries(main):
        inventory = notebook_inventory(entry["id"])
        for provider in main["candidate_extractors"]:
            selected = inventory[inventory.provider.eq(provider)]
            rows.append({"dataset_id": entry["id"], "model_id": provider, "planned": 2,
                         "completed": selected.representation.nunique()})
    return pd.DataFrame(rows)


def burden_table(folds, phases):
    if folds.empty:
        return pd.DataFrame()
    wanted = ["seconds.fit", "seconds.predict", "columns.representation"]
    table = folds[folds.phase.isin(phases) & folds.metric.isin(wanted)]
    # Timings from folds that shared a device with other fits are not burden measures;
    # a configuration then lacks five exclusive folds and is left out below.
    shared = folds[folds.metric.eq("resources.device_workers") & folds.value.gt(1)]
    if not shared.empty and not table.empty:
        keys = IDENTITY + ["outer_fold"]
        flagged = table.merge(shared[keys].drop_duplicates(), on=keys, how="left", indicator=True)
        table = table[~(flagged["_merge"].eq("both").to_numpy()
                        & table.metric.str.startswith("seconds.").to_numpy())]
    if table.empty:
        return pd.DataFrame()
    means = table.groupby(IDENTITY + ["metric"], dropna=False).value.agg(mean="mean", n="count").reset_index()
    means = means[means.n.eq(5)]
    return means.pivot(index=IDENTITY, columns="metric", values="mean").reset_index()


def cross_system_contrasts(folds):
    """Every fixed representation versus each native system; descriptive, no winner."""
    if folds.empty:
        return pd.DataFrame()
    data = folds[folds.metric.eq(folds.task_type.map(HEADLINES))].copy()
    counts = data.groupby("arm_id").value.count()
    data = data[data.arm_id.isin(counts[counts.eq(5)].index)]
    keys = ["dataset_id", "task_type", "split_id", "outer_fold", "metric"]
    native = data[data.phase.eq("B4") & data.feature_set.eq("original_features")]
    other = data[(data.phase.eq("B1") & data.feature_set.isin(DECISION_FEATURE_SETS))
                 | data.phase.isin(["B2", "B3"])]
    if native.empty or other.empty:
        return pd.DataFrame()
    if native.duplicated(keys + ["model_id"]).any():
        raise ValueError("Multiple native reference recipes; select one campaign")
    matched = other.merge(native[keys + ["model_id", "checkpoint_id", "value"]].rename(
        columns={"model_id": "reference_model", "checkpoint_id": "reference_checkpoint",
                 "value": "reference_value"}), on=keys, how="inner", validate="many_to_many")
    matched["difference"] = matched.value - matched.reference_value
    matched["family"] = matched.phase.map({"B1": "Decision", "B2": "Embedding", "B3": "TAR"})
    matched.loc[matched.feature_set.eq("non_text"), "family"] = "Non-text"
    return matched




def contrast_summary(table):
    """Small complete-dataset rollups, retaining recipe/cohort identities, no selection."""
    if table.empty:
        return pd.DataFrame()
    names = ["model_id", "checkpoint_id", "task_type", "provider", "feature_set", "encoder", "pca_scope",
             "pca_components", "reference_model", "reference", "comparison_id",
             "reference_checkpoint", "embedding_comparison_id", "metric"]
    keys = [k for k in names if k in table]
    means = table.groupby(keys + ["dataset_id", "split_id"], dropna=False).agg(
        effect=("difference", "mean"), defined=("difference", "count"), folds=("outer_fold", "nunique")
    ).reset_index()
    means = means[means.defined.eq(5) & means.folds.eq(5)]
    if means.empty:
        return pd.DataFrame()
    if means.duplicated(keys + ["dataset_id"]).any():
        raise ValueError("Multiple splits match a comparison; select one campaign")
    return means.groupby(keys, dropna=False).agg(
        mean_difference=("effect", "mean"), median_difference=("effect", "median"),
        datasets=("dataset_id", "nunique"), dataset_ids=("dataset_id", lambda v: ", ".join(sorted(v)))
    ).reset_index()


def _latest_fixture(reports):
    if not reports:
        return None, {}
    native = [(p, r) for p, r in reports if r.get("cluster") and str(r.get("job_id", "")).isdigit()]
    if native and len({r["cluster"] for _, r in native}) == 1:
        # A transfer can change filesystem timestamps. Slurm IDs order these same-cluster attempts.
        return max(native, key=lambda item: (int(item[1]["job_id"]), item[0].name))
    return max(reports, key=lambda item: (item[0].stat().st_mtime_ns, item[0].name))


def _compatible_identity(current):
    """The study's recorded protocol comparisons support an inventory, never admission."""
    from decisionlift.evaluations.common.acceptance import bridge_checksum, load_bridges
    from decisionlift.evaluations.common.qualification import identity_matcher

    folder = Path(__file__).parent / "qualification" / "bridges"
    references = [{"path": str(path.resolve()), "sha256": bridge_checksum(path)}
                  for path in sorted(folder.glob("evaluation_identity_*.json"))]
    return identity_matcher(current, load_bridges(references))


def _passing_profile_identities(folder, compatible):
    """Identify completed arms, preserving the evaluation and runtime that produced each."""
    from decisionlift.api import digest

    evidence = set()
    for path in folder.glob("profile_*.json"):
        body = json.loads(path.read_text(encoding="utf-8"))
        if (body.get("evaluation_identity") and body.get("runtime_identity")
                and body.get("status") == "full_fold_profile_passed"):
            evidence.add((digest(body["arm"]), body["evaluation_identity"],
                          digest(body["runtime_identity"]), compatible(body)))
    return evidence


def _frozen_review(archive, cohort, *, scope=None):
    """Read one checksum-bound historical decision, without authorising execution."""
    from decisionlift.api import digest, file_sha256, reviewed_acceptance

    folder = archive.parent.parent
    if not archive.is_file() or file_sha256(archive) != archive.stem.rsplit("-", 1)[-1]:
        raise ValueError("Missing or changed archived B0 review")
    body = reviewed_acceptance(archive, stage="B0",
                               expected={"decision_cohort": cohort, "profile_scope": scope})
    phases = body["production_phases"]
    if scope and phases != [scope]:
        raise ValueError("Unexpected phase in scoped B0 review")
    frozen = body.get("frozen", {})
    if not frozen.get("frozen") or not frozen.get("git_head"):
        raise ValueError("B0 review does not name a frozen revision")
    profiles, contracts, preflight = set(), set(), 0
    profiled = set()
    for item in body["evidence"]:
        target = (archive.parent / item["path"]).resolve()
        if target.parent != folder.resolve():
            raise ValueError("A local B0 evidence file must be in the campaign manifests")
        doc = json.loads(target.read_bytes())
        if doc.get("status") == "predictor_contracts_passed_requires_full_fold_profile":
            contracts.add(doc["model"])
        elif doc.get("status") == "full_fold_profile_passed":
            arm = doc["arm"]
            if arm["phase"] not in phases:
                raise ValueError("B0 profile outside the reviewed phases")
            profiled.add(arm["model"])
            profiles.add(digest(arm))
        elif doc.get("status") == "preflight_passed":
            preflight += 1
        else:
            raise ValueError("Unexpected report in the frozen B0 acceptance")
    approved = set(body["qualified_predictors"])
    if (preflight != 1 or contracts != approved or profiled != approved or not approved
            or len(body["evidence"]) != 1 + len(contracts) + len(profiles)):
        raise ValueError("B0 approval does not match the recorded evidence")
    row = {"revision": frozen["git_head"][:12], "review_sha256": file_sha256(archive),
           "verification_job": str(body["verification_job"]), "contracts": len(contracts),
           "profiles": len(profiles), "models": sorted(approved), "preflight": "passed",
           "reviewed_at": body["reviewed_at"], "phases": phases}
    return row, profiles, body


def recorded_campaign(*, cohort, plan):
    """Show the original and scoped approvals separately. Their profiles can overlap."""
    from decisionlift.api import digest, file_sha256

    folder = paths.phase_path("B0", "manifests") / "accepted"
    latest = folder / f"{cohort}.json"
    if not latest.is_file():
        return None
    archive = folder / f"{cohort}-{file_sha256(latest)}.json"
    row, profiles, body = _frozen_review(archive, cohort)
    updates = []
    for path in folder.glob(f"{cohort}-B5-*.json"):
        extra, _, scoped = _frozen_review(path, cohort, scope="B5")
        if (body.get("qualified_decision_providers") != scoped.get("qualified_decision_providers")
                or body.get("decision_model_versions") != scoped.get("decision_model_versions")):
            raise ValueError("Different decision cohort in the scoped B0 review")
        updates.append(extra)
    expected = {digest(arm) for arm in plan}
    return {**row, "pending": sorted(body.get("pending_qualification", [])), "expected_profiles": len(expected),
            "matches_plan": bool(expected) and profiles == expected and not body.get("pending_qualification")
                            and set(row["models"]) == {a["model"] for a in plan},
            "b5_reviews": sorted(updates, key=lambda report: report["reviewed_at"])}


def predictor_evidence(*, cohort=None, plan=None):
    from decisionlift.api import digest
    from decisionlift.evaluations.common.acceptance import evaluation_identity
    from decisionlift.evaluations.common.design import cohort_name
    from decisionlift.evaluations.common.qualification import (
        PENDING_QUALIFICATION,
        predictor_qualification,
        profile_plan,
    )

    cohort = cohort_name(cohort)
    current = evaluation_identity()
    # The signed B0 roster, as the acceptance check reports it: unqualified members are shown.
    signed = {m for phase in ("B1", "B4") for m in predictor_qualification(phase, cohort=cohort)["qualified"]}
    catalog = load_yaml("B1/models")["models"]
    folder = paths.phase_path("B0", "manifests")
    required = profile_plan(cohort=cohort) if plan is None else plan
    compatible = _compatible_identity(current)
    evidence = _passing_profile_identities(folder, compatible)
    profiles = {(arm, runtime) for arm, _, runtime, matches in evidence if matches}
    earlier = {arm for arm, revision, _, _ in evidence if revision != current}
    current_profiles = {(arm, runtime) for arm, revision, runtime, _ in evidence if revision == current}
    rows = []
    for model in (*load_yaml("B1")["candidate_models"],
                  *load_yaml("B4")["candidate_models"]):
        reports = []
        for filename in folder.glob(f"predictor_{model}_*.json"):
            body = json.loads(filename.read_text(encoding="utf-8"))
            reports.append((filename, body))
        matching = [(p, b) for p, b in reports if b.get("model") == model and compatible(b)]
        path, body = _latest_fixture(matching or reports)
        contract_passed = bool(matching and body.get("runtime_identity")) and (
            body.get("status") == "predictor_contracts_passed_requires_full_fold_profile")
        needed = {digest(arm) for arm in required if arm["model"] == model}
        runtime = digest(body.get("runtime_identity"))
        passed = sum((key, runtime) in profiles for key in needed) if contract_passed else 0
        rows.append({
            "model": model,
            "qualification": "qualified" if model in signed else PENDING_QUALIFICATION,
            "decision_cohort": cohort,
            "configured_packages": json.dumps(catalog[model]["runtime"]["packages"]),
            "contract_status": body.get("status", "not found locally"),
            "current_evaluation_identity": body.get("evaluation_identity") == current if body else None,
            "contract_passed": contract_passed,
            "profiles_passed": passed,
            "profiles_via_bridge": (passed - sum((key, runtime) in current_profiles for key in needed)
                                    if contract_passed else 0),
            "matching_profiles_from_earlier_versions": len(needed & earlier),
            "profiles_required": len(needed),
            "full_fold_profile": bool(needed) and passed == len(needed),
            "source": str(path) if path else None,
        })
    return pd.DataFrame(rows)


def profile_evidence(predictors=None, profiles=None, plan=None, *, cohort=None):
    """B0 full-fold profiles per predictor and arm family: required versus passed.

    A profile needs the exact arm and fixture runtime, with a matching evaluation or
    compatible protocol and predictor identities. This does not sign off on the predictions.
    """
    from decisionlift.api import digest
    from decisionlift.evaluations.common.acceptance import evaluation_identity
    from decisionlift.evaluations.common.design import cohort_name
    from decisionlift.evaluations.common.qualification import kumo_override_arm, profile_plan
    from study.study_audit import FEATURE_FAMILY

    cohort = cohort_name(cohort)
    plan = profile_plan(cohort=cohort) if plan is None else plan
    predictors = predictor_evidence(cohort=cohort) if predictors is None else predictors
    if profiles is None:
        current = evaluation_identity()
        receipts = _passing_profile_identities(paths.phase_path("B0", "manifests"), _compatible_identity(current))
        evidence = {(arm, runtime) for arm, _, runtime, matches in receipts if matches}
    else:
        evidence = {(key, digest(body["runtime_identity"])) for key, body in profiles.items()
                    if body.get("runtime_identity")}
    runtimes = {}
    for row in predictors.itertuples():
        if row.source and row.contract_passed:
            runtime = json.loads(Path(row.source).read_text(encoding="utf-8")).get("runtime_identity")
            if runtime:
                runtimes[row.model] = digest(runtime)
    override = kumo_override_arm(plan)
    override_key = digest(override) if override else None
    rows = []
    for arm in plan:
        key = digest(arm)
        family = FEATURE_FAMILY.get(arm["feature_set"], arm["feature_set"])
        if arm.get("phase") == "B5":
            family = "training size"
        if key == override_key:
            family = "Kumo override"
        rows.append({"model": arm["model"], "family": family, "dataset_id": arm["dataset_id"],
                     "passed": (key, runtimes.get(arm["model"])) in evidence})
    table = pd.DataFrame(rows)
    return table.groupby(["model", "family"], as_index=False).agg(
        required=("passed", "size"), passed=("passed", "sum"))
