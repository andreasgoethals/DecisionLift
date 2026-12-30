"""The compute ledger reports compute time only, from Slurm accounting."""

from decisionlift.platform.vsc.compute_ledger import parse_sacct, stage_of, summarize

SAMPLE = "\n".join([
    "11781957|decisionlift-features|COMPLETED|39384|billing=14,cpu=14,gres/gpu=1,mem=112000M,node=1|gpu_b200|"
    "2026-11-10T03:55:13|2026-11-10T14:51:37|mindwell|sbatch --parsable --clusters=mindwell "
    "scripts/slurm/feature_creation.slurm decision3 decision3 /gpfs1/scratch/x MUL_TEXT_WINE_REVIEW",
    "11781951|decisionlift-features|FAILED|22848|cpu=14,gres/gpu=1|gpu_b200|a|b|mindwell|"
    "sbatch scripts/slurm/feature_creation.slurm decision3 decision3 /x MUL_TEXT_US_ACCIDENTS",
    "11784791|decisionlift-scratch-release|COMPLETED|3600|cpu=2,mem=16000M|batch_graniterapids|a|b|mindwell|"
    "sbatch scripts/slurm/0_scratch_release.slurm kev --apply",
    "11784212|creditpfn-pd-train|COMPLETED|5400|cpu=8,gres/gpu=1|gpu_b200|a|b|mindwell|sbatch x",
    "11789999|decisionlift-benchmark|RUNNING|100|cpu=8,gres/gpu=1|gpu_b200|a|Unknown|mindwell|sbatch y",
    "11785143|decisionlift-feature-recovery-qa|CANCELLED by 1|60|cpu=3|batch|a|b|mindwell|sbatch z|with|pipes",
])


def test_short_array_aliases_follow_the_signed_manifest_phase():
    line = SAMPLE.splitlines()[0].split("sbatch")[0].replace("decisionlift-features", "DL-s30gp-ca-B5")
    source = f"/frozen/DecisionLift/output/manifests/execution_sources/{'a' * 40}"
    manifest = f"/data/DecisionLift/output/B/B0/manifests/arrays/{'b' * 64}.json"
    command = (f"sbatch {source}/scripts/slurm/benchmark_array.slurm {manifest} "
               f"{'b' * 64} DecisionLift /work B0")
    assert parse_sacct(line + command)[0]["stage"] == "qualification"
    cpu = command.replace("B0", "B5").replace(" DecisionLift /work", " linear /work")
    assert parse_sacct(line + cpu)[0]["stage"] == "benchmark"
    for bad in (command.replace("/B0/", "/B5/"), command.replace("b" * 64, "d" * 64, 1),
                command.replace("a" * 40, "truncated"), command.replace("/data/", "/data/../"),
                command.replace("/frozen/DecisionLift", "/frozen/another"), command + " other"):
        assert not parse_sacct(line + bad)
    assert not parse_sacct((line + command).replace("DL-s30gp-ca-B5", "other"))


def test_pinned_study_tasks_distinguish_replay_and_preflight():
    line = SAMPLE.splitlines()[0].split("sbatch")[0].replace("decisionlift-features", "DL-p30-sd2pilot")
    root = "/data/DecisionLift"
    package = root + "/qualification/task-" + "c" * 12
    cpu = f"sbatch {package}/run.sh {root} {package} preflight {'c' * 64} {'d' * 40}"
    gpu = f"sbatch {package}/run.sh {'a' * 64} {root} {package} run {'c' * 64} table"
    assert parse_sacct(line + cpu)[0]["stage"] == "qualification"
    assert parse_sacct(line + gpu)[0]["stage"] == "label_free_studies"
    assert parse_sacct(line + cpu.replace("preflight", "geometry"))[0]["stage"] == "label_free_studies"
    assert parse_sacct(line + gpu.replace("c" * 64, "b" * 64))[0]["stage"] == "infrastructure"
    assert parse_sacct(line + gpu.replace(" run ", " other "))[0]["stage"] == "infrastructure"


def test_short_fixture_name_requires_a_matching_frozen_study_submission():
    line = ("9|dl-b0-ag_mm|COMPLETED|900|cpu=8,gres/gpu=1|gpu_b200|a|b|mindwell|sbatch "
            f"/data/DecisionLift/output/manifests/execution_sources/{'b' * 40}"
            "/scripts/slurm/B0_predictor.slurm ag_mm ag_mm /scratch")
    assert parse_sacct(line)[0]["stage"] == "qualification"
    assert not parse_sacct(line.replace("DecisionLift", "another_project"))
    assert not parse_sacct(line.replace("dl-b0-ag_mm", "dl-b0-tabstar"))
    assert not parse_sacct(line + " 'bad quote")


def test_expansion_preflight_and_fixtures_require_the_correct_frozen_scripts():
    prefix = "10|dl-b0-add-{}|{}|90|{}|{}|a|b|mindwell|sbatch "
    frozen = f"/data/DecisionLift/output/manifests/execution_sources/{'8' * 40}/scripts/slurm/"
    cpu = prefix.format("preflight", "COMPLETED", "cpu=24", "batch_graniterapids") + frozen
    preflight = cpu + "B0_preflight.slurm /project starlord_added"
    fixture = cpu.replace("add-preflight", "add-catboost") + "B0_predictor_cpu.slurm catboost catboost /project"
    gpu = (prefix.format("causilo_1_5", "FAILED", "cpu=8,gres/gpu=1", "gpu_b200") + frozen
           + "B0_predictor.slurm causilo_1_5 causilo_1_5 /project")
    jobs = parse_sacct("\n".join((preflight, fixture, gpu)))
    assert [job["stage"] for job in jobs] == ["qualification"] * 3
    assert [job["gpu_hours"] for job in jobs] == [0, 0, 90 / 3600]
    assert not parse_sacct(gpu.replace("causilo_1_5 /project", "unrelated /project"))
    assert not parse_sacct(preflight.replace("/DecisionLift/", "/unrelated/"))
    assert not parse_sacct(fixture.replace("B0_predictor_cpu", "B0_preflight"))
    assert not parse_sacct(gpu.replace("|FAILED|", "|PENDING|"))


def test_only_terminal_project_jobs_are_counted_with_allocated_resources():
    rows = parse_sacct(SAMPLE)
    assert [r["job_id"] for r in rows] == ["11781957", "11781951", "11784791", "11785143"]
    first = rows[0]
    assert first["decision_model"] == "decision3" and first["gpus"] == 1 and first["cpus"] == 14
    assert [r["dataset_id"] for r in rows] == ["MUL_TEXT_WINE_REVIEW", "MUL_TEXT_US_ACCIDENTS", None, None]
    assert abs(first["gpu_hours"] - 39384 / 3600) < 1e-9
    assert rows[2]["gpus"] == 0 and rows[2]["cpu_core_hours"] == 2.0
    assert rows[3]["state"] == "CANCELLED"


def test_extension_receipts_and_requeued_allocations():
    from decisionlift.platform.vsc.compute_ledger import unique_jobs

    gpu = SAMPLE.splitlines()[0].split("sbatch")[0]
    cmd = "sbatch /qualification/check/run.sh /project /pack /check features table /q/bison_1/review.json HASH 10"
    first, = parse_sacct(gpu + cmd)
    assert (first["decision_model"], first["dataset_id"]) == ("bison_1", "table")
    again = dict(first, start="2026-11-11T00:00:00")
    assert unique_jobs([first, first, again]) == [first, again]


def test_feature_job_without_dataset_selects_the_full_workload():
    line = SAMPLE.splitlines()[0].replace(" /gpfs1/scratch/x MUL_TEXT_WINE_REVIEW", "")
    row, = parse_sacct(line)
    assert row["decision_model"] == "decision3" and row["dataset_id"] is None


def test_summary_separates_successful_from_all_attempts():
    summary = {(s["stage"], s["decision_model"]): s for s in summarize(parse_sacct(SAMPLE))}
    decision3 = summary[("decision_feature_creation", "decision3")]
    assert decision3["jobs"] == 2 and decision3["successful_jobs"] == 1
    assert abs(decision3["gpu_hours"] - (39384 + 22848) / 3600) < 1e-9
    assert abs(decision3["successful_gpu_hours"] - 39384 / 3600) < 1e-9


def test_stage_mapping_prefers_specific_prefixes():
    assert stage_of("decisionlift-exp0-stage-gpfs") == "decision_feature_creation"
    assert stage_of("decisionlift-exp0-contracts") == "qualification"
    assert stage_of("decisionlift-tar-pca") == "tar"
    assert stage_of("jevpfn-A1-outputs") == stage_of("decisionlift-A1-outputs") == "label_free_studies"
    assert stage_of("creditpfn-x") is None


def test_live_phase_names_and_typed_gpu_resources():
    for phase in range(1, 7):
        assert stage_of(f"decisionlift-B{phase}-catboost") == "benchmark"
    assert stage_of("jevpfn-B0-profiles-B1-linear") == "qualification"
    assert stage_of("decisionlift-B0-prepare-probe") == "label_trained_classifier"
    assert stage_of("decisionlift-scores-B2") == "result_export"
    assert stage_of("decisionlift-audit") == stage_of("decisionlift-B11") == "other"
    sample = SAMPLE.splitlines()[0]
    for resources in ("gres/gpu:b200=1", "gres/gpu=1,gres/gpu:b200=1"):
        assert parse_sacct(sample.replace("gres/gpu=1", resources))[0]["gpus"] == 1


def test_long_campaign_uses_bounded_windows_and_counts_boundary_jobs_once(monkeypatch):
    from datetime import date, timedelta

    from decisionlift.platform.vsc import compute_ledger

    calls = []

    def accounting(cmd, **kwargs):
        calls.append(cmd)
        return SAMPLE

    monkeypatch.setattr(compute_ledger.subprocess, "check_output", accounting)
    since = date.today() - timedelta(days=61)
    assert compute_ledger.collect(str(since), clusters=("mindwell",)) == parse_sacct(SAMPLE)
    assert len(calls) == 3
    assert all("--duplicates" in call for call in calls)
    assert f"--endtime={since + timedelta(days=28)}" in calls[0]
    assert f"--starttime={since + timedelta(days=28)}" in calls[1]
    assert "--endtime=now" in calls[2]


def test_grouped_campaign_needs_a_matching_worker_and_counts_allocations_once(tmp_path):
    from decisionlift.platform.vsc.compute_ledger import _panel_plan

    project = "/storage/DecisionLift"
    root = project + "/qualification/"
    prefix = SAMPLE.splitlines()[0].split("sbatch")[0].replace("decisionlift-features", "DL-p28-gpu")
    script = f"sbatch {root}private/scripts/slurm/gpu_worker.sh {root}groups28-123/group.sh "
    common = f"{project} {root}panel28-demo strands_decider_31b 11"
    line = f"{prefix}{script}{'a' * 64} {common} gpu {'b' * 64} 2"
    row, = parse_sacct(line)
    assert (row["stage"], row["decision_model"], row["dataset_id"]) == (
        "decision_feature_creation", "strands_decider_31b", None)
    assert row["dataset_ids"] is None
    plan = tmp_path / "plan.tsv"
    plan.write_text("".join(f"T_{i} 10 5 1 {'a' * 64} {i % 4} 60\n" for i in range(10)))
    signature, groups = _panel_plan(plan)
    plans = {signature: groups}
    assert groups == {0: ["T_0"], 1: ["T_1"], 2: ["T_2", "T_6"], 3: ["T_3"],
                      4: ["T_4", "T_8"], 5: ["T_5", "T_9"], 6: ["T_7"]}
    assert parse_sacct(line, plans=plans)[0]["dataset_ids"] is None
    assert parse_sacct(line.replace("b" * 64, signature), plans=plans)[0]["dataset_ids"] == ["T_2", "T_6"]
    assert not parse_sacct(line.replace("DecisionLift", "other"))
    assert not parse_sacct(line.replace("DecisionLift/qualification/", "DecisionLift/qualification/../"))
    views = line.replace("p28-gpu", "p28-views").replace(" gpu ", " cpu ").replace("a" * 64 + " ", "")
    assert parse_sacct(views)[0]["stage"] == "result_export"
    assert parse_sacct(line.replace("p28-gpu", "p28-replay"))[0]["stage"] == "label_free_studies"


def test_feature_job_understands_panel_and_seed_approval_paths():
    gpu = SAMPLE.splitlines()[0].split("sbatch")[0]
    line = "sbatch /qualification/check/run.sh /project /pack /check features table /q/bison_1/table.json HASH 10"
    row, = parse_sacct(gpu + line)
    assert (row["decision_model"], row["dataset_id"]) == ("bison_1", "table")
    assert parse_sacct(gpu + line.replace("table.json", "other.json"))[0]["decision_model"] is None
    seed = ("sbatch --job-name=decisionlift-features-elephant_1 /storage/DecisionLift/qualification/job/worker.sh "
            "/project /gpu HASH features table /q/ele-gate/pilot-review.json HASH 10")
    assert parse_sacct(gpu + seed)[0]["decision_model"] == "elephant_1"


def test_scratch_qualification_needs_the_historical_worker_tree_and_counts_requeues():
    sample = SAMPLE.splitlines()[0].split("sbatch")[0].replace("decisionlift-features", "DL-b200")
    cmd = "sbatch /gpfs1/scratch/123/vsc12345/DL-compact-23dec-123abc/try09/smoke.sh"
    row, = parse_sacct(sample.replace("COMPLETED", "REQUEUED") + cmd)
    assert row["stage"] == "qualification" and row["gpu_hours"] == 39384 / 3600
    assert not parse_sacct(sample + cmd.replace("DL-compact", "other"))
    assert not parse_sacct(sample + cmd.replace("try09", "../try09"))
    assert not parse_sacct(sample.replace("DL-b200", "different") + cmd)


def test_signed_workers_preserve_which_dataset_ran_without_claiming_an_entire_panel():
    sample = SAMPLE.splitlines()[0].split("sbatch")[0].replace("decisionlift-features", "DL-p29-eg-01")
    root = "/storage/DecisionLift"
    package = root + "/qualification/build"
    command = (f"sbatch {package}/worker.sh {'b' * 64} {root} {package} {'c' * 64} features "
               f"table {root}/qualification/plan/new_model/table.json {'a' * 64} 20")
    row, = parse_sacct(sample + command)
    assert (row["stage"], row["decision_model"], row["dataset_id"]) == ("decision_feature_creation", "new_model", "table")
    assert not parse_sacct(sample + command.replace("DecisionLift", "unrelated"))
    assert parse_sacct(sample + command.replace("c" * 64, "malformed"))[0]["stage"] != "decision_feature_creation"
