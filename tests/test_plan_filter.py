from decisionlift.evaluations.common.campaign import benchmark_plan


def test_scoped_plan_preserves_order_width_and_views():
    rows = benchmark_plan(cohort="open_weight")
    for phase in ("B1", "B2", "B3", "B4", "B5", "B6"):
        model = next(row["model"] for row in rows if row["phase"] == phase)
        expected = [r for r in rows if r["phase"] == phase and r["model"] == model]
        assert benchmark_plan(cohort="open_weight", only_phase=phase, only_model=model) == expected
