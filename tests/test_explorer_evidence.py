"""Only compare complete panels and the registered text representations."""
import pandas as pd
import pytest

from decisionlift.reporting import benchmark, site


def test_chart_names_match_the_source_revision():
    from decisionlift.core.registry import discover

    key = "REG_TEXT_BABIES_PRICES"
    revision = discover("datasets")[key].meta.revision
    row = {"id": key, "revision": revision, "name": "Author's display name"}
    assert benchmark._dataset_names({"datasets": [row]})[key] == "Baby Products"
    row["revision"] = "older"
    assert benchmark._dataset_names({"datasets": [row]})[key] == row["name"]


def test_source_advisory_follows_exact_dataset_revision():
    from decisionlift.core.registry import discover

    key = "MUL_TEXT_PRODUCT_SENTIMENT"
    plugin = discover("datasets")[key]
    matching = {"id": key, "revision": plugin.meta.revision}
    old = dict(matching, revision="earlier")
    current, untouched = site._datasets({"datasets": [matching, old]})
    assert "Positive" in current["interpretation_note"] and "No Sentiment" in current["interpretation_note"]
    assert untouched == old
    assert "interpretation_note" not in plugin.catalog_entry
    assert "interpretation_note" not in plugin.semantics


def test_additive_panel_tracks_paired_score_differences_and_fixed_reference():
    models = pd.DataFrame([{"component": name, "kind": "decision", "revision": name*40} for name in "abc"])
    sources = {"datasets": [{"id": "test"}], "headline": {"strong_predictors": ["p"]},
               "answer_reporting": {"reference": {"a": "a"*40, "b": "b"*40}}}
    scores = pd.DataFrame([
        {"arm": "non_text_plus_frozen_e5", "component": "e5_small_v2", "variant": "per_column/32", "value": .7},
        {"arm": "non_text_plus_frozen_e5", "component": "e5_small_v2", "variant": "joint/64", "value": .9},
        *[{"arm": "non_text_plus_both_plus_frozen_e5", "component": c,
           "variant": "encoder-e5_small_v2+per_column/32", "value": v} for c, v in zip("abc", [.8, .9, .1])],
    ]).assign(dataset="test", predictor="p", metric="roc_auc", evaluation="B2")
    result, = site._complement_cells(scores, sources, models)
    assert result["models"] == 2 and result["change"] == pytest.approx(.15)
    assert site._complement_cells(scores.drop(2), sources, models) == []
    assert site._complement_cells(pd.concat([scores, scores.iloc[[0]]]), sources, models) == []
    wrong = scores.copy()
    wrong.loc[2, "metric"] = "r2"
    assert site._complement_cells(wrong, sources, models) == []
    assert site._complement_cells(scores, sources, models.drop(0)) == []


def test_rank_associations_use_intersecting_datasets_and_preserve_raw_direction():
    cells = pd.DataFrame([
        (c, d, k, v) for i, c in enumerate("abcd")
        for d, k, v in [("match", "utility", .1*i), ("match", "error", .9-.1*i),
                        ("extra", "utility", 1.-.3*i), ("excluded", "error", .01*i)]
    ], columns=["component", "dataset", "measure", "value"])
    tables = {"site_per_dataset": cells, "behaviour": pd.DataFrame(
        {"component": list("abcd"), "axis": "error", "status": ["measured"]*3+["partial"]}),
        "cost": pd.DataFrame(), "leaderboard": pd.DataFrame(), "predictor_matrix": pd.DataFrame()}
    row, = benchmark.matched_associations(tables).to_dict("records")
    assert row == {"axis": "error", "datasets": 1, "models": 3, "rho": pytest.approx(-1)}
    tables["site_per_dataset"] = cells[cells.measure != "utility"]
    assert benchmark.matched_associations(tables).empty


def test_gain_figure_requires_both_embeddings_and_keeps_raw_units_separate():
    models = pd.DataFrame([{"component": name, "kind": "decision", "revision": name*40} for name in "ab"])
    sources = {"datasets": [{"id": name} for name in ("job", "price")],
               "headline": {"strong_predictors": ["linear", "tree"]},
               "answer_reporting": {"reference": {"a": "a"*40, "b": "b"*40}}}
    rows = []
    for group, base, extra, encoder in [
        ("B2", "non_text_plus_frozen_e5", "non_text_plus_both_plus_frozen_e5", "e5_small_v2"),
        ("B3", "non_text_plus_tar", "non_text_plus_tar_plus_both", "e5_small_v2_tar"),
    ]:
        for name, metric, diff in [("job", "roc_auc", .01), ("price", "r2", -.04)]:
            for predictor in ("linear", "tree"):
                row = dict(evaluation=group, dataset=name, predictor=predictor, metric=metric, status="ok")
                rows.append(dict(row, arm=base, component=encoder, variant="per_column/32", value=.7))
                for model, offset in [("a", 0), ("b", .02)]:
                    change = diff + offset if group == "B2" else diff
                    rows.append(dict(row, arm=extra, component=model, variant=f"encoder-{encoder}+per_column/32",
                                     value=.7 + change))
    tables = {"models": models, "_sources": sources, "per_dataset": pd.DataFrame(rows)}
    actual = benchmark.matched_text_gains(tables).set_index("dataset")
    assert actual.loc["job", "B2"] == pytest.approx(.02)
    assert actual.loc["price", "B3"] == pytest.approx(-.04)
    tables["per_dataset"] = tables["per_dataset"].iloc[:-1]
    assert benchmark.matched_text_gains(tables).empty


def _reference_comparisons():
    refs = {c: c*40 for c in "abcd"}
    rows = []
    for group, arm, base, encoder in [
        ("B1", "non_text_plus_both", "non_text", None),
        ("B2", "non_text_plus_both_plus_frozen_e5", "non_text_plus_frozen_e5", "e5_small_v2"),
        ("B3", "non_text_plus_tar_plus_both", "non_text_plus_tar", "e5_small_v2_tar"),
    ]:
        shared = dict(dataset="task", predictor="tree", status="ok", metric="roc_auc", evaluation=group)
        rows.append(dict(shared, component=encoder or "tree", arm=base, value=.992,
                         variant="per_column/32" if encoder else None))
        for i, c in enumerate(refs):
            rows.append(dict(shared, component=c, arm=arm, value=.99 + (.001 if group == "B3" else -.001)*i,
                             variant=f"encoder-{encoder}+per_column/32" if encoder else None))
    tables = {"models": pd.DataFrame([dict(component=c, revision=r, kind="decision") for c, r in refs.items()]),
              "_sources": {"datasets": [{"id": "task"}], "headline": {"strong_predictors": ["tree"]},
                           "answer_reporting": {"reference": refs}},
              "site_per_dataset": pd.DataFrame({"component": list(refs), "value": range(len(refs))})
                                 .assign(dataset="task", measure="stability"),
              "per_dataset": pd.DataFrame(rows)}
    return tables


def test_incremental_gains_use_each_baseline_and_keep_the_same_models():
    tables = _reference_comparisons()
    scores = tables["per_dataset"]
    # The first model is tied. The next two decrease, but only one stays positive.
    # The fourth switches order. All augmented scores increase in absolute terms.
    for phase, base, gains in [
        ("B1", .25, [.125, .375, .25, .250]),
        ("B2", .50, [.125, .250, .125, .125]),
        ("B3", .75, [.125, .125, 0., .250]),
    ]:
        scores.loc[scores.evaluation.eq(phase), "value"] = [base, *(base + v for v in gains)]
    tables["per_dataset"] = scores.sample(frac=1., random_state=4)
    check, = benchmark.gain_order_checks(tables).to_dict("records")
    assert check == dict(dataset="task", predictor="tree", unit="AUC", models=4,
                         both_decreases=2, both_and_positive=1, median_decreases=False)
    assert benchmark.gain_order_checks(tables, margin=.125).both_decreases.item() == 0
    with pytest.raises(ValueError, match="margin"):
        benchmark.gain_order_checks(tables, margin=float("nan"))
    assert benchmark.gain_order_checks(dict(tables, per_dataset=scores.iloc[1:])).empty


def test_fixed_model_signs_keep_the_same_answer_source_and_exclude_ties():
    tables = _reference_comparisons()
    scores = tables["per_dataset"]
    result = benchmark.fixed_model_comparisons(tables).set_index("evaluation")
    assert result.loc["B3", ["comparisons", "worse_alone", "improves_together",
                             "worse_alone_but_helps"]].tolist() == [4, 4, 1, 1]
    assert result.loc["B3", "median_gain_in_these"] == pytest.approx(.001)
    assert result.loc["B3", "beats_both_references"] == 1
    assert pd.isna(result.loc["B2", "median_gain_in_these"])
    by_predictor = benchmark.fixed_model_comparisons(tables, by_predictor=True).set_index("evaluation")
    assert by_predictor.predictor.eq("tree").all()
    pd.testing.assert_frame_equal(by_predictor.drop(columns="predictor"), result)
    large = benchmark.fixed_model_comparisons(tables, margin=.001).set_index("evaluation")
    assert large.loc["B3", "worse_alone_but_helps"] == 0
    assert large.loc["B3", "improves_together"] == 0
    with pytest.raises(ValueError, match="non-negative"):
        benchmark.fixed_model_comparisons(tables, margin=-.1)
    # The only model helping alongside E5 is now also a good substitute.
    scores.loc[scores.evaluation.eq("B1") & scores.component.eq("d"), "value"] = .995
    actual = benchmark.fixed_model_comparisons(tables).set_index("evaluation")
    assert actual.loc["B3", "worse_alone_but_helps"] == 0
    assert actual.loc["B3", "beats_both_references"] == 0
    with pytest.raises(ValueError, match="Unknown predictor"):
        benchmark.fixed_model_comparisons(tables, omit_predictor="missing")
    assert benchmark.fixed_model_comparisons(dict(tables, per_dataset=scores.iloc[:-1])).empty


def test_matched_relative_gains_scale_before_averaging_and_require_every_gap():
    tables = _reference_comparisons()
    tree = tables["per_dataset"]
    second = tree.assign(predictor="ridge")
    second.loc[second.arm.eq("non_text"), "component"] = "ridge"
    extra = second.arm.eq("non_text_plus_tar")
    second.loc[extra, "value"] = .9
    tables["_sources"]["headline"]["strong_predictors"].append("ridge")
    tables["per_dataset"] = pd.concat([tree, second], ignore_index=True)
    paired = benchmark.matched_changes(tables).set_index("evaluation")
    assert paired.loc["B3", "gap_fraction"] == pytest.approx((-.0005 / .008 + .0915 / .1) / 2)
    full = tables["per_dataset"]
    full.loc[full.predictor.eq("ridge") & full.arm.eq("non_text_plus_tar"), "value"] = 1.
    paired = benchmark.matched_changes(tables).set_index("evaluation")
    assert pd.isna(paired.loc["B3", "gap_fraction"])
    assert paired.loc["B3", "change"] == pytest.approx((-.0005 - .0085) / 2)


def test_within_task_links_keep_raw_direction_and_require_the_fixed_model_roster():
    tables = _reference_comparisons()
    changes = benchmark.matched_changes(tables)
    assert changes.shape[0] == 3 and changes.family.eq("classification").all()
    assert benchmark.gain_overview(changes).set_index("evaluation").loc["B3", "delta"] == pytest.approx(-.0005)
    mixed = tables["per_dataset"].copy()
    mixed.loc[mixed.evaluation.eq("B3"), "metric"] = "r2"
    assert benchmark.matched_changes(dict(tables, per_dataset=mixed)).empty
    assert benchmark.matched_scores(dict(tables, per_dataset=mixed)) == {}
    assert benchmark.fixed_model_comparisons(dict(tables, per_dataset=mixed)).empty
    assert benchmark.within_task_links(dict(tables, per_dataset=mixed)).empty
    assert len(benchmark.matched_scores(tables)) == 3
    assert benchmark.matched_changes(dict(tables, per_dataset=mixed[mixed.evaluation != "B3"])).empty
    actual, = benchmark.within_task_links(tables).to_dict("records")
    assert [actual[k] for k in ("B1", "B2", "B3")] == pytest.approx([-1., -1., 1.])
    tables["site_per_dataset"] = tables["site_per_dataset"].iloc[:-1]
    assert benchmark.within_task_links(tables).empty


def test_training_budget_uses_complete_draw_pairs_and_excludes_other_variants():
    design = {"draws": {"128": 2}}
    frame = pd.DataFrame([
        ("p", "predictor", "non_text", "n128_draw0", .5),
        ("p", "predictor", "non_text", "n128_draw1", .75),
        ("dm", "decision", "non_text_plus_both", "n128_draw0", .8),
        ("dm", "decision", "non_text_plus_both", "n128_draw1", .65),
        ("dm", "decision", "non_text_plus_both", "n256_draw0", .99),
        ("e", "embedder", "non_text_plus_frozen_e5", "joint/64+n128_draw0", .1),
        ("e", "embedder", "non_text_plus_frozen_e5", "joint/64+n128_draw1", .2),
    ], columns=["component", "kind", "arm", "variant", "value"]).assign(
        evaluation="B5", dataset="test", status="ok", predictor="p", task_type="regression", metric="r2")
    budget = site._label_budget(frame, design)
    assert budget.attrs["budget_version"] == 1
    pd.testing.assert_frame_equal(budget, site._label_budget(frame.iloc[::-1], design))
    row, = budget.to_dict("records")
    assert row["component"] == "dm"
    assert row["draws"] == 2 and row["training_size"] == 128
    assert row["gain"] == pytest.approx(.1) and row["baseline"] == pytest.approx(.625)
    assert site._label_budget(frame.drop(0), design).empty
    assert site._label_budget(pd.concat([frame, frame.iloc[[2]]], ignore_index=True), design).empty
    frame.loc[2, "predictor"] = "other"
    assert site._label_budget(frame, design).empty


def test_frontier_requires_one_measured_hardware_and_uses_the_same_utility_as_the_board():
    from matplotlib import pyplot as plt

    metric = "gpu_seconds_per_1000_requests"
    board = pd.DataFrame({"component": list("abc"), "utility": [.3, .4, .35],
                          metric: [1., 3., 4.], "hardware": "b200"})
    assert benchmark.efficiency_figure(board.assign(hardware=["b200", "a100", "b200"]), {}, metric) is None
    assert benchmark.efficiency_figure(board, {}, "usd") is None
    fig, name, caption = benchmark.efficiency_figure(board, {}, metric)
    try:
        labels = [t.get_text() for t in fig.axes[-1].texts]
        assert name == "extraction_frontier" and "B200" in caption
        assert {"a", "b"} <= set(labels) and "c" not in labels
    finally:
        plt.close(fig)


def test_training_budget_takes_the_median_within_draw_before_averaging():
    # A different model leads each draw. Reversing the reductions would give .25 instead of .10.
    rows = []
    for draw, values in enumerate(([.1, .6, 0.], [.1, 0., .5])):
        common = dict(evaluation="B5", dataset="test", predictor="catboost", task_type="regression",
                      metric="r2", variant=f"n32_draw{draw}", status="ok")
        rows.append(dict(common, kind="predictor", arm="non_text", component="catboost", value=.3))
        for component, gain in zip("abc", values):
            rows.append(dict(common, kind="decision", arm="non_text_plus_both", component=component, value=.3 + gain))

    def typical(data):
        scores = site._label_budget(pd.DataFrame(data), {"version": 3, "draws": {32: 2}}, reference=list("abc"))
        return scores.loc[scores.arm.eq("median_per_draw"), "gain"].tolist()

    assert typical(rows) == pytest.approx([.1])
    assert typical(rows[:-1]) == []
    assert typical([*rows, rows[-1]]) == []


def test_study_chart_roster_needs_one_matching_revision_per_decision_model():
    refs = {"a": "r1", "b": "r2"}
    sources = {"answer_reporting": {"reference": refs}}
    panel = pd.DataFrame(dict(kind="decision", component=["a", "b", "new"], revision=["r1", "r2", "r3"]))
    assert benchmark.verified_reference(sources, panel) == refs
    assert not benchmark.verified_reference(sources, panel.drop(1))
    assert not benchmark.verified_reference(sources, panel.assign(revision=["r1", "another", "r3"]))
    assert not benchmark.verified_reference(sources, pd.concat([panel, panel.iloc[[0]]]))
