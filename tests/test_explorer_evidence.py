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


def test_within_task_links_keep_raw_direction_and_require_the_fixed_model_roster():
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
