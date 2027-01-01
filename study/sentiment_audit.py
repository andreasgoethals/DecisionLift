"""Offline audit of the published Product Sentiment class names. See results/README.md.

Print aggregate evidence only. This check never rewrites data, prompts or release scores.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from decisionlift import api
from decisionlift.evaluations.A import comparison_report, zero_shot

DATASET = "MUL_TEXT_PRODUCT_SENTIMENT"
# Two serialisations of the same SXSW annotations, not independent samples.
_ENCODINGS = {
    "7e157e66bb588893c1c1e9e1cc14d684246d9c4fa1f47f7e02496485d534207f": "latin-1",
    "d2e5726dc93788026a0910a1c552d6e0ff1539c85b8f1aed017292391474b4ea": "utf-8-sig",
}
_ANNOTATION = "is_there_an_emotion_directed_at_a_brand_or_product"


def _unambiguous(frame, text, label):
    pairs = frame[[text, label]].dropna().drop_duplicates()
    return pairs.loc[pairs[text].ne("") & ~pairs.duplicated(text, keep=False)].set_index(text)[label]


def crosswalk(study, reference):
    """Count each exact string once, excluding conflicts in either source."""
    released = _unambiguous(study, "Product_Description", "Sentiment")
    earlier = _unambiguous(reference, "tweet_text", _ANNOTATION)
    overlap = released.index.intersection(earlier.index)
    return pd.crosstab(released.loc[overlap], earlier.loc[overlap])


def read_reference(raw):
    encoding = _ENCODINGS.get(hashlib.sha256(raw).hexdigest())
    if not encoding:
        raise ValueError("Expected the unchanged reference CSV linked in results/README.md")
    return pd.read_csv(BytesIO(raw), encoding=encoding, dtype=str, keep_default_na=False)


def alternative_labels(labels, classes):
    """Post hoc diagnostic only. Never change a class vector or the stored outcomes."""
    names = list(classes)
    left, right = names.index("Positive"), names.index("No Sentiment")
    swap = np.arange(len(names))
    swap[left], swap[right] = right, left
    return swap[labels]


def auc_sensitivity(quality):
    """Mean classification AUC per model, with the original panel and with this table omitted."""
    auc = quality[quality.metric.isin(zero_shot.CLASSIFICATION_METRICS.values())]
    scores = auc.pivot(index="provider", columns="dataset_id", values="value")
    if (DATASET not in scores or len(scores.columns) < 2 or not np.isfinite(scores.to_numpy(float)).all()):
        return pd.DataFrame()
    return pd.DataFrame({"all_datasets": scores.mean(axis=1),
                         "without_product_sentiment": scores.drop(columns=DATASET).mean(axis=1)}).reset_index()


def check_saved_answers(dataset):
    """Score the exact same joint responses twice, checking every official value first."""
    cfg = comparison_report.report_config()
    report, receipt = comparison_report.read_report(cfg, allow_previous_roster=True)
    if not receipt["status"].startswith("verified"):
        raise ValueError("A verified A1 export is required")
    settings = cfg["comparison"]
    load = zero_shot.inventory_loader(settings["artifacts"], selectors=settings.get("feature_selectors"))
    inventory = report.table("inventory")
    pins = inventory[inventory.dataset_id.eq(DATASET) & inventory.representation.eq("joint")]
    pins = pins.set_index("provider", verify_integrity=True).artifact_id
    quality = report.table("quality")
    scores = quality[quality.dataset_id.eq(DATASET)].pivot(index="provider", columns="metric", values="value")
    if scores.empty or set(pins.index) != set(scores.index):
        raise ValueError("The A1 scores and block inventory must cover the same models")
    y = zero_shot.target_values(dataset)
    flipped = alternative_labels(y, dataset.metadata.classes)
    task = dataset.metadata.task_type
    rows = []
    for model, artifact in pins.items():
        block, _ = load(DATASET, model)
        if (block is None or block.manifest["artifact_id"] != artifact
                or tuple(block.manifest["class_labels"]) != tuple(dataset.metadata.classes)):
            raise ValueError(f"{model} needs the exact A1 joint block and class order")
        values, observed = zero_shot.joint_matrix(block, task, len(y))
        if not observed.all():
            raise ValueError("Expected a complete Product Sentiment block")
        probabilities = zero_shot._normalised(values)
        bins = settings["standalone_quality"]["calibration_bins"]
        for setting, labels in (("released", y), ("swap two names", flipped)):
            metrics, _ = zero_shot.score_classification(labels, probabilities, task, bins)
            if setting == "released" and not np.allclose(
                    scores.loc[model, list(metrics)], list(metrics.values()), atol=1e-10, rtol=0):
                raise ValueError(f"Could not reproduce the released A1 scores for {model}")
            rows.append(dict(model=model, diagnostic=setting, **metrics))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Local copy of list.csv or final_data.csv")
    parser.add_argument("--scores", action="store_true", help="Also check locally available A1 blocks")
    args = parser.parse_args()
    reference = read_reference(args.reference.read_bytes())
    dataset = api.dataset(DATASET).load(allow_download=False)
    print(crosswalk(dataset.frame, reference).to_string())
    if args.scores:
        scores = check_saved_answers(dataset)
        print("Post hoc check. The release keeps the original scores.")
        print(scores.drop(columns="model").groupby("diagnostic").median().to_string())


if __name__ == "__main__":
    main()
