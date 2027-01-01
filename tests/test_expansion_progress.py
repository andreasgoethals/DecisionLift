"""A local coverage export must never promote additional models into the frozen study."""
import hashlib
import json
from zipfile import ZipFile

import pandas as pd
import pytest

from decisionlift.api import digest
from study import expansion_progress


def _snapshot(folder, *, folds=range(5), verified=.8, corrupt=False):
    df = pd.DataFrame([
        dict(phase="B1", dataset_id="sample", model_id="linear", provider="candidate",
             fold_recipe_id=f"key-{i}", arm_recipe_id="a", outer_fold=f, score=.8,
             verified_score=verified, n_rows=8, commit="r1") for i, f in enumerate(folds)])
    parts = {
        "outer_folds.parquet": df.to_parquet(index=False),
        "selection.json": json.dumps({"source": "a", "run": "b", "groups": [["sample"]],
                                      "commits": {"candidate": "r1"}}).encode(),
    }
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in parts.items()}
    keys = digest(sorted(df.fold_recipe_id))
    doc = dict(schema="decisionlift.expansion.scores.v1", problems=[], source="a", run="b",
               selection=hashes["selection.json"], scores=hashes["outer_folds.parquet"],
               records=len(df), identities=keys, files={"sample": {"B1": {"folds": len(df), "digest": keys}}})
    parts["progress.json"] = json.dumps(doc).encode()
    hashes["progress.json"] = hashlib.sha256(parts["progress.json"]).hexdigest()
    parts["checks.json"] = json.dumps(dict(schema="decisionlift.expansion.local_checks.v1", sha256=hashes)).encode()
    if corrupt:
        parts["progress.json"] += b" "
    path = folder / f"fold_scores-{doc['scores'][:16]}.zip"
    with ZipFile(path, "w") as archive:
        for name, value in parts.items():
            archive.writestr(name, value)
    return path


def test_progress_is_optional_and_exposes_only_counts(tmp_path):
    assert expansion_progress.coverage(tmp_path).empty
    path = _snapshot(tmp_path)
    assert expansion_progress.coverage(tmp_path).to_dict("records") == [
        dict(provider="candidate", model_id="linear", B1=5, B2=0, B3=0, B5=0, B6=0)]
    path.with_name("fold_scores-other.zip").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="one reviewed"):
        expansion_progress.coverage(tmp_path)


@pytest.mark.parametrize(("options", "error"), [
    ({"corrupt": True}, "reviewed snapshot"), ({"folds": range(4)}, "five distinct"),
    ({"folds": [0, 1, 2, 3, 3]}, "five distinct"), ({"verified": .7}, "prediction checks"),
])
def test_invalid_snapshot_cannot_contribute_counts(tmp_path, options, error):
    _snapshot(tmp_path, **options)
    with pytest.raises(ValueError, match=error):
        expansion_progress.coverage(tmp_path)
