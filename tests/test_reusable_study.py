"""The installed release can be inspected without the original cluster or a live model."""

import json

import pandas as pd
import pytest

from decisionlift import api
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.A.interventions.option_order import INTERVENTION
from decisionlift.reporting import site


@pytest.mark.parametrize("name", ["local", "slurm", "vsc"])
def test_platform_protocol_is_checkable_without_scheduling(name):
    assert api.check_platform(name)["platform"].endswith(name)
    with pytest.raises(ValueError, match="executor"):
        api.check_platform(object())


def test_positional_descriptions_move_with_options_while_class_identity_stays_fixed():
    task = {"class_labels": [1, "1", 2], "documentary_definition": {
        "class_definitions": {"c000": "integer", "c001": "string", "c002": "other"}}}
    payload = {"state": {"task": task}, "question": {"kind": "choice", "allowed_answers": [1, "1", 2],
               "answer_descriptions": ["integer", "string", "other"]}}
    altered = INTERVENTION.transform(payload)
    assert altered["state"]["task"] == task
    assert altered["question"]["allowed_answers"] == [2, "1", 1]
    assert altered["question"]["answer_descriptions"] == ["other", "string", "integer"]
    assert INTERVENTION.transform(altered) == payload
    payload["question"]["answer_descriptions"].pop()
    with pytest.raises(ValueError, match="description"):
        INTERVENTION.transform(payload)


def test_packaged_checkpoint_index_matches_implementation_and_base_pins():
    from decisionlift.features.catalog import open_models

    documents = [api.weight_inventory(name) for name in open_models()]
    assert len(documents) == 16
    assert sum(len(row["manifest"]["files"]) for row in documents) == 512
    assert sum(len(row["manifest"].get("base", {}).get("files", {})) for row in documents) == 28
    assert all(row["verified_at"] and row["retrieved_at"] is None for row in documents)


def test_independent_offline_verifier_checks_both_snapshots_and_file_lists(tmp_path):
    doc = api.weight_inventory("strands")
    manifest = doc["manifest"]
    checkpoint, base = tmp_path / "model", tmp_path / "base"
    for folder, part in [(checkpoint, manifest), (base, manifest["base"])]:
        folder.mkdir()
        (folder / "test.bin").write_bytes(folder.name.encode())
        part["files"] = {"test.bin": file_sha256(folder / "test.bin")}
    doc["checkpoint_sha256"] = digest(manifest)
    pin = tmp_path / "inventory.json"
    pin.write_text(json.dumps(doc), encoding="utf-8")
    assert api.verify_weights("strands", checkpoint, inventory=pin, base=base) == doc
    with pytest.raises(ValueError, match="base"):
        api.verify_weights("strands", checkpoint, inventory=pin)
    (base / "test.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        api.verify_weights("strands", checkpoint, inventory=pin, base=base)
    (checkpoint / "extra").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="file list"):
        api.verify_weights("strands", checkpoint, inventory=pin, base=base)
    doc["pins"]["revision"] = "b" * 40
    pin.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="registered"):
        api.weight_inventory("strands", inventory=pin)


def test_site_keeps_zero_informative_requests_distinct_from_missing_and_failed_runs():
    rows = [("a", "ok", "meaning_swap", "measured", 500),
            ("a", "ok", "meaning_swap", "informative_requests", 0),
            ("b", "ok", "source", "archive_above_tolerance", 2),
            ("c", "failed", "meaning_swap", "informative_requests", 0)]
    data = pd.DataFrame(rows, columns=["component", "status", "arm", "metric", "value"])
    data = data.assign(dataset="d", evaluation="A2", variant="all_requests")
    a, b = site._a2_checks({"per_dataset": data})
    assert a["informative_requests"] == 0 and a["measured"] == 500
    assert b["informative_requests"] is None and b["archive_above_tolerance"] == 2
