"""The data audit accepts registered datasets that do not live in a numbered collection folder."""
from decisionlift.core.utils import paths
from decisionlift.datasets.support import audit


def test_audit_records_the_source_of_a_standalone_dataset(tmp_path, monkeypatch):
    summary = {"dataset_id": "BIN_TEXT_TOY_REVIEWS"}
    table = {"summary": summary, **{k: [] for k in ("columns", "text", "reuse", "numeric", "categorical")}}
    monkeypatch.setattr(audit, "load_dataset", lambda entry, allow_download: object())
    monkeypatch.setattr(audit, "audit_dataset", lambda dataset, cfg: (
        table, {"longest_text_examples": {"review": {"characters": 3}}}))
    monkeypatch.setattr(audit, "request_lengths", lambda dataset: {})
    monkeypatch.setattr(paths, "manifest_path", lambda name, phase: tmp_path / f"{name}.json")
    entry = {"id": "BIN_TEXT_TOY_REVIEWS", "name": "Toy reviews", "collection": "toy",
             "source": "https://example.test/toy", "text_columns": ["review"]}
    result = audit._collect_audit({"allow_download": False}, {"datasets": [entry]}, {}, tmp_path, refresh=True)
    example = result.details["BIN_TEXT_TOY_REVIEWS"]["longest_text_examples"]["review"]
    assert example["source_csv"] == "https://example.test/toy"
