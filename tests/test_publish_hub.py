"""Exercise release boundaries without contacting the Hub or writing to the checkout."""
import hashlib
from types import SimpleNamespace as Obj

import pytest

from decisionlift.results import publishing


def test_compact_upload_disallows_artifacts_and_unapproved_changes(tmp_path):
    import json

    for key in (*publishing.compact.TABLE_FILES, publishing.compact.MEASUREMENTS, "README.md"):
        (tmp_path / key).write_bytes(b"fixture")
    (tmp_path / "release.json").write_text(json.dumps({"snapshot_sha256": "1"*64, "includes_features": False}))
    with pytest.raises(ValueError, match="approved"):
        publishing._dataset_files(tmp_path, "2"*64, Obj(name="example"))
    with pytest.raises(json.JSONDecodeError, match="Expecting value"):
        publishing._dataset_files(tmp_path, "1"*64, Obj(name="example"))
    (tmp_path / "local.key").write_text("extra")
    with pytest.raises(ValueError, match="only"):
        publishing._dataset_files(tmp_path, "1"*64, Obj(name="example"))


def test_publish_pins_download_and_preserves_audience(monkeypatch, tmp_path):
    dataset, space = ("a"*40, "b"*40)
    next_dataset, next_space = ("c"*40, "d"*40)
    suite = Obj(name="example", hub={"space": "org/view", "dataset": "org/results"})
    events = []
    info = {"dataset": Obj(id=suite.hub["dataset"], private=True, sha=dataset, siblings=[]),
            "space": Obj(id=suite.hub["space"], private=True, sha=space, sdk="static", siblings=[])}

    def commit(api, target, kind, files, message):
        events.append((kind, target.sha, set(files)))
        info[kind].sha = next_dataset if kind == "dataset" else next_space
        return info[kind].sha

    def build(tables, directory, hub):
        events.append(("build", hub["dataset_revision"]))
        directory.mkdir()
        for name in ("README.md", "index.html", "ignored.txt"):
            (directory / name).write_bytes(b"test")

    monkeypatch.setattr(publishing, "_dataset_files", lambda *args: {"catalogue/results.csv": b"x"})
    monkeypatch.setattr(publishing, "_commit", commit)
    def read(*args, **kwargs):
        assert kwargs["snapshot"].keywords["api"] is api
        events.append(("read", kwargs["revision"]))

    monkeypatch.setattr(publishing.fetch, "fetch_summaries", read)
    monkeypatch.setattr(publishing.summaries, "load", lambda *args: {})
    api = Obj(repo_info=lambda name, *, repo_type, **kwargs: info[repo_type])
    options = dict(api=api, build_site=build, dataset_parent=dataset, space_parent=space, folder=tmp_path, expected="1"*64)
    with pytest.raises(ValueError, match="visibility"):
        publishing.publish(suite, **options, public=True)
    with pytest.raises(ValueError, match="commit"):
        publishing.publish(suite, **{**options, "space_parent": "f"*40})
    assert not events
    assert publishing.publish(suite, **options) == (next_dataset, next_space)
    assert events == [("dataset", dataset, {"catalogue/results.csv"}), ("read", next_dataset), ("build", next_dataset),
                      ("space", space, {"index.html", "README.md"})]


def test_public_space_gets_only_aggregate_data_and_public_links(monkeypatch):
    from decisionlift import suites

    suite = suites.load()
    dataset, space = ("d" * 40, "e" * 40)
    info = {"dataset": Obj(id=suite.hub["dataset"], private=True, sha=dataset, siblings=[]),
            "space": Obj(id=suite.hub["space"], private=False, sha=space, sdk="static", siblings=[])}
    api = Obj(repo_info=lambda name, *, repo_type, **kwargs: info[repo_type])
    monkeypatch.setattr(publishing.fetch, "report_source",
                        lambda *a, **k: {"dataset": "owner/private", "downloads": {"private.zip": "secret"}})
    monkeypatch.setattr(publishing.summaries, "load", lambda *args: {"only": "summaries"})

    def build(tables, directory, hub):
        assert tables == {"only": "summaries"}
        assert set(hub) == {"repository", "upstream_datasets", "upstream_sources"}
        assert len(hub["upstream_datasets"]) == 18
        assert set(hub["upstream_sources"]) == set(suite.datasets)
        assert all(url.startswith("https://huggingface.co/datasets/multabench/") and "/tree/" in url
                   for _, url in hub["upstream_sources"].values())
        directory.mkdir()
        for name in ("README.md", "index.html"):
            (directory / name).write_bytes(b"summary")

    def commit(client, target, kind, files, message):
        assert target is info["space"] and kind == "space"
        assert files == {"index.html": b"summary", "README.md": b"summary"}
        info["space"].sha = "f" * 40
        return info["space"].sha

    monkeypatch.setattr(publishing, "_commit", commit)
    options = dict(api=api, build_site=build, dataset_parent=dataset, space_parent=space)
    with pytest.raises(ValueError, match="visibility"):
        publishing.publish(suite, **options)
    assert publishing.publish(suite, public_space=True, **options) == (dataset, "f" * 40)
    assert info["dataset"].private and info["dataset"].sha == dataset


def test_public_links_keep_review_fields_without_resource_links():
    from decisionlift import suites

    suite = suites.load()
    key = next(iter(suite.datasets))
    review = dict(terms="Source terms", finding="pending", scope="study", checked="2026-12-26")
    data = {"source_reviews": {key: dict(review, table="private")}, "downloads": {"private": "url"}}
    links = publishing.public_links(suite, verified=data)
    assert links["source_reviews"] == {key: review}
    assert "private" not in repr(links)


def test_verified_remote_hash_required():
    data = b"abc"
    git = hashlib.sha1(b"blob 3\0abc", usedforsecurity=False).hexdigest()
    for entry in (Obj(lfs=None, blob_id=git), Obj(lfs=Obj(sha256=hashlib.sha256(data).hexdigest()))):
        assert publishing._matches(entry, data)
        assert not publishing._matches(entry, b"abd")


def test_known_private_history_cannot_be_relabelled_public():
    from decisionlift import suites

    suite = suites.load()
    # Removing the last revision's files would leave every previous commit accessible.
    repo = Obj(id="ANDREASG2001/DecisionLift", private=False, siblings=[])
    with pytest.raises(ValueError, match="private research history"):
        publishing._public_destination(None, repo, suite)
