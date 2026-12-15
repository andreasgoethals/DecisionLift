import dataclasses

from decisionlift.features.questions import requests


def test_digest_once_per_immutable_request(monkeypatch):
    calls = []
    digest = requests.digest

    def counted(value):
        calls.append(value)
        return digest(value)

    monkeypatch.setattr(requests, "digest", counted)
    request = requests.IntendedRequest('{"a":1}', '{}', '{}')
    expected = digest({"payload": {"a": 1}, "settings": {}})
    assert request.cache_key == request.cache_key == expected
    assert len(calls) == 1
    assert dataclasses.replace(request, settings_json='{"x":1}').cache_key != expected
    assert dataclasses.replace(request, provenance_json='{"x":1}').cache_key == expected
    assert set(dataclasses.asdict(request)) == {"payload_json", "settings_json", "provenance_json"}
