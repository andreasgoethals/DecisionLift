"""Controlled A2 replays for a pinned hosted campaign. Call through hosted_campaign."""

import json
from dataclasses import replace

from decisionlift.api import canonical_json, digest, write_json
from decisionlift.features.questions.provider import api_preview
from decisionlift.features.questions.requests import IntendedRequest


class HostedTrials:
    """Charge each deliberate repeat once. Resume that repeat after interruption."""

    hosted_replay = True

    def __init__(self, campaign, item, pilot, worker, *, meaning=False):
        self.settings = campaign.settings
        self.model = campaign.model
        self.item, self.pilot, self.worker = item, pilot, worker
        self.design = None
        self._prepared = None
        self.meaning_replay = meaning
        name = "pilot" if pilot else "full"
        if meaning:
            name = "meaning_swap." + name
        self.path = campaign.root / "trials" / item["dataset_id"] / (name + ".json")

    def input_signature(self, payload):
        # The candidate HTTP transports send precisely the canonical JSON bytes.
        request = IntendedRequest(canonical_json(payload), canonical_json(self.settings), "{}")
        return digest(api_preview(request))

    def start(self, design):
        if self.meaning_replay != (design.get("study") == "meaning_swap"):
            raise ValueError("Use separate paid designs for ordinary replays and meaning reversals")
        if (design["provider"] != self.settings["provider"] or design["settings"] != digest(self.settings)
                or design["pilot"] is not self.pilot or design["source"] != self.item["input_set_id"]
                or design["dataset"] != self.item["dataset_id"]):
            raise ValueError("A2 trials differ from the approved release or prepared inputs")
        if self.path.is_file() and json.loads(self.path.read_bytes()) != design:
            raise ValueError("Design changed. Preserve the existing paid replay before review")
        write_json(self.path, design)
        self.design = digest(design)

    def _tag(self, request, variant):
        if not self.design or json.loads(request.settings_json) != self.settings:
            raise ValueError("Verify the trial design and settings first")
        trace = dict(dataset_id=self.item["dataset_id"], variant=variant, design=self.design)
        # Paid identity includes trial and variant. They are never added to the
        # publisher payload. The same key also scopes Sqwish idempotency.
        return replace(request, provenance_json=canonical_json(trace),
                       settings_json=canonical_json(dict(self.settings, replay=trace)))

    def prepare_trials(self, calls):
        """Use the ordinary bounded worker pool and quota for the exact paid variants."""
        fresh = []
        known = set()
        for request, variant, previous in calls:
            tagged = self._tag(request, variant)
            if tagged.cache_key in known:
                raise ValueError("Duplicate paid trial in an A2 batch")
            known.add(tagged.cache_key)
            if previous is None:
                fresh.append(tagged)
            else:
                saved = self.worker.cache.get(tagged, kind="verified_response")
                if saved is None or digest(saved) != previous:
                    raise ValueError("Restore the paid reply matching the existing A2 result")
        if fresh:
            counts = self.worker.run(fresh)
            if (counts.keys() - {"completed", "cache_hit", "recovered_response"}
                    or sum(counts.values()) != len(fresh)):
                raise RuntimeError(f"Replay interrupted. Check the paid ledger before resuming: {counts}")
        self._prepared = known

    def reviewed_trial(self, request, variant, raw):
        """Decode against the paid variant key and retain the original response fingerprint."""
        tagged = self._tag(request, variant)
        tokens = self.worker.saved_input_tokens(tagged, raw)
        if type(tokens) is not int or tokens < 1:
            raise ValueError("Confirm the input count of the saved A2 reply before measuring it")
        decoded = self.model.decode_response(tagged, raw)
        return tagged, dict(model=decoded.get("reported_model") or raw.get("model"),
                            version=decoded["version"] if decoded.get("release_observed") else raw.get("version"),
                            usage={"input_tokens": tokens})

    def evaluate_trial(self, request, variant):
        tagged = self._tag(request, variant)
        if self._prepared is None:
            status = self.worker.evaluate(tagged)
        elif tagged.cache_key not in self._prepared:
            raise ValueError("The requested trial differs from its signed replay batch")
        else:
            status = "missing prepared reply"
        raw = self.worker.cache.get(tagged, kind="verified_response")
        if raw is None:
            raise RuntimeError(f"Replay stopped with ledger status {status}")
        return raw
