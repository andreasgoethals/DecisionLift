"""Controlled A2 replays for a pinned hosted campaign. Call through hosted_campaign."""

import json
from dataclasses import replace

from decisionlift.api import canonical_json, digest, write_json
from decisionlift.features.questions.provider import api_preview
from decisionlift.features.questions.requests import IntendedRequest


class HostedTrials:
    """Charge each deliberate repeat once. Resume that repeat after interruption."""

    hosted_replay = True

    def __init__(self, campaign, item, pilot, worker):
        self.settings = campaign.settings
        self.item, self.pilot, self.worker = item, pilot, worker
        self.design = None
        name = "pilot" if pilot else "full"
        self.path = campaign.root / "trials" / item["dataset_id"] / (name + ".json")

    def input_signature(self, payload):
        # The candidate HTTP transports send precisely the canonical JSON bytes.
        request = IntendedRequest(canonical_json(payload), canonical_json(self.settings), "{}")
        return digest(api_preview(request))

    def start(self, design):
        if (design["provider"] != self.settings["provider"] or design["settings"] != digest(self.settings)
                or design["pilot"] is not self.pilot or design["source"] != self.item["input_set_id"]
                or design["dataset"] != self.item["dataset_id"]):
            raise ValueError("A2 trials differ from the approved release or prepared inputs")
        if self.path.is_file() and json.loads(self.path.read_bytes()) != design:
            raise ValueError("Design changed. Preserve the existing paid replay before review")
        write_json(self.path, design)
        self.design = digest(design)

    def evaluate_trial(self, request, variant):
        if not self.design or json.loads(request.settings_json) != self.settings:
            raise ValueError("Verify the trial design and settings first")
        trace = dict(dataset_id=self.item["dataset_id"], variant=variant, design=self.design)
        # Paid identity includes trial and variant. They are never added to the
        # publisher payload. The same key also scopes Sqwish idempotency.
        tagged = replace(request, provenance_json=canonical_json(trace),
                         settings_json=canonical_json(dict(self.settings, replay=trace)))
        status = self.worker.evaluate(tagged)
        raw = self.worker.cache.get(tagged, kind="verified_response")
        if raw is None:
            raise RuntimeError(f"Replay stopped with ledger status {status}")
        return raw
