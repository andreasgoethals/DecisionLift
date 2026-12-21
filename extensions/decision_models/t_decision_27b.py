"""T-Decision. The native New256 SGLang process must serve this exact local snapshot."""

import threading
from pathlib import Path
from types import SimpleNamespace

from ._shared import Candidate, Prepared, module, read, tokenizer


def _api(folder):
    return module(folder / "src", "_dl_tdecision", "tdecision_adapter")


class TDecision(Candidate):
    def encoder(self, folder):
        api = _api(folder)
        profile = read(folder, "new256-profile.json")
        if profile["contract_id"] != "oss-new256-ascii-v1" or profile["status"] != "verified":
            raise ValueError("Unrecognised T-Decision code profile")
        # Use the publisher's CPU planner without opening the HTTP connection in __init__.
        planner = SimpleNamespace(model=self.model, token_ids=profile["token_ids"], processor=None,
                                  tokenizer=tokenizer(folder), _tokenizer_lock=threading.Lock(),
                                  _vllm=False, _llama=False)

        def encode(request):
            payload, _ = api.TDecisionClient._plan(planner, request)
            return Prepared.from_ids(*payload["input_ids"])

        return encode

    def runtime(self, weights, folder, torch):
        import httpx

        url = "http://127.0.0.1:30000"
        with httpx.Client(base_url=url, trust_env=False, timeout=5) as local:
            info = local.get("/model_info").raise_for_status().json()
        if Path(info["model_path"]).resolve(strict=True) != weights.resolve(strict=True):
            raise ValueError("SGLang is serving different T-Decision weights")
        client = _api(folder).TDecisionClient(url=url, model_path=str(weights), backend="sglang")
        return client.decide


MODEL = TDecision.pinned("t_decision_27b", 32768, backend="sglang")
