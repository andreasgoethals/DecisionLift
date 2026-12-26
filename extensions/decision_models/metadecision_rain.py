"""MetaDecision Rain, publisher fast-only profile with one deterministic input plan.

Budget-dependent routing would make the model's answer depend on the order of other
benchmark rows. Preserve the service's complete engine accounting alongside prompt usage.
"""

from tempfile import TemporaryDirectory
from weakref import finalize

from ._shared import Candidate, Prepared, module, read, tokenizer

# The checkpoint supports longer sequences than its published server preset.
# Keep the three-token readout reserve in both the CPU planner and the engine.
_WINDOW = 32768
_PROMPT = _WINDOW - 3


def _service(folder, name):
    return module(folder / "service", "_dl_metadecision", name)


def _config(folder):
    core = _service(folder, "core")
    config = read(folder, "service/config.json")
    core.apply_profile(config)
    core.apply_budget_tier(config)
    config["routing"]["mode"] = "fast_only"
    config["usage"]["basis"] = "each_once"
    config["limits"].update(max_prompt_tokens=_PROMPT, physical_max_prompt_tokens=_PROMPT)
    config["model"]["vllm_max_model_len"] = _WINDOW
    config["model"]["vllm_options"]["max_model_len"] = _WINDOW
    return config


def _shutdown(engine, state):
    try:
        # The pinned vLLM release defaults to forcing worker exit after only 5 s.
        engine.engine.llm_engine.engine_core.shutdown(timeout=60)
    finally:
        state.cleanup()


class _Session:
    """Own the worker and its temporary state for exactly one model lifetime."""

    def __init__(self, engine, state):
        self.close = finalize(self, _shutdown, engine, state)

    def __call__(self, request):
        if not self.close.alive:
            raise RuntimeError("MetaDecision session is closed")
        response = self.service.answer(request)
        details = response["usage"]["questions"]
        if set(details) != set(request["questions"]) or any(
            detail.get(flag) for detail in details.values()
            for flag in ("fast_oom_retry", "physical_truncated", "truncated", "character_precompressed")
        ):
            raise ValueError("MetaDecision did not use the full planned input")
        return response


class MetaDecision(Candidate):
    def encoder(self, folder):
        config = _config(folder)
        core = _service(folder, "core")
        backend = _service(folder, "backends").TokenizerMixin()
        backend.tokenizer = tokenizer(folder)

        def encode(request):
            (_, task), = core.normalize_request(request, config["server"]["max_questions"])
            _, (_, _, ids, _), details = core.prepare_task(task, backend, config)
            if any(details[k] for k in ("physical_truncated", "truncated", "character_precompressed")):
                raise ValueError("MetaDecision would shorten the original request")
            return Prepared.from_ids(ids)

        return encode

    def runtime(self, weights, folder, torch):
        core = _service(folder, "core")
        config = _config(folder)
        state = TemporaryDirectory(prefix="decisionlift-rain-")
        config["model"].update(path=str(weights.resolve()), adapter=str((weights / "adapter").resolve()))
        config["routing"].update(state_dir=state.name, run_id="decisionlift", resume=False)
        core.validate_config(config)
        calibration = read(folder / "service", config["calibration_file"])
        core.validate_calibration(calibration, config["model"]["model_key"])
        quota = _service(folder, "quota").RuntimeCounter(config)
        engine = _service(folder, "backends").create_backend(config)
        session = _Session(engine, state)
        try:
            session.service = core.Service(config, calibration, engine, quota)
            _service(folder, "server").install_extensions(session.service, config)
        except BaseException:
            session.close()
            raise
        return session


MODEL = MetaDecision.pinned("metadecision_rain", _PROMPT, routing="fast_only",
                            usage_basis="each_once", context_window=_WINDOW)
