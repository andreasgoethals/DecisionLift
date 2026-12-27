"""Plan one addition to the study. This command never contacts a model or submits work."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

# Capability scores on the JevBench text board, 23 December 2026. No averaging
# over incompatible benchmarks. See study/README.md for omissions and ties.
CAPABILITY = {
    "starlord_27b": 91.3, "strands_decider_31b": 90.4,
    "karpo_31b": 87.2, "knowline_gen2": 87.0, "bison_1": 85.5, "t_decision_27b": 85.1,
    "nemotron_decision_8b": 79.8, "metadecision_rain": 78.9, "clef_2": 73.9,
    "decision2_vega": 71.3, "open_jev_27b": 68.0, "mapika_2b": 44.6,
}
# Decision Index 0.4.1. Use for exact matches outside the first board only.
SECONDARY = {"intern_decision_08b": 12.71}
# A different checkpoint (e.g. Lux 2.0) is not evidence for this one.
UNSCORED = ("decision1_lux", "rev_midi", "rev_mini")
STEPS = ("qualification", "features", "A0", "A1", "A2", "A3", "B0", "B1", "B2", "B3", "B5", "B6", "verification")
PINS = Path(__file__).resolve().parents[1] / "extensions/decision_models/_pins.json"


# Retain the audited checkpoint and native implementation for reproducibility.
EXCLUDED = {"torchcast_31b": "The unshortened panel exceeds the 16,384-token window."}


def queue():
    pins = json.loads(PINS.read_bytes())
    order = [*sorted(CAPABILITY, key=CAPABILITY.get, reverse=True),
             *sorted(SECONDARY, key=SECONDARY.get, reverse=True), *UNSCORED]
    if set(order) != set(pins).difference(EXCLUDED) or len(order) + len(EXCLUDED) != len(pins):
        raise ValueError("Review the candidate list against the pinned releases")
    return {name: pins[name]["revision"] for name in order}


def next_step(progress):
    """Report the first outstanding step from an operator's reviewed progress log.

    Entries form a strict prefix, with explicit deferrals for unstarted pins. A plan cannot replace the underlying scientific
    acceptance checks and grants no permission to run the next step.
    """
    if not isinstance(progress, dict):
        raise ValueError("Expected a mapping from candidates to reviewed steps")
    pending = None
    candidates = queue()
    if progress.keys() - candidates.keys():
        raise ValueError("Unknown candidate in progress log")
    for name, revision in candidates.items():
        if name not in progress:
            pending = pending or (name, revision, STEPS[0])
            continue
        entry = progress[name]
        if pending or not isinstance(entry, dict) or entry.get("revision") != revision:
            raise ValueError("Out-of-order candidate or revision change")
        done = entry.get("completed")
        if not isinstance(done, list) or tuple(done) != STEPS[:len(done)]:
            raise ValueError("Progress must be a prefix of the study steps")
        if "deferred_reason" in entry:
            reason = entry["deferred_reason"]
            if done or not isinstance(reason, str) or not reason.strip():
                raise ValueError("Defer only unstarted candidates with a documented reason")
            continue
        if len(done) < len(STEPS):
            pending = name, revision, STEPS[len(done)]
    return pending


@dataclass(frozen=True)
class RequestBudget:
    """Input-token planning for a single hosted release, never a dispatch limit."""

    high_tokens: int = 1_877_046_047
    requests: int = 1_783_003

    @property
    def allowance(self):
        if type(self.high_tokens) is not int or self.high_tokens <= 0:
            raise ValueError("Use a positive input-token count")
        # 10% margin rounded up to the next 100 million.
        return ((11 * self.high_tokens + 999_999_999) // 1_000_000_000) * 100_000_000

    def dollars(self, per_million):
        rate = Decimal(str(per_million))
        if not rate.is_finite() or rate < 0:
            raise ValueError("Expected a non-negative, finite rate")
        return (rate * self.allowance / 1_000_000).quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, help="Local JSON record of accepted steps")
    parser.add_argument("--usd-per-million", type=Decimal, help="Uncached input rate for one hosted release")
    args = parser.parse_args()
    if args.usd_per_million is not None:
        plan = RequestBudget()
        print(f"{plan.requests:,} requests, {plan.allowance:,} input tokens, USD {plan.dollars(args.usd_per_million)}")
        return
    progress = json.loads(args.progress.read_bytes()) if args.progress else {}
    action = next_step(progress)
    deferred = {k: v["deferred_reason"] for k, v in progress.items() if "deferred_reason" in v}
    print(json.dumps({"next": action, "queue": list(queue()), "deferred": deferred}, indent=2))


if __name__ == "__main__":
    main()
