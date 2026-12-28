"""Translate one study question. Validate identities before converting lists to mappings."""

from __future__ import annotations

from decisionlift.core.utils.serialization import canonical_json
from decisionlift.features.questions.provider import (
    QUESTION_ID,
    probability_distribution,
    semantic_question,
)
from decisionlift.features.questions.requests import require_nonempty_text

_KINDS = {
    "openai": {"noul": "predicate", "choice": "choice", "score": "score"},
    "sqwish": {"noul": "binary", "choice": "single", "score": "ordinal"},
}


_NAMED = frozenset({"systemone", "gemini", "text_state", "scaledown", "heygen"})


def question(payload):
    require_nonempty_text(payload)
    return semantic_question(payload["question"])


def body(protocol, model, payload):
    """Keep JSON states intact where supported, otherwise serialize the same state once."""
    q = question(payload)
    state = payload["state"]
    if protocol in _NAMED:
        field = "input" if protocol == "gemini" else "state"
        if protocol in ("gemini", "text_state"):
            state = canonical_json(state)
        elif protocol == "scaledown":
            # Other state fields are ignored by this endpoint. Send all columns
            # as a single string without losing names, order or field boundaries.
            state = {"text": canonical_json(state)}
        return {"model": model, field: state, "questions": {QUESTION_ID: q}}
    native = _KINDS[protocol][q["type"]]
    prompt = q["instructions"]
    content = canonical_json(state)
    if protocol == "sqwish":
        item = {"id": QUESTION_ID, "kind": native, "question": prompt}
        if native == "binary":
            item["outcomes"] = {"yes": "Yes", "no": "No"}
        elif native == "single":
            item["outcomes"] = q["criteria"]
        else:
            item.update(outcomes=list(legend(q)), rubric=q["criteria"])
        return {"model": model, "fallback": "none", "context": content, "decisions": [item]}
    item = {"name": QUESTION_ID, "type": native, "instructions": prompt}
    if native == "choice":
        item["choices"] = [{"value": k, "description": d} for k, d in q["criteria"].items()]
    elif native == "score":
        item["levels"] = [{"label": str(i), "description": text} for i, text in enumerate(q["criteria"])]
    # Each input is deduplicated locally. Explicit mode with no breakpoints
    # avoids paying for unused cache writes and keeps the single input tariff.
    return {"model": model, "input": content, "questions": [item], "prompt_cache_options": {"mode": "explicit"}}


def legend(q):
    return {str(i): d for i, d in enumerate(q["criteria"])}


def _single(collection):
    if not isinstance(collection, dict) or set(collection) != {QUESTION_ID}:
        raise ValueError("Expected exactly the requested question")
    return collection[QUESTION_ID]


def _probabilities(items, *, score):
    if not isinstance(items, list):
        raise ValueError("Missing answer distribution")
    result = {}
    for item in items:
        value = item["value"]
        if score:
            if type(value) is not int or not 0 <= value <= 8:
                raise ValueError("Invalid ordinal index")
            if item["label"] != str(value):
                raise ValueError("Ordinal label differs from requested index")
            value = str(value)
        if not isinstance(value, str) or value in result:
            raise ValueError("Repeated or invalid probability key")
        result[value] = item["probability"]
    return result


def _sqwish(reply, q, provider):
    if reply.get("fallback") is not None:
        raise ValueError("Sqwish reported a model fallback")
    answer = _single(reply["decisions"])
    if "error" in answer:
        raise ValueError("Provider returned an error for this decision")
    kind = q["type"]
    if answer["kind"] != _KINDS["sqwish"][kind]:
        raise ValueError("Unexpected decision kind")
    probs = answer["probabilities"]
    top, confidence = answer["top"], answer["p_top"]
    if (not isinstance(probs, dict) or top not in probs
            or type(confidence) not in (float, int) or not 0 <= confidence <= 1
            or confidence != probs[top] or confidence != max(probs.values())):
        raise ValueError("Top decision probability disagrees with the distribution")
    if kind == "noul":
        if set(probs) != {"yes", "no"}:
            raise ValueError("Expected both binary outcomes")
        values, _ = probability_distribution([probs["yes"], probs["no"]], provider)
        return {"type": kind, "noul": values[0]}
    extra = ({"choice": answer["top"]} if kind == "choice"
             else {"score": answer["expected_level"], "legend": legend(q)})
    return {"type": kind, "probabilities": probs, "confidence": answer["p_top"], **extra}


def decode(protocol, payload, reply, provider):
    """Leave probability, score and vocabulary checks to the shared feature decoder."""
    q = question(payload)
    kind = q["type"]
    if protocol in _NAMED:
        return _single(reply["answers"])
    if protocol == "sqwish":
        return _sqwish(reply, q, provider)
    results = reply["answers"]
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError("Expected one decision")
    answer = results[0]
    if "error" in answer:
        raise ValueError("Provider returned an error for this decision")
    name, native = answer["name"], answer["type"]
    if name != QUESTION_ID or native != _KINDS[protocol][kind]:
        raise ValueError("Refusal or mismatched question or type")
    if kind == "noul":
        return {"type": kind, "noul": answer["probability"]}
    score = kind == "score"
    probs = _probabilities(answer["probabilities"], score=score)
    if score:
        return {"type": kind, "probabilities": probs, "legend": legend(q),
                "score": answer["score"], "confidence": answer["confidence"]}
    return {"type": kind, "probabilities": probs, "choice": answer["choice"],
            "confidence": answer["confidence"]}
