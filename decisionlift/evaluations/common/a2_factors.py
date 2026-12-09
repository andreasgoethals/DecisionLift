"""The A2 presentation factors as read by shared analyses (B6 moderators, the gains table).

Every A2 study that changes the presentation (reviewed alternatives or a transformation) is a
factor; its variants are `paraphrase_<k>` for reviewed alternatives, else the study's own
name. The replay study is the baseline, not a factor. `evaluations.A.robustness` validates the
execution handlers of the same `studies`; these pure readers need only the configuration, so
`common` does not import Group A.
"""

from __future__ import annotations

from decisionlift.core.utils.config import load_yaml


def study_variants(name: str, study: dict) -> tuple[str, ...]:
    if study.get("reviewed_alternatives"):
        return tuple(f"paraphrase_{k}" for k in range(1, study["reviewed_alternatives"] + 1))
    return (name,)


def presentation_factors(studies: dict) -> dict[str, tuple[str, ...]]:
    return {name: study_variants(name, study) for name, study in studies.items()
            if study.get("reviewed_alternatives") or study.get("transformation")}


def variant_factors(studies: dict | None = None) -> dict[str, str]:
    """`{variant: factor}` of the configured A2 studies (config/A/A2.yaml `studies`)."""
    studies = load_yaml("A2")["studies"] if studies is None else studies
    return {variant: factor for factor, variants in presentation_factors(studies).items()
            for variant in variants}
