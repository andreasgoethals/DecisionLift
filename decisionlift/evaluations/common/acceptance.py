"""Identity of the tested evaluation pipeline, independent of execution switches.

B0 reports this identity. Its reviewed acceptance must carry the same
value when benchmarking starts. Printing it never grants approval or runs models.

`evaluation_identity` digests one body that also contains the predictor roster, so adding a
predictor changes it. Two projections of the same body separate the roster from the rest:

* `protocol_identity`: the body without any roster field (`candidate_models`, `roster_note`,
  the B4 native list and the model catalogue) and with only the core environment
  (`requires-python`, core `dependencies`, `build-system`), not the optional extras;
* `predictor_identity(model)`: that model's catalogue entry (`runtime`, `interface`,
  `model_generation`), the pyproject extra(s) its catalogue `extra` installs, and the core
  environment. `native_identity` is the same projection, restricted to native-text systems.

Evidence made under an older evaluation identity stays admissible only through a reviewed,
checksummed bridge record (`load_bridges`) that states the protocol and per-predictor
identities computed at that older commit; the projections below are pure functions of the
body, so a bridge tool can apply them to a body captured from an archived commit.
"""

import json
import tomllib

from decisionlift.core.provenance import environment_identity, frozen_sources, source_hash, versions
from decisionlift.core.registry import load_catalog, semantics_catalog
from decisionlift.core.utils import paths
from decisionlift.core.utils.config import identity_view, load_yaml
from decisionlift.core.utils.serialization import digest

GROUP_B_CONFIGS = ("B6/text_column_refits", "B5")
PROVIDER_FIELDS = frozenset({"candidate_extractors", "initial_decision_providers", "decision_extensions",
                             "feature_selectors", "dataset_feature_artifacts"})
EXECUTION_FIELDS = frozenset({"enabled", "prepare_enabled", "training_enabled", "pilot_enabled",
                              "gate_acceptance", "pilot_acceptance", "status"})

#: Configs whose declared versions identify the code that constructs, fits, scores, stores or
#: verifies accepted benchmark folds (replacing the earlier per-module source checksums).
#: Frozen third-party code (vendored TAR, data-source snapshots) keeps content checksums.
PIPELINE_VERSIONS = ("feature_creation", "feature_creation/text_embeddings", "B0", "B1", "B1/models",
                     "B1/protocol", "B2", "B3", "B4", "B5", "B6")


#: Roster fields: removed wherever they occur in the body by `protocol_body`.
ROSTER_FIELDS = frozenset({"candidate_models", "roster_note"})
#: Top-level body entries that only describe the roster or the full (extras) environment.
ROSTER_ENTRIES = frozenset({"models", "native_models", "environment"})
#: Catalogue fields of one predictor that enter the evaluation and predictor identities.
CATALOG_FIELDS = ("runtime", "interface", "model_generation")
PROTOCOL_SCHEMA = "decisionlift.protocol_identity/1"
PREDICTOR_SCHEMA = "decisionlift.predictor_identity/1"
BRIDGE_SCHEMA = "decisionlift.identity_bridge/1"


def evaluation_identity():
    return digest(evaluation_body())


def evaluation_body():
    """The digested body of `evaluation_identity` (unchanged since contract v3)."""
    main = load_yaml("B1")
    catalog = load_yaml("B1/models")["models"]
    phases = {"B1": main}
    for phase in ("B2", "B3", "B4"):
        phases[phase] = load_yaml(phase)
    feature_fields = (
        "random_seed",
        "candidate_models",
        "candidate_combinations",
        "modes",
        "views",
        "dataset_selection",
    )
    # Installing another collection must not invalidate native evidence for the frozen suite.
    # Preserve the two explicitly excluded release entries in the historical catalogue digest.
    from decisionlift.evaluations.common.components import dataset_scope

    release_datasets = set(dataset_scope("open_weight")) | set(main["dataset_selection"]["exclude"])
    body = {
        "schema": "jevpfn.evaluation_contract.v3",
        "dataset_catalog": [entry for entry in load_catalog()["datasets"] if entry["id"] in release_datasets],
        "dataset_semantics": {key: value for key, value in semantics_catalog()["datasets"].items()
                              if key in release_datasets},
        "environment": environment_identity(paths.REPO_ROOT / "pyproject.toml"),
        "versions": versions(*PIPELINE_VERSIONS),
        "frozen_sources": frozen_sources(),
        "models": {
            name: {key: cfg.get(key) for key in ("runtime", "interface", "model_generation")}
            for name, cfg in catalog.items()
        },
        "evaluation": load_yaml("B1/protocol")["evaluation"],
        "features": {
            phase: {key: cfg.get(key) for key in feature_fields} for phase, cfg in phases.items()
        },
        "embeddings": {
            key: load_yaml("B2")[key] for key in ("encoders", "pca_grid")
        },

        "a2_questions": source_hash(paths.config_file("A2_question_versions.csv")),

        "downstream_contracts": {
            name: {k:v for k,v in identity_view(load_yaml(name)).items() if k not in EXECUTION_FIELDS | PROVIDER_FIELDS}
            for name in ("A0", "A2", "A3", "B0")
        },
        "tar": {k: v for k, v in load_yaml("B3").items()
                if k not in EXECUTION_FIELDS | PROVIDER_FIELDS},
        "native_models": load_yaml("B4")["candidate_models"],
        # B6/B5 scientific settings; execution switches and status labels stay outside,
        # as for the other phases.
        "group_b": {
            name: {k: v for k, v in load_yaml(name).items() if k not in EXECUTION_FIELDS | PROVIDER_FIELDS}
            for name in GROUP_B_CONFIGS
        },
        "encoder_definitions": {
            name: {key: value for key, value in cfg.items() if key != "enabled"}
            for name, cfg in load_yaml("feature_creation/embedding_models")["models"].items()
        },
    }
    # Probe solver options enter only when they differ from the v5 default (warm start on), so
    # every identity computed without them stays valid and none can be mixed with them.
    probe = load_yaml("B3/supervised_probe")
    if probe.get("warm_start_c_path"):
        body["supervised_probe"] = identity_view(probe)
    return body


def _pyproject():
    with (paths.REPO_ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)


def core_environment(pyproject):
    """Runtime pins every predictor shares: interpreter, core dependencies and build system."""
    project = pyproject.get("project") or {}
    return {"requires-python": project.get("requires-python"),
            "dependencies": project.get("dependencies"),
            "build-system": pyproject.get("build-system")}


def _without_roster(value):
    if isinstance(value, dict):
        return {k: _without_roster(v) for k, v in value.items() if k not in ROSTER_FIELDS}
    if isinstance(value, list):
        return [_without_roster(v) for v in value]
    return value


def protocol_body(body, pyproject):
    """`body` (an `evaluation_body`, possibly from an older commit) without its roster."""
    return {
        "schema": PROTOCOL_SCHEMA,
        "evaluation": _without_roster({k: v for k, v in body.items() if k not in ROSTER_ENTRIES}),
        "core_environment": core_environment(pyproject),
    }


def predictor_body(name, entry, pyproject):
    """One catalogue entry (the raw `B1/models` mapping) with the extras it installs."""
    extras = entry.get("extra")
    extras = [extras] if isinstance(extras, str) else list(extras or [])
    from decisionlift.core.provenance import runtime_requirements

    optional = runtime_requirements(pyproject)
    missing = [extra for extra in extras if extra not in optional]
    if missing:
        raise ValueError(f"{name}: pyproject lacks the extra(s) {missing}")
    return {
        "schema": PREDICTOR_SCHEMA,
        "model": name,
        "catalog": {key: entry.get(key) for key in CATALOG_FIELDS},
        "extras": {extra: optional[extra] for extra in extras},
        "core_environment": core_environment(pyproject),
    }


def protocol_identity():
    """Everything `evaluation_identity` binds except the predictor roster and its extras."""
    return digest(protocol_body(evaluation_body(), _pyproject()))


def predictor_identity(model):
    """The setup of one catalogued predictor (or native system); independent of the roster."""
    catalog = load_yaml("B1/models")["models"]
    if model not in catalog:
        raise ValueError(f"{model} has no catalogue entry in B1/models")
    return digest(predictor_body(model, catalog[model], _pyproject()))


def native_identity(model):
    """`predictor_identity` of a B4 native-text system (same catalogue, same projection)."""
    from decisionlift.core.registry import predictors

    if model not in load_yaml("B4")["candidate_models"] and model not in predictors(family="text"):
        raise ValueError(f"{model} is not a native-text system")
    return predictor_identity(model)


def bridge_identities(body, pyproject, catalog):
    """Protocol and per-predictor identities of one captured body (bridge tools use this)."""
    return {
        "protocol_identity": digest(protocol_body(body, pyproject)),
        "predictor_identities": {name: digest(predictor_body(name, entry, pyproject))
                                 for name, entry in sorted(catalog.items())},
    }


def bridge_checksum(path):
    """SHA-256 of a bridge file with CRLF read as LF, so checkouts on any OS agree."""
    return source_hash(path)


def load_bridges(references):
    """`{old evaluation identity: bridge}` for checksummed bridge references.

    Each reference is `{"path", "sha256"}`; a relative path is read from the repository root.
    A bridge maps evidence recorded under an older evaluation identity onto the protocol and
    predictor identities of that commit. It grants nothing alone: `qualification` admits a
    report only when the bridged protocol identity equals the current one and the bridged
    identity of the report's predictor equals its current identity.
    """
    from pathlib import Path

    bridges = {}
    if references is None:
        return bridges
    if not isinstance(references, list):
        raise ValueError("B0 identity bridges must be a list of path/sha256 references")
    for reference in references:
        if not isinstance(reference, dict) or not reference.get("path") or not reference.get("sha256"):
            raise ValueError("Each B0 identity bridge needs a path and its sha256")
        path = Path(reference["path"])
        path = path if path.is_absolute() else paths.REPO_ROOT / path
        if not path.is_file() or bridge_checksum(path) != reference["sha256"]:
            raise ValueError(f"B0 identity bridge is missing or changed: {reference['path']}")
        body = json.loads(path.read_text(encoding="utf-8"))
        if (body.get("schema") != BRIDGE_SCHEMA
                or any(not isinstance(body.get(k), str) or len(body[k]) != 64
                       for k in ("evaluation_identity", "protocol_identity"))
                or not isinstance(body.get("source_commit"), str) or len(body["source_commit"]) != 40
                or not isinstance(body.get("predictor_identities"), dict)
                or not body["predictor_identities"]):
            raise ValueError(f"B0 identity bridge has an invalid form: {reference['path']}")
        old = body["evaluation_identity"]
        if old in bridges and bridges[old] != body:
            raise ValueError(f"Two different B0 identity bridges describe {old}")
        bridges[old] = body
    return bridges


def decision_input_identity(providers):
    """Bind the scoped selectors and artifact pins, including inherited per-phase overrides."""
    from decisionlift.evaluations.common.design import decision_versions, feature_selector_recipe

    scoped = {}
    for phase in ("B1", "B2", "B3",
                  "B4", *GROUP_B_CONFIGS):
        config = load_yaml(phase)
        pins = config.get("dataset_feature_artifacts", {})
        scoped[phase] = {
            "selectors": {p: feature_selector_recipe(config, p) for p in providers},
            "pins": {dataset: {p: items[p] for p in providers if p in items}
                     for dataset, items in pins.items() if any(p in items for p in providers)},
        }
    return digest({"decision_model_versions": decision_versions(providers), "phase_inputs": scoped})


if __name__ == "__main__":
    import sys

    if "--all" in sys.argv[1:]:
        catalog = load_yaml("B1/models")["models"]
        print(json.dumps({"evaluation_identity": evaluation_identity(),
                          "protocol_identity": protocol_identity(),
                          "predictor_identities": {name: predictor_identity(name) for name in sorted(catalog)}},
                         indent=2))
    else:
        print(json.dumps({"evaluation_identity": evaluation_identity()}))
