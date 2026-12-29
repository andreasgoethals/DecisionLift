"""Cross-file research contracts, independent of API/model execution."""

import re
import subprocess
import tomllib
from urllib.parse import unquote

import yaml

from decisionlift.core.utils import paths
from decisionlift.core.utils.config import load_yaml
from decisionlift.evaluations.common.metrics import METRICS_VERSION
from decisionlift.evaluations.common.predictors import MAIN_MODELS, TEXT_MODELS
from decisionlift.features.catalog import PINS, SELF_HOSTED
from decisionlift.features.extraction.token_audit import HOSTED_UNAVAILABLE
from decisionlift.features.questions.context import CONTEXT_LIMITS


def test_active_rosters_and_provider_pins_agree():
    catalog = load_yaml("extractors")["candidates"]
    roster = set(catalog)
    assert set(SELF_HOSTED) == {p for p, cfg in catalog.items() if cfg["delivery"] == "self_hosted"}
    assert {"jev"} <= set(HOSTED_UNAVAILABLE) <= roster - set(SELF_HOSTED)
    main = load_yaml("B1")
    assert set(load_yaml("decision_pilot")["providers"]) == set(main["candidate_extractors"]) == roster
    plugins = {p for edition in main["decision_extensions"].values() if edition.get("plugins")
               for p in edition["add"]}
    assert plugins.isdisjoint(roster)
    assert set(load_yaml("A1")["comparison"]["providers"]) == set(main["feature_selectors"]) == roster | plugins
    for provider in plugins:
        assert main["feature_selectors"][provider]["provider"] == provider
    assert {k: v["context_tokens"] for k, v in catalog.items()} == CONTEXT_LIMITS
    assert all(catalog[p]["revision"] == PINS[p] for p in SELF_HOSTED)
    cfg = load_yaml("feature_creation")
    assert catalog["jev"]["model"] == cfg["jev"]["model"]
    assert catalog["jev"]["input_price_per_million_usd"] == cfg["cost"]["input_price_per_million"]
    assert (
        catalog["jev"]["context_tokens"]
        == cfg["provider_reference"]["state_plus_longest_question_tokens"]
    )


def test_execution_catalog_and_metric_version_match_implementation():
    from decisionlift.evaluations.common.features import (
        B1_FEATURE_SETS,
        EMBEDDING_FEATURE_SETS,
        NATIVE_FEATURE_SETS,
        TAR_FEATURE_SETS,
    )

    for config, combinations in (
        ("B1", B1_FEATURE_SETS),
        ("B3", TAR_FEATURE_SETS),
        ("B2", EMBEDDING_FEATURE_SETS[:1]),
        ("B4", NATIVE_FEATURE_SETS[:1]),
    ):
        assert tuple(load_yaml(config)["candidate_combinations"]) == combinations
    assert load_yaml("feature_creation/text_embeddings")["predictor_roster"] == "B1/candidate_models"
    from decisionlift.core import registry
    from decisionlift.models.predictors._spec import UNQUALIFIED

    # Every study predictor has a B1 recipe; framework-catalogue predictors carry their own.
    study = {m for m in MAIN_MODELS + TEXT_MODELS if registry.predictor(m).status != UNQUALIFIED}
    assert set(load_yaml("B1/models")["models"]) == study
    assert (
        load_yaml("B1/protocol")["evaluation"]["metric_conventions"]["version"]
        == METRICS_VERSION
    )
    for folder in (paths.REPO_ROOT / "config").iterdir():
        assert (folder.is_dir() and folder.name in paths.layout().top_level) or (
            folder.name in {"structure.yaml", "layout_aliases.yaml"})


def test_citation_matches_project_metadata():
    project = tomllib.loads((paths.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    citation = yaml.safe_load((paths.REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["cff-version"] == "1.2.0" and citation["type"] == "software"
    assert citation["version"] == project["version"]
    assert citation["repository-code"] == project["urls"]["Repository"]
    author = citation["authors"][0]
    assert author["given-names"] + " " + author["family-names"] == project["authors"][0]["name"]
    assert citation["license"] == (paths.REPO_ROOT / "LICENSE").read_text().split()[0]


def test_public_readme_links_resolve_without_private_manuals():
    root = paths.REPO_ROOT
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=root,
    ).decode("utf-8").strip("\0").split("\0"))
    for source in sorted(name for name in tracked if name.endswith(".md")):
        document = root / source
        body = document.read_text(encoding="utf-8")
        for match in re.finditer(r"\[[^\]]*\]\((<[^>]+>|[^)]+)\)", body):
            target = match[1].strip("<>").split("#", 1)[0]
            if not target or re.match(r"[a-z]+:", target):
                continue
            path = (document.parent / unquote(target)).resolve()
            relative = path.relative_to(root.resolve()).as_posix()
            assert not path.is_relative_to((root / "docs").resolve()), (source, target)
            assert path.exists(), (source, target)
            assert relative in tracked or (
                path.is_dir() and any(item.startswith(relative + "/") for item in tracked)
            ), (source, target)


def test_sensitive_and_large_artifacts_are_ignored(tmp_path):
    examples = [
        "AGENTS.md",
        "CLAUDE.md",
        "docs/TEMPLATE.md",
        "docs/nested/new-manual.md",
        "data/raw/dataset/data.csv",
        "data/.hosted-workspace",
        "data/hosted-results/provider-release.zip",
        "data/hosted/provider/ledger.sqlite3",
        "data/hosted_unverified/provider/usage.json",
        "data/decision_inputs/dataset.sqlite3",
        "data/jev_cache/dataset.sqlite3",
        "checkpoints/model/model.safetensors",
        "output_JEVPFN/All_Results.md",
        "output_JEVPFN/figures/CAPTIONS.md",
        "output_JEVPFN/figures/exp04_decision_features/01_a.pdf",
        "archive/layout_20261118/figures/general/a.pdf",
        "output_JEVPFN/4. experiment_1/results/predictions.parquet",
        "archived_output_JEVPFN/old/3. experiment_0/logs/test.log",
        ".maintenance.lock",
        "config/private/.env",
        "local/.env.test",
        "private/.git-credentials",
        ".netrc",
        "_netrc",
        ".credentials.json",
        ".secrets/access",
        "reruns/secrets/data.json",
        "reruns/credentials/keyring.txt",
        "user/credentials.production.json",
        "client_secret_local.json",
        "test/typesafe.local.json",
        "liquid.local.json",
        "ssh/id_rsa_copy",
        "ssh/id_ed25519",
        "ssh/id_ecdsa",
        "remote/private.ppk",
        "credentials/private.pem",
        "environments/gpu/bin/python",
    ]
    public = [
        ".env.example",
        "setup/.env.sample",
        "setup/.env.local.template",
        "setup/credentials.example.json",
        "client_secret.example.json",
        "notes/signing.public.pem",
        "test/id_ed25519.pub",
        "decisionlift/core/credentials.py",
    ]
    # A maintainer's global excludes can hide missing repository rules.
    empty = tmp_path / "empty.ignore"
    empty.touch()
    result = subprocess.run(
        ["git", "-c", f"core.excludesFile={empty}", "check-ignore", "--no-index", "--stdin", "-z"],
        input=("\0".join(examples + public) + "\0").encode("utf-8"),
        cwd=paths.REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0 and set(
        result.stdout.decode("utf-8").strip("\0").split("\0")
    ) == set(examples)
