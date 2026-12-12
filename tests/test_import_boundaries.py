"""The package dependency rules of the DecisionLift layout (config/structure.yaml v6).

    core          imports nothing else in decisionlift
    datasets      core
    models        core
    features      core
    evaluations   core, features, models (through the registry), results
                  A and B never import each other; contracts (predictor contracts) and
                  gates may import common, gates may import contracts
    reporting     never models or platform
    platform      core (and the framework it schedules), never evaluations.A/B or reporting
    anything      never `study` (the paper), never `src` (except the frozen-tokenizer shim)

Every import statement counts, including imports inside functions. `ALLOWED` lists the
remaining reviewed cross-edges module by module; it may shrink, never grow silently.
"""

from __future__ import annotations

import ast
import importlib
import re

import pytest

from decisionlift.core.utils import paths

ROOT = paths.REPO_ROOT
PACKAGE = ROOT / "decisionlift"
SRC = ROOT / "src"
#: Frozen trees: inspected, never edited or linted.
FROZEN = ("datasets/upstream/", "models/encoders/vendor/", "models/decision/runtimes/upstream/")
#: Group -> groups it may import (besides itself).
MAY_IMPORT = {
    "core": set(),
    "api": {"core", "results", "suites"},  # The public facade resolves a named suite for collect/verify.
    "datasets": {"core"},
    "models": {"core"},
    "features": {"core"},
    "evaluations.common": {"core", "features", "models", "results"},
    # Predictor contracts: a framework evaluation any registered predictor can run.
    "evaluations.contracts": {"core", "features", "models", "results", "evaluations.common"},
    "evaluations.gates": {"core", "features", "models", "results", "evaluations.common",
                          "evaluations.contracts"},
    "evaluations.A": {"core", "features", "models", "results", "evaluations.common"},
    "evaluations.B": {"core", "features", "models", "results", "evaluations.common"},
    "evaluations": {"core"},
    "results": {"core"},
    "suites": {"core"},
    "reporting": {"core", "datasets", "features", "results", "evaluations.common",
                  "evaluations.A", "evaluations.B", "evaluations.gates", "suites"},
    "platform": {"core", "datasets", "features", "models", "results", "evaluations.common",
                 "evaluations.gates"},
    "root": {"core", "suites", "results", "reporting"},
}
#: Reviewed exceptions: (importing module or package, imported module or package).
ALLOWED = {
    # The platform interface resolves the configured deployment. Only that interface and its
    # storage delegates may import the platform namespace from core.
    ("decisionlift.core.utils.paths", "decisionlift.platform"),
    # Decision-model runtimes build the frozen decision requests and stores they answer.
    ("decisionlift.models", "decisionlift.features"),
    # Dataset preparation helpers feed question construction and store recipes.
    ("decisionlift.features", "decisionlift.datasets.support"),
    # Extraction drives decision-model and embedder runtimes it was written for.
    ("decisionlift.features", "decisionlift.models"),
    # PCA and extraction read shared protocol constants (folds, B2 grid, admission views).
    ("decisionlift.features", "decisionlift.evaluations.common"),
    # The shared gains table reuses the A2 robustness factors (one definition of the factors);
    # B6 moderators read A1/A2 compact exports as covariates, so they live in common, not B.
    ("decisionlift.evaluations.common.gains", "decisionlift.evaluations.A"),
    ("decisionlift.evaluations.common.moderators", "decisionlift.evaluations.A"),
    # The named B cohort follows the public suite's pinned dataset list.
    ("decisionlift.evaluations.common.components", "decisionlift.suites"),
    ("decisionlift.evaluations.common.campaign", "decisionlift.suites"),
    # B0 qualification consumes the predictor-contract reports; the old module path of the
    # fixture runner stays as an alias of the framework module (frozen Slurm sources run it).
    ("decisionlift.evaluations.common.qualification", "decisionlift.evaluations.contracts"),
    ("decisionlift.evaluations.common.predictor_contracts", "decisionlift.evaluations.contracts"),
    # The suite owns the cohort names and the default cohort.
    ("decisionlift.evaluations.common.design", "decisionlift.suites"),
    # Evaluations read dataset preparation facts (field types, text reuse, dimensions).
    ("decisionlift.evaluations", "decisionlift.datasets.support"),
}
#: The only modules that may import the `src` package: the frozen-tokenizer compatibility shim.
SRC_IMPORTERS = {"decisionlift/models/decision/runtimes/frozen_tokenizers.py",
                 "src/__init__.py", "src/jev/__init__.py", "src/jev/tokenization.py",
                 "src/jev/decision_tokenization.py"}


def _modules(base=PACKAGE):
    for path in sorted(base.rglob("*.py")):
        relative = path.relative_to(base).as_posix()
        if relative.startswith(FROZEN) or "__pycache__" in relative:
            continue
        yield relative, path


def _module_name(path) -> str:
    return path.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".").removesuffix(".__init__")


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            package = _module_name(path if path.name == "__init__.py" else path.parent / "__init__.py")
            module = (importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                      if node.level else node.module)
            if module:
                yield module
                yield from (f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id in {"import_module", "__import__"}
                    or isinstance(fn, ast.Attribute) and fn.attr == "import_module"):
                target = node.args[0].value
                if isinstance(target, str):
                    if target.startswith("."):
                        package = next((kw.value for kw in node.keywords if kw.arg == "package"), None)
                        if package is None and len(node.args) > 1:
                            package = node.args[1]
                        if isinstance(package, ast.Name) and package.id == "__package__":
                            package = _module_name(path.parent / "__init__.py")
                        elif isinstance(package, ast.Constant) and isinstance(package.value, str):
                            package = package.value
                        else:
                            continue
                        target = importlib.util.resolve_name(target, package)
                    yield target


def _group(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != "decisionlift":
        return None
    if len(parts) == 1 or parts[1] in {"cli", "__main__"}:
        return "root"
    if parts[1] == "evaluations":
        if len(parts) == 2 or parts[2] == "__init__":
            return "evaluations"
        return (f"evaluations.{parts[2]}" if parts[2] in {"A", "B", "common", "gates", "contracts"}
                else "evaluations")
    return parts[1]


def _within(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _is_module(name: str) -> bool:
    relative = name.replace(".", "/")
    return (ROOT / f"{relative}.py").is_file() or (ROOT / relative / "__init__.py").is_file()


def test_the_framework_has_the_registered_level_one_packages():
    found = {p.name for p in PACKAGE.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert found == {"core", "datasets", "models", "features", "evaluations", "results",
                     "reporting", "platform", "suites"}
    for name in found:
        assert (PACKAGE / name / "__init__.py").is_file(), name


def test_no_package_imports_across_a_forbidden_boundary():
    violations = []
    for _relative, path in _modules():
        source = _module_name(path)
        group = _group(source)
        for imported in set(_imports(path)):
            target = _group(imported)
            if target is None or target == group or not _is_module(imported):
                continue
            if target in MAY_IMPORT[group]:
                continue
            if imported == "decisionlift":
                continue  # the root package itself (its docstring only), e.g. for `__file__`
            if any(_within(source, a) and _within(imported, b) for a, b in ALLOWED):
                continue
            violations.append(f"{source} -> {imported}")
    assert not violations, "\n".join(sorted(violations))


def test_group_a_and_group_b_never_import_each_other():
    crossing = [f"{_module_name(p)} -> {m}" for _r, p in _modules()
                for m in set(_imports(p))
                if {_group(_module_name(p)), _group(m)} == {"evaluations.A", "evaluations.B"}]
    assert not crossing, "\n".join(sorted(crossing))


def test_core_only_resolves_the_selected_platform_outside_core():
    bad = [f"{_module_name(p)} -> {m}" for r, p in _modules() if r.startswith("core/")
           for m in set(_imports(p)) if _group(m) not in {None, "core"}
           and (r, m) != ("core/utils/paths.py", "decisionlift.platform")]
    assert not bad, "\n".join(sorted(bad))


def test_reporting_imports_no_models_or_platform():
    bad = [f"{_module_name(p)} -> {m}" for r, p in _modules() if r.startswith("reporting/")
           for m in set(_imports(p)) if _group(m) in {"models", "platform"}]
    assert not bad, "\n".join(sorted(bad))


#: Compatibility paths left where executed notebooks or frozen job scripts still import a module
#: that moved to the study. Each replaces itself by the study module and holds no code.
STUDY_SHIMS = {
    "evaluations/B/group_b_views.py": "study.group_b_views",
}


def test_nothing_in_the_framework_imports_the_study():
    bad = [f"{_module_name(p)} -> {m}" for r, p in _modules()
           for m in set(_imports(p)) if (m == "study" or m.startswith("study."))
           and STUDY_SHIMS.get(r) != m]
    assert not bad, "\n".join(sorted(bad))


def test_study_shims_are_the_moved_modules():
    for relative, target in STUDY_SHIMS.items():
        tree = ast.parse((PACKAGE / relative).read_text(encoding="utf-8"))
        assert not [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))], relative
        shim = importlib.import_module(_module_name(PACKAGE / relative))
        assert shim is importlib.import_module(target), relative


#: The framework surface the paper's `study/` (including its notebook views) may use: the
#: public facade `decisionlift.api` plus these documented public modules. Configuration, paths,
#: checksums and run identities come through `decisionlift.api`, never `core` directly. Grow it
#: only with a reviewed public module. `platform.vsc.compute_ledger` is the campaign audit's
#: reading of the VSC job ledger (the study, unlike the framework, describes its VSC runs).
STUDY_PUBLIC_MODULES = {
    "decisionlift.api",
    "decisionlift.datasets.support.field_types",
    "decisionlift.evaluations.A", "decisionlift.evaluations.B", "decisionlift.evaluations.common",
    *(f"decisionlift.evaluations.A.{m}" for m in (
        "comparison_report", "diagnostic_reports", "geometry_export", "geometry_study", "group_a",
        "meaning_swap", "model_properties", "replay_evidence", "response_bias", "robustness",
        "robustness_export", "study_reports", "synthesis", "zero_shot")),
    *(f"decisionlift.evaluations.B.{m}" for m in ("complementarity", "exports", "fold_wins")),
    *(f"decisionlift.evaluations.common.{m}" for m in (
        "acceptance", "campaign", "cohorts", "data_efficiency", "design", "endpoints", "features", "gains",
        "inference", "moderators", "predictions", "qualification", "records", "results", "row_benefit",
        "study_export")),
    *(f"decisionlift.features.extraction.{m}" for m in (
        "alternatives", "extraction", "hosted", "prefix_pilot", "spending", "token_audit")),
    *(f"decisionlift.features.questions.{m}" for m in (
        "identity", "provider", "question_bank", "requests", "templates")),
    "decisionlift.features.stores.cache", "decisionlift.features.stores.portable_features",
    "decisionlift.platform.vsc.compute_ledger",
    "decisionlift.reporting", "decisionlift.reporting.layout", "decisionlift.reporting.notebook_display",
    "decisionlift.reporting.notebook_report", "decisionlift.reporting.style",
    "decisionlift.results.metrics",
}


def test_the_study_uses_only_the_api_and_the_listed_public_modules():
    bad = []
    for path in sorted((ROOT / "study").rglob("*.py")):
        for module in set(_imports(path)):
            if _group(module) is None or not _is_module(module) or module == "decisionlift":
                continue
            if module not in STUDY_PUBLIC_MODULES:
                bad.append(f"{path.relative_to(ROOT).as_posix()} -> {module}")
    assert not bad, "\n".join(sorted(bad))


#: Files of the parallel qualification work (owned by another branch) that still name the VSC
#: platform; fold them in after that branch merges. They may not grow.
VSC_REFERENCE_PENDING = {
    "evaluations/common/predictors.py", "evaluations/common/predictor_contracts.py",
    "evaluations/common/qualification.py", "evaluations/gates/B0.py", "evaluations/gates/gate_0.py",
}
#: The hook registry and its compatibility names: the only framework code that names VSC.
VSC_REFERENCE_REGISTRY = {
    "platform/__init__.py",  # selects a bundled platform and unions their patterns
    "core/utils/paths.py",  # `on_vsc`, the historical name of `on_cluster` for sealed jobs
    "core/utils/check_libraries.py",  # the read-only `vsc-library` submodule's directory name
}


def _outside_vsc_platform():
    for relative, path in _modules():
        if not relative.startswith("platform/vsc/"):
            yield relative, path


def test_framework_modules_never_import_the_vsc_platform():
    # Includes `from decisionlift.platform import vsc` and `import_module("...platform.vsc...")`;
    # only the platform registry may name the bundled platform.
    bad = [f"{relative} -> {m}" for relative, path in _outside_vsc_platform()
           if relative not in VSC_REFERENCE_REGISTRY | VSC_REFERENCE_PENDING
           for m in set(_imports(path)) if _within(m, "decisionlift.platform.vsc")]
    assert not bad, "\n".join(sorted(bad))


def _code_mentions_vsc(path) -> list[int]:
    """Lines whose code (names, attributes or strings, not docstrings or comments) names VSC."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)
                  and isinstance(node.body[0].value, ast.Constant)}
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = node.attr
        elif isinstance(node, ast.alias):
            text = node.name
        elif isinstance(node, ast.ImportFrom):
            text = node.module or ""
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            text = node.value
        else:
            continue
        if "vsc" in text.lower():
            lines.add(getattr(node, "lineno", 0))
    return sorted(lines)


def test_framework_code_reaches_vsc_only_through_the_platform_hooks():
    found = {relative: _code_mentions_vsc(path) for relative, path in _outside_vsc_platform()
             if relative not in VSC_REFERENCE_REGISTRY | VSC_REFERENCE_PENDING}
    found = {relative: lines for relative, lines in found.items() if lines}
    assert not found, found


def test_only_the_frozen_tokenizer_shim_imports_src():
    roots = [ROOT / "decisionlift", ROOT / "study", ROOT / "src", ROOT / "tests", ROOT / "scripts"]
    bad = []
    for base in roots:
        for path in sorted(base.rglob("*.py")):
            relative = path.relative_to(ROOT).as_posix()
            if "__pycache__" in relative or relative in SRC_IMPORTERS or relative.startswith(
                    tuple(f"decisionlift/{f}" for f in FROZEN)):
                continue
            if relative == "tests/test_import_boundaries.py":
                continue  # this file checks the shim itself
            for module in set(_imports(path)):
                if module == "src" or module.startswith("src."):
                    if relative.startswith("tests/") and module.startswith("src.jev"):
                        continue  # tests exercise the frozen tokenizers through their package
                    bad.append(f"{relative} -> {module}")
    assert not bad, "\n".join(sorted(bad))


def test_src_holds_only_the_frozen_tokenizers_and_their_shim():
    found = sorted(p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py") if "__pycache__" not in p.parts)
    assert found == ["__init__.py", "jev/__init__.py", "jev/decision_tokenization.py", "jev/tokenization.py"]


def test_no_top_level_package_shadows_the_standard_library():
    import sys

    top = {p.name for p in ROOT.iterdir() if (p / "__init__.py").is_file()}
    assert not top & set(sys.stdlib_module_names)


def test_every_platform_provides_every_benchmark_hook():
    from decisionlift.core import platform as interface

    for implementation in (paths.platform_module(), importlib.import_module("decisionlift.platform.local")):
        missing = [name for name in interface.HOOKS if not callable(getattr(implementation, name, None))]
        assert not missing, (implementation.__name__, missing)


def test_the_frozen_tokenizers_import_through_their_declared_aliases():
    from src.jev import FROZEN_IMPORTS, decision_tokenization, tokenization

    assert tokenization.semantic_question is importlib.import_module(
        "decisionlift.features.questions.provider").semantic_question
    assert decision_tokenization.legacy is tokenization
    for name, target in FROZEN_IMPORTS.items():
        assert importlib.import_module(name) is importlib.import_module(target)
    # The old parent package is a shim: binding `preflight` on it must never shadow the real
    # `decisionlift.platform.vsc.preflight` (that once recursed through the storage-policy hook).
    real = importlib.import_module("decisionlift.platform.vsc.preflight")
    importlib.import_module("src.cluster.preflight")
    platform_package = importlib.import_module("decisionlift.platform.vsc")
    assert platform_package.preflight is real
    assert importlib.import_module("src.cluster") is not platform_package
    assert importlib.import_module("src.utils.paths").__spec__.name == "decisionlift.core.utils.paths"


def test_the_import_origin_guard_accepts_the_checkout_and_its_execution_source(tmp_path):
    from decisionlift.platform import vsc

    package = tmp_path / "checkout" / "decisionlift" / "__init__.py"
    assert vsc.import_origin_failure(str(package), cwd=tmp_path / "checkout", environ={}) is None
    release = tmp_path / "release"
    assert vsc.import_origin_failure(str(release / "decisionlift" / "__init__.py"), cwd=tmp_path / "checkout",
                                     environ={vsc.EXECUTION_ROOT_VARIABLE: str(release)}) is None
    stale = tmp_path / "site-packages" / "decisionlift" / "__init__.py"
    failure = vsc.import_origin_failure(str(stale), cwd=tmp_path / "checkout", environ={})
    assert failure and "site-packages" in failure
    assert vsc.import_origin_failure(cwd=ROOT, environ={}) is None  # this checkout, from its root


def test_jobs_fail_loudly_when_decisionlift_comes_from_elsewhere(monkeypatch, tmp_path):
    from decisionlift.platform import vsc

    monkeypatch.setenv("VSC_DATA", str(tmp_path))
    monkeypatch.delenv(vsc.EXECUTION_ROOT_VARIABLE, raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="not from the job checkout"):
        vsc.check_if_present()


@pytest.mark.parametrize("relative", [r for r, _ in _modules()] + [
    f"../{p.relative_to(ROOT).as_posix()}" for p in sorted((ROOT / "study").rglob("*.py"))])
def test_every_module_imports(relative):
    path = (PACKAGE / relative).resolve()
    if path.name == "__main__.py":
        pytest.skip("__main__ runs the CLI on import")
    importlib.import_module(_module_name(path))


#: Cluster-specific names: the VSC site, its clusters, partitions, account and storage, and the
#: Slurm environment. Only the platform adapters (`decisionlift/platform/`) may use them in code
#: (names, attributes and strings; docstrings and comments may describe a deployment).
CLUSTER_NAMES = re.compile(r"mindwell|vsc|slurm_|gpfs|graniterapids|gpu_b200|lp_verbekelab", re.IGNORECASE)
#: Reviewed framework references kept for compatibility: the hook registry's historical names.
CLUSTER_REFERENCE_REGISTRY = {
    "core/utils/paths.py": 4,  # `on_vsc`, `native_gpfs_project` (historical names) and a TAR error message
    "core/utils/check_libraries.py": 1,  # the read-only `vsc-library` submodule's directory name
}
#: Remaining hits in modules owned by other work (file -> lines with a hit on 9 December 2026).
#: Each should move behind a `decisionlift.core.platform` hook (`job_context`, `job_origin`,
#: `cpu_cluster`, ...). The counts may shrink, never grow.
CLUSTER_REFERENCE_PENDING = {
    "evaluations/A/comparison_report.py": 2, "evaluations/A/comparison_shards.py": 1,
    "evaluations/A/geometry_export.py": 1, "evaluations/A/meaning_swap.py": 6,
    "evaluations/A/response_bias.py": 2, "evaluations/A/robustness_export.py": 1,
    "evaluations/A/score_exports.py": 1, "evaluations/common/benchmark_sizing.py": 4,
    "evaluations/common/campaign.py": 1, "evaluations/common/label_probe.py": 1,
    "evaluations/common/predictors.py": 2, "evaluations/common/qualification.py": 3,
    "evaluations/common/records.py": 2, "evaluations/common/study_export.py": 1,
    "evaluations/contracts/fixtures.py": 4, "evaluations/gates/B0.py": 1, "evaluations/gates/gate_0.py": 1,
    "features/extraction/checkpoints.py": 1, "features/extraction/self_hosted.py": 4,
    "features/extraction/text_embeddings.py": 1, "features/extraction/token_audit.py": 4,
    "features/extraction/token_shards.py": 3, "features/pca/prepare_pca.py": 1,
    "models/encoders/tar.py": 3, "models/native/ag_mm_backend.py": 1, "models/native/tabstar.py": 1,
    "models/predictors/checkpoint_paths.py": 4,
    "reporting/execute_notebook.py": 1, "reporting/run_notebooks.py": 2,
}


def _cluster_lines(path) -> set[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr)
                  and isinstance(node.body[0].value, ast.Constant)}
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, (ast.Attribute,)):
            text = node.attr
        elif isinstance(node, ast.alias):
            text = node.name
        elif isinstance(node, ast.ImportFrom):
            text = node.module or ""
        elif isinstance(node, ast.arg):
            text = node.arg
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            text = node.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            text = node.value
        else:
            continue
        if CLUSTER_NAMES.search(text):
            lines.add(node.lineno)
    return lines


def test_framework_code_outside_the_platform_adapters_names_no_cluster():
    allowed = {**CLUSTER_REFERENCE_REGISTRY, **CLUSTER_REFERENCE_PENDING}
    found = {}
    for relative, path in _modules():
        if relative.startswith("platform/"):
            continue
        lines = _cluster_lines(path)
        if len(lines) > allowed.get(relative, 0):
            found[relative] = sorted(lines)
    assert not found, ("Reach the cluster through decisionlift.core.platform hooks instead: "
                       f"{found}")
