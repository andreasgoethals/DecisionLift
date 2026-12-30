"""Discovery of every plug-in (`decisionlift.core.interfaces`), with no hard-coded lists.

A plug-in is a module attribute; the attribute name says what it is:

    DATASET     datasets      built in: decisionlift.datasets
    MODEL       decision      built in: decisionlift.models.decision
    EMBEDDER    embedders     built in: decisionlift.models.embedders
    ENCODER     encoders      built in: decisionlift.models.encoders   (label-trained)
    PREDICTOR   predictors    built in: decisionlift.models.predictors
    SYSTEM      native        built in: decisionlift.models.native     (raw-text systems)
    EVALUATION  evaluations   built in: decisionlift.evaluations.{gates,A,B}
    FIELD_PRESENTER field_presenters   extension for an already frozen single-request model
    SUITE       suites        built in: decisionlift/suites/*.yaml     (path or mapping)

Plug-ins come from three sources, so another project (for example DecisionSubtext) extends
DecisionLift without forking it:

1. the built-in packages above (`PACKAGES`; every public module, one plug-in per file);
2. installed distributions that declare entry points in the `decisionlift.plugins` group;
   each entry point names a module, which is imported with all its public submodules;
3. include paths: directories named by `DECISIONLIFT_PLUGINS` (os.pathsep-separated) or
   `include(...)` (the CLI's `--include <dir>`); every public `*.py` file in them is loaded.

External modules may define any of the attributes. Names must be unique per kind across all
sources: a collision fails loudly, naming both origins. Modules whose name starts with `_`
and built-in sub-packages (shared runtimes, vendored source) are not plug-ins. Order is the
declared `order`, then the name. Discovery happens on first use and imports nothing heavy.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import importlib.util
import os
import pkgutil
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import ModuleType

PACKAGES = {
    "datasets": ("decisionlift.datasets", "DATASET"),
    "decision": ("decisionlift.models.decision", "MODEL"),
    "hosted": ("decisionlift.models.decision", "HOSTED_BACKEND"),
    "embedders": ("decisionlift.models.embedders", "EMBEDDER"),
    "encoders": ("decisionlift.models.encoders", "ENCODER"),
    "predictors": ("decisionlift.models.predictors", "PREDICTOR"),
    "native": ("decisionlift.models.native", "SYSTEM"),
    "evaluations": (("decisionlift.evaluations.gates", "decisionlift.evaluations.A",
                     "decisionlift.evaluations.B"), "EVALUATION"),
    "interventions": ("decisionlift.evaluations.A.interventions", "INTERVENTION"),
}
#: Attribute of an external module -> kind (including extension-only declarations).
ATTRIBUTES = {attribute: kind for kind, (_, attribute) in PACKAGES.items()} | {
    "SUITE": "suites", "FIELD_PRESENTER": "field_presenters",
}
#: Kinds whose plug-ins are models (listed by `python -m decisionlift list`).
MODEL_KINDS = ("decision", "embedders", "encoders", "predictors", "native")
#: Capability kind name of each registry kind (`decisionlift.core.capabilities`).
CAPABILITY_KIND = {"decision": "decision", "embedders": "embedder", "encoders": "encoder",
                   "predictors": "predictor", "native": "native"}
ENTRY_POINT_GROUP = "decisionlift.plugins"
INCLUDE_ENV = "DECISIONLIFT_PLUGINS"
_CACHE: dict[str, dict] = {}
_ORIGINS: dict[tuple[str, str], str] = {}
_EXTERNAL: list | None = None
_INCLUDE: list[Path] = []


def _module(name: str):
    # `__import__` plus `sys.modules`, not `importlib.import_module`, so discovery survives
    # tests that replace `importlib.import_module` to fake third-party packages.
    __import__(name)
    return sys.modules[name]


def plugin_name(plugin) -> str:
    if isinstance(plugin, dict):
        return plugin["name"]
    return plugin.name if hasattr(plugin, "name") else plugin.meta.name


def _ordered(found: dict) -> dict:
    return dict(sorted(found.items(), key=lambda item: (getattr(item[1], "order", 1000), item[0])))


# -- external sources ------------------------------------------------------------------------
def include(*directories) -> None:
    """Add include-path directories (the CLI's `--include`); clears the discovery cache."""
    for directory in directories:
        path = Path(directory).resolve()
        if not path.is_dir():
            raise ValueError(f"Plug-in include path is not a directory: {path}")
        if path not in _INCLUDE:
            _INCLUDE.append(path)
    refresh()


def child_environment() -> dict[str, str]:
    """Resolve plug-in folders before an executor changes working directory."""
    env = os.environ.copy()
    if env.get(INCLUDE_ENV):
        env[INCLUDE_ENV] = os.pathsep.join(map(str, include_paths()))
    return env


def include_paths() -> list[Path]:
    """Explicit include paths, then those of `DECISIONLIFT_PLUGINS`, without duplicates."""
    found = list(_INCLUDE)
    for item in filter(None, os.environ.get(INCLUDE_ENV, "").split(os.pathsep)):
        path = Path(item).resolve()
        if not path.is_dir():
            raise ValueError(f"{INCLUDE_ENV} names a missing directory: {path}")
        if path not in found:
            found.append(path)
    return found


@lru_cache(maxsize=2048)
def _export_names(path: Path, mtime: int, size: int) -> frozenset[str]:
    """Read declarations without importing backend libraries or running project scripts."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names.update(x.id for x in node.targets if isinstance(x, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names)
    return frozenset(names & ATTRIBUTES.keys())


def _exports(path: Path) -> frozenset[str]:
    st = path.stat()
    return _export_names(path, st.st_mtime_ns, st.st_size)


def _with_submodules(module) -> list:
    modules = [module]
    for folder in getattr(module, "__path__", ()):
        root = Path(folder)
        for path in _plugin_files(root):
            relative = path.relative_to(root).with_suffix("").parts
            modules.append(_module(".".join((module.__name__, *relative))))
    return modules


def _plugin_files(root: Path):
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_"))
                         and d not in {"build", "dist", "venv", "site-packages", "node_modules", "tests"})
        for filename in sorted(names):
            if (filename.endswith(".py") and not filename.startswith((".", "_"))
                    and filename not in {"setup.py", "conftest.py"}):
                path = Path(folder) / filename
                if _exports(path):
                    yield path


def _load_file(path: Path, root: Path):
    tag = hashlib.sha256(str(root).encode()).hexdigest()[:10]
    relative = path.relative_to(root).with_suffix("").parts
    prefix = "decisionlift_include_" + tag
    for depth in range(len(relative)):
        package_name = ".".join((prefix, *relative[:depth]))
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__package__ = package_name
            package.__path__ = [str(root.joinpath(*relative[:depth]))]
            sys.modules[package_name] = package
    name = ".".join((prefix, *relative))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def external_modules() -> list[tuple[str, object]]:
    """`(origin, module)` of every entry-point and include-path plug-in module."""
    global _EXTERNAL
    if _EXTERNAL is None:
        found = []
        for entry in sorted(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
            origin = f"entry point {entry.name} ({entry.module})"
            if attr := getattr(entry, "attr", None):
                symbol = attr.split(".")[-1]
                if symbol not in ATTRIBUTES:
                    raise ValueError(f"{origin}: use a module or one of its declared plug-in exports")
                module = ModuleType(entry.module + "." + symbol)
                target = entry.load()
                source = sys.modules.get(entry.module)
                module.__file__ = getattr(source, "__file__", None)
                setattr(module, symbol, target)
                found.append((origin, module))
            else:
                found += [(origin, m) for m in _with_submodules(_module(entry.module))]
        for root in include_paths():
            for path in _plugin_files(root):
                found.append((f"include path {root}", _load_file(path, root)))
        _EXTERNAL = found
    return list(_EXTERNAL)


# -- discovery -------------------------------------------------------------------------------
def _same(existing, plugin) -> bool:
    return existing is plugin or getattr(existing, "_wrapped", None) is plugin


def _add(found: dict, kind: str, plugin, origin: str, module=None) -> None:
    name = plugin_name(plugin)
    if name in found and _same(found[name], plugin):
        return
    if name in found:
        raise ValueError(f"Two {kind} plug-ins share the name {name!r}: "
                         f"{_ORIGINS.get((kind, name), 'built in')} and {origin}")
    if kind == "decision":
        from decisionlift.core.interfaces import as_decision_model

        plugin = as_decision_model(plugin, origin=origin)
        if plugin.access == "api" and getattr(plugin, "backend", None) is None:
            # Pre-hierarchy API plug-ins exported their backend beside MODEL.
            backend = getattr(module, "HOSTED_BACKEND", None)
            if backend is not None and getattr(plugin, "_wrapped", None) is not None:
                object.__setattr__(plugin, "_backend", backend)
    if kind in CAPABILITY_KIND:
        from decisionlift.core.capabilities import validate

        problems = validate(plugin, CAPABILITY_KIND[kind])
        if kind == "decision":
            from decisionlift.core.interfaces import decision_problems

            problems += decision_problems(plugin)
        if problems:
            raise ValueError(f"{origin}: " + "; ".join(problems))
    required = {
        "datasets": ("load",), "hosted": ("open_client", "campaign"),
        "interventions": ("eligible", "transform", "align"), "field_presenters": ("present_fields",),
        "evaluations": ("version", "components", "plan"), "predictors": ("build",), "native": ("build",),
        "decision": ("predict",), "embedders": ("open_encoder",) if getattr(plugin, "training", None) != "label_trained" else (),
    }
    missing = [method for method in required.get(kind, ()) if not callable(getattr(plugin, method, None))]
    if missing:
        raise ValueError(f"{origin}: {name} is missing {', '.join(missing)}")
    found[name] = plugin
    _ORIGINS[(kind, name)] = origin


def discover(kind: str, *, refresh: bool = False) -> dict:
    """`{name: plug-in}` of one kind from every source, in declared order; names are unique."""
    if refresh:
        _clear_discovery()
    if kind == "suites":
        return suite_documents()
    if kind not in _CACHE:
        found: dict = {}
        if kind in PACKAGES:
            packages, attribute = PACKAGES[kind]
            for package_name in (packages,) if isinstance(packages, str) else packages:
                package = _module(package_name)
                for info in pkgutil.iter_modules(package.__path__):
                    if info.ispkg or info.name.startswith("_"):
                        continue
                    fullname = f"{package_name}.{info.name}"
                    spec = importlib.util.find_spec(fullname)
                    if spec and spec.origin and spec.origin.endswith(".py") and attribute not in _exports(Path(spec.origin)):
                        continue
                    module = _module(fullname)
                    plugin = getattr(module, attribute, None)
                    if plugin is not None:
                        _add(found, kind, plugin, f"built in ({module.__name__})", module)
        attributes = [a for a, k in ATTRIBUTES.items() if k == kind]
        for origin, module in external_modules():
            for attribute in attributes:
                plugin = getattr(module, attribute, None)
                if plugin is not None:
                    _add(found, kind, plugin, f"{origin}: {module.__name__}", module)
        if kind == "decision":
            # Resolve references after discovery so external modules can be loaded in either order.
            for name, route in found.items():
                target = getattr(route, "serves", None)
                if target is None:
                    continue
                if target not in found or found[target].access != "open_weight":
                    raise ValueError(f"{name}: serves must refer to a registered open-weight model")
                pin = getattr(route, "serves_revision", None)
                if pin is not None and pin != found[target].revision:
                    raise ValueError(f"{name}: served checkpoint differs from {target}'s pinned revision")
        if kind == "hosted":
            # A one-file hosted model carries its backend; it needs no separate HOSTED_BACKEND.
            for name, model in discover("decision").items():
                backend = getattr(model, "backend", None)
                if model.access == "api" and backend is not None and name not in found:
                    _add(found, kind, backend, _ORIGINS[("decision", name)])
        _CACHE[kind] = _ordered(found)
    return dict(_CACHE[kind])


def origin(kind: str, name: str) -> str:
    """Where a discovered plug-in came from (built in, entry point or include path)."""
    plugins = discover(kind)
    if kind == "suites" and name in plugins:
        return _ORIGINS.get((kind, name), "built in (decisionlift.suites)")
    return _ORIGINS[(kind, name)]


def refresh() -> None:
    """Reload plug-in declarations on the configured include paths."""
    _clear_discovery()


def _clear_discovery() -> None:
    global _EXTERNAL
    _CACHE.clear()
    _ORIGINS.clear()
    _EXTERNAL = None
    _export_names.cache_clear()
    importlib.invalidate_caches()
    for name in tuple(sys.modules):
        if name.split(".", 1)[0].startswith("decisionlift_include_"):
            sys.modules.pop(name)


def _one(kind: str, name: str, label: str):
    try:
        return discover(kind)[name]
    except KeyError:
        raise ValueError(f"Unknown {label}: {name}") from None


# -- selection by capability -----------------------------------------------------------------
def select(*kinds: str, **flags) -> dict:
    """`{name: plug-in}` of the given kinds whose capability flags match (`training=...`,
    `access=...`, `hidden_states=True`), in declared order within each kind."""
    from decisionlift.core import capabilities

    selected = {}
    for kind in kinds:
        for name, plugin in discover(kind).items():
            if capabilities.matches(plugin, **flags):
                if name in selected:
                    raise ValueError(f"Component name {name!r} is used by two selected kinds")
                selected[name] = plugin
    return selected


def release_identity(section: str, name: str):
    """A suite's declared release identity (`release_identities: {section: {name: value}}`).

    Used only when the study configuration that normally declares it is absent (an installed
    framework outside a study checkout). Suites that declare different values fail loudly.
    """
    values = {((doc.get("release_identities") or {}).get(section) or {}).get(name)
              for doc in suite_documents().values()} - {None}
    if len(values) > 1:
        raise ValueError(f"Suites declare different release {section} for {name}: {sorted(map(str, values))}")
    return values.pop() if values else None


def component_revision(plugin, *, required: bool = False) -> str:
    """The release identity used by both the prediction producer and the scorer."""
    from decisionlift.core.utils.paths import StudyConfigurationMissing

    # Older non-decision plug-ins publish the same identity as `version`.
    try:
        revision = getattr(plugin, "revision", None) or getattr(plugin, "version", None)
    except StudyConfigurationMissing:
        revision = release_identity("component_revisions", plugin.name)
        if revision is None:
            raise
    if revision is None:
        revision = ""
    if not isinstance(revision, str) or (required and not revision.strip()):
        raise ValueError(f"{plugin.name} must declare a non-empty component revision to publish measurements")
    return revision


def component(name: str, *kinds: str):
    """One model component by name among `kinds` (default: every model kind)."""
    matches = [found[name] for kind in kinds or MODEL_KINDS if name in (found := discover(kind))]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous component name {name!r} in the selected kinds")
    if not matches:
        raise ValueError(f"Unknown component: {name}")
    return matches[0]


# -- models ----------------------------------------------------------------------------------
@contextmanager
def hosted_release(model):
    """Expose one reviewed API release to all workers of an isolated CLI process.

    Enter before starting workers and leave after joining them. Never replace a
    built-in, an included plug-in, or a separately registered transport.
    """
    if model.access != "api" or model.backend is None or model.name != model.backend.name:
        raise ValueError("A hosted release needs a matching model and backend")
    decisions, backends = discover("decision"), discover("hosted")
    if model.name in decisions or model.name in backends:
        raise ValueError(f"Duplicate hosted release {model.name}")
    original = _CACHE["decision"], _CACHE["hosted"]
    try:
        _add(decisions, "decision", model, "reviewed release")
        _add(backends, "hosted", model.backend, "reviewed release")
        _CACHE["decision"], _CACHE["hosted"] = _ordered(decisions), _ordered(backends)
        yield model
    finally:
        _CACHE["decision"], _CACHE["hosted"] = original
        for kind in ("decision", "hosted"):
            _ORIGINS.pop((kind, model.name), None)


def decision_models(access: str | None = None) -> dict:
    """Registered decision models, optionally of one access route (`open_weight` | `api`)."""
    models = discover("decision")
    return {n: m for n, m in models.items() if access is None or m.access == access}


def decision_model(name: str):
    return _one("decision", name, "decision model")


def decision_routes(name: str) -> dict:
    """Linked implementations, each with its own version, cache, cost and results."""
    route = decision_model(name)
    target = getattr(route, "serves", None) or name
    return {key: model for key, model in decision_models().items()
            if key == target or getattr(model, "serves", None) == target}


def checkpoint_pins(name: str) -> dict:
    """The pinned checkpoint block declared in the decision model's own plug-in file."""
    return dict(getattr(decision_model(name), "checkpoint_settings", None) or {})


def embedders() -> dict:
    """Every registered embedder (zero-shot and label-trained alike)."""
    return discover("embedders")


def embedder(name: str):
    return _one("embedders", name, "embedder")


def encoders() -> dict:
    """Registered label-trained encoders (the `encoders` package)."""
    return discover("encoders")


def encoder(name: str):
    return _one("encoders", name, "label-trained encoder")


def native_systems() -> dict:
    return discover("native")


def predictors(family: str | None = None) -> dict:
    """Structured predictors and raw-text systems (`family` main | text), in declared order."""
    structured, native = discover("predictors"), discover("native")
    if overlap := structured.keys() & native.keys():
        raise ValueError(f"Predictor and native system names overlap: {sorted(overlap)}")
    found = _ordered({**structured, **native})
    return {n: p for n, p in found.items() if family is None or p.family == family}


def predictor(name: str):
    structured, native = discover("predictors"), discover("native")
    if name in structured and name in native:
        raise ValueError(f"Predictor and native system names overlap: {name}")
    found = structured.get(name) or native.get(name)
    if found is None:
        raise ValueError(f"Unknown predictor: {name}")
    return found


# -- evaluations and suites ------------------------------------------------------------------
def evaluations(group: str | None = None) -> dict:
    found = discover("evaluations")
    return {n: e for n, e in found.items() if group is None or e.group == group}


def evaluation(name: str):
    return _one("evaluations", name, "evaluation")


def suite_documents(directory: Path | None = None) -> dict[str, dict]:
    """Built-in suite files, then external `SUITE` plug-ins; a duplicate name fails loudly."""
    import yaml

    directory = directory if directory is not None else Path(__file__).resolve().parents[1] / "suites"
    found = {}
    for path in sorted(directory.glob("*.yaml")):
        found[path.stem] = yaml.safe_load(path.read_text(encoding="utf-8"))
        if found[path.stem].get("name") != path.stem:
            raise ValueError(f"Suite file {path.name} declares the name {found[path.stem].get('name')!r}")
    for name, document in external_suites().items():
        if name in found:
            raise ValueError(f"External suite {name!r} collides with a built-in suite")
        found[name] = document
    return found


def external_suites() -> dict:
    """`{name: SUITE}` from external plug-ins (a YAML path or a mapping with a `name`)."""
    import yaml

    found = {}
    for origin_, module in external_modules():
        value = getattr(module, "SUITE", None)
        if value is None:
            continue
        if not isinstance(value, dict):
            path = Path(value)
            if not path.is_absolute():
                if not getattr(module, "__file__", None):
                    raise ValueError(f"{origin_}: relative suite paths need a file-backed module")
                path = Path(module.__file__).parent / path
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if value["name"] in found:
            raise ValueError(f"Two external suites share the name {value['name']!r} ({origin_})")
        found[value["name"]] = value
        _ORIGINS[("suites", value["name"])] = origin_
    return found


# -- datasets --------------------------------------------------------------------------------
def datasets(*, selected: bool | None = None) -> dict:
    """Registered datasets; `selected=True` keeps the default-suite members."""
    found = discover("datasets")
    return {n: d for n, d in found.items() if selected is None or d.meta.selected == selected}


def dataset(name: str):
    return _one("datasets", name, "dataset")


def _collections() -> dict:
    return {id(d.collection): d.collection for d in datasets().values()
            if getattr(d, "collection", None) is not None}


def _catalogues(method: str) -> dict:
    collections = _collections()
    docs = [getattr(c, method)() for c in collections.values()]
    standalone = [d for d in datasets().values() if getattr(d, "collection", None) is None]
    if len(docs) == 1 and not standalone:
        return docs[0]
    semantics = method == "semantics"
    entries = {} if semantics else []
    sources = {}
    seen = set()
    for collection, doc in zip(collections.values(), docs, strict=True):
        if collection.name in sources:
            raise ValueError(f"Duplicate dataset collection name {collection.name}")
        sources[collection.name] = {k: v for k, v in doc.items() if k != "datasets"}
        ids = list(doc["datasets"]) if semantics else [d["id"] for d in doc["datasets"]]
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("Duplicate dataset in registered collections")
        seen.update(ids)
        if semantics:
            entries.update(doc["datasets"])
        else:
            for entry in doc["datasets"]:
                if "paper_summary" not in entry:
                    meta = datasets()[entry["id"]].meta
                    width = len(meta.non_text_columns) if meta.non_text_columns is not None else None
                    entry = {**entry, "paper_summary": {"rows": meta.rows, "text_columns": len(meta.text_columns),
                                                        "non_text_columns": width}}
                entries.append(entry)
    for dataset in standalone:
        meta = dataset.meta
        if meta.name in seen:
            raise ValueError(f"Dataset {meta.name} already belongs to a collection")
        seen.add(meta.name)
        if semantics:
            entries[meta.name] = {"task_type": meta.task_type, "target": meta.target,
                                  "dataset_display_name": meta.display_name,
                                  "classes": [vars(value).copy() for value in meta.classes]}
        else:
            width = len(meta.non_text_columns) if meta.non_text_columns is not None else None
            entries.append({"id": meta.name, "name": meta.display_name, "collection": meta.collection,
                            "revision": meta.revision, "source": meta.source, "text_columns": list(meta.text_columns),
                            "paper_summary": {"text_columns": len(meta.text_columns),
                                              "non_text_columns": width, "rows": meta.rows}})
    return {"collections": sources, "datasets": entries}


def load_catalog(name: str = "datasets") -> dict:
    """The dataset catalogue document (the former datasets.yaml), from registered datasets."""
    if name != "datasets":
        raise ValueError(f"Unknown dataset catalogue {name!r}; datasets are registered modules")
    return _catalogues("load_catalog")


def semantics_catalog() -> dict:
    """Source-backed dataset meanings (the former dataset_semantics.yaml)."""
    return _catalogues("semantics")


def load_dataset(entry: dict, *, allow_download: bool = False):
    """Load one catalogue entry through the collection of its registered dataset."""
    plugin = discover("datasets").get(entry.get("id"))
    if plugin is None:
        # Explicit entries also serve the synthetic qualification fixtures and pinned archives.
        candidates = [c for c in _collections().values()
                      if entry.get("collection") in (None, c.name)]
        if len(candidates) != 1:
            raise ValueError(f"Dataset {entry.get('id')!r} needs an unambiguous collection")
        return candidates[0].load(entry, allow_download=allow_download)
    collection = getattr(plugin, "collection", None)
    if collection is None:
        return plugin.load(allow_download=allow_download)
    return collection.load(entry, allow_download=allow_download)


def selected_entries(catalog: dict, cfg: dict) -> list[dict]:
    """Explicit cost/feasibility exclusions; exploration always retains the full catalog."""
    selection = cfg.get("dataset_selection") or {}
    # A null `exclude` excludes nothing and a null `include` keeps the whole catalogue.
    excluded = set(selection.get("exclude") or [])
    known = {entry["id"] for entry in catalog["datasets"]}
    if excluded - known:
        raise ValueError(f"Unknown excluded datasets: {sorted(excluded - known)}")
    included = known if selection.get("include") is None else set(selection["include"])
    if included - known:
        raise ValueError(f"Unknown included datasets: {sorted(included - known)}")
    selected = included - excluded
    return [entry for entry in catalog["datasets"] if entry["id"] in selected]


def component_kind(name: str) -> str:
    """Resolve the single score-record kind registered under this component name."""
    kinds = [schema_kind for role, schema_kind in CAPABILITY_KIND.items()
             if name in discover(role)]
    if not kinds:
        raise ValueError(f"Unknown component: {name}")
    if len(kinds) > 1:
        raise ValueError(f"Ambiguous component name {name!r} in {kinds}")
    return kinds[0]


def component_revisions() -> dict[str, str | None]:
    """Publish the component revision used for score identity and verification.

    A component whose revision is a study-pinned recipe (TAR reads the study's B3 settings) has
    no revision in an installed framework outside a study checkout: it maps to None.
    """
    from decisionlift.core.utils.paths import StudyConfigurationMissing

    found = {}
    for kind in MODEL_KINDS:
        for name, plugin in discover(kind).items():
            if name in found:
                raise ValueError(f"Ambiguous component name {name!r} in multiple component kinds")
            try:
                found[name] = component_revision(plugin)
            except StudyConfigurationMissing:
                found[name] = None
    return found
