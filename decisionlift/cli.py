"""`python -m decisionlift {list,run,cell,score,collect,verify,report,export}`.

    list [KIND] [--json]                registered datasets, models, evaluations and suites
    init-model NAME --access ROUTE     create an open_weight or api plug-in starter
    check-model NAME                   validate a decision adapter without inference
    run EVALUATION [--plan] [-- ARGS]   print the registry plan, or run the evaluation's entry
                                        point (arguments after `--` pass to it unchanged)
    run --component X [--suite S] [--evaluation E] [--submit] [--artifacts DIR]
                                        plan the missing score records (cells) of one component
                                        and print them with the active platform's submission;
                                        `--submit` hands them to the platform executor
    cell --suite S --evaluation E --component X --dataset D [--artifacts DIR]
                                        compute one cell with the evaluation's local cell runner
    score --suite S --evaluation E [--artifacts DIR]
                                        score records from out-of-fold prediction artifacts
    collect [--suite S]                 rebuild the summary tables from the score records
    verify [ROOT] [--suite S] [--component X] [--artifacts DIR] [--reexecute]
                                        schema, version and checksum checks; recompute every
                                        score from its stored predictions; non-zero on mismatch
    report [--suite S] [--site DIR]     standard figures and tables from the summaries only;
                                        `--site` writes the static results page
    report --notebooks [-- ARGS]        execute the notebooks (`decisionlift.reporting.run_notebooks`)
    export responses --dataset D --out DIR [--component X] [--limit N] [--store PATH]
                                        Parquet export of a response store (read-only)

`--include DIR` (repeatable, before the subcommand) loads external plug-ins from a directory,
like `DECISIONLIFT_PLUGINS`; installed `decisionlift.plugins` entry points load automatically.
`--root DIR` selects the score-record root (default `results/` of the checkout).

`run EVALUATION` adds no behaviour of its own: each entry point keeps its preview defaults,
authorisation checks and receipts. `run --component` submits nothing without `--submit`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from decisionlift import suites
from decisionlift.core import registry
from decisionlift.core.registry import component_kind as _component_kind
from decisionlift.core.registry import component_revisions as _revisions
from decisionlift.core.utils.paths import StudyConfigurationMissing
from decisionlift.core.utils.paths import fold_predictions_dir as _study_artifacts
from decisionlift.results.verification import checksum_problems as _checksum_problems

LIST_KINDS = ("datasets", *registry.MODEL_KINDS, "hosted", "interventions", "evaluations", "suites")
REEXECUTE_SHARE = 0.01
ACCESS_ROUTES = {"open_weight": "open weights", "api": "API"}


def _default_artifacts(evaluation: str, explicit=None) -> Path:
    """The prediction-artifact root: `--artifacts`, else the study layout's fold folder.

    Outside a study checkout (an installed framework without `config/structure.yaml`) there is
    no layout folder for an evaluation, so the caller must name the artifacts explicitly.
    """
    if explicit:
        return Path(explicit)
    from decisionlift.core.utils import paths

    if not paths.layout().entries:
        raise SystemExit(f"{evaluation}: no study layout here to locate its prediction artifacts; "
                         "pass --artifacts DIR")
    return _study_artifacts(evaluation)


def _origin(kind: str, name: str) -> dict:
    """`{"origin": ...}` for an external plug-in (entry point or include path), else empty."""
    where = registry.origin(kind, name)
    return {} if where.startswith("built in") else {"origin": where}


def listing(kind: str) -> list[dict]:
    """One row per registered plug-in of `kind` (the `list` subcommand)."""
    if kind == "suites":
        return [{"name": name} for name in suites.available()]
    if kind == "datasets":
        return [{"name": n, "task": d.meta.task_type, "selected": d.meta.selected,
                 "text_columns": len(d.meta.text_columns), "licence": d.meta.licence,
                 **_origin("datasets", n)} for n, d in registry.datasets().items()]
    if kind == "evaluations":
        return [{"name": n, "group": e.group, "version": e.version(), "title": e.title,
                 **_origin("evaluations", n)} for n, e in registry.evaluations().items()]
    rows = []
    for name, plugin in registry.discover(kind).items():
        row = {"name": name}
        if kind == "decision":
            # The access route is the model's class: open weights you host, or a provider API.
            row["route"] = ACCESS_ROUTES.get(plugin.access, plugin.access)
        for field in ("access", "training", "family", "model", "revision", "serves", "serves_revision", "source", "base",
                      "weight_license"):
            try:
                value = getattr(plugin, field, None)
            except StudyConfigurationMissing:
                # A study-pinned recipe (e.g. TAR's B3 settings): the released suite declares it.
                value = registry.release_identity("component_revisions", name) if field == "revision" else None
                if value is None:
                    row.setdefault("needs_study_configuration", []).append(field)
                    continue
            if field == "revision" and value is None:
                value = getattr(plugin, "version", None)  # older non-decision plug-ins
            if isinstance(value, (str, int)):
                row[field] = value
        rows.append({**row, **_origin(kind, name)})
    return rows


def _init_model(args) -> int:
    from decisionlift.core.scaffold import init_model

    try:
        if args.name in registry.decision_models():
            raise ValueError("This name already identifies a registered decision model")
        path = init_model(args.name, args.access, args.out)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(f"Created {path}. Fill in the identifiers and implement the adapter before running")
    print(f'decisionlift --include "{args.out}" check-model {args.name}')
    return 0


def _check_model(args) -> int:
    from decisionlift.core.interfaces import check_decision_model

    report = check_decision_model(registry.decision_model(args.name))
    print(json.dumps(report, indent=2))
    return 0


def _check_platform(args) -> int:
    from decisionlift.api import check_platform

    print(json.dumps(check_platform(args.name), sort_keys=True))
    return 0


def _weights(args) -> int:
    from decisionlift.api import verify_weights, weight_inventory

    if args.base and not args.verify:
        raise SystemExit("--base requires --verify")
    if args.verify:
        doc = verify_weights(args.name, args.verify, base=args.base, inventory=args.inventory)
    else:
        doc = weight_inventory(args.name, inventory=args.inventory)
    print(json.dumps(doc, sort_keys=True))
    return 0


def _auth(args) -> int:
    from decisionlift.core import credentials as keys
    from decisionlift.core.interfaces import CredentialSpec

    providers = registry.discover("hosted")
    if args.init:
        if args.provider or args.check_account:
            raise SystemExit("Use auth --init by itself")
        try:
            print(keys.init_file(providers))
        except keys.CredentialFormatError as exc:
            raise SystemExit(str(exc)) from None
        except FileExistsError:
            raise SystemExit("Credentials already exist. Nothing was overwritten.") from None
        return 0
    if args.provider not in providers:
        raise SystemExit("Choose a registered hosted provider or --init")
    backend = providers[args.provider]
    spec = getattr(backend, "credentials", None)
    if spec is None:
        spec = getattr(registry.decision_models("api").get(args.provider), "credentials", None)
    spec = spec or CredentialSpec(provider=args.provider)
    try:
        key = keys.resolve_api_key(spec)
    except keys.CredentialFormatError as exc:
        raise SystemExit(str(exc)) from None
    report = {"provider": args.provider, "configured": True, "network": False}
    if args.check_account:
        if not callable(getattr(backend, "check_account", None)):
            raise SystemExit("This provider offers no non-inference account check")
        try:
            report.update(backend.check_account(key), network=True)
        except Exception:
            raise SystemExit("Provider account check failed. No inference requested.") from None
    print(keys.redact(json.dumps(report), key))
    return 0


def _hosted(args) -> int:
    backend = registry.discover("hosted").get(args.provider)
    if backend is None:
        raise SystemExit(f"Unknown hosted provider {args.provider}")
    options = (["--execute"] if args.execute else []) + (["--full"] if args.full else [])
    for dataset in args.dataset or ():
        options.extend(["--dataset", dataset])
    return int(backend.campaign(options) or 0)


def _list(args) -> int:
    kinds = [args.kind] if args.kind else list(LIST_KINDS)
    found = {kind: listing(kind) for kind in kinds}
    if args.json:
        print(json.dumps(found, indent=1))
        return 0
    for kind, rows in found.items():
        print(f"{kind} ({len(rows)})")
        for row in rows:
            details = ", ".join(f"{k}={v}" for k, v in row.items() if k != "name" and v is not None)
            print(f"  {row['name']}" + (f"  [{details}]" if details else ""))
    return 0


# -- run: evaluation entry points and per-component cells ------------------------------------
def _campaign_cohort(suite, name):
    resolve = getattr(suite, "cohort_key", None)
    if callable(resolve):
        return resolve(name)
    return name or getattr(suite, "campaign_cohort", "registered")


def plan_cells(suite_name: str, component: str, root: Path, evaluation: str | None = None, *,
               cohort=None, unavailable=None) -> list[dict]:
    """Every (evaluation, dataset) cell of one component in a suite, with its record status.

    Gates have one component-level cell (`_all`); experiments one per suite dataset, plus `_all`
    when they declare a suite-wide record (`record_datasets`). An
    evaluation can declare multiple record owners for jointly measured participants.
    """
    from decisionlift.results import ScoreRecord, store

    suite = suites.load(suite_name)
    _component_kind(component)
    revisions = _revisions()
    registered_data = registry.datasets()
    if evaluation is not None and evaluation not in (*suite.gates, *suite.evaluations):
        raise ValueError(f"{evaluation} is not a gate or experiment in {suite.name}")
    panels = {}
    cells = []

    def expected_keys(panel, name, owner, dataset):
        planned = panels.get(panel) if callable(panel) else None
        return set(planned.get((name, owner, dataset), ())) if isinstance(planned, dict) else set()

    for name in (*suite.gates, *suite.evaluations):
        if evaluation is not None and name != evaluation:
            continue
        spec = registry.evaluation(name)
        if spec.group == "gates" and getattr(spec, "gate_scope", "component") == "campaign":
            continue
        selected = {n for role, names in spec.components().items() if role != "datasets" for n in names}
        if component not in selected:
            continue
        hook = getattr(spec, "record_owners", None)
        try:
            owners = hook(component) if hook else (component,)
            kinds = {owner: _component_kind(owner) for owner in owners}
            version = spec.version()
            datasets = record_datasets(spec, suite)
            panel = getattr(spec, "cohort_cells", None)
            if callable(panel):
                if panel not in panels:
                    panels[panel] = panel(_campaign_cohort(suite, cohort))
                datasets = [d for d in datasets if any((name, owner, d) in panels[panel] for owner in owners)]
        except StudyConfigurationMissing as exc:
            if unavailable is None:
                raise
            unavailable[name] = str(exc)
            continue
        for dataset in datasets:
            paths = [Path(root) / suite_name / name / owner / f"{dataset}.json" for owner in owners]
            states = {}
            for owner, path in zip(owners, paths, strict=True):
                try:
                    record = ScoreRecord.read(path)
                except FileNotFoundError:
                    states[path] = "missing"
                    continue
                if (record.suite, record.evaluation, record.component.name, record.dataset.name) != (
                    suite.name, name, owner, dataset
                ):
                    raise ValueError(f"Score record belongs to a different cell: {path}")
                if (record.evaluation_version != version or record.component.kind != kinds[owner]
                        or record.component.revision != revisions[owner] or
                        (dataset != store.ALL_DATASETS and record.dataset.revision != registered_data[dataset].meta.revision)):
                    states[path] = "stale"
                elif not record.configurations or any(c.status == "error" for c in record.configurations):
                    states[path] = "incomplete"
                elif not expected_keys(panel, name, owner, dataset) <= {c.key for c in record.configurations}:
                    # Some planned configurations have no score yet: rescoring adds them.
                    states[path] = "partial"
                else:
                    states[path] = "recorded"
            state = next(s for s in ("stale", "incomplete", "missing", "partial", "recorded") if s in states.values())
            conflicts = [str(p) for p, status in states.items() if status in {"stale", "incomplete"}]
            cells.append({"evaluation": name, "component": component, "dataset": dataset,
                          "record": str(paths[0]), "records": [str(p) for p in paths], "conflicts": conflicts,
                          "present": state == "recorded", "state": state,
                          "local_runner": any(callable(getattr(spec, attr, None)) for attr in ("cell", "score_export", "test_folds"))})
    return cells


def cell_command(cell: dict, suite_name: str, root: Path, includes, artifacts=None) -> list[str]:
    command = [sys.executable, "-m", "decisionlift"]
    for directory in includes:
        command += ["--include", str(Path(directory).resolve())]
    command = [*command, "--root", str(root.resolve()), "cell", "--suite", suite_name, "--evaluation",
               cell["evaluation"], "--component", cell["component"], "--dataset", cell["dataset"]]
    return [*command, "--artifacts", str(Path(artifacts).resolve())] if artifacts else command


def submission(command: list[str], cell: dict, suite_name: str):
    """What the active platform would run: the command locally, an sbatch call on a cluster."""
    from decisionlift.core import platform

    executor = platform.executor("batch")
    from decisionlift.core.interfaces import BatchCellExecutor

    if isinstance(executor, BatchCellExecutor):
        name = f"decisionlift-{cell['evaluation']}-{cell['component']}-{cell['dataset']}"[:64]
        argv, resources = executor.cell_job(command, name)
        return executor, argv, resources
    return executor, command, None


def _run_cells(args) -> int:
    root = Path(args.root)
    suite_name = args.suite or suites.DEFAULT
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--cohort")
    cohort = options.parse_args(args.rest).cohort
    unavailable = {}
    cells = plan_cells(suite_name, args.component, root, args.evaluation, cohort=cohort, unavailable=unavailable)
    missing = [c for c in cells if not c["present"]]
    planned = []
    for cell in missing:
        command = cell_command(cell, suite_name, root, args.include, getattr(args, "artifacts", None))
        executor, argv, resources = submission(command, cell, suite_name)
        shown = executor.command(argv, resources=resources) if resources is not None else argv
        planned.append({**cell, "platform": executor.name, "submission": shown})
    print(json.dumps({"suite": suite_name, "component": args.component, "cells": len(cells),
                      "present": len(cells) - len(missing), "missing": planned,
                      **({"plan_status": "requires_study", "unavailable": unavailable} if unavailable else {})}, indent=1))
    if not args.submit:
        return 0
    if unavailable:
        raise SystemExit("Some evaluations require a study checkout. No cells were submitted.")
    conflicting = [p for cell in planned for p in cell["conflicts"]]
    if conflicting:
        raise SystemExit("Existing cells need review before replacement: " + ", ".join(conflicting))
    suite = suites.load(suite_name)
    exports = {}
    pending = []
    for cell in planned:
        name, dataset = cell["evaluation"], cell["dataset"]
        if not cell["local_runner"]:
            pending.append((name, dataset, "requires the evaluation's native entry point"))
            continue
        evaluation = registry.evaluation(name)
        if cell["platform"] == "local" and not callable(getattr(evaluation, "cell", None)):
            hook = getattr(evaluation, "record_owners", None)
            owners = hook(args.component) if hook else (args.component,)
            export = getattr(evaluation, "score_export", None)
            if callable(export):
                if name not in exports:
                    exports[name] = export(suite)
                records = [r for r in exports[name] if r.component.name in owners and r.dataset.name == dataset]
            else:
                records = _score_cells(evaluation, suite, owners, dataset, getattr(args, "artifacts", None))
            if not records:
                pending.append((name, dataset, "awaiting completed source measurements"))
                continue
            _write_scores(records, evaluation, suite, owners, dataset, root)
            continue
        command = cell_command(cell, suite_name, root, args.include, getattr(args, "artifacts", None))
        executor, argv, resources = submission(command, cell, suite_name)
        receipt = executor.submit(argv, resources=resources)
        print(f"submitted {name}/{args.component}/{dataset}: {receipt}")
    for name, dataset, reason in pending:
        print(f"pending {name}/{args.component}/{dataset}: {reason}")
    return 2 if pending else 0


def _run(args) -> int:
    if args.component:
        return _run_cells(args)
    if not args.evaluation:
        raise SystemExit("run needs an EVALUATION, or --component to plan one component's cells")
    evaluation = registry.evaluation(args.evaluation)
    entries = getattr(evaluation, "entry_points", ())
    entry = getattr(args, "entry", None)
    matches = [module for module in entries if module == entry or module.rsplit(".", 1)[-1] == entry] if entry else entries[:1]
    if entry and len(matches) != 1:
        raise SystemExit(f"Select an entry from {list(entries)}")
    suite = suites.load(args.suite) if args.suite else None
    if suite and args.evaluation not in (*suite.evaluations, *suite.gates):
        raise SystemExit(f"{args.evaluation} is outside suite {suite.name}")
    benchmark = bool(matches) and callable(getattr(evaluation, "cohort_cells", None))
    extra = list(args.rest)
    options = {}
    if benchmark:
        scope = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        scope.add_argument("--cohort")
        selection, extra = scope.parse_known_args(extra)
        cohort = _campaign_cohort(suite, selection.cohort)
        options["cohort"] = cohort
        extra.extend(("--cohort", cohort))
    if args.plan or not entries:
        plan = dict(evaluation.plan(**options))
        if suite:
            datasets = set(suite.datasets)
            if "datasets" in plan:
                plan["datasets"] = [name for name in plan["datasets"] if name in datasets]
            if benchmark and "arms" in plan:
                plan["arms"] = [a for a in plan["arms"] if a["dataset_id"] in datasets]
            plan["suite"] = suite.name
        print(json.dumps({**plan, "entry_points": list(entries)}, indent=1, default=str))
        return 0
    if suite and getattr(evaluation, "accepts_suite_argument", False):
        extra.extend(("--suite", suite.name))
    elif suite and suite.name != suites.DEFAULT:
        raise SystemExit("Use --component for a suite-scoped execution of this entry point")
    command = [sys.executable, "-m", matches[0], *getattr(evaluation, "entry_args", ()), *extra]
    options = {}
    if roots := registry.include_paths():
        options["env"] = {**os.environ, registry.INCLUDE_ENV: os.pathsep.join(map(str, roots))}
    return subprocess.run(command, check=False, **options).returncode


def _cell(args) -> int:
    from decisionlift.results import store

    evaluation = registry.evaluation(args.evaluation)
    suite = suites.load(args.suite)
    if args.evaluation not in (*suite.evaluations, *suite.gates):
        raise SystemExit("The evaluation is outside the requested suite")
    roles = evaluation.components()
    if not any(args.component in members for role, members in roles.items() if role != "datasets"):
        raise ValueError("The component is outside the evaluation selection")
    if evaluation.group == "gates":
        if getattr(evaluation, "gate_scope", "component") == "campaign":
            raise ValueError(f"{args.evaluation} is a campaign gate with no per-component score cell; "
                             "run its entry points instead")
        if args.dataset != store.ALL_DATASETS:
            raise ValueError(f"A component gate scores all datasets at once: use --dataset {store.ALL_DATASETS}")
    elif args.dataset not in record_datasets(evaluation, suite):
        raise ValueError("Requested dataset is outside the suite")
    owners = getattr(evaluation, "record_owners", None)
    names = owners(args.component) if owners else (args.component,)
    if callable(getattr(evaluation, "cell", None)):
        revision = registry.component_revision(registry.component(args.component), required=True)
        import inspect

        kwargs = dict(component=args.component, dataset=args.dataset, suite=args.suite)
        signature = inspect.signature(evaluation.cell)
        if "root" in signature.parameters or any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values()):
            kwargs["root"] = Path(args.root)
        record = evaluation.cell(**kwargs)
    else:
        records = _score_cells(evaluation, suite, names, args.dataset, getattr(args, "artifacts", None))
        if not records:
            raise SystemExit(f"No completed source measurements for {args.evaluation}/{args.component}/{args.dataset}")
        _write_scores(records, evaluation, suite, names, args.dataset, Path(args.root), supersede=getattr(args, "supersede", False))
        return 0
    if (record.suite, record.evaluation, record.component.name, record.dataset.name) != (
        args.suite, args.evaluation, args.component, args.dataset
    ) or record.evaluation_version != evaluation.version():
        raise ValueError("The plug-in returned a result for a different planned cell or evaluation version")
    if record.component.kind != _component_kind(args.component) or record.component.revision != revision:
        raise ValueError("The plug-in returned the wrong component kind or revision")
    if (args.dataset != store.ALL_DATASETS
            and record.dataset.revision != registry.dataset(args.dataset).meta.revision):
        raise ValueError("The plug-in returned the wrong dataset revision")
    if any(c.status == "ok" for c in record.configurations):
        from decisionlift.results.artifacts import evidence_dir

        problems, checked = _checksum_problems(record, {}, required=True, evidence=evidence_dir(suite.name, Path(args.root)),
                                               bundle=store.suite_root(suite.name, Path(args.root)))
        if problems or not checked:
            raise ValueError(f"Measured plug-in results need verifiable evidence: {problems}")
    path, status = store.write_record(record, Path(args.root), supersede=getattr(args, "supersede", False))
    print(f"{status} {path}")
    return 0


# -- score, collect, verify ------------------------------------------------------------------
def record_datasets(evaluation, suite) -> tuple[str, ...]:
    """The record scopes an evaluation writes: `_all` for a gate; else the suite datasets, plus
    `_all` when the evaluation declares a suite-wide record (`EvaluationSpec.suite_record`)."""
    from decisionlift.results import store

    if evaluation.group == "gates":
        return (store.ALL_DATASETS,)
    return (*suite.datasets, *((store.ALL_DATASETS,) if getattr(evaluation, "suite_record", False) else ()))


def _write_scores(records, evaluation, suite, owners, dataset, root, *, supersede=False):
    from decisionlift.results import store

    for item in records:
        if ((item.suite, item.evaluation, item.evaluation_version, item.dataset.name) !=
                (suite.name, evaluation.name, evaluation.version(), dataset)
                or item.component.name not in owners):
            raise ValueError("The scorer returned an unrelated cell")
        path, status = store.write_record(item, root, supersede=supersede)
        print(f"{status} {path}")


def _score_cells(evaluation, suite, owners, dataset, artifacts=None):
    """Materialize scores from the scientific exports or completed held-out prediction folds."""
    from decisionlift.core.provenance import git_state
    from decisionlift.results import scoring, store

    if dataset not in record_datasets(evaluation, suite):
        return []
    export = getattr(evaluation, "score_export", None)
    if callable(export):
        return [r for r in export(suite) if r.component.name in owners and r.dataset.name == dataset]
    if not callable(getattr(evaluation, "test_folds", None)):
        return []
    commit, dirty = git_state()
    if not commit:
        raise ValueError("Native scoring needs a source checkout with a known commit")
    return scoring.score_artifacts(
        _default_artifacts(evaluation.name, artifacts), suite=suite.name, evaluation=evaluation.name,
        evaluation_version=evaluation.version(), revisions=_revisions(),
        dataset_revisions={dataset: registry.dataset(dataset).meta.revision},
        selection={(owner, dataset) for owner in owners}, test_folds=evaluation.test_folds,
        commit=commit, dirty=dirty, created=store.now_utc())


def _score(args) -> int:
    from decisionlift.core.provenance import git_state

    checkout, dirty = git_state()
    from decisionlift.results import scoring, store

    suite = suites.load(args.suite)
    if args.evaluation not in (*suite.gates, *suite.evaluations):
        raise SystemExit(f"{args.evaluation} is not a gate or evaluation of {suite.name}")
    evaluation = registry.evaluation(args.evaluation)
    export = getattr(evaluation, "score_export", None)
    if export is not None:
        if args.artifacts:
            raise SystemExit("--artifacts selects prediction folds; this evaluation reads its qualified export")
        records = export(suite)
        source = "verified scientific export"
    else:
        root = _default_artifacts(args.evaluation, args.artifacts)
        if not checkout:
            raise ValueError("Native scoring needs a source checkout with a known commit")
        records = scoring.score_artifacts(
            root, suite=suite.name, evaluation=args.evaluation,
            evaluation_version=evaluation.version(), revisions=_revisions(),
            dataset_revisions={n: registry.dataset(n).meta.revision for n in suite.datasets},
            datasets=suite.datasets,
            commit=checkout, dirty=dirty, created=store.now_utc(),
            test_folds=getattr(evaluation, "test_folds", None))
        source = f"prediction artifacts under {root}"
    if not records:
        raise SystemExit(f"No complete records could be scored from {source}")
    for record in records:
        if ((record.suite, record.evaluation, record.evaluation_version) !=
                (suite.name, evaluation.name, evaluation.version())
                or record.dataset.name not in record_datasets(evaluation, suite)):
            raise ValueError("The scorer returned a record outside the requested suite or evaluation")
    for record in records:
        path, status = store.write_record(record, Path(args.root), supersede=getattr(args, "supersede", False))
        print(f"{status} {path}")
    print(f"{len(records)} score records from {source}")
    return 0


def _collect(args) -> int:
    from decisionlift.results import summaries

    suite = suites.load(args.suite)
    folder = summaries.collect(suite, Path(args.root))
    built = summaries.load(suite.name, Path(args.root))
    for name in summaries.TABLES:
        print(f"{name}: {len(built[name])} rows")
    print(f"summaries of {built['_sources']['records']} score records -> {folder}")
    return 0


def _migrate(args) -> int:
    from decisionlift.results import migrate

    migrate.migrate(suites.load(args.suite), Path(args.root), check=args.check, evidence_files=not args.no_evidence)
    return 0


def _asset_options(parser):
    parser.add_argument("--table", action="append", metavar="DATASET",
                        help="select one approved prepared table (repeatable)")
    parser.add_argument("--feature", action="append", nargs=3, metavar=("MODEL", "DATASET", "VIEW"),
                        help="select one approved joint or per_column block (repeatable)")


def _asset_selection(args):
    from decisionlift.results.distribution import Selection

    tables, features = getattr(args, "table", None), getattr(args, "feature", None)
    if tables or features:
        return Selection(tuple(tables or ()), tuple(tuple(key) for key in features or ()))
    return None


def _rights(args):
    from decisionlift.results import distribution, store

    suite = suites.load(args.suite)
    index = json.loads(store.response_index_path(suite.name, Path(args.root)).read_bytes())
    sources = json.loads((store.summaries_dir(suite.name, Path(args.root)) / "sources.json").read_bytes())
    selection = _asset_selection(args)
    rows = selection.reviews(suite, index, sources) if selection else distribution.review(suite, index, sources)
    print(json.dumps(list(rows), indent=2))
    return 0


def _publish_hub(args) -> int:
    import tempfile
    from argparse import Namespace

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub to publish a release") from exc

    selection = _asset_selection(args)
    if selection and (not args.public or not args.snapshot or args.private_assets):
        raise SystemExit("Selected resources require --public and a reviewed --snapshot")
    if args.private_assets and (args.public or not args.snapshot):
        raise SystemExit("--private-assets requires a private --snapshot upload")
    from decisionlift.reporting.site import build
    from decisionlift.results.publishing import publish

    suite = suites.load(args.suite)
    with tempfile.TemporaryDirectory(prefix="decisionlift-release-") as directory:
        folder = None
        if args.snapshot:
            stage = Path(directory) / "checked"
            _stage_hub(Namespace(root=args.root, suite=suite.name, out=stage, compact=True, dataset_id=None,
                                 responses=False, private_preview=False, private_assets=args.private_assets,
                                 table=getattr(args, "table", None), feature=getattr(args, "feature", None)))
            folder = stage / "dataset"
        _, deployed = publish(suite, api=HfApi(), build_site=build, dataset_parent=args.dataset_parent,
                              space_parent=args.space_parent, public=args.public, public_space=args.public_space,
                              folder=folder, expected=args.snapshot, private_assets=args.private_assets, selection=selection)
    print(f"Verified Space revision {deployed}")
    return 0


def _stage_inputs(args) -> int:
    from decisionlift.results.resources import stage_inputs

    processed = stage_inputs(suites.load(args.suite), Path(args.out), args.dataset)
    print(f"Verified {processed} processed dataset folders at {args.out}. No upload performed.")
    return 0


def _stage_hub(args) -> int:
    """Prepare separate, local Dataset and Static Space folders. Never upload."""
    import re

    from decisionlift.core.utils.files import atomic_replace, staging_directory
    from decisionlift.reporting import site
    from decisionlift.results import distribution, fetch, store, summaries

    suite = suites.load(args.suite)
    root = Path(args.root)
    out = Path(args.out).absolute()
    if out.exists() or out.is_symlink():
        raise SystemExit("Choose a new directory so separate releases cannot mix")
    selection = _asset_selection(args)
    if selection and (not args.compact or args.private_assets or args.responses or args.private_preview):
        raise SystemExit("Use --table and --feature with --compact, separately from private or full exports")
    if args.private_assets and (not args.compact or args.dataset_id or args.responses or args.private_preview):
        raise SystemExit("Use --private-assets with --compact and the configured private destination")
    if args.compact and args.responses:
        raise SystemExit("--compact is limited to results. Use the directory layout for reviewed features.")
    if args.private_preview and not args.responses:
        raise SystemExit("--private-preview is for local feature verification with --responses")
    if selection or (args.responses and not args.private_preview):
        index = json.loads(store.response_index_path(suite.name, root).read_bytes())
        sources = json.loads((store.summaries_dir(suite.name, root) / "sources.json").read_bytes())
        if selection:
            try:
                selection.require_approved(suite, index, sources)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        else:
            pending = [r for r in distribution.review(suite, index, sources) if not r["approved"]]
            if pending:
                raise SystemExit(f"Feature redistribution pending for {len(pending)} datasets. Run decisionlift rights. "
                                 "Omit --responses for compact results or use --private-preview for local testing only.")
    hub = dict(suite.hub or {})
    if args.dataset_id:
        if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*/[a-zA-Z0-9][\w.-]*", args.dataset_id):
            raise SystemExit("Specify a repository ID as owner/name")
        hub["dataset"] = args.dataset_id
    out.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(out.parent) as temp:
        release = Path(temp) / "release"
        workspace = Path(temp) / "expanded" if args.compact else release / "dataset"
        # A compact release streams the verified records directly into Parquet.
        source = store.suite_root(suite.name, root) if args.compact else None
        bundle = fetch.stage(suite.name, root, workspace, responses=args.responses, stream_scores=args.compact)
        problems = fetch.bundle_problems(bundle, artifacts=False, responses=args.responses, suite=suite,
                                         score_source=source)
        if problems:
            raise SystemExit("Release verification failed\n" + "\n".join(problems[:20]))
        snapshot = distribution.release_snapshot(suite, bundle, responses=args.responses)
        tables = summaries.load(suite.name, workspace)
        if args.compact:
            from decisionlift.results import hub_catalogue

            sources = tables["_sources"]
            rows = hub_catalogue.datasets(suite, sources, private_assets=args.private_assets, selection=selection)
            hub["source_reviews"] = hub_catalogue.source_reviews([{k: hub_catalogue._cell(v) for k, v in row.items()}
                                                                 for row in rows], sources)
        site.build(tables, release / "space", hub=hub)
        if args.compact:
            from decisionlift.results import compact

            front = compact.pack(bundle, release / "dataset", score_source=source)
            if args.private_assets or selection:
                from decisionlift.results import resources

                snapshot = resources.pack(suite, store.artifacts_dir(suite.name, root) / "responses",
                                          release / "dataset", snapshot, selection=selection)
                front = resources.card(suite, front, selection=selection)
        else:
            front = "# PRIVATE PREVIEW · Do not distribute\n\n" if args.private_preview else ""
            layout = (f"- `{suite.name}/summaries/` contains CSV and Parquet tables, sources and checksums.\n"
                      f"- `{suite.name}/records/` contains one JSON file per evaluation, component and dataset.\n")
        (release / "dataset" / "release.json").write_text(
            json.dumps(snapshot, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
        space = hub.get("space")
        link = ""
        if (space and not args.dataset_id and re.fullmatch(r"[a-zA-Z0-9][\w.-]*/[a-zA-Z0-9][\w.-]*", space)):
            link = f"[Explore the results](https://huggingface.co/spaces/{space}) · "
        from decisionlift.results import hub_card

        if args.compact:
            from decisionlift.results import hub_layout

            card_text = hub_card.guide(suite, release / "dataset", snapshot, repo=hub.get("dataset"),
                                       space_link=link, private_assets=args.private_assets, selection=selection)
            hub_catalogue.write(suite, release / "dataset", private_assets=args.private_assets, selection=selection)
            hub_layout.arrange(release / "dataset")
        else:
            links = " · ".join(filter(None, [link.removesuffix(" · "), hub_card.protocol_link(suite)]))
            card_text = (
                f"# DecisionLift · {suite.name}\n\nProtocol {suite.version} · {snapshot['records']} records · "
                f"snapshot `{snapshot['snapshot_sha256']}`\n\n{links}\n\n"
                f"{layout}- `release.json` binds the results and any feature index to this snapshot.\n\n"
                + ("This release includes indexed feature blocks and request identifiers.\n" if args.responses else
                   "The index describes feature blocks held separately.\n")
                + "The DecisionLift package uses the MIT licence. Each dataset and model retains its source terms.\n"
            )
        (release / "dataset" / "README.md").write_text(front + card_text, encoding="utf-8", newline="\n")
        if args.compact:
            from decisionlift.results.publishing import stage_review

            review = stage_review(release / "dataset", snapshot["snapshot_sha256"], args.private_assets, suite,
                                  selection=selection)
            (release / "review.json").write_text(json.dumps({
                "snapshot_sha256": snapshot["snapshot_sha256"], "publication_sha256": review
            }, indent=2) + "\n", encoding="utf-8", newline="\n")
        if args.responses and not args.private_preview:
            checked = distribution.review(suite, json.loads((bundle / "response-index.json").read_bytes()),
                                          json.loads((bundle / "summaries" / "sources.json").read_bytes()))
            if not all(row["approved"] for row in checked):
                raise ValueError("The reviewed release changed during staging")
            with (release / "dataset" / "README.md").open("a", encoding="utf-8", newline="\n") as card:
                for dataset, entry in distribution.register(suite).items():
                    if dataset in suite.datasets:
                        approved = entry["approval"]
                        card.write(f"\n- {dataset} · {approved['terms']} · {approved['attribution']}\n")
        try:
            atomic_replace(release, out)
        except PermissionError:
            # Keep the recovery directory that atomic_replace identifies in its error.
            if release.is_dir():
                recovery = out.with_name(Path(temp).name + ".recovery")
                release.rename(recovery)
                raise PermissionError(f"Destination is busy. Verified recovery directory at {recovery}") from None
            raise
    print(f"Verified local release at {out}. Open {out / 'space' / 'index.html'}. No upload performed.")
    return 0


def _fetch(args) -> int:
    from decisionlift.results import fetch

    suite = suites.load(args.suite)
    if args.summaries_only:
        count = fetch.fetch_summaries(suite, Path(args.root), revision=args.revision, repo=args.repo, force=args.force)
    elif args.prepared:
        from decisionlift.results.resources import fetch_prepared

        if args.force:
            raise SystemExit("Install a different prepared dataset in a separate --root")
        count = fetch_prepared(suite, Path(args.root), args.prepared, revision=args.revision, repo=args.repo)
    elif args.features:
        if args.force:
            raise SystemExit("Install a different feature release in a separate --root")
        component, dataset, representation = args.features
        count = fetch.fetch_features(suite, Path(args.root), component=component, dataset=dataset,
                                     representation=representation, revision=args.revision, repo=args.repo)
    else:
        count = fetch.fetch(suite, Path(args.root), artifacts=args.artifacts, revision=args.revision, repo=args.repo,
                            force=args.force)
    print(f"{count} verified files of {suite.name} present under {Path(args.root) / suite.name} (including unchanged files)")
    return 0


def verify_records(root: Path, suite_name: str | None, component: str | None, artifacts_root: Path | None,
                   labels=None, *, records_only: bool = False) -> tuple[int, int, list[str]]:
    from decisionlift.results import verification

    suite = suites.load(suite_name) if suite_name else None
    return verification.verify_records(root, suite, component, artifacts_root, labels, records_only=records_only)


def reexecution_plan(root: Path, suite_name: str, component: str | None, artifacts_root: Path | None,
                     seed: int | None = None, share: float = REEXECUTE_SHARE) -> dict:
    """The deterministic spot re-execution sample: one dataset x fold x predictor, ~1% of rows."""
    import numpy as np

    from decisionlift.results import artifacts, store

    if seed is None:
        from secrets import randbits

        seed = randbits(63)
    if not 0 < share <= 1:
        raise ValueError("The sampled row share must be in (0, 1]")
    candidates = []
    for _, record in store.iter_records(suite_name, root, component=component):
        for c in record.configurations:
            for fold in c.per_fold:
                if isinstance(fold, dict) and "artifact" in fold:
                    checksum = fold.get("sha256")
                    if not checksum or checksum != record.provenance.artifact_checksums.get(fold["artifact"]):
                        raise ValueError("The fold checksum disagrees with the record provenance")
                    candidates.append((record.evaluation, record.component.name, record.dataset.name, c.arm,
                                       c.feature_set, c.predictor, fold["fold"], fold["artifact"], checksum))
    if not candidates:
        return {"seed": seed, "status": "no_prediction_artifacts", "sample": None}
    candidates.sort(key=lambda c: tuple(map(str, c)))
    rng = np.random.default_rng(seed)
    evaluation, component_name, dataset, arm, variant, predictor, fold, relative, checksum = \
        candidates[int(rng.integers(len(candidates)))]
    installed = store.installed_predictions(suite_name, root, evaluation)
    root_ = _default_artifacts(evaluation, artifacts_root or installed)
    path = artifacts.relative_member(Path(root_), relative)
    try:
        actual = artifacts.prediction_checksum(path)
    except FileNotFoundError:
        row_ids = []
    else:
        if not checksum or actual != checksum:
            raise ValueError("The sampled prediction artifact differs from its score record")
        row_ids = sorted(artifacts.read_predictions(path)[0].row_id)
    size = max(1, math.ceil(share * len(row_ids))) if row_ids else 0
    picked = sorted(rng.choice(row_ids, size=size, replace=False).tolist()) if size else []
    return {"seed": seed, "share": share, "evaluation": evaluation, "component": component_name,
            "dataset": dataset, "arm": arm, "variant": variant, "predictor": predictor, "fold": fold,
            "artifact": str(path), "rows_in_fold": len(row_ids), "request_ids": picked}


def _verify(args) -> int:
    root = Path(args.path or args.root)
    if getattr(args, "responses", None):
        from decisionlift.results import store
        from decisionlift.results.response_release import verify_response_release

        if not args.suite:
            raise SystemExit("Response verification requires --suite (its index is results/<suite>/response-index.json)")
        folder = Path(args.responses)
        index = store.response_index_path(args.suite, root)
        count = verify_response_release(index, folder)
        print(f"{count} response blocks verified against {index}")
        return 0
    if args.reexecute or args.plan_reexecution:
        if not args.suite:
            raise SystemExit("Spot re-execution requires --suite")
        plan = reexecution_plan(root, args.suite, args.component,
                                Path(args.artifacts) if args.artifacts else None, seed=args.seed)
        if args.plan_reexecution:
            print(json.dumps(plan, indent=1))
            return 0
        if plan.get("evaluation") is None or not plan.get("request_ids"):
            print(json.dumps({"status": "unavailable", "reason": "No held-out prediction sample", "plan": plan}))
            return 2
        hook = getattr(registry.evaluation(plan["evaluation"]), "reexecute", None)
        if not callable(hook):
            print(json.dumps({"status": "unavailable", "reason": "This evaluation has no model re-execution hook", "plan": plan}))
            return 2
        from decisionlift.results import artifacts

        expected, _ = artifacts.read_predictions(Path(plan["artifact"]))
        expected = expected.set_index("row_id").loc[plan["request_ids"]]
        from decisionlift.core.interfaces import ReexecutionUnavailable

        try:
            fresh = hook(plan=plan)
        except ReexecutionUnavailable as exc:
            print(json.dumps({"status": "unavailable", "reason": str(exc), "plan": plan}))
            return 2
        if not hasattr(fresh, "columns") or "row_id" not in fresh.columns or not fresh.columns.is_unique:
            print(json.dumps({"status": "failed", "reason": "Missing or ambiguous prediction columns", "plan": plan}))
            return 1
        actual = fresh.set_index("row_id")
        if not actual.index.is_unique or set(actual.index) != set(expected.index) or list(actual) != list(expected):
            print(json.dumps({"status": "failed", "reason": "Different rows or prediction columns", "plan": plan}))
            return 1
        import numpy as np

        match = np.allclose(actual.loc[expected.index], expected, atol=1e-8, rtol=0, equal_nan=False)
        print(json.dumps({"status": "passed" if match else "failed", "rows": len(expected), "plan": plan}))
        return 0 if match else 1
    records_only = getattr(args, "records_only", False)
    if records_only and not args.suite:
        raise SystemExit("Record-only verification requires a named --suite")
    count, failures, messages = verify_records(root, args.suite, args.component,
                                              Path(args.artifacts) if args.artifacts else None, records_only=records_only)
    print("\n".join(messages))
    if args.suite and not count:
        print("No matching records to verify.")
        return 1
    return int(bool(failures))


# -- report and export -----------------------------------------------------------------------
def _report(args) -> int:
    revision = getattr(args, "dataset_revision", None)
    if getattr(args, "public_space", False):
        from decisionlift.results.publishing import public_links

        if not args.site:
            raise SystemExit("--public-space requires --site")
    if revision is not None:
        import re
        import tempfile

        if not args.site or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise SystemExit("--dataset-revision needs --site and a full lowercase Dataset commit SHA")
        from decisionlift.reporting.site import build
        from decisionlift.results import fetch, summaries

        suite = suites.load(args.suite)
        # Bind the actual verified files to the link. A local --root may have newer results.
        with tempfile.TemporaryDirectory(prefix="decisionlift-site-") as directory:
            root = Path(directory)
            hub = fetch.report_source(suite, root, revision)
            if getattr(args, "public_space", False):
                hub = public_links(suite, verified=hub)
            print(build(summaries.load(suite.name, root), Path(args.site), hub=hub))
        return 0
    if args.notebooks:
        from decisionlift.reporting import run_notebooks

        return run_notebooks.main(args.rest)
    suite = suites.load(args.suite)
    if args.site:
        from decisionlift.reporting.site import build
        from decisionlift.results.summaries import load

        hub = public_links(suite) if getattr(args, "public_space", False) else suite.hub
        print(build(load(suite.name, Path(args.root)), Path(args.site), hub=hub))
        return 0
    from decisionlift.reporting import benchmark

    print(benchmark.report(suite, Path(args.root)))
    return 0


def _restore_evidence(args) -> int:
    from decisionlift.results import artifacts

    count = artifacts.restore_evidence(args.suite, Path(args.root), args.sources)
    print(f"Restored {count} missing evidence files for {args.suite}")
    return 0


def _export(args) -> int:
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    if args.what != "responses":
        raise SystemExit("Only `export responses` exists")
    out = Path(args.out).resolve()
    protected = set(paths.data_search_paths())
    for tier in (paths.staging_override(), paths.durable_project_override()):
        if tier is not None:
            protected.add(paths._under(tier, "data"))
    if any(out.is_relative_to(p.resolve()) for p in protected):
        raise SystemExit("Exports are additional files; never write them into the protected data/ tree")
    if args.suite:
        if args.store or args.limit is not None:
            raise SystemExit("A suite response release requires every selected dataset and its complete response blocks")
        from decisionlift.results.response_release import export_suite
        index = export_suite(suites.load(args.suite), Path(args.root), out, paths.jev_cache_path("decision_features"),
                             components=args.component or None, pack_new=True)
        print(f"Verified and exported {len(index['artifacts'])} response blocks to {out}")
        return 0
    stores = [Path(args.store)] if args.store else [
        p for p in (paths.jev_cache_path("decision_features") / f"{args.dataset}.sqlite3",
                    paths.dataset_cache_path(args.dataset)) if p.is_file()]
    if not stores:
        raise SystemExit(f"No response store found for {args.dataset}")
    total = []
    for path in stores:
        found = artifacts.export_responses(path, out, components=args.component or None,
                                           limit=None if args.limit is None else args.limit - len(total))
        total += found
        if args.limit is not None and len(total) >= args.limit:
            break
    for row in total:
        print(f"exported {row['component']}/{row['dataset']}/{row['representation']} -> {row['folder']}")
    print(f"{len(total)} response artifacts exported from {len(stores)} store(s) (read-only)")
    return 0


def parser() -> argparse.ArgumentParser:
    from decisionlift.results import store

    root = argparse.ArgumentParser(prog="decisionlift", description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("--include", action="append", default=[], metavar="DIR",
                      help="directory of external plug-in modules (repeatable)")
    root.add_argument("--root", default=str(store.default_root()), help="score-record root (default results/)")
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("list", help="registered components, evaluations and suites")
    p.add_argument("kind", nargs="?", choices=LIST_KINDS)
    p.add_argument("--json", action="store_true")
    p.set_defaults(handler=_list)
    p = commands.add_parser("init-model", help="create a decision model starter without contacting a provider")
    p.add_argument("name")
    p.add_argument("--access", choices=("open_weight", "api"), required=True)
    p.add_argument("--out", type=Path, default=Path("my_plugins"), metavar="DIR")
    p.set_defaults(handler=_init_model)
    p = commands.add_parser("check-model", help="check the decision adapter offline without inference")
    p.add_argument("name")
    p.set_defaults(handler=_check_model)
    p = commands.add_parser("check-platform", help="check the platform interface without submitting work")
    p.add_argument("name", nargs="?", help="adapter name, entry point or module (default: current adapter)")
    p.set_defaults(handler=_check_platform)
    p = commands.add_parser("weights", help="inspect immutable pins or verify local weights offline")
    p.add_argument("name")
    p.add_argument("--verify", type=Path, metavar="DIR", help="hash this complete model directory")
    p.add_argument("--base", type=Path, metavar="DIR", help="separate base checkpoint for adapters")
    p.add_argument("--inventory", type=Path, help="trusted JSON inventory instead of the release index")
    p.set_defaults(handler=_weights)
    p = commands.add_parser("auth", help="initialize user credentials or check a hosted key offline")
    p.add_argument("provider", nargs="?")
    p.add_argument("--init", action="store_true")
    p.add_argument("--check-account", action="store_true", help="explicitly request a non-inference account check")
    p.set_defaults(handler=_auth)
    p = commands.add_parser("hosted", help="inspect a hosted provider or execute its guarded campaign")
    p.add_argument("provider")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--dataset", action="append")
    p.set_defaults(handler=_hosted)
    p = commands.add_parser("run", help="plan or run one evaluation, or plan one component's cells")
    p.add_argument("evaluation", nargs="?")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="print the registry plan; run nothing")
    p.add_argument("--suite", default=None)
    p.add_argument("--component", default=None, help="plan the missing cells of this component")
    p.add_argument("--entry", help="choose the runner by module or short name")
    p.add_argument("--evaluation", dest="evaluation_filter", default=None, help=argparse.SUPPRESS)
    mode.add_argument("--submit", action="store_true", help="hand the planned cells to the platform executor")
    p.add_argument("--artifacts", default=None,
                   help="prediction artifact root for --component cells (default: the study layout)")
    p.set_defaults(handler=_run)
    p = commands.add_parser("cell", help="compute one cell with the evaluation's local runner")
    for flag in ("--suite", "--evaluation", "--component", "--dataset"):
        p.add_argument(flag, required=True)
    p.add_argument("--supersede", action="store_true",
                   help="replace a stored record that cannot merge (e.g. a rerun at a new commit)")
    p.add_argument("--artifacts", default=None, help="prediction artifact root (default: the study layout)")
    p.set_defaults(handler=_cell)
    p = commands.add_parser("score", help="score records from out-of-fold prediction artifacts")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--evaluation", required=True)
    p.add_argument("--artifacts", default=None)
    p.add_argument("--supersede", action="store_true", help="move records of an older version under superseded/")
    p.set_defaults(handler=_score)
    p = commands.add_parser("collect", help="rebuild summary tables from score records")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.set_defaults(handler=_collect)
    p = commands.add_parser("migrate", help="rewrite a suite's records into the native format (idempotent)")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--check", action="store_true", help="compare and validate only; write nothing")
    p.add_argument("--no-evidence", action="store_true", help="do not install evidence files in the bundle")
    p.set_defaults(handler=_migrate)
    p = commands.add_parser("rights", help="show dataset-level review status for public feature sharing")
    p.add_argument("--suite", default=suites.DEFAULT)
    _asset_options(p)
    p.set_defaults(handler=_rights)
    p = commands.add_parser("stage-inputs", help="prepare independently distributable MulTaBench-style folders locally")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--out", required=True, help="new directory for the prepared datasets")
    p.add_argument("--dataset", action="append", help="one dataset ID per flag, default all suite inputs")
    p.set_defaults(handler=_stage_inputs)
    p = commands.add_parser("stage-hub", help="prepare a local Dataset and static Space without uploading")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--out", required=True, help="new directory for the two verified folders")
    p.add_argument("--responses", action="store_true", help="include the full set of verified feature blocks")
    p.add_argument("--compact", action="store_true", help="bundle JSON records into a single lossless Parquet file")
    p.add_argument("--private-assets", action="store_true", help="include prepared tables and features for private storage")
    p.add_argument("--private-preview", action="store_true", help="locally test unapproved features, never distribute")
    p.add_argument("--dataset-id", help="optional owner/name for Space metadata")
    _asset_options(p)
    p.set_defaults(handler=_stage_hub)
    p = commands.add_parser("publish-hub", help="publish approved compact results and refresh the static Space")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--dataset-parent", required=True, help="reviewed Dataset head commit")
    p.add_argument("--space-parent", required=True, help="reviewed Space head commit")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", help="publication_sha256 from the compact stage review.json")
    mode.add_argument("--space-only", action="store_true", help="refresh only the Space at the Dataset head")
    p.add_argument("--private-assets", action="store_true", help="publish prepared data and features to a private personal Dataset")
    p.add_argument("--public", action="store_true", help="require both repositories to be public (default private)")
    p.add_argument("--public-space", action="store_true", help="require a public Space, omit private Dataset links")
    _asset_options(p)
    p.set_defaults(handler=_publish_hub)
    p = commands.add_parser("fetch", help="download and verify a published result bundle (huggingface_hub)")
    p.add_argument("--suite", default=suites.DEFAULT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--artifacts", action="store_true", help="also fetch the content-addressed evidence and artifacts")
    mode.add_argument("--summaries-only", action="store_true", help="verified tables for the report and site")
    mode.add_argument("--prepared", metavar="DATASET", help="download one exact study table at a pinned revision")
    mode.add_argument("--features", nargs=3, metavar=("MODEL", "DATASET", "VIEW"),
                      help="fetch the index and one verified joint or per_column feature block")
    p.add_argument("--revision", default=None, help="dataset revision (default: latest)")
    p.add_argument("--repo", default=None, help="dataset repo id (default: the suite's hub.dataset)")
    p.add_argument("--force", action="store_true", help="replace local files that differ from the bundle")
    p.set_defaults(handler=_fetch)
    p = commands.add_parser("verify", help="check score records and recompute them from predictions")
    p.add_argument("path", nargs="?", default=None, help="record root (default --root)")
    p.add_argument("--suite", default=None)
    p.add_argument("--component", default=None)
    p.add_argument("--artifacts", default=None, help="prediction artifact root (default per evaluation)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--records-only", action="store_true", help="check the public records and inventory offline")
    mode.add_argument("--responses", metavar="DIR", help="verify a portable response bundle against its checksum index")
    mode.add_argument("--reexecute", action="store_true", help="execute and compare a reproducible held-out sample")
    mode.add_argument("--plan-reexecution", action="store_true", help="display the held-out sample without running a model")
    p.add_argument("--seed", type=int, help="Reuse a recorded verification sample; otherwise draw a fresh seed")
    p.set_defaults(handler=_verify)
    p = commands.add_parser("report", help="standard figures and tables, or the notebooks")
    p.add_argument("--suite", default=suites.DEFAULT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--site", default=None, help="write the static results page into this folder")
    mode.add_argument("--notebooks", action="store_true", help="execute the notebooks instead")
    p.add_argument("--dataset-revision", help="build --site from this exact Hub Dataset commit instead of local summaries")
    p.add_argument("--public-space", action="store_true", help="build a standalone board without private download links")
    p.set_defaults(handler=_report)
    p = commands.add_parser("restore-evidence", help="restore only missing evidence named by local score records")
    p.add_argument("--suite", required=True)
    p.add_argument("--from", dest="sources", type=Path, action="append", required=True, metavar="PATH",
                   help="local file or directory to search by checksum (repeatable)")
    p.set_defaults(handler=_restore_evidence)
    p = commands.add_parser("export", help="Parquet exports of protected stores (read-only)")
    p.add_argument("what", choices=["responses"])
    scope = p.add_mutually_exclusive_group(required=True)
    scope.add_argument("--dataset")
    scope.add_argument("--suite", help="export the complete release with a portable checksum index")
    p.add_argument("--out", required=True)
    p.add_argument("--component", action="append", default=[])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--store", default=None)
    p.set_defaults(handler=_export)
    return root


def main(argv: list[str] | None = None) -> int:
    """Arguments after the first `--` pass unchanged to the entry point (`run`, `report`)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    args = parser().parse_args(own)
    args.rest = rest
    if args.command == "run":
        if args.evaluation_filter and args.evaluation and args.evaluation_filter != args.evaluation:
            raise SystemExit("Choose one evaluation per invocation")
        args.evaluation = args.evaluation_filter or args.evaluation
        if args.submit and not args.component:
            raise SystemExit("--submit needs a component; use the evaluation entry point to launch a campaign")
        if args.artifacts and not args.component:
            raise SystemExit("--artifacts applies to --component cells; pass entry-point options after --")
    if args.include:
        registry.include(*args.include)
    try:
        return args.handler(args)
    except StudyConfigurationMissing as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    raise SystemExit(main())
