"""`python -m decisionlift {list,run,cell,score,collect,verify,report,export}`.

    list [KIND] [--json]                registered datasets, models, evaluations and suites
    run EVALUATION [--plan] [-- ARGS]   print the registry plan, or run the evaluation's entry
                                        point (arguments after `--` pass to it unchanged)
    run --component X [--suite S] [--evaluation E] [--submit]
                                        plan the missing score records (cells) of one component
                                        and print them with the active platform's submission;
                                        `--submit` hands them to the platform executor
    cell --suite S --evaluation E --component X --dataset D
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

LIST_KINDS = ("datasets", *registry.MODEL_KINDS, "hosted", "evaluations", "suites")
REEXECUTE_SEED = 20261204
REEXECUTE_SHARE = 0.01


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
        for field in ("access", "training", "kind", "family", "model", "revision", "version", "source", "base"):
            value = getattr(plugin, field, None)
            if isinstance(value, (str, int)):
                row[field] = value
        rows.append({**row, **_origin(kind, name)})
    return rows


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
def _component_kind(name: str) -> str:
    kinds = [schema_kind for role, schema_kind in registry.CAPABILITY_KIND.items()
             if name in registry.discover(role)]
    if not kinds:
        raise ValueError(f"Unknown component: {name}")
    if len(kinds) > 1:
        raise ValueError(f"Ambiguous component name {name!r} in {kinds}")
    return kinds[0]


def plan_cells(suite_name: str, component: str, root: Path, evaluation: str | None = None) -> list[dict]:
    """Every (evaluation, dataset) cell of one component in a suite, with its record status.

    Gates have one component-level cell (`_all`); experiments one per suite dataset. An
    evaluation can declare multiple record owners for jointly measured participants.
    """
    from decisionlift.results import ScoreRecord, store

    suite = suites.load(suite_name)
    _component_kind(component)
    revisions = _revisions()
    registered_data = registry.datasets()
    if evaluation is not None and evaluation not in (*suite.gates, *suite.evaluations):
        raise ValueError(f"{evaluation} is not a gate or experiment in {suite.name}")
    cells = []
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
        owners = hook(component) if hook else (component,)
        kinds = {owner: _component_kind(owner) for owner in owners}
        version = spec.version()
        datasets = (store.ALL_DATASETS,) if spec.group == "gates" else suite.datasets
        for dataset in datasets:
            paths = [Path(root) / suite_name / name / owner / f"{dataset}.json" for owner in owners]
            states = set()
            for owner, path in zip(owners, paths, strict=True):
                if not path.is_file():
                    states.add("missing")
                    continue
                record = ScoreRecord.read(path)
                if (record.suite, record.evaluation, record.component.name, record.dataset.name) != (
                    suite.name, name, owner, dataset
                ):
                    raise ValueError(f"Score record belongs to a different cell: {path}")
                if (record.evaluation_version != version or record.component.kind != kinds[owner]
                        or record.component.revision != revisions[owner] or
                        (dataset != store.ALL_DATASETS and record.dataset.revision != registered_data[dataset].meta.revision)):
                    states.add("stale")
                elif not record.configurations or any(c.status == "error" for c in record.configurations):
                    states.add("incomplete")
                else:
                    states.add("recorded")
            state = next(s for s in ("stale", "incomplete", "missing", "recorded") if s in states)
            cells.append({"evaluation": name, "component": component, "dataset": dataset,
                          "record": str(paths[0]), "records": [str(p) for p in paths],
                          "present": state == "recorded", "state": state,
                          "local_runner": any(callable(getattr(spec, attr, None)) for attr in ("cell", "score_export", "test_folds"))})
    return cells


def cell_command(cell: dict, suite_name: str, root: Path, includes) -> list[str]:
    command = [sys.executable, "-m", "decisionlift"]
    for directory in includes:
        command += ["--include", str(Path(directory).resolve())]
    return [*command, "--root", str(root.resolve()), "cell", "--suite", suite_name, "--evaluation", cell["evaluation"],
            "--component", cell["component"], "--dataset", cell["dataset"]]


def submission(command: list[str], cell: dict, suite_name: str):
    """What the active platform would run: the command locally, an sbatch call on a cluster."""
    from decisionlift.core import platform

    executor = platform.executor("batch")
    if executor.name == "slurm":
        name = f"decisionlift-{cell['evaluation']}-{cell['component']}-{cell['dataset']}"[:64]
        argv, resources = executor.cell_job(command, name)
        return executor, argv, resources
    return executor, command, None


def _run_cells(args) -> int:
    root = Path(args.root)
    suite_name = args.suite or suites.DEFAULT
    cells = plan_cells(suite_name, args.component, root, args.evaluation)
    missing = [c for c in cells if not c["present"]]
    planned = []
    for cell in missing:
        command = cell_command(cell, suite_name, root, args.include)
        executor, argv, resources = submission(command, cell, suite_name)
        shown = executor.command(argv, resources=resources) if resources is not None else argv
        planned.append({**cell, "platform": executor.name, "submission": shown})
    print(json.dumps({"suite": suite_name, "component": args.component, "cells": len(cells),
                      "present": len(cells) - len(missing), "missing": planned}, indent=1))
    if not args.submit:
        return 0
    conflicting = [c["record"] for c in planned if c["state"] in {"stale", "incomplete"}]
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
                records = _score_cells(evaluation, suite, owners, dataset)
            if not records:
                pending.append((name, dataset, "awaiting completed source measurements"))
                continue
            _write_scores(records, evaluation, suite, owners, dataset, root)
            continue
        command = cell_command(cell, suite_name, root, args.include)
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
    benchmark = bool(matches) and matches[0] == "decisionlift.evaluations.common.campaign"
    if args.plan or not entries:
        options = {}
        if benchmark:
            scope = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            scope.add_argument("--cohort", default="registered")
            options["cohort"] = scope.parse_known_args(args.rest)[0].cohort
        plan = dict(evaluation.plan(**options))
        if suite:
            datasets = set(suite.datasets)
            if "datasets" in plan:
                plan["datasets"] = [name for name in plan["datasets"] if name in datasets]
            if benchmark:
                plan["arms"] = [a for a in plan["arms"] if a["dataset_id"] in datasets]
            plan["suite"] = suite.name
        print(json.dumps({**plan, "entry_points": list(entries)}, indent=1, default=str))
        return 0
    extra = list(args.rest)
    if suite and benchmark:
        extra.extend(("--suite", suite.name))
    elif suite and suite.name != suites.DEFAULT:
        raise SystemExit("Use --component for a suite-scoped execution of this entry point")
    if benchmark and not any(
            x == "--cohort" or x.startswith("--cohort=") for x in extra):
        extra.extend(("--cohort", "registered"))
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
        if args.dataset != store.ALL_DATASETS or getattr(evaluation, "gate_scope", "component") == "campaign":
            raise ValueError("Invalid dataset for a component gate")
    elif args.dataset not in suite.datasets:
        raise ValueError("The plug-in returned a dataset outside the suite")
    owners = getattr(evaluation, "record_owners", None)
    names = owners(args.component) if owners else (args.component,)
    if callable(getattr(evaluation, "cell", None)):
        revision = registry.component_revision(registry.component(args.component), required=True)
        record = evaluation.cell(component=args.component, dataset=args.dataset, suite=args.suite)
    else:
        records = _score_cells(evaluation, suite, names, args.dataset)
        if not records:
            raise SystemExit(f"No completed source measurements for {args.evaluation}/{args.component}/{args.dataset}")
        _write_scores(records, evaluation, suite, names, args.dataset, Path(args.root))
        return 0
    if (record.suite, record.evaluation, record.component.name, record.dataset.name) != (
        args.suite, args.evaluation, args.component, args.dataset
    ) or record.evaluation_version != evaluation.version():
        raise ValueError("The plug-in returned a result for a different planned cell or evaluation version")
    if record.component.kind != _component_kind(args.component) or record.component.revision != revision:
        raise ValueError("The plug-in returned the wrong component kind or revision")
    if evaluation.group != "gates" and record.dataset.revision != registry.dataset(args.dataset).meta.revision:
        raise ValueError("The plug-in returned the wrong dataset revision")
    path, status = store.write_record(record, Path(args.root))
    print(f"{status} {path}")
    return 0


# -- score, collect, verify ------------------------------------------------------------------
def _write_scores(records, evaluation, suite, owners, dataset, root):
    from decisionlift.results import store

    for item in records:
        if ((item.suite, item.evaluation, item.evaluation_version, item.dataset.name) !=
                (suite.name, evaluation.name, evaluation.version(), dataset)
                or item.component.name not in owners):
            raise ValueError("The scorer returned an unrelated cell")
        path, status = store.write_record(item, root)
        print(f"{status} {path}")


def _score_cells(evaluation, suite, owners, dataset):
    """Materialize scores from the scientific exports or completed held-out prediction folds."""
    from decisionlift.core.provenance import git_state
    from decisionlift.results import scoring, store

    if dataset not in suite.datasets:
        return []
    export = getattr(evaluation, "score_export", None)
    if callable(export):
        return [r for r in export(suite) if r.component.name in owners and r.dataset.name == dataset]
    if not callable(getattr(evaluation, "test_folds", None)):
        return []
    commit, dirty = git_state()
    return scoring.score_artifacts(
        _default_artifacts(evaluation.name), suite=suite.name, evaluation=evaluation.name,
        evaluation_version=evaluation.version(), revisions=_revisions(),
        dataset_revisions={dataset: registry.dataset(dataset).meta.revision},
        selection={(owner, dataset) for owner in owners}, test_folds=evaluation.test_folds,
        commit=commit or "unknown", dirty=dirty, created=store.now_utc())


def _revisions() -> dict:
    found = {}
    for kind in registry.MODEL_KINDS:
        for name, plugin in registry.discover(kind).items():
            found[name] = registry.component_revision(plugin)
    return found


def _default_artifacts(evaluation: str) -> Path:
    from decisionlift.core.utils import paths

    return paths.fold_predictions_dir(evaluation)


def _score(args) -> int:
    from decisionlift.core.provenance import git_state

    checkout, dirty = git_state()
    from decisionlift.results import scoring, store

    suite = suites.load(args.suite)
    if args.evaluation not in suite.evaluations:
        raise SystemExit(f"{args.evaluation} is not an evaluation of {suite.name}")
    evaluation = registry.evaluation(args.evaluation)
    export = getattr(evaluation, "score_export", None)
    if export is not None:
        if args.artifacts:
            raise SystemExit("--artifacts selects prediction folds; this evaluation reads its qualified export")
        records = export(suite)
        source = "verified scientific export"
    else:
        root = Path(args.artifacts) if args.artifacts else _default_artifacts(args.evaluation)
        records = scoring.score_artifacts(
            root, suite=suite.name, evaluation=args.evaluation,
            evaluation_version=evaluation.version(), revisions=_revisions(),
            dataset_revisions={n: d.meta.revision for n, d in registry.datasets().items()},
            commit=checkout or "unknown", dirty=dirty, created=store.now_utc(),
            test_folds=getattr(evaluation, "test_folds", None))
        source = f"prediction artifacts under {root}"
    if not records:
        raise SystemExit(f"No complete records could be scored from {source}")
    for record in records:
        if ((record.suite, record.evaluation, record.evaluation_version) !=
                (suite.name, evaluation.name, evaluation.version())
                or record.dataset.name not in (*suite.datasets, store.ALL_DATASETS)):
            raise ValueError("The scorer returned a record outside the requested suite or evaluation")
    for record in records:
        path, status = store.write_record(record, Path(args.root), supersede=args.supersede)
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


def _checksum_problems(record, cache: dict, *, required=False, evidence=None) -> tuple[list[str], int]:
    """Verify installed evidence on DATA or PROJECT. Full suite verification requires it."""
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    problems, checked = [], 0
    for name, expected in record.provenance.artifact_checksums.items():
        try:
            root = paths.REPO_ROOT
            if paths.on_vsc() and isinstance(name, str) and name.startswith(paths.OUTPUT_DIR_NAME + "/"):
                # The signed records on DATA belong to the campaign, also when the job runs
                # from a separately frozen worktree. Bulk output may live on PROJECT.
                root = paths.outputs_dir().parent
            path = artifacts.relative_member(root, name)
            if not path.is_file() and paths.on_vsc() and (durable := paths.durable_project_override()):
                path = artifacts.relative_member(paths._under(durable), name)
            if (not path.is_file() and evidence is not None and isinstance(expected, str)
                    and len(expected) == 64 and all(c in "0123456789abcdef" for c in expected)):
                path = artifacts.relative_member(evidence, expected)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if not path.is_file():
            if required:
                problems.append(f"{name}: referenced evidence is unavailable")
            continue
        if path not in cache:
            cache[path] = artifacts.sha256_file(path)
        checked += 1
        if cache[path] != expected:
            problems.append(f"{name}: checksum differs from the record")
    return problems, checked


def verify_records(root: Path, suite_name: str | None, component: str | None, artifacts_root: Path | None,
                   labels=None, *, records_only: bool = False) -> tuple[int, int, list[str]]:
    """`(records, failures, messages)` for every record under ROOT (or one suite)."""
    from decisionlift.results import SchemaError, ScoreRecord, artifacts, scoring, store

    labels = labels or scoring.dataset_labels
    suite = suites.load(suite_name) if suite_name else None
    owners = {}
    if suite is not None:
        if component:
            for name in (*suite.gates, *suite.evaluations):
                hook = getattr(registry.evaluation(name), "record_owners", None)
                owners[name] = hook(component) if hook else (component,)
        files = [p for p in store.record_files(suite.name, root) if not component or
                 p.parent.name in owners.get(p.parent.parent.name, (component,))]
    else:
        files = [p for folder in sorted(root.iterdir()) if folder.is_dir()
                 for p in store.record_files(folder.name, root)] if root.is_dir() else []
        if component:
            files = [p for p in files if p.parent.name == component]
    versions = {n: e.version() for n, e in registry.evaluations().items()}
    revisions = _revisions()
    datasets = {n: d.meta.revision for n, d in registry.datasets().items()}
    references, export_count = {}, 0
    failures, messages, cache, checked, recomputed = 0, [], {}, 0, 0
    for path in files:
        problems = []
        try:
            record = ScoreRecord.read(path)
            if record.path(root).resolve() != path.resolve():
                raise SchemaError(f"stored at {path}, expected {record.path(root)}")
        except (OSError, SchemaError, ValueError, KeyError, TypeError) as exc:
            failures += 1
            messages.append(f"FAIL {path}: {exc}")
            continue
        if suite is not None:
            if record.evaluation not in (*suite.gates, *suite.evaluations):
                problems.append(f"evaluation {record.evaluation} is not part of {suite.name}")
            if record.dataset.name != store.ALL_DATASETS and record.dataset.name not in suite.datasets:
                problems.append(f"dataset {record.dataset.name} is not part of {suite.name}")
            if versions.get(record.evaluation) != record.evaluation_version:
                problems.append(f"evaluation version {record.evaluation_version} != registered "
                                f"{versions.get(record.evaluation)} (supersede the stale record)")
            if record.dataset.name in datasets and datasets[record.dataset.name] != record.dataset.revision:
                problems.append(f"dataset revision differs from the registered {datasets[record.dataset.name]!r}")
            if record.component.name not in revisions:
                problems.append(f"unregistered component {record.component.name!r}; install its plug-in to verify the suite")
            else:
                if _component_kind(record.component.name) != record.component.kind:
                    problems.append("component kind differs from its registered plug-in")
                if revisions[record.component.name] != record.component.revision:
                    problems.append(f"component revision differs from the registered {revisions[record.component.name]!r}")
            if any(c.status == "ok" for c in record.configurations) and not record.provenance.artifact_checksums:
                problems.append("a measured result requires checksummed evidence")
        if records_only:
            if problems:
                failures += 1
                messages.extend(f"FAIL {path}: {p}" for p in problems)
            continue
        found, count = _checksum_problems(
            record, cache, required=suite is not None and not scoring.has_predictions(record),
            evidence=root / record.suite / "artifacts" / "evidence" / "sha256")
        problems += found
        checked += count
        spec = registry.evaluation(record.evaluation) if suite and record.evaluation in versions else None
        export = getattr(spec, "score_export", None)
        if export is not None and not problems:
            if record.evaluation not in references:
                try:
                    generated = export(suite)
                    expected = {(r.component.name, r.dataset.name): r for r in generated}
                    if len(expected) != len(generated):
                        raise ValueError("the scorer returned a duplicate component and dataset")
                    references[record.evaluation] = expected
                except (OSError, ValueError, KeyError, RuntimeError, SystemExit) as exc:
                    references[record.evaluation] = f"cannot score the qualified export: {exc}"
            expected = references[record.evaluation]
            if isinstance(expected, str):
                problems.append(expected)
            elif expected.get((record.component.name, record.dataset.name)) != record:
                problems.append("record contents differ from the qualified scientific export")
            else:
                export_count += 1
        partition = getattr(spec, "test_folds", None)
        if scoring.has_predictions(record) or (partition and any(c.status == "ok" for c in record.configurations)):
            where = artifacts_root or _default_artifacts(record.evaluation)
            problems += scoring.recompute(record, where, labels=labels, test_folds=partition)
            recomputed += 1
        if problems:
            failures += 1
            messages += [f"FAIL {path}: {p}" for p in problems]
    valid = len(files) - failures
    if suite is not None:
        base = store.suite_root(suite.name, root)
        present = {p.relative_to(base).as_posix() for p in files}
        expected_paths = {r.path(root).relative_to(base).as_posix()
                          for records in references.values() if isinstance(records, dict) for r in records.values()
                          if not component or r.component.name in owners.get(r.evaluation, (component,))}
        # A collected release can also reveal loss of an entire evaluation or component: a
        # scorer cannot be discovered by iterating missing records.
        folder = store.summaries_dir(suite.name, root)
        if (folder / "sources.json").exists() or (folder / artifacts.MANIFEST).exists():
            try:
                manifest = json.loads((folder / artifacts.MANIFEST).read_text(encoding="utf-8"))
                source_bytes = (folder / "sources.json").read_bytes()
                if (manifest["schema"] != artifacts.MANIFEST_SCHEMA or
                        artifacts.sha256_bytes(source_bytes) != manifest["files"]["sources.json"]["sha256"]):
                    raise ValueError("the summary source inventory differs from its manifest")
                sources = json.loads(source_bytes)
                inventory = sources["record_sha256"]
                if sources["suite"] != suite.name or sources["records"] != len(inventory):
                    raise ValueError("the summary source inventory has an inconsistent suite or record count")
                for name, checksum in inventory.items():
                    path = artifacts.relative_member(base, name)
                    if component and path.parent.name not in owners.get(path.parent.parent.name, (component,)):
                        continue
                    expected_paths.add(name)
                    if name in present and artifacts.sha256_file(path) != checksum:
                        failures += 1
                        messages.append(f"FAIL {path}: score record differs from the collected release")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                failures += 1
                messages.append(f"FAIL {folder}: cannot verify the released score inventory: {exc}")
        missing = sorted(expected_paths - present)
        failures += len(missing)
        messages.extend(f"FAIL {base / name}: missing published score record" for name in missing)
    if records_only:
        messages.append(f"{valid} schema-valid records, {failures} verification failures under {root}; "
                        "checked registered suite identities and available release inventories; source replay omitted")
        return len(files), failures, messages
    messages.append(f"{valid} valid, {failures} verification failures under {root}"
                    + (f" (suite {suite.name})" if suite else "")
                    + f"; {checked} referenced artifact checksums checked; "
                      f"{export_count} records reproduced from scientific exports; "
                      f"{recomputed} records recomputed from prediction artifacts")
    return len(files), failures, messages


def reexecution_plan(root: Path, suite_name: str, component: str | None, artifacts_root: Path | None,
                     seed: int = REEXECUTE_SEED, share: float = REEXECUTE_SHARE) -> dict:
    """The deterministic spot re-execution sample: one dataset x fold x predictor, ~1% of rows."""
    import numpy as np

    from decisionlift.results import artifacts, store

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
    root_ = artifacts_root or _default_artifacts(evaluation)
    path = artifacts.relative_member(Path(root_), relative)
    if path.is_file() and (not checksum or artifacts.sha256_file(path) != checksum):
        raise ValueError("The sampled prediction artifact differs from its score record")
    row_ids = sorted(artifacts.read_predictions(path)[0].row_id) if path.is_file() else []
    size = max(1, math.ceil(share * len(row_ids))) if row_ids else 0
    picked = sorted(rng.choice(row_ids, size=size, replace=False).tolist()) if size else []
    return {"seed": seed, "share": share, "evaluation": evaluation, "component": component_name,
            "dataset": dataset, "arm": arm, "variant": variant, "predictor": predictor, "fold": fold,
            "artifact": str(path), "rows_in_fold": len(row_ids), "request_ids": picked}


def _verify(args) -> int:
    root = Path(args.path or args.root)
    if getattr(args, "responses", None):
        from decisionlift.results.response_release import verify_response_release

        folder = Path(args.responses)
        index = root / args.suite / "response-index.json" if args.suite else folder / "response-index.json"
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
    if args.notebooks:
        from decisionlift.reporting import run_notebooks

        return run_notebooks.main(args.rest)
    from decisionlift.reporting import benchmark

    suite = suites.load(args.suite)
    print(benchmark.report(suite, Path(args.root), site=Path(args.site) if args.site else None))
    return 0


def _export(args) -> int:
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    if args.what != "responses":
        raise SystemExit("Only `export responses` exists")
    out = Path(args.out).resolve()
    if out.is_relative_to((paths.REPO_ROOT / "data").resolve()):
        raise SystemExit("Exports are additional files; never write them into the protected data/ tree")
    if args.suite:
        if args.store or args.limit is not None:
            raise SystemExit("A suite response release requires every selected dataset and its complete response blocks")
        from decisionlift.results.response_release import export_suite
        index = export_suite(suites.load(args.suite), Path(args.root), out, paths.jev_cache_path("decision_features"),
                             components=args.component or None)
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
    p = commands.add_parser("hosted", help="inspect a hosted provider or execute its guarded campaign")
    p.add_argument("provider")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument("--dataset", action="append")
    p.set_defaults(handler=_hosted)
    p = commands.add_parser("run", help="plan or run one evaluation, or plan one component's cells")
    p.add_argument("evaluation", nargs="?")
    p.add_argument("--plan", action="store_true", help="print the registry plan; run nothing")
    p.add_argument("--suite", default=None)
    p.add_argument("--component", default=None, help="plan the missing cells of this component")
    p.add_argument("--entry", help="choose the runner by module or short name")
    p.add_argument("--evaluation", dest="evaluation_filter", default=None, help=argparse.SUPPRESS)
    p.add_argument("--submit", action="store_true", help="hand the planned cells to the platform executor")
    p.set_defaults(handler=_run)
    p = commands.add_parser("cell", help="compute one cell with the evaluation's local runner")
    for flag in ("--suite", "--evaluation", "--component", "--dataset"):
        p.add_argument(flag, required=True)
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
    p.add_argument("--seed", type=int, default=REEXECUTE_SEED)
    p.set_defaults(handler=_verify)
    p = commands.add_parser("report", help="standard figures and tables, or the notebooks")
    p.add_argument("--suite", default=suites.DEFAULT)
    p.add_argument("--site", default=None, help="write the static results page into this folder")
    p.add_argument("--notebooks", action="store_true", help="execute the notebooks instead")
    p.set_defaults(handler=_report)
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
    if args.command == "run" and args.component:
        args.evaluation = args.evaluation_filter or args.evaluation
    if args.include:
        registry.include(*args.include)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
