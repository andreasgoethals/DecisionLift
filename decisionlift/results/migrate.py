"""Rewrite the score records of a suite into the native record format, then rebuild summaries.

    python -m decisionlift.results.migrate --suite decisionlift-v1 [--root results] [--check]

What it does, in order:

1. Group A (A1, A2, A3): rebuilds every record with the ONE native writer
   (`decisionlift.evaluations.A.score_exports`) from the verified exports, so a migrated
   record is byte-for-byte what a fresh native conversion writes.
2. Every other record (gates, Group B): keeps its values; legacy `artifact_checksums` keys
   (`output/...` paths) become content-addressed bundle keys (`artifacts/evidence/sha256/<hash>`)
   once the file behind them is found with the recorded checksum. A gate record whose source
   recorded no revision (`commit: unknown`) gets the explicit, documented revision declared
   under `gates:` in `config/general/4_synthesis/historical_sources.yaml` and
   `provenance.origin = historical_conversion`.
3. Installs every referenced evidence file under `results/<suite>/artifacts/evidence/sha256/`
   (git-ignored; published with the artifact bundle, see results/README.md).
4. Compares every metric value of a configuration present before and after (numeric identity)
   and refuses to write if any differs. Row-copy configurations that the native format
   no longer stores are reported as dropped.
5. Writes the records (`supersede=True, archive=False`: the replaced files stay in Git
   history, not under `superseded/`) and rebuilds the summaries.

Running it again is a no-op ("unchanged" for every record). Records the writers no longer
produce are reported and left in place. Group A needs the exports on this machine; point
`DECISIONLIFT_OUTPUT_ROOT`-style overrides (or `paths.outputs_dir`) at the output tier.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

GROUP_A = ("A1", "A2", "A3")
_HEX40 = re.compile(r"[0-9a-f]{40}")


def gate_commit(evaluation: str) -> str | None:
    """The documented revision of converted gate records without a recorded revision."""
    from decisionlift.core.utils.config import load_yaml

    entry = (load_yaml("historical_sources").get("gates") or {}).get(evaluation) or {}
    commit = entry.get("commit")
    if commit is not None and not _HEX40.fullmatch(str(commit)):
        raise ValueError(f"historical_sources.yaml: gate {evaluation} commit is not a 40-hex revision")
    return commit


def _legacy_file(name: str) -> Path | None:
    from decisionlift.core.utils import paths
    from decisionlift.results import artifacts

    base = paths.outputs_dir().parent if name.startswith(paths.OUTPUT_DIR_NAME + "/") else paths.REPO_ROOT
    try:
        path = artifacts.relative_member(base, name)
    except ValueError:
        return None
    return path if path.is_file() else None


def convert_other(record, evidence: dict, problems: list):
    """A non-Group-A record in native form: evidence keys, explicit commit and origin."""
    import json

    from decisionlift.results import artifacts

    provenance = record.provenance
    checksums = {}
    versions = dict(provenance.versions)
    for name, expected in provenance.artifact_checksums.items():
        if name.startswith(artifacts.BUNDLE_ARTIFACTS + "/"):
            checksums[name] = expected
            continue
        path = _legacy_file(name)
        if path is None or artifacts.sha256_file(path) != expected:
            problems.append(f"{record.path(Path('.')).as_posix()}: {name} is unavailable or differs; key kept")
            checksums[name] = expected
            continue
        evidence[expected] = path
        checksums[artifacts.evidence_key(expected)] = expected
        if record.evaluation in ("0",) and path.suffix == ".json":
            source = (json.loads(path.read_text(encoding="utf-8")).get("validation_identity") or {}).get("source_sha256")
            if source:
                versions.setdefault("source_sha256", source)
    commit, origin = provenance.commit, provenance.origin
    if not _HEX40.fullmatch(str(commit)):
        declared = gate_commit(record.evaluation)
        if declared is None:
            problems.append(f"{record.path(Path('.')).as_posix()}: no recorded or declared commit")
        else:
            commit, origin = declared, "historical_conversion"
    return replace(record, provenance=replace(provenance, commit=commit, origin=origin, versions=versions,
                                              artifact_checksums=checksums))


def _values(records) -> dict:
    return {(r.evaluation, r.component.name, r.dataset.name, c.key, m): v
            for r in records for c in r.configurations for m, v in c.metrics.items()}


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def _moved(key, after: dict):
    """Where the native format keeps a value of an earlier record (None if not renamed/moved).

    * the A2 meaning-swap ratio is now `meaning_following_ratio` (beside the bounded rate);
    * A1 consensus agreement moved from `profile` to the cohort-keyed `consensus/<cohort>-<digest>`.
    """
    evaluation, component, dataset, (arm, predictor, feature_set), metric = key
    if (evaluation, arm, metric) == ("A2", "meaning_swap", "meaning_following"):
        target = (evaluation, component, dataset, (arm, predictor, feature_set), "meaning_following_ratio")
        return target if target in after else None
    if (evaluation, arm, metric) == ("A1", "profile", "consensus_agreement"):
        found = [k for k in after if k[:3] == key[:3] and k[3][0].startswith("consensus/")
                 and k[3][1:] == (predictor, feature_set) and k[4] == metric]
        return found[0] if len(found) == 1 else None
    return None


def compare(old, new) -> dict:
    """Numeric identity of every metric present before and after the migration."""
    before, after = _values(old), _values(new)
    common = before.keys() & after.keys()
    differing = sorted((k for k in common if not _same(before[k], after[k])), key=str)
    # Values the native format renamed or moved must also be identical at their new place.
    moved = 0
    for key in sorted(before.keys() - after.keys(), key=str):
        target = _moved(key, after)
        if target is None:
            continue
        moved += 1
        if not _same(before[key], after[target]):
            differing.append(key)
    old_keys = {(r.evaluation, r.component.name, r.dataset.name, c.key) for r in old for c in r.configurations}
    new_keys = {(r.evaluation, r.component.name, r.dataset.name, c.key) for r in new for c in r.configurations}
    return {"compared": len(common) + moved, "moved": moved, "differing": differing,
            "dropped_configurations": sorted(old_keys - new_keys, key=str),
            "added_configurations": sorted(new_keys - old_keys, key=str),
            "added_metrics": sorted({k[4] for k in after.keys() - before.keys() if k[:4] in old_keys & new_keys}),
            "removed_metrics": sorted({k[4] for k in before.keys() - after.keys() if k[:4] in old_keys & new_keys})}


def install_evidence(evidence: dict, suite: str, root: Path) -> int:
    """Copy each referenced evidence file into the bundle (skips copies already installed)."""
    from decisionlift.results import artifacts

    folder = artifacts.evidence_dir(suite, root)
    installed = 0
    for checksum, path in sorted(evidence.items()):
        final = folder / checksum
        if final.is_file() and final.stat().st_size == Path(path).stat().st_size:
            continue
        entry = artifacts.publish_evidence(Path(path), root=root, suite=suite)
        if entry != {artifacts.evidence_key(checksum): checksum}:
            raise ValueError(f"{path}: content differs from the checksum its record names")
        installed += 1
    return installed


def migrate(suite_name: str, root: Path, *, check: bool = False, evidence_files: bool = True,
            collect: bool = True, out=print) -> dict:
    from decisionlift import suites
    from decisionlift.core import registry
    from decisionlift.evaluations.A import score_exports
    from decisionlift.results import store, summaries
    from decisionlift.results.schema import SchemaError, validate

    suite = suites.load(suite_name)
    root = Path(root)
    current = dict(store.iter_records(suite.name, root))
    old = list(current.values())
    new, problems, evidence = [], [], {}
    for evaluation in (*suite.gates, *suite.evaluations):
        mine = [r for r in old if r.evaluation == evaluation]
        if evaluation in GROUP_A and mine:
            score_exports.EVIDENCE.clear()
            built = registry.evaluation(evaluation).score_export(suite)
            evidence.update(score_exports.EVIDENCE)
            new.extend(built)
        else:
            new.extend(convert_other(r, evidence, problems) for r in mine)
    for record in new:
        try:
            validate(record.to_dict())
        except SchemaError as exc:
            problems.append(f"{record.path(Path('.')).as_posix()}: {exc}")
    comparison = compare(old, new)
    produced = {r.path(root) for r in new}
    stale = sorted(p for p in current if p not in produced)
    out(f"{len(old)} records before, {len(new)} after; {comparison['compared']} metric values compared "
        f"({comparison['moved']} at a renamed or moved place), {len(comparison['differing'])} differ; {len(comparison['dropped_configurations'])} row-copy "
        f"configurations dropped, {len(comparison['added_configurations'])} added")
    for key in comparison["differing"][:20]:
        out(f"  differs: {key}")
    for path in stale:
        out(f"  not produced by the native writers (left in place): {path}")
    for problem in problems:
        out(f"  problem: {problem}")
    if comparison["differing"] or problems:
        raise SystemExit("Migration refused: values differ or records are invalid")
    if check:
        return {**comparison, "statuses": {}, "evidence": len(evidence), "stale": stale}
    installed = install_evidence(evidence, suite.name, root) if evidence_files else 0
    statuses: dict[str, int] = {}
    for record in new:
        _, status = store.write_record(record, root, supersede=True, archive=False)
        statuses[status] = statuses.get(status, 0) + 1
    out(f"records: {statuses}; evidence files referenced {len(evidence)}, newly installed {installed}")
    if collect:
        out(f"summaries -> {summaries.collect(suite, root)}")
    return {**comparison, "statuses": statuses, "evidence": len(evidence), "stale": stale}


def main(argv=None) -> int:
    from decisionlift.results import store

    parser = argparse.ArgumentParser(prog="python -m decisionlift.results.migrate", description=__doc__.split("\n")[0])
    parser.add_argument("--suite", required=True)
    parser.add_argument("--root", type=Path, default=None, help="score-record root (default: <checkout>/results)")
    parser.add_argument("--check", action="store_true", help="compare and validate only; write nothing")
    parser.add_argument("--no-evidence", action="store_true", help="do not install evidence files in the bundle")
    args = parser.parse_args(argv)
    migrate(args.suite, args.root or store.default_root(), check=args.check, evidence_files=not args.no_evidence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
