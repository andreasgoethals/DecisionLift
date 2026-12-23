"""Check result changes against the trusted base branch and GitHub PR author ID.

A first submission can introduce a new component. Existing names, including
reserved release components, require an explicit grant on the base branch.
Only the owner can edit the grants, delete records or change attestations.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import PurePosixPath

GRANTS = ".github/result-owners.json"
ATTESTATIONS = "decisionlift/suites/attestations/"
#: Folders of `results/<suite>/` that hold no submitted records.
RESERVED = ("prepared", "superseded", "summaries", "artifacts", "site", "receipts")
SUITES = "decisionlift/suites"


def record_component(path: str) -> str | None:
    """The component of a score-record path (`results/<suite>/<evaluation>/<component>/<x>.json`)."""
    parts = PurePosixPath(path).parts
    if (len(parts) != 5 or parts[0] != "results" or parts[2].casefold() in RESERVED
            or path != "/".join(parts) or not parts[4].endswith(".json")):
        return None
    identifiers = parts[1:4] if parts[4] == "@scores.json" else parts[1:4] + (parts[4][:-5],)
    if all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", part)
           and ".." not in part and not part.endswith(".") for part in identifiers):
        return parts[3]
    return None


def _batch_names(revision: str, path: str) -> set[str]:
    """Read only the bounded index from Git. Never import code from a submission."""
    limit = 4 << 20
    with subprocess.Popen(["git", "cat-file", "blob", f"{revision}:{path}"],
                          stdout=subprocess.PIPE) as proc:
        header = proc.stdout.readline(limit + 1)
        proc.stdout.close()  # The remaining blob may be large.
    if len(header) > limit or not header.endswith(b',"records":[\n'):
        raise ValueError(f"{path}: invalid batch index")
    # Full framing, identities and hashes are checked by the separate verification job.
    index = json.loads(header + b"]}")["index"]
    names = {name for name, _, _ in index if isinstance(name, str)}
    if not names or len(names) != len(index):
        raise ValueError(f"{path}: missing or duplicate score names")
    return names


def ownership_problems(changes, owned) -> list[str]:
    """Problems of a change list `[(status, path), ...]` (git status letters A/M/D/R/T/C)."""
    problems = []
    records = [record_component(path) is not None for _, path in changes]
    if any(records) and any(not flag and not path.casefold().startswith(("results/", SUITES + "/"))
                            and path.casefold() != GRANTS for flag, (_, path) in zip(records, changes)):
        problems.append("Submit score records separately from code and workflow changes")
    owned = set(owned)
    for status, path in changes:
        status = status[:1]
        normalized = path.replace("\\", "/").casefold()
        if normalized == GRANTS:
            problems.append(f"{path}: only the suite owner can change grants")
            continue
        if normalized == SUITES or normalized.startswith(SUITES + "/"):
            problems.append(f"{path}: suites and attestations belong to the suite owner")
            continue
        component = record_component(path)
        if component is None:
            if normalized == "results" or normalized.startswith("results/"):
                problems.append(f"{path}: only canonical score records may be submitted")
            continue
        if status == "D":
            problems.append(f"{path}: a submission never deletes a score record")
        elif status not in ("A", "M"):
            problems.append(f"{path}: renamed, copied or type-changed score records are not accepted")
        elif component not in owned:
            problems.append(f"{path}: record of component {component!r}, which this pull request does not own")
    return problems


def owned_components(changes, owners: dict[str, set[int]], user_id: int) -> set[str]:
    """Identity is the PR creator, never a commit author or a workflow rerunner."""
    if type(user_id) is not int or user_id < 1:
        raise ValueError("Expected a positive numeric GitHub user ID")
    touched = {c for _, p in changes if (c := record_component(p))}
    canonical = {c.casefold(): c for c in owners}
    if len(canonical) != len(owners):
        raise ValueError("Ambiguous component names in trusted ownership data")
    owned = set()
    for c in sorted(touched):
        if canonical.setdefault(c.casefold(), c) != c:
            continue
        if c not in owners or user_id in owners[c]:
            owned.add(c)
    return owned


def _git(*args) -> str:
    return subprocess.check_output(["git", *args]).decode("utf-8")


def changes_between(base: str, head: str) -> list[tuple[str, str]]:
    out = _git("diff", "-z", "--name-status", "--no-renames", f"{base}...{head}")
    parts = out.removesuffix("\0").split("\0") if out else []
    changes = list(zip(parts[::2], parts[1::2], strict=True))
    if any(record_component(path) and status in {"A", "M"} for status, path in changes):
        entries = _git("ls-tree", "-r", "-z", head, "--", "results").split("\0")
        regular = {e.split("\t", 1)[1] for e in entries if e.startswith("100644 blob ")}
        changes = [("T" if record_component(p) and s in {"A", "M"} and p not in regular else s, p)
                   for s, p in changes]
    # A batch edit can drop a complete dataset without deleting a Git file.
    batches = [p for status, p in changes if status == "M" and record_component(p)
               and p.endswith("/@scores.json")]
    if batches:
        ancestor = _git("merge-base", base, head).strip()
        for path in batches:
            if _batch_names(ancestor, path) - _batch_names(head, path):
                changes.append(("D", path))
    return changes


def base_owners(base: str) -> dict[str, set[int]]:
    import yaml

    files = _git("ls-tree", "-r", "-z", "--name-only", base, "--", "results", "decisionlift/suites")
    owners = {}
    for path in files.split("\0"):
        if component := record_component(path):
            owners[component] = set()
        elif PurePosixPath(path).parent == PurePosixPath("decisionlift/suites") and path.endswith(".yaml"):
            suite = yaml.safe_load(_git("show", f"{base}:{path}"))
            for component in (suite.get("release_identities") or {}).get("component_revisions") or {}:
                owners[component] = set()
    for component, ids in json.loads(_git("show", f"{base}:{GRANTS}")).items():
        if not isinstance(ids, list) or not all(type(v) is int and v > 0 for v in ids):
            raise ValueError(f"Invalid GitHub IDs for {component}")
        owners[component] = set(ids)
    return owners


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m decisionlift.results.ownership", description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--user-id", type=int, required=True)
    args = parser.parse_args(argv)
    changes = changes_between(args.base, args.head)
    owned = owned_components(changes, base_owners(args.base), args.user_id)
    problems = ownership_problems(changes, owned)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    print(f"path ownership: {len(changes)} changed files; owned components {sorted(owned) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
