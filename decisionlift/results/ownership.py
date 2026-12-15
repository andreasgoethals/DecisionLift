"""Check result changes against the trusted base branch and GitHub PR author ID.

A first submission can introduce a new component. Existing names, including
reserved release components, require an explicit grant on the base branch.
Only the owner can edit the grants, delete records or change attestations.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import PurePosixPath

GRANTS = ".github/result-owners.json"
ATTESTATIONS = "decisionlift/suites/attestations/"
#: Folders of `results/<suite>/` that hold no submitted records.
RESERVED = ("superseded", "summaries", "artifacts", "site", "receipts")


def record_component(path: str) -> str | None:
    """The component of a score-record path (`results/<suite>/<evaluation>/<component>/<x>.json`)."""
    parts = PurePosixPath(path).parts
    if len(parts) == 5 and parts[0] == "results" and parts[2] not in RESERVED and parts[4].endswith(".json"):
        return parts[3]
    return None


def ownership_problems(changes, owned) -> list[str]:
    """Problems of a change list `[(status, path), ...]` (git status letters A/M/D/R/T/C)."""
    problems = []
    owned = set(owned)
    for status, path in changes:
        status = status[:1]
        if path == GRANTS:
            problems.append(f"{path}: only the suite owner can change grants")
            continue
        if path.startswith(ATTESTATIONS):
            problems.append(f"{path}: attestations belong to the suite owner")
            continue
        component = record_component(path)
        if component is None:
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
    return {c for c in touched if c not in owners or user_id in owners[c]}


def _git(*args) -> str:
    return subprocess.check_output(["git", *args]).decode("utf-8")


def changes_between(base: str, head: str) -> list[tuple[str, str]]:
    out = _git("diff", "-z", "--name-status", "--no-renames", f"{base}...{head}")
    parts = out.removesuffix("\0").split("\0") if out else []
    return list(zip(parts[::2], parts[1::2], strict=True))


def base_owners(base: str) -> dict[str, set[int]]:
    import yaml

    files = _git("ls-tree", "-r", "-z", "--name-only", base, "--", "results", "decisionlift/suites")
    owners = {}
    for path in files.split("\0"):
        if component := record_component(path):
            owners[component] = set()
        elif PurePosixPath(path).parent == PurePosixPath("decisionlift/suites") and path.endswith(".yaml"):
            suite = yaml.safe_load(_git("show", f"{base}:{path}"))
            for component in suite.get("release_identities", {}).get("component_revisions", {}):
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
