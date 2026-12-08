"""Path ownership of a results pull request: a submission changes only its own records.

    python -m decisionlift.results.ownership --base <rev> [--head HEAD]

A contributor's pull request may ADD or MODIFY score records only under the component
folders it owns (`results/<suite>/<evaluation>/<component>/`). It may never delete a record,
edit another component's records or touch the suite owner's attestations
(`decisionlift/suites/attestations/`). A component is owned by the pull request when its
folder is new in the pull request, or when every record of it already on the base branch was
added by an author of the pull request's commits. Maintainers (repository owners/members)
are exempt in CI; branch protection with required code-owner review
(`.github/CODEOWNERS`) covers their changes instead.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import PurePosixPath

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


def owned_components(changes, base_authors: dict, pr_authors) -> set[str]:
    """Components the pull request owns.

    `base_authors` maps each component with records on the base branch to the set of authors
    who added them; a component without base records is new and owned by the pull request.
    """
    pr_authors = set(pr_authors)
    touched = {c for _, p in changes if (c := record_component(p))}
    return {c for c in touched if c not in base_authors or (base_authors[c] and base_authors[c] <= pr_authors)}


def _git(*args) -> str:
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8")


def changes_between(base: str, head: str) -> list[tuple[str, str]]:
    out = _git("diff", "--name-status", "--no-renames", f"{base}...{head}")
    rows = []
    for line in filter(None, out.splitlines()):
        status, _, path = line.partition("\t")
        rows.append((status, path))
    return rows


def base_record_authors(base: str, components) -> dict[str, set[str]]:
    found = {}
    listed = _git("ls-tree", "-r", "--name-only", base, "--", "results").splitlines()
    for component in sorted(components):
        paths = [p for p in listed if record_component(p) == component]
        if not paths:
            continue
        authors = _git("log", "--diff-filter=A", "--format=%ae", base, "--", *paths)
        found[component] = set(filter(None, authors.splitlines()))
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m decisionlift.results.ownership", description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args(argv)
    changes = changes_between(args.base, args.head)
    touched = {c for _, p in changes if (c := record_component(p))}
    authors = set(filter(None, _git("log", "--format=%ae", f"{args.base}..{args.head}").splitlines()))
    owned = owned_components(changes, base_record_authors(args.base, touched), authors)
    problems = ownership_problems(changes, owned)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    print(f"path ownership: {len(changes)} changed files; owned components {sorted(owned) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
