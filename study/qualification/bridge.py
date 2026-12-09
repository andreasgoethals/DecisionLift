"""Recompute protocol and predictor identities at an archived commit; write a bridge record.

    python -m study.qualification.bridge --commit <sha> [--expect <evaluation identity>] [--write]

`git archive <sha>` is extracted into a temporary directory and the archived
`evaluation_identity` runs there in a separate interpreter whose working directory and
PYTHONPATH are the archive, so it imports the archived `decisionlift`, never the editable
install of this checkout (the child verifies the imported module path). Older commits lack
the projections, so the child only captures the digested body by replacing `digest` in the
archived acceptance module; this process then applies the current pure projections
(`acceptance.bridge_identities`) to that body, the archived catalogue and the archived
pyproject. The record is deterministic (no timestamps), so regenerating it reproduces the
same bytes. Review happens when a signed B0 acceptance cites the file and its checksum.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

from decisionlift.api import digest
from decisionlift.evaluations.common.acceptance import (
    BRIDGE_SCHEMA,
    PREDICTOR_SCHEMA,
    PROTOCOL_SCHEMA,
    bridge_checksum,
    bridge_identities,
)

BRIDGES = Path(__file__).with_name("bridges")
#: The study checkout that holds this tool (study/qualification/bridge.py).
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Runs inside the archive. Prints the captured body, the raw catalogue and the module path.
CHILD = r"""
import json
import decisionlift
from decisionlift.core.utils.serialization import canonical_json
from decisionlift.evaluations.common import acceptance

captured = []
real = acceptance.digest

def capture(value):
    captured.append(value)
    return real(value)
acceptance.digest = capture
identity = acceptance.evaluation_identity()
if len(captured) != 1:
    raise SystemExit(f"expected one digested body, captured {len(captured)}")
catalog = acceptance.load_yaml("B1/models")["models"]
print(json.dumps({
    "module": decisionlift.__file__,
    "identity": identity,
    "body": json.loads(canonical_json(captured[0])),
    "catalog": json.loads(canonical_json(catalog)),
}))
"""


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True,
                          text=True).stdout.strip()


def capture(commit: str) -> dict:
    """Body, catalogue and pyproject of `evaluation_identity` at `commit`."""
    full = _git("rev-parse", "--verify", f"{commit}^{{commit}}")
    with tempfile.TemporaryDirectory(prefix="decisionlift-bridge-") as temp:
        root = Path(temp) / "archive"
        root.mkdir()
        tarball = Path(temp) / "source.tar"
        _git("archive", "--format=tar", "-o", str(tarball), full)
        with tarfile.open(tarball) as archive:
            archive.extractall(root, filter="data")
        environment = {k: v for k, v in os.environ.items() if not k.startswith("DECISIONLIFT_")}
        environment["PYTHONPATH"] = str(root)
        result = subprocess.run([sys.executable, "-c", CHILD], cwd=root, env=environment,
                                check=True, capture_output=True, text=True)
        captured = json.loads(result.stdout.strip().splitlines()[-1])
        module = Path(captured["module"]).resolve()
        if root.resolve() not in module.parents:
            raise RuntimeError(f"The archived identity imported {module}, not the archive")
        with (root / "pyproject.toml").open("rb") as stream:
            captured["pyproject"] = tomllib.load(stream)
    if digest(captured["body"]) != captured["identity"]:
        raise RuntimeError("The captured body does not reproduce the archived evaluation identity")
    captured["commit"] = full
    return captured


def bridge_record(commit: str, *, expect: str | None = None) -> dict:
    captured = capture(commit)
    if expect is not None and captured["identity"] != expect:
        raise RuntimeError(f"{commit} has evaluation identity {captured['identity']}, not {expect}")
    body = captured["body"]
    identities = bridge_identities(body, captured["pyproject"], captured["catalog"])
    paper = list(body["features"]["B1"]["candidate_models"])
    native = list(body["native_models"])
    return {
        "schema": BRIDGE_SCHEMA,
        "evaluation_identity": captured["identity"],
        "source_commit": captured["commit"],
        "identity_definitions": {"protocol": PROTOCOL_SCHEMA, "predictor": PREDICTOR_SCHEMA},
        **identities,
        "roster_at_source": {
            "paper_predictors": paper,
            "native_text_systems": native,
            "registered_extensions": sorted(set(captured["catalog"]) - set(paper) - set(native)),
        },
        "generated_by": f"python -m study.qualification.bridge --commit {captured['commit']}",
    }


def bridge_path(record: dict) -> Path:
    return BRIDGES / f"evaluation_identity_{record['evaluation_identity']}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--expect", help="Fail unless the commit has this evaluation identity")
    parser.add_argument("--write", action="store_true", help="Write the record under bridges/")
    args = parser.parse_args()
    record = bridge_record(args.commit, expect=args.expect)
    text = json.dumps(record, indent=2, sort_keys=False) + "\n"
    if args.write:
        target = bridge_path(record)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
        print(json.dumps({"path": target.relative_to(REPO_ROOT).as_posix(),
                          "sha256": bridge_checksum(target)}))
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
