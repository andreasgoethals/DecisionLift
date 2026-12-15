"""Verify exactly the prepared inputs consumed by a B3 qualification fold."""

import argparse
import json
import sqlite3
from contextlib import closing

from decisionlift.core.registry import dataset as get_dataset


def verify(dataset_id: str, encoder_id: str, fold: int, kind: str) -> dict:
    dataset = get_dataset(dataset_id).load(allow_download=False)
    if kind == "tar":
        from decisionlift.models.encoders.tar import ENCODER_ID, validate_dataset

        if encoder_id != ENCODER_ID:
            raise ValueError("Unknown TAR encoder")
        return validate_dataset(dataset, fold_number=fold)
    if kind != "probe":
        raise ValueError("Unknown profile input")
    from decisionlift.evaluations.common.label_probe import verify_prepared
    from decisionlift.features.extraction.text_embeddings import (
        cache_path,
        encoder_config,
        validate_dataset,
    )

    encoder = encoder_config(encoder_id)
    validate_dataset(dataset, encoder)
    path = cache_path(dataset_id, encoder)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        (artifact,) = db.execute("SELECT value FROM metadata WHERE key='artifact_id'").fetchone()
    keys = verify_prepared(dataset, encoder, artifact, fold_number=fold)
    return {"dataset_id": dataset_id, "encoder": encoder_id, "fold": fold, "input": artifact,
            "verified_probe_keys": keys, "status": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("probe", "tar"))
    parser.add_argument("dataset")
    parser.add_argument("encoder")
    parser.add_argument("fold", type=int, choices=range(5))
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset, args.encoder, args.fold, args.kind)), flush=True)


if __name__ == "__main__":
    main()
