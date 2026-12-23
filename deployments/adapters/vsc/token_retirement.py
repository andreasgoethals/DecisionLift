"""Retire redundant token-count partitions after a completed, independently backed up merge.

The merged databases, original receipts, prepared tokens, counts and lock
files survive. A write requires an idle allocation and a manifest of independently
verified SHA-256 values for the merged databases. Unfinished groups stay in place.
"""

import hashlib
import json
import re
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

from decisionlift.core.utils import paths
from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256, write_json
from decisionlift.platform.vsc.maintenance import reject_links, require_idle_vsc


def _check_file(path):
    if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
            or any(path.parent.glob(path.name + "-*"))):
        raise ValueError(f"Unstable database or SQLite work files present: {path.name}")
    return path.stat()


def _verify_rows(part, merged, index, total, audit_id):
    """Check all columns including the actual prepared-token bytes, independent of stored hashes."""
    def uri(path):
        return path.resolve().as_uri() + "?mode=ro&immutable=1"

    with closing(sqlite3.connect(uri(part), uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("ATTACH DATABASE ? AS full_db", (uri(merged),))
        db.execute("PRAGMA full_db.cache_size=-196608")
        db.execute("PRAGMA full_db.mmap_size=1073741824")
        if db.execute("PRAGMA main.quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"Corrupt shard {part.name}")
        tables = {r[0] for r in db.execute(
            "SELECT name FROM main.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        known = {"partition", "identity", "counts"}
        identity = db.execute("SELECT * FROM main.identity").fetchall()
        if (len(identity) != 1 or identity != db.execute("SELECT * FROM full_db.identity").fetchall()
                or hashlib.sha256(identity[0][1].encode("utf-8")).hexdigest() != audit_id
                or db.execute("SELECT * FROM main.partition").fetchall() != [(1, index, total)]):
            raise ValueError(f"Wrong partition or identity for {part.name}")
        recipe = json.loads(identity[0][1])
        if "audit_sequence_limit" in recipe.get("counter", {}):
            known.add("sequence_overflows")
        if tables not in (known, known | {"prepared_tokens"}):
            raise ValueError(f"Missing or unrecognised shard tables {tables}")
        result = {}
        for table, columns in (
            ("sequence_overflows", ["dataset_id", "input_no", "longest"]),
            ("counts", ["dataset_id", "input_no", "payload_sha256", "input_tokens"]),
            ("prepared_tokens", ["payload_sha256", "prepared_sha256", "content"]),
        ):
            if table not in tables:
                continue
            fields = db.execute(f"PRAGMA main.table_info({table})").fetchall()
            if [r[1] for r in fields] != columns:
                raise ValueError(f"Unexpected columns in {part.name}")
            match = " AND ".join(f"m.{col} IS p.{col}" for col in columns)
            if db.execute(f"SELECT 1 FROM main.{table} p WHERE NOT EXISTS "
                          f"(SELECT 1 FROM full_db.{table} m WHERE {match}) LIMIT 1").fetchone():
                raise ValueError(f"Unmerged {table} records in {part.name}")
            result[table] = db.execute(f"SELECT COUNT(*) FROM main.{table}").fetchone()[0]
        return result


def inspect_group(merged, backup_sha, receipts, total=10, *, local_copy=None):
    if not re.fullmatch(r"[a-z0-9_]+_[0-9a-f]{64}\.sqlite3", merged.name):
        raise ValueError("Invalid token audit filename")
    _check_file(merged)
    if file_sha256(merged) != backup_sha:
        raise ValueError(f"Independent recovery copy mismatch for {merged.name}")
    with closing(sqlite3.connect(merged.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"Corrupt merged file {merged.name}")
        expected = db.execute("SELECT COUNT(*) FROM counts").fetchone()[0]
        recipe = json.loads(db.execute("SELECT recipe_json FROM identity WHERE id=1").fetchone()[0])
        sequences = "audit_sequence_limit" in recipe.get("counter", {})
        has_lengths = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sequence_overflows'")
        if bool(has_lengths.fetchone()) != sequences:
            raise ValueError("Merged database disagrees with sequence overflow policy")
        if sequences:
            expected_lengths = db.execute("SELECT COUNT(*) FROM sequence_overflows").fetchone()[0]
    audit_id = merged.stem.rsplit("_", 1)[1]
    provider = merged.stem.rsplit("_", 1)[0]
    final_path = reject_links(receipts.parent / f"tokens_{provider}_{audit_id[:12]}.json")
    final = json.loads(final_path.read_text(encoding="utf-8"))
    if (final.get("status") != "counted_all_inputs" or final.get("provider") != provider
            or final.get("audit_id") != audit_id or final.get("unique_inputs") != expected):
        raise ValueError(f"Missing or incomplete final merge receipt for {provider}")
    reference = merged
    if local_copy is not None:
        import shutil

        with merged.open("rb") as source, local_copy.open("xb") as target:
            shutil.copyfileobj(source, target, 4 << 20)
        if file_sha256(local_copy) != backup_sha:
            raise ValueError("Local verification copy differs")
        reference = local_copy
    result = []
    for index in range(total):
        stem = f"{merged.stem}_part{index:02d}of{total:02d}"
        part = merged.parent / "shards" / (stem + ".sqlite3")
        size = _check_file(part).st_size
        receipt = receipts / (stem + ".json")
        if receipt.is_symlink():
            raise ValueError("Linked shard receipt")
        report = json.loads(receipt.read_text(encoding="utf-8"))
        if (report["status"] != "partition_complete_requires_merge" or report["index"] != index
                or report["shards"] != total or report["audit_id"] != audit_id
                or report["database_sha256"] != file_sha256(part)):
            raise ValueError(f"Shard receipt mismatch for {part.name}")
        checked = _verify_rows(part, reference, index, total, audit_id)
        result.append(dict(name=part.name, sha256=report["database_sha256"], size=size, **checked))
    if not expected or sum(r["counts"] for r in result) != expected:
        raise ValueError(f"Incomplete merge for {merged.name}")
    if sequences and sum(r["sequence_overflows"] for r in result) != expected_lengths:
        raise ValueError("Incomplete partition coverage of sequence overflows")
    return dict(name=merged.name, sha256=backup_sha, partitions=result)


def _retire(merged, backup_sha, receipts, expected):
    """Check under the same locks as merge. Write evidence before removing any shard."""
    with ExitStack() as locks:
        locks.enter_context(file_lock(reject_links(merged.with_suffix(".lock")), timeout=0))
        shards = reject_links(merged.parent / "shards")
        for index in range(10):
            name = f"{merged.stem}_part{index:02d}of10.lock"
            locks.enter_context(file_lock(reject_links(shards / name), timeout=0))
        def snapshot(path):
            stat = _check_file(path)
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

        inspected = {p: snapshot(p) for p in (merged, *shards.glob(merged.stem + "_part*of10.sqlite3"))}
        with ExitStack() as temporary:
            copy = None
            if Path("/dev/shm").is_dir():
                import shutil
                from tempfile import TemporaryDirectory

                if shutil.disk_usage("/dev/shm").free > merged.stat().st_size * 2:
                    copy = Path(temporary.enter_context(TemporaryDirectory(dir="/dev/shm"))) / merged.name
            proof = inspect_group(merged, backup_sha, receipts, local_copy=copy)
        if proof != expected:
            raise ValueError(f"Different from verified preview: {merged.name}")
        require_idle_vsc(allow_current=True)
        record = reject_links(receipts.parent / "retired_partitions" / (digest(proof) + ".json"))
        if record.exists():
            raise FileExistsError("Check prior retirement evidence before resuming")
        record.parent.mkdir(parents=True, exist_ok=True)
        write_json(record, proof)
        if json.loads(record.read_text(encoding="utf-8")) != proof:
            raise ValueError("Cannot verify retirement inventory")
        archive = record.with_suffix("")
        archive.mkdir()
        # Moving the old completion markers lets a future same-recipe extraction
        # seed fresh shards from the merged store instead of rejecting an empty file.
        for item in proof["partitions"]:
            shard = reject_links(shards / item["name"])
            receipt = reject_links(receipts / (shard.stem + ".json"))
            original = receipt.read_bytes()
            if json.loads(original)["database_sha256"] != item["sha256"]:
                raise ValueError("Receipt changed during retirement")
            destination = archive / receipt.name
            receipt.rename(destination)
            if destination.read_bytes() != original:
                raise ValueError("Archived token partition receipt differs")
        for path, state in inspected.items():
            if snapshot(path) != state:
                raise ValueError("Database changed during retirement")
        for item in proof["partitions"]:
            shard = reject_links(shards / item["name"])
            if snapshot(shard) != inspected[shard]:
                raise ValueError("Partition changed during retirement")
            shard.unlink()
        return sum(item["size"] for item in proof["partitions"])


def main():
    """Only retire named, complete groups from durable PROJECT, one provider at a time."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-checksums", required=True, type=Path)
    parser.add_argument("--reviewed-preview", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--writers-stopped", action="store_true")
    args = parser.parse_args()
    if args.apply and (not args.writers_stopped or not args.reviewed_preview):
        parser.error("Retirement requires --writers-stopped and --reviewed-preview")
    base = reject_links(paths.token_audit_dir())
    backups = json.loads(args.backup_checksums.read_text(encoding="utf-8"))
    # Resolve the university DATA mount alias, never a project-side symlink.
    metadata = paths.manifests_dir("0").relative_to(paths.data_root())
    receipts = reject_links(paths.data_root().resolve() / metadata / "before_extraction" / "token_shards")
    if not backups or any(Path(name).name != name or not re.fullmatch(r"[a-z0-9_]+_[0-9a-f]{64}\.sqlite3", name)
                          for name in backups):
        raise ValueError("Expected checksums of the independently verified merged databases")
    if not args.apply:
        print(json.dumps([inspect_group(base / name, sha, receipts) for name, sha in backups.items()]))
        return
    durable = paths.durable_project_override()
    if durable is None or base != durable / paths.PROJECT_NAME / "output/general/0/results/token_audit":
        raise ValueError("Only durable PROJECT token partitions may be retired")
    require_idle_vsc(allow_current=True)
    records = json.loads(args.reviewed_preview.read_text(encoding="utf-8"))
    preview = {row["name"]: row for row in records}
    if len(records) != len(preview) or set(preview) != set(backups):
        raise ValueError("Backup file list differs from reviewed preview")
    for name, sha in backups.items():
        retired = _retire(base / name, sha, receipts, preview[name])
        print(json.dumps({"merged": name, "retired_bytes": retired}), flush=True)


if __name__ == "__main__":
    main()
