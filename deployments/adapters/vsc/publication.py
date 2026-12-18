"""Resolve result conflicts only by a reviewed pair of full hashes."""

import json
import re
import sqlite3
from contextlib import ExitStack, closing
from itertools import zip_longest
from pathlib import Path

from decisionlift.core.utils.locking import file_lock
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.platform.vsc.maintenance import reject_links


def equivalent_snapshots(left, right):
    """Compare closed snapshots, ignoring page allocation and backup counters.

    Logical comparison is a fallback for repacked ordinary tables. Keep ambiguous
    schemas, virtual tables and unrecognised database formats for manual review.
    """
    from decisionlift.platform.vsc.scratch_stage import _backup_page_identity

    if _backup_page_identity(left) == _backup_page_identity(right):
        return True
    with ExitStack() as stack:
        def open_copy(path):
            con = stack.enter_context(closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)))
            con.execute("PRAGMA trusted_schema=OFF")
            con.execute("PRAGMA query_only=ON")
            return con

        def same(query):
            return all(a == b for a, b in zip_longest(first.execute(query), second.execute(query)))

        try:
            first, second = open_copy(left), open_copy(right)
            if not all(same("PRAGMA " + field) for field in ("user_version", "application_id", "encoding")):
                return False
            if not same("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"):
                return False
            for schema, name, kind, _, without_rowid, _ in first.execute("PRAGMA table_list"):
                if schema != "main" or name == "sqlite_schema":
                    continue
                if kind != "table":
                    return False
                table = '"' + name.replace('"', '""') + '"'
                info = list(first.execute(f"PRAGMA table_xinfo({table})"))
                if not info or any(col[6] for col in info):
                    return False
                if without_rowid:
                    order = ",".join(str(col[0] + 1) for col in sorted(info, key=lambda x: x[5]) if col[5])
                    select = "*"
                else:
                    if any(col[1].casefold() == "_rowid_" for col in info):
                        return False
                    select, order = "_rowid_, *", "1"
                types = ", ".join('typeof("' + col[1].replace('"', '""') + '")' for col in info)
                if not same(f"SELECT {select}, {types} FROM {table} ORDER BY {order}"):
                    return False
            return sqlite3.sqlite_version_info >= (3, 37, 0)
        except (sqlite3.Error, UnicodeError):
            return False


def promote(runtime, name, *, current, incoming):
    """Keep the former result under its hash and promote a matching reviewed side copy."""
    from decisionlift.platform.vsc import scratch_stage as stage
    from decisionlift.platform.vsc.scratch_capacity import require_runtime_idle
    from decisionlift.platform.vsc.transfer import _publish_file

    path = Path(name)
    if (path.is_absolute() or path.drive or ".." in path.parts or path.as_posix() != name
            or path.parts[:1] != ("output",) or "results" not in path.parts[1:-1]
            or "evaluation" in path.parts or "__vsc_" in name or ":" in name
            or any(part.startswith(".") for part in path.parts)
            or not all(re.fullmatch("[a-f0-9]{64}", s or "") for s in (current, incoming))
            or current == incoming):
        raise ValueError("Expected a relative result path and two distinct full SHA-256 values")
    durable, work = stage.roots(runtime)
    require_runtime_idle(runtime)
    lock = reject_links(durable / ".publication-locks" / (digest(name) + ".lock"))
    with stage.workspace_lease(work, shared=False), file_lock(lock, timeout=stage.LOCK_WAIT_SECONDS):
        marker = json.loads(reject_links(work / stage.MARKER).read_bytes())
        if marker["durable_root"] != str(durable) or marker["runtime"] != runtime:
            raise ValueError("Workspace and durable destination do not match")
        dest = reject_links(durable / path)
        side = reject_links(dest.with_name(f"{dest.stem}__vsc_{incoming[:12]}{dest.suffix}"))
        source = reject_links(work / path)
        if file_sha256(dest) != current or file_sha256(side) != incoming:
            raise ValueError("Reviewed result changed")
        if source.suffix == ".sqlite3":
            if any(Path(str(p) + suffix).exists() for p in (dest, source, side)
                   for suffix in ("-wal", "-shm", "-journal")) or not equivalent_snapshots(source, side):
                raise ValueError("SQLite result is active or differs from the reviewed snapshot")
        elif file_sha256(source) != incoming:
            raise ValueError("Workspace result changed since review")
        history = reject_links(durable / ".publication-history" / current / path)
        if history.exists() and file_sha256(history) != current:
            raise ValueError("Existing archived result differs")
        _publish_file(dest, history)
        if file_sha256(history) != current or file_sha256(dest) != current or file_sha256(side) != incoming:
            raise ValueError("Result changed during promotion")
        side.replace(dest)
        return {"result": name, "previous_sha256": current, "sha256": incoming}
