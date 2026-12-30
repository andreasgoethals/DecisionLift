"""Compact extraction timings, separate from immutable responses and feature identities.

Default runs store a SQLite journal with large outputs and a summary with manifests.
An activated hosted campaign keeps both together in its local workspace. Durations use
a monotonic clock and include input preparation. Cache hits have no inference duration.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from threading import Lock
from uuid import uuid4

from decisionlift.core.utils import paths
from decisionlift.core.utils.serialization import canonical_json, write_json


class TimingJournal:
    def __init__(self, name, *, phase="feature_creation", run_id=None, context=None, resume=False, workspace=None,
                 recover=False):
        if recover and not resume:
            raise ValueError("Rollback recovery requires a locked, resumable timing journal")
        if resume and not run_id:
            raise ValueError("A resumed journal requires a fixed run ID")
        self.phase = paths.phase_name(phase)
        self.run_id = paths.output_component(run_id or uuid4().hex)
        self.name = paths.output_component(name)
        from decisionlift.core.platform import job_context

        self.context = {**job_context(), **(context or {})}
        self._pending, self._lock = [], Lock()
        folder = (workspace / self.phase if workspace is not None
                  else paths.large_outputs_dir() / paths.result_relative(self.phase) / "timings")
        self.path = paths.require_project_output(folder / f"{self.name}_{self.run_id}.sqlite3")
        self._local_summary = workspace is not None
        self._after = self._resume_offset(recover=recover) if resume else None

    @property
    def _manifest(self):
        if self._local_summary:
            return self.path.with_suffix(".json")
        return paths.manifests_dir(self.phase) / "timings" / f"{self.name}_{self.run_id}.json"

    def _metadata(self):
        return dict(schema="jevpfn.timing.v1", name=self.name, run_id=self.run_id,
                    phase=self.phase, context=self.context)

    def _resume_offset(self, *, recover):
        """One locked writer can extend an existing journal across dispatches."""
        if self.path.is_symlink() or self._manifest.is_symlink():
            raise ValueError("Expected unlinked timing evidence")
        if not self.path.exists():
            if self._manifest.exists():
                raise ValueError("Restore the missing timing journal before resuming")
            return 0
        if recover:
            from decisionlift.core.utils.locking import recover_rollback

            recover_rollback(self.path)
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            meta = db.execute("SELECT value FROM metadata WHERE key='run'").fetchone()
            if not meta or json.loads(meta[0]) != self._metadata():
                raise ValueError("Timing journal identity differs from this run")
            n, offset = db.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM measurements").fetchone()
            if n != offset:
                raise ValueError("Restore the complete timing journal before resuming")
        if self._manifest.exists():
            old = json.loads(self._manifest.read_bytes())
            if (any(old[k] != v for k, v in self._metadata().items() if k != "phase")
                    or sum(stage["observations"] for stage in old["stages"]) > offset):
                raise ValueError("Restore the timing journal matching its summary")
        return offset

    def record(
        self,
        stage,
        *,
        seconds=None,
        dataset_id=None,
        item_keys=(),
        items=1,
        error_type=None,
        cuda_synchronized=False,
    ):
        if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
            raise ValueError("Timing seconds must be finite and nonnegative")
        if type(items) is not int or items < 0:
            raise ValueError("Timing item count must be a nonnegative integer")
        row = (
            datetime.now(UTC).isoformat(),
            stage,
            dataset_id,
            canonical_json(list(item_keys)),
            items,
            seconds,
            error_type,
            int(cuda_synchronized),
        )
        with self._lock:
            self._pending.append(row)
            # Keep each inference batch's replay membership before starting the
            # next batch. Persist paid request timings in the external workspace
            # before returning to the worker. Cache hits may remain buffered.
            if (len(self._pending) >= 64 or error_type is not None
                    or (self._local_summary and stage == "api_request")
                    or stage in {"model_loading", "decision_inference"}):
                self._flush()

    def _flush(self):
        if not self._pending:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=120)) as db, db:
            # Default DELETE journalling and FULL synchronization work on shared storage.
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('run', ?)",
                       (canonical_json(self._metadata()),))
            db.execute("""CREATE TABLE IF NOT EXISTS measurements (
                id INTEGER PRIMARY KEY, created_utc TEXT NOT NULL, stage TEXT NOT NULL,
                dataset_id TEXT, item_keys_json TEXT NOT NULL, items INTEGER NOT NULL,
                seconds REAL, error_type TEXT, cuda_synchronized INTEGER NOT NULL)""")
            db.executemany(
                "INSERT INTO measurements VALUES (NULL,?,?,?,?,?,?,?,?)",
                self._pending,
            )
        self._pending.clear()

    @contextmanager
    def measure(self, stage, *, synchronize=None, **context):
        if synchronize is not None:
            synchronize()
        started = time.perf_counter()
        error_type, synchronized = None, False
        try:
            yield
            if synchronize is not None:
                synchronize()
                synchronized = True
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            self.record(
                stage,
                seconds=time.perf_counter() - started,
                error_type=error_type,
                cuda_synchronized=synchronized,
                **context,
            )

    def summary(self, *, dataset_id=None, after_id=0):
        with self._lock:
            self._flush()
        rows = []
        if self.path.exists():
            with closing(
                sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
            ) as db:
                rows = db.execute(
                    """SELECT stage,dataset_id,COUNT(*),SUM(items),COUNT(seconds),
                        SUM(seconds),MIN(seconds),MAX(seconds),
                        SUM(error_type IS NOT NULL),SUM(cuda_synchronized)
                        FROM measurements WHERE id>? AND (? IS NULL OR dataset_id=?)
                        GROUP BY stage,dataset_id ORDER BY stage,dataset_id""",
                    (after_id, dataset_id, dataset_id),
                ).fetchall()
        return {
            "schema": "jevpfn.timing.v1",
            "run_id": self.run_id,
            "name": self.name,
            "context": self.context,
            "database": str(self.path),
            "clock": "monotonic_wall_seconds",
            "latency_scope": "client_or_encoder_batch_including_input_preparation",
            "cache_reuse_is_not_inference": True,
            "stages": [
                dict(
                    stage=stage,
                    dataset_id=dataset,
                    observations=n,
                    items=items,
                    timed_observations=timed,
                    wall_seconds=total,
                    mean_seconds_per_observation=total / timed if timed else None,
                    min_seconds=low,
                    max_seconds=high,
                    failures=failed,
                    cuda_synchronized_observations=synced,
                )
                for stage, dataset, n, items, timed, total, low, high, failed, synced in rows
            ],
        }

    def write_summary(self):
        report = self.summary()
        # A stopped dispatch can end before a single observation is written.
        if self._after is None or self.path.exists():
            write_json(self._manifest, report)
        # Keep the durable summary cumulative. A dispatch log must only count
        # observations from this invocation, even after hundreds of restarts.
        if self._after is None:
            return report
        current = self.summary(after_id=self._after) if self._after else report
        # A replay can dispatch several batches through the same journal.
        previous = self._after
        self._after += sum(stage["observations"] for stage in current["stages"])
        return dict(current, after_measurement_id=previous)
