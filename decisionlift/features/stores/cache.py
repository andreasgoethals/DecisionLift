"""Transactional local response store; no network transport.

One SQLite file avoids millions of small files. Semantic keys deduplicate across row IDs;
the separate origins table retains every request provenance. Mock entries cannot be read
as real responses. Guarded in-flight reservations are prepared in decisionlift.features.extraction.extraction;
this storage module itself never sends requests.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager, nullcontext
from copy import copy
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Protocol
from uuid import uuid4

from decisionlift.core.utils.serialization import canonical_json, digest
from decisionlift.features.questions.requests import IntendedRequest


class FutureJevClient(Protocol):
    """Interface for guarded transports; actual live contracts still require a pilot."""

    def evaluate(self, request: IntendedRequest) -> dict: ...


class DisabledJevClient:
    def evaluate(self, request: IntendedRequest) -> dict:
        raise NotImplementedError("Real Jev calls are disabled in this workflow.")


def iter_verified_responses(db: sqlite3.Connection):
    """Stream input, settings and answer JSON across supported cache layouts."""
    from decisionlift.features.stores.compact import packed

    if not packed(db) and not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='responses'"
    ).fetchone():
        return
    yield from db.execute(
        "SELECT payload_json,settings_json,response_json FROM responses WHERE kind='verified_response'"
    )


class ResponseCache:
    def __init__(self, path: Path, dataset_id: str | None = None, *, compact_if_new: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.dataset_id = dataset_id
        with self._connect() as db:
            if compact_if_new:
                from decisionlift.features.stores.compact import initialize_empty

                initialize_empty(db)
            db.executescript("""
                CREATE TABLE IF NOT EXISTS dataset_identity (dataset_id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS responses (
                    request_key TEXT NOT NULL, kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL, settings_json TEXT NOT NULL,
                    response_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    PRIMARY KEY (request_key, kind));
                CREATE TABLE IF NOT EXISTS origins (
                    request_key TEXT NOT NULL, kind TEXT NOT NULL,
                    provenance_hash TEXT NOT NULL, provenance_json TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    PRIMARY KEY (request_key, kind, provenance_hash));
                CREATE TABLE IF NOT EXISTS failures (
                    event_id TEXT PRIMARY KEY, request_key TEXT NOT NULL,
                    payload_json TEXT NOT NULL, settings_json TEXT NOT NULL,
                    error_type TEXT NOT NULL, created_at TEXT NOT NULL);
            """)
            bound = db.execute("SELECT dataset_id FROM dataset_identity").fetchall()
            if dataset_id is not None:
                if bound and bound != [(dataset_id,)]:
                    raise ValueError("Cache belongs to a different dataset.")
                db.execute("INSERT OR IGNORE INTO dataset_identity VALUES (?)", (dataset_id,))
            elif bound:
                self.dataset_id = bound[0][0]

    @classmethod
    def for_dataset(cls, dataset_id: str):
        from decisionlift.core.utils.paths import dataset_cache_path

        return cls(dataset_cache_path(dataset_id), dataset_id=dataset_id)

    def _validate_dataset(self, request):
        if (
            self.dataset_id is not None
            and json.loads(request.provenance_json)["dataset_id"] != self.dataset_id
        ):
            raise ValueError("Request belongs to a different dataset.")

    _connection: sqlite3.Connection | None = None
    _mutex = None
    _entered = False

    def _open(self):
        return sqlite3.connect(self.path.resolve().as_uri(), timeout=30, uri=True)

    @contextmanager
    def serial_session(self):
        """Reuse one connection on a serial worker. Each operation still commits independently.

        Use only while holding the dataset lock. No transaction spans model inference.
        Other callers of this cache keep their own short-lived connections.
        """
        if self._connection is not None:
            raise RuntimeError("Cache sessions cannot nest")
        with closing(self._open()) as db:
            session = copy(self)
            session._connection = db
            yield session

    @contextmanager
    def threaded_session(self):
        """Share a connection across workers that take turns in short transactions.

        The caller owns the dataset lock and drains the worker pool before exit.
        Each operation still commits independently. No lock spans a model call.
        """
        if self._connection is not None:
            raise RuntimeError("Cache sessions cannot nest")
        if sqlite3.threadsafety == 0:
            raise RuntimeError("This SQLite build does not support threaded extraction")
        session = copy(self)
        session._mutex = RLock()
        with closing(sqlite3.connect(
            self.path.resolve().as_uri(), uri=True, timeout=30, check_same_thread=False,
        )) as db:
            session._connection = db
            yield session

    @contextmanager
    def _connect(self):
        if self._connection is None:
            with closing(self._open()) as db, db:
                yield db
            return
        with self._mutex or nullcontext():
            if self._entered or self._connection.in_transaction:
                raise RuntimeError("Cannot nest transactions in a cache session")
            self._entered = True
            try:
                with self._connection as db:
                    yield db
            finally:
                self._entered = False

    @staticmethod
    def _validate_kind(request: IntendedRequest, kind: str) -> None:
        if kind not in {"mock", "verified_response"}:
            raise ValueError("Unknown cache namespace.")
        settings = json.loads(request.settings_json)
        if kind == "verified_response" and (not settings["model"] or not settings["version"]):
            raise ValueError("Real response storage requires explicit model and version pins.")

    def _trace(self, db, request: IntendedRequest, kind: str) -> None:
        db.execute(
            "INSERT OR IGNORE INTO origins VALUES (?,?,?,?,?)",
            (
                request.cache_key,
                kind,
                digest(json.loads(request.provenance_json)),
                request.provenance_json,
                datetime.now(UTC).isoformat(),
            ),
        )

    def get(self, request: IntendedRequest, *, kind: str = "mock") -> dict | None:
        self._validate_dataset(request)
        self._validate_kind(request, kind)
        with self._connect() as db:
            row = db.execute(
                "SELECT response_json FROM responses WHERE request_key=? AND kind=?",
                (request.cache_key, kind),
            ).fetchone()
            if row is None:
                return None
            self._trace(db, request, kind)
            return json.loads(row[0])

    def put(self, request: IntendedRequest, response: dict, *, kind: str = "mock") -> None:
        self.put_many([(request, response)], kind=kind)

    def put_many(self, pairs, *, kind: str = "mock") -> None:
        """Publish a validated inference batch and all of its origins in one transaction."""
        rows = []
        for request, response in pairs:
            self._validate_dataset(request)
            self._validate_kind(request, kind)
            rows.append((request, canonical_json(response)))
        if not rows:
            return
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for request, encoded in rows:
                existing = db.execute(
                    "SELECT response_json FROM responses WHERE request_key=? AND kind=?",
                    (request.cache_key, kind),
                ).fetchone()
                if existing and existing[0] != encoded:
                    raise ValueError("Refusing to replace an existing identical request's response.")
                if existing is None:
                    db.execute(
                        "INSERT INTO responses VALUES (?,?,?,?,?,?)",
                        (
                            request.cache_key,
                            kind,
                            request.payload_json,
                            request.settings_json,
                            encoded,
                            datetime.now(UTC).isoformat(),
                        ),
                    )
                self._trace(db, request, kind)

    def get_many(self, requests, *, kind="verified_response", record_origins=False) -> dict:
        """Read a bounded batch without adding execution provenance during materialization.

        Extraction passes record_origins=True to record every reuse, including hits with
        different provenance for the same key. Materialization remains read-only.
        """
        requests = list(requests)
        for request in requests:
            self._validate_dataset(request)
            self._validate_kind(request, kind)
        keys = list(dict.fromkeys(request.cache_key for request in requests))
        found = {}
        with self._connect() as db:
            for start in range(0, len(keys), 500):
                batch = keys[start : start + 500]
                marks = ",".join("?" for _ in batch)
                found.update(
                    (key, json.loads(value))
                    for key, value in db.execute(
                        f"SELECT request_key,response_json FROM responses WHERE kind=? AND request_key IN ({marks})",
                        [kind, *batch],
                    )
                )
            if record_origins and found:
                for request in requests:
                    if request.cache_key in found:
                        self._trace(db, request, kind)
        return found

    def record_failure(self, request, error):
        """Persist attempt evidence without exception messages that could contain text/secrets."""
        self._validate_dataset(request)
        with self._connect() as db:
            db.execute(
                "INSERT INTO failures VALUES (?,?,?,?,?,?)",
                (
                    uuid4().hex,
                    request.cache_key,
                    request.payload_json,
                    request.settings_json,
                    type(error).__name__,
                    datetime.now(UTC).isoformat(),
                ),
            )
            self._trace(db, request, "verified_response")

    def failure_count(self, request):
        self._validate_dataset(request)
        with self._connect() as db:
            return db.execute(
                "SELECT COUNT(*) FROM failures WHERE request_key=?", (request.cache_key,)
            ).fetchone()[0]


def dry_run(request: IntendedRequest, cache: ResponseCache) -> dict:
    cached = cache.get(request)
    if cached is not None:
        return {"cache_hit": True, "response": cached}
    response = {"status": "mock_only", "sent": False, "probabilities": None}
    cache.put(request, response)
    return {"cache_hit": False, "response": response}
