"""SQLite-backed world-state store with immutable revisions.

Analyses normally remain self-contained v3 envelopes, but the long-term
Metron world-state engine needs durable identity, revision history, and
user corrections that preserve the original evidence. This store keeps every
revision as an immutable JSON snapshot while tracking which revision is
current. It uses the standard library SQLite module so the deployment remains
single-node and dependency-light.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .config import data_directory, require_safe_identifier

STORE_SCHEMA_VERSION = 2


class WorldStoreError(RuntimeError):
    """Base error for world-state persistence."""


class WorldNotFound(WorldStoreError):
    """The requested analysis or revision does not exist."""


class WorldConflict(WorldStoreError):
    """The requested world-state mutation conflicts with existing state."""


def world_database_path() -> Path:
    override = os.environ.get("METRON_WORLD_DB")
    if override:
        path = Path(override)
    else:
        path = data_directory() / "worlds.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class WorldStore:
    """Thread-safe SQLite store for result envelopes and their revisions."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else world_database_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._connection = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None
        )
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    current_revision INTEGER NOT NULL,
                    source TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    analysis_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    reason TEXT NOT NULL,
                    parent_revision INTEGER,
                    result TEXT NOT NULL,
                    changes TEXT NOT NULL DEFAULT '[]',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (analysis_id, revision),
                    FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS revisions_analysis_idx
                    ON revisions(analysis_id, revision);
                CREATE TABLE IF NOT EXISTS store_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entities (
                    canonical_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    label TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS entity_aliases (
                    alias_norm TEXT PRIMARY KEY,
                    alias TEXT NOT NULL,
                    canonical_id TEXT NOT NULL,
                    source TEXT,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (canonical_id) REFERENCES entities(canonical_id)
                        ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS world_entity_links (
                    analysis_id TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    canonical_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (analysis_id, entity_id),
                    FOREIGN KEY (analysis_id) REFERENCES analyses(analysis_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (canonical_id) REFERENCES entities(canonical_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS entity_aliases_canonical_idx
                    ON entity_aliases(canonical_id);
                CREATE INDEX IF NOT EXISTS world_entity_links_analysis_idx
                    ON world_entity_links(analysis_id);
                """
            )
            self._migrate()

    def _migrate(self) -> None:
        """Apply idempotent store-schema migrations and record the version.

        Envelope JSON schemas (v3) are immutable; migrations only add SQLite
        tables/indexes and metadata, so existing world revisions remain valid.
        """
        with self._lock:
            row = self._connection.execute(
                "SELECT value FROM store_meta WHERE key = 'schema_version'"
            ).fetchone()
            current = int(row["value"]) if row is not None else 1
            if current < 2:
                # Tables above are created with IF NOT EXISTS; future migrations
                # should add explicit ALTER/UPDATE steps keyed by this version.
                self._connection.execute(
                    "INSERT INTO store_meta(key, value) VALUES ('schema_version', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(STORE_SCHEMA_VERSION),),
                )
            self._connection.execute(f"PRAGMA user_version={STORE_SCHEMA_VERSION}")

    @property
    def schema_version(self) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT value FROM store_meta WHERE key = 'schema_version'"
            ).fetchone()
        return int(row["value"]) if row is not None else STORE_SCHEMA_VERSION

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def _validate_result(self, analysis_id: str, result: Any) -> dict[str, Any]:
        def check_finite(value: Any) -> None:
            if isinstance(value, bool) or value is None or isinstance(value, str):
                return
            if isinstance(value, (int, float)):
                if not math.isfinite(float(value)):
                    raise WorldStoreError("result contains a non-finite number")
                return
            if isinstance(value, list):
                for item in value:
                    check_finite(item)
                return
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise WorldStoreError("result object keys must be strings")
                    check_finite(item)
                return
            raise WorldStoreError("result contains a non-JSON-serializable value")

        check_finite(result)
        if not isinstance(result, dict):
            raise WorldStoreError("result must be a JSON object")
        if result.get("schema_version") != 3:
            raise WorldStoreError("world store accepts v3 result envelopes only")
        if not isinstance(result.get("world_model"), dict):
            raise WorldStoreError("result must contain a world_model object")
        result_id = result.get("analysis_id")
        if not isinstance(result_id, str) or not result_id.strip():
            raise WorldStoreError("result analysis_id must be a non-empty string")
        if result_id != analysis_id:
            raise WorldConflict(
                f"result analysis_id {result_id!r} does not match world {analysis_id!r}"
            )
        return result

    def save_analysis(
        self,
        analysis_id: str,
        result: dict[str, Any],
        *,
        reason: str = "initial",
        metadata: dict[str, Any] | None = None,
        changes: list[dict[str, Any]] | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        require_safe_identifier(analysis_id, "analysis_id")
        self._validate_result(analysis_id, result)
        metadata = dict(metadata or {})
        changes = list(changes or [])
        now = time.time()
        result_text = json.dumps(result, separators=(",", ":"))
        metadata_text = json.dumps(metadata, separators=(",", ":"), default=str)
        changes_text = json.dumps(changes, separators=(",", ":"), default=str)
        with self._lock:
            # One explicit transaction: the analyses row and its new revision
            # must land together, or current_revision would point at a
            # missing revision and the world would be permanently unreadable.
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                row = self._connection.execute(
                    "SELECT current_revision, source FROM analyses WHERE analysis_id = ?",
                    (analysis_id,),
                ).fetchone()
                if row is None:
                    revision = 0
                    parent = None
                    self._connection.execute(
                        "INSERT INTO analyses(analysis_id, created_at, updated_at, current_revision, source, metadata) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (analysis_id, now, now, revision, source, metadata_text),
                    )
                else:
                    revision = int(row["current_revision"]) + 1
                    parent = int(row["current_revision"])
                    self._connection.execute(
                        "UPDATE analyses SET updated_at = ?, current_revision = ?, "
                        "source = COALESCE(?, source), metadata = ? WHERE analysis_id = ?",
                        (now, revision, source, metadata_text, analysis_id),
                    )
                self._connection.execute(
                    "INSERT INTO revisions(analysis_id, revision, created_at, reason, parent_revision, "
                    "result, changes, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        analysis_id, revision, now, reason, parent,
                        result_text, changes_text, metadata_text,
                    ),
                )
                self._connection.execute("COMMIT")
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
        return self.get_revision(analysis_id, revision, include_result=True)

    def _row_to_revision(self, row: sqlite3.Row, *, include_result: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "analysis_id": row["analysis_id"],
            "revision": int(row["revision"]),
            "created_at": float(row["created_at"]),
            "reason": row["reason"],
            "parent_revision": row["parent_revision"],
            "changes": json.loads(row["changes"] or "[]"),
            "metadata": json.loads(row["metadata"] or "{}"),
        }
        if include_result:
            payload["result"] = json.loads(row["result"])
        return payload

    def get_analysis(self, analysis_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT analysis_id, created_at, updated_at, current_revision, source, metadata "
                "FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
            if row is None:
                raise WorldNotFound(f"unknown world {analysis_id!r}")
            revision_row = self._connection.execute(
                "SELECT * FROM revisions WHERE analysis_id = ? AND revision = ?",
                (analysis_id, int(row["current_revision"])),
            ).fetchone()
            count_row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM revisions WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        if revision_row is None:
            raise WorldConflict(f"world {analysis_id!r} has no current revision")
        latest = self._row_to_revision(revision_row, include_result=True)
        return {
            "schema_version": 1,
            "analysis_id": analysis_id,
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "current_revision": int(row["current_revision"]),
            "revision_count": int(count_row["count"]) if count_row else 0,
            "source": row["source"],
            "metadata": json.loads(row["metadata"] or "{}"),
            "changes": latest["changes"],
            "reason": latest["reason"],
            "result": latest["result"],
        }

    def get_revision(
        self, analysis_id: str, revision: int, *, include_result: bool = True
    ) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM revisions WHERE analysis_id = ? AND revision = ?",
                (analysis_id, int(revision)),
            ).fetchone()
        if row is None:
            raise WorldNotFound(f"unknown revision {revision} for world {analysis_id!r}")
        payload = self._row_to_revision(row, include_result=include_result)
        if include_result:
            payload["schema_version"] = 1
        return payload

    def list_analyses(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT analysis_id, created_at, updated_at, current_revision, source, metadata "
                "FROM analyses ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                revision_row = self._connection.execute(
                    "SELECT result FROM revisions WHERE analysis_id = ? AND revision = ?",
                    (row["analysis_id"], int(row["current_revision"])),
                ).fetchone()
                summary: dict[str, Any] = {
                    "analysis_id": row["analysis_id"],
                    "created_at": float(row["created_at"]),
                    "updated_at": float(row["updated_at"]),
                    "current_revision": int(row["current_revision"]),
                    "source": row["source"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                }
                if revision_row is not None:
                    result = json.loads(revision_row["result"])
                    world = result.get("world_model", {})
                    summary["counts"] = {
                        "observations": len(world.get("observations", [])),
                        "entities": len(world.get("entities", [])),
                        "measurements": len(world.get("measurements", [])),
                        "events": len(world.get("event_hypotheses", [])),
                        "relationships": len(world.get("relationships", [])),
                    }
                results.append(summary)
        return results

    # ------------------------------------------------------------------
    # Entity-resolution catalog and cross-world links.
    # ------------------------------------------------------------------
    def delete_analysis(self, analysis_id: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,)
            )
        return cursor.rowcount > 0


__all__ = [
    "STORE_SCHEMA_VERSION",
    "WorldConflict",
    "WorldNotFound",
    "WorldStore",
    "WorldStoreError",
    "world_database_path",
]
