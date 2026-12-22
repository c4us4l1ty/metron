"""Persistent canonical knowledge store for Metron.

Extends the evidence work from a per-result projection to a single immutable-
revision, queryable SQLite substrate across video mechanics, Video Lab,
scientific domain analyses and analysis reports.  Each record stores the
common evidence record, derivation DAG, scientific claims and optional raw
result.  Nodes/edges and claims are also indexed in tables for cross-domain
queries and claim challenges/invalidation.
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

from metron_api.config import data_directory, require_safe_identifier
from metron_derivation import DerivationError, build_knowledge_artifacts
from metron_evidence import COMMON_EVIDENCE_CONTRACT, validate_common_evidence

KNOWLEDGE_SCHEMA_VERSION = 1


class KnowledgeStoreError(RuntimeError):
    """Invalid record, claim, or store operation."""


class KnowledgeNotFound(KnowledgeStoreError):
    """Requested knowledge record or claim does not exist."""


def knowledge_database_path() -> Path:
    override = os.environ.get("METRON_KNOWLEDGE_DB")
    path = Path(override) if override else data_directory() / "knowledge.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _check_finite(value: Any) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise KnowledgeStoreError("record contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_finite(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise KnowledgeStoreError("record object keys must be strings")
            _check_finite(item)
        return
    raise KnowledgeStoreError("record contains a non-JSON-serializable value")


def validate_claim(claim: Any, observation_ids: set[str]) -> bool:
    if not isinstance(claim, dict):
        raise KnowledgeStoreError("claim must be an object")
    for field in ("id", "statement", "status", "claim_type"):
        if not isinstance(claim.get(field), str) or not claim[field].strip():
            raise KnowledgeStoreError(f"claim requires non-empty {field}")
    for field in ("evidence_ids", "measurement_ids", "assumptions", "alternatives", "falsifiers", "validation"):
        if not isinstance(claim.get(field), list):
            raise KnowledgeStoreError(f"claim {claim['id']!r} field {field!r} must be a list")
    if not claim["evidence_ids"]:
        raise KnowledgeStoreError(f"claim {claim['id']!r} has no supporting evidence")
    unresolved = [item for item in claim["evidence_ids"] if item not in observation_ids]
    if unresolved:
        raise KnowledgeStoreError(f"claim {claim['id']!r} has unresolved evidence {unresolved[:5]}")
    return True


class KnowledgeStore:
    """Thread-safe SQLite store for canonical evidence, derivations and claims."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else knowledge_database_path()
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
                CREATE TABLE IF NOT EXISTS knowledge_records (
                    analysis_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    source_kind TEXT NOT NULL,
                    domain TEXT,
                    operation TEXT,
                    contract TEXT NOT NULL,
                    common_evidence TEXT NOT NULL,
                    derivation TEXT NOT NULL,
                    claims TEXT NOT NULL,
                    result TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS knowledge_claims (
                    claim_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    domain TEXT,
                    claim_type TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    status TEXT NOT NULL,
                    challenged INTEGER NOT NULL DEFAULT 0,
                    payload TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES knowledge_records(analysis_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS knowledge_claims_analysis_idx
                    ON knowledge_claims(analysis_id);
                CREATE INDEX IF NOT EXISTS knowledge_claims_status_idx
                    ON knowledge_claims(status, domain);
                CREATE TABLE IF NOT EXISTS knowledge_derivation_nodes (
                    analysis_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    operation TEXT,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (analysis_id, node_id),
                    FOREIGN KEY (analysis_id) REFERENCES knowledge_records(analysis_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS knowledge_nodes_kind_idx
                    ON knowledge_derivation_nodes(kind, analysis_id);
                CREATE TABLE IF NOT EXISTS knowledge_derivation_edges (
                    analysis_id TEXT NOT NULL,
                    edge_index INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation TEXT,
                    PRIMARY KEY (analysis_id, edge_index),
                    FOREIGN KEY (analysis_id) REFERENCES knowledge_records(analysis_id)
                        ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS knowledge_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            self._connection.execute(
                "INSERT INTO knowledge_meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(KNOWLEDGE_SCHEMA_VERSION),),
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass

    def _observation_ids(self, common: dict[str, Any]) -> set[str]:
        ids = {
            str(item["id"])
            for item in common.get("observations", [])
            if isinstance(item, dict) and item.get("id")
        }
        ref = common.get("observations_ref") or {}
        if isinstance(ref, dict) and isinstance(ref.get("observation_ids"), list):
            ids.update(str(item) for item in ref["observation_ids"] if isinstance(item, str))
        # Calibration ids are citable evidence alongside observations (v3
        # measurements cite e.g. "user-scale-reference").
        for calibration in common.get("calibrations", []) or []:
            if isinstance(calibration, dict) and calibration.get("id"):
                ids.add(str(calibration["id"]))
        return ids

    def _claim_primary_key(self, claim_id: str) -> str | None:
        """Resolve a claim id to its stored primary key.

        Primary keys are scoped as ``{analysis_id}:{claim_id}`` so identical
        claim ids from different analyses never collide; payload ids stay
        unscoped for compatibility.
        """
        with self._lock:
            row = self._connection.execute(
                "SELECT claim_id FROM knowledge_claims "
                "WHERE claim_id = ? "
                "OR (length(claim_id) > length(?) AND "
                "    substr(claim_id, length(claim_id) - length(?) + 1) = ?) "
                "ORDER BY claim_id = ? DESC LIMIT 1",
                (claim_id, claim_id, claim_id, claim_id, claim_id),
            ).fetchone()
        return str(row["claim_id"]) if row is not None else None

    def save_result(
        self,
        result: dict[str, Any],
        *,
        analysis_id: str | None = None,
        common_evidence: dict[str, Any] | None = None,
        derivation: dict[str, Any] | None = None,
        claims: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        include_raw_result: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(result, dict):
            raise KnowledgeStoreError("result must be a JSON object")
        _check_finite(result)
        identifier = str(analysis_id or result.get("analysis_id") or "").strip()
        if not identifier:
            raise KnowledgeStoreError("result requires analysis_id for knowledge persistence")
        require_safe_identifier(identifier, "analysis_id")
        if common_evidence is None or derivation is None or claims is None:
            try:
                artifacts = build_knowledge_artifacts(result)
            except (ValueError, DerivationError) as error:
                raise KnowledgeStoreError(str(error)) from error
            common = common_evidence or artifacts["common_evidence"]
            dag = derivation or artifacts["derivation"]
            claim_list = claims if claims is not None else artifacts["claims"]
        else:
            common = common_evidence
            dag = derivation
            claim_list = claims
        if not isinstance(common, dict) or not isinstance(dag, dict) or not isinstance(claim_list, list):
            raise KnowledgeStoreError("common_evidence, derivation and claims have invalid shapes")
        try:
            validate_common_evidence(common)
        except ValueError as error:
            raise KnowledgeStoreError(f"common evidence is invalid: {error}") from error
        observation_ids = self._observation_ids(common)
        claim_ids: set[str] = set()
        for claim in claim_list:
            try:
                validate_claim(claim, observation_ids)
            except KnowledgeStoreError:
                raise
            if claim["id"] in claim_ids:
                raise KnowledgeStoreError(f"duplicate claim id {claim['id']!r}")
            claim_ids.add(claim["id"])
        common["contract"] = COMMON_EVIDENCE_CONTRACT
        now = time.time()
        metadata = dict(metadata or {})
        with self._lock:
            existing = self._connection.execute(
                "SELECT revision, created_at FROM knowledge_records WHERE analysis_id = ?",
                (identifier,),
            ).fetchone()
            if existing is None:
                revision = 0
                created_at = now
                self._connection.execute(
                    "INSERT INTO knowledge_records(analysis_id, revision, created_at, updated_at, source_kind, domain, operation, contract, common_evidence, derivation, claims, result, metadata) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        identifier, revision, created_at, now,
                        str(common.get("source_kind") or "unknown"),
                        common.get("domain"), common.get("operation"), COMMON_EVIDENCE_CONTRACT,
                        json.dumps(common, separators=(",", ":")),
                        json.dumps(dag, separators=(",", ":")),
                        json.dumps(claim_list, separators=(",", ":")),
                        json.dumps(result, separators=(",", ":")) if include_raw_result else None,
                        json.dumps(metadata, separators=(",", ":")),
                    ),
                )
            else:
                revision = int(existing["revision"]) + 1
                created_at = float(existing["created_at"])
                self._connection.execute(
                    "UPDATE knowledge_records SET revision = ?, updated_at = ?, source_kind = ?, domain = ?, operation = ?, contract = ?, "
                    "common_evidence = ?, derivation = ?, claims = ?, result = ?, metadata = ? WHERE analysis_id = ?",
                    (
                        revision, now,
                        str(common.get("source_kind") or "unknown"),
                        common.get("domain"), common.get("operation"), COMMON_EVIDENCE_CONTRACT,
                        json.dumps(common, separators=(",", ":")),
                        json.dumps(dag, separators=(",", ":")),
                        json.dumps(claim_list, separators=(",", ":")),
                        json.dumps(result, separators=(",", ":")) if include_raw_result else None,
                        json.dumps(metadata, separators=(",", ":")),
                        identifier,
                    ),
                )
                self._connection.execute(
                    "DELETE FROM knowledge_claims WHERE analysis_id = ?", (identifier,)
                )
                self._connection.execute(
                    "DELETE FROM knowledge_derivation_nodes WHERE analysis_id = ?", (identifier,)
                )
                self._connection.execute(
                    "DELETE FROM knowledge_derivation_edges WHERE analysis_id = ?", (identifier,)
                )
            for claim in claim_list:
                self._connection.execute(
                    "INSERT INTO knowledge_claims(claim_id, analysis_id, domain, claim_type, statement, status, challenged, payload, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        # Scoped primary key: claim ids are stable strings like
                        # "claim-ballistic-consistency" and would collide
                        # across analyses; payload ids stay unscoped.
                        f"{identifier}:{claim['id']}", identifier, common.get("domain"),
                        claim.get("claim_type", "claim"),
                        claim["statement"], claim["status"], 1 if claim.get("challenges") else 0,
                        json.dumps(claim, separators=(",", ":")), now, now,
                    ),
                )
            for node in dag.get("nodes", []):
                if not isinstance(node, dict):
                    continue
                self._connection.execute(
                    "INSERT INTO knowledge_derivation_nodes(analysis_id, node_id, kind, operation, payload) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        identifier, str(node.get("id")), str(node.get("kind") or "node"),
                        node.get("operation"), json.dumps(node, separators=(",", ":")),
                    ),
                )
            for index, edge in enumerate(dag.get("edges", [])):
                if not isinstance(edge, dict):
                    continue
                self._connection.execute(
                    "INSERT INTO knowledge_derivation_edges(analysis_id, edge_index, source, target, relation) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (identifier, index, str(edge.get("from")), str(edge.get("to")), edge.get("relation")),
                )
        return self.get_record(identifier)

    def _row_to_record(self, row: sqlite3.Row, *, include_result: bool = False) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema_version": 1,
            "analysis_id": row["analysis_id"],
            "revision": int(row["revision"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "source_kind": row["source_kind"],
            "domain": row["domain"],
            "operation": row["operation"],
            "contract": row["contract"],
            "common_evidence": json.loads(row["common_evidence"]),
            "derivation": json.loads(row["derivation"]),
            "claims": json.loads(row["claims"]),
            "metadata": json.loads(row["metadata"] or "{}"),
        }
        if include_result:
            record["result"] = json.loads(row["result"]) if row["result"] else None
        return record

    def get_record(self, analysis_id: str, *, include_result: bool = False) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM knowledge_records WHERE analysis_id = ?", (analysis_id,)
            ).fetchone()
        if row is None:
            raise KnowledgeNotFound(f"unknown knowledge record {analysis_id!r}")
        return self._row_to_record(row, include_result=include_result)

    def list_records(
        self,
        limit: int = 50,
        offset: int = 0,
        *,
        domain: str | None = None,
        source_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT analysis_id, revision, created_at, updated_at, source_kind, domain, operation, contract, metadata FROM knowledge_records WHERE 1=1"
        params: list[Any] = []
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        if source_kind:
            query += " AND source_kind = ?"
            params.append(source_kind)
        query += " ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        params.extend([max(1, min(int(limit), 200)), max(0, int(offset))])
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
            output = []
            for row in rows:
                claim_counts = self._connection.execute(
                    "SELECT COUNT(*) AS total, SUM(challenged) AS challenged FROM knowledge_claims WHERE analysis_id = ?",
                    (row["analysis_id"],),
                ).fetchone()
                node_count = self._connection.execute(
                    "SELECT COUNT(*) AS total FROM knowledge_derivation_nodes WHERE analysis_id = ?",
                    (row["analysis_id"],),
                ).fetchone()
                output.append({
                    "analysis_id": row["analysis_id"],
                    "revision": int(row["revision"]),
                    "created_at": float(row["created_at"]),
                    "updated_at": float(row["updated_at"]),
                    "source_kind": row["source_kind"],
                    "domain": row["domain"],
                    "operation": row["operation"],
                    "contract": row["contract"],
                    "metadata": json.loads(row["metadata"] or "{}"),
                    "counts": {
                        "claims": int(claim_counts["total"] or 0) if claim_counts else 0,
                        "challenged_claims": int(claim_counts["challenged"] or 0) if claim_counts else 0,
                        "derivation_nodes": int(node_count["total"] or 0) if node_count else 0,
                    },
                })
        return output

    def get_derivation(self, analysis_id: str) -> dict[str, Any]:
        record = self.get_record(analysis_id)
        return {
            "analysis_id": analysis_id,
            "revision": record["revision"],
            **record["derivation"],
        }

    def get_derivation_node(self, analysis_id: str, node_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM knowledge_derivation_nodes WHERE analysis_id = ? AND node_id = ?",
                (analysis_id, node_id),
            ).fetchone()
        if row is None:
            raise KnowledgeNotFound(f"unknown derivation node {node_id!r} for {analysis_id!r}")
        return json.loads(row["payload"])

    def get_claim(self, claim_id: str) -> dict[str, Any]:
        primary_key = self._claim_primary_key(claim_id)
        if primary_key is None:
            raise KnowledgeNotFound(f"unknown claim {claim_id!r}")
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM knowledge_claims WHERE claim_id = ?", (primary_key,)
            ).fetchone()
        if row is None:
            raise KnowledgeNotFound(f"unknown claim {claim_id!r}")
        return json.loads(row["payload"])


__all__ = [
    "KNOWLEDGE_SCHEMA_VERSION",
    "KnowledgeNotFound",
    "KnowledgeStore",
    "KnowledgeStoreError",
    "knowledge_database_path",
    "validate_claim",
]
