"""In-process analysis job store and worker for the Metron API.

The store is intentionally simple and dependency-free: jobs are JSON files
under ``METRON_JOBS_DIR`` (default: ``<repo>/var/jobs``). Each job runs the
video adapter and the measurement kernel in a background thread, updating
status atomically. This is suitable for a single-node backend; swapping it for
a durable queue later only requires preserving the job record contract.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import jobs_directory as configured_jobs_directory
from .kernel import run_kernel

logger = logging.getLogger("metron.jobs")

JOB_SCHEMA_VERSION = 1
JOB_STATUSES = ("queued", "running", "succeeded", "failed")
JOB_KINDS = ("analysis", "pipeline", "video_lab")


class JobError(RuntimeError):
    """Invalid job request or state transition."""


def jobs_directory() -> Path:
    return configured_jobs_directory()


@dataclass
class JobRecord:
    id: str
    status: str
    created_at: float
    updated_at: float
    request: dict[str, Any]
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    kind: str = "analysis"
    schema_version: int = JOB_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "request": self.request,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "warnings": self.warnings,
        }


class JobStore:
    """Thread-safe, file-backed job records."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory or jobs_directory()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._records: dict[str, JobRecord] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        for path in sorted(self.directory.glob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("id"), str):
                continue
            request = data.get("request")
            progress = data.get("progress")
            warnings = data.get("warnings")
            kind = data.get("kind")
            record = JobRecord(
                id=str(data["id"]),
                status=str(data.get("status", "failed")),
                created_at=float(data.get("created_at", 0.0) or 0.0),
                updated_at=float(data.get("updated_at", 0.0) or 0.0),
                request=dict(request) if isinstance(request, dict) else {},
                progress=dict(progress) if isinstance(progress, dict) else {},
                result=data.get("result") if isinstance(data.get("result"), dict) else None,
                error=data.get("error") if isinstance(data.get("error"), dict) else None,
                warnings=list(warnings) if isinstance(warnings, list) else [],
                kind=str(kind) if kind in JOB_KINDS else "analysis",
            )
            # A job persisted as running/queued was interrupted by a restart.
            if record.status in ("queued", "running"):
                record.status = "failed"
                record.error = {
                    "code": "interrupted",
                    "message": "job was interrupted by a service restart",
                }
                self._persist(record)
            self._records[record.id] = record

    def _path(self, job_id: str) -> Path:
        return self.directory / f"{job_id}.json"

    def _persist(self, record: JobRecord) -> None:
        temporary = self._path(record.id).with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record.to_dict(), indent=2))
        temporary.replace(self._path(record.id))

    def create(
        self,
        request: dict[str, Any],
        *,
        has_video: bool = False,
        kind: str = "analysis",
    ) -> JobRecord:
        if kind not in JOB_KINDS:
            raise JobError(f"unsupported job kind: {kind}")
        now = time.time()
        job_id = uuid.uuid4().hex
        record = JobRecord(
            id=job_id,
            status="queued",
            created_at=now,
            updated_at=now,
            request=request,
            kind=kind,
        )
        with self._lock:
            self._records[job_id] = record
            upload_dir = self.directory / f"{job_id}.upload"
            upload_dir.mkdir(parents=True, exist_ok=True)
            _ = has_video
            self._persist(record)
        return record

    def upload_directory(self, job_id: str) -> Path:
        directory = self.directory / f"{job_id}.upload"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def update(self, job_id: str, *, mutate: Callable[[JobRecord], None]) -> JobRecord:
        with self._lock:
            record = self._records.get(job_id)
            if record is None:
                raise JobError(f"job {job_id} does not exist")
            mutate(record)
            record.updated_at = time.time()
            self._persist(record)
            return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._records.get(job_id)

    def list(
        self,
        limit: int = 50,
        *,
        offset: int = 0,
        status: str | None = None,
        kind: str | None = None,
    ) -> list[JobRecord]:
        with self._lock:
            records = list(self._records.values())
        if status is not None:
            records = [item for item in records if item.status == status]
        if kind is not None:
            records = [item for item in records if item.kind == kind]
        records.sort(key=lambda item: item.created_at, reverse=True)
        return records[max(offset, 0): max(offset, 0) + limit]

    def counts(self, *, kind: str | None = None) -> dict[str, int]:
        with self._lock:
            records = [item for item in self._records.values() if kind is None or item.kind == kind]
        result = {status: 0 for status in JOB_STATUSES}
        for record in records:
            if record.status in result:
                result[record.status] += 1
        result["total"] = len(records)
        return result

    def delete(self, job_id: str) -> JobRecord | None:
        with self._lock:
            record = self._records.pop(job_id, None)
            if record is None:
                return None
            self._path(job_id).unlink(missing_ok=True)
        self.cleanup_uploads(job_id)
        return record

    def cleanup_uploads(self, job_id: str) -> None:
        directory = self.directory / f"{job_id}.upload"
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)


def run_job(
    store: JobStore,
    job_id: str,
    *,
    analyzer: Callable[[dict[str, Any], Path, Callable[[dict[str, Any]], None]], dict[str, Any]],
) -> None:
    """Execute a queued job synchronously, updating store state as it runs."""
    def mark_running(record: JobRecord) -> None:
        record.status = "running"
        record.progress = {"stage": "starting"}
    store.update(job_id, mutate=mark_running)

    def progress(stage: dict[str, Any]) -> None:
        def mutate(record: JobRecord) -> None:
            record.progress = stage
        try:
            store.update(job_id, mutate=mutate)
        except JobError:
            pass

    try:
        record = store.get(job_id)
        if record is None:
            raise JobError(f"job {job_id} does not exist")
        upload_dir = store.upload_directory(job_id)
        payload = analyzer(record.request, upload_dir, progress)
        def mark_success(record: JobRecord) -> None:
            record.status = "succeeded"
            record.result = payload.get("result")
            record.warnings = list(payload.get("warnings", []))
            record.progress = payload.get("progress", {"stage": "complete"})
            record.error = None
        store.update(job_id, mutate=mark_success)
    except Exception as error:  # noqa: BLE001 - any worker failure must be recorded
        logger.error("job %s failed: %s", job_id, error)
        def mark_failed(record: JobRecord) -> None:
            record.status = "failed"
            record.error = {"code": type(error).__name__, "message": str(error)}
            record.progress = {"stage": "failed"}
        try:
            store.update(job_id, mutate=mark_failed)
        except JobError:
            pass
    finally:
        store.cleanup_uploads(job_id)


def start_job_thread(
    store: JobStore,
    job_id: str,
    analyzer: Callable[[dict[str, Any], Path, Callable[[dict[str, Any]], None]], dict[str, Any]],
) -> threading.Thread:
    thread = threading.Thread(
        target=run_job,
        args=(store, job_id),
        kwargs={"analyzer": analyzer},
        daemon=True,
        name=f"metron-job-{job_id[:8]}",
    )
    thread.start()
    return thread




__all__ = [
    "JOB_KINDS",
    "JOB_STATUSES",
    "JOB_SCHEMA_VERSION",
    "JobError",
    "JobRecord",
    "JobStore",
    "jobs_directory",
    "run_job",
    "start_job_thread",
    "run_kernel",
]
