"""HTTP API for Metron video motion analysis.

Endpoints (all JSON unless noted):

* ``GET  /health`` / ``GET /readyz`` - liveness/readiness and kernel backend summary.
* ``POST /v1/analyses`` - synchronous analysis from CSV, inline observations, or a video reference.
* ``GET  /v1/domains`` / ``POST /v1/domains/{domain}/{operation}`` - science domain operations.
* ``POST /v1/models/compare`` - compare candidate models on the same series.
* ``POST /v1/uncertainties/propagate`` - propagate an error budget through a result.
* ``POST /v1/experiments/plan`` - plan discriminating sampling points.
* ``POST/GET/DELETE /v1/videos`` (+ file/thumbnail), ``POST/GET/DELETE /v1/audio`` - media uploads.
* ``GET /v1/worlds`` / ``GET|DELETE /v1/worlds/{analysis_id}`` - stored result envelopes.
* ``GET /v1/knowledge/records[/{analysis_id}]`` - claim/derivation records.
* ``POST /v1/lab/context`` - classify a video and suggest mode/box/start for the Video Lab.
* ``POST /v1/lab/jobs``, ``GET /v1/lab/jobs/{job_id}[/result]`` - asynchronous Video Lab analysis.
* ``GET /v1/lab/analyses[/{analysis_id}]`` (+ thumbnail, DELETE) - saved Video Lab results.

Errors use a consistent envelope:
``{"error": {"code": "...", "message": "...", "details": {...}}}``.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from metron_3d import gaussian_splats_from_world3d, gaussian_splats_to_ply

from . import __version__
from . import viewer as world3d_viewer
from .audio_store import (
    audio_directory,
    delete_audio_record,
    list_audio_records,
    load_audio_record,
    write_audio_metadata,
)
from .channel_alignment import align_channel_spec
from .config import (
    api_key as configured_api_key,
    atomic_write_text,
    cors_origins,
    data_directory,
    is_safe_identifier,
    max_audio_bytes,
    max_request_bytes,
    max_upload_bytes,
    require_safe_identifier,
    resolve_confined_path,
    safe_video_storage_suffix,
)
from .jobs import JobError, JobStore, start_job_thread
from . import lab_store
from .kernel import KernelError, find_kernel_binary, parse_csv
from .routes import VideoLookupError, load_video_record as load_video_record_from_disk, resolve_video_path
from .service import _validate_calibration, execute_analysis, optional_number, summarize_result
from .world_store import WorldConflict, WorldNotFound, WorldStore, WorldStoreError
from .video_probe import VideoProbeError, probe_video
from metron_analysis import (
    ExperimentError,
    ModelSelectionError,
    UncertaintyError,
    compare_models,
    plan_from_payload,
    propagate_error_budget,
    resolve_model_input,
)
from metron_domains import DomainError, analyze_domain, describe_domains
from metron_domains.registry import OPERATIONS
from metron_knowledge import KnowledgeNotFound, KnowledgeStore
from metron_video.audio import AudioError, probe_wav
from metron_video.channels import ChannelError

logger = logging.getLogger("metron.api")

RESULT_SCHEMA_VERSION = 3
MAX_VIDEO_BYTES = max_upload_bytes()
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PIPELINE_ARTIFACT_KEYS = {
    "result": "result.json",
    "result.json": "result.json",
    "summary": "summary.txt",
    "summary.txt": "summary.txt",
    "overlay": "overlay.mp4",
    "overlay.mp4": "overlay.mp4",
    "track": "track.csv",
    "track.csv": "track.csv",
}
PIPELINE_TRACK_ARTIFACT = re.compile(r"^track-(\d+)(?:\.csv)?$")


class _ChunkedBodyLimitMiddleware:
    """Reject over-limit chunked JSON requests that omit Content-Length.

    Requests with a declared Content-Length are checked in the HTTP middleware
    below. Upload endpoints enforce their own streaming limits and are
    exempted here.
    """

    def __init__(self, app: Any, max_bytes: Any) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or not str(scope.get("path", "")).startswith("/v1/")
            or str(scope.get("path", "")) in ("/v1/videos", "/v1/audio")
            or any(name.lower() == b"content-length" for name, _ in scope.get("headers", []))
        ):
            await self.app(scope, receive, send)
            return
        limit = self.max_bytes()
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return
            body = message.get("body", b"")
            total += len(body)
            if total > limit:
                response = JSONResponse(
                    status_code=413,
                    content={
                        "error": {
                            "code": "request_too_large",
                            "message": f"request body exceeds {limit} bytes",
                        }
                    },
                )
                await response(scope, receive, send)
                return
            chunks.append(body)
            if not message.get("more_body", False):
                break
        payload = b"".join(chunks)
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": payload, "more_body": False}
            message = await receive()
            if message.get("type") == "http.request":
                return {"type": "http.disconnect"}
            return message

        await self.app(scope, replay_receive, send)


def _request_id(request: Request) -> str:
    for header in ("x-request-id", "x-correlation-id"):
        supplied = (request.headers.get(header) or "").strip()
        if supplied and REQUEST_ID_PATTERN.match(supplied):
            return supplied
    return uuid.uuid4().hex


def _security_headers(response: Any, request_id: str) -> None:
    response.headers.setdefault("X-Request-ID", request_id)
    response.headers.setdefault("X-Correlation-ID", request_id)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")


def _context_request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    return existing if isinstance(existing, str) and existing else _request_id(request)


def _error_response(status_code: int, code: str, message: str, request_id: str, *, details: Any = None) -> JSONResponse:
    payload: dict[str, Any] = {"error": {"code": code, "message": message}}
    if details is not None:
        payload["error"]["details"] = details
    response = JSONResponse(status_code=status_code, content=payload)
    _security_headers(response, request_id)
    return response


def create_app(
    *,
    store: JobStore | None = None,
    world_store: WorldStore | None = None,
    knowledge_store: KnowledgeStore | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            yield
        finally:
            world_store_instance = getattr(application.state, "world_store", None)
            if world_store_instance is not None:
                world_store_instance.close()
            knowledge_store_instance = getattr(application.state, "knowledge_store", None)
            if knowledge_store_instance is not None:
                knowledge_store_instance.close()

    app = FastAPI(
        title="Metron API",
        version=__version__,
        description=(
            "Evidence-backed motion analysis from tracked observations or video. "
            "Every numeric result is traceable to observations and method metadata."
        ),
        lifespan=lifespan,
    )
    app.state.store = store or JobStore()
    app.state.world_store = world_store or WorldStore()
    app.state.knowledge_store = knowledge_store or KnowledgeStore()
    app.state.metrics = {
        "requests_total": 0,
        "requests_by_status": {},
        "analyses_total": 0,
        "pipeline_total": 0,
        "pipeline_jobs_total": 0,
        "corrections_total": 0,
        "audio_uploads_total": 0,
        "video_lab_analyses_total": 0,
        "domain_analyses_total": 0,
        "model_comparisons_total": 0,
        "experiment_plans_total": 0,
        "experiment_validations_total": 0,
    }
    metrics_lock = threading.Lock()

    def increment_metric(name: str, amount: int = 1) -> None:
        with metrics_lock:
            app.state.metrics[name] = int(app.state.metrics.get(name, 0)) + amount

    def record_status(status_code: int) -> None:
        with metrics_lock:
            app.state.metrics["requests_total"] = int(app.state.metrics["requests_total"]) + 1
            statuses = app.state.metrics["requests_by_status"]
            key = str(status_code)
            statuses[key] = int(statuses.get(key, 0)) + 1

    def persist_knowledge_result(result: dict[str, Any], *, metadata: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Best-effort canonical knowledge persistence for a completed analysis."""
        try:
            return app.state.knowledge_store.save_result(
                result,
                metadata=metadata or {},
                include_raw_result=False,
            )
        except Exception as error:  # noqa: BLE001 - knowledge persistence is best-effort
            logger.warning("knowledge persistence skipped for %s: %s", result.get("analysis_id"), error)
            return None

    def persist_lab_result(result: dict[str, Any], parsed: dict[str, Any] | None = None) -> None:
        """Save the full Video Lab result so reopening history never re-runs AI/tracking."""
        try:
            request_payload = {
                "mode": (parsed or {}).get("mode", result.get("mode")),
                "bbox": list((parsed or {}).get("bbox") or []),
                "mass_kg": (parsed or {}).get("mass_kg"),
                "start_time_s": (parsed or {}).get("start_time_s", 0.0),
                "calibration": (parsed or {}).get("calibration"),
                "parameters": (parsed or {}).get("parameters") or {},
            }
            lab_store.save_analysis(result, request=request_payload)
        except Exception as error:  # noqa: BLE001 - persistence must not fail a live analysis
            logger.warning("video lab result persistence skipped for %s: %s", result.get("analysis_id"), error)

    def resolve_lab_thumbnail(analysis_id: str) -> Path | None:
        cached = lab_store.thumbnail_path(analysis_id)
        if cached.exists() and cached.stat().st_size > 0:
            return cached
        record = lab_store.load_analysis(analysis_id)
        if not record:
            return None
        video_id = record.get("video_id")
        if not video_id:
            return None
        result = load_video_record(str(video_id))
        if result is None:
            return None
        try:
            video_path = resolve_video_path(result, data_directory())
        except VideoLookupError:
            return None
        return lab_store.generate_thumbnail(video_path, analysis_id)

    def upload_root() -> Path:
        root = data_directory() / "videos"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def receive_body_limit(request: Request) -> JSONResponse | None:
        # Binary upload endpoints enforce their own streaming byte limits.
        if request.url.path in ("/v1/videos", "/v1/audio"):
            return None
        length = request.headers.get("content-length")
        if not length:
            return None
        try:
            size = int(length)
        except ValueError:
            return None
        if size > max_request_bytes():
            return _error_response(
                413,
                "request_too_large",
                f"request body exceeds {max_request_bytes()} bytes",
                _context_request_id(request),
            )
        return None

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = _request_id(request)
        request.state.request_id = request_id
        if (request.url.path.startswith("/v1/") and configured_api_key()):
            required = configured_api_key()
            supplied = (request.headers.get("x-api-key") or "").strip()
            if not supplied:
                authorization = (request.headers.get("authorization") or "").strip()
                if authorization.lower().startswith("bearer "):
                    supplied = authorization[7:].strip()
            if not supplied or not hmac.compare_digest(supplied, required):
                record_status(401)
                return _error_response(
                    401,
                    "unauthorized",
                    "missing or invalid X-API-Key header",
                    request_id,
                )
        limited = receive_body_limit(request)
        if limited is not None:
            record_status(limited.status_code)
            return limited
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - uniform 500 envelope
            logger.exception("unhandled error request_id=%s path=%s", request_id, request.url.path)
            record_status(500)
            return _error_response(
                500, "internal_error", "internal server error", request_id
            )
        _security_headers(response, request_id)
        response.headers.setdefault("X-Response-Time-Ms", f"{(time.perf_counter() - started) * 1000.0:.2f}")
        record_status(response.status_code)
        return response

    @app.exception_handler(KernelError)
    async def kernel_error_handler(request: Request, error: KernelError) -> JSONResponse:
        return _error_response(422, "analysis_error", str(error), _context_request_id(request))

    @app.exception_handler(JobError)
    async def job_error_handler(request: Request, error: JobError) -> JSONResponse:
        return _error_response(404, "job_error", str(error), _context_request_id(request))

    async def envelope_from_http_error(request: Request, error: StarletteHTTPException) -> JSONResponse:
        detail = error.detail
        if isinstance(detail, str):
            # Routing failures carry a bare string ("Not Found"). Turn it into
            # the documented envelope and name the route that missed.
            content = {
                "error": {
                    "code": "http_error",
                    "message": f"{detail}: {request.method} {request.url.path}",
                }
            }
        elif isinstance(detail, dict) and "error" in detail:
            content = detail
        elif isinstance(detail, dict) and "code" in detail:
            content = {"error": detail}
        else:
            content = {"error": {"code": "http_error", "message": str(detail)}}
        response = JSONResponse(status_code=error.status_code, content=content)
        _security_headers(response, _context_request_id(request))
        return response

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, error: HTTPException) -> JSONResponse:
        return await envelope_from_http_error(request, error)

    # Routing failures (unknown path -> 404, unsupported method -> 405) raise
    # Starlette's base HTTPException, not FastAPI's subclass, so FastAPI's
    # default ``{"detail": ...}`` handler would answer them and break the
    # documented ``{"error": {code, message}}`` envelope. Register the same
    # envelope handler for the base class as well.
    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_error_handler(request: Request, error: StarletteHTTPException) -> JSONResponse:
        return await envelope_from_http_error(request, error)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, error: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "invalid_request",
            "request validation failed",
            _context_request_id(request),
            details=json.loads(json.dumps(error.errors(), default=str)),
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        binary = find_kernel_binary()
        return {
            "status": "ok",
            "version": __version__,
            "schema_version": RESULT_SCHEMA_VERSION,
            "kernel_binary": binary,
            "kernel_backend": "rust" if binary else "python_fallback",
            "data_directory": str(data_directory()),
        }

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        checks: dict[str, Any] = {}
        ready = True
        try:
            data_dir = data_directory()
            data_dir.mkdir(parents=True, exist_ok=True)
            checks["data_directory"] = {"path": str(data_dir), "writable": os.access(data_dir, os.W_OK)}
            ready = ready and bool(checks["data_directory"]["writable"])
        except OSError as error:
            checks["data_directory"] = {"ok": False, "error": str(error)}
            ready = False
        try:
            jobs_dir = app.state.store.directory
            jobs_dir.mkdir(parents=True, exist_ok=True)
            checks["jobs_directory"] = {"path": str(jobs_dir), "writable": os.access(jobs_dir, os.W_OK)}
            ready = ready and bool(checks["jobs_directory"]["writable"])
        except OSError as error:
            checks["jobs_directory"] = {"ok": False, "error": str(error)}
            ready = False
        binary = find_kernel_binary()
        checks["kernel_backend"] = "rust" if binary else "python_fallback"
        payload = {"status": "ready" if ready else "not_ready", "checks": checks}
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    def align_attached_channel(payload: dict[str, Any], envelope: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        channel = payload.get("align_channel")
        if channel is None:
            return envelope, []
        try:
            alignment, warnings = align_channel_spec(channel, envelope)
        except (ChannelError, TypeError, ValueError, AudioError) as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": str(error)}},
            ) from error
        updated = dict(envelope)
        updated["channel_alignment"] = alignment
        return updated, warnings

    def validated_analysis_id(payload: dict[str, Any], *, default: str | None = None) -> str:
        raw = payload.get("analysis_id")
        if raw is None or raw == "":
            return default if default is not None else uuid.uuid4().hex
        try:
            return require_safe_identifier(raw, "analysis_id")
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": str(error)}},
            ) from error

    def load_video_record(video_id: str) -> dict[str, Any] | None:
        if not is_safe_identifier(video_id):
            return None
        return load_video_record_from_disk(video_id, data_directory())

    def video_metadata_path(video_id: str) -> Path:
        return upload_root() / f"{require_safe_identifier(video_id, 'video_id')}.json"

    def resolve_video_path_for_request(input_spec: dict[str, Any]) -> Path:
        video_id = input_spec.get("video_id")
        if video_id:
            if not is_safe_identifier(str(video_id)):
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "video_not_found", "message": f"unknown video_id {video_id}"}},
                )
            record = load_video_record(str(video_id))
            if record is None:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "video_not_found", "message": f"unknown video_id {video_id}"}},
                )
            try:
                return resolve_video_path(record, data_directory())
            except VideoLookupError as error:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "video_not_found", "message": str(error)}},
                ) from error
        path = input_spec.get("path")
        if not path:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "video input requires video_id or path"}},
            )
        try:
            return resolve_confined_path(str(path))
        except PermissionError as error:
            raise HTTPException(
                status_code=403,
                detail={"error": {"code": "path_not_allowed", "message": str(error)}},
            ) from error
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": str(error)}},
            ) from error

    def prepare_analysis_request(
        payload: Any,
        *,
        default_analysis_id: str | None = None,
        input_error_code: str = "analysis_error",
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": input_error_code, "message": "request body must be a JSON object"}},
            )
        analysis_id = validated_analysis_id(payload, default=default_analysis_id)
        input_spec = payload.get("input")
        if not isinstance(input_spec, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": input_error_code, "message": "request requires an 'input' object"}},
            )
        request = {**payload, "analysis_id": analysis_id}
        input_type = input_spec.get("type", "csv")
        if input_type == "video":
            video_path = resolve_video_path_for_request(input_spec)
            request["input"] = {**input_spec, "path": str(video_path)}
        elif input_type == "csv" and input_spec.get("csv_text") is None and input_spec.get("path"):
            try:
                csv_path = resolve_confined_path(str(input_spec["path"]))
            except PermissionError as error:
                raise HTTPException(
                    status_code=403,
                    detail={"error": {"code": "path_not_allowed", "message": str(error)}},
                ) from error
            except FileNotFoundError as error:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "file_not_found", "message": str(error)}},
                ) from error
            request["input"] = {**input_spec, "path": str(csv_path)}
        return request

    def world_metadata_for_request(
        request: dict[str, Any], outcome: dict[str, Any]
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "calibration": request.get("calibration"),
            "confidence_level": optional_number(request, "confidence_level", 0.95),
            "acceleration_significance": optional_number(request, "acceleration_significance", 0.05),
            "warnings": list(outcome.get("warnings", [])),
            "kernel_backend": outcome.get("progress", {}).get("kernel_backend"),
        }
        csv_text = outcome.get("observations_csv")
        if isinstance(csv_text, str):
            try:
                metadata["input_observations"] = parse_csv(csv_text)
            except KernelError:
                pass
        return metadata

    def run_now(payload: dict[str, Any]) -> dict[str, Any]:
        request = prepare_analysis_request(payload)
        analysis_id = request["analysis_id"]
        upload_dir = data_directory() / "scratch" / uuid.uuid4().hex
        upload_dir.mkdir(parents=True, exist_ok=True)
        try:
            outcome = execute_analysis(request, upload_dir, lambda stage: None)
            result, channel_warnings = align_attached_channel(payload, outcome["result"])
            warnings = outcome["warnings"] + channel_warnings
            if payload.get("persist_world", True):
                try:
                    app.state.world_store.save_analysis(
                        analysis_id,
                        result,
                        reason=str(payload.get("world_reason") or "analysis"),
                        metadata=world_metadata_for_request(request, outcome),
                    )
                except (WorldStoreError, WorldConflict, ValueError) as error:
                    warnings.append(f"world-state persistence skipped: {error}")
                    logger.warning("world persistence failed for %s: %s", analysis_id, error)
            # The kernel envelope is the primary observation->world-model
            # artifact; it must also land in the knowledge store like lab
            # and domain results do, or /v1/knowledge/records/{id} 404s
            # for the main analysis path.
            persist_knowledge_result(result, metadata={"source": "kernel_analysis"})
            increment_metric("analyses_total")
            return {
                "analysis_id": analysis_id,
                "schema_version": result.get("schema_version", RESULT_SCHEMA_VERSION),
                "warnings": warnings,
                "summary": summarize_result(result, warnings=warnings),
                "result": result,
                "progress": outcome.get("progress", {}),
            }
        finally:
            cleanup_directory(upload_dir)

    @app.post("/v1/analyses")
    def create_analysis(payload: dict[str, Any]) -> dict[str, Any]:
        return run_now(payload)

    def job_payload(record: Any) -> dict[str, Any] | None:
        if record is None:
            return None
        payload = record.to_dict()
        if record.kind == "video_lab":
            payload["result_url"] = f"/v1/lab/jobs/{record.id}/result"
        return payload

    @app.post("/v1/videos", status_code=201)
    async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
        root = upload_root()
        video_id = uuid.uuid4().hex
        filename = Path(file.filename or "video").name or "video"
        suffix = safe_video_storage_suffix(filename)
        destination = root / f"{video_id}{suffix}"
        limit = max_upload_bytes()
        size = 0
        try:
            with destination.open("wb") as output:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        output.close()
                        destination.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=413,
                            detail={
                                "error": {
                                    "code": "video_too_large",
                                    "message": f"upload exceeds {limit} bytes",
                                }
                            },
                        )
                    output.write(chunk)
        finally:
            await file.close()
        if size == 0:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "empty_upload", "message": "uploaded file is empty"}},
            )
        try:
            metadata = probe_video(destination)
        except VideoProbeError as error:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "undecodable_video", "message": str(error)}},
            ) from error
        record = {
            "video_id": video_id,
            "original_filename": filename,
            "stored_filename": destination.name,
            "stored_path": str(destination),
            "uploaded_at": time.time(),
            "size_bytes": size,
            **{key: value for key, value in metadata.items() if key not in ("path", "filename", "size_bytes")},
        }
        atomic_write_text(video_metadata_path(video_id), json.dumps(record, indent=2))
        return record

    @app.get("/v1/videos")
    def list_videos(limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        offset = max(offset, 0)
        records: list[dict[str, Any]] = []
        root = upload_root()
        for path in root.glob("*.json"):
            record = load_video_record(path.stem)
            if record is not None:
                records.append(record)
        records.sort(
            key=lambda item: float(item.get("uploaded_at") or 0.0),
            reverse=True,
        )
        return {
            "schema_version": 1,
            "count": len(records),
            "videos": records[offset: offset + limit],
        }

    @app.get("/v1/videos/{video_id}")
    def get_video(video_id: str) -> dict[str, Any]:
        record = load_video_record(video_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": f"unknown video_id {video_id}"}},
            )
        return record

    @app.get("/v1/videos/{video_id}/file")
    def get_video_file(video_id: str) -> FileResponse:
        record = load_video_record(video_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": f"unknown video_id {video_id}"}},
            )
        try:
            path = resolve_video_path(record, data_directory())
        except VideoLookupError as error:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": str(error)}},
            ) from error
        media_type = {
            ".mp4": "video/mp4",
            ".m4v": "video/mp4",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska",
            ".webm": "video/webm",
        }.get(path.suffix.lower(), "application/octet-stream")
        return FileResponse(
            path,
            media_type=media_type,
            filename=record.get("original_filename") or path.name,
            content_disposition_type="inline",
        )

    @app.get("/v1/videos/{video_id}/thumbnail")
    def get_video_thumbnail(video_id: str) -> FileResponse:
        record = load_video_record(video_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": f"unknown video_id {video_id}"}},
            )
        try:
            path = resolve_video_path(record, data_directory())
        except VideoLookupError as error:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": str(error)}},
            ) from error
        thumb = lab_store.generate_thumbnail(path, f"video-{video_id}")
        if thumb is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "thumbnail_unavailable", "message": "thumbnail could not be generated"}},
            )
        return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})

    @app.delete("/v1/videos/{video_id}")
    def delete_video(video_id: str) -> dict[str, Any]:
        record = load_video_record(video_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "video_not_found", "message": f"unknown video_id {video_id}"}},
            )
        try:
            path = resolve_video_path(record, data_directory())
            path.unlink(missing_ok=True)
        except VideoLookupError:
            pass
        try:
            video_metadata_path(video_id).unlink(missing_ok=True)
        except ValueError:
            pass
        return {"deleted": True, "video_id": video_id}

    # ------------------------------------------------------------------
    # Audio-channel upload and envelope endpoints (second modality).
    # ------------------------------------------------------------------
    @app.post("/v1/audio", status_code=201)
    async def upload_audio(file: UploadFile = File(...)) -> dict[str, Any]:
        audio_id = uuid.uuid4().hex
        filename = Path(file.filename or "audio.wav").name or "audio.wav"
        destination = audio_directory() / f"{audio_id}.wav"
        limit = max_audio_bytes()
        size = 0
        try:
            with destination.open("wb") as output:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        output.close()
                        destination.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=413,
                            detail={
                                "error": {
                                    "code": "audio_too_large",
                                    "message": f"audio upload exceeds {limit} bytes",
                                }
                            },
                        )
                    output.write(chunk)
        finally:
            await file.close()
        if size == 0:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "empty_audio", "message": "uploaded audio file is empty"}},
            )
        try:
            metadata = probe_wav(destination)
        except AudioError as error:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "undecodable_audio", "message": str(error)}},
            ) from error
        record = write_audio_metadata(audio_id, metadata, filename)
        increment_metric("audio_uploads_total")
        return record

    @app.get("/v1/audio")
    def list_audio(limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        offset = max(offset, 0)
        records = list_audio_records()
        return {
            "schema_version": 1,
            "count": len(records),
            "audio": records[offset: offset + limit],
        }

    @app.get("/v1/audio/{audio_id}")
    def get_audio(audio_id: str) -> dict[str, Any]:
        record = load_audio_record(audio_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "audio_not_found", "message": f"unknown audio_id {audio_id}"}},
            )
        return record

    @app.delete("/v1/audio/{audio_id}")
    def delete_audio(audio_id: str) -> dict[str, Any]:
        if not delete_audio_record(audio_id):
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "audio_not_found", "message": f"unknown audio_id {audio_id}"}},
            )
        return {"deleted": True, "audio_id": audio_id}

    # ------------------------------------------------------------------
    # Cross-channel alignment and fusion endpoints.
    # ------------------------------------------------------------------
    def world_or_404(analysis_id: str) -> dict[str, Any]:
        try:
            return app.state.world_store.get_analysis(analysis_id)
        except WorldNotFound as error:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "world_not_found", "message": str(error)}},
            ) from error

    @app.get("/v1/worlds")
    def list_worlds(limit: int = 50, offset: int = 0) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        offset = max(offset, 0)
        worlds = app.state.world_store.list_analyses(limit, offset)
        return {
            "schema_version": 1,
            "store_schema_version": app.state.world_store.schema_version,
            "count": len(worlds),
            "worlds": worlds,
        }

    @app.get("/v1/worlds/{analysis_id}")
    def get_world(analysis_id: str) -> dict[str, Any]:
        return world_or_404(analysis_id)

    @app.delete("/v1/worlds/{analysis_id}")
    def delete_world(analysis_id: str) -> dict[str, Any]:
        if not app.state.world_store.delete_analysis(analysis_id):
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "world_not_found", "message": f"unknown world {analysis_id!r}"}},
            )
        return {"deleted": True, "analysis_id": analysis_id}

    @app.post("/v1/uncertainties/propagate")
    def uncertainty_propagate(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, dict) else {}
        envelope = payload.get("result")
        if envelope is None and isinstance(payload.get("analysis_id"), str):
            envelope = world_or_404(str(payload["analysis_id"]))["result"]
        if envelope is None and isinstance(payload.get("world_model"), dict):
            envelope = payload
        if not isinstance(envelope, dict):
            raise HTTPException(
                status_code=422,
                detail={
                    "error": {
                        "code": "invalid_request",
                        "message": "uncertainty propagation requires a result envelope or analysis_id",
                    }
                },
            )
        uncertainty = payload.get("uncertainty")
        if uncertainty is not None and not isinstance(uncertainty, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "uncertainty must be an object"}},
            )
        source = uncertainty if isinstance(uncertainty, dict) else payload
        try:
            return propagate_error_budget(
                envelope,
                calibration_relative_uncertainty=source.get("calibration_relative_uncertainty", 0.0),
                timing_uncertainty_s=source.get("timing_uncertainty_s", 0.0),
                tracking_position_uncertainty=source.get("tracking_position_uncertainty", 0.0),
                tracking_correlation_time_s=source.get("tracking_correlation_time_s", 0.0),
                confidence_level=source.get("confidence_level", 0.95),
            )
        except UncertaintyError as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "uncertainty_error", "message": str(error)}},
            ) from error

    def resolve_domain_input_spec(input_spec: Any) -> dict[str, Any]:
        if not isinstance(input_spec, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "request requires an 'input' object"}},
            )
        resolved = dict(input_spec)
        if resolved.get("type", "csv") == "csv" and resolved.get("csv_text") is None and resolved.get("path"):
            try:
                csv_path = resolve_confined_path(str(resolved["path"]))
            except PermissionError as error:
                raise HTTPException(
                    status_code=403,
                    detail={"error": {"code": "path_not_allowed", "message": str(error)}},
                ) from error
            except FileNotFoundError as error:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "file_not_found", "message": str(error)}},
                ) from error
            try:
                resolved["csv_text"] = csv_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "domain_error", "message": f"could not read CSV input: {error}"}},
                ) from error
        return resolved

    @app.post("/v1/models/compare")
    def compare_models_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "request body must be a JSON object"}},
            )
        parameters = payload.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "parameters must be an object"}},
            )
        input_spec = resolve_domain_input_spec(payload.get("input"))
        try:
            x, y, _, _ = resolve_model_input(input_spec, parameters)
            result = compare_models(
                x, y,
                analysis_id=validated_analysis_id(payload),
                min_period=parameters.get("min_period"),
                max_period=parameters.get("max_period"),
                frequency_grid=int(parameters.get("frequency_grid", 800)),
            )
        except (ModelSelectionError, ValueError, TypeError) as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "model_selection_error", "message": str(error)}},
            ) from error
        increment_metric("model_comparisons_total")
        return result

    @app.post("/v1/experiments/plan")
    def plan_experiment_endpoint(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload if isinstance(payload, dict) else {}
        envelope = None
        if isinstance(payload.get("result"), dict):
            envelope = payload["result"]
        elif isinstance(payload.get("world_model"), dict):
            envelope = payload
        elif (
            isinstance(payload.get("analysis_id"), str)
            and "existing_x" not in payload
            and "input" not in payload
            and payload.get("mode") is None
        ):
            envelope = world_or_404(str(payload["analysis_id"]))["result"]
        try:
            report = plan_from_payload(payload, envelope=envelope)
        except (ExperimentError, UncertaintyError, ModelSelectionError, TypeError, ValueError) as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "experiment_planning_error", "message": str(error)}},
            ) from error
        increment_metric("experiment_plans_total")
        return report

    def parse_video_lab_request(payload: Any, *, default_analysis_id: str | None = None) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "request body must be a JSON object"}},
            )
        analysis_id = validated_analysis_id(payload, default=default_analysis_id)
        source = payload.get("input") if isinstance(payload.get("input"), dict) else payload
        video_id = source.get("video_id", payload.get("video_id"))
        if not video_id:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "video_id is required"}},
            )
        video_spec = {"type": "video", "video_id": str(video_id)}
        if source.get("path"):
            video_spec["path"] = source.get("path")
        video_path = resolve_video_path_for_request(video_spec)
        mode = str(source.get("mode", payload.get("mode", "motion"))).strip().lower()
        if mode not in ("motion", "growth", "color", "particles", "photometry"):
            raise HTTPException(
                status_code=422,
                detail={
                    "error": {
                        "code": "invalid_request",
                        "message": "mode must be motion, growth, color, particles, or photometry",
                    }
                },
            )
        bbox_raw = source.get("bbox", payload.get("bbox"))
        bbox: tuple[int, int, int, int] | None = None
        if bbox_raw is None:
            if mode != "particles":
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "bbox is required for this mode"}},
                )
        else:
            if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "bbox must be [x, y, width, height]"}},
                )
            try:
                bbox = tuple(int(round(float(value))) for value in bbox_raw)
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "bbox values must be numeric"}},
                ) from error
            if any(value < 0 for value in bbox[:2]) or bbox[2] < 3 or bbox[3] < 3:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": {
                            "code": "invalid_request",
                            "message": "bbox requires non-negative x/y and width/height of at least 3 px",
                        }
                    },
                )
        parameters_raw = source.get("parameters", payload.get("parameters"))
        if parameters_raw is not None and not isinstance(parameters_raw, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "parameters must be an object"}},
            )
        mass_raw = source.get("mass_kg", payload.get("mass_kg"))
        mass_kg: float | None = None
        if mass_raw is not None:
            try:
                mass_kg = float(mass_raw)
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "mass_kg must be a number"}},
                ) from error
            if not math.isfinite(mass_kg) or mass_kg <= 0.0:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "mass_kg must be positive"}},
                )
        start_time_raw = source.get("start_time_s", payload.get("start_time_s"))
        start_time_s = 0.0
        if start_time_raw is not None:
            try:
                start_time_s = float(start_time_raw)
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "start_time_s must be a number"}},
                ) from error
            if not math.isfinite(start_time_s) or start_time_s < 0.0:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "start_time_s must be non-negative"}},
                )
        calibration_raw = source.get("calibration", payload.get("calibration"))
        pixels_per_meter_raw = source.get("pixels_per_meter", payload.get("pixels_per_meter"))
        calibration: dict[str, float] | None = None
        if pixels_per_meter_raw is not None:
            try:
                pixels_per_meter = float(pixels_per_meter_raw)
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "pixels_per_meter must be a number"}},
                ) from error
            if not math.isfinite(pixels_per_meter) or pixels_per_meter <= 0.0:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "pixels_per_meter must be positive"}},
                )
            calibration = {
                "reference_px": pixels_per_meter,
                "reference_m": 1.0,
                "origin_x": 0.0,
                "origin_y": 0.0,
            }
        if calibration_raw is not None:
            try:
                calibration = _validate_calibration(calibration_raw)
            except KernelError as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": str(error)}},
                ) from error
        return {
            "analysis_id": analysis_id,
            "video_id": str(video_id),
            "video_path": video_path,
            "bbox": bbox,
            "mode": mode,
            "parameters": parameters_raw,
            "mass_kg": mass_kg,
            "calibration": calibration,
            "start_time_s": start_time_s,
        }

    @app.post("/v1/lab/context")
    def video_lab_context_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        from metron_pipeline.vision_context import estimate_observation_context

        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "request body must be a JSON object"}},
            )
        source = payload.get("input") if isinstance(payload.get("input"), dict) else payload
        video_id = source.get("video_id", payload.get("video_id"))
        if not video_id:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "video_id is required"}},
            )
        video_spec = {"type": "video", "video_id": str(video_id)}
        if source.get("path") or payload.get("path"):
            video_spec["path"] = source.get("path") or payload.get("path")
        video_path = resolve_video_path_for_request(video_spec)
        bbox_raw = source.get("bbox", payload.get("bbox"))
        bbox: tuple[int, int, int, int] | None = None
        if bbox_raw is not None:
            if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "bbox must be [x, y, width, height]"}},
                )
            try:
                bbox = tuple(int(round(float(value))) for value in bbox_raw)
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "invalid_request", "message": "bbox values must be numeric"}},
                ) from error
        try:
            start_time_s = float(source.get("start_time_s", payload.get("start_time_s", 0.0)) or 0.0)
        except (TypeError, ValueError) as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "start_time_s must be a number"}},
            ) from error
        if not math.isfinite(start_time_s) or start_time_s < 0.0:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "start_time_s must be non-negative"}},
            )
        use_external_raw = source.get("use_external_vision", payload.get("use_external_vision"))
        use_external_vision = None if use_external_raw is None else bool(use_external_raw)
        cache_key = lab_store.context_cache_key(
            video_id=str(video_id),
            video_path=video_path,
            bbox=bbox,
            start_time_s=start_time_s,
            use_external_vision=use_external_vision,
        )
        cached = lab_store.load_cached_context(cache_key)
        if cached is not None:
            return {"video_id": str(video_id), "context": cached, "cached": True}
        try:
            context = estimate_observation_context(
                video_path,
                bbox=bbox,
                start_time_s=start_time_s,
                use_external_vision=use_external_vision,
            )
        except (OSError, ValueError) as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "video_context_error", "message": str(error)}},
            ) from error
        lab_store.save_cached_context(cache_key, context)
        return {"video_id": str(video_id), "context": context, "cached": False}

    @app.get("/v1/lab/standard_objects")
    def standard_object_catalogue_endpoint() -> dict[str, Any]:
        """Nominal sizes for the Scale & mass → reference-object picker.

        The UI lets the user assert 'the analysis box tightly wraps this
        object' so SI estimates work without any vision model.
        """
        from metron_si import standard_object_catalogue

        return {"schema_version": 1, "objects": standard_object_catalogue()}

    @app.post("/v1/lab/jobs", status_code=202)
    def create_video_lab_job(payload: dict[str, Any]) -> dict[str, Any]:
        from metron_pipeline.video_lab import analyze_video_lab

        parsed = parse_video_lab_request(payload)
        request_record = {
            "analysis_id": parsed["analysis_id"],
            "video_id": parsed["video_id"],
            "mode": parsed["mode"],
            "bbox": list(parsed["bbox"]) if parsed["bbox"] is not None else None,
            "mass_kg": parsed["mass_kg"],
            "start_time_s": parsed["start_time_s"],
            "parameters": parsed["parameters"] or {},
        }
        record = app.state.store.create(request_record, kind="video_lab")
        job_id = record.id

        def analyzer(_request: dict[str, Any], _upload_dir: Path, progress: Any) -> dict[str, Any]:
            # Reuse the observation context already computed by the Scene
            # estimate call instead of running vision/heuristics a second
            # time inside the job (that repeat was the slowest stage).
            cache_key: str | None = None
            cached_context: dict[str, Any] | None = None
            try:
                bbox_for_key = tuple(int(v) for v in parsed["bbox"]) if parsed["bbox"] else None
                base_kwargs = {
                    "video_id": str(parsed["video_id"]),
                    "video_path": Path(parsed["video_path"]),
                    "use_external_vision": None,
                }
                # Target selection does not depend on the box or on the
                # suggested start offset, so accept progressively looser keys
                # written by the Scene-estimate call before falling back to a
                # fresh (slow) recomputation.
                candidates = [
                    (bbox_for_key, float(parsed["start_time_s"])),
                    (None, float(parsed["start_time_s"])),
                    (None, 0.0),
                ]
                seen_keys: set[str] = set()
                for candidate_bbox, candidate_start in candidates:
                    candidate_key = lab_store.context_cache_key(
                        bbox=candidate_bbox, start_time_s=candidate_start, **base_kwargs
                    )
                    if candidate_key in seen_keys:
                        continue
                    seen_keys.add(candidate_key)
                    cached_context = lab_store.load_cached_context(candidate_key)
                    if cached_context is not None:
                        cache_key = candidate_key
                        break
                if cached_context is None:
                    # Nothing warm — remember the exact key for a post-run save.
                    cache_key = lab_store.context_cache_key(
                        bbox=bbox_for_key,
                        start_time_s=float(parsed["start_time_s"]),
                        **base_kwargs,
                    )
            except Exception:  # noqa: BLE001 - cache reuse is an optimization only
                cached_context = None
            result = analyze_video_lab(
                parsed["video_path"],
                parsed["bbox"],
                mode=parsed["mode"],
                analysis_id=parsed["analysis_id"],
                video_id=parsed["video_id"],
                calibration=parsed["calibration"],
                mass_kg=parsed["mass_kg"],
                parameters=parsed["parameters"],
                start_time_s=parsed["start_time_s"],
                progress=progress,
                context=cached_context,
            )
            if cached_context is None and cache_key is not None and isinstance(result.get("context"), dict):
                try:
                    lab_store.save_cached_context(cache_key, result["context"])
                except Exception:  # noqa: BLE001 - cache write is best-effort
                    pass
            increment_metric("video_lab_analyses_total")
            persist_knowledge_result(result, metadata={"source": "video_lab_job", "mode": parsed["mode"]})
            persist_lab_result(result, parsed)
            return {
                "result": result,
                "warnings": list(result.get("warnings", [])),
                "progress": {"stage": "complete", "mode": parsed["mode"]},
            }

        start_job_thread(app.state.store, job_id, analyzer)
        return job_payload(app.state.store.get(job_id))

    @app.get("/v1/lab/jobs/{job_id}")
    def get_video_lab_job(job_id: str) -> dict[str, Any]:
        record = app.state.store.get(job_id)
        if record is None or record.kind != "video_lab":
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "job_not_found", "message": f"unknown video lab job {job_id}"}},
            )
        return job_payload(record)

    @app.get("/v1/lab/jobs/{job_id}/result")
    def get_video_lab_job_result(job_id: str) -> JSONResponse:
        record = app.state.store.get(job_id)
        if record is None or record.kind != "video_lab":
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "job_not_found", "message": f"unknown video lab job {job_id}"}},
            )
        if record.status != "succeeded" or record.result is None:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": {
                        "code": "result_not_ready",
                        "message": f"job {job_id} is {record.status}",
                    }
                },
            )
        return JSONResponse(content=record.result)

    @app.get("/v1/lab/analyses")
    def list_saved_lab_analyses(
        limit: int = 50,
        offset: int = 0,
        video_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        items = lab_store.list_analyses(limit=limit, offset=offset, video_id=video_id, mode=mode)
        return {"schema_version": 1, "count": len(items), "analyses": items}

    @app.get("/v1/lab/analyses/{analysis_id}")
    def get_saved_lab_analysis(analysis_id: str) -> dict[str, Any]:
        record = lab_store.load_analysis(analysis_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "analysis_not_found", "message": f"unknown saved analysis {analysis_id}"}},
            )
        return record

    @app.delete("/v1/lab/analyses/{analysis_id}")
    def delete_saved_lab_analysis(analysis_id: str) -> dict[str, Any]:
        if not lab_store.delete_analysis(analysis_id):
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "analysis_not_found", "message": f"unknown saved analysis {analysis_id}"}},
            )
        try:
            lab_store.thumbnail_path(analysis_id).unlink(missing_ok=True)
        except ValueError:
            pass
        return {"deleted": True, "analysis_id": analysis_id}

    @app.get("/v1/lab/analyses/{analysis_id}/thumbnail")
    def get_saved_lab_analysis_thumbnail(analysis_id: str) -> FileResponse:
        thumb = resolve_lab_thumbnail(analysis_id)
        if thumb is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "thumbnail_unavailable", "message": f"no thumbnail for analysis {analysis_id}"}},
            )
        return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})

    def knowledge_or_404(analysis_id: str, *, include_result: bool = False) -> dict[str, Any]:
        try:
            return app.state.knowledge_store.get_record(analysis_id, include_result=include_result)
        except KnowledgeNotFound as error:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "knowledge_not_found", "message": str(error)}},
            ) from error

    @app.get("/v1/knowledge/records")
    def list_knowledge_records(
        limit: int = 50,
        offset: int = 0,
        domain: str | None = None,
        source_kind: str | None = None,
    ) -> dict[str, Any]:
        records = app.state.knowledge_store.list_records(
            max(1, min(limit, 200)), max(0, offset), domain=domain, source_kind=source_kind
        )
        return {"schema_version": 1, "count": len(records), "records": records}

    @app.get("/v1/knowledge/records/{analysis_id}")
    def get_knowledge_record(analysis_id: str, include_result: bool = False) -> dict[str, Any]:
        return knowledge_or_404(analysis_id, include_result=include_result)

    @app.get("/v1/domains")
    def list_domains() -> dict[str, Any]:
        return {"schema_version": 1, "domains": describe_domains()}

    @app.post("/v1/domains/{domain}/{operation}")
    def run_domain_analysis(domain: str, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
        if domain not in OPERATIONS:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "domain_not_found", "message": f"unknown domain {domain!r}"}},
            )
        if operation not in OPERATIONS[domain]:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": {
                        "code": "operation_not_found",
                        "message": f"unknown operation {operation!r} for domain {domain!r}",
                    }
                },
            )
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "request body must be a JSON object"}},
            )
        analysis_id = validated_analysis_id(payload)
        input_spec = payload.get("input")
        if not isinstance(input_spec, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "domain request requires an 'input' object"}},
            )
        input_spec = dict(input_spec)
        if input_spec.get("type", "csv") == "csv" and input_spec.get("csv_text") is None and input_spec.get("path"):
            try:
                csv_path = resolve_confined_path(str(input_spec["path"]))
            except PermissionError as error:
                raise HTTPException(
                    status_code=403,
                    detail={"error": {"code": "path_not_allowed", "message": str(error)}},
                ) from error
            except FileNotFoundError as error:
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"code": "file_not_found", "message": str(error)}},
                ) from error
            try:
                input_spec["csv_text"] = csv_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as error:
                raise HTTPException(
                    status_code=422,
                    detail={"error": {"code": "domain_error", "message": f"could not read CSV input: {error}"}},
                ) from error
        parameters = payload.get("parameters") or {}
        if not isinstance(parameters, dict):
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "invalid_request", "message": "parameters must be an object"}},
            )
        try:
            result = analyze_domain(
                domain,
                operation,
                input_spec=input_spec,
                parameters=parameters,
                analysis_id=analysis_id,
            )
        except DomainError as error:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "domain_error", "message": str(error)}},
            ) from error
        from metron_graphs import build_domain_graphs

        result["graphs"] = build_domain_graphs(result)
        increment_metric("domain_analyses_total")
        persist_knowledge_result(result, metadata={"source": "domain_analysis", "domain": domain, "operation": operation})
        return result

    @app.get("/v1/world3d/viewer", response_class=HTMLResponse)
    def world3d_viewer_page() -> HTMLResponse:
        """Interactive WebGL2 gaussian-splat viewer for a stored analysis.

        Pass ``?analysis=<analysis_id>`` to target a specific Video Lab
        analysis; without it the page loads the newest stored analysis that
        has a 3D reconstruction.
        """
        return HTMLResponse(world3d_viewer.render())

    @app.get("/v1/lab/analyses/{analysis_id}/splats.ply")
    def download_world3d_splats(analysis_id: str) -> Response:
        """Export the analysis' point cloud as an INRIA 3DGS gaussian-splat PLY."""
        record = lab_store.load_analysis(analysis_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "analysis_not_found", "message": f"unknown saved analysis {analysis_id}"}},
            )
        payload = record.get("world3d")
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "no_world3d", "message": "analysis has no 3D reconstruction"}},
            )
        splats = gaussian_splats_from_world3d(payload)
        if int(splats.get("count") or 0) == 0:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "empty_point_cloud", "message": "3D reconstruction has no point cloud"}},
            )
        return Response(
            content=gaussian_splats_to_ply(splats),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{analysis_id}.splats.ply"'},
        )

    app.add_middleware(_ChunkedBodyLimitMiddleware, max_bytes=max_request_bytes)
    origins = cors_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-Request-ID", "X-Correlation-ID", "X-Response-Time-Ms"],
        )

    return app


def cleanup_directory(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)


app = create_app()

__all__ = ["app", "create_app", "data_directory"]
