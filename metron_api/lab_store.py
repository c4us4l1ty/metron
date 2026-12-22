"""Persistent saved Video Lab analyses, thumbnails, and cached scene context.

Analyses are saved as full result JSON so reopening a history card is instant
and never re-runs tracking, AI context estimation, or 3D reconstruction.
A small index record per analysis powers fast history listings.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from metron_api.config import data_directory, is_safe_identifier, require_safe_identifier
from metron_api.routes import load_video_record as load_video_record_from_disk

ANALYSIS_SCHEMA_VERSION = 1
CONTEXT_CACHE_TTL_S = 7 * 24 * 3600.0


def analyses_root() -> Path:
    root = data_directory() / "lab_analyses"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _results_dir() -> Path:
    path = analyses_root() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _index_dir() -> Path:
    path = analyses_root() / "index"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _thumbnail_dir() -> Path:
    path = data_directory() / "thumbnails"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _context_cache_dir() -> Path:
    path = data_directory() / "context_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _summarize(result: dict[str, Any], *, saved_at: float, video: dict[str, Any] | None) -> dict[str, Any]:
    analysis_id = str(result.get("analysis_id") or "")
    source = result.get("source") if isinstance(result.get("source"), dict) else {}
    context = result.get("context") if isinstance(result.get("context"), dict) else {}
    filename = (
        (video or {}).get("original_filename")
        or source.get("filename")
        or analysis_id
    )
    measurements: list[dict[str, Any]] = []
    for item in result.get("measurements") or []:
        if not isinstance(item, dict):
            continue
        value = _finite_number(item.get("value"))
        if value is None:
            continue
        measurements.append({
            "id": item.get("id"),
            "label": item.get("label"),
            "value": value,
            "unit": item.get("unit") or "",
            "status": item.get("status") or "estimated",
        })
        if len(measurements) >= 4:
            break
    graph_count = len([g for g in (result.get("graphs") or []) if isinstance(g, dict) and g.get("status") == "computed"])
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "video_id": result.get("video_id"),
        "mode": result.get("mode"),
        "saved_at": saved_at,
        "filename": str(filename),
        "width": source.get("width"),
        "height": source.get("height"),
        "fps": source.get("fps"),
        "duration_s": source.get("duration_s"),
        "summary": str(context.get("summary") or ""),
        "content_type": context.get("content_type"),
        "confidence_label": context.get("confidence_label"),
        "confidence": context.get("confidence"),
        "graph_profile": context.get("graph_profile"),
        "measurements": measurements,
        "graph_count": graph_count,
        "has_3d": bool(
            isinstance(result.get("world3d"), dict)
            and result["world3d"].get("status") not in (None, "disabled")
        ),
        "has_thumbnail": bool(result.get("video_id")),
    }


def save_analysis(
    result: dict[str, Any],
    *,
    request: dict[str, Any] | None = None,
    saved_at: float | None = None,
) -> dict[str, Any]:
    """Persist a completed Video Lab result and its lightweight summary."""
    analysis_id = require_safe_identifier(result.get("analysis_id"), "analysis_id")
    timestamp = float(saved_at if saved_at is not None else time.time())
    video_id = result.get("video_id")
    video: dict[str, Any] | None = None
    if isinstance(video_id, str) and is_safe_identifier(video_id):
        video = load_video_record_from_disk(video_id, data_directory())
    payload = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "saved_at": timestamp,
        "request": request or {},
        "result": result,
    }
    _atomic_write(_results_dir() / f"{analysis_id}.json", json.dumps(payload, separators=(",", ":")))
    summary = _summarize(result, saved_at=timestamp, video=video)
    _atomic_write(_index_dir() / f"{analysis_id}.json", json.dumps(summary, indent=2))
    return summary


def load_analysis(analysis_id: str) -> dict[str, Any] | None:
    if not is_safe_identifier(analysis_id):
        return None
    path = _results_dir() / f"{analysis_id}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    result = payload.get("result")
    if not isinstance(result, dict):
        return None
    return {
        **result,
        "saved_at": payload.get("saved_at"),
        "saved_request": payload.get("request") or {},
    }


def list_analyses(
    *,
    limit: int = 50,
    offset: int = 0,
    video_id: str | None = None,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in _index_dir().glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict) or not record.get("analysis_id"):
            continue
        if video_id and record.get("video_id") != video_id:
            continue
        if mode and record.get("mode") != mode:
            continue
        items.append(record)
    items.sort(key=lambda item: float(item.get("saved_at") or 0.0), reverse=True)
    return items[offset: offset + max(0, limit)]


def delete_analysis(analysis_id: str) -> bool:
    if not is_safe_identifier(analysis_id):
        return False
    removed = False
    for folder in (_results_dir(), _index_dir()):
        path = folder / f"{analysis_id}.json"
        if path.exists():
            path.unlink(missing_ok=True)
            removed = True
    return removed


def thumbnail_path(cache_key: str) -> Path:
    safe = require_safe_identifier(cache_key)
    return _thumbnail_dir() / f"{safe}.jpg"


def generate_thumbnail(video_path: Path, cache_key: str, *, force: bool = False) -> Path | None:
    """Create (or reuse) a 16:9 JPEG cover frame for a stored video."""
    if not video_path.exists():
        return None
    try:
        destination = thumbnail_path(cache_key)
    except ValueError:
        return None
    if destination.exists() and not force and destination.stat().st_size > 0:
        return destination
    try:
        import cv2

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return None
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target = int(frame_count * 0.15) if frame_count > 0 else 0
        if target > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = capture.read()
        if (not ok or frame is None) and target > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            return None
        # Center-crop to 16:9 so history cards have a consistent preview.
        target_ratio = 16.0 / 9.0
        ratio = width / float(height)
        if ratio > target_ratio:
            crop_w = int(round(height * target_ratio))
            x0 = max(0, (width - crop_w) // 2)
            frame = frame[:, x0: x0 + crop_w]
        elif ratio < target_ratio:
            crop_h = int(round(width / target_ratio))
            y0 = max(0, (height - crop_h) // 2)
            frame = frame[y0: y0 + crop_h, :]
        resized = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return None
        tmp = destination.with_suffix(".jpg.tmp")
        tmp.write_bytes(encoded.tobytes())
        tmp.replace(destination)
        return destination
    except Exception:  # noqa: BLE001 - thumbnail is best-effort
        return None


def context_cache_key(
    *,
    video_id: str,
    video_path: Path,
    bbox: tuple[int, int, int, int] | None,
    start_time_s: float,
    use_external_vision: bool | None,
) -> str:
    try:
        stat = video_path.stat()
        fingerprint = f"{stat.st_size}:{int(stat.st_mtime)}"
    except OSError:
        fingerprint = "missing"
    raw = json.dumps({
        "video_id": video_id,
        "fingerprint": fingerprint,
        "bbox": list(bbox) if bbox is not None else None,
        "start_time_s": round(float(start_time_s), 3),
        "external": use_external_vision,
    }, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cached_context(key: str) -> dict[str, Any] | None:
    path = _context_cache_dir() / f"{key}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cached_at = float(payload.get("cached_at") or 0.0)
    if time.time() - cached_at > CONTEXT_CACHE_TTL_S:
        return None
    context = payload.get("context")
    return context if isinstance(context, dict) else None


def save_cached_context(key: str, context: dict[str, Any]) -> None:
    try:
        _atomic_write(
            _context_cache_dir() / f"{key}.json",
            json.dumps({"cached_at": time.time(), "context": context}),
        )
    except OSError:
        pass
