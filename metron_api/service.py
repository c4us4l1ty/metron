"""Analysis orchestration shared by the API and job worker.

Converts a validated analysis request into observations (via uploaded CSV,
inline observations, or video tracking), runs timestamp diagnostics, invokes
the measurement kernel, and returns a structured payload with warnings.
"""

from __future__ import annotations

import csv as csv_module
import io
import math
from pathlib import Path
from typing import Any, Callable

from .kernel import KernelError, parse_csv, run_kernel

try:  # pragma: no cover - optional import path at runtime
    from metron_video.timing import TimingReport, analyze_timestamps
except Exception:  # pragma: no cover
    TimingReport = None  # type: ignore
    analyze_timestamps = None  # type: ignore


OBSERVATION_FRAMES = ("image_px",)


def observations_to_csv(observations: list[dict[str, Any]]) -> str:
    """Serialize observation dictionaries into the kernel CSV format."""
    if any(not isinstance(observation, dict) for observation in observations):
        raise KernelError("each observation must be a JSON object")
    buffer = io.StringIO()
    writer = csv_module.writer(buffer, lineterminator="\n")
    scored = any(observation.get("perception_score") for observation in observations)
    if scored:
        writer.writerow([
            "id", "source_id", "timestamp_s", "x_px", "y_px",
            "perception_score", "perception_score_metric", "perception_provider",
        ])
    else:
        writer.writerow(["id", "source_id", "timestamp_s", "x_px", "y_px"])
    for observation in observations:
        observation_label = observation.get("id")
        coordinates = observation.get("coordinates")
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 2:
            raise KernelError(f"observation {observation_label!r} must have two planar coordinates")
        try:
            x, y = (float(coordinates[0]), float(coordinates[1]))
        except (TypeError, ValueError) as error:
            raise KernelError(
                f"observation {observation_label!r} coordinates must be numbers, got {coordinates!r}"
            ) from error
        if "timestamp_s" not in observation:
            raise KernelError(f"observation {observation_label!r} requires timestamp_s")
        try:
            timestamp = float(observation["timestamp_s"])
        except (TypeError, ValueError) as error:
            raise KernelError(
                f"observation {observation_label!r} timestamp_s must be a number, "
                f"got {observation['timestamp_s']!r}"
            ) from error
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(timestamp)):
            raise KernelError("observation coordinates and timestamps must be finite")
        source_id = str(observation.get("source_id") or "")
        observation_id = str(observation.get("id") or "")
        if not observation_id.strip() or not source_id.strip():
            raise KernelError("observation id and source_id cannot be empty")
        frame = str(observation.get("coordinate_frame") or "image_px")
        if frame != "image_px":
            # The kernel CSV channel has no frame column: parse_csv always
            # labels rows image_px, so any other frame would be silently
            # reinterpreted as pixels (and re-calibrated on top). Reject
            # instead of fabricating provenance.
            raise KernelError(
                f"observation {observation_id!r} has coordinate_frame {frame!r}; "
                "inline observations must be in image_px because the kernel "
                "input format carries no coordinate-frame metadata"
            )
        if scored:
            score = observation.get("perception_score")
            if score:
                if not isinstance(score, dict):
                    raise KernelError(f"observation {observation_id!r} perception_score must be an object or null")
                try:
                    score_value = float(score["value"])
                    metric = str(score["metric"]).strip()
                    provider = str(score["provider"]).strip()
                except (KeyError, TypeError, ValueError) as error:
                    raise KernelError(
                        f"observation {observation_id!r} perception_score requires value, metric, and provider"
                    ) from error
                if not math.isfinite(score_value) or not metric or not provider:
                    raise KernelError(
                        f"observation {observation_id!r} has an invalid perception_score"
                    )
                writer.writerow([
                    observation_id, source_id, repr(timestamp), repr(x), repr(y),
                    repr(score_value), metric, provider,
                ])
            else:
                writer.writerow([observation_id, source_id, repr(timestamp), repr(x), repr(y), "", "", ""])
        else:
            writer.writerow([observation_id, source_id, repr(timestamp), repr(x), repr(y)])
    return buffer.getvalue()


def coerce_number(value: Any, field: str) -> float:
    """Coerce ``value`` to a float or raise ``KernelError``.

    ``float()`` raises ``TypeError``/``ValueError`` on ``None`` and on
    non-numeric strings. Those escape every request-level handler and surface
    as ``500 internal_error`` — which is exactly what a client sending an
    explicit JSON ``null`` (an emptied form field, a ``NaN`` serialised by
    ``JSON.stringify``) would get. Converting them here turns the failure into
    a ``422`` with a message that names the offending field.
    """
    if value is None:
        raise KernelError(f"{field} must be a number, not null")
    if isinstance(value, bool):
        raise KernelError(f"{field} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise KernelError(f"{field} must be a number, got {value!r}") from error
    if not math.isfinite(number):
        raise KernelError(f"{field} must be a finite number")
    return number


def optional_number(mapping: dict[str, Any], field: str, default: float) -> float:
    """Read an optional numeric field from a request mapping.

    A missing key *and* an explicit JSON ``null`` both mean "not provided" and
    fall back to ``default``. ``dict.get(key, default)`` alone is not enough:
    the default only applies when the key is absent, so ``null`` reaches
    ``float()`` and crashes.
    """
    value = mapping.get(field, default)
    if value is None:
        return default
    return coerce_number(value, field)


def _validate_calibration(calibration: Any) -> dict[str, float] | None:
    if calibration is None:
        return None
    if not isinstance(calibration, dict):
        raise KernelError("calibration must be an object or null")
    required = ("reference_px", "reference_m", "origin_x", "origin_y")
    missing = [key for key in required if key not in calibration]
    if missing:
        raise KernelError(f"calibration is missing required field(s): {', '.join(missing)}")
    validated = {key: coerce_number(calibration[key], f"calibration.{key}") for key in required}
    if validated["reference_px"] <= 0.0 or validated["reference_m"] <= 0.0:
        raise KernelError("calibration reference lengths must be positive")
    return validated


def _timing_summary(observations: list[dict[str, Any]]) -> dict[str, Any]:
    timestamps = [float(observation["timestamp_s"]) for observation in observations]
    if analyze_timestamps is None:
        return {"sample_count": len(timestamps)}
    # Preserve source order so duplicate and non-monotonic diagnostics are not
    # hidden by sorting before analysis.
    report = analyze_timestamps(timestamps)
    summary = report.to_dict()
    summary["warnings"] = report.warnings()
    return summary


def _track_video(
    request: dict[str, Any],
    upload_dir: Path,
    progress: Callable[[dict[str, Any]], None],
) -> tuple[str, dict[str, Any], list[str]]:
    from metron_video import (
        OPENCV_TRACKER_METHODS,
        TrackingError,
        track_bright_blob,
        track_motion_blobs,
        track_opencv_tracker,
        track_optical_flow,
        track_sam2,
        track_template,
    )

    video_spec = request["input"]
    video_path = video_spec.get("path")
    if not video_path:
        raise KernelError("video input requires a 'path'")
    path = Path(video_path)
    if not path.is_file():
        raise KernelError(f"video does not exist: {path}")
    method = str(video_spec.get("method", "template"))
    tracker_options = dict(video_spec.get("tracking") or {})
    bbox: tuple[int, int, int, int] | None = None
    if method not in ("bright_blob", "motion"):
        bbox_raw = video_spec.get("bbox")
        if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
            raise KernelError(
                "video input requires a 4-element bbox [x, y, width, height] for "
                f"method {method!r}"
            )
        bbox = tuple(int(round(float(value))) for value in bbox_raw)
    region = video_spec.get("region")
    if method in ("bright_blob", "motion") and region is not None:
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            raise KernelError("region must be a 4-element list of fractions [x0, y0, x1, y1]")
        tracker_options["region"] = tuple(float(value) for value in region)
    progress({"stage": "tracking", "method": method})
    try:
        if method == "template":
            result = track_template(path, bbox, **tracker_options)
        elif method == "optical_flow":
            result = track_optical_flow(path, bbox, **tracker_options)
        elif method in OPENCV_TRACKER_METHODS:
            result = track_opencv_tracker(path, bbox, method=method, **tracker_options)
        elif method == "bright_blob":
            result = track_bright_blob(path, **tracker_options)
        elif method == "motion":
            result = track_motion_blobs(path, **tracker_options)
        elif method == "sam2":
            sam2_options = dict(video_spec.get("sam2") or {})
            result = track_sam2(path, bbox, **sam2_options)
        else:
            raise KernelError(f"unknown video tracking method: {method}")
    except TrackingError as error:
        raise KernelError(str(error)) from error
    except TypeError as error:
        raise KernelError(f"invalid tracking options: {error}") from error
    buffer = io.StringIO()
    result.write_csv(buffer)
    csv_text = buffer.getvalue()
    metadata = {
        "method": method,
        "source_id": result.source_id,
        "width": result.width,
        "height": result.height,
        "fps": result.fps,
        "time_basis": result.time_basis,
        "failure_status": result.failure_status,
        "point_count": len(result.points),
        "timing": result.timing.to_dict() if result.timing is not None else None,
    }
    warnings = list(result.warnings)
    return csv_text, metadata, warnings


def execute_analysis(
    request: dict[str, Any],
    upload_dir: Path,
    progress: Callable[[dict[str, Any]], None],
    *,
    timing_analyzer: Callable[[list[float]], Any] | None = None,
) -> dict[str, Any]:
    """Execute one analysis request and return the job payload."""
    if not isinstance(request, dict):
        raise KernelError("analysis request must be an object")
    input_spec = request.get("input")
    if not isinstance(input_spec, dict):
        raise KernelError("analysis request requires an 'input' object")
    analysis_id = str(request.get("analysis_id") or "analysis")
    calibration = _validate_calibration(request.get("calibration"))
    confidence_level = optional_number(request, "confidence_level", 0.95)
    acceleration_significance = optional_number(request, "acceleration_significance", 0.05)
    if not (0.0 < confidence_level < 1.0):
        raise KernelError("confidence_level must be strictly between 0 and 1")
    if not (0.0 < acceleration_significance < 1.0):
        raise KernelError("acceleration_significance must be strictly between 0 and 1")

    warnings: list[str] = []
    tracking_metadata: dict[str, Any] | None = None
    input_type = input_spec.get("type", "csv")

    if input_type == "csv":
        csv_text = input_spec.get("csv_text")
        if csv_text is None and input_spec.get("path"):
            csv_text = Path(input_spec["path"]).read_text()
        if not isinstance(csv_text, str):
            raise KernelError("csv input requires 'csv_text' or 'path'")
        observations = parse_csv(csv_text)
    elif input_type == "observations":
        observations = input_spec.get("observations")
        if not isinstance(observations, list) or not observations:
            raise KernelError("observations input requires a non-empty 'observations' list")
        csv_text = observations_to_csv(observations)
        observations = parse_csv(csv_text)
    elif input_type == "video":
        csv_text, tracking_metadata, tracking_warnings = _track_video(request, upload_dir, progress)
        observations = parse_csv(csv_text)
        warnings.extend(tracking_warnings)
    else:
        raise KernelError(f"unsupported input type: {input_type}")

    timestamps = [float(observation["timestamp_s"]) for observation in observations]
    if any(not math.isfinite(value) for value in timestamps):
        raise KernelError("timestamps must be finite")
    if any(second <= first for first, second in zip(timestamps, timestamps[1:])):
        warnings.append("input timestamps were not strictly increasing; kernel will sort or reject")

    if timing_analyzer is None:
        timing = _timing_summary(observations)
    else:
        timing = timing_analyzer(timestamps)
    warnings.extend(timing.get("warnings", []) if isinstance(timing, dict) else [])

    progress({"stage": "measuring", "observation_count": len(observations)})
    invocation = run_kernel(
        csv_text,
        analysis_id=analysis_id,
        calibration=calibration,
        confidence_level=confidence_level,
        acceleration_significance=acceleration_significance,
    )
    if invocation.backend != "rust":
        warnings.append(
            f"measurement kernel ran on the {invocation.backend} backend; "
            "build the Rust kernel for production results"
        )
    envelope = invocation.envelope
    world_model = envelope.get("world_model", {})
    progress_payload = {
        "stage": "complete",
        "kernel_backend": invocation.backend,
        "observation_count": len(world_model.get("observations", [])),
        "measurement_count": len(world_model.get("measurements", [])),
        "event_count": len(world_model.get("event_hypotheses", [])),
        "timing": timing,
        "tracking": tracking_metadata,
    }
    return {
        "result": envelope,
        "warnings": warnings,
        "progress": progress_payload,
        "observations_csv": csv_text,
    }


def summarize_result(envelope: dict[str, Any], *, warnings: list[str] | None = None) -> dict[str, Any]:
    """Compact human-readable summary derived from a result envelope."""
    world = envelope.get("world_model", {})
    measurements = world.get("measurements", [])
    events = world.get("event_hypotheses", [])
    return {
        "schema_version": envelope.get("schema_version"),
        "analysis_id": envelope.get("analysis_id"),
        "observation_count": len(world.get("observations", [])),
        "entity_count": len(world.get("entities", [])),
        "calibration_count": len(world.get("calibrations", [])),
        "measurements": [
            {
                "id": item.get("id"),
                "quantity": item.get("quantity"),
                "value": item.get("value"),
                "uncertainty": item.get("uncertainty"),
                "unit": item.get("unit"),
                "status": item.get("status"),
                "event_status": item.get("event_status"),
            }
            for item in measurements
        ],
        "events": [
            {
                "id": item.get("id"),
                "event_type": item.get("event_type"),
                "start_time_s": item.get("start_time_s"),
                "end_time_s": item.get("end_time_s"),
                "event_status": item.get("event_status"),
            }
            for item in events
        ],
        "warnings": list(warnings or []),
    }
