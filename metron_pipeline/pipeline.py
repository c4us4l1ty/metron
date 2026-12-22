"""Track-analysis helpers shared by the video Lab.

This module no longer hosts the one-command pipeline CLI (removed with the
non-frontend pipeline endpoints); it keeps the calibration validation, the
apex arc segmentation helpers, and ``_analyze_track`` used by
``metron_pipeline.video_lab``.
"""

from __future__ import annotations

import csv as csv_module
import io
import math
from typing import Any

import numpy as np

from metron_api.kernel import run_kernel

from .derived import derive_metrics


def _validate_calibration(calibration: dict[str, float] | None) -> dict[str, float] | None:
    if calibration is None:
        return None
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be an object or null")
    required = ("reference_px", "reference_m", "origin_x", "origin_y")
    missing = [key for key in required if key not in calibration]
    if missing:
        raise ValueError(f"calibration is missing required field(s): {', '.join(missing)}")
    values = {key: float(calibration[key]) for key in required}
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("calibration values must be finite")
    if values["reference_px"] <= 0.0 or values["reference_m"] <= 0.0:
        raise ValueError("calibration reference lengths must be positive")
    return values




DEFAULT_MIN_ARC_POINTS = 8
DEFAULT_ARC_PROMINENCE = 0.05


def _moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1 or len(values) < window:
        return list(values)
    half = window // 2
    result: list[float] = []
    for index in range(len(values)):
        low = max(0, index - half)
        high = min(len(values), index + half + 1)
        result.append(sum(values[low:high]) / (high - low))
    return result


def vertical_direction_changes(points: list[Any], *, window: int = 5) -> int:
    """Count sign changes of the smoothed vertical velocity.

    Uses a short moving-average smoothing window so that per-frame centroid
    jitter does not create spurious reversals. A change is only counted when
    the vertical displacement on both sides of the window exceeds 1% of the
    track's vertical extent.
    """
    if len(points) < window + 2:
        return 0
    ys = [float(point.y_px) for point in points]
    extent = max(ys) - min(ys)
    if extent <= 0.0:
        return 0
    smoothed = _moving_average(ys, window)
    half = window // 2
    changes = 0
    previous_sign = 0
    for index in range(half, len(ys) - half):
        delta = smoothed[index] - smoothed[index - 1]
        if abs(delta) < 0.01 * extent:
            continue
        sign = 1 if delta > 0.0 else -1
        if previous_sign != 0 and sign != previous_sign:
            changes += 1
        previous_sign = sign
    return changes


def segment_track_at_apexes(
    points: list[Any],
    *,
    window: int = 5,
    min_arc_points: int = DEFAULT_MIN_ARC_POINTS,
    prominence_fraction: float = DEFAULT_ARC_PROMINENCE,
) -> list[list[Any]]:
    """Split a track into arcs at local minima of the vertical coordinate.

    In image coordinates a smaller ``y`` is higher, so a local minimum of ``y``
    is an apex of the trajectory. Apex candidates that do not rise by at least
    ``prominence_fraction`` of the track's vertical extent on both sides are
    discarded as jitter, and candidates closer than ``min_arc_points`` are
    merged. Returns the point spans between consecutive accepted apexes.
    """
    if len(points) < min_arc_points + 2:
        return []
    ys = [float(point.y_px) for point in points]
    extent = max(ys) - min(ys)
    if extent <= 0.0:
        return []
    smoothed = _moving_average(ys, window)
    interior = [
        index
        for index in range(1, len(smoothed) - 1)
        if smoothed[index] <= smoothed[index - 1] and smoothed[index] <= smoothed[index + 1]
    ]
    # Track endpoints are natural arc boundaries even when they are not local
    # minima; they only need to rise on their interior side.
    candidates = [0] + interior + [len(smoothed) - 1]
    apexes: list[int] = []
    for index in candidates:
        threshold = prominence_fraction * extent
        left_rise = max(smoothed[: index + 1]) - smoothed[index]
        right_rise = max(smoothed[index:]) - smoothed[index]
        if index == 0:
            if right_rise < threshold:
                continue
        elif index == len(smoothed) - 1:
            if left_rise < threshold:
                continue
        elif left_rise < threshold or right_rise < threshold:
            continue
        if apexes and index - apexes[-1] < min_arc_points:
            if smoothed[index] < smoothed[apexes[-1]]:
                apexes[-1] = index
            continue
        apexes.append(index)
    segments: list[list[Any]] = []
    for left, right in zip(apexes, apexes[1:]):
        if right - left + 1 >= min_arc_points:
            segments.append(points[left : right + 1])
    return segments


def _points_to_csv(points: list[Any], source_id: str) -> str:
    buffer = io.StringIO()
    writer = csv_module.writer(buffer, lineterminator="\n")
    writer.writerow((
        "id", "source_id", "timestamp_s", "x_px", "y_px",
        "perception_score", "perception_score_metric", "perception_provider",
    ))
    for point in points:
        has_score = point.match_score is not None
        writer.writerow((
            f"frame-{point.frame_index}", source_id,
            f"{point.timestamp_s:.9f}", f"{point.x_px:.6f}", f"{point.y_px:.6f}",
            f"{point.match_score:.8f}" if has_score else "",
            point.score_metric if has_score else "",
            point.score_provider if has_score else "",
        ))
    return buffer.getvalue()


def _vertical_velocity_at(points: list[Any], at: float) -> float | None:
    """Vertical velocity at ``at`` from a local polynomial fit.

    A quadratic fit over the surrounding arc is preferred (the ballistic model
    is the right local shape); a linear fit is the fallback for very short
    segments. This is an estimate of the impact speed, not a kernel
    measurement.
    """
    if len(points) < 2:
        return None
    times = np.asarray([point.timestamp_s for point in points], dtype=float)
    values = np.asarray([point.y_px for point in points], dtype=float)
    degree = 2 if len(points) >= 4 else 1
    try:
        coefficients = np.polyfit(times, values, degree)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if degree == 2:
        return float(2.0 * coefficients[0] * at + coefficients[1])
    return float(coefficients[0])


def _pre_post_vertical_velocity(
    points: list[Any],
    window: list[float] | None,
    *,
    samples: int = 12,
) -> tuple[float | None, float | None]:
    if not window:
        return None, None
    start, end = window
    pre = [point for point in points if point.timestamp_s <= start][-samples:]
    post = [point for point in points if point.timestamp_s >= end][:samples]
    pre_velocity = _vertical_velocity_at(pre, start)
    post_velocity = _vertical_velocity_at(post, end)
    return pre_velocity, post_velocity


def _half_arc_gravity(points: list[Any], window: list[float] | None) -> float | None:
    """Gravity estimate from the bounce-free halves of an arc.

    An apex-to-apex arc contains an impact cusp, so a single quadratic over the
    whole arc is misspecified (it reports a spurious hump). The pre- and
    post-impact halves are each clean parabolas, so their fitted curvature is
    the physically meaningful estimate.
    """
    if not window:
        return None
    start, end = window
    estimates: list[float] = []
    for subset in (
        [point for point in points if point.timestamp_s <= start],
        [point for point in points if point.timestamp_s >= end],
    ):
        if len(subset) < 5:
            continue
        times = np.asarray([point.timestamp_s for point in subset], dtype=float)
        values = np.asarray([point.y_px for point in subset], dtype=float)
        try:
            coefficients = np.polyfit(times, values, 2)
        except (np.linalg.LinAlgError, ValueError):
            continue
        estimates.append(abs(2.0 * coefficients[0]))
    return float(np.median(estimates)) if estimates else None


def analyze_arc(
    points: list[Any],
    *,
    analysis_id: str,
    source_id: str,
    use_rust: bool = True,
) -> dict[str, Any] | None:
    """Run the single-arc bounce detector on one arc and summarize the result."""
    if len(points) < 4:
        return None
    invocation = run_kernel(
        _points_to_csv(points, source_id),
        analysis_id=analysis_id,
        confidence_level=0.95,
        acceleration_significance=0.05,
        use_rust=use_rust,
    )
    world = invocation.envelope.get("world_model", {})
    events = list(world.get("event_hypotheses", []))
    measurements = {item["id"]: item for item in world.get("measurements", [])}
    bounce = measurements.get("bounce-velocity-change")
    value = bounce.get("value") if bounce else None
    window = [events[0].get("start_time_s"), events[0].get("end_time_s")] if events else None
    pre_velocity, post_velocity = _pre_post_vertical_velocity(points, window)
    restitution = None
    if pre_velocity is not None and post_velocity is not None and abs(pre_velocity) > 1e-9:
        restitution = abs(post_velocity) / abs(pre_velocity)
    acceleration_measurement = measurements.get("quadratic-acceleration")
    acceleration = acceleration_measurement.get("value") if acceleration_measurement else None
    gravity = _half_arc_gravity(points, window)
    return {
        "first_frame": points[0].frame_index,
        "last_frame": points[-1].frame_index,
        "point_count": len(points),
        "start_time_s": points[0].timestamp_s,
        "end_time_s": points[-1].timestamp_s,
        "event_status": events[0].get("event_status") if events else None,
        "event_window_s": window,
        "velocity_change": value,
        "vertical_velocity_change": value[1] if isinstance(value, list) and len(value) > 1 else None,
        "pre_vertical_velocity": pre_velocity,
        "post_vertical_velocity": post_velocity,
        "coefficient_of_restitution": restitution,
        "vertical_acceleration_px_s2": (
            acceleration[1] if isinstance(acceleration, list) and len(acceleration) > 1 else None
        ),
        "gravity_px_s2": gravity,
        "backend": invocation.backend,
    }


def _analyze_track(
    track: Any,
    *,
    source_id: str,
    analysis_id: str,
    calibration: dict[str, float] | None,
    segment_arcs: bool,
    use_rust: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, dict[str, Any]]:
    """Run the kernel on one track, split it into arcs, and derive estimates."""
    invocation = run_kernel(
        _points_to_csv(list(track.points), source_id),
        analysis_id=analysis_id,
        calibration=calibration,
        confidence_level=0.95,
        acceleration_significance=0.05,
        use_rust=use_rust,
    )
    arcs: list[dict[str, Any]] | None = None
    if segment_arcs:
        arcs = []
        for index, segment in enumerate(segment_track_at_apexes(list(track.points))):
            outcome = analyze_arc(
                segment,
                analysis_id=f"{analysis_id}-arc{index}",
                source_id=source_id,
                use_rust=use_rust,
            )
            if outcome is not None:
                arcs.append(outcome)
    return invocation.envelope, arcs, derive_metrics(track, arcs, calibration=calibration)


