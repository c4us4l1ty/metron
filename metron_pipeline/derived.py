"""Derived physical quantities computed from a track and its arc analyses.

These are estimates derived from the measurement envelope and the raw track,
not new kernel measurements. They are labelled as estimates and are only
produced when the supporting evidence exists.
"""

from __future__ import annotations

import math
import statistics
from typing import Any


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def derive_metrics(
    track: Any,
    arcs: list[dict[str, Any]] | None,
    *,
    calibration: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Summarize a track and its per-arc bounce analyses.

    ``calibration`` is ``{reference_px, reference_m, origin_x, origin_y}``; when
    supplied, pixel quantities are also reported in meters/meters-per-second.
    """
    points = list(track.points)
    ys = [point.y_px for point in points]
    xs = [point.x_px for point in points]
    dt_values = [
        second.timestamp_s - first.timestamp_s
        for first, second in zip(points, points[1:])
        if second.timestamp_s > first.timestamp_s
    ]
    speeds = []
    for first, second in zip(points, points[1:]):
        dt = second.timestamp_s - first.timestamp_s
        if dt > 0:
            speeds.append(math.hypot(second.x_px - first.x_px, second.y_px - first.y_px) / dt)

    arcs = list(arcs or [])
    confirmed = [arc for arc in arcs if arc.get("event_status") == "confirmed"]
    provisional = [arc for arc in arcs if arc.get("event_status") == "provisional"]
    bounce_times = sorted(
        0.5 * (arc["event_window_s"][0] + arc["event_window_s"][1])
        for arc in confirmed
        if arc.get("event_window_s")
    )
    intervals = [later - earlier for earlier, later in zip(bounce_times, bounce_times[1:])]
    restitution = [
        arc["coefficient_of_restitution"]
        for arc in confirmed
        if arc.get("coefficient_of_restitution") is not None
    ]
    velocity_changes = [
        arc["vertical_velocity_change"]
        for arc in confirmed
        if arc.get("vertical_velocity_change") is not None
    ]
    # Prefer confirmed arcs for the gravity estimate: their ballistic fit is
    # the most credible. Fall back to every arc when nothing was confirmed.
    gravity_source = confirmed or arcs
    accelerations = [
        arc["gravity_px_s2"]
        for arc in gravity_source
        if arc.get("gravity_px_s2") is not None
    ]

    speeds_sorted = sorted(speeds)
    peak_index = max(0, min(len(speeds_sorted) - 1, int(round(0.95 * (len(speeds_sorted) - 1)))))

    metrics: dict[str, Any] = {
        "arc_count": len(arcs),
        "confirmed_bounce_count": len(confirmed),
        "provisional_bounce_count": len(provisional),
        "bounce_times_s": bounce_times,
        "bounce_interval_s_median": _median(intervals),
        "coefficient_of_restitution_median": _median(restitution),
        "vertical_velocity_change_px_s_median": _median(velocity_changes),
        "gravity_px_s2_median": _median(accelerations),
        "vertical_range_px": (max(ys) - min(ys)) if ys else None,
        "horizontal_range_px": (max(xs) - min(xs)) if xs else None,
        "peak_speed_px_s": speeds_sorted[peak_index] if speeds_sorted else None,
        "median_speed_px_s": _median(speeds),
        "median_dt_s": _median(dt_values),
        "estimate_basis": [
            "coefficient of restitution is estimated from local pre/post impact vertical speeds",
            "gravity is the median per-arc fitted vertical acceleration magnitude",
            "estimates are derived from the track and are not kernel measurements",
        ],
    }

    if calibration is not None:
        meters_per_pixel = float(calibration["reference_m"]) / float(calibration["reference_px"])
        metrics["meters_per_pixel"] = meters_per_pixel
        if metrics["gravity_px_s2_median"] is not None:
            metrics["gravity_m_s2_median"] = metrics["gravity_px_s2_median"] * meters_per_pixel
        if metrics["peak_speed_px_s"] is not None:
            metrics["peak_speed_m_s"] = metrics["peak_speed_px_s"] * meters_per_pixel
        if metrics["vertical_velocity_change_px_s_median"] is not None:
            metrics["impact_speed_change_m_s_median"] = (
                abs(metrics["vertical_velocity_change_px_s_median"]) * meters_per_pixel
            )
        if metrics["vertical_range_px"] is not None:
            metrics["vertical_range_m"] = metrics["vertical_range_px"] * meters_per_pixel
    return metrics
