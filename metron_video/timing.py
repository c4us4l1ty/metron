"""Timestamp and sample-interval diagnostics for tracked observations.

Metron never discards source timing. This module quantifies whether decoder
presentation timestamps are usable, how much they jitter, and whether a
constant-FPS fallback was required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TimingReport:
    """Summary of the temporal sampling of a decoded sequence."""

    source: str
    sample_count: int
    dt_median_s: float | None
    dt_mean_s: float | None
    jitter_rms_s: float | None
    jitter_cv: float | None
    is_uniform: bool | None
    duplicate_count: int
    non_monotonic_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "sample_count": self.sample_count,
            "dt_median_s": self.dt_median_s,
            "dt_mean_s": self.dt_mean_s,
            "jitter_rms_s": self.jitter_rms_s,
            "jitter_cv": self.jitter_cv,
            "is_uniform": self.is_uniform,
            "duplicate_count": self.duplicate_count,
            "non_monotonic_count": self.non_monotonic_count,
        }

    def warnings(self) -> list[str]:
        messages: list[str] = []
        if self.non_monotonic_count:
            messages.append(
                f"timestamps were not strictly increasing in {self.non_monotonic_count} pair(s)"
            )
        if self.duplicate_count:
            messages.append(f"found {self.duplicate_count} duplicate timestamp pair(s)")
        if self.is_uniform is False:
            jitter = "n/a" if self.jitter_cv is None else f"{self.jitter_cv:.3f}"
            messages.append(
                "sampling was irregular: constant-dt assumptions are approximate "
                f"(jitter coefficient of variation {jitter})"
            )
        if (
            self.is_uniform
            and self.dt_median_s is not None
            and 0.9 <= self.dt_median_s <= 1.1
            and self.sample_count >= 3
        ):
            # Frame indices mislabelled as seconds are the classic
            # orders-of-magnitude error: acceleration scales with 1/dt², so a
            # 30 fps clip read at dt=1 s inflates every acceleration by 900x.
            messages.append(
                "median sample interval is ~1.0 s and perfectly uniform: "
                "timestamps look like frame indices rather than seconds — "
                "rescale time by the video fps before fitting (acceleration "
                "otherwise scales with fps²); ignore this if the source is a "
                "genuine 1 fps timelapse"
            )
        return messages


def analyze_timestamps(timestamps: list[float], *, uniform_cv_threshold: float = 0.02) -> TimingReport:
    """Compute interval statistics for an ordered list of source timestamps.

    A sequence is considered uniform when every interval is positive and the
    coefficient of variation of the intervals is at most ``uniform_cv_threshold``.
    Non-finite, zero, or decreasing timestamps are counted rather than raising.
    """
    if not timestamps:
        return TimingReport("unknown", 0, None, None, None, None, None, 0, 0)
    non_monotonic = 0
    duplicate = 0
    intervals: list[float] = []
    for first, second in zip(timestamps, timestamps[1:]):
        if not (math.isfinite(first) and math.isfinite(second)):
            non_monotonic += 1
            continue
        delta = second - first
        if delta < 0.0:
            non_monotonic += 1
        elif delta == 0.0:
            duplicate += 1
        else:
            intervals.append(delta)
    if not intervals:
        return TimingReport("unknown", len(timestamps), None, None, None, None, None, duplicate, non_monotonic)
    ordered = sorted(intervals)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])
    mean = sum(intervals) / len(intervals)
    variance = sum((value - mean) ** 2 for value in intervals) / len(intervals)
    jitter_rms = math.sqrt(variance)
    jitter_cv = jitter_rms / mean if mean > 0.0 else None
    is_uniform = (
        non_monotonic == 0
        and duplicate == 0
        and jitter_cv is not None
        and jitter_cv <= uniform_cv_threshold
    )
    return TimingReport(
        source="decoder_presentation_timestamp",
        sample_count=len(timestamps),
        dt_median_s=median,
        dt_mean_s=mean,
        jitter_rms_s=jitter_rms,
        jitter_cv=jitter_cv,
        is_uniform=is_uniform,
        duplicate_count=duplicate,
        non_monotonic_count=non_monotonic,
    )


def source_timing_from_points(points: list[object], *, uniform_cv_threshold: float = 0.02) -> dict[str, object]:
    """Estimate source timing quality from observed ``(frame_index, timestamp_s)`` pairs.

    When a tracker omits frames, naive timestamp intervals between consecutive
    observed points include gaps and look irregular even for a perfectly uniform
    source clock. Dividing elapsed time by the frame-index step recovers the
    source per-frame interval for every observed pair, so decoder timing
    quality can be evaluated independently from detection coverage.
    """
    intervals: list[float] = []
    duplicate = 0
    non_monotonic = 0
    previous = None
    for point in points:
        try:
            frame_index = int(getattr(point, "frame_index"))
            timestamp = float(getattr(point, "timestamp_s"))
        except (AttributeError, TypeError, ValueError):
            continue
        if previous is not None:
            prev_index, prev_time = previous
            delta_index = frame_index - prev_index
            delta_time = timestamp - prev_time
            if not (math.isfinite(timestamp) and math.isfinite(prev_time)):
                non_monotonic += 1
            elif delta_index <= 0 or delta_time < 0.0:
                non_monotonic += 1
            elif delta_time == 0.0:
                duplicate += 1
            else:
                intervals.append(delta_time / delta_index)
        previous = (frame_index, timestamp)
    if not intervals:
        return {
            "source": "source_frame_clock",
            "sample_count": len(points),
            "dt_median_s": None,
            "dt_mean_s": None,
            "jitter_rms_s": None,
            "jitter_cv": None,
            "is_uniform": None,
            "duplicate_count": duplicate,
            "non_monotonic_count": non_monotonic,
        }
    ordered = sorted(intervals)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])
    mean = sum(intervals) / len(intervals)
    variance = sum((value - mean) ** 2 for value in intervals) / len(intervals)
    jitter_rms = math.sqrt(variance)
    jitter_cv = jitter_rms / mean if mean > 0.0 else None
    return {
        "source": "source_frame_clock",
        "sample_count": len(points),
        "dt_median_s": median,
        "dt_mean_s": mean,
        "jitter_rms_s": jitter_rms,
        "jitter_cv": jitter_cv,
        "is_uniform": (
            non_monotonic == 0
            and duplicate == 0
            and jitter_cv is not None
            and jitter_cv <= uniform_cv_threshold
        ),
        "duplicate_count": duplicate,
        "non_monotonic_count": non_monotonic,
    }


def timestamp_basis_is_valid(timestamps: list[float]) -> bool:
    """True when timestamps are all finite, non-negative, and strictly increasing."""
    if not timestamps:
        return False
    if any((not math.isfinite(value)) or value < 0.0 for value in timestamps):
        return False
    return all(second > first for first, second in zip(timestamps, timestamps[1:]))
