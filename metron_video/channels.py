"""Timestamped channel alignment (for example a sensor time series vs. video).

Alignment is reported as diagnostics only. Metron does not infer that two
aligned channels measure the same physical phenomenon; it reports matched
pairs, residual timing skew, and shared gaps so callers can decide whether a
combined inference is justified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class ChannelError(ValueError):
    """A channel series is malformed or cannot be aligned."""


@dataclass(frozen=True)
class AlignedChannel:
    name: str
    track_samples: int
    series_samples: int
    matched_samples: int
    unmatched_track_samples: int
    unmatched_series_samples: int
    max_skew_s: float
    median_skew_s: float | None
    skew_rms_s: float | None
    matched_pairs: tuple[tuple[float, float, float], ...]  # (track_t, series_t, value)
    warnings: tuple[str, ...]
    interpolation: str = "nearest"
    clock_offset_s: float = 0.0
    alignment_uncertainty_s: float | None = None
    source_interval_median_s: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "track_samples": self.track_samples,
            "series_samples": self.series_samples,
            "matched_samples": self.matched_samples,
            "unmatched_track_samples": self.unmatched_track_samples,
            "unmatched_series_samples": self.unmatched_series_samples,
            "max_skew_s": self.max_skew_s,
            "median_skew_s": self.median_skew_s,
            "skew_rms_s": self.skew_rms_s,
            "matched_pairs": [list(pair) for pair in self.matched_pairs],
            "warnings": list(self.warnings),
            "interpolation": self.interpolation,
            "clock_offset_s": self.clock_offset_s,
            "alignment_uncertainty_s": self.alignment_uncertainty_s,
            "source_interval_median_s": self.source_interval_median_s,
        }


def _validate_series(series: list[dict]) -> list[tuple[float, float]]:
    if not isinstance(series, list) or not series:
        raise ChannelError("channel series must be a non-empty list of {timestamp_s, value}")
    parsed: list[tuple[float, float]] = []
    for index, item in enumerate(series):
        if not isinstance(item, dict) or "timestamp_s" not in item or "value" not in item:
            raise ChannelError(f"series item {index} requires timestamp_s and value")
        timestamp = float(item["timestamp_s"])
        value = float(item["value"])
        if not math.isfinite(timestamp) or not math.isfinite(value):
            raise ChannelError(f"series item {index} has non-finite values")
        parsed.append((timestamp, value))
    parsed.sort(key=lambda pair: pair[0])
    if any(second[0] <= first[0] for first, second in zip(parsed, parsed[1:])):
        raise ChannelError("series timestamps must be strictly increasing")
    return parsed


def align_channels(
    track_timestamps: list[float],
    series: list[dict],
    *,
    name: str = "sensor",
    max_skew_s: float = 0.05,
    interpolation: str = "nearest",
    clock_offset_s: float = 0.0,
) -> AlignedChannel:
    """Align a sensor series to track timestamps by time.

    ``clock_offset_s`` is added to series timestamps before matching (use it to
    correct a known sensor-clock offset relative to the video clock).
    ``interpolation="nearest"`` matches nearest samples within ``max_skew_s``;
    ``"linear"`` linearly interpolates between bracketing samples and reports
    the sampling-limited alignment uncertainty. Matching is purely temporal;
    no physical association is inferred.
    """
    if max_skew_s < 0.0 or not math.isfinite(max_skew_s):
        raise ChannelError("max_skew_s must be a finite non-negative number")
    if interpolation not in ("nearest", "linear"):
        raise ChannelError("interpolation must be 'nearest' or 'linear'")
    if not math.isfinite(clock_offset_s):
        raise ChannelError("clock_offset_s must be finite")
    if not track_timestamps:
        raise ChannelError("track timestamps must be non-empty")
    if any(not math.isfinite(value) for value in track_timestamps):
        raise ChannelError("track timestamps must be finite")
    ordered_track = sorted(track_timestamps)
    parsed_raw = _validate_series(series)
    parsed_times = [pair[0] + float(clock_offset_s) for pair in parsed_raw]
    parsed = list(zip(parsed_times, [pair[1] for pair in parsed_raw]))
    series_times = [pair[0] for pair in parsed]
    intervals = [second - first for first, second in zip(series_times, series_times[1:])]
    if intervals:
        ordered_intervals = sorted(intervals)
        middle = len(ordered_intervals) // 2
        source_interval_median = (
            ordered_intervals[middle]
            if len(ordered_intervals) % 2
            else 0.5 * (ordered_intervals[middle - 1] + ordered_intervals[middle])
        )
    else:
        source_interval_median = None

    import bisect

    pairs: list[tuple[float, float, float]] = []
    skews: list[float] = []
    matched_series: set[int] = set()
    for timestamp in ordered_track:
        insertion = bisect.bisect_left(series_times, timestamp)
        if interpolation == "linear":
            if insertion < len(series_times) and abs(series_times[insertion] - timestamp) <= 1e-12:
                pairs.append((timestamp, timestamp, parsed[insertion][1]))
                skews.append(0.0)
                matched_series.add(insertion)
                continue
            if insertion <= 0 or insertion >= len(series_times):
                continue
            left = insertion - 1
            right = insertion
            t0, t1 = series_times[left], series_times[right]
            if t1 <= t0:
                continue
            fraction = (timestamp - t0) / (t1 - t0)
            value = parsed[left][1] + fraction * (parsed[right][1] - parsed[left][1])
            pairs.append((timestamp, timestamp, value))
            skews.append(0.0)
            matched_series.add(left)
            matched_series.add(right)
            continue
        candidates = []
        if insertion > 0:
            candidates.append(insertion - 1)
        if insertion < len(series_times):
            candidates.append(insertion)
        if not candidates:
            continue
        best = min(candidates, key=lambda i: abs(series_times[i] - timestamp))
        skew = series_times[best] - timestamp
        if abs(skew) <= max_skew_s:
            pairs.append((timestamp, series_times[best], parsed[best][1]))
            skews.append(skew)
            matched_series.add(best)

    warnings: list[str] = []
    median: float | None = None
    skew_rms: float | None = None
    alignment_uncertainty: float | None = None
    if not pairs:
        warnings.append(
            f"no {name} samples matched within {max_skew_s:g} s; channels are not time-aligned"
        )
    else:
        skews_sorted = sorted(skews)
        middle = len(skews_sorted) // 2
        median = (
            skews_sorted[middle]
            if len(skews_sorted) % 2
            else 0.5 * (skews_sorted[middle - 1] + skews_sorted[middle])
        )
        skew_rms = math.sqrt(sum(value * value for value in skews) / len(skews))
        if interpolation == "linear":
            alignment_uncertainty = (
                0.5 * source_interval_median if source_interval_median is not None else None
            )
            if alignment_uncertainty is not None and alignment_uncertainty > max_skew_s:
                warnings.append(
                    f"interpolated alignment uncertainty {alignment_uncertainty:.4f} s exceeds "
                    f"tolerance {max_skew_s:g} s; sample the channel more densely or increase max_skew_s"
                )
        else:
            alignment_uncertainty = max(abs(value) for value in skews)
            if skew_rms > 0.5 * max_skew_s:
                warnings.append(
                    f"alignment skew RMS {skew_rms:.4f} s is more than half the tolerance "
                    f"{max_skew_s:g} s; check clock alignment between channels"
                )
    return AlignedChannel(
        name=name,
        track_samples=len(ordered_track),
        series_samples=len(parsed),
        matched_samples=len(pairs),
        unmatched_track_samples=len(ordered_track) - len(pairs),
        unmatched_series_samples=len(parsed) - len(matched_series),
        max_skew_s=max_skew_s,
        median_skew_s=median,
        skew_rms_s=skew_rms,
        matched_pairs=tuple(pairs),
        warnings=tuple(warnings),
        interpolation=interpolation,
        clock_offset_s=float(clock_offset_s),
        alignment_uncertainty_s=alignment_uncertainty,
        source_interval_median_s=source_interval_median,
    )
