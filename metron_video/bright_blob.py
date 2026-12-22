"""Bright-blob provider for high-contrast ball-like targets.

This provider detects a bright, low-saturation, roughly circular blob in a
fractional image region and reports its centroid. It is deliberately narrow:
it is useful for white balls and similar high-contrast targets in real footage
(for example the SAM 2 gallery juggling clip), and it is not a general object
detector. The reported score is the blob fill fraction (area divided by
bounding-box area), a provider diagnostic rather than a calibrated
probability.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .tracking import ON_MISSING_POLICIES, TrackedPoint, TrackingError, _finalize, validate_region

METRIC = "bright_blob_fill_fraction"
PROVIDER = "opencv_bright_blob"

# Morphology kernels are constant — allocate once, not per frame (the
# tracker runs them on every decoded frame of the video).
_MORPH_OPEN_KERNEL = np.ones((5, 5), np.uint8)
_MORPH_CLOSE_KERNEL = np.ones((9, 9), np.uint8)


def _validate_blob_params(
    *,
    min_area: int,
    max_area: int,
    value_min: int,
    saturation_max: int,
    min_aspect: float,
    max_aspect: float,
    min_fill: float,
    on_missing: str,
) -> None:
    if min_area < 1:
        raise TrackingError("min_area must be positive")
    if max_area < min_area:
        raise TrackingError("max_area must be at least min_area")
    if not 0 <= value_min <= 255:
        raise TrackingError("value_min must be within [0, 255]")
    if not 0 <= saturation_max <= 255:
        raise TrackingError("saturation_max must be within [0, 255]")
    if not 0.0 < min_aspect <= max_aspect:
        raise TrackingError("aspect bounds must satisfy 0 < min_aspect <= max_aspect")
    if not 0.0 < min_fill <= 1.0:
        raise TrackingError("min_fill must be within (0, 1]")
    if on_missing not in ON_MISSING_POLICIES:
        raise TrackingError(f"on_missing must be one of {', '.join(ON_MISSING_POLICIES)}")


def bright_blob_candidates(
    frame: np.ndarray,
    *,
    region: tuple[float, float, float, float],
    min_area: int,
    max_area: int,
    value_min: int,
    saturation_max: int,
    min_aspect: float,
    max_aspect: float,
    min_fill: float,
) -> list[tuple[float, float, float]]:
    """Return ``(x, y, fill_fraction)`` for every plausible bright blob."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = region
    left = max(0, min(int(round(x0 * width)), width - 1))
    top = max(0, min(int(round(y0 * height)), height - 1))
    right = max(left + 1, min(int(round(x1 * width)), width))
    bottom = max(top + 1, min(int(round(y1 * height)), height))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, value_min), (180, saturation_max, 255))
    if not (left == 0 and top == 0 and right == width and bottom == height):
        # Skip the region mask entirely for full-frame requests (the
        # default): it is a full-size allocation plus a full-size AND.
        region_mask = np.zeros_like(mask)
        region_mask[top:bottom, left:right] = 255
        mask = cv2.bitwise_and(mask, region_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_OPEN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_CLOSE_KERNEL)

    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates: list[tuple[int, float, float, float]] = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        box_width = int(stats[index, cv2.CC_STAT_WIDTH])
        box_height = int(stats[index, cv2.CC_STAT_HEIGHT])
        if area < min_area or area > max_area:
            continue
        if box_width < 3 or box_height < 3:
            continue
        aspect = box_width / max(box_height, 1)
        if aspect < min_aspect or aspect > max_aspect:
            continue
        fill = area / float(box_width * box_height)
        if fill < min_fill:
            continue
        candidates.append((area, float(centroids[index][0]), float(centroids[index][1]), fill))
    candidates.sort(key=lambda item: (-item[0], -item[3]))
    return [(x, y, fill) for _area, x, y, fill in candidates]


def _detect_bright_blob(
    frame: np.ndarray,
    *,
    region: tuple[float, float, float, float],
    min_area: int,
    max_area: int,
    value_min: int,
    saturation_max: int,
    min_aspect: float,
    max_aspect: float,
    min_fill: float,
) -> tuple[float, float, float] | None:
    """Return (centroid_x, centroid_y, fill_fraction) for the best blob."""
    candidates = bright_blob_candidates(
        frame,
        region=region,
        min_area=min_area,
        max_area=max_area,
        value_min=value_min,
        saturation_max=saturation_max,
        min_aspect=min_aspect,
        max_aspect=max_aspect,
        min_fill=min_fill,
    )
    return candidates[0] if candidates else None


def track_bright_blob(
    video_path: str | Path,
    *,
    region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    min_area: int = 50,
    max_area: int = 50000,
    value_min: int = 195,
    saturation_max: int = 45,
    min_aspect: float = 0.6,
    max_aspect: float = 1.6,
    min_fill: float = 0.45,
    on_missing: str = "omit",
):
    """Track a bright low-saturation blob and emit a ``TrackingResult``.

    ``region`` is a fractional rectangle (x0, y0, x1, y1) restricting the
    search area. Frames without a plausible blob are omitted, interpolated,
    or reported as an error according to ``on_missing`` (via the shared
    finalizer). The score is the blob fill fraction; it is not a probability.
    """
    validate_region(region)
    _validate_blob_params(
        min_area=min_area,
        max_area=max_area,
        value_min=value_min,
        saturation_max=saturation_max,
        min_aspect=min_aspect,
        max_aspect=max_aspect,
        min_fill=min_fill,
        on_missing=on_missing,
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")

    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    points: list[TrackedPoint] = []
    warnings: list[str] = []
    decoder_time_valid = True
    last_decoder_time = -1.0
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        timestamp_s = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0 or timestamp_s <= last_decoder_time:
            decoder_time_valid = False
        else:
            last_decoder_time = timestamp_s
        detection = _detect_bright_blob(
            frame,
            region=region,
            min_area=min_area,
            max_area=max_area,
            value_min=value_min,
            saturation_max=saturation_max,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            min_fill=min_fill,
        )
        if detection is None:
            warnings.append(f"frame {frame_index}: no plausible bright blob found")
        else:
            centroid_x, centroid_y, fill = detection
            points.append(
                TrackedPoint(
                    frame_index,
                    timestamp_s,
                    centroid_x,
                    centroid_y,
                    fill,
                    METRIC,
                    PROVIDER,
                )
            )
        frame_index += 1

    capture.release()
    frame_count = max(frame_index, 1)
    return _finalize(
        source_id=Path(video_path).name,
        points=points,
        frame_count=frame_count,
        width=width,
        height=height,
        fps=fps,
        decoder_time_valid=decoder_time_valid,
        warnings=warnings,
        on_missing=on_missing,
        metric=METRIC,
        provider=PROVIDER,
        reported_frames=reported_frames,
    )
