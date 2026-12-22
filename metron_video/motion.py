"""Promptless moving-blob provider using background subtraction.

This provider needs no first-frame box: it assumes a mostly static camera,
learns a background model with OpenCV's MOG2 subtractor, and reports the
largest plausible moving blob in a fractional search region. It is the fast
path for "something is moving in an otherwise static scene" (a person walking,
a ball rolling across a fixed camera). It is not a detector and carries no
object identity: it reports whatever moves, and it will report the whole scene
if the camera itself moves.

The reported score is the blob fill fraction (area divided by bounding-box
area), a provider diagnostic rather than a calibrated probability.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .tracking import ON_MISSING_POLICIES, TrackedPoint, TrackingError, _finalize, validate_region

__all__ = [
    "CameraStabilizer",
    "METRIC",
    "PROVIDER",
    "plausible_blobs",
    "track_motion_blobs",
]

METRIC = "motion_blob_fill_fraction"
PROVIDER = "opencv_mog2_motion"


def _validate_compensation(compensate_camera: bool, camera_motion_min_response: float) -> None:
    if not isinstance(compensate_camera, bool):
        raise TrackingError("compensate_camera must be a boolean")
    if not math.isfinite(camera_motion_min_response) or not 0.0 <= camera_motion_min_response <= 1.0:
        raise TrackingError("camera_motion_min_response must be finite and within [0, 1]")


class CameraStabilizer:
    """Estimate global translation with phase correlation and warp frames.

    This is a lightweight camera-motion compensator for mostly planar
    translation (pan). It is disabled by default because moving backgrounds
    require an explicit opt-in; rotation/zoom/parallax are not corrected and
    the stabilized coordinate frame is the first frame's image plane.
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        min_response: float = 0.1,
        max_shift_fraction: float = 0.25,
    ):
        _validate_compensation(True, min_response)
        self.width = int(width)
        self.height = int(height)
        self.min_response = float(min_response)
        self.max_shift_fraction = float(max_shift_fraction)
        self.previous_gray: np.ndarray | None = None
        self.window = cv2.createHanningWindow((self.width, self.height), cv2.CV_32F)
        self.last_shift = (0.0, 0.0)
        self.last_response = 0.0

    def stabilize(self, frame: np.ndarray) -> tuple[np.ndarray, int, int]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.previous_gray is None:
            self.previous_gray = gray
            self.last_shift = (0.0, 0.0)
            self.last_response = 0.0
            return frame, 0, 0
        previous = self.previous_gray.astype(np.float32) / 255.0
        current = gray.astype(np.float32) / 255.0
        try:
            (dx, dy), response = cv2.phaseCorrelate(previous, current, self.window)
        except cv2.error:
            dx = dy = 0.0
            response = 0.0
        self.previous_gray = gray
        max_x = self.width * self.max_shift_fraction
        max_y = self.height * self.max_shift_fraction
        if (
            not math.isfinite(dx)
            or not math.isfinite(dy)
            or not math.isfinite(response)
            or response < self.min_response
            or abs(dx) > max_x
            or abs(dy) > max_y
        ):
            dx = dy = 0.0
            response = 0.0
        self.last_shift = (float(dx), float(dy))
        self.last_response = float(response)
        if dx == 0.0 and dy == 0.0:
            return frame, 0, 0
        matrix = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
        stabilized = cv2.warpAffine(
            frame,
            matrix,
            (self.width, self.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        border_x = min(self.width // 2, int(math.ceil(abs(dx))) + 1)
        border_y = min(self.height // 2, int(math.ceil(abs(dy))) + 1)
        return stabilized, border_x, border_y


def _zero_border(mask: np.ndarray, border_x: int, border_y: int) -> None:
    if border_x > 0:
        mask[:, :border_x] = 0
        mask[:, max(0, mask.shape[1] - border_x):] = 0
    if border_y > 0:
        mask[:border_y, :] = 0
        mask[max(0, mask.shape[0] - border_y):, :] = 0


def _validate_params(
    *,
    min_area: int,
    max_area: int,
    min_aspect: float,
    max_aspect: float,
    min_fill: float,
    history: int,
    var_threshold: float,
    learning_rate: float,
    warmup_frames: int,
    on_missing: str,
) -> None:
    if min_area < 1:
        raise TrackingError("min_area must be positive")
    if max_area < min_area:
        raise TrackingError("max_area must be at least min_area")
    if not 0.0 < min_aspect <= max_aspect:
        raise TrackingError("aspect bounds must satisfy 0 < min_aspect <= max_aspect")
    if not 0.0 < min_fill <= 1.0:
        raise TrackingError("min_fill must be within (0, 1]")
    if history < 1:
        raise TrackingError("history must be positive")
    if not math.isfinite(var_threshold) or var_threshold <= 0.0:
        raise TrackingError("var_threshold must be positive and finite")
    if learning_rate < 0.0 and learning_rate != -1.0:
        raise TrackingError("learning_rate must be non-negative or -1 for automatic")
    if learning_rate > 1.0:
        raise TrackingError("learning_rate must be within [0, 1] or -1 for automatic")
    if warmup_frames < 0:
        raise TrackingError("warmup_frames must be non-negative")
    if on_missing not in ON_MISSING_POLICIES:
        raise TrackingError(f"on_missing must be one of {', '.join(ON_MISSING_POLICIES)}")


def plausible_blobs(
    mask: np.ndarray,
    *,
    min_area: int,
    max_area: int,
    min_aspect: float,
    max_aspect: float,
    min_fill: float,
) -> list[tuple[float, float, float]]:
    """Return ``(x, y, fill_fraction)`` for every plausible blob in ``mask``."""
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


def _largest_plausible_blob(
    mask: np.ndarray,
    *,
    min_area: int,
    max_area: int,
    min_aspect: float,
    max_aspect: float,
    min_fill: float,
) -> tuple[float, float, float] | None:
    candidates = plausible_blobs(
        mask,
        min_area=min_area,
        max_area=max_area,
        min_aspect=min_aspect,
        max_aspect=max_aspect,
        min_fill=min_fill,
    )
    return candidates[0] if candidates else None


def track_motion_blobs(
    video_path: str | Path,
    *,
    region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    min_area: int = 100,
    max_area: int = 200000,
    min_aspect: float = 0.2,
    max_aspect: float = 5.0,
    min_fill: float = 0.25,
    history: int = 200,
    var_threshold: float = 16.0,
    learning_rate: float = 0.02,
    warmup_frames: int = 3,
    detect_shadows: bool = False,
    on_missing: str = "omit",
    compensate_camera: bool = False,
    camera_motion_min_response: float = 0.1,
):
    """Track the largest moving blob in a static-camera video.

    ``region`` is a fractional rectangle (x0, y0, x1, y1) restricting the
    search area. Frames without a plausible moving blob are omitted,
    interpolated, or reported as an error according to ``on_missing`` (via the
    shared finalizer). The score is the blob fill fraction; it is not a
    probability.

    Set ``compensate_camera=True`` to estimate global translation with phase
    correlation before MOG2 background subtraction (for small camera pans;
    rotation/zoom/parallax are not corrected and coordinates are reported in
    the stabilized first-frame plane).
    """
    validate_region(region)
    _validate_params(
        min_area=min_area,
        max_area=max_area,
        min_aspect=min_aspect,
        max_aspect=max_aspect,
        min_fill=min_fill,
        history=history,
        var_threshold=var_threshold,
        learning_rate=learning_rate,
        warmup_frames=warmup_frames,
        on_missing=on_missing,
    )
    _validate_compensation(compensate_camera, camera_motion_min_response)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")

    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    x0, y0, x1, y1 = region
    left = max(0, min(int(round(x0 * width)), width - 1))
    top = max(0, min(int(round(y0 * height)), height - 1))
    right = max(left + 1, min(int(round(x1 * width)), width))
    bottom = max(top + 1, min(int(round(y1 * height)), height))

    background = cv2.createBackgroundSubtractorMOG2(
        history=history,
        varThreshold=var_threshold,
        detectShadows=detect_shadows,
    )
    kernel = np.ones((3, 3), np.uint8)
    stabilizer = (
        CameraStabilizer(width, height, min_response=camera_motion_min_response)
        if compensate_camera else None
    )

    points: list[TrackedPoint] = []
    warnings: list[str] = []
    if compensate_camera:
        warnings.append(
            "camera motion compensation enabled (translation-only phase correlation); "
            "coordinates are in the stabilized first-frame image plane"
        )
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

        border_x = border_y = 0
        if stabilizer is not None:
            frame, border_x, border_y = stabilizer.stabilize(frame)
        foreground = background.apply(frame, learningRate=learning_rate)
        if frame_index < warmup_frames:
            # Learn the background, but do not report detections while the
            # subtractor is still converging (the first mask is unreliable).
            frame_index += 1
            continue

        mask = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        region_mask = np.zeros_like(mask)
        region_mask[top:bottom, left:right] = 255
        mask = cv2.bitwise_and(mask, region_mask)
        _zero_border(mask, border_x, border_y)

        detection = _largest_plausible_blob(
            mask,
            min_area=min_area,
            max_area=max_area,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            min_fill=min_fill,
        )
        if detection is None:
            warnings.append(f"frame {frame_index}: no plausible moving blob found")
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
