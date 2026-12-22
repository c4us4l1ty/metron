"""Decode video and follow a user-initialized image patch through time.

Two transparent CPU-friendly perception providers are implemented:

* ``track_template`` - local normalized cross-correlation template matching
  with bounded expanding-search reacquisition.
* ``track_optical_flow`` - Lucas-Kanade sparse optical flow on corners inside
  the selected box, robust to small appearance changes and faster motion.

Neither provider is a general-purpose object tracker. Both emit image-space
points and provider-specific diagnostics only; they do not establish physical
motion or identity.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np

from .timing import TimingReport, analyze_timestamps, timestamp_basis_is_valid

ON_MISSING_POLICIES = ("omit", "interpolate", "fail")


class TrackingError(ValueError):
    """Input video or tracking configuration cannot be analyzed safely."""


@dataclass(frozen=True)
class TrackedPoint:
    frame_index: int
    timestamp_s: float
    x_px: float
    y_px: float
    match_score: float | None
    score_metric: str = "tm_ccoeff_normed"
    score_provider: str = "opencv_template_matching"


@dataclass(frozen=True)
class TrackingResult:
    source_id: str
    points: tuple[TrackedPoint, ...]
    width: int
    height: int
    fps: float
    time_basis: str
    warnings: tuple[str, ...] = ()
    failure_status: str = "ok"
    timing: TimingReport | None = field(default=None)

    def write_csv(self, destination: TextIO) -> None:
        """Write the currently supported Rust-kernel point-track CSV format."""
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow((
            "id", "source_id", "timestamp_s", "x_px", "y_px",
            "perception_score", "perception_score_metric", "perception_provider",
        ))
        for point in self.points:
            has_score = point.match_score is not None
            writer.writerow((
                f"frame-{point.frame_index}", self.source_id,
                f"{point.timestamp_s:.9f}", f"{point.x_px:.6f}", f"{point.y_px:.6f}",
                f"{point.match_score:.8f}" if has_score else "",
                point.score_metric if has_score else "",
                point.score_provider if has_score else "",
            ))


def validate_region(region: tuple[float, float, float, float]) -> None:
    """Validate a fractional region of interest ``[x0, y0, x1, y1]``."""
    if len(region) != 4:
        raise TrackingError("region must be four fractions: x0,y0,x1,y1")
    x0, y0, x1, y1 = region
    if not all(math.isfinite(value) for value in region):
        raise TrackingError("region fractions must be finite")
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise TrackingError("region fractions must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")


def _valid_bbox(bbox: tuple[int, int, int, int], width: int, height: int) -> bool:
    x, y, box_width, box_height = bbox
    return x >= 0 and y >= 0 and box_width >= 3 and box_height >= 3 and x + box_width <= width and y + box_height <= height


def _validate_common(
    search_radius: int,
    maximum_search_radius: int,
    minimum_match_score: float,
    on_missing: str,
) -> None:
    if search_radius < 1:
        raise TrackingError("search_radius must be positive")
    if maximum_search_radius < search_radius:
        raise TrackingError("maximum_search_radius must be at least search_radius")
    if not math.isfinite(minimum_match_score) or not -1.0 <= minimum_match_score <= 1.0:
        raise TrackingError("minimum_match_score must be finite and within [-1, 1]")
    if on_missing not in ON_MISSING_POLICIES:
        raise TrackingError(f"on_missing must be one of {', '.join(ON_MISSING_POLICIES)}")


def _interpolate_missing(
    points: list[TrackedPoint],
    total_frames: int,
    metric: str,
    provider: str,
) -> tuple[list[TrackedPoint], int]:
    """Linearly interpolate interior gaps in a track.

    Positions between two observed points are interpolated linearly in source
    time. Leading and trailing gaps cannot be interpolated and stay omitted.
    Interpolated points carry ``match_score=None`` because no provider score
    exists for them.
    """
    by_index = {point.frame_index: point for point in points}
    if not by_index:
        return points, 0
    ordered_indices = sorted(by_index)
    result: list[TrackedPoint] = []
    interpolated = 0
    for index in ordered_indices:
        if ordered_indices[0] <= index <= ordered_indices[-1] and index not in by_index:
            interpolated += 1
    for left_index, right_index in zip(ordered_indices, ordered_indices[1:]):
        left = by_index[left_index]
        right = by_index[right_index]
        result.append(left)
        gap = right_index - left_index - 1
        if gap <= 0:
            continue
        for offset in range(1, gap + 1):
            fraction = offset / (gap + 1)
            result.append(TrackedPoint(
                frame_index=left_index + offset,
                timestamp_s=left.timestamp_s + fraction * (right.timestamp_s - left.timestamp_s),
                x_px=left.x_px + fraction * (right.x_px - left.x_px),
                y_px=left.y_px + fraction * (right.y_px - left.y_px),
                match_score=None,
                score_metric=metric,
                score_provider=provider,
            ))
    result.append(by_index[ordered_indices[-1]])
    # Trailing/leading omitted frames are preserved as omissions.
    _ = total_frames
    return result, interpolated


def _finalize(
    *,
    source_id: str,
    points: list[TrackedPoint],
    frame_count: int,
    width: int,
    height: int,
    fps: float,
    decoder_time_valid: bool,
    warnings: list[str],
    on_missing: str,
    metric: str,
    provider: str,
    reported_frames: int | None = None,
) -> TrackingResult:
    time_basis = "decoder_presentation_timestamp"
    if not decoder_time_valid:
        if not math.isfinite(fps) or fps <= 0:
            raise TrackingError("video provides neither monotonic timestamps nor a usable FPS fallback")
        time_basis = "frame_index_over_reported_fps"
        warnings.append("decoder timestamps were missing or non-monotonic; constant-FPS timestamps used")
        points = [
            TrackedPoint(
                point.frame_index, point.frame_index / fps, point.x_px, point.y_px,
                point.match_score, point.score_metric, point.score_provider,
            )
            for point in points
        ]
    if len(points) < 2:
        raise TrackingError("fewer than two frames produced a track; adjust the initial box or match threshold")

    # A decoder that stops early (corrupt tail, truncated upload) would
    # otherwise look like a complete short video: frame_count only counts
    # decoded frames, so missing-frame accounting never fires. Surface the
    # discrepancy against the container's reported frame count instead of
    # silently shrinking the analysis domain.
    if reported_frames is not None and reported_frames > frame_count + 1:
        warnings.append(
            f"decoded {frame_count} of {reported_frames} container-reported frames; "
            "the video may be truncated or the container frame count inaccurate"
        )

    observed_frames = len(points)
    missing = max(frame_count - observed_frames, 0)
    if on_missing == "fail" and missing > 0:
        raise TrackingError(
            f"on_missing=fail: {missing} frame(s) could not be tracked confidently"
        )
    if on_missing == "interpolate" and missing > 0:
        interpolated_before = len(points)
        points, interior = _interpolate_missing(points, frame_count, metric, provider)
        if len(points) > interpolated_before:
            warnings.append(
                f"interpolated {len(points) - interpolated_before} missing frame(s) linearly; "
                "interpolated points have no perception score"
            )
        if len(points) < frame_count:
            warnings.append(
                f"{frame_count - len(points)} leading/trailing missing frame(s) were not interpolated"
            )
        _ = interior

    timestamps = [point.timestamp_s for point in points]
    if not timestamp_basis_is_valid(timestamps):
        raise TrackingError("timestamps are not strictly increasing after processing")
    timing = analyze_timestamps(timestamps)
    warnings.extend(timing.warnings())

    tracked_fraction = observed_frames / frame_count if frame_count else 0.0
    if missing == 0:
        failure_status = "ok"
    elif tracked_fraction >= 0.5:
        failure_status = "degraded"
    else:
        failure_status = "failed"
    return TrackingResult(
        source_id=source_id,
        points=tuple(points),
        width=width,
        height=height,
        fps=fps,
        time_basis=time_basis,
        warnings=tuple(warnings),
        failure_status=failure_status,
        timing=timing,
    )


def track_template(
    video_path: str | Path,
    bbox: tuple[int, int, int, int],
    *,
    search_radius: int = 32,
    maximum_search_radius: int = 256,
    minimum_match_score: float = 0.65,
    on_missing: str = "omit",
) -> TrackingResult:
    """Track a selected first-frame rectangle using local template matching.

    Failed frames are omitted, linearly interpolated, or reported as an error
    depending on ``on_missing``. ``match_score`` is the OpenCV normalized
    cross-correlation score (not a calibrated probability). Timestamps use
    decoder presentation timestamps only when the complete sequence is valid;
    otherwise they use frame index divided by reported constant FPS and record
    that fallback in ``time_basis``.
    """
    _validate_common(search_radius, maximum_search_radius, minimum_match_score, on_missing)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")

    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise TrackingError("video contains no decodable frames")
    if not _valid_bbox(bbox, width, height):
        capture.release()
        raise TrackingError(f"initial bounding box {bbox} is outside {width}x{height} video")

    x, y, box_width, box_height = bbox
    template = cv2.cvtColor(first_frame[y:y + box_height, x:x + box_width], cv2.COLOR_BGR2GRAY)
    first_time = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
    decoder_time_valid = math.isfinite(first_time) and first_time >= 0.0
    last_decoder_time = first_time
    points = [TrackedPoint(0, first_time, x + box_width / 2.0, y + box_height / 2.0, None)]
    previous_box = (x, y)
    warnings: list[str] = []
    frame_index = 1
    missed_frames = 0

    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        timestamp_s = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0 or timestamp_s <= last_decoder_time:
            decoder_time_valid = False
        else:
            last_decoder_time = timestamp_s

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        previous_x, previous_y = previous_box
        active_search_radius = search_radius
        for _ in range(missed_frames):
            active_search_radius = min(active_search_radius * 2, maximum_search_radius)
            if active_search_radius == maximum_search_radius:
                break
        left = max(0, previous_x - active_search_radius)
        top = max(0, previous_y - active_search_radius)
        right = min(width, previous_x + box_width + active_search_radius)
        bottom = min(height, previous_y + box_height + active_search_radius)
        region = gray[top:bottom, left:right]
        if region.shape[0] < box_height or region.shape[1] < box_width:
            warnings.append(f"frame {frame_index}: search region smaller than template")
            missed_frames += 1
            frame_index += 1
            continue
        scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(scores)
        if not math.isfinite(score) or score < minimum_match_score:
            warnings.append(
                f"frame {frame_index}: target not confidently matched "
                f"(score={score:.3f}, search_radius={active_search_radius})"
            )
            missed_frames += 1
            frame_index += 1
            continue
        if missed_frames:
            warnings.append(
                f"frame {frame_index}: reacquired target after {missed_frames} missed frame(s) "
                f"using search_radius={active_search_radius}"
            )
        missed_frames = 0
        current_x, current_y = left + location[0], top + location[1]
        previous_box = (current_x, current_y)
        points.append(TrackedPoint(
            frame_index, timestamp_s,
            current_x + box_width / 2.0,
            current_y + box_height / 2.0,
            float(score),
        ))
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
        metric="tm_ccoeff_normed",
        provider="opencv_template_matching",
        reported_frames=reported_frames,
    )


def track_optical_flow(
    video_path: str | Path,
    bbox: tuple[int, int, int, int],
    *,
    search_radius: int = 32,
    maximum_search_radius: int = 256,
    minimum_match_score: float = 0.5,
    on_missing: str = "omit",
) -> TrackingResult:
    """Track a selected first-frame rectangle with sparse Lucas-Kanade flow.

    Corners are detected inside the selected box in the first frame and tracked
    frame to frame with pyramidal optical flow. The reported point is the
    median corner position (robust to a few outlier corners) and the score is
    the fraction of corners that remained forward-backward consistent, labeled
    ``lk_inlier_fraction``. That fraction is a provider diagnostic, not a
    probability. If fewer than 4 corners survive or the surviving fraction
    drops below ``minimum_match_score``, the frame counts as a miss and corners
    are re-detected around the last confident position when the next frame
    matches.
    """
    _validate_common(search_radius, maximum_search_radius, minimum_match_score, on_missing)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise TrackingError("video contains no decodable frames")
    if not _valid_bbox(bbox, width, height):
        capture.release()
        raise TrackingError(f"initial bounding box {bbox} is outside {width}x{height} video")

    x, y, box_width, box_height = bbox
    first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(
        first_gray[y:y + box_height, x:x + box_width],
        maxCorners=24,
        qualityLevel=0.01,
        minDistance=3,
    )
    if corners is None or len(corners) < 3:
        capture.release()
        raise TrackingError("selected box contains too little image texture for optical-flow tracking")
    corners = corners.reshape(-1, 1, 2).astype(np.float32)
    corners[:, :, 0] += x
    corners[:, :, 1] += y

    first_time = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
    decoder_time_valid = math.isfinite(first_time) and first_time >= 0.0
    last_decoder_time = first_time
    previous_gray = first_gray
    points = [TrackedPoint(0, first_time, x + box_width / 2.0, y + box_height / 2.0, None,
                           "lk_inlier_fraction", "opencv_lucas_kanade_flow")]
    warnings: list[str] = []
    frame_index = 1
    missed_frames = 0
    last_center = np.array([[x + box_width / 2.0, y + box_height / 2.0]], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)

    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        timestamp_s = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0 or timestamp_s <= last_decoder_time:
            decoder_time_valid = False
        else:
            last_decoder_time = timestamp_s
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_corners, status, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray, gray, corners, None, winSize=(21, 21), maxLevel=3, criteria=criteria
        )
        if next_corners is None or status is None:
            warnings.append(f"frame {frame_index}: optical flow produced no output")
            missed_frames += 1
            frame_index += 1
            previous_gray = gray
            continue
        back_corners, back_status, _ = cv2.calcOpticalFlowPyrLK(
            gray, previous_gray, next_corners, None, winSize=(21, 21), maxLevel=3, criteria=criteria
        )
        forward_ok = status.reshape(-1) == 1
        back_ok = back_status.reshape(-1) == 1
        displacement = np.linalg.norm(back_corners.reshape(-1, 2) - corners.reshape(-1, 2), axis=1)
        inlier = forward_ok & back_ok & (displacement < 1.0)
        inlier_fraction = float(inlier.sum()) / float(len(inlier)) if len(inlier) else 0.0
        if inlier.sum() < 3 or inlier_fraction < minimum_match_score:
            warnings.append(
                f"frame {frame_index}: insufficient optical-flow inliers "
                f"(fraction={inlier_fraction:.3f})"
            )
            missed_frames += 1
            frame_index += 1
            previous_gray = gray
            continue
        surviving = next_corners.reshape(-1, 2)[inlier]
        # Clamp implausible jumps beyond the allowed search radius around the last centre.
        allowed = search_radius * (2 ** min(missed_frames, 8))
        allowed = min(allowed, maximum_search_radius)
        surviving = surviving[
            np.linalg.norm(surviving - last_center.reshape(1, 2), axis=1) <= allowed + max(box_width, box_height)
        ]
        if len(surviving) < 3:
            warnings.append(f"frame {frame_index}: optical flow jumped beyond search radius")
            missed_frames += 1
            frame_index += 1
            previous_gray = gray
            continue
        if missed_frames:
            warnings.append(
                f"frame {frame_index}: reacquired target after {missed_frames} missed frame(s) "
                f"using search_radius={allowed}"
            )
        missed_frames = 0
        center = np.median(surviving, axis=0)
        last_center = center.reshape(1, 2).astype(np.float32)
        corners = surviving.reshape(-1, 1, 2).astype(np.float32)
        points.append(TrackedPoint(
            frame_index, timestamp_s, float(center[0]), float(center[1]),
            inlier_fraction, "lk_inlier_fraction", "opencv_lucas_kanade_flow",
        ))
        previous_gray = gray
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
        metric="lk_inlier_fraction",
        provider="opencv_lucas_kanade_flow",
        reported_frames=reported_frames,
    )
