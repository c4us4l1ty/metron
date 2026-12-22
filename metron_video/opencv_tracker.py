"""Capability-gated OpenCV single-object trackers (MIL, KCF, CSRT).

The base ``opencv-python-headless`` package exposes the MIL tracker. The KCF
and CSRT implementations live in the contrib package (or OpenCV's legacy
namespace) and are enabled only when the installed build actually exposes
them. This provider is a transparent appearance-model baseline behind the same
``TrackingResult``/CSV boundary as every other provider; a successful tracker
update is not a guarantee of correct identity or a calibrated probability.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2

from .tracking import ON_MISSING_POLICIES, TrackedPoint, TrackingError, _finalize, _valid_bbox

OPENCV_TRACKER_METHODS = ("mil", "kcf", "csrt")
_TRACKER_CLASS_NAMES = {"mil": "MIL", "kcf": "KCF", "csrt": "CSRT"}


def opencv_tracker_available(method: str) -> bool:
    """True when the installed OpenCV build exposes the requested tracker."""
    class_name = _TRACKER_CLASS_NAMES.get(str(method).lower())
    if class_name is None:
        return False
    for namespace in (cv2, getattr(cv2, "legacy", None)):
        if namespace is None:
            continue
        if hasattr(namespace, f"Tracker{class_name}_create"):
            return True
        tracker_class = getattr(namespace, f"Tracker{class_name}", None)
        if tracker_class is not None and hasattr(tracker_class, "create"):
            return True
    return False


def _create_tracker(method: str) -> Any:
    class_name = _TRACKER_CLASS_NAMES.get(method)
    if class_name is None:
        raise TrackingError(
            f"unknown OpenCV tracker {method!r}; choose one of {', '.join(OPENCV_TRACKER_METHODS)}"
        )
    for namespace in (cv2, getattr(cv2, "legacy", None)):
        if namespace is None:
            continue
        factory = getattr(namespace, f"Tracker{class_name}_create", None)
        if callable(factory):
            return factory()
        tracker_class = getattr(namespace, f"Tracker{class_name}", None)
        if tracker_class is not None and hasattr(tracker_class, "create"):
            return tracker_class.create()
    hint = ""
    if method in ("kcf", "csrt"):
        hint = " (KCF/CSRT require an OpenCV contrib build, e.g. opencv-contrib-python-headless)"
    raise TrackingError(
        f"OpenCV {method.upper()} tracker is unavailable in this OpenCV build{hint}"
    )


def track_opencv_tracker(
    video_path: str | Path,
    bbox: tuple[int, int, int, int],
    *,
    method: str = "mil",
    on_missing: str = "omit",
):
    """Track a first-frame box with an OpenCV built-in tracker.

    ``method`` is one of ``mil``, ``kcf``, or ``csrt``; the latter two are
    capability-gated. Timestamps use decoder presentation timestamps when the
    whole sequence is valid, otherwise the constant-FPS fallback is recorded in
    ``time_basis``. Failed updates follow the shared missing-frame policy.
    """
    normalized = str(method).lower()
    if normalized not in OPENCV_TRACKER_METHODS:
        raise TrackingError(
            f"unknown OpenCV tracker {method!r}; choose one of {', '.join(OPENCV_TRACKER_METHODS)}"
        )
    if on_missing not in ON_MISSING_POLICIES:
        raise TrackingError(f"on_missing must be one of {', '.join(ON_MISSING_POLICIES)}")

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

    tracker = _create_tracker(normalized)
    x, y, box_width, box_height = bbox
    try:
        initialized = tracker.init(first_frame, (int(x), int(y), int(box_width), int(box_height)))
    except Exception as error:  # noqa: BLE001 - OpenCV raises cv2.error
        capture.release()
        raise TrackingError(f"could not initialize {normalized} tracker: {error}") from error
    if initialized is False:
        capture.release()
        raise TrackingError(f"{normalized} tracker rejected the initial bounding box")

    first_time = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
    decoder_time_valid = math.isfinite(first_time) and first_time >= 0.0
    last_decoder_time = first_time
    points = [
        TrackedPoint(
            0, first_time,
            x + box_width / 2.0, y + box_height / 2.0,
            None,
            "opencv_tracker_update_ok",
            f"opencv_{normalized}_tracker",
        )
    ]
    warnings: list[str] = []
    frame_index = 1
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        timestamp_s = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0 or timestamp_s <= last_decoder_time:
            decoder_time_valid = False
        else:
            last_decoder_time = timestamp_s
        try:
            found, box = tracker.update(frame)
        except Exception as error:  # noqa: BLE001 - OpenCV raises cv2.error
            warnings.append(f"frame {frame_index}: {normalized} tracker raised {error}")
            found, box = False, None
        if not found or box is None or len(box) != 4:
            warnings.append(f"frame {frame_index}: {normalized} tracker lost the target")
            frame_index += 1
            continue
        center_x, center_y, tracked_w, tracked_h = (float(value) for value in box)
        points.append(
            TrackedPoint(
                frame_index,
                timestamp_s,
                center_x + tracked_w / 2.0,
                center_y + tracked_h / 2.0,
                1.0,
                "opencv_tracker_update_ok",
                f"opencv_{normalized}_tracker",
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
        metric="opencv_tracker_update_ok",
        provider=f"opencv_{normalized}_tracker",
        reported_frames=reported_frames,
    )


def track_mil(video_path: str | Path, bbox: tuple[int, int, int, int], **kwargs: Any):
    """Convenience wrapper for :func:`track_opencv_tracker` with ``method="mil"``."""
    return track_opencv_tracker(video_path, bbox, method="mil", **kwargs)


__all__ = [
    "OPENCV_TRACKER_METHODS",
    "opencv_tracker_available",
    "track_mil",
    "track_opencv_tracker",
]
