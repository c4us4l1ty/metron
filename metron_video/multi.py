"""Multi-object tracking by detection with Kalman motion + optimal assignment.

A detector (bright blob or motion) reports every plausible blob in a frame.
This module associates those detections across frames using a constant-velocity
Kalman filter per track, an optimal Hungarian assignment with a hard distance
gate, and an optional local appearance descriptor (colour histogram) to help
disambiguate crossing objects. Detections are finally associated in one global
step rather than greedily, following the SORT/ByteTrack/OC-SORT family of
tracking-by-detection algorithms while keeping Metron dependency-light (NumPy
and OpenCV only).

Identity association remains a heuristic: it handles independent objects and
brief occlusions better than nearest-neighbour-only association, but it can
still swap identities when two objects have the same appearance and cross. It
is a provider diagnostic, not a proof of identity. The measurement kernel is
run per track by the caller, because the kernel contract is single-track.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO

import cv2
import numpy as np

from .tracking import ON_MISSING_POLICIES, TrackedPoint, TrackingError, TrackingResult, _finalize

Detector = Callable[[np.ndarray], list[tuple[float, float, float]]]
_INFEASIBLE = 1.0e12
_PROCESS_NOISE = 1.0
_MEASUREMENT_NOISE = 2.0


@dataclass(frozen=True)
class MultiTrackResult:
    """One ``TrackingResult`` per associated object."""

    source_id: str
    tracks: tuple[TrackingResult, ...]
    width: int
    height: int
    fps: float
    provider: str
    metric: str
    warnings: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.tracks)

    def write_csv(self, destination: TextIO, track_index: int = 0) -> None:
        """Write one track (or track 0 by default) in the kernel CSV format."""
        self.tracks[track_index].write_csv(destination)


class _KalmanTrack:
    """Constant-velocity 2D Kalman filter on ``[x, y, vx, vy]``."""

    def __init__(self, x: float, y: float):
        self.mean = np.asarray([x, y, 0.0, 0.0], dtype=np.float64)
        self.covariance = np.diag([4.0, 4.0, 100.0, 100.0]).astype(np.float64)

    def predict(self, *, dt: float = 1.0) -> tuple[float, float]:
        transition = np.asarray(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = _PROCESS_NOISE
        process = q * np.asarray(
            [
                [dt ** 4 / 4.0, 0.0, dt ** 3 / 2.0, 0.0],
                [0.0, dt ** 4 / 4.0, 0.0, dt ** 3 / 2.0],
                [dt ** 3 / 2.0, 0.0, dt ** 2, 0.0],
                [0.0, dt ** 3 / 2.0, 0.0, dt ** 2],
            ],
            dtype=np.float64,
        )
        self.mean = transition @ self.mean
        self.covariance = transition @ self.covariance @ transition.T + process
        return float(self.mean[0]), float(self.mean[1])

    def update(self, x: float, y: float) -> None:
        observation = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        measurement_covariance = np.eye(2) * _MEASUREMENT_NOISE
        innovation = np.asarray([x, y], dtype=np.float64) - observation @ self.mean
        innovation_covariance = observation @ self.covariance @ observation.T + measurement_covariance
        gain = self.covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        self.mean = self.mean + gain @ innovation
        self.covariance = (np.eye(4) - gain @ observation) @ self.covariance

    def position(self) -> tuple[float, float]:
        return float(self.mean[0]), float(self.mean[1])


@dataclass
class _TrackState:
    track_id: str
    points: list[TrackedPoint] = field(default_factory=list)
    prediction: tuple[float, float] | None = None
    missing: int = 0
    active: bool = True
    filter: _KalmanTrack | None = None
    descriptor: np.ndarray | None = None


def _validate(
    *,
    max_distance_px: float | None,
    max_missing: int,
    max_objects: int,
    min_points: int,
    on_missing: str,
    use_appearance: bool,
    appearance_weight: float,
) -> None:
    if max_distance_px is not None and (not math.isfinite(max_distance_px) or max_distance_px <= 0):
        raise TrackingError("max_distance_px must be positive and finite")
    if max_missing < 0:
        raise TrackingError("max_missing must be non-negative")
    if max_objects < 1:
        raise TrackingError("max_objects must be positive")
    if min_points < 2:
        raise TrackingError("min_points must be at least 2")
    if on_missing not in ON_MISSING_POLICIES:
        raise TrackingError(f"on_missing must be one of {', '.join(ON_MISSING_POLICIES)}")
    if not isinstance(use_appearance, bool):
        raise TrackingError("use_appearance must be a boolean")
    if not math.isfinite(appearance_weight) or appearance_weight < 0.0:
        raise TrackingError("appearance_weight must be non-negative and finite")


def _appearance_descriptor(frame: np.ndarray, x: float, y: float, radius: int = 8) -> np.ndarray:
    """Normalized 4x4x4 BGR patch histogram used as a cheap appearance cue."""
    height, width = frame.shape[:2]
    center_x = max(0, min(int(round(x)), width - 1))
    center_y = max(0, min(int(round(y)), height - 1))
    left = max(0, center_x - radius)
    right = min(width, center_x + radius + 1)
    top = max(0, center_y - radius)
    bottom = min(height, center_y + radius + 1)
    patch = frame[top:bottom, left:right]
    if patch.size == 0:
        return np.zeros(64, dtype=np.float64)
    quantized = (patch.astype(np.int32) // 64).clip(0, 3)
    indices = quantized[:, :, 0] * 16 + quantized[:, :, 1] * 4 + quantized[:, :, 2]
    histogram = np.bincount(indices.reshape(-1), minlength=64).astype(np.float64)
    total = float(histogram.sum())
    return histogram / total if total > 0.0 else histogram


def _appearance_similarity(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None:
        return 0.0
    return float(np.clip(np.dot(first, second), 0.0, 1.0))


def _assign(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Solve a rectangular minimum-cost assignment (Hungarian algorithm).

    Returns ``(row, column)`` pairs for a matrix with ``rows <= columns``.
    Infeasible pairs use a large finite cost and are filtered by the caller.
    """
    if not cost or not cost[0]:
        return []
    rows = len(cost)
    columns = len(cost[0])
    transposed = rows > columns
    if transposed:
        cost = [list(row) for row in zip(*cost)]
        rows, columns = columns, rows
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    p = [0] * (columns + 1)
    way = [0] * (columns + 1)
    for row in range(1, rows + 1):
        p[0] = row
        column0 = 0
        minv = [_INFEASIBLE] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = _INFEASIBLE
            column1 = 0
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                current = cost[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minv[column]:
                    minv[column] = current
                    way[column] = column0
                if minv[column] < delta:
                    delta = minv[column]
                    column1 = column
            for column in range(columns + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minv[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    assignment = [-1] * rows
    for column in range(1, columns + 1):
        if p[column] != 0:
            assignment[p[column] - 1] = column - 1
    pairs: list[tuple[int, int]] = []
    for row, column in enumerate(assignment):
        if column < 0:
            continue
        pairs.append((column, row) if transposed else (row, column))
    return pairs


def track_blobs(
    video_path: str | Path,
    *,
    make_detector: Callable[[], Detector],
    provider: str,
    metric: str,
    max_distance_px: float | None = None,
    max_missing: int = 10,
    max_objects: int = 8,
    min_points: int = 8,
    on_missing: str = "omit",
    use_appearance: bool = True,
    appearance_weight: float = 0.25,
) -> MultiTrackResult:
    """Associate per-frame blob detections into object tracks.

    ``make_detector`` returns a callable that maps a frame to a list of
    ``(x, y, score)`` detections. Each active track predicts its next position
    with a constant-velocity Kalman filter; detections are assigned with the
    Hungarian algorithm under a hard Euclidean gate (default: 15% of the frame
    diagonal). An optional normalized colour-histogram term adds an appearance
    penalty to the assignment cost. Unassigned detections start new tracks while
    fewer than ``max_objects`` tracks are active; tracks missing for more than
    ``max_missing`` frames are closed. Tracks with fewer than ``min_points``
    points are dropped.
    """
    _validate(
        max_distance_px=max_distance_px,
        max_missing=max_missing,
        max_objects=max_objects,
        min_points=min_points,
        on_missing=on_missing,
        use_appearance=use_appearance,
        appearance_weight=appearance_weight,
    )

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_distance_px is None:
        max_distance_px = 0.15 * math.hypot(width, height)

    detector = make_detector()
    states: list[_TrackState] = []
    warnings: list[str] = []
    frame_count = 0
    decoder_time_valid = True
    last_decoder_time = -1.0
    dropped_detections = 0
    next_track = 1

    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        timestamp_s = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0 or timestamp_s <= last_decoder_time:
            decoder_time_valid = False
        else:
            last_decoder_time = timestamp_s

        detections = detector(frame)
        descriptors = [
            _appearance_descriptor(frame, x, y) if use_appearance else None
            for x, y, _score in detections
        ]
        active_states = [state for state in states if state.active]
        for state in active_states:
            if state.filter is not None:
                state.prediction = state.filter.predict()
            elif state.points:
                state.prediction = (state.points[-1].x_px, state.points[-1].y_px)

        assignment: list[tuple[int, int]] = []
        if active_states and detections:
            cost_matrix: list[list[float]] = []
            for state in active_states:
                predicted = state.prediction or (0.0, 0.0)
                row: list[float] = []
                for detection_index, (x, y, _score) in enumerate(detections):
                    distance = math.hypot(x - predicted[0], y - predicted[1])
                    if distance > max_distance_px:
                        row.append(_INFEASIBLE)
                        continue
                    penalty = 0.0
                    if use_appearance and state.descriptor is not None and appearance_weight > 0.0:
                        similarity = _appearance_similarity(
                            state.descriptor, descriptors[detection_index]
                        )
                        penalty = appearance_weight * max_distance_px * (1.0 - similarity)
                    row.append(distance + penalty)
                cost_matrix.append(row)
            for row_index, column_index in _assign(cost_matrix):
                if cost_matrix[row_index][column_index] < _INFEASIBLE:
                    assignment.append((row_index, column_index))

        assigned_tracks: set[int] = set()
        assigned_detections: set[int] = set()
        for track_offset, detection_index in assignment:
            state = active_states[track_offset]
            x, y, score = detections[detection_index]
            state.points.append(
                TrackedPoint(frame_count, timestamp_s, x, y, score, metric, provider)
            )
            if state.filter is None:
                state.filter = _KalmanTrack(x, y)
            else:
                state.filter.update(x, y)
            state.prediction = state.filter.position()
            descriptor = descriptors[detection_index]
            if state.descriptor is None:
                state.descriptor = descriptor
            elif descriptor is not None:
                blended = 0.7 * state.descriptor + 0.3 * descriptor
                total = float(blended.sum())
                state.descriptor = blended / total if total > 0.0 else blended
            state.missing = 0
            assigned_tracks.add(id(state))
            assigned_detections.add(detection_index)

        active_count = sum(1 for state in states if state.active)
        for detection_index, (x, y, score) in enumerate(detections):
            if detection_index in assigned_detections:
                continue
            if active_count >= max_objects:
                dropped_detections += 1
                continue
            state = _TrackState(track_id=f"track-{next_track}")
            next_track += 1
            state.points.append(
                TrackedPoint(frame_count, timestamp_s, x, y, score, metric, provider)
            )
            state.filter = _KalmanTrack(x, y)
            state.prediction = (x, y)
            state.descriptor = descriptors[detection_index]
            states.append(state)
            active_count += 1

        for state in states:
            if not state.active or id(state) in assigned_tracks:
                continue
            state.missing += 1
            if state.missing > max_missing:
                state.active = False
                warnings.append(
                    f"{state.track_id} closed after {state.missing - 1} missing frames "
                    f"at frame {frame_count}"
                )
        frame_count += 1

    capture.release()
    if dropped_detections:
        warnings.append(
            f"{dropped_detections} detection(s) were not tracked because max_objects={max_objects}"
        )

    total_frames = max(frame_count, 1)
    tracks: list[TrackingResult] = []
    for state in sorted(states, key=lambda item: (item.points[0].frame_index if item.points else 0, item.track_id)):
        if len(state.points) < min_points:
            warnings.append(
                f"{state.track_id} dropped with only {len(state.points)} point(s) "
                f"(min_points={min_points})"
            )
            continue
        tracks.append(
            _finalize(
                source_id=Path(video_path).name,
                points=state.points,
                frame_count=total_frames,
                width=width,
                height=height,
                fps=fps,
                decoder_time_valid=decoder_time_valid,
                warnings=list(warnings),
                on_missing=on_missing,
                metric=metric,
                provider=provider,
                reported_frames=reported_frames,
            )
        )
    if not tracks:
        raise TrackingError(
            "no object produced a track with at least "
            f"{min_points} points; adjust the detector thresholds or max_objects"
        )
    return MultiTrackResult(
        source_id=Path(video_path).name,
        tracks=tuple(tracks),
        width=width,
        height=height,
        fps=fps,
        provider=provider,
        metric=metric,
        warnings=tuple(warnings),
    )


def bright_blob_detector(
    *,
    region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    min_area: int = 50,
    max_area: int = 50000,
    value_min: int = 195,
    saturation_max: int = 45,
    min_aspect: float = 0.6,
    max_aspect: float = 1.6,
    min_fill: float = 0.45,
) -> Detector:
    """Build a per-frame bright-blob detector for :func:`track_blobs`."""
    from .bright_blob import bright_blob_candidates

    def detect(frame: np.ndarray) -> list[tuple[float, float, float]]:
        return bright_blob_candidates(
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

    return detect


def track_bright_blobs_multi(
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
    max_distance_px: float | None = None,
    max_missing: int = 10,
    max_objects: int = 8,
    min_points: int = 8,
    on_missing: str = "omit",
    use_appearance: bool = True,
    appearance_weight: float = 0.25,
) -> MultiTrackResult:
    """Associate bright blobs into object tracks (see :func:`track_blobs`)."""
    return track_blobs(
        video_path,
        make_detector=lambda: bright_blob_detector(
            region=region,
            min_area=min_area,
            max_area=max_area,
            value_min=value_min,
            saturation_max=saturation_max,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            min_fill=min_fill,
        ),
        provider="opencv_bright_blob",
        metric="bright_blob_fill_fraction",
        max_distance_px=max_distance_px,
        max_missing=max_missing,
        max_objects=max_objects,
        min_points=min_points,
        on_missing=on_missing,
        use_appearance=use_appearance,
        appearance_weight=appearance_weight,
    )


def track_motion_blobs_multi(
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
    max_distance_px: float | None = None,
    max_missing: int = 10,
    max_objects: int = 8,
    min_points: int = 8,
    on_missing: str = "omit",
    use_appearance: bool = True,
    appearance_weight: float = 0.25,
    compensate_camera: bool = False,
    camera_motion_min_response: float = 0.1,
) -> MultiTrackResult:
    """Associate MOG2 motion blobs into object tracks (see :func:`track_blobs`)."""
    return track_blobs(
        video_path,
        make_detector=lambda: motion_detector(
            region=region,
            min_area=min_area,
            max_area=max_area,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            min_fill=min_fill,
            history=history,
            var_threshold=var_threshold,
            learning_rate=learning_rate,
            warmup_frames=warmup_frames,
            detect_shadows=detect_shadows,
            compensate_camera=compensate_camera,
            camera_motion_min_response=camera_motion_min_response,
        ),
        provider="opencv_mog2_motion",
        metric="motion_blob_fill_fraction",
        max_distance_px=max_distance_px,
        max_missing=max_missing,
        max_objects=max_objects,
        min_points=min_points,
        on_missing=on_missing,
        use_appearance=use_appearance,
        appearance_weight=appearance_weight,
    )


def motion_detector(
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
    compensate_camera: bool = False,
    camera_motion_min_response: float = 0.1,
) -> Detector:
    """Build a per-frame MOG2 motion detector for :func:`track_blobs`."""
    from .motion import (
        CameraStabilizer,
        _validate_compensation,
        _zero_border,
        plausible_blobs,
    )

    _validate_compensation(compensate_camera, camera_motion_min_response)
    background = cv2.createBackgroundSubtractorMOG2(
        history=history,
        varThreshold=var_threshold,
        detectShadows=detect_shadows,
    )
    kernel = np.ones((3, 3), np.uint8)
    state: dict[str, Any] = {"warmup": 0, "stabilizer": None}

    def detect(frame: np.ndarray) -> list[tuple[float, float, float]]:
        height, width = frame.shape[:2]
        border_x = border_y = 0
        if compensate_camera:
            if state["stabilizer"] is None:
                state["stabilizer"] = CameraStabilizer(
                    width, height, min_response=camera_motion_min_response
                )
            frame, border_x, border_y = state["stabilizer"].stabilize(frame)
        foreground = background.apply(frame, learningRate=learning_rate)
        if state["warmup"] < warmup_frames:
            state["warmup"] += 1
            return []
        x0, y0, x1, y1 = region
        left = max(0, min(int(round(x0 * width)), width - 1))
        top = max(0, min(int(round(y0 * height)), height - 1))
        right = max(left + 1, min(int(round(x1 * width)), width))
        bottom = max(top + 1, min(int(round(y1 * height)), height))
        mask = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        region_mask = np.zeros_like(mask)
        region_mask[top:bottom, left:right] = 255
        mask = cv2.bitwise_and(mask, region_mask)
        _zero_border(mask, border_x, border_y)
        return plausible_blobs(
            mask,
            min_area=min_area,
            max_area=max_area,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
            min_fill=min_fill,
        )

    return detect
