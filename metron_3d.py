"""Optional 3D world reconstruction for Video Lab.

The heavy lifting is deliberately delegated to external 3D reconstruction
projects through adapters; Metron does not bundle or auto-download neural
weights.  Supported backends:

* ``lingbot-map`` / ``lingbot-map-v2`` (Robbyant, Apache-2.0): streaming
  feed-forward 3D reconstruction.  Configure ``LINGBOT_MAP_PYTHON``,
  ``LINGBOT_MAP_MODEL`` and optionally ``LINGBOT_MAP_REPO``.  Metron runs
  ``tools/lingbot_map_runner.py`` in that environment and reads its JSON
  contract.
* ``external`` / named backends (``vggt``, ``dust3r``, ``mast3r``,
  ``cut3r``, ``map2slam``, ``colmap``): run a configured command template via
  ``METRON_3D_COMMAND`` with ``{video}``, ``{output_dir}`` and
  ``{observations}`` placeholders.  The command must write ``result.json`` in
  the same contract described in ``docs/API.md``.
* ``opencv`` (built-in fallback): a fast CPU multi-view feature/essential-matrix
  chain with sparse triangulation.  It produces camera poses and a sparse point
  cloud up to scale, and detects the degenerate static-camera case honestly
  (bearing-only fronto-parallel projection, no invented depth).

All outputs are scale-ambiguous unless a metric calibration is explicitly
supplied; ``world3d`` never injects metric scale into physics measurements.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from metron_depth import (
    DEPTH_ALGORITHM_VERSION,
    depth_backend_info,
    depth_model_available,
    estimate_inverse_depth,
    find_depth_model,
    inverse_depth_to_distance,
)

WORLD3D_SCHEMA_VERSION = 1
WORLD3D_ALGORITHM_VERSION = "metron_3d.v1"
DEFAULT_KEYFRAMES = 10
DEFAULT_MAX_DIM = 360
DEFAULT_CLOUD_POINTS = 3000
DEFAULT_OBSERVATION_POINTS = 240

_EXTERNAL_BACKENDS = {
    "lingbot-map": "lingbot-map",
    "lingbot": "lingbot-map",
    "lingbot-map-v2": "lingbot-map",
    "vggt": "vggt",
    "dust3r": "dust3r",
    "mast3r": "mast3r",
    "cut3r": "cut3r",
    "map2slam": "map2slam",
    "colmap": "colmap",
    "external": "external",
    "command": "external",
}


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", "disabled"}


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0.0 else default


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return max(minimum, value)


def _finite_round(value: Any, digits: int = 6) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _make_intrinsics(width: int, height: int) -> dict[str, float]:
    # Standard single-camera focal prior for a sparse CPU reconstruction.  It
    # is an approximation, stated in accuracy/limitations, not a calibrated K.
    f = 0.9 * float(max(width, height))
    return {
        "fx": round(f, 4),
        "fy": round(f, 4),
        "cx": round(width / 2.0, 4),
        "cy": round(height / 2.0, 4),
        "source": "assumed_pinhole_focal_0.9_max_dim",
    }


def _intrinsics_matrix(intrinsics: dict[str, float]) -> np.ndarray:
    return np.asarray(
        [
            [intrinsics["fx"], 0.0, intrinsics["cx"]],
            [0.0, intrinsics["fy"], intrinsics["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _sample_video_frames(
    video_path: Path,
    times: list[float],
    *,
    max_dim: int,
) -> list[dict[str, Any]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return []
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frames: list[dict[str, Any]] = []
    for index, time_s in enumerate(times):
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_s)) * 1000.0)
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        original_h, original_w = frame.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(original_w, original_h)))
        if scale < 1.0:
            new_w = max(3, int(round(original_w * scale)))
            new_h = max(3, int(round(original_h * scale)))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        frames.append({
            "frame_index": index,
            "timestamp_s": float(time_s),
            "bgr": frame,
            "width": frame.shape[1],
            "height": frame.shape[0],
            "original_width": original_w,
            "original_height": original_h,
            "scale_x": frame.shape[1] / max(1.0, float(original_w)),
            "scale_y": frame.shape[0] / max(1.0, float(original_h)),
        })
    capture.release()
    return frames


def _feature_detect(gray: np.ndarray, *, max_features: int = 900) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    # ORB is fast and dependency-free; short synthetic clips and real footage
    # both produce enough matches for a sparse CPU reconstruction attempt.
    try:
        orb = cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=6, fastThreshold=12)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
    except cv2.error:
        return [], None
    if descriptors is None or not keypoints:
        return [], None
    return list(keypoints), descriptors


def _match_pair(
    kp1: list[cv2.KeyPoint],
    desc1: np.ndarray | None,
    kp2: list[cv2.KeyPoint],
    desc2: np.ndarray | None,
) -> tuple[list[cv2.DMatch], np.ndarray, np.ndarray]:
    if desc1 is None or desc2 is None or not kp1 or not kp2:
        return [], np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw = matcher.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return [], np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    good: list[cv2.DMatch] = []
    for pair in raw:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < 0.76 * second.distance:
            good.append(first)
    if not good:
        return [], np.empty((0, 2), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    pts1 = np.asarray([kp1[match.queryIdx].pt for match in good], dtype=np.float64)
    pts2 = np.asarray([kp2[match.trainIdx].pt for match in good], dtype=np.float64)
    return good, pts1, pts2


def _static_bearing_reconstruction(
    video_path: Path,
    frames: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    *,
    max_points: int = DEFAULT_CLOUD_POINTS,
    warning: str | None = None,
) -> dict[str, Any]:
    """Honest degenerate-camera reconstruction.

    With no camera translation/parallax a single view cannot determine depth.
    We project tracked and scene feature points onto an arbitrary fronto-parallel
    plane at z=1 camera unit and label the result ``static_camera_bearing_only``.
    """
    first = frames[0]
    width, height = first["width"], first["height"]
    intrinsics = _make_intrinsics(width, height)
    K_inv = np.linalg.inv(_intrinsics_matrix(intrinsics))
    bgr = first["bgr"]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    keypoints, _descriptors = _feature_detect(gray, max_features=max(500, max_points * 2))
    ordered = sorted(keypoints, key=lambda item: item.response, reverse=True)
    points: list[list[float]] = []
    colors: list[list[int]] = []
    for keypoint in ordered:
        u, v = keypoint.pt
        x, y, z = K_inv @ np.asarray([u, v, 1.0])
        x, y = x / z, y / z
        points.append([round(float(x), 6), round(float(y), 6), 1.0])
        bx, by = int(round(u)), int(round(v))
        bx = max(0, min(width - 1, bx))
        by = max(0, min(height - 1, by))
        blue, green, red = [int(c) for c in bgr[by, bx]]
        colors.append([red, green, blue])
        if len(points) >= max_points:
            break
    if len(points) < 8:
        # Smooth/flat synthetic frames may contain too few ORB corners; sample
        # a labelled fronto-parallel grid so the bearing-only scene is still
        # visible without inventing depth detail.
        points = []
        colors = []
        grid = 18
        for gy in range(grid):
            v = (gy + 0.5) / grid * height
            by = max(0, min(height - 1, int(round(v))))
            for gx in range(grid):
                u = (gx + 0.5) / grid * width
                bx = max(0, min(width - 1, int(round(u))))
                x, y, z = K_inv @ np.asarray([u, v, 1.0])
                x, y = x / z, y / z
                points.append([round(float(x), 6), round(float(y), 6), 1.0])
                blue, green, red = [int(c) for c in bgr[by, bx]]
                colors.append([red, green, blue])
                if len(points) >= max_points:
                    break
            if len(points) >= max_points:
                break

    object_trajectory: list[dict[str, Any]] = []
    for item in observations[:DEFAULT_OBSERVATION_POINTS]:
        time_value = _finite_round(item.get("timestamp_s"))
        u = _finite_round(item.get("u"))
        v = _finite_round(item.get("v"))
        if time_value is None or u is None or v is None:
            continue
        # u/v are in original image pixels; convert to resized frame pixels.
        u_scaled = u * float(first["scale_x"])
        v_scaled = v * float(first["scale_y"])
        ray = K_inv @ np.asarray([u_scaled, v_scaled, 1.0])
        if abs(ray[2]) < 1e-12:
            continue
        ray = ray / ray[2]
        object_trajectory.append({
            "timestamp_s": time_value,
            "position": [round(float(ray[0]), 6), round(float(ray[1]), 6), 1.0],
            "status": "fronto_parallel_bearing_only",
        })

    warnings = [
        "static or near-static camera: monocular depth is not recoverable without parallax or a learned depth model",
    ]
    if warning:
        warnings.append(warning)
    return {
        "schema_version": WORLD3D_SCHEMA_VERSION,
        "provider": "opencv_sfm",
        "status": "static_camera_bearing_only",
        "world_frame": {
            "scale": "arbitrary",
            "units": "fronto_parallel_camera_units_z1",
            "scale_calibrated": False,
            "up_to_scale": True,
            "depth_recoverable": False,
            "note": "arbitrary z=1 fronto-parallel plane; x,y are image rays scaled to z=1, not metric depth",
        },
        "camera": {
            "model": "pinhole_bearing_only",
            "intrinsics": intrinsics,
            "poses": [{
                "frame_index": 0,
                "timestamp_s": 0.0,
                "position": [0.0, 0.0, 0.0],
                "rotation_w2c": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }],
            "trajectory": [[0.0, 0.0, 0.0]],
        },
        "point_cloud": {
            "count": len(points),
            "points": points,
            "colors": colors,
            "sampled_from": len(ordered),
        },
        "object_trajectory": object_trajectory,
        "accuracy": {
            "keyframes": len(frames),
            "camera_poses": 1,
            "scale_calibrated": False,
            "depth_status": "unavailable_no_parallax",
            "reprojection_error_px_median": None,
        },
        "warnings": warnings,
        "limitations": [
            "no camera baseline or parallax was detected, so depth and metric scale are not identifiable",
            "for real 3D/depth on static-camera footage configure LingBot-Map, VGGT or DUSt3R/MASt3R as the 3D backend",
            "bearing-only positions are image rays projected to z=1 and must not be treated as physical 3D coordinates",
        ],
        "provenance": {
            "module": "metron_3d",
            "backend": "opencv_sfm",
            "algorithm_version": WORLD3D_ALGORITHM_VERSION,
            "heavy_lifting_project": "OpenCV multi-view geometry (built-in CPU fallback)",
            "parameters": {"max_points": max_points, "max_dim": first["width"]},
        },
        "timing_s": None,
    }


def _sample_bilinear(array: np.ndarray, u: float, v: float) -> float | None:
    """Bilinear sample a 2D map at continuous pixel coordinates."""
    if array.ndim != 2 or array.size == 0:
        return None
    height, width = array.shape[:2]
    x = max(0.0, min(width - 1.0, float(u)))
    y = max(0.0, min(height - 1.0, float(v)))
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(width - 1, x0 + 1)
    y1 = min(height - 1, y0 + 1)
    fx = x - x0
    fy = y - y0
    value = (
        float(array[y0, x0]) * (1 - fx) * (1 - fy)
        + float(array[y0, x1]) * fx * (1 - fy)
        + float(array[y1, x0]) * (1 - fx) * fy
        + float(array[y1, x1]) * fx * fy
    )
    return value if math.isfinite(value) else None


def _sample_bilinear_color(image: np.ndarray, u: float, v: float) -> list[int]:
    height, width = image.shape[:2]
    x = int(max(0, min(width - 1, round(float(u)))))
    y = int(max(0, min(height - 1, round(float(v)))))
    blue, green, red = [int(c) for c in image[y, x]]
    return [red, green, blue]


def _smooth_sequence(values: np.ndarray, window: int = 5) -> np.ndarray:
    count = len(values)
    if count < 3 or window <= 1:
        return values
    half = min(window // 2, max(1, (count - 1) // 2))
    result = np.empty_like(values)
    for index in range(count):
        low = max(0, index - half)
        high = min(count, index + half + 1)
        result[index] = float(np.mean(values[low:high]))
    return result


def _condition_depth_stack(depth_stack: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Temporally stable, spike-free relative-depth field (OpenCV/NumPy only).

    Returns ``(median, low, high, global_scale)`` where ``median`` is the
    conditioned depth in scaled units and ``low``/``high`` are the shared
    2nd/98th-percentile anchors used by :func:`_map_relative_depth` so every
    keyframe receives the same monotonic mapping.

    Three passes, in order:

    1. **Temporal stability** — cells whose median absolute deviation across
       keyframes exceeds a robust threshold (moving object, occlusion
       flicker) are replaced with a locally smoothed value, removing ghost
       tears from the lifted mesh.
    2. **Spike removal** — a Gaussian + median pass flattens single-cell
       depth spikes that otherwise unproject into needles and flip quad
       normals (dark blotches in the viewer).
    3. **Shared robust anchors** — percentile anchors are computed once from
       the conditioned field so the foreground/background mapping stays
       consistent across keyframes used for trajectory lifting.
    """
    median_depth = np.median(depth_stack, axis=0).astype(np.float32)
    positive = median_depth[median_depth > 1e-6]
    median_value = float(np.median(positive)) if positive.size else 1.0
    global_scale = 3.0 / max(median_value, 1e-6)
    scaled = depth_stack.astype(np.float32) * np.float32(global_scale)
    median_depth = np.median(scaled, axis=0).astype(np.float32)
    temporal_mad = np.median(np.abs(scaled - median_depth[None, ...]), axis=0).astype(np.float32)
    smoothed = cv2.GaussianBlur(median_depth, (0, 0), 1.0)
    smoothed = cv2.medianBlur(smoothed, 3)
    threshold = max(0.10 * median_value * global_scale, 1e-3)
    conditioned = np.where(temporal_mad > threshold, smoothed, median_depth).astype(np.float32)
    conditioned = cv2.GaussianBlur(conditioned, (0, 0), 0.7)
    valid = conditioned > 1e-6
    if valid.any():
        low, high = np.percentile(conditioned[valid], [2.0, 98.0])
    else:
        low, high = 0.0, 1.0
    if high - low < 1e-6:
        high = low + 1e-6
    return conditioned, float(low), float(high), global_scale


def _map_relative_depth(values: np.ndarray, low: float, high: float) -> np.ndarray:
    """Monotonically map relative depth into a legible display range.

    The old implementation hard-clipped the compressed field to a fixed
    band, which flattened the whole background into one giant plateau slab
    (the "broken sheet" look).  This mapping keeps the foreground range
    roughly ``[1, 4.5]`` and lets everything beyond the 98th percentile grow
    only asymptotically via ``tanh``, so the far field folds back instead of
    stretching into an infinite flat fan.  Relative ordering is preserved;
    scale remains arbitrary, as labelled in the payload.
    """
    valid = values > 1e-6
    excess = (values - low) / (high - low)
    core = np.clip(excess, 0.0, 1.0)
    mapped = 1.0 + 3.5 * np.power(core, np.float32(0.85))
    beyond = np.where(excess > 1.0, 4.5 + 2.5 * np.tanh((excess - 1.0) * 0.7), mapped)
    return np.where(valid, beyond, values).astype(np.float32)


def _depth_scene_reconstruction(
    video_path: Path,
    times: list[float],
    observations: list[dict[str, Any]],
    *,
    source_meta: dict[str, Any] | None = None,
    max_points: int = DEFAULT_CLOUD_POINTS,
) -> dict[str, Any] | None:
    """Build a textured 3D scene surface from a monocular depth prior.

    MiDaS (via OpenCV DNN) produces a relative inverse-depth map per sampled
    keyframe.  For a static camera we take the temporal median of depth and
    colour (which suppresses the moving tracked object/hand), lift the image
    grid to 3D and project the tracked 2D trajectory through the same depth
    maps.  Scale is arbitrary and explicitly labelled as a learned prior.
    """
    model_path = find_depth_model()
    if model_path is None:
        return None
    started = time.perf_counter()
    try:
        keyframes = int(os.environ.get("METRON_DEPTH_KEYFRAMES", "8"))
    except ValueError:
        keyframes = 8
    keyframes = max(2, min(12, keyframes))
    try:
        max_dim = int(os.environ.get("METRON_DEPTH_MAX_DIM", "512"))
    except ValueError:
        max_dim = 512
    max_dim = max(192, min(960, max_dim))
    if not times:
        return None
    sample_times = sorted({round(float(value), 6) for value in times})
    if len(sample_times) > keyframes:
        indexes = np.linspace(0, len(sample_times) - 1, keyframes).round().astype(int)
        sample_times = [sample_times[int(index)] for index in sorted(set(indexes))]
    frames = _sample_video_frames(video_path, sample_times, max_dim=max_dim)
    if not frames:
        return None
    depth_maps: list[np.ndarray] = []
    color_frames: list[np.ndarray] = []
    frame_shapes: list[tuple[int, int]] = []
    for frame in frames:
        inverse = estimate_inverse_depth(frame["bgr"])
        if inverse is None:
            continue
        distance = inverse_depth_to_distance(inverse)
        depth_maps.append(distance.astype(np.float32))
        color_frames.append(frame["bgr"])
        frame_shapes.append((frame["height"], frame["width"]))
    if not depth_maps:
        return None
    # All sampled frames share the video aspect ratio; align shapes defensively.
    target_h, target_w = frame_shapes[0]
    aligned_depth: list[np.ndarray] = []
    aligned_color: list[np.ndarray] = []
    for distance, bgr in zip(depth_maps, color_frames):
        if distance.shape[:2] != (target_h, target_w):
            distance = cv2.resize(distance, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        aligned_depth.append(distance)
        aligned_color.append(bgr)
    depth_stack = np.stack(aligned_depth, axis=0)
    color_stack = np.stack(aligned_color, axis=0)
    median_bgr = np.median(color_stack, axis=0).astype(np.uint8)
    # Condition the temporal-median depth field (stability fill, spike
    # removal, shared robust anchors) and apply the same monotonic mapping
    # to every keyframe so surface and trajectory lifting stay consistent.
    conditioned, depth_low, depth_high, global_scale = _condition_depth_stack(depth_stack)
    median_depth = _map_relative_depth(conditioned, depth_low, depth_high)
    aligned_depth = [
        _map_relative_depth(item * np.float32(global_scale), depth_low, depth_high)
        for item in aligned_depth
    ]
    depth_ceiling = float(np.percentile(median_depth, 99.5)) if median_depth.size else 10.0
    depth_ceiling = max(depth_ceiling, 0.5)
    intrinsics = _make_intrinsics(target_w, target_h)
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx, cy = intrinsics["cx"], intrinsics["cy"]

    # Grid surface (quads in the viewer) — far richer than a sparse dot cloud.
    aspect = target_w / max(1.0, float(target_h))
    # Denser than a sparse cloud but still cheap for the software viewer:
    # ~2.4k quads read as a real surface instead of a coarse blanket.
    target_cells = 2400
    cols = int(max(24, min(96, round(math.sqrt(target_cells * aspect)))))
    rows = int(max(20, min(72, round(target_cells / cols))))
    surface_points: list[list[float]] = []
    surface_colors: list[list[int]] = []
    for row in range(rows):
        v = (row + 0.5) / rows * target_h
        for col in range(cols):
            u = (col + 0.5) / cols * target_w
            z = _sample_bilinear(median_depth, u, v)
            if z is None or z <= 1e-6:
                z = depth_ceiling
            z = max(0.05, min(depth_ceiling * 1.2, z))
            x = (u - cx) / fx * z
            y = (v - cy) / fy * z
            surface_points.append([round(float(x), 6), round(float(y), 6), round(float(z), 6)])
            surface_colors.append(_sample_bilinear_color(median_bgr, u, v))

    # Object 3D trajectory: lift tracked pixels using the interpolated depth of
    # the nearest keyframes (depth maps share the same static camera).
    object_trajectory: list[dict[str, Any]] = []
    raw_positions: list[list[float]] = []
    obs_times: list[float] = []
    frame_times = [float(frame["timestamp_s"]) for frame in frames]
    for item in observations[:DEFAULT_OBSERVATION_POINTS]:
        timestamp = _finite_round(item.get("timestamp_s"))
        u_orig = _finite_round(item.get("u"))
        v_orig = _finite_round(item.get("v"))
        if timestamp is None or u_orig is None or v_orig is None:
            continue
        # Normalized observations are fractions of the source frame; raw pixel
        # observations are converted using source_meta dimensions if given.
        if item.get("normalized"):
            u_norm = float(u_orig)
            v_norm = float(v_orig)
        else:
            width_src = float((source_meta or {}).get("width") or target_w)
            height_src = float((source_meta or {}).get("height") or target_h)
            u_norm = float(u_orig) / max(1.0, width_src)
            v_norm = float(v_orig) / max(1.0, height_src)
        # Interpolate depth maps between neighbouring keyframe times when
        # possible to reduce temporal stepping of the depth prior.
        order = np.argsort(frame_times)
        sorted_times = [frame_times[int(index)] for index in order]
        if timestamp <= sorted_times[0]:
            lower = upper = int(order[0])
            weight = 0.0
        elif timestamp >= sorted_times[-1]:
            lower = upper = int(order[-1])
            weight = 0.0
        else:
            upper_pos = int(np.searchsorted(sorted_times, timestamp))
            lower_pos = upper_pos - 1
            lower = int(order[lower_pos])
            upper = int(order[upper_pos])
            span = max(1e-9, sorted_times[upper_pos] - sorted_times[lower_pos])
            weight = (timestamp - sorted_times[lower_pos]) / span
        u = u_norm * target_w
        v = v_norm * target_h
        z_lower = _sample_bilinear(aligned_depth[lower], u, v)
        z_upper = _sample_bilinear(aligned_depth[upper], u, v)
        lower_ok = z_lower is not None and z_lower > 1e-6
        upper_ok = z_upper is not None and z_upper > 1e-6
        if lower_ok and upper_ok:
            # Apply the temporal interpolation weight (0 at the lower keyframe,
            # 1 at the upper). A flat mean ignored it and stepped depth by
            # half a keyframe's change on moving cameras/objects.
            z = (1.0 - weight) * float(z_lower) + weight * float(z_upper)
        elif lower_ok:
            z = float(z_lower)
        elif upper_ok:
            z = float(z_upper)
        else:
            continue
        z = max(0.05, min(depth_ceiling * 1.5, z))
        x = (u - cx) / fx * z
        y = (v - cy) / fy * z
        raw_positions.append([float(x), float(y), float(z)])
        obs_times.append(float(timestamp))
    if raw_positions:
        positions_array = np.asarray(raw_positions, dtype=np.float64)
        window = max(3, min(9, len(positions_array) // 6 * 2 + 1))
        if window % 2 == 0:
            window += 1
        for axis in range(3):
            positions_array[:, axis] = _smooth_sequence(positions_array[:, axis], window=window)
        for timestamp, position in zip(obs_times, positions_array):
            object_trajectory.append({
                "timestamp_s": round(float(timestamp), 6),
                "position": [round(float(value), 6) for value in position],
                "status": "monocular_depth_prior_at_tracked_pixel",
            })
        depth_range = [float(np.min(positions_array[:, 2])), float(np.max(positions_array[:, 2]))]
    else:
        depth_range = None

    # Point cloud mirrors the surface grid subset for compatibility with the
    # sparse viewer/API contract.
    stride = max(1, int(math.ceil(len(surface_points) / max(120, max_points))))
    cloud_points = surface_points[::stride]
    cloud_colors = surface_colors[::stride]
    provider = "midas_depth_cpu"
    warnings = [
        "3D depth comes from a single-view monocular depth prior (MiDaS ONNX on CPU), not a metric depth sensor",
    ]
    if not object_trajectory:
        warnings.append("no tracked object observations were available to lift into 3D")
    return {
        "schema_version": WORLD3D_SCHEMA_VERSION,
        "provider": provider,
        "status": "depth_estimated" if object_trajectory else "depth_scene_only",
        "world_frame": {
            "scale": "arbitrary",
            "units": "relative_monocular_depth_units",
            "scale_calibrated": False,
            "up_to_scale": True,
            "depth_recoverable": True,
            "depth_status": "monocular_relative_depth_prior",
            "note": (
                "3D scene built from a MiDaS monocular depth prior (CPU). Relative depth ordering and "
                "shape are informative; absolute scale and metric depth are not measured."
            ),
        },
        "camera": {
            "model": "static_pinhole_with_monocular_depth_prior",
            "intrinsics": intrinsics,
            "poses": [{
                "frame_index": 0,
                "timestamp_s": 0.0,
                "position": [0.0, 0.0, 0.0],
                "rotation_w2c": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }],
            "trajectory": [[0.0, 0.0, 0.0]],
        },
        "point_cloud": {
            "count": len(cloud_points),
            "points": cloud_points,
            "colors": cloud_colors,
            "sampled_from": len(surface_points),
        },
        "surface": {
            "rows": rows,
            "cols": cols,
            "points": surface_points,
            "colors": surface_colors,
        },
        "object_trajectory": object_trajectory,
        "accuracy": {
            "keyframes": len(depth_maps),
            "camera_poses": 1,
            "scale_calibrated": False,
            "depth_status": "monocular_relative_depth_prior",
            "reprojection_error_px_median": None,
            "object_depth_range": [round(value, 4) for value in depth_range] if depth_range else None,
        },
        "warnings": warnings,
        "limitations": [
            "monocular depth is a learned relative-depth prior; scale is arbitrary and metric depth is not identifiable without calibration",
            "depth ordering can be wrong for reflective/transparent objects, thin structures, or severe occlusions",
            "static-camera temporal median suppresses the moving object, so the object's 3D path is lifted from the per-keyframe depth maps rather than from the median surface",
        ],
        "provenance": {
            "module": "metron_3d",
            "backend": "midas_depth",
            "depth_provider": provider,
            "algorithm_version": WORLD3D_ALGORITHM_VERSION,
            "depth_algorithm_version": DEPTH_ALGORITHM_VERSION,
            "heavy_lifting_project": "Intel ISL MiDaS v2.1 Small ONNX via OpenCV DNN",
            "model_path": str(model_path),
            "parameters": {
                "keyframes": len(frames),
                "max_dim": max_dim,
                "depth_input_size": os.environ.get("METRON_DEPTH_INPUT_SIZE", "256"),
                "surface_rows": rows,
                "surface_cols": cols,
                "global_depth_scale": round(global_scale, 6),
            },
        },
        "timing_s": round(time.perf_counter() - started, 3),
    }


def _depth_or_bearing_reconstruction(
    video_path: Path,
    frames: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    *,
    source_meta: dict[str, Any] | None = None,
    max_points: int = DEFAULT_CLOUD_POINTS,
    warning: str | None = None,
) -> dict[str, Any]:
    if depth_model_available():
        effective_source_meta = source_meta or {
            "width": frames[0].get("original_width") if frames else None,
            "height": frames[0].get("original_height") if frames else None,
        }
        depth_payload = None
        try:
            depth_payload = _depth_scene_reconstruction(
                video_path,
                [float(frame["timestamp_s"]) for frame in frames],
                observations,
                source_meta=effective_source_meta,
                max_points=max_points,
            )
        except Exception:  # noqa: BLE001 - depth is optional; fall through honestly
            depth_payload = None
        if depth_payload is not None:
            if warning:
                depth_payload.setdefault("warnings", []).insert(0, warning)
            return depth_payload
    return _static_bearing_reconstruction(
        video_path, frames, observations, max_points=max_points, warning=warning
    )


def _opencv_sfm_reconstruct(
    video_path: Path,
    observations: list[dict[str, Any]] | None = None,
    *,
    source_meta: dict[str, Any] | None = None,
    keyframes: int | None = None,
    max_dim: int | None = None,
    max_points: int = DEFAULT_CLOUD_POINTS,
) -> dict[str, Any]:
    started = time.perf_counter()
    observations = list(observations or [])
    keyframes = keyframes or _env_int("METRON_3D_KEYFRAMES", DEFAULT_KEYFRAMES, 3)
    max_dim = max_dim or _env_int("METRON_3D_MAX_DIM", DEFAULT_MAX_DIM, 160)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {
            "schema_version": WORLD3D_SCHEMA_VERSION,
            "provider": "opencv_sfm",
            "status": "unavailable",
            "warnings": ["could not open video for 3D reconstruction"],
            "limitations": [],
            "timing_s": None,
        }
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    capture.release()
    if duration <= 0.0 and source_meta:
        duration = float(source_meta.get("duration_s") or 0.0)
    if duration <= 0.0:
        return {
            "schema_version": WORLD3D_SCHEMA_VERSION,
            "provider": "opencv_sfm",
            "status": "unavailable",
            "warnings": ["video duration is unknown; cannot sample keyframes"],
            "limitations": [],
            "timing_s": None,
        }
    times = [round(duration * (index + 0.5) / keyframes, 6) for index in range(keyframes)]
    frames = _sample_video_frames(video_path, times, max_dim=max_dim)
    if len(frames) < 2:
        return {
            "schema_version": WORLD3D_SCHEMA_VERSION,
            "provider": "opencv_sfm",
            "status": "unavailable",
            "warnings": ["fewer than two decodable keyframes for 3D reconstruction"],
            "limitations": [],
            "timing_s": round(time.perf_counter() - started, 3),
        }
    # If the caller gave normalized observations, convert them to original
    # pixel coordinates using source dimensions (or the first frame's original).
    width = int((source_meta or {}).get("width") or frames[0]["original_width"])
    height = int((source_meta or {}).get("height") or frames[0]["original_height"])
    normalized_observations: list[dict[str, Any]] = []
    for item in observations:
        if not isinstance(item, dict):
            continue
        timestamp = _finite_round(item.get("timestamp_s"))
        if timestamp is None:
            continue
        if "u" in item and "v" in item:
            u = _finite_round(item.get("u"))
            v = _finite_round(item.get("v"))
            if u is not None and v is not None and item.get("normalized"):
                u, v = u * width, v * height
        else:
            # result path uses pixel coordinates in source image space
            u = _finite_round(item.get("x_px"))
            v = _finite_round(item.get("y_px"))
        if u is None or v is None:
            continue
        normalized_observations.append({"timestamp_s": timestamp, "u": u, "v": v})

    # Feature extraction on every keyframe.
    for frame in frames:
        gray = cv2.cvtColor(frame["bgr"], cv2.COLOR_BGR2GRAY)
        frame["gray"] = gray
        frame["keypoints"], frame["descriptors"] = _feature_detect(gray)

    # Match consecutive keyframes and estimate camera motion.
    matches_info: list[dict[str, Any]] = []
    displacements: list[float] = []
    for index in range(len(frames) - 1):
        kp1, desc1 = frames[index]["keypoints"], frames[index]["descriptors"]
        kp2, desc2 = frames[index + 1]["keypoints"], frames[index + 1]["descriptors"]
        good, pts1, pts2 = _match_pair(kp1, desc1, kp2, desc2)
        if len(pts1) >= 2:
            displacements.append(float(np.median(np.linalg.norm(pts2 - pts1, axis=1))))
        matches_info.append({"good": good, "pts1": pts1, "pts2": pts2})

    scene_diagonal = float(math.hypot(frames[0]["width"], frames[0]["height"]))
    median_displacement = float(np.median(displacements)) if displacements else 0.0
    enough_matches = sum(1 for info in matches_info if len(info["pts1"]) >= 12)
    # Parallax gate: features must move measurably between keyframes.  The
    # threshold is a fraction of the *sampled* frame diagonal with a 0.5 px
    # noise floor so gentle real pans (sub-1 % of the diagonal per keyframe)
    # still reach the essential-matrix stage instead of being mislabelled as a
    # static camera; genuinely static footage sits at ~0 px displacement and
    # stays gated, and degenerate motion is still caught by the downstream
    # inlier/baseline/triangulation guards.
    if enough_matches == 0 or median_displacement < max(0.5, 0.002 * scene_diagonal):
        result = _depth_or_bearing_reconstruction(
            video_path, frames, normalized_observations,
            source_meta=source_meta, max_points=max_points,
        )
        result["timing_s"] = round(time.perf_counter() - started, 3)
        result["provenance"]["parameters"].update({
            "keyframes": len(frames),
            "median_feature_displacement_px": round(median_displacement, 3),
        })
        return result

    first = frames[0]
    intrinsics = _make_intrinsics(first["width"], first["height"])
    K = _intrinsics_matrix(intrinsics)
    K_inv = np.linalg.inv(K)
    # World-to-camera poses per keyframe (R_wc, t_wc) initialized at identity.
    poses: list[tuple[np.ndarray, np.ndarray] | None] = []
    R_prev = np.eye(3, dtype=np.float64)
    t_prev = np.zeros(3, dtype=np.float64)
    poses.append((R_prev.copy(), t_prev.copy()))
    inlier_counts: list[int] = []
    poses_valid = True
    actual_matches_info: list[dict[str, Any]] = []
    for index, info in enumerate(matches_info):
        good = info["good"]
        pts1, pts2 = info["pts1"], info["pts2"]
        if len(pts1) < 12:
            poses.append(None)
            actual_matches_info.append({**info, "inliers": 0, "R": None, "t": None})
            continue
        try:
            essential, mask = cv2.findEssentialMat(
                pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.5
            )
        except cv2.error:
            essential, mask = None, None
        if essential is None or mask is None:
            poses.append(None)
            actual_matches_info.append({**info, "inliers": 0, "R": None, "t": None})
            continue
        mask_raw = mask.reshape(-1, 1).astype(np.uint8)
        mask = mask_raw.ravel().astype(bool)
        inliers = int(mask.sum())
        inlier_counts.append(inliers)
        if inliers < 10:
            poses.append(None)
            actual_matches_info.append({**info, "inliers": inliers, "R": None, "t": None})
            continue
        try:
            _points, R_rel, t_rel, _pose_mask = cv2.recoverPose(essential, pts1, pts2, K, mask=mask_raw)
        except cv2.error:
            poses.append(None)
            actual_matches_info.append({**info, "inliers": inliers, "R": None, "t": None})
            continue
        if not np.isfinite(R_rel).all() or not np.isfinite(t_rel).all():
            poses.append(None)
            actual_matches_info.append({**info, "inliers": inliers, "R": None, "t": None})
            continue
        R_rel = np.asarray(R_rel, dtype=np.float64)
        t_rel = np.asarray(t_rel, dtype=np.float64).reshape(3)
        # Camera pose chain: X_{k+1} = R_rel X_k + t_rel; X_k = R_prev X_w + t_prev.
        R_curr = R_rel @ R_prev
        t_curr = R_rel @ t_prev + t_rel
        poses.append((R_curr.copy(), t_curr.copy()))
        R_prev, t_prev = R_curr, t_curr
        actual_matches_info.append({
            **info,
            "inliers": inliers,
            "R": R_curr.copy(),
            "t": t_curr.copy(),
            "mask": mask,
        })

    valid_poses = [pose for pose in poses if pose is not None]
    camera_centers = [
        -pose[0].T @ pose[1] for pose in valid_poses
    ] if valid_poses else []
    baseline = float(np.linalg.norm(camera_centers[-1] - camera_centers[0])) if len(camera_centers) >= 2 else 0.0
    if len(valid_poses) < 2 or baseline < 1e-6:
        result = _depth_or_bearing_reconstruction(
            video_path,
            frames,
            normalized_observations,
            source_meta=source_meta,
            max_points=max_points,
            warning="feature matches existed but camera baseline was degenerate; using monocular depth prior or bearing-only fallback",
        )
        result["timing_s"] = round(time.perf_counter() - started, 3)
        return result

    # Triangulate matched features into a sparse point cloud.
    cloud_points: list[np.ndarray] = []
    cloud_colors: list[list[int]] = []
    reprojection_errors: list[float] = []
    keyframe_originals = [
        cv2.resize(
            frame["bgr"],
            (frame["original_width"], frame["original_height"]),
            interpolation=cv2.INTER_LINEAR,
        ) if (frame["original_width"], frame["original_height"]) != (frame["width"], frame["height"]) else frame["bgr"]
        for frame in frames
    ]
    # Cap contributions per pair so the cloud stays bounded.
    max_per_pair = max(30, max_points // max(1, len(actual_matches_info)))
    for index, info in enumerate(actual_matches_info):
        R1 = info.get("R")
        t1 = info.get("t")
        R2 = info.get("R")
        t2 = info.get("t")
        pose1 = poses[index]
        pose2 = poses[index + 1]
        if pose1 is None or pose2 is None or len(info["pts1"]) < 1:
            continue
        R1, t1 = pose1
        R2, t2 = pose2
        mask = info.get("mask")
        pts1 = info["pts1"]
        pts2 = info["pts2"]
        if mask is not None and len(mask) == len(pts1):
            pts1 = pts1[mask]
            pts2 = pts2[mask]
        if len(pts1) < 3:
            continue
        P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
        P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
        try:
            homogeneous = cv2.triangulatePoints(P1, P2, pts1.T.astype(np.float64), pts2.T.astype(np.float64))
        except cv2.error:
            continue
        w = homogeneous[3]
        valid_h = np.abs(w) > 1e-9
        if not valid_h.any():
            continue
        points_world = (homogeneous[:3, valid_h] / w[valid_h]).T
        pts1_valid = pts1[valid_h]
        pts2_valid = pts2[valid_h]
        # Require positive depth in both cameras and finite coordinates.
        z1 = (points_world @ R1.T + t1)[:, 2]
        z2 = (points_world @ R2.T + t2)[:, 2]
        keep = (
            np.isfinite(points_world).all(axis=1)
            & (z1 > 1e-6)
            & (z2 > 1e-6)
            & (z1 < 1e5)
            & (z2 < 1e5)
        )
        points_world = points_world[keep]
        pts1_valid = pts1_valid[keep]
        pts2_valid = pts2_valid[keep]
        if len(points_world) == 0:
            continue
        # Reprojection error filter (pixels).
        proj1 = (points_world @ P1[:, :3].T + P1[:, 3])
        proj2 = (points_world @ P2[:, :3].T + P2[:, 3])
        ok_proj = (np.abs(proj1[:, 2]) > 1e-9) & (np.abs(proj2[:, 2]) > 1e-9)
        if not ok_proj.any():
            continue
        denom1 = np.where(np.abs(proj1[:, 2]) > 1e-9, proj1[:, 2], np.nan)
        denom2 = np.where(np.abs(proj2[:, 2]) > 1e-9, proj2[:, 2], np.nan)
        u1 = proj1[:, 0] / denom1
        v1 = proj1[:, 1] / denom1
        u2 = proj2[:, 0] / denom2
        v2 = proj2[:, 1] / denom2
        err = np.maximum(
            np.hypot(u1 - pts1_valid[:, 0], v1 - pts1_valid[:, 1]),
            np.hypot(u2 - pts2_valid[:, 0], v2 - pts2_valid[:, 1]),
        )
        good_error = np.isfinite(err) & (err <= 4.0)
        points_world = points_world[good_error]
        pts1_valid = pts1_valid[good_error]
        err = err[good_error]
        if len(points_world) == 0:
            continue
        if len(points_world) > max_per_pair:
            stride = max(1, int(math.ceil(len(points_world) / max_per_pair)))
            points_world = points_world[::stride]
            pts1_valid = pts1_valid[::stride]
            err = err[::stride]
        frame_bgr = keyframe_originals[index]
        orig_w, orig_h = frame_bgr.shape[1], frame_bgr.shape[0]
        sx = orig_w / max(1.0, float(frames[index]["width"]))
        sy = orig_h / max(1.0, float(frames[index]["height"]))
        for point3d, pixel, error in zip(points_world, pts1_valid, err):
            bx = max(0, min(orig_w - 1, int(round(pixel[0] * sx))))
            by = max(0, min(orig_h - 1, int(round(pixel[1] * sy))))
            blue, green, red = [int(c) for c in frame_bgr[by, bx]]
            cloud_points.append(np.asarray(point3d, dtype=np.float64))
            cloud_colors.append([red, green, blue])
            reprojection_errors.append(float(error))

    # Dense scene depth: Farneback optical flow between adjacent keyframes,
    # triangulated with the recovered poses (open-source, CPU-only).  Sparse
    # ORB tracks alone leave the cloud too thin to view; a regular grid of
    # flow-constrained samples lifts it to a viewable surface while the same
    # positive-depth and reprojection filters keep it honest.
    dense_budget = max_points * 4
    dense_added = 0
    for index in range(len(frames) - 1):
        if dense_added >= dense_budget:
            break
        pose1, pose2 = poses[index], poses[index + 1]
        if pose1 is None or pose2 is None:
            continue
        gray1, gray2 = frames[index]["gray"], frames[index + 1]["gray"]
        try:
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
        except cv2.error:
            continue
        height, width = gray1.shape[:2]
        step = 4
        grid_y, grid_x = np.mgrid[step // 2:height:step, step // 2:width:step]
        xs = grid_x.astype(np.float32).ravel()
        ys = grid_y.astype(np.float32).ravel()
        flow_x = flow[grid_y, grid_x, 0].ravel()
        flow_y = flow[grid_y, grid_x, 1].ravel()
        grid_pts1 = np.stack([xs, ys], axis=1).reshape(-1, 1, 2).astype(np.float64)
        grid_pts2 = np.stack([xs + flow_x, ys + flow_y], axis=1).reshape(-1, 1, 2).astype(np.float64)
        R1, t1 = pose1
        R2, t2 = pose2
        P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
        P2 = K @ np.hstack([R2, t2.reshape(3, 1)])
        try:
            homogeneous = cv2.triangulatePoints(P1, P2, grid_pts1, grid_pts2)
        except cv2.error:
            continue
        w = homogeneous[3]
        valid_h = np.abs(w) > 1e-9
        if not valid_h.any():
            continue
        points_world = (homogeneous[:3, valid_h] / w[valid_h]).T
        pts1_valid = grid_pts1[valid_h].reshape(-1, 2)
        pts2_valid = grid_pts2[valid_h].reshape(-1, 2)
        z1 = (points_world @ R1.T + t1)[:, 2]
        z2 = (points_world @ R2.T + t2)[:, 2]
        keep = (
            np.isfinite(points_world).all(axis=1)
            & (z1 > 1e-6)
            & (z2 > 1e-6)
            & (z1 < 1e5)
            & (z2 < 1e5)
        )
        points_world = points_world[keep]
        pts1_valid = pts1_valid[keep]
        pts2_valid = pts2_valid[keep]
        if len(points_world) == 0:
            continue
        proj1 = points_world @ P1[:, :3].T + P1[:, 3]
        proj2 = points_world @ P2[:, :3].T + P2[:, 3]
        ok_proj = (np.abs(proj1[:, 2]) > 1e-9) & (np.abs(proj2[:, 2]) > 1e-9)
        if not ok_proj.any():
            continue
        denom1 = np.where(np.abs(proj1[:, 2]) > 1e-9, proj1[:, 2], np.nan)
        denom2 = np.where(np.abs(proj2[:, 2]) > 1e-9, proj2[:, 2], np.nan)
        u1 = proj1[:, 0] / denom1
        v1 = proj1[:, 1] / denom1
        u2 = proj2[:, 0] / denom2
        v2 = proj2[:, 1] / denom2
        err = np.maximum(
            np.hypot(u1 - pts1_valid[:, 0], v1 - pts1_valid[:, 1]),
            np.hypot(u2 - pts2_valid[:, 0], v2 - pts2_valid[:, 1]),
        )
        good_error = np.isfinite(err) & (err <= 3.0)
        points_world = points_world[good_error]
        pts1_valid = pts1_valid[good_error]
        err = err[good_error]
        if len(points_world) == 0:
            continue
        remaining = dense_budget - dense_added
        if len(points_world) > remaining:
            stride = max(1, int(math.ceil(len(points_world) / max(1, remaining))))
            points_world = points_world[::stride]
            pts1_valid = pts1_valid[::stride]
            err = err[::stride]
        frame_bgr = keyframe_originals[index]
        orig_w, orig_h = frame_bgr.shape[1], frame_bgr.shape[0]
        sx = orig_w / max(1.0, float(frames[index]["width"]))
        sy = orig_h / max(1.0, float(frames[index]["height"]))
        bx = np.clip(np.rint(pts1_valid[:, 0] * sx).astype(int), 0, orig_w - 1)
        by = np.clip(np.rint(pts1_valid[:, 1] * sy).astype(int), 0, orig_h - 1)
        pixels = frame_bgr[by, bx]
        for point3d, pixel_bgr, error in zip(points_world, pixels, err):
            cloud_points.append(np.asarray(point3d, dtype=np.float64))
            cloud_colors.append([int(pixel_bgr[2]), int(pixel_bgr[1]), int(pixel_bgr[0])])
            reprojection_errors.append(float(error))
        dense_added += len(points_world)

    if len(cloud_points) < 8:
        result = _depth_or_bearing_reconstruction(
            video_path,
            frames,
            normalized_observations,
            source_meta=source_meta,
            max_points=max_points,
            warning="multi-view triangulation produced too few reliable scene points; falling back to depth prior or bearing-only view",
        )
        result["timing_s"] = round(time.perf_counter() - started, 3)
        return result

    # Normalize scale/center for stable visualization but keep up-to-scale
    # coordinates in camera units (scale arbitrary).  Center the cloud at its
    # median and scale robustly for display; preserve ratio geometry.
    cloud_array = np.asarray(cloud_points, dtype=np.float64)
    center = np.median(cloud_array, axis=0)
    extent = float(np.max(np.linalg.norm(cloud_array - center, axis=1))) or 1.0
    display_scale = 1.0 / extent
    cloud_display = (cloud_array - center) * display_scale
    if len(cloud_display) > max_points:
        stride = max(1, int(math.ceil(len(cloud_display) / max_points)))
        cloud_display = cloud_display[::stride]
        cloud_colors = cloud_colors[::stride]
        kept_cloud_array = cloud_array[::stride]
    else:
        kept_cloud_array = cloud_array
    # Camera trajectory in the same display frame.
    camera_poses_payload: list[dict[str, Any]] = []
    camera_trajectory: list[list[float]] = []
    for index, (frame, pose) in enumerate(zip(frames, poses)):
        if pose is None:
            continue
        R_wc, t_wc = pose
        center_cam = -R_wc.T @ t_wc
        display_center = (center_cam - center) * display_scale
        camera_trajectory.append([round(float(v), 6) for v in display_center])
        camera_poses_payload.append({
            "frame_index": int(frame["frame_index"]),
            "timestamp_s": round(float(frame["timestamp_s"]), 6),
            "position": [round(float(v), 6) for v in display_center],
            "rotation_w2c": [[round(float(v), 6) for v in row] for row in R_wc],
            "position_unscaled": [round(float(v), 6) for v in center_cam],
        })

    # Estimate object 3D positions using local scene depth if enough nearby
    # triangulated scene points exist in the sample's keyframe.
    object_trajectory: list[dict[str, Any]] = []
    accurate_count = 0
    for item in normalized_observations[:DEFAULT_OBSERVATION_POINTS]:
        timestamp = float(item["timestamp_s"])
        u_orig, v_orig = float(item["u"]), float(item["v"])
        nearest_index = min(range(len(frames)), key=lambda idx: abs(frames[idx]["timestamp_s"] - timestamp))
        pose = poses[nearest_index]
        if pose is None:
            continue
        frame = frames[nearest_index]
        R_wc, t_wc = pose
        u = u_orig * float(frame["scale_x"])
        v = v_orig * float(frame["scale_y"])
        # Project triangulated scene points into this keyframe.
        camera_centers_points = cloud_array if len(cloud_array) < 2000 else cloud_array[:: max(1, len(cloud_array) // 2000)]
        cam_points = camera_centers_points @ R_wc.T + t_wc
        valid = cam_points[:, 2] > 1e-6
        if valid.any():
            cam_points = cam_points[valid]
            world_valid = camera_centers_points[valid]
            proj = cam_points @ K.T
            proj_uv = proj[:, :2] / proj[:, 2:3]
            distances = np.hypot(proj_uv[:, 0] - u, proj_uv[:, 1] - v)
            radius = 0.14 * float(max(frame["width"], frame["height"]))
            near = distances <= radius
            if near.sum() >= 3:
                depths = cam_points[near, 2]
                depth = float(np.median(depths))
                # Use the nearest points' median world position for stability.
                nearest_idx = np.argsort(distances[near])[: max(3, min(12, int(near.sum())))]
                local_world = world_valid[near][nearest_idx]
                # Interpolate: ray at median scene depth via pinhole.
                ray_cam = K_inv @ np.asarray([u, v, 1.0])
                point_cam = ray_cam * depth
                point_world = R_wc.T @ (point_cam - t_wc)
                display_point = (point_world - center) * display_scale
                object_trajectory.append({
                    "timestamp_s": round(timestamp, 6),
                    "position": [round(float(val), 6) for val in display_point],
                    "status": "estimated_from_local_scene_depth",
                })
                accurate_count += 1
                continue
        object_trajectory.append({
            "timestamp_s": round(timestamp, 6),
            "position": None,
            "status": "bearing_only_insufficient_scene_depth",
        })

    if accurate_count == 0 and normalized_observations:
        # Keep a bearing-only fronto-parallel projection in the display frame so
        # the viewer still has something honest to show, clearly labelled.
        for item in normalized_observations[:DEFAULT_OBSERVATION_POINTS]:
            timestamp = float(item["timestamp_s"])
            u_orig, v_orig = float(item["u"]), float(item["v"])
            frame = frames[0]
            ray = K_inv @ np.asarray([u_orig * frame["scale_x"], v_orig * frame["scale_y"], 1.0])
            ray = ray / max(1e-9, ray[2])
            object_trajectory.append({
                "timestamp_s": round(timestamp, 6),
                "position": [round(float(ray[0]), 6), round(float(ray[1]), 6), 1.0],
                "status": "fronto_parallel_bearing_only",
            })
        object_trajectory = [item for item in object_trajectory if item.get("status") == "fronto_parallel_bearing_only"]

    warnings: list[str] = []
    if accurate_count == 0 and normalized_observations:
        warnings.append("object depth could not be triangulated from local scene geometry; object path shown as bearing-only rays")
    if len(valid_poses) < len(frames):
        warnings.append(f"{len(frames) - len(valid_poses)} keyframe(s) had too few inliers and were skipped in the camera chain")
    reprojection_median = float(np.median(reprojection_errors)) if reprojection_errors else None
    return {
        "schema_version": WORLD3D_SCHEMA_VERSION,
        "provider": "opencv_sfm",
        "status": "reconstructed" if accurate_count > 0 else "sparse_scene_only",
        "world_frame": {
            "scale": "arbitrary",
            "units": "normalized_reconstruction_units",
            "scale_calibrated": False,
            "up_to_scale": True,
            "depth_recoverable": True,
            "note": "monocular reconstruction is defined up to an arbitrary similarity scale; coordinates are centered/scaled for display, not metric",
        },
        "camera": {
            "model": "pinhole_essential_matrix_chain",
            "intrinsics": intrinsics,
            "poses": camera_poses_payload,
            "trajectory": camera_trajectory,
        },
        "point_cloud": {
            "count": len(cloud_display),
            "points": [[round(float(v), 6) for v in point] for point in cloud_display],
            "colors": cloud_colors,
            "sampled_from": len(cloud_array),
        },
        "object_trajectory": object_trajectory,
        "accuracy": {
            "keyframes": len(frames),
            "camera_poses": len(camera_poses_payload),
            "matches_median": int(np.median([info["inliers"] for info in actual_matches_info if info.get("inliers")])) if any(info.get("inliers") for info in actual_matches_info) else 0,
            "inliers_median": int(np.median(inlier_counts)) if inlier_counts else 0,
            "reprojection_error_px_median": round(reprojection_median, 3) if reprojection_median is not None else None,
            "scale_calibrated": False,
            "depth_status": "triangulated" if accurate_count > 0 else "unavailable",
            "baseline_units": round(baseline, 4),
        },
        "warnings": warnings,
        "limitations": [
            "built-in CPU fallback uses a sparse ORB/essential-matrix chain with an assumed focal length; it is not a learned dense reconstruction",
            "monocular scale is arbitrary; use LingBot-Map/VGGT/DUSt3R or an external calibration for metric 3D",
            "object depth is estimated from nearby triangulated static scene points when available; moving-object depth is not identifiable from a single static view",
            "camera poses accumulate drift over long sequences and are not bundle-adjusted",
        ],
        "provenance": {
            "module": "metron_3d",
            "backend": "opencv_sfm",
            "algorithm_version": WORLD3D_ALGORITHM_VERSION,
            "heavy_lifting_project": "OpenCV multi-view geometry (built-in CPU fallback)",
            "parameters": {
                "keyframes": len(frames),
                "max_dim": max_dim,
                "max_points": max_points,
                "focal_model": intrinsics["source"],
            },
        },
        "timing_s": round(time.perf_counter() - started, 3),
    }


def _lingbot_paths() -> dict[str, str | None]:
    repo = os.environ.get("LINGBOT_MAP_REPO", "").strip() or None
    python = os.environ.get("LINGBOT_MAP_PYTHON", "").strip() or None
    model = os.environ.get("LINGBOT_MAP_MODEL", "").strip() or None
    if python is None and repo:
        candidates = [
            Path(repo) / ".venv" / "bin" / "python",
            Path(repo) / "venv" / "bin" / "python",
        ]
        for candidate in candidates:
            if candidate.exists():
                python = str(candidate)
                break
    return {"repo": repo, "python": python, "model": model}


def _lingbot_configured() -> bool:
    paths = _lingbot_paths()
    return bool(paths["python"] and paths["model"])


def _observations_payload(result: dict[str, Any] | None, observations: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if observations is not None:
        payload: list[dict[str, Any]] = []
        for item in observations:
            if not isinstance(item, dict):
                continue
            time_value = _finite_round(item.get("timestamp_s"))
            u = _finite_round(item.get("u", item.get("x_px")))
            v = _finite_round(item.get("v", item.get("y_px")))
            if time_value is None or u is None or v is None:
                continue
            payload.append({"timestamp_s": time_value, "u": u, "v": v, "normalized": bool(item.get("normalized", False))})
        return payload[:DEFAULT_OBSERVATION_POINTS]
    if not isinstance(result, dict):
        return []
    source = result.get("source") if isinstance(result.get("source"), dict) else {}
    width = _finite_round(source.get("width")) or 0.0
    height = _finite_round(source.get("height")) or 0.0
    path = result.get("path") if isinstance(result.get("path"), list) else []
    payload = []
    for item in path[:DEFAULT_OBSERVATION_POINTS]:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        time_value = _finite_round(item[0])
        x_px = _finite_round(item[1])
        y_px = _finite_round(item[2])
        if time_value is None or x_px is None or y_px is None:
            continue
        payload.append({
            "timestamp_s": time_value,
            "u": (x_px / width) if width > 0 else x_px,
            "v": (y_px / height) if height > 0 else y_px,
            "normalized": True,
            "x_px": x_px,
            "y_px": y_px,
        })
    return payload


def _external_payload(
    data: dict[str, Any],
    *,
    provider: str,
    video_path: Path,
    source_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Normalize an external/runner JSON contract into the world3d payload."""
    payload = dict(data) if isinstance(data, dict) else {}
    point_cloud = payload.get("point_cloud") if isinstance(payload.get("point_cloud"), dict) else {}
    points = point_cloud.get("points") if isinstance(point_cloud.get("points"), list) else []
    colors = point_cloud.get("colors") if isinstance(point_cloud.get("colors"), list) else []
    clean_points: list[list[float]] = []
    clean_colors: list[list[int]] = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) < 3:
            continue
        xyz = [_finite_round(point[0]), _finite_round(point[1]), _finite_round(point[2])]
        if any(value is None for value in xyz):
            continue
        clean_points.append([float(value) for value in xyz])  # type: ignore[arg-type]
        color = colors[index] if index < len(colors) and isinstance(colors[index], (list, tuple)) and len(colors[index]) >= 3 else [160, 180, 200]
        clean_colors.append([int(max(0, min(255, round(float(c))))) for c in color[:3]])
    if len(clean_points) > DEFAULT_CLOUD_POINTS * 2:
        stride = max(1, int(math.ceil(len(clean_points) / (DEFAULT_CLOUD_POINTS * 2))))
        clean_points = clean_points[::stride]
        clean_colors = clean_colors[::stride]

    observations = payload.get("observations") if isinstance(payload.get("observations"), list) else []
    object_trajectory: list[dict[str, Any]] = []
    for item in observations:
        if not isinstance(item, dict):
            continue
        time_value = _finite_round(item.get("timestamp_s"))
        if time_value is None:
            continue
        raw_position = item.get("position")
        if isinstance(raw_position, (list, tuple)) and len(raw_position) >= 3:
            xyz = [_finite_round(raw_position[0]), _finite_round(raw_position[1]), _finite_round(raw_position[2])]
            if all(value is not None for value in xyz):
                entry: dict[str, Any] = {
                    "timestamp_s": time_value,
                    "position": [float(value) for value in xyz],  # type: ignore[arg-type]
                    "status": str(item.get("status") or "external_reconstruction"),
                }
                confidence = _finite_round(item.get("confidence"))
                if confidence is not None:
                    entry["confidence"] = confidence
                object_trajectory.append(entry)
                continue
        object_trajectory.append({
            "timestamp_s": time_value,
            "position": None,
            "status": str(item.get("status") or "bearing_only"),
        })

    camera = payload.get("camera") if isinstance(payload.get("camera"), dict) else {}
    camera_poses = camera.get("poses") if isinstance(camera.get("poses"), list) else []
    camera_trajectory = camera.get("trajectory") if isinstance(camera.get("trajectory"), list) else [
        pose.get("position") for pose in camera_poses if isinstance(pose, dict) and isinstance(pose.get("position"), list)
    ]
    world_frame = payload.get("world_frame") if isinstance(payload.get("world_frame"), dict) else {
        "scale": "arbitrary",
        "units": "model_units",
        "scale_calibrated": False,
        "up_to_scale": True,
        "depth_recoverable": True,
        "note": "monocular reconstruction is defined up to an arbitrary scale unless calibrated",
    }
    world_frame.setdefault("scale_calibrated", False)
    warnings = [str(item) for item in (payload.get("warnings") or [])]
    limitations = [str(item) for item in (payload.get("limitations") or [])] or [
        "external reconstruction outputs are monocular and scale-ambiguous unless a calibration is supplied",
    ]
    accuracy = payload.get("accuracy") if isinstance(payload.get("accuracy"), dict) else {}
    accuracy.setdefault("scale_calibrated", bool(world_frame.get("scale_calibrated", False)))
    has_object = any(item.get("position") is not None for item in object_trajectory)
    status = str(payload.get("status") or ("reconstructed" if clean_points and has_object else "sparse_scene_only" if clean_points else "failed"))
    return {
        "schema_version": WORLD3D_SCHEMA_VERSION,
        "provider": provider,
        "status": status,
        "world_frame": world_frame,
        "camera": {
            "model": str(camera.get("model") or "external_3d_backend"),
            "intrinsics": camera.get("intrinsics") or {},
            "poses": camera_poses,
            "trajectory": camera_trajectory,
        },
        "point_cloud": {
            "count": len(clean_points),
            "points": clean_points,
            "colors": clean_colors,
            "sampled_from": int(point_cloud.get("sampled_from") or len(clean_points)),
        },
        "object_trajectory": object_trajectory,
        "accuracy": accuracy,
        "warnings": warnings,
        "limitations": limitations,
        "provenance": {
            "module": "metron_3d",
            "backend": provider,
            "algorithm_version": WORLD3D_ALGORITHM_VERSION,
            "heavy_lifting_project": payload.get("heavy_lifting_project") or provider,
            "parameters": payload.get("parameters") or {},
            "external_provenance": payload.get("provenance") or {},
        },
        "timing_s": _finite_round(payload.get("timing_s")),
    }


def _run_lingbot_map(
    video_path: Path,
    observations_payload: list[dict[str, Any]],
    *,
    timeout_s: float,
    source_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    paths = _lingbot_paths()
    if not paths["python"] or not paths["model"]:
        raise RuntimeError(
            "LingBot-Map is not configured: set LINGBOT_MAP_PYTHON and LINGBOT_MAP_MODEL "
            "(and optionally LINGBOT_MAP_REPO)"
        )
    if not Path(str(paths["python"])).exists():
        raise RuntimeError(f"LINGBOT_MAP_PYTHON does not exist: {paths['python']}")
    if not Path(str(paths["model"])).exists():
        raise RuntimeError(f"LINGBOT_MAP_MODEL checkpoint does not exist: {paths['model']}")
    runner = Path(__file__).resolve().parent / "tools" / "lingbot_map_runner.py"
    if not runner.exists():
        raise RuntimeError(f"LingBot-Map runner script is missing: {runner}")
    with tempfile.TemporaryDirectory(prefix="metron-lingbot-") as directory:
        work = Path(directory)
        observations_path = work / "observations.json"
        observations_path.write_text(json.dumps(observations_payload), encoding="utf-8")
        output_dir = work / "out"
        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(paths["python"]),
            str(runner),
            "--video_path", str(video_path),
            "--model_path", str(paths["model"]),
            "--output_dir", str(output_dir),
            "--observations_json", str(observations_path),
            "--fps", str(_env_int("METRON_3D_LINGBOT_FPS", 2, 1)),
            "--mode", os.environ.get("METRON_3D_LINGBOT_MODE", "streaming").strip() or "streaming",
            "--max_frames", str(_env_int("METRON_3D_LINGBOT_MAX_FRAMES", 24, 2)),
        ]
        if _env_flag("METRON_3D_LINGBOT_USE_SDPA", True):
            command.append("--use_sdpa")
        device = os.environ.get("METRON_3D_LINGBOT_DEVICE", "").strip()
        if device:
            command.extend(["--device", device])
        env = os.environ.copy()
        pythonpath = env.get("PYTHONPATH", "")
        if paths["repo"]:
            env["PYTHONPATH"] = str(Path(str(paths["repo"])).resolve()) + (os.pathsep + pythonpath if pythonpath else "")
        try:
            completed = subprocess.run(
                command,
                cwd=str(paths["repo"]) if paths["repo"] else None,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(1.0, timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"LingBot-Map exceeded the {timeout_s:.0f}s 3D budget") from error
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-600:]
            raise RuntimeError(f"LingBot-Map runner exited with {completed.returncode}: {tail}")
        result_path = output_dir / "result.json"
        if not result_path.exists():
            raise RuntimeError("LingBot-Map runner finished without writing result.json")
        data = json.loads(result_path.read_text(encoding="utf-8"))
    payload = _external_payload(
        data,
        provider="lingbot-map",
        video_path=video_path,
        source_meta=source_meta,
    )
    payload["provenance"]["runner"] = str(runner)
    payload["provenance"]["elapsed_s"] = round(time.perf_counter() - started, 3)
    payload["heavy_lifting_project"] = "Robbyant/lingbot-map"
    return payload


def _run_external_command(
    backend: str,
    video_path: Path,
    observations_payload: list[dict[str, Any]],
    *,
    timeout_s: float,
    source_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    template = os.environ.get("METRON_3D_COMMAND", "").strip()
    if not template:
        raise RuntimeError(
            f"3D backend {backend!r} is not configured: set METRON_3D_COMMAND with "
            "{video}, {output_dir} and {observations} placeholders (or configure LingBot-Map)"
        )
    with tempfile.TemporaryDirectory(prefix="metron-3d-ext-") as directory:
        work = Path(directory)
        observations_path = work / "observations.json"
        observations_path.write_text(json.dumps(observations_payload), encoding="utf-8")
        output_dir = work / "out"
        output_dir.mkdir(parents=True, exist_ok=True)
        command = (
            template.replace("{video}", str(video_path))
            .replace("{output_dir}", str(output_dir))
            .replace("{observations}", str(observations_path))
        )
        try:
            completed = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=max(1.0, timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"external 3D backend {backend!r} exceeded the {timeout_s:.0f}s budget") from error
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-600:]
            raise RuntimeError(f"external 3D backend {backend!r} exited with {completed.returncode}: {tail}")
        result_path = output_dir / "result.json"
        if not result_path.exists():
            raise RuntimeError(f"external 3D backend {backend!r} did not write {result_path}")
        data = json.loads(result_path.read_text(encoding="utf-8"))
    payload = _external_payload(
        data,
        provider=backend,
        video_path=video_path,
        source_meta=source_meta,
    )
    payload["provenance"]["elapsed_s"] = round(time.perf_counter() - started, 3)
    return payload


def _describe_backend(backend_id: str) -> dict[str, Any]:
    lingbot = _lingbot_configured()
    if backend_id == "midas_depth":
        return depth_backend_info()
    return {
        "lingbot-map": {
            "available": lingbot,
            "kind": "external_gpu_project",
            "url": "https://github.com/Robbyant/lingbot-map",
            "requires": ["LINGBOT_MAP_PYTHON", "LINGBOT_MAP_MODEL", "optional LINGBOT_MAP_REPO"],
            "note": "streaming feed-forward 3D reconstruction; heavy lifting done by LingBot-Map",
        },
        "external": {
            "available": bool(os.environ.get("METRON_3D_COMMAND", "").strip()),
            "kind": "command_adapter",
            "requires": ["METRON_3D_COMMAND"],
            "supported_named_backends": ["vggt", "dust3r", "mast3r", "cut3r", "map2slam", "colmap"],
            "note": "run any installed 3D project via a command template and JSON output contract",
        },
        "opencv_sfm": {
            "available": True,
            "kind": "builtin_cpu_fallback",
            "note": "sparse ORB/essential-matrix reconstruction up to scale; static cameras are labelled bearing-only",
        },
    }.get(backend_id, {"available": False})


def world3d_capabilities() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "enabled": _env_flag("METRON_3D_ENABLED", True),
        "configured_backend": os.environ.get("METRON_3D_BACKEND", "auto").strip() or "auto",
        "backends": {
            "lingbot-map": _describe_backend("lingbot-map"),
            "external": _describe_backend("external"),
            "midas_depth": _describe_backend("midas_depth"),
            "opencv_sfm": _describe_backend("opencv_sfm"),
        },
    }


def _requested_backend() -> str:
    raw = (os.environ.get("METRON_3D_BACKEND", "auto").strip() or "auto").lower()
    if raw in ("midas", "midas-depth", "midas_depth", "depth", "monocular-depth", "depth-prior"):
        return "midas_depth"
    if raw in ("opencv", "opencv_sfm", "opencv-sfm", "builtin", "auto"):
        if raw != "auto":
            return "opencv_sfm"
        if _lingbot_configured():
            return "lingbot-map"
        if os.environ.get("METRON_3D_COMMAND", "").strip():
            return "external"
        # Auto prefers the textured monocular-depth scene when the ONNX model
        # is present; it is labelled as a depth prior and is far more legible
        # than a sparse ORB triangulation for typical handheld clips.
        if depth_model_available() and _env_flag("METRON_3D_AUTO_DEPTH", True):
            return "midas_depth"
        return "opencv_sfm"
    return _EXTERNAL_BACKENDS.get(raw, raw)


def reconstruct_video_world3d(
    video_path: str | Path,
    *,
    result: dict[str, Any] | None = None,
    observations: list[dict[str, Any]] | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Run the configured 3D backend for ``video_path`` and return ``world3d``.

    Never raises for backend failures: errors are recorded in the result with a
    truthful ``status`` and, when enabled, the built-in CPU fallback is used.
    """
    if not _env_flag("METRON_3D_ENABLED", True):
        return {
            "schema_version": WORLD3D_SCHEMA_VERSION,
            "provider": "disabled",
            "status": "disabled",
            "warnings": ["3D reconstruction disabled via METRON_3D_ENABLED"],
            "limitations": [],
            "point_cloud": {"count": 0, "points": [], "colors": [], "sampled_from": 0},
            "camera": {"poses": [], "trajectory": []},
            "object_trajectory": [],
            "accuracy": {},
            "provenance": {"module": "metron_3d", "algorithm_version": WORLD3D_ALGORITHM_VERSION},
        }
    path = Path(video_path)
    backend = _requested_backend()
    source_meta = None
    if isinstance(result, dict) and isinstance(result.get("source"), dict):
        source_meta = result["source"]
    observations_payload = _observations_payload(result, observations)
    timeout_s = _env_float("METRON_3D_TIMEOUT_S", 20.0)
    if progress is not None:
        try:
            progress({"stage": "reconstructing_3d", "backend": backend})
        except Exception:
            pass

    if backend == "midas_depth":
        started = time.perf_counter()
        if depth_model_available():
            try:
                times = [0.0]
                if source_meta and float(source_meta.get("duration_s") or 0.0) > 0.0:
                    duration = float(source_meta["duration_s"])
                    try:
                        desired = max(2, min(12, int(os.environ.get("METRON_DEPTH_KEYFRAMES", "6"))))
                    except ValueError:
                        desired = 6
                    times = [round(duration * (index + 0.5) / desired, 6) for index in range(desired)]
                depth_payload = _depth_scene_reconstruction(
                    path, times, observations_payload, source_meta=source_meta
                )
                if depth_payload is not None:
                    depth_payload["requested_provider"] = "midas_depth"
                    depth_payload["fallback_used"] = False
                    return depth_payload
            except Exception as error:  # noqa: BLE001
                provider_error = str(error)[:400]
            else:
                provider_error = "depth model failed to produce a reconstruction"
        else:
            provider_error = "depth ONNX model was not found"
        fallback = _opencv_sfm_reconstruct(path, observations_payload, source_meta=source_meta)
        fallback["requested_provider"] = "midas_depth"
        fallback["fallback_used"] = True
        fallback["provider_error"] = provider_error
        fallback.setdefault("warnings", []).insert(
            0,
            f"configured 3D backend 'midas_depth' unavailable ({provider_error[:160]}); used fallback",
        )
        return fallback

    if backend in ("lingbot-map", "external") or backend in _EXTERNAL_BACKENDS.values():
        started = time.perf_counter()
        try:
            if backend == "lingbot-map":
                payload = _run_lingbot_map(
                    path,
                    observations_payload,
                    timeout_s=timeout_s,
                    source_meta=source_meta,
                )
            else:
                payload = _run_external_command(
                    backend,
                    path,
                    observations_payload,
                    timeout_s=timeout_s,
                    source_meta=source_meta,
                )
            payload["requested_provider"] = backend
            payload["fallback_used"] = False
            return payload
        except Exception as error:  # noqa: BLE001 - 3D is optional and must not fail analysis
            fallback_enabled = _env_flag("METRON_3D_FALLBACK_OPENCV", True)
            if fallback_enabled and backend != "opencv_sfm":
                fallback = _opencv_sfm_reconstruct(
                    path,
                    observations_payload,
                    source_meta=source_meta,
                )
                fallback["requested_provider"] = backend
                fallback["fallback_used"] = True
                fallback["provider_error"] = str(error)[:500]
                fallback.setdefault("warnings", []).insert(
                    0,
                    f"configured 3D backend {backend!r} failed ({str(error)[:180]}); used built-in CPU fallback",
                )
                fallback.setdefault("provenance", {})["requested_backend"] = backend
                fallback["provenance"]["fallback_reason"] = str(error)[:500]
                return fallback
            return {
                "schema_version": WORLD3D_SCHEMA_VERSION,
                "provider": backend,
                "status": "failed",
                "requested_provider": backend,
                "fallback_used": False,
                "warnings": [f"configured 3D backend {backend!r} failed: {str(error)[:400]}"],
                "limitations": ["3D reconstruction failed; 2D measurements are unaffected"],
                "point_cloud": {"count": 0, "points": [], "colors": [], "sampled_from": 0},
                "camera": {"poses": [], "trajectory": []},
                "object_trajectory": [],
                "accuracy": {"scale_calibrated": False},
                "provenance": {
                    "module": "metron_3d",
                    "backend": backend,
                    "algorithm_version": WORLD3D_ALGORITHM_VERSION,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                },
            }
    return _opencv_sfm_reconstruct(path, observations_payload, source_meta=source_meta)


# ---------------------------------------------------------------------------
# 3D Gaussian-splat export (open-source 3DGS conventions).
#
# The point cloud is lifted into the standard INRIA/3DGS parameterisation —
# position, SH degree-0 colour, logit opacity, log-scales and a quaternion —
# so the result can be opened directly in Blender 5.3's native splat import,
# superSplat, MeshLab or the open-source Spark renderer.
# ---------------------------------------------------------------------------

SH_C0 = 0.28209479177387814  # spherical-harmonics degree-0 constant (INRIA 3DGS)
SPLAT_OPACITY = 0.85
PLY_PROPERTIES = (
    "x", "y", "z",
    "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
)


def _quaternions_from_axes(t1: np.ndarray, t2: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Batched rotation-matrix → quaternion (w, x, y, z) via Shepperd's method.

    ``t1``/``t2``/``n`` are orthonormal column axes of each splat's local
    frame (two tangents and the surface normal).
    """
    # R[:, i, j] = axis_j[i]  (columns are the axes).
    rotation = np.stack([t1, t2, n], axis=2)
    m00, m01, m02 = rotation[:, 0, 0], rotation[:, 0, 1], rotation[:, 0, 2]
    m10, m11, m12 = rotation[:, 1, 0], rotation[:, 1, 1], rotation[:, 1, 2]
    m20, m21, m22 = rotation[:, 2, 0], rotation[:, 2, 1], rotation[:, 2, 2]
    trace = m00 + m11 + m22
    n_points = rotation.shape[0]
    qw = np.zeros(n_points)
    qx = np.zeros(n_points)
    qy = np.zeros(n_points)
    qz = np.zeros(n_points)

    cond0 = (trace > 0.0)
    s0 = trace + 1.0
    s0s = np.sqrt(np.maximum(s0, 1e-12)) * 2.0
    qw = np.where(cond0, 0.25 * s0s, qw)
    qx = np.where(cond0, (m21 - m12) / np.maximum(s0s, 1e-9), qx)
    qy = np.where(cond0, (m02 - m20) / np.maximum(s0s, 1e-9), qy)
    qz = np.where(cond0, (m10 - m01) / np.maximum(s0s, 1e-9), qz)

    done = cond0
    cond1 = (~done) & (m00 >= m11) & (m00 >= m22)
    s1s = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-12)) * 2.0
    qw = np.where(cond1, (m21 - m12) / np.maximum(s1s, 1e-9), qw)
    qx = np.where(cond1, 0.25 * s1s, qx)
    qy = np.where(cond1, (m01 + m10) / np.maximum(s1s, 1e-9), qy)
    qz = np.where(cond1, (m02 + m20) / np.maximum(s1s, 1e-9), qz)

    done = done | cond1
    cond2 = (~done) & (m11 >= m22)
    s2s = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-12)) * 2.0
    qw = np.where(cond2, (m02 - m20) / np.maximum(s2s, 1e-9), qw)
    qx = np.where(cond2, (m01 + m10) / np.maximum(s2s, 1e-9), qx)
    qy = np.where(cond2, 0.25 * s2s, qy)
    qz = np.where(cond2, (m12 + m21) / np.maximum(s2s, 1e-9), qz)

    done = done | cond2
    cond3 = ~done
    s3s = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-12)) * 2.0
    qw = np.where(cond3, (m10 - m01) / np.maximum(s3s, 1e-9), qw)
    qx = np.where(cond3, (m02 + m20) / np.maximum(s3s, 1e-9), qx)
    qy = np.where(cond3, (m12 + m21) / np.maximum(s3s, 1e-9), qy)
    qz = np.where(cond3, 0.25 * s3s, qz)

    quaternions = np.stack([qw, qx, qy, qz], axis=1)
    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    return quaternions / np.maximum(norms, 1e-12)


def gaussian_splats_from_world3d(payload: dict[str, Any]) -> dict[str, Any]:
    """Lift a ``world3d`` payload into 3D Gaussian-splat parameters.

    Preference order: the dense depth ``surface`` grid (the coloured cells of
    the MiDaS prior — the same *unproject-depth-to-gaussian-centres*
    construction used by DepthSplat/MonoSplat, minus their learned heads:
    colour comes straight from the frame and covariance from local surface
    geometry), then the legacy sparse point cloud.

    Each splat is an **anisotropic** Gaussian: PCA over its 8 nearest
    neighbours yields two tangential axes spanning the surface (σ from local
    point spread, floored at a fraction of the spacing so neighbours overlap)
    and the surface normal as the short axis (kept thin but non-degenerate),
    oriented as a w-x-y-z quaternion — exactly the INRIA 3DGS layout that
    Blender/superSplat/Spark and the built-in viewer consume.
    """
    surface = payload.get("surface") if isinstance(payload.get("surface"), dict) else {}
    surface_points = surface.get("points") if isinstance(surface.get("points"), list) else []
    surface_colors = surface.get("colors") if isinstance(surface.get("colors"), list) else []
    if surface_points and len(surface_points) == len(surface_colors):
        points = np.asarray(surface_points, dtype=np.float64)
        colors = np.asarray(surface_colors, dtype=np.float64)
        splat_source = "depth_surface"
    else:
        cloud = payload.get("point_cloud") or {}
        points = np.asarray(cloud.get("points") if cloud.get("points") is not None else [], dtype=np.float64)
        colors = np.asarray(cloud.get("colors") if cloud.get("colors") is not None else [], dtype=np.float64)
        splat_source = "point_cloud"
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0 or len(colors) != len(points):
        return {
            "count": 0,
            "source": splat_source,
            "positions": np.zeros((0, 3)),
            "scales": np.zeros((0, 3)),
            "colors_dc": np.zeros((0, 3)),
            "opacity": float(math.log(SPLAT_OPACITY / (1.0 - SPLAT_OPACITY))),
            "rotations": np.zeros((0, 4)),
        }
    # Keep the PLY comfortably under a megabyte and the viewer responsive.
    max_splats = 6000
    if points.shape[0] > max_splats:
        stride = int(math.ceil(points.shape[0] / max_splats))
        points = points[::stride]
        colors = colors[::stride]
    count = points.shape[0]

    # Chunked k-nearest neighbours: distances + indices without an N×N blow-up.
    k = min(8, count - 1)
    nn_distance = np.full(count, np.nan, dtype=np.float64)
    neighbour_idx = np.zeros((count, max(k, 1)), dtype=np.int64)
    if count > 1:
        chunk = 512
        for start in range(0, count, chunk):
            stop = min(count, start + chunk)
            distances = np.linalg.norm(points[start:stop, None, :] - points[None, :, :], axis=2)
            rows = np.arange(stop - start)
            distances[rows, np.arange(start, stop)] = np.inf  # exclude self
            nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
            neighbour_idx[start:stop] = nearest
            gathered = np.take_along_axis(distances, nearest, axis=1)
            nn_distance[start:stop] = np.median(gathered, axis=1)
    nn_distance = np.where(np.isfinite(nn_distance), nn_distance, 1e-3)
    spacing = np.maximum(nn_distance, 1e-4)

    if count >= 12 and k >= 6:
        # Local PCA → anisotropic σ and a surface-hugging orientation.
        neighbours = points[neighbour_idx]  # (N, k, 3)
        centred = neighbours - neighbours.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centred, centred) / max(k, 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # ascending
        # eigenvectors[:, :, i] is the axis for eigenvalues[:, i].
        normal = eigenvectors[:, :, 0]
        tangent_major = eigenvectors[:, :, 2]
        tangent_minor = np.cross(normal, tangent_major)  # right-handed basis
        sigma_major = np.sqrt(np.maximum(eigenvalues[:, 2], 0.0))
        sigma_minor = np.sqrt(np.maximum(eigenvalues[:, 1], 0.0))
        sigma_normal = np.sqrt(np.maximum(eigenvalues[:, 0], 0.0))
        # Floor: overlap neighbours laterally, keep splats thin but visible.
        sigma_major = np.maximum(sigma_major, 0.55 * spacing)
        sigma_minor = np.maximum(sigma_minor, 0.55 * spacing)
        sigma_normal = np.maximum(sigma_normal, 0.18 * spacing)
        scales = np.stack([sigma_major, sigma_minor, sigma_normal], axis=1)
        rotations = _quaternions_from_axes(tangent_major, tangent_minor, normal)
    else:
        scales_xyz = np.maximum(spacing * 0.6, 1e-4)
        scales = np.repeat(scales_xyz[:, None], 3, axis=1)
        rotations = np.zeros((count, 4), dtype=np.float64)
        rotations[:, 0] = 1.0  # identity (w, x, y, z)

    rgb = np.clip(colors[:, :3] / 255.0, 0.0, 1.0)
    colors_dc = (rgb - 0.5) / SH_C0
    return {
        "count": count,
        "source": splat_source,
        "positions": points,
        "scales": scales,
        "colors_dc": colors_dc,
        "opacity": float(math.log(SPLAT_OPACITY / (1.0 - SPLAT_OPACITY))),
        "rotations": rotations,
    }


def gaussian_splats_to_ply(splats: dict[str, Any]) -> bytes:
    """Serialise gaussian splats as a binary INRIA-style 3DGS PLY.

    Scales are stored log-transformed and colours as SH DC coefficients, per
    the original ``gaussian-splatting`` PLY layout that Blender 5.3, superSplat
    and Spark import natively.
    """
    count = int(splats.get("count") or 0)

    def _array(key: str, columns: int) -> np.ndarray:
        value = splats.get(key)
        if value is None:
            value = []
        return np.asarray(value, dtype=np.float32).reshape(count, columns)

    positions = _array("positions", 3)
    scales = _array("scales", 3)
    colors_dc = _array("colors_dc", 3)
    rotations = _array("rotations", 4)
    opacity = np.full((count, 1), float(splats.get("opacity", 0.0)), dtype=np.float32)
    zeros = np.zeros((count, 3), dtype=np.float32)
    log_scales = np.log(np.clip(scales, 1e-8, None))
    data = np.empty((count, len(PLY_PROPERTIES)), dtype="<f4")
    columns = [
        positions[:, 0], positions[:, 1], positions[:, 2],
        zeros[:, 0], zeros[:, 1], zeros[:, 2],
        colors_dc[:, 0], colors_dc[:, 1], colors_dc[:, 2],
        opacity[:, 0],
        log_scales[:, 0], log_scales[:, 1], log_scales[:, 2],
        rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3],
    ]
    for index, column in enumerate(columns):
        data[:, index] = column
    header_lines = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header_lines.extend(f"property float {name}" for name in PLY_PROPERTIES)
    header_lines.append("end_header")
    return ("\n".join(header_lines) + "\n").encode("ascii") + data.tobytes()


__all__ = [
    "WORLD3D_ALGORITHM_VERSION",
    "WORLD3D_SCHEMA_VERSION",
    "gaussian_splats_from_world3d",
    "gaussian_splats_to_ply",
    "reconstruct_video_world3d",
    "world3d_capabilities",
]
