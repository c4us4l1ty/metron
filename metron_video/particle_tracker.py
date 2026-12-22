"""Multi-particle / cell / droplet detection and tracking for video.

This module turns an unconstrained video (microscopy, beads, droplets, cells,
stars, moving objects) into many trajectories without requiring a hand-drawn
box. Detection uses a fast difference-of-Gaussians foreground detector on the
grayscale frame; linking uses Metron's existing Kalman + Hungarian
multi-object tracker (the same design family as trackpy / ByteTrack /
OC-SORT). It is CPU-friendly, deterministic, and records every detection
threshold so downstream science can be audited.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .multi import MultiTrackResult, track_blobs
from .tracking import TrackingError

VALID_POLARITIES = ("auto", "bright", "dark")


@dataclass(frozen=True)
class ParticleDetectionConfig:
    roi: tuple[int, int, int, int] | None = None
    polarity: str = "auto"
    min_area: int = 4
    max_area: int = 0
    threshold_sigma: float = 3.0
    blur_sigma: float = 1.2
    background_sigma: float = 18.0
    max_blobs: int = 80


def _validate_config(config: ParticleDetectionConfig, width: int, height: int) -> None:
    if config.polarity not in VALID_POLARITIES:
        raise TrackingError(f"polarity must be one of {', '.join(VALID_POLARITIES)}")
    if not math.isfinite(config.threshold_sigma) or config.threshold_sigma <= 0.0:
        raise TrackingError("threshold_sigma must be positive and finite")
    if config.min_area < 1:
        raise TrackingError("min_area must be positive")
    max_area = config.max_area if config.max_area > 0 else max(1, int(width * height * 0.02))
    if max_area < config.min_area:
        raise TrackingError("max_area must be at least min_area")
    if config.max_blobs < 1 or config.max_blobs > 1000:
        raise TrackingError("max_blobs must be within [1, 1000]")
    if not (math.isfinite(config.blur_sigma) and config.blur_sigma > 0.0):
        raise TrackingError("blur_sigma must be positive")
    if not (math.isfinite(config.background_sigma) and config.background_sigma > config.blur_sigma):
        raise TrackingError("background_sigma must be greater than blur_sigma")
    if config.roi is not None:
        x, y, w, h = config.roi
        if x < 0 or y < 0 or w < 3 or h < 3 or x + w > width or y + h > height:
            raise TrackingError(f"roi {config.roi} is outside {width}x{height} video")


def _detect_blobs(
    frame: np.ndarray,
    config: ParticleDetectionConfig,
    polarity: str,
) -> list[tuple[float, float, float]]:
    height, width = frame.shape[:2]
    if frame.ndim == 3:
        # Luminance; works for both colour microscopy and grayscale clips.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    gray_f = gray.astype(np.float32)
    small = cv2.GaussianBlur(gray_f, (0, 0), config.blur_sigma)
    background = cv2.GaussianBlur(gray_f, (0, 0), config.background_sigma)
    signal = small - background if polarity == "bright" else background - small
    if config.roi is not None:
        x, y, w, h = config.roi
        region_mask = np.zeros_like(signal, dtype=bool)
        region_mask[y:y + h, x:x + w] = True
    else:
        x, y, w, h = 0, 0, width, height
        region_mask = np.ones_like(signal, dtype=bool)
    values = signal[region_mask]
    if values.size == 0:
        return []
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) * 1.4826
    if mad <= 1e-6:
        mad = float(np.std(values))
    if mad <= 1e-6:
        return []
    threshold = median + config.threshold_sigma * mad
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[region_mask & (signal > threshold)] = 255
    if not mask.any():
        return []
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    max_area = config.max_area if config.max_area > 0 else max(1, int(width * height * 0.02))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    # Intensity-weighted subpixel centroids (mass-like score), close to a
    # trackpy/StarDist-style centroid and much less quantized than binary
    # component centroids.
    flat_labels = labels.ravel()
    weights = np.where(mask > 0, np.maximum(signal - threshold, 0.0), 0.0).astype(np.float64)
    flat_weights = weights.ravel()
    sum_w = np.bincount(flat_labels, weights=flat_weights, minlength=count)
    yy, xx = np.indices((height, width), dtype=np.float64)
    sum_x = np.bincount(flat_labels, weights=(weights * xx).ravel(), minlength=count)
    sum_y = np.bincount(flat_labels, weights=(weights * yy).ravel(), minlength=count)
    candidates: list[tuple[float, float, float]] = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < config.min_area or area > max_area:
            continue
        mass = float(sum_w[index])
        if mass > 0.0:
            cx = float(sum_x[index] / mass)
            cy = float(sum_y[index] / mass)
        else:
            cx, cy = float(centroids[index][0]), float(centroids[index][1])
        candidates.append((cx, cy, max(mass, 1e-9)))
    candidates.sort(key=lambda item: (-item[2], item[1], item[0]))
    return candidates[: config.max_blobs]


def make_particle_detector(
    config: ParticleDetectionConfig,
    *,
    width: int,
    height: int,
):
    """Return a detector closure with stable auto-polarity chosen once."""
    _validate_config(config, width, height)
    chosen: dict[str, str] = {}
    display_scale = 255.0

    def detect(frame: np.ndarray) -> list[tuple[float, float, float]]:
        if "polarity" not in chosen:
            if config.polarity in ("bright", "dark"):
                chosen["polarity"] = config.polarity
            else:
                gray = (
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if frame.ndim == 3 else frame
                ).astype(np.float32)
                if config.roi is not None:
                    x, y, w, h = config.roi
                    gray = gray[y:y + h, x:x + w]
                median = float(np.median(gray))
                bright_tail = float(np.percentile(gray, 99.5)) - median
                dark_tail = median - float(np.percentile(gray, 0.5))
                chosen["polarity"] = "bright" if bright_tail >= dark_tail else "dark"
        detections = _detect_blobs(frame, config, chosen["polarity"])
        # Normalize the raw peak signal to 0..1 for display only.
        if detections:
            peak_max = max(item[2] for item in detections)
            if peak_max > 0:
                detections = [(cx, cy, score / peak_max) for cx, cy, score in detections]
        _ = display_scale
        return detections

    return detect


def track_particles(
    video_path: str | Path,
    *,
    roi: tuple[int, int, int, int] | None = None,
    polarity: str = "auto",
    min_area: int = 4,
    max_area: int = 0,
    threshold_sigma: float = 3.0,
    blur_sigma: float = 1.2,
    background_sigma: float = 18.0,
    max_blobs: int = 80,
    max_distance_px: float | None = None,
    max_missing: int = 4,
    min_points: int = 4,
    on_missing: str = "omit",
) -> MultiTrackResult:
    """Detect and link particles across all frames of a video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if width <= 0 or height <= 0:
        raise TrackingError(f"could not read video dimensions: {video_path}")
    config = ParticleDetectionConfig(
        roi=roi,
        polarity=polarity,
        min_area=min_area,
        max_area=max_area,
        threshold_sigma=threshold_sigma,
        blur_sigma=blur_sigma,
        background_sigma=background_sigma,
        max_blobs=max_blobs,
    )
    detector = make_particle_detector(config, width=width, height=height)
    return track_blobs(
        video_path,
        make_detector=lambda: detector,
        provider="metron_dog_particles",
        metric="dog_peak_signal",
        max_distance_px=max_distance_px,
        max_missing=max_missing,
        max_objects=max_blobs,
        min_points=min_points,
        on_missing=on_missing,
        use_appearance=False,
    )


__all__ = [
    "ParticleDetectionConfig",
    "make_particle_detector",
    "track_particles",
]
