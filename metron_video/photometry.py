"""Aperture photometry from video: background-subtracted light curves.

A user draws an aperture around a star, LED, flame or cuvette. For each frame
we measure the mean luminance inside the aperture and subtract the mean
luminance of a surrounding annulus (sky/background estimate). The result is a
time series suitable for variability, periodicity and transient analysis.

This is classical differential aperture photometry, not calibrated absolute
photometry: camera gain, gamma, exposure and white balance are not known.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .tracking import TrackingError, _valid_bbox


@dataclass(frozen=True)
class PhotometrySample:
    frame_index: int
    timestamp_s: float
    flux: float
    raw_mean: float
    background_mean: float
    aperture_area: int
    background_area: int

@dataclass(frozen=True)
class PhotometryResult:
    source_id: str
    samples: tuple[PhotometrySample, ...]
    width: int
    height: int
    fps: float
    bbox: tuple[int, int, int, int]
    time_basis: str
    frame_count: int
    warnings: tuple[str, ...] = ()


def extract_aperture_photometry(
    video_path: str | Path,
    bbox: tuple[int, int, int, int],
    *,
    ring_margin: int | None = None,
    start_time_s: float = 0.0,
) -> PhotometryResult:
    """Extract a background-subtracted aperture light curve from a video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(start_time_s) or start_time_s < 0.0:
        capture.release()
        raise TrackingError("start_time_s must be a non-negative finite number")
    if start_time_s > 0.0:
        capture.set(cv2.CAP_PROP_POS_MSEC, start_time_s * 1000.0)
    ok, first = capture.read()
    if not ok or first is None:
        capture.release()
        raise TrackingError("video contains no decodable frames")
    if not _valid_bbox(bbox, width, height):
        capture.release()
        raise TrackingError(f"aperture box {bbox} is outside {width}x{height} video")
    x, y, box_width, box_height = bbox
    margin = ring_margin if ring_margin is not None else max(4, int(max(box_width, box_height) * 0.35))
    left = max(0, x - margin)
    top = max(0, y - margin)
    right = min(width, x + box_width + margin)
    bottom = min(height, y + box_height + margin)
    aperture_area = box_width * box_height
    ring_mask = np.ones((bottom - top, right - left), dtype=bool)
    ring_mask[y - top:y - top + box_height, x - left:x - left + box_width] = False
    background_area = int(ring_mask.sum())
    warnings: list[str] = []
    if background_area <= 0:
        warnings.append("no background ring pixels available; background subtraction disabled")

    first_time = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
    decoder_time_valid = math.isfinite(first_time) and first_time >= 0.0
    last_time = first_time if decoder_time_valid else 0.0
    samples: list[PhotometrySample] = []

    def measure(frame: np.ndarray, frame_index: int, timestamp_s: float) -> PhotometrySample:
        if frame.ndim == 3:
            # ITU-R BT.709 luminance in 0..255 units.
            gray = (
                0.0722 * frame[:, :, 0].astype(np.float32)
                + 0.7152 * frame[:, :, 1].astype(np.float32)
                + 0.2126 * frame[:, :, 2].astype(np.float32)
            )
        else:
            gray = frame.astype(np.float32)
        aperture = gray[y:y + box_height, x:x + box_width]
        raw_mean = float(aperture.mean()) if aperture.size else 0.0
        if background_area > 0:
            ring_pixels = gray[top:bottom, left:right][ring_mask]
            background = float(ring_pixels.mean()) if ring_pixels.size else 0.0
        else:
            background = 0.0
        return PhotometrySample(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            flux=raw_mean - background,
            raw_mean=raw_mean,
            background_mean=background,
            aperture_area=aperture_area,
            background_area=background_area,
        )

    samples.append(measure(first, 0, first_time if decoder_time_valid else 0.0))
    frame_index = 1
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        timestamp_s = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0 or timestamp_s <= last_time:
            decoder_time_valid = False
        else:
            last_time = timestamp_s
        samples.append(measure(frame, frame_index, timestamp_s))
        frame_index += 1
    capture.release()
    if len(samples) < 2:
        raise TrackingError("photometry requires at least two decodable frames")
    if not decoder_time_valid:
        if not math.isfinite(fps) or fps <= 0.0:
            raise TrackingError("video provides neither monotonic timestamps nor a usable FPS fallback")
        warnings.append("decoder timestamps were missing or non-monotonic; constant-FPS timestamps used")
        samples = [
            PhotometrySample(
                sample.frame_index, sample.frame_index / fps,
                sample.flux, sample.raw_mean, sample.background_mean,
                sample.aperture_area, sample.background_area,
            )
            for sample in samples
        ]
    timestamps = [sample.timestamp_s for sample in samples]
    if any(second <= first for first, second in zip(timestamps, timestamps[1:])):
        raise TrackingError("photometry timestamps are not strictly increasing")
    frame_count = max(frame_index, 1)
    if reported_frames > frame_count + 1:
        warnings.append(
            f"decoded {frame_count} of {reported_frames} container-reported frames; "
            "the video may be truncated or the container frame count inaccurate"
        )
    return PhotometryResult(
        source_id=Path(video_path).name,
        samples=tuple(samples),
        width=width,
        height=height,
        fps=fps,
        bbox=bbox,
        time_basis="decoder_presentation_timestamp" if decoder_time_valid else "frame_index_over_reported_fps",
        frame_count=frame_count,
        warnings=tuple(warnings),
    )


__all__ = ["PhotometryResult", "PhotometrySample", "extract_aperture_photometry"]
