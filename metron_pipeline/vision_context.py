"""Observation context and AI-assisted *estimates* for Video Lab.

This module answers a different question from the measurement pipeline:
"what kind of observation is this, and what do we tentatively think is in
it?"  It never produces authoritative scientific values.  Local OpenCV
heuristics always run; an optional OpenAI-compatible vision endpoint can
supplement them when explicitly configured through environment variables::

    METRON_VISION_API_URL   e.g. https://openrouter.ai/api/v1/chat/completions
    METRON_VISION_API_KEY   bearer token (optional for local servers)
    METRON_VISION_MODEL     primary model identifier
    METRON_VISION_FALLBACK_MODELS comma-separated fallback model chain
    METRON_VISION_DECISIONS_URL optional override for OpenRouter decisions
    METRON_VISION_TIMEOUT_S per-attempt timeout in seconds (default 20)
    METRON_VISION_TOTAL_TIMEOUT_S total fallback budget seconds (default 25)
    METRON_VISION_JSON_MODE default "1"; set "0" to omit response_format
    METRON_VISION_REASONING_EFFORT optional "low"/"minimal"/"none"/"off"
    METRON_VISION_MAX_TOKENS output token budget (default 800)

OpenRouter free models work through two OpenAI-compatible contracts: chat
vision models (e.g. ``google/gemma-4-26b-a4b-it:free``,
``nvidia/nemotron-3.5-super-vl:free``) use ``/chat/completions`` while
decision models (e.g. ``perplexity/pplx-decider-flash-v1.3:free``) use the
typed ``/decisions`` endpoint.  Both are tried along a fallback chain; if one
provider is rate-limited or unavailable the next model is attempted within a
shared wall-clock budget.  Local temporal heuristics always run first.

Every returned estimate is explicitly labelled as an estimate with a
confidence band, basis, assumptions, and limitations.  Estimates are
suggestions for the researcher to inspect or apply manually; they are
never silently substituted for calibrated measurements.
"""

from __future__ import annotations

import base64
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from metron_graphs import (
    ALLOWED_GRAPH_PROFILE_IDS,
    ALLOWED_GRAPH_RECIPE_IDS,
    local_graph_selection,
    recipes_for_profile,
    validate_graph_profile,
    validate_graph_recipes,
)
from metron_pipeline.target_selection import select_track_target

CONTEXT_SCHEMA_VERSION = 1
_MODE_IDS = ("motion", "growth", "color", "particles", "photometry")
# Ordered vision routing (every entry confirmed to accept IMAGE input on
# OpenRouter as of 2026-12): fast Nemotron first (measured 0.7-0.9 s on the
# free endpoint), then Gemma 4 multimodal, then a cheap PAID Nemotron VL last
# so exhausted free quotas or rate limits can never break target selection.
# OpenRouter's `models` array failovers the list server-side; clients may
# also walk it. Override with METRON_VISION_MODEL / METRON_VISION_FALLBACK_MODELS.
_DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-super-vl:free"
_DEFAULT_OPENROUTER_FALLBACK_MODELS = (
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl",
)
_MODE_DEFAULT_CONTENT_TYPE = {
    "motion": "motion_recording",
    "growth": "plant_growth_timelapse",
    "color": "colour_change_observation",
    "particles": "particle_or_microscopy_field",
    "photometry": "point_source_or_emission",
}
_CONTENT_TYPE_DOMAINS = {
    "pendulum_or_oscillator_motion": "mechanics",
    "motion_recording": "mechanics",
    "multi_scene_motion_footage": "mechanics",
    "plant_growth_timelapse": "biology",
    "plant_observation": "biology",
    "colour_change_observation": "chemistry",
    "particle_or_microscopy_field": "physics",
    "point_source_or_emission": "astronomy",
}
_CATEGORY_ALIASES = {
    "object": "object_type",
    "object_type": "object_type",
    "plant": "plant_type",
    "plant_type": "plant_type",
    "species": "plant_type",
    "material": "material",
    "surface": "surface",
    "mass": "mass_kg",
    "mass_kg": "mass_kg",
    "data_type": "data_type",
    "content": "data_type",
}


class _VisionAPIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _confidence_label(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.45:
        return "medium"
    return "low"


def _estimate(
    category: str,
    label: str,
    *,
    confidence: float,
    basis: str,
    value: Any = None,
    unit: str | None = None,
    range_value: list[float] | None = None,
    assumptions: list[str] | None = None,
    limitations: list[str] | None = None,
    method: str = "local_heuristics",
) -> dict[str, Any]:
    confidence = max(0.0, min(1.0, float(confidence)))
    return {
        "id": f"{category}-{label}".lower().replace(" ", "-")[:64],
        "category": category,
        "label": label,
        "value": value,
        "unit": unit,
        "range": range_value,
        "confidence": round(confidence, 3),
        "confidence_label": _confidence_label(confidence),
        "status": "estimate_not_measurement",
        "identifiable": False,
        "basis": basis,
        "assumptions": list(assumptions or []),
        "limitations": list(limitations or [
            "heuristic visual estimate; not a calibrated or validated scientific measurement",
        ]),
        "method": method,
    }


def _read_frame(capture: cv2.VideoCapture, time_s: float) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(time_s)) * 1000.0)
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    return frame


def _resize(frame: np.ndarray, max_dim: int = 256) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(width, height)))
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (max(3, int(round(width * scale))), max(3, int(round(height * scale)))), interpolation=cv2.INTER_AREA)


def _frame_features(frame: np.ndarray) -> dict[str, Any]:
    small = _resize(frame, 256)
    height, width = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    hue = hsv[..., 0]
    total = float(height * width)
    green = (hue >= 35) & (hue <= 95) & (saturation > 35) & (value > 30)
    brown = (hue >= 3) & (hue <= 30) & (saturation > 30) & (value > 20) & (value < 215)
    dark = value < 35
    bright = value > 215
    edges = cv2.Canny(gray, 60, 160)
    # Compact saturated blobs (ball-like objects, coloured markers).
    sat_mask = ((saturation > 85) & (value > 55)).astype(np.uint8) * 255
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    comp_count, _, stats, _ = cv2.connectedComponentsWithStats(sat_mask)
    largest_blob = None
    for index in range(1, comp_count):
        area = float(stats[index, cv2.CC_STAT_AREA])
        fraction = area / total
        if 0.0004 <= fraction <= 0.2:
            if largest_blob is None or area > largest_blob["area_px"]:
                bx, by, bw, bh = [int(stats[index, key]) for key in (
                    cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
                )]
                largest_blob = {
                    "area_px": area,
                    "area_fraction": fraction,
                    "bbox_norm": [bx / width, by / height, bw / width, bh / height],
                    "aspect": bw / max(bh, 1),
                }
    # Small high-frequency blob count (particles / point sources).
    blurred = cv2.GaussianBlur(gray, (0, 0), 3.0)
    residual = cv2.absdiff(gray, blurred)
    blob_mask = (residual > 22).astype(np.uint8) * 255
    blob_mask = cv2.morphologyEx(blob_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    blob_count, _, blob_stats, _ = cv2.connectedComponentsWithStats(blob_mask)
    small_blobs = sum(
        1 for index in range(1, blob_count)
        if 1 <= blob_stats[index, cv2.CC_STAT_AREA] <= max(8, int(total * 0.002))
    )
    center = lab[int(height * 0.3):max(int(height * 0.7), int(height * 0.3) + 1), int(width * 0.3):max(int(width * 0.7), int(width * 0.3) + 1)]
    return {
        "mean_brightness": float(gray.mean()),
        "brightness_std": float(gray.std()),
        "mean_saturation": float(saturation.mean()),
        "dark_fraction": float(dark.mean()),
        "bright_fraction": float(bright.mean()),
        "green_fraction": float(green.mean()),
        "brown_fraction": float(brown.mean()),
        "edge_density": float(edges.mean() / 255.0),
        "small_blob_count": int(small_blobs),
        "largest_saturated_blob": largest_blob,
        "center_lab": [float(value) for value in center.reshape(-1, 3).mean(axis=0)],
        "thumb": cv2.cvtColor(cv2.resize(small, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32),
    }


def _estimate_object_from_selection(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    height, width = frame.shape[:2]
    x, y, w, h = bbox
    x0 = max(0, min(width - 3, int(x)))
    y0 = max(0, min(height - 3, int(y)))
    x1 = min(width, x0 + max(3, int(w)))
    y1 = min(height, y0 + max(3, int(h)))
    margin_x = max(4, int((x1 - x0) * 0.35))
    margin_y = max(4, int((y1 - y0) * 0.35))
    rx0 = max(0, x0 - margin_x)
    ry0 = max(0, y0 - margin_y)
    rx1 = min(width, x1 + margin_x)
    ry1 = min(height, y1 + margin_y)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    object_pixels = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    if object_pixels.size == 0:
        return {}
    median_hsv = np.median(object_pixels, axis=0)
    hue, sat, val = [float(v) for v in median_hsv]
    sat_fraction = float(((object_pixels[:, 1] > 60) & (object_pixels[:, 2] > 45)).mean())
    green_fraction = float((((object_pixels[:, 0] >= 35) & (object_pixels[:, 0] <= 95) & (object_pixels[:, 1] > 35))).mean())
    aspect = (x1 - x0) / max(1.0, float(y1 - y0))
    area_fraction = ((x1 - x0) * (y1 - y0)) / float(width * height)
    # Compare selected patch with surrounding ring to gauge foreground contrast.
    ring_hsv = hsv[ry0:ry1, rx0:rx1].reshape(-1, 3).astype(np.float32)
    bg = np.median(ring_hsv, axis=0)
    color_distance = float(np.linalg.norm(median_hsv - bg))
    out: dict[str, Any] = {
        "median_hsv": [round(float(v), 2) for v in median_hsv],
        "sat_fraction": round(sat_fraction, 3),
        "green_fraction": round(green_fraction, 3),
        "aspect": round(float(aspect), 3),
        "bbox_area_fraction": round(float(area_fraction), 5),
        "contrast_from_surround": round(color_distance, 2),
    }
    return out


def _temporal_motion_analysis(samples: list[tuple[float, np.ndarray]]) -> dict[str, Any]:
    """Detect macroscopic moving objects and oscillatory trajectories.

    Per-frame blob counts confuse a pendulum or bouncing ball on a textured
    background with a particle/microscopy field.  Temporal foreground
    segmentation (against the sampled median background) isolates what is
    actually moving and measures whether the motion is a compact object,
    many small particles, or a periodic back-and-forth trajectory.
    """
    frames: list[np.ndarray] = []
    for _, frame in samples:
        small = _resize(frame, 256)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frames.append(gray)
    if len(frames) < 3:
        return {"available": False, "reason": "fewer than three temporal samples"}
    height, width = frames[0].shape[:2]
    for index, gray in enumerate(frames):
        if gray.shape != (height, width):
            frames[index] = cv2.resize(gray, (width, height))
    stack = np.stack(frames, axis=0)
    background = np.median(stack, axis=0)
    total = float(height * width)
    dominant_areas: list[float] = []
    dominant_aspects: list[float] = []
    dominant_fills: list[float] = []
    centroids: list[tuple[float, float] | None] = []
    component_counts: list[int] = []
    frame_dominant: list[dict[str, Any] | None] = []
    prev_centroid: tuple[float, float] | None = None
    for gray in frames:
        diff = np.abs(gray - background)
        threshold = max(18.0, float(np.percentile(diff, 90)) * 0.55)
        mask = (diff > threshold).astype(np.uint8) * 255
        # No MORPH_OPEN: erosion erases small/low-contrast bobs (a real
        # pendulum bob can be ~6 px at analysis scale). The minimum-area
        # and fraction-window filters below reject speckle instead.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, _, stats, centroid = cv2.connectedComponentsWithStats(mask)
        candidates: list[dict[str, Any]] = []
        small_moving = 0
        for label in range(1, count):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area < max(6.0, total * 0.00012):
                continue
            small_moving += 1
            fraction = area / total
            if 0.0002 <= fraction <= 0.35:
                bx = int(stats[label, cv2.CC_STAT_LEFT])
                by = int(stats[label, cv2.CC_STAT_TOP])
                bw = int(stats[label, cv2.CC_STAT_WIDTH])
                bh = int(stats[label, cv2.CC_STAT_HEIGHT])
                candidates.append({
                    "area": area,
                    "fraction": fraction,
                    "aspect": bw / max(1.0, float(bh)),
                    "fill": area / max(1.0, float(bw * bh)),
                    "bbox_norm": [bx / width, by / height, bw / width, bh / height],
                    "centroid": (float(centroid[label][0]) / width, float(centroid[label][1]) / height),
                })
        # Persistent-identity selection: prefer the largest component near
        # the previous frame's dominant centroid. Picking the largest blob
        # independently per frame flips between different objects (a hand
        # and a bob; two bobs in a split screen) and shreds the trajectory.
        best = None
        if candidates:
            if prev_centroid is not None:
                near = [
                    item for item in candidates
                    if math.hypot(item["centroid"][0] - prev_centroid[0], item["centroid"][1] - prev_centroid[1]) <= 0.40
                ]
                pool = near if near else candidates
            else:
                pool = candidates
            best = max(pool, key=lambda item: item["area"])
            prev_centroid = best["centroid"]
        component_counts.append(small_moving)
        if best is None:
            centroids.append(None)
            frame_dominant.append(None)
            continue
        frame_dominant.append({
            "bbox_norm": list(best["bbox_norm"]),
            "area": float(best["area"]),
            "fraction": float(best["fraction"]),
            "time_s": float(samples[len(centroids)][0]) if len(centroids) < len(samples) else 0.0,
        })
        dominant_areas.append(best["fraction"])
        dominant_aspects.append(best["aspect"])
        dominant_fills.append(best["fill"])
        centroids.append(best["centroid"])
    dominant_frames = len(dominant_areas)
    median_area = float(np.median(dominant_areas)) if dominant_areas else 0.0
    median_aspect = float(np.median(dominant_aspects)) if dominant_aspects else 1.0
    median_fill = float(np.median(dominant_fills)) if dominant_fills else 0.0
    _pre_xs = [point[0] for point in centroids if point is not None]
    _pre_path = (
        float(np.sum(np.abs(np.diff(np.asarray(_pre_xs, dtype=np.float64)))))
        if len(_pre_xs) >= 2 else 0.0
    )
    compact_object = (
        dominant_frames >= max(2, int(0.35 * len(frames)))
        and 0.0002 <= median_area <= 0.32
        and median_fill >= 0.22
        and 0.18 <= median_aspect <= 5.5
    ) or (
        # Slim travelling objects: a pendulum bob merged with its string
        # (or a swung tool) has low blob fill, but its centroid genuinely
        # travels — unlike a growing plant's near-stationary rim diff.
        dominant_frames >= max(2, int(0.35 * len(frames)))
        and 0.0002 <= median_area <= 0.32
        and median_fill >= 0.05
        and 0.15 <= median_aspect <= 6.5
        and _pre_path >= 0.30
    )
    xs = [point[0] for point in centroids if point is not None]
    ys = [point[1] for point in centroids if point is not None]
    def _axis_oscillation(values: list[float]) -> tuple[int, float]:
        if len(values) < 4:
            return 0, 0.0
        smooth = np.convolve(np.asarray(values, dtype=np.float64), np.ones(3) / 3.0, mode="valid")
        diffs = np.diff(smooth)
        nonzero = diffs[np.abs(diffs) >= 0.004]
        if nonzero.size < 2:
            return 0, 0.0
        signs = np.sign(nonzero)
        reversals = int(np.sum(signs[1:] != signs[:-1]))
        return reversals, float(float(np.max(smooth) - np.min(smooth)))
    x_reversals, x_range = _axis_oscillation(xs)
    y_reversals, y_range = _axis_oscillation(ys)
    # A pendulum/oscillator swings back and forth: the horizontal centroid
    # reverses direction repeatedly. A bouncing/projectile object instead
    # travels monotonically in x while y reverses abruptly at each impact
    # (a cusp at the floor baseline). Counting y reversals alone mislabels
    # every bouncing ball as a pendulum, so periodicity requires repeated
    # horizontal reversals; y-only reversals with forward travel are bounce-like.
    net_x_displacement = abs(xs[-1] - xs[0]) if len(xs) >= 2 else 0.0
    x_path_length = float(np.sum(np.abs(np.diff(np.asarray(xs, dtype=np.float64))))) if len(xs) >= 2 else 0.0
    monotonic_forward = x_path_length > 0.0 and net_x_displacement >= 0.65 * x_path_length and x_range >= 0.08
    bounce_like = bool(compact_object and y_reversals >= 2 and monotonic_forward)
    rolling_like = bool(
        compact_object
        and y_range <= 0.02
        and x_range >= 0.08
        and x_path_length > 0.0
        and net_x_displacement >= 0.5 * x_path_length
    )
    projectile_like = bool(
        compact_object
        and not bounce_like
        and not rolling_like
        and y_reversals <= 1
        and y_range >= 0.06
        and x_range >= 0.08
        and x_path_length > 0.0
        and net_x_displacement >= 0.6 * x_path_length
    )
    # Oscillation *regularity*: a pendulum's direction reversals are
    # evenly spaced in time (isochronous swing) and its bob rises at the
    # extremes of the arc, so |x - x_mid| and y are negatively coupled
    # (image y is smallest — bob highest — at the extremes). A dog/cat
    # crossing the frame reverses irregularly with no such arc coupling.
    reversal_interval_cv = 0.0
    if len(xs) >= 4:
        _smooth = np.convolve(np.asarray(xs, dtype=np.float64), np.ones(3) / 3.0, mode="valid")
        _diffs = np.diff(_smooth)
        _signs = np.sign(_diffs[np.abs(_diffs) >= 0.004])
        _rev_idx = [int(i) for i in range(1, len(_signs)) if _signs[i] != _signs[i - 1]]
        if len(_rev_idx) >= 2:
            _intervals = np.diff(np.asarray(_rev_idx, dtype=np.float64))
            if float(np.mean(_intervals)) > 0.0:
                reversal_interval_cv = float(np.std(_intervals) / np.mean(_intervals))
    arc_coupling = 0.0
    if len(xs) >= 5 and len(ys) == len(xs):
        _ax = np.abs(np.asarray(xs, dtype=np.float64) - float(np.median(xs)))
        _ay = np.asarray(ys, dtype=np.float64)
        if float(np.std(_ax)) > 1e-9 and float(np.std(_ay)) > 1e-9:
            arc_coupling = float(np.corrcoef(_ax, _ay)[0, 1])
    # A pendulum bob's vertical excursion is a small fraction of its
    # horizontal swing (y_range/x_range ~ tan(theta/2)/2 <= 0.3), while a
    # walking animal's centroid wanders vertically nearly as much as
    # horizontally. Regularity alone (a bear ambles rhythmically) is not
    # enough — the excursion *shape* must be arc-like too.
    _regular = (
        reversal_interval_cv <= 0.50
        and x_reversals >= 3
        and x_range > 0.0
        and y_range <= 0.50 * x_range
    )
    _arc_shaped = x_range > 0.0 and y_range <= 0.40 * x_range and (
        arc_coupling <= -0.30 or (y_range <= 0.25 * x_range and arc_coupling <= -0.15)
    )
    periodic_strength = 0.0
    if x_reversals >= 2 and x_range >= 0.035:
        _reg_score = 1.0 if reversal_interval_cv <= 0.3 else max(0.0, 1.0 - (reversal_interval_cv - 0.3) / 0.45)
        _arc_score = max(0.0, min(1.0, -arc_coupling / 0.6)) if _arc_shaped else 0.0
        periodic_strength = float(min(1.0, x_reversals / 5.0) * max(_reg_score, _arc_score))
    periodic = bool(
        compact_object
        and x_reversals >= 2
        and x_range >= 0.035
        and not bounce_like
        # A true oscillator returns toward its start; a subject merely
        # crossing back and forth across the whole frame (a running dog)
        # accumulates large net displacement and is not a pendulum.
        and x_path_length > 0.0
        and net_x_displacement <= 0.45 * x_path_length
        # ...and its reversals are temporally regular or arc-shaped;
        # irregular back-and-forth locomotion is not oscillation.
        and (_regular or _arc_shaped)
    )
    median_components = float(np.median(component_counts)) if component_counts else 0.0
    particle_field = (
        not compact_object
        and median_components >= 8
        and median_area < 0.0002
    )
    area_growth_ratio = 1.0
    if len(dominant_areas) >= 6:
        third = max(1, len(dominant_areas) // 3)
        first_med = float(np.median(dominant_areas[:third]))
        last_med = float(np.median(dominant_areas[-third:]))
        if first_med > 0.0:
            area_growth_ratio = last_med / first_med
    dominant_bbox = None
    dominant_time = None
    if compact_object and dominant_areas:
        representative_area = float(np.median(dominant_areas))
        candidates = [
            item for item in frame_dominant
            if item is not None and float(item["fraction"]) >= 0.4 * representative_area
        ]
        if candidates:
            # Prefer the earliest clearly-visible frame: the suggested bbox is
            # only valid at its suggested start time, so an early clear frame
            # minimises the mismatch if a user applies the box from t=0.
            clear = [item for item in candidates if float(item["fraction"]) >= 0.7 * representative_area]
            chosen = clear[0] if clear else min(candidates, key=lambda item: abs(float(item["fraction"]) - representative_area))
            dominant_bbox = chosen["bbox_norm"]
            dominant_time = chosen["time_s"]
    return {
        "available": True,
        "sample_count": len(frames),
        "dominant_frames": dominant_frames,
        "dominant_fraction": round(dominant_frames / len(frames), 3),
        "median_object_area_fraction": round(median_area, 5),
        "median_aspect": round(median_aspect, 3),
        "median_fill": round(median_fill, 3),
        "median_moving_component_count": round(median_components, 2),
        "compact_moving_object": bool(compact_object),
        "periodic_motion": bool(periodic),
        "bounce_like_motion": bool(bounce_like),
        "projectile_like_motion": bool(projectile_like),
        "rolling_like_motion": bool(rolling_like),
        "net_x_displacement": round(float(net_x_displacement), 4),
        "x_path_length": round(float(x_path_length), 4),
        "periodic_x_reversals": x_reversals,
        "periodic_y_reversals": y_reversals,
        "periodic_x_range": round(x_range, 3),
        "x_reversal_interval_cv": round(float(reversal_interval_cv), 3),
        "arc_coupling": round(float(arc_coupling), 3),
        "periodic_strength": round(float(periodic_strength), 3),
        "periodic_y_range": round(y_range, 3),
        "particle_field": bool(particle_field),
        "area_growth_ratio": round(float(area_growth_ratio), 3),
        "dominant_bbox_norm": dominant_bbox,
        "dominant_time_s": round(float(dominant_time), 3) if dominant_time is not None else None,
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from a model response.

    Vision models sometimes wrap JSON in Markdown fences or surround it with
    reasoning/prose.  Scanning for a balanced top-level object is more robust
    than stripping only a leading fence.
    """
    cleaned = str(text or "").strip()
    for start, character in enumerate(cleaned):
        if character != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return parsed
                    break
    raise _VisionAPIError("vision API did not return valid JSON")


def _local_context(
    path: Path,
    samples: list[tuple[float, np.ndarray]],
    features: list[dict[str, Any]],
    *,
    bbox: tuple[int, int, int, int] | None,
    start_time_s: float,
    source_meta: dict[str, Any],
    motion_samples: list[tuple[float, np.ndarray]] | None = None,
) -> dict[str, Any]:
    duration = float(source_meta.get("duration_s") or 0.0)
    green_max = max((item["green_fraction"] for item in features), default=0.0)
    # Pure-expansion growth (a leaf/disc swelling in place) is invisible to
    # median-background differencing, so also track the green-area trend
    # across sampled frames directly.
    green_growth_ratio = 1.0
    if len(features) >= 4:
        _g_first = float(np.mean([item["green_fraction"] for item in features[:2]]))
        _g_last = float(np.mean([item["green_fraction"] for item in features[-2:]]))
        if _g_first > 0.0002:
            green_growth_ratio = _g_last / _g_first
    brown_max = max((item["brown_fraction"] for item in features), default=0.0)
    dark_mean = float(np.mean([item["dark_fraction"] for item in features])) if features else 0.0
    bright_mean = float(np.mean([item["bright_fraction"] for item in features])) if features else 0.0
    blob_max = max((item["small_blob_count"] for item in features), default=0)
    blob_median = float(np.median([item["small_blob_count"] for item in features])) if features else 0.0
    center_labs = np.asarray([item["center_lab"] for item in features], dtype=np.float64)
    center_color_shift = 0.0
    if len(center_labs) >= 2:
        center_color_shift = float(np.max(np.linalg.norm(center_labs - center_labs[0], axis=1)))
    frame_diffs: list[float] = []
    motion_fractions: list[float] = []
    for (_, prev_frame), (_, frame) in zip(samples, samples[1:]):
        a = cv2.cvtColor(_resize(prev_frame, 160), cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(_resize(frame, 160), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if a.shape != b.shape:
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
        diff = np.abs(a - b)
        frame_diffs.append(float(diff.mean()))
        motion_fractions.append(float((diff > 25.0).mean()))
    max_frame_diff = max(frame_diffs, default=0.0)
    moving_fraction = max(motion_fractions, default=0.0)
    largest_blobs = [item["largest_saturated_blob"] for item in features if item.get("largest_saturated_blob")]
    blob_area_max = max((blob["area_fraction"] for blob in largest_blobs), default=0.0)

    temporal = _temporal_motion_analysis(motion_samples or samples)
    compact_moving_object = bool(temporal.get("compact_moving_object"))
    periodic_motion = bool(temporal.get("periodic_motion"))
    particle_field = bool(temporal.get("particle_field"))
    # Colour fractions alone cannot distinguish a timelapse plant from grass,
    # wood or clothing in ordinary footage: growth requires the dominant
    # foreground area to actually increase while its centroid stays put.
    # Motion evidence therefore outranks static colour unless that growth
    # signature (or the absence of any compact mover) is present.
    area_growth_ratio = float(temporal.get("area_growth_ratio") or 1.0)
    centroid_range = float(temporal.get("periodic_x_range") or 0.0) + float(temporal.get("periodic_y_range") or 0.0)
    growing_compact = bool(
        compact_moving_object
        and area_growth_ratio >= 1.6
        and centroid_range <= 0.12
        and not periodic_motion
        and not temporal.get("bounce_like_motion")
    )

    # Heuristic classification.  Each branch records its evidence so the UI
    # and report can explain why a suggestion was made.
    rationales: list[str] = []
    selected_mode = "motion"
    domain = "mechanics"
    content_type = "generic_video"
    confidence = 0.35
    suggested_operation: str | None = None
    candidates: list[dict[str, Any]] = []

    dark_bright_blobs = dark_mean > 0.45 and bright_mean < 0.25 and blob_median >= 1 and blob_median <= 12
    many_blobs = blob_max >= 10 and blob_median >= 6 and dark_mean < 0.75
    plant_like = green_max >= 0.015 and (brown_max >= 0.03 or green_max >= 0.06)
    motion_like = moving_fraction >= 0.004 and blob_area_max >= 0.0005

    strong_motion = bool(
        compact_moving_object
        and (
            periodic_motion
            or temporal.get("bounce_like_motion")
            or temporal.get("rolling_like_motion")
            or temporal.get("projectile_like_motion")
        )
    )
    travelling_compact = bool(
        compact_moving_object and float(temporal.get("x_path_length") or 0.0) >= 0.30
    )
    if (growing_compact or (plant_like and (area_growth_ratio >= 1.5 or green_growth_ratio >= 1.5 or not compact_moving_object) and not travelling_compact)) and not strong_motion:
        selected_mode = "growth"
        domain = "biology"
        if plant_like:
            content_type = "plant_growth_timelapse" if max_frame_diff > 3.0 else "plant_observation"
            confidence = 0.68 if (green_max >= 0.04 and brown_max >= 0.05) else 0.52
            candidates.append({"mode": "growth", "domain": "biology", "content_type": content_type, "confidence": confidence, "basis": "green/brown tissue and substrate colour fractions"})
            rationales.append(f"green-dominant regions detected (max green fraction {green_max:.3f})")
        else:
            content_type = "expanding_object_growth"
            confidence = 0.62
            candidates.append({"mode": "growth", "domain": "biology", "content_type": content_type, "confidence": confidence, "basis": "dominant foreground area grows over time at a near-constant centroid"})
            rationales.append(f"dominant foreground area grows by a factor of {area_growth_ratio:.2f} over the clip while its centroid stays near one place")
        if brown_max >= 0.03:
            rationales.append(f"soil/earth-toned substrate detected (max brown fraction {brown_max:.3f})")
    elif compact_moving_object:
        selected_mode = "motion"
        domain = "mechanics"
        if periodic_motion:
            content_type = "pendulum_or_oscillator_motion"
            suggested_operation = "oscillation"
            confidence = 0.60 + 0.25 * float(temporal.get("periodic_strength") or 0.0)
            rationales.append(
                "a single compact foreground object dominates the temporal difference signal and its centroid reverses direction periodically"
            )
            candidates.append({"mode": "motion", "domain": "mechanics", "content_type": content_type, "confidence": confidence, "basis": "compact moving object with periodic trajectory reversals"})
        elif temporal.get("bounce_like_motion"):
            content_type = "bouncing_or_projectile_motion"
            confidence = 0.74
            rationales.append(
                "a single compact object travels forward monotonically while its vertical centroid reverses at repeated baseline impacts (bounce cusps), which fits free-flight/bounce mechanics rather than pendulum oscillation"
            )
            candidates.append({"mode": "motion", "domain": "mechanics", "content_type": content_type, "confidence": confidence, "basis": "forward-travelling compact object with repeated vertical reversals"})
        elif temporal.get("rolling_like_motion"):
            content_type = "rolling_motion"
            confidence = 0.72
            rationales.append(
                "a single compact object travels horizontally at near-constant height (no vertical reversals), consistent with rolling/sliding rather than free flight"
            )
            candidates.append({"mode": "motion", "domain": "mechanics", "content_type": content_type, "confidence": confidence, "basis": "constant-height forward travel of a compact object"})
        elif temporal.get("projectile_like_motion"):
            content_type = "projectile_motion"
            confidence = 0.72
            rationales.append(
                "a single compact object travels forward along a single vertical arc without repeated reversals, consistent with projectile free flight"
            )
            candidates.append({"mode": "motion", "domain": "mechanics", "content_type": content_type, "confidence": confidence, "basis": "forward-travelling compact object on one vertical arc"})
        else:
            content_type = "motion_recording"
            confidence = 0.7
            rationales.append(
                "a single compact foreground object dominates the temporal difference signal (only one macroscopic mover, not a particle field)"
            )
            candidates.append({"mode": "motion", "domain": "mechanics", "content_type": content_type, "confidence": confidence, "basis": "single compact moving object across sampled frames"})
        if many_blobs:
            candidates.append({"mode": "particles", "domain": "physics", "content_type": "particle_or_microscopy_field", "confidence": 0.2, "basis": "static texture has many small blobs, but they do not move as independent particles"})
    elif center_color_shift >= 12.0 and not motion_like:
        selected_mode = "color"
        domain = "chemistry"
        content_type = "colour_change_observation"
        confidence = 0.5
        candidates.append({"mode": "color", "domain": "chemistry", "content_type": content_type, "confidence": confidence, "basis": "central Lab colour shift without dominant object motion"})
        rationales.append(f"central region colour shifts by Lab ΔE≈{center_color_shift:.1f} across samples")
    elif particle_field:
        selected_mode = "particles"
        domain = "physics"
        content_type = "particle_or_microscopy_field"
        confidence = 0.58
        candidates.append({"mode": "particles", "domain": "physics", "content_type": content_type, "confidence": confidence, "basis": "many independent small moving components and no single dominant macroscopic mover"})
        rationales.append(f"many independent small moving components (median {temporal.get('median_moving_component_count', 0):.0f}) with no dominant compact object")
    elif dark_bright_blobs:
        selected_mode = "photometry"
        domain = "astronomy"
        content_type = "point_source_or_emission"
        confidence = 0.48
        candidates.append({"mode": "photometry", "domain": "astronomy", "content_type": content_type, "confidence": confidence, "basis": "dark background with compact bright sources and no dominant moving object"})
        rationales.append("dark background with a small number of bright compact features")
    elif motion_like or largest_blobs:
        selected_mode = "motion"
        domain = "mechanics"
        content_type = "motion_recording"
        confidence = 0.58 if motion_like else 0.42
        candidates.append({"mode": "motion", "domain": "mechanics", "content_type": content_type, "confidence": confidence, "basis": "compact coloured/bright object with frame-to-frame displacement"})
        rationales.append("compact coloured/bright object with frame-to-frame displacement")
    elif many_blobs and not compact_moving_object:
        selected_mode = "particles"
        domain = "physics"
        content_type = "particle_or_microscopy_field"
        confidence = 0.3
        candidates.append({"mode": "particles", "domain": "physics", "content_type": content_type, "confidence": confidence, "basis": "many small static/high-contrast blobs; temporal motion evidence is weak"})
        rationales.append(f"many small high-contrast blobs detected (median {blob_median:.0f} per sample); temporal mover not detected")
    if max_frame_diff > 12.0 and not compact_moving_object:
        rationales.append(f"large sampled frame differences (max mean abs diff {max_frame_diff:.1f}); footage may contain multiple clips, camera motion or time-lapse phases")
        if selected_mode == "motion":
            content_type = "multi_scene_motion_footage"

    # Suggested selection frame/box for common cases when the user has not
    # drawn a selection yet: use the frame with the largest saturated blob.
    suggested_start_time_s = 0.0
    suggested_bbox: list[int] | None = None
    best_index = None
    best_area = 0.0
    for idx, item in enumerate(features):
        blob = item.get("largest_saturated_blob")
        if blob and blob["area_fraction"] > best_area:
            best_area = blob["area_fraction"]
            best_index = idx
    if selected_mode == "motion" and best_index is not None and best_area >= 0.0008:
        suggested_start_time_s = float(samples[best_index][0])
        blob = features[best_index]["largest_saturated_blob"]
        frame = samples[best_index][1]
        height, width = frame.shape[:2]
        bx, by, bw, bh = blob["bbox_norm"]
        pad = 0.15
        sx = max(0, int((bx - bw * pad) * width))
        sy = max(0, int((by - bh * pad) * height))
        sw = max(3, min(width - sx, int(bw * (1 + 2 * pad) * width)))
        sh = max(3, min(height - sy, int(bh * (1 + 2 * pad) * height)))
        suggested_bbox = [sx, sy, sw, sh]

    if selected_mode == "motion" and compact_moving_object and temporal.get("dominant_bbox_norm"):
        width = int(source_meta.get("width") or 0)
        height = int(source_meta.get("height") or 0)
        if width > 0 and height > 0:
            bx, by, bw, bh = [float(value) for value in temporal["dominant_bbox_norm"]]
            pad = 0.2
            sx = max(0, int((bx - bw * pad) * width))
            sy = max(0, int((by - bh * pad) * height))
            sw = max(3, min(width - sx, int(bw * (1 + 2 * pad) * width)))
            sh = max(3, min(height - sy, int(bh * (1 + 2 * pad) * height)))
            if sw >= 3 and sh >= 3 and bw * bh <= 0.30:
                suggested_bbox = [sx, sy, sw, sh]
                if temporal.get("dominant_time_s") is not None:
                    suggested_start_time_s = float(temporal["dominant_time_s"])

    if selected_mode == "growth":
        # Suggest a frame where green plant tissue is actually visible (timelapses
        # often start underground on a seed or on a title card) and a box around it.
        for sample_time, sample_frame in samples:
            height, width = sample_frame.shape[:2]
            hsv = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2HSV)
            green_mask = (((hsv[..., 0] >= 35) & (hsv[..., 0] <= 95) & (hsv[..., 1] > 35) & (hsv[..., 2] > 30))).astype(np.uint8)
            if float(green_mask.mean()) < 0.008:
                continue
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            ys, xs = np.where(green_mask > 0)
            if xs.size < 50:
                continue
            # Focus the suggested box on the leafy canopy rather than a thin
            # stem plus soil column: keep rows with substantial green width.
            row_counts = green_mask.sum(axis=1).astype(np.float64)
            max_row_count = float(row_counts.max()) if row_counts.size else 0.0
            if max_row_count > 0:
                dense_rows = np.where(row_counts >= max(6.0, 0.22 * max_row_count))[0]
                if dense_rows.size >= 4:
                    dense_y0, dense_y1 = int(dense_rows.min()), int(dense_rows.max())
                    canopy = green_mask[dense_y0:dense_y1 + 1]
                    canopy_ys, canopy_xs = np.where(canopy > 0)
                    if canopy_xs.size >= 50:
                        x0, x1 = int(canopy_xs.min()), int(canopy_xs.max())
                        y0, y1 = dense_y0 + int(canopy_ys.min()), dense_y0 + int(canopy_ys.max())
                    else:
                        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
                else:
                    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            else:
                x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            pad = max(8, int(0.06 * max(width, height)))
            sx = max(0, x0 - pad)
            sy = max(0, y0 - pad)
            sw = min(width - sx, x1 - x0 + 2 * pad)
            sh = min(height - sy, y1 - y0 + 2 * pad)
            if sw >= 3 and sh >= 3:
                suggested_start_time_s = float(sample_time)
                suggested_bbox = [int(sx), int(sy), int(sw), int(sh)]
                break

    # Analyse the selected/first frame for honest, low-confidence attribute
    # guesses.  These are deterministic image heuristics, not neural labels.
    analysis_frame = None
    analysis_time = 0.0
    if bbox is not None:
        frame = _read_frame_from_samples(samples, start_time_s)
        if frame is not None:
            analysis_frame = frame
            analysis_time = start_time_s
    if analysis_frame is None and samples:
        analysis_frame = samples[0][1]
        analysis_time = samples[0][0]
    selection_features = _estimate_object_from_selection(analysis_frame, bbox) if (analysis_frame is not None and bbox is not None) else {}

    estimates: list[dict[str, Any]] = []
    estimates.append(_estimate(
        "data_type",
        content_type.replace("_", " "),
        confidence=confidence,
        basis="; ".join(rationales) if rationales else "fallback heuristic from sampled frame statistics",
        assumptions=["sampled frames represent the whole recording"],
        limitations=["fast heuristic classifier; inspect the video and confirm the suggested analysis mode"],
    ))
    estimates.append(_estimate(
        "domain",
        domain,
        confidence=confidence,
        basis="; ".join(rationales) if rationales else "default fallback",
        assumptions=["domain is a suggestion, not an established conclusion"],
        limitations=["ambiguous footage may fit several scientific domains"],
    ))

    if green_max >= 0.015:
        estimates.append(_estimate(
            "plant_type",
            "vegetation / seedling (plant-like green tissue)",
            confidence=0.42 if green_max < 0.06 else 0.55,
            basis=f"green HSV tissue fraction up to {green_max:.3f}; soil-like fraction up to {brown_max:.3f}",
            assumptions=["green colour corresponds to plant tissue rather than green manufactured material"],
            limitations=["visual heuristics cannot identify species; taxonomic identity requires expert or molecular evidence"],
        ))
    if selection_features:
        sat = selection_features["sat_fraction"]
        green = selection_features["green_fraction"]
        aspect = selection_features["aspect"]
        contrast = selection_features["contrast_from_surround"]
        if plant_like and green < 0.35:
            estimates.append(_estimate(
                "object_type",
                "seed/bean propagule candidate in a plant-growth context",
                confidence=0.38,
                basis=f"selected rounded region (sat={sat:.2f}, aspect={aspect:.2f}) appears in footage classified as plant growth (green fraction {green_max:.2f})",
                assumptions=["the selected object may be a seed, bean, or coloured plant structure rather than a ball"],
                limitations=["visual heuristics cannot identify seed species; the same rounded red/orange region could be a non-biological object"],
            ))
            estimates.append(_estimate(
                "material",
                "plant propagule / seed coat or organic tissue candidate",
                confidence=0.25,
                basis="plant-growth context plus rounded selected region",
                limitations=["material is not confirmed optically; inspect at later timepoints"],
            ))
        elif green >= 0.35:
            estimates.append(_estimate(
                "object_type",
                "green plant structure (leaf/stem candidate)",
                confidence=0.45,
                basis=f"selected box has green-dominant pixels ({green:.2f}) and contrast {contrast:.1f} from surround",
                limitations=["segmentation occlusions, variegation and coloured lighting can mislead colour heuristics"],
            ))
            estimates.append(_estimate(
                "material",
                "plant tissue",
                confidence=0.35,
                basis="selected region is green-dominant",
                limitations=["surface material cannot be confirmed optically without reference data"],
            ))
        elif sat >= 0.35 and 0.45 <= aspect <= 2.2 and contrast >= 12.0:
            estimates.append(_estimate(
                "object_type",
                "compact rounded ball-like object",
                confidence=0.42,
                basis=f"selected box is saturated (sat fraction {sat:.2f}), compact (aspect {aspect:.2f}) and distinct from surround",
                limitations=["other compact coloured objects can match this heuristic"],
            ))
            estimates.append(_estimate(
                "surface",
                "smooth painted or polymer surface (visual guess)",
                confidence=0.22,
                basis="strong uniform saturation and compact outline",
                assumptions=["smooth specular/colour response in video"],
                limitations=["surface material and finish cannot be established from RGB video alone"],
            ))
            estimates.append(_estimate(
                "mass_kg",
                "mass range for a typical hand-sized ball (assumed class prior)",
                value=None,
                unit="kg",
                range_value=[0.01, 0.5],
                confidence=0.12,
                basis="order-of-magnitude prior for small balls; NOT derived from the video",
                assumptions=[
                    "assumes a typical hand-sized rubber/polymer/foam ball",
                    "scale, density and internal structure are unknown without calibration or external data",
                ],
                limitations=[
                    "video alone does not determine mass; use a measured mass for momentum/energy",
                    "range is an explicit prior only and must not be treated as a measurement",
                ],
            ))
        else:
            estimates.append(_estimate(
                "object_type",
                "selected region (ambiguous)",
                confidence=0.2,
                basis=f"selected box colour fractions sat={sat:.2f}, green={green:.2f}, contrast={contrast:.1f}",
                limitations=["draw a tighter box or focus on a clearer frame for a better suggestion"],
            ))
    if selected_mode == "growth":
        estimates.append(_estimate(
            "surface",
            "soil/substrate with growing plant tissue",
            confidence=0.35 if brown_max >= 0.03 else 0.2,
            basis="green and brown texture fractions across sampled frames",
            limitations=["substrate material (soil, agar, hydroponic) is not identified"],
        ))

    if not candidates:
        candidates.append({"mode": selected_mode, "domain": domain, "content_type": content_type, "confidence": confidence, "basis": "; ".join(rationales) or "fallback heuristic"})
    candidates.sort(key=lambda item: float(item.get("confidence", 0.0)), reverse=True)
    requires_confirmation = bool(
        confidence < 0.62 or (len(candidates) > 1 and confidence - float(candidates[1].get("confidence", 0.0)) < 0.12)
    )
    graph_selection = local_graph_selection({
        "suggested_mode": selected_mode,
        "content_type": content_type,
        "suggested_operation": suggested_operation,
    })
    return {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "provider": "local_heuristics",
        "content_type": content_type,
        "recommended_domain": domain,
        "suggested_mode": selected_mode,
        "suggested_operation": suggested_operation,
        **graph_selection,
        "confidence": round(confidence, 3),
        "confidence_label": _confidence_label(confidence),
        "requires_confirmation": requires_confirmation,
        "candidates": candidates[:5],
        "summary": "; ".join(rationales) if rationales else "insufficient visual evidence for a specific content type",
        "rationale": rationales,
        "suggested_start_time_s": round(suggested_start_time_s, 3),
        "suggested_bbox": suggested_bbox,
        "analysis_time_s": round(analysis_time, 3),
        "selection_features": selection_features,
        "features_summary": {
            "duration_s": duration,
            "sample_times_s": [round(t, 3) for t, _ in samples],
            "max_green_fraction": round(green_max, 4),
            "max_brown_fraction": round(brown_max, 4),
            "mean_dark_fraction": round(dark_mean, 4),
            "max_small_blob_count": int(blob_max),
            "median_small_blob_count": round(blob_median, 2),
            "max_frame_mean_abs_diff": round(max_frame_diff, 2),
            "max_changed_pixel_fraction": round(moving_fraction, 4),
            "center_lab_shift": round(center_color_shift, 2),
            "temporal_motion": temporal,
        },
        "estimates": estimates,
        "source": source_meta,
        "limitations": [
            "context classification and attribute estimates are heuristic suggestions, not validated measurements",
            "estimates are not used automatically as physics parameters or ground truth",
            "if confidence is not high or candidates are close, confirm the suggested analysis mode before running",
        ],
    }


def _read_frame_from_samples(samples: list[tuple[float, np.ndarray]], target_time: float) -> np.ndarray | None:
    if not samples:
        return None
    nearest = min(samples, key=lambda item: abs(item[0] - target_time))
    return nearest[1]


def _encode_jpeg(frame: np.ndarray, max_dim: int = 512) -> str:
    small = _resize(frame, max_dim)
    ok, buffer = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return base64.b64encode(buffer.tobytes()).decode("ascii")


_DEFAULT_VISION_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def vision_api_key() -> str:
    """Bearer token for the vision/target-selection provider.

    Resolution order: ``METRON_VISION_API_KEY`` env var, then a drop-in key
    file at ``var/secrets/openrouter_key`` (gitignored) or
    ``~/.config/metron/openrouter_key``.  Returns ``""`` when absent — every
    caller degrades to local CPU heuristics.
    """
    key = os.environ.get("METRON_VISION_API_KEY", "").strip()
    if key:
        return key
    for candidate in (
        Path(__file__).resolve().parents[1] / "var" / "secrets" / "openrouter_key",
        Path.home() / ".config" / "metron" / "openrouter_key",
    ):
        try:
            if candidate.is_file():
                value = candidate.read_text(encoding="utf-8").strip()
                if value:
                    return value
        except OSError:
            continue
    return ""


def vision_api_url() -> str:
    """Provider chat URL: env override, else OpenRouter when a key exists."""
    url = os.environ.get("METRON_VISION_API_URL", "").strip()
    if url:
        return url
    return _DEFAULT_VISION_API_URL if vision_api_key() else ""


def _vision_api_configured() -> bool:
    if os.environ.get("METRON_VISION_API_URL", "").strip():
        return True  # local/OpenAI-compatible servers need no key
    return bool(vision_api_key())


def _is_openrouter_url(url: str) -> bool:
    return "openrouter.ai" in url.lower()


def _is_decisions_model(model: str) -> bool:
    lowered = model.lower()
    return any(hint in lowered for hint in ("decider", "guardian-1-decider", "guardian-decider"))


def _is_embedding_model(model: str) -> bool:
    lowered = model.lower()
    return "embed" in lowered or "rerank" in lowered


def _vision_model_chain(url: str) -> list[str]:
    """Return the primary model followed by the configured fallback chain."""
    explicit = os.environ.get("METRON_VISION_MODEL", "").strip()
    if explicit:
        primary = explicit
    elif _is_openrouter_url(url):
        primary = _DEFAULT_OPENROUTER_MODEL
    else:
        primary = "gpt-4o-mini"
    fallback_raw = os.environ.get("METRON_VISION_FALLBACK_MODELS")
    if fallback_raw is None:
        fallbacks = list(_DEFAULT_OPENROUTER_FALLBACK_MODELS) if _is_openrouter_url(url) else []
    else:
        fallbacks = [item.strip() for item in fallback_raw.split(",") if item.strip()]
    chain: list[str] = []
    for model in [primary, *fallbacks]:
        if model and model not in chain:
            chain.append(model)
    return chain


def _vision_headers() -> dict[str, str]:
    key = vision_api_key()
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    referer = os.environ.get("METRON_VISION_APP_URL", "").strip()
    if referer:
        headers["HTTP-Referer"] = referer
    app_title = os.environ.get("METRON_VISION_APP_TITLE", "").strip()
    if app_title:
        headers["X-OpenRouter-Title"] = app_title
    return headers


def _decisions_endpoint(chat_url: str) -> str:
    override = os.environ.get("METRON_VISION_DECISIONS_URL", "").strip()
    if override:
        return override
    trimmed = chat_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed[: -len("/chat/completions")] + "/decisions"
    if trimmed.endswith("/v1"):
        return trimmed + "/decisions"
    if _is_openrouter_url(trimmed):
        return "https://openrouter.ai/api/v1/decisions"
    return trimmed + "/decisions"


def _select_vision_frames(
    samples: list[tuple[float, np.ndarray]],
    start_time_s: float,
    *,
    max_frames: int = 3,
) -> list[tuple[float, np.ndarray]]:
    """Pick up to three informative frames, preferring the analysis frame."""
    chosen: list[tuple[float, np.ndarray]] = []
    if samples:
        chosen.append(min(samples, key=lambda item: abs(item[0] - start_time_s)))
        for candidate in (samples[0], samples[-1], samples[len(samples) // 2]):
            if all(abs(candidate[0] - existing[0]) > 1e-3 for existing in chosen):
                chosen.append(candidate)
            if len(chosen) >= max_frames:
                break
    return chosen


def _post_vision_json(url: str, body: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=_vision_headers(),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            detail = ""
        raise _VisionAPIError(
            f"vision API request failed: HTTP {error.code} {detail}".strip(),
            status_code=error.code,
        ) from error
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
        raise _VisionAPIError(f"vision API request failed: {error}") from error


def _call_chat_vision_model(
    model: str,
    samples: list[tuple[float, np.ndarray]],
    local: dict[str, Any],
    *,
    bbox: tuple[int, int, int, int] | None,
    start_time_s: float,
    timeout_s: float,
) -> tuple[dict[str, Any], str]:
    try:
        max_tokens = int(os.environ.get("METRON_VISION_MAX_TOKENS", "800"))
    except ValueError:
        max_tokens = 800
    if max_tokens < 128:
        max_tokens = 800
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are assisting a scientific observation tool. Analyse the supplied video frames. "
                "Return ONLY a JSON object with keys: content_type (short string), domain (one of mechanics, biology, chemistry, physics, astronomy, materials, earth, neuroscience, other), "
                "suggested_mode (one of motion, growth, color, particles, photometry), suggested_operation (optional, e.g. oscillation), confidence 0..1, summary (one sentence), "
                "graph_profile (choose one: " + ", ".join(ALLOWED_GRAPH_PROFILE_IDS) + "), "
                "suggested_graphs (array of recipe ids from this fixed list; choose the most useful 3-8 for scientists: " + ", ".join(ALLOWED_GRAPH_RECIPE_IDS) + "), "
                "estimates (array of objects with category in object_type, plant_type, material, surface, mass_kg, data_type; label; value optional; unit optional; range optional [low, high]; confidence 0..1; basis; assumptions; limitations). "
                "The application computes all graph data locally; do NOT calculate graph values or numbers. "
                "Be explicit when a property (especially mass) cannot be determined from video alone. "
                "Do not fabricate precise physical values; estimates are low-confidence hypotheses only. "
                f"Local heuristic context: mode={local.get('suggested_mode')}, content_type={local.get('content_type')}, bbox={bbox}, start_time_s={start_time_s}."
            ),
        }
    ]
    for time_s, frame in _select_vision_frames(samples, start_time_s):
        encoded = _encode_jpeg(frame)
        if not encoded:
            continue
        content.append({"type": "text", "text": f"frame at t={time_s:.2f}s"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    json_mode = os.environ.get("METRON_VISION_JSON_MODE", "1").strip().lower()
    if json_mode not in {"0", "false", "no", "off"}:
        body["response_format"] = {"type": "json_object"}
    reasoning_effort = os.environ.get("METRON_VISION_REASONING_EFFORT", "").strip().lower()
    if reasoning_effort in {"off", "none", "disabled"}:
        body["reasoning"] = {"enabled": False}
    elif reasoning_effort in {"minimal", "low", "medium", "high", "max", "xhigh"}:
        body["reasoning"] = {"effort": reasoning_effort}
    elif "nemotron-3-nano-omni" in model.lower():
        # This model enables reasoning by default; disable it for fast routing.
        body["reasoning"] = {"enabled": False}
    url = vision_api_url()
    if not url:
        raise _VisionAPIError("vision API URL is not configured")
    payload = _post_vision_json(url, body, timeout_s)
    try:
        choice = payload["choices"][0]
        message = choice["message"]
        text = message.get("content")
    except (KeyError, IndexError, TypeError) as error:
        raise _VisionAPIError("vision API response did not contain message content") from error
    finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    text = str(text or "").strip()
    if not text:
        if finish_reason == "length":
            raise _VisionAPIError("vision API exhausted token budget before returning content")
        raise _VisionAPIError("vision API returned empty content")
    parsed = _extract_json_object(text)
    return parsed, f"openai_compatible:{model}"


def _answer_confidence(answer: Any, choice: str | None = None) -> float | None:
    if not isinstance(answer, dict):
        return None
    raw = answer.get("confidence")
    if raw is None and choice:
        probabilities = answer.get("probabilities")
        if isinstance(probabilities, dict):
            raw = probabilities.get(choice)
    try:
        value = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None
    if value is None or not math.isfinite(value):
        return None
    if value > 1.0:
        value = value / 100.0 if value <= 100.0 else 1.0
    return max(0.0, min(1.0, value))


def _call_decisions_model(
    model: str,
    samples: list[tuple[float, np.ndarray]],
    local: dict[str, Any],
    *,
    bbox: tuple[int, int, int, int] | None,
    start_time_s: float,
    timeout_s: float,
) -> tuple[dict[str, Any], str]:
    """Classify frames with OpenRouter's typed Decisions API.

    Decision models return calibrated choice probabilities rather than chat
    text.  They are much faster and cheaper than vision-language generation
    for routing, so they serve as fallbacks when chat providers are throttled.
    """
    state: list[Any] = [
        "Classify these frames from a scientific observation video. "
        f"Local heuristic context: mode={local.get('suggested_mode')}, "
        f"content_type={local.get('content_type')}, bbox={bbox}, start_time_s={start_time_s}."
    ]
    for time_s, frame in _select_vision_frames(samples, start_time_s):
        encoded = _encode_jpeg(frame)
        if not encoded:
            continue
        state.append(f"Frame at t={time_s:.2f}s:")
        state.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
    body = {
        "model": model,
        "state": state,
        "questions": {
            "suggested_mode": {
                "type": "choice",
                "instructions": (
                    "Choose the primary analysis mode of this observation. Choose motion for a macroscopic "
                    "object moving through a scene, including a pendulum, oscillator, bouncing ball, or projectile; "
                    "choose particles only for many independent small particles or a microscopy field."
                ),
                "criteria": {
                    "motion": "Macroscopic object(s) moving in a scene: pendulum, oscillator, bouncing ball, projectile, vehicle, or general motion footage.",
                    "growth": "Plant, seedling, fungus, or other biological growth timelapse.",
                    "color": "Colour-changing liquid, chemical reaction, titration, or material colour change.",
                    "particles": "Many independent small particles, cells, or objects under microscopy/tracking.",
                    "photometry": "Astronomical, point-source, or light-intensity/brightness observations.",
                },
            },
            "content_type": {
                "type": "choice",
                "instructions": "Choose the specific kind of observation shown in the frames.",
                "criteria": {
                    "pendulum_or_oscillator_motion": "An object oscillating or swinging periodically (pendulum, spring, oscillator, Newton's cradle).",
                    "motion_recording": "A general moving object, ball, projectile, or multi-scene motion footage that is not primarily a periodic oscillator.",
                    "plant_growth_timelapse": "Plants or seedlings growing over time.",
                    "colour_change_observation": "A liquid or surface changing colour over time.",
                    "particle_or_microscopy_field": "Many small independent particles or a microscopy field.",
                    "point_source_or_emission": "Point light sources, stars, or astronomical emission/photometry.",
                    "generic_video": "None of the above or unclear.",
                },
            },
            "graph_profile": {
                "type": "choice",
                "instructions": (
                    "Choose the most scientifically useful graph profile for these frames. "
                    "The application computes all graph data locally; this only selects the recipe family."
                ),
                "criteria": {
                    "newtonian_mechanics": "Macroscopic moving object (bouncing ball, projectile, cart): position-time, v-t, a-t, v-s, a-s, phase portrait, energy/momentum when mass exists.",
                    "oscillator_mechanics": "Periodic/oscillatory motion (pendulum, spring, oscillator): position, velocity, acceleration, phase portrait, sinusoid fit.",
                    "growth_biology": "Plant/seedling/organism growth timelapse: growth curve, growth rate, log growth, size and colour over time.",
                    "colour_chemistry": "Colour-changing liquid or surface: RGB channels, colour change ΔE, Lab chromaticity trajectory, brightness.",
                    "particle_tracking": "Many independent particles under microscopy/tracking: log-log MSD, speed distribution, particle tracks and count.",
                    "photometry_astronomy": "Point light source, star or brightness observation: light curve, normalized flux, raw/background, phase-folded light curve.",
                    "generic_observation": "Unclear observation type; a safe generic position/series overview.",
                },
            },
        },
    }
    chat_url = vision_api_url()
    if not chat_url:
        raise _VisionAPIError("vision API URL is not configured")
    url = _decisions_endpoint(chat_url)
    payload = _post_vision_json(url, body, timeout_s)
    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, dict):
        raise _VisionAPIError("decision API response did not contain answers")
    mode_answer = answers.get("suggested_mode")
    if not isinstance(mode_answer, dict) or mode_answer.get("type") != "choice":
        raise _VisionAPIError("decision model did not return a mode choice")
    mode = str(mode_answer.get("choice") or "").strip().lower()
    if mode not in _MODE_IDS:
        raise _VisionAPIError(f"decision model returned unsupported mode {mode!r}")
    content_answer = answers.get("content_type")
    content_choice = ""
    if isinstance(content_answer, dict) and content_answer.get("type") == "choice":
        content_choice = str(content_answer.get("choice") or "").strip().lower()
    local_content = str(local.get("content_type") or "")
    if content_choice in ("", "generic_video"):
        if local.get("suggested_mode") == mode and local_content and local_content not in ("generic_video", "multi_scene_motion_footage"):
            content_type = local_content
        elif mode == "motion" and local.get("suggested_operation") == "oscillation":
            content_type = "pendulum_or_oscillator_motion"
        else:
            content_type = _MODE_DEFAULT_CONTENT_TYPE.get(mode, "generic_video")
    else:
        content_type = content_choice
    domain = _CONTENT_TYPE_DOMAINS.get(content_type) or {
        "motion": "mechanics",
        "growth": "biology",
        "color": "chemistry",
        "particles": "physics",
        "photometry": "astronomy",
    }.get(mode, str(local.get("recommended_domain") or "other"))
    mode_confidence = _answer_confidence(mode_answer, mode)
    content_confidence = _answer_confidence(content_answer, content_choice) if content_choice else None
    confidences = [value for value in (mode_confidence, content_confidence) if value is not None]
    confidence = min(confidences) if confidences else 0.7
    suggested_operation = None
    if content_type == "pendulum_or_oscillator_motion":
        suggested_operation = "oscillation"
    elif mode == "motion" and local.get("suggested_operation"):
        suggested_operation = str(local["suggested_operation"])
    mode_prob = None
    probabilities = mode_answer.get("probabilities")
    if isinstance(probabilities, dict):
        try:
            mode_prob = float(probabilities.get(mode))
        except (TypeError, ValueError):
            mode_prob = None
    summary = (
        f"Decision model classified the observation as {content_type} ({mode}"
        + (f", mode confidence {mode_confidence:.2f}" if mode_confidence is not None else "")
        + (f", type confidence {content_confidence:.2f}" if content_confidence is not None else "")
        + ")."
    )
    graph_answer = answers.get("graph_profile")
    graph_profile = None
    if isinstance(graph_answer, dict) and graph_answer.get("type") == "choice":
        graph_profile = validate_graph_profile(graph_answer.get("choice"))
    if graph_profile is None:
        graph_profile = local_graph_selection({
            "suggested_mode": mode,
            "content_type": content_type,
            "suggested_operation": suggested_operation,
        })["graph_profile"]
    parsed: dict[str, Any] = {
        "content_type": content_type,
        "domain": domain,
        "suggested_mode": mode,
        "confidence": round(confidence, 4),
        "summary": summary,
        "estimates": [],
        "graph_profile": graph_profile,
        "suggested_graphs": recipes_for_profile(graph_profile),
    }
    if suggested_operation:
        parsed["suggested_operation"] = suggested_operation
    if mode_prob is not None and math.isfinite(mode_prob):
        parsed["decision_probability"] = round(mode_prob, 4)
    if graph_answer is not None:
        graph_confidence = _answer_confidence(graph_answer, graph_profile)
        if graph_confidence is not None:
            parsed["graph_confidence"] = round(graph_confidence, 4)
    return parsed, f"openrouter_decisions:{model}"


def _call_vision_api(
    paths: Path,
    samples: list[tuple[float, np.ndarray]],
    local: dict[str, Any],
    *,
    bbox: tuple[int, int, int, int] | None,
    start_time_s: float,
) -> dict[str, Any]:
    url = vision_api_url()
    if not url:
        raise _VisionAPIError("vision API URL is not configured")
    try:
        timeout_s = float(os.environ.get("METRON_VISION_TIMEOUT_S", "20"))
    except ValueError:
        timeout_s = 20.0
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        timeout_s = 20.0
    try:
        total_budget_s = float(os.environ.get("METRON_VISION_TOTAL_TIMEOUT_S", "25"))
    except ValueError:
        total_budget_s = 25.0
    if not math.isfinite(total_budget_s) or total_budget_s <= 0.0:
        total_budget_s = 25.0
    deadline = time.monotonic() + total_budget_s
    chain = _vision_model_chain(url)
    attempts: list[dict[str, Any]] = []
    for model in chain:
        if _is_embedding_model(model):
            attempts.append({
                "model": model,
                "ok": False,
                "error": "embedding/rerank model cannot return classifications",
            })
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0.4:
            attempts.append({"model": model, "ok": False, "error": "total vision time budget exhausted"})
            break
        attempt_timeout = min(timeout_s, max(1.0, remaining))
        try:
            if _is_decisions_model(model):
                parsed, provider = _call_decisions_model(
                    model,
                    samples,
                    local,
                    bbox=bbox,
                    start_time_s=start_time_s,
                    timeout_s=attempt_timeout,
                )
            else:
                parsed, provider = _call_chat_vision_model(
                    model,
                    samples,
                    local,
                    bbox=bbox,
                    start_time_s=start_time_s,
                    timeout_s=attempt_timeout,
                )
            attempts.append({"model": model, "ok": True})
            return {
                "provider": provider,
                "parsed": parsed,
                "model": model,
                "attempts": attempts,
                "fallback_used": len(attempts) > 1,
            }
        except _VisionAPIError as error:
            attempts.append({"model": model, "ok": False, "error": str(error)[:240]})
            if error.status_code in (401, 403):
                break
    detail = "; ".join(f"{item['model']}: {item.get('error', 'failed')}" for item in attempts)
    raise _VisionAPIError(f"all vision models failed ({detail})"[:1200])
def _merge_vision_response(local: dict[str, Any], parsed: dict[str, Any], provider: str) -> dict[str, Any]:
    merged = dict(local)
    content_type = parsed.get("content_type")
    if isinstance(content_type, str) and content_type.strip():
        merged["content_type"] = content_type.strip()[:120]
    domain = parsed.get("domain")
    if isinstance(domain, str) and domain.strip():
        merged["recommended_domain"] = domain.strip()[:60]
    suggested_mode = parsed.get("suggested_mode")
    if isinstance(suggested_mode, str) and suggested_mode.strip().lower() in _MODE_IDS:
        merged["suggested_mode"] = suggested_mode.strip().lower()
    suggested_operation = parsed.get("suggested_operation")
    if isinstance(suggested_operation, str) and suggested_operation.strip():
        merged["suggested_operation"] = suggested_operation.strip()[:60]
    elif merged.get("suggested_mode") != local.get("suggested_mode"):
        merged["suggested_operation"] = None
    summary = parsed.get("summary")
    if isinstance(summary, str) and summary.strip():
        merged["summary"] = summary.strip()[:500]
    # Lightweight graph selection: the model only picks a profile / recipe ids;
    # all numbers are computed by metron_graphs on the CPU.
    graph_profile = validate_graph_profile(parsed.get("graph_profile"))
    suggested_graphs = validate_graph_recipes(parsed.get("suggested_graphs"))
    if graph_profile is not None or suggested_graphs:
        if graph_profile is None:
            base_context = {
                "suggested_mode": merged.get("suggested_mode"),
                "content_type": merged.get("content_type"),
                "suggested_operation": merged.get("suggested_operation"),
            }
            graph_profile = local_graph_selection(base_context)["graph_profile"]
        if suggested_graphs:
            # The profile's default recipes are kept first so the AI's selected
            # family stays coherent; explicit valid recipe ids are appended.
            merged["suggested_graphs"] = list(dict.fromkeys([*recipes_for_profile(graph_profile), *suggested_graphs]))
        else:
            merged["suggested_graphs"] = recipes_for_profile(graph_profile)
        merged["graph_profile"] = graph_profile
        merged["graph_selection_source"] = provider
        merged["graph_rationale"] = (
            f"vision provider {provider} selected graph profile {graph_profile}; "
            "all graph data is computed locally by the app"
        )
    raw_estimates = parsed.get("estimates")
    api_estimates: list[dict[str, Any]] = []
    if isinstance(raw_estimates, list):
        for item in raw_estimates[:12]:
            if not isinstance(item, dict):
                continue
            raw_category = str(item.get("category") or item.get("type") or "data_type").strip().lower()
            category = _CATEGORY_ALIASES.get(raw_category, raw_category if raw_category in _CATEGORY_ALIASES.values() else "data_type")
            label = str(item.get("label") or item.get("value") or "").strip()
            if not label:
                continue
            confidence_raw = item.get("confidence", 0.35)
            try:
                confidence = float(confidence_raw)
            except (TypeError, ValueError):
                confidence = 0.35
            if not math.isfinite(confidence):
                confidence = 0.35
            if confidence > 1.0:
                confidence = confidence / 100.0 if confidence <= 100.0 else 1.0
            value = item.get("value")
            if category != "mass_kg" and value is not None and not isinstance(value, (str, int, float)) and not isinstance(value, list):
                value = str(value)
            if category == "mass_kg" and isinstance(value, bool):
                value = None
            unit = item.get("unit") if isinstance(item.get("unit"), str) else None
            range_value = item.get("range")
            if isinstance(range_value, list) and len(range_value) == 2:
                try:
                    range_value = [float(range_value[0]), float(range_value[1])]
                    if not all(math.isfinite(entry) for entry in range_value):
                        range_value = None
                except (TypeError, ValueError):
                    range_value = None
            else:
                range_value = None
            assumptions = item.get("assumptions") if isinstance(item.get("assumptions"), list) else []
            limitations = item.get("limitations") if isinstance(item.get("limitations"), list) else []
            api_estimates.append(_estimate(
                category,
                label[:160],
                value=value,
                unit=unit,
                range_value=range_value,
                confidence=confidence,
                basis=str(item.get("basis") or "vision model visual interpretation")[:300],
                assumptions=[str(entry) for entry in assumptions][:5] + ["model interpretation; verify independently"],
                limitations=[str(entry) for entry in limitations][:5] or [
                    "AI vision estimate; not a calibrated measurement",
                ],
                method=provider,
            ))
    # Keep local deterministic estimates and add API estimates, avoiding
    # duplicate labels for the same category while preserving provenance.
    existing_keys = {(item["category"], item["label"].lower()) for item in local.get("estimates", [])}
    combined = list(local.get("estimates", []))
    for item in api_estimates:
        key = (item["category"], item["label"].lower())
        if key not in existing_keys:
            combined.append(item)
            existing_keys.add(key)
    merged["estimates"] = combined
    merged["provider"] = provider
    merged["classification_source"] = provider
    parsed_confidence = parsed.get("confidence")
    try:
        parsed_confidence = float(parsed_confidence) if parsed_confidence is not None else None
    except (TypeError, ValueError):
        parsed_confidence = None
    if parsed_confidence is not None and not math.isfinite(parsed_confidence):
        parsed_confidence = None
    if parsed_confidence is not None and parsed_confidence > 1.0:
        parsed_confidence = parsed_confidence / 100.0 if parsed_confidence <= 100.0 else None
    if isinstance(suggested_mode, str) and suggested_mode.strip().lower() in _MODE_IDS:
        merged["confidence"] = max(0.6, min(1.0, parsed_confidence if parsed_confidence is not None else 0.72))
        merged["requires_confirmation"] = False
        merged["candidates"] = [
            {
                "mode": merged["suggested_mode"],
                "domain": merged.get("recommended_domain"),
                "content_type": merged.get("content_type"),
                "confidence": merged["confidence"],
                "basis": "vision-language model interpretation",
            },
            *[item for item in (local.get("candidates") or []) if item.get("mode") != merged["suggested_mode"]],
        ][:5]
    else:
        merged["confidence"] = local.get("confidence", 0.0)
        merged["requires_confirmation"] = local.get("requires_confirmation", True)
    merged["confidence_label"] = _confidence_label(float(merged["confidence"]))
    merged["limitations"] = list(local.get("limitations", [])) + [
        f"supplemented by an optional vision-language provider ({provider}); estimates remain unverified model output",
    ]
    return merged


def estimate_observation_context(
    video_path: str | Path,
    *,
    bbox: tuple[int, int, int, int] | None = None,
    start_time_s: float = 0.0,
    use_external_vision: bool | None = None,
) -> dict[str, Any]:
    """Classify an observation and return explicitly labelled estimates.

    Runs quickly on CPU with sampled frames; optionally augments results with
    an OpenAI-compatible vision provider if configured.  The function is
    defensive: provider failures are reported in ``warnings`` rather than
    breaking video analysis.
    """
    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_s = frame_count / fps if (frame_count > 0 and fps > 0) else 0.0
    times: list[float] = [0.0]
    if duration_s > 0.0:
        times = sorted({round(duration_s * fraction, 3) for fraction in (0.0, 0.12, 0.25, 0.4, 0.55, 0.7, 0.85, 0.97)})
    if start_time_s > 0.0 and duration_s > 0.0:
        times = sorted(set(times + [round(min(start_time_s, max(0.0, duration_s - 0.01)), 3)]))
    samples: list[tuple[float, np.ndarray]] = []
    for time_s in times:
        frame = _read_frame(capture, time_s)
        if frame is not None:
            samples.append((time_s, frame))
    motion_samples: list[tuple[float, np.ndarray]] = []
    if duration_s > 0.0 and fps > 0.0:
        # Span the temporal analysis across most of the clip (up to ~8 s):
        # a fixed 1.7 s window misses whole reversals of slow pendulums
        # (period ~3 s) and undercounts bounces in longer recordings.
        target_span = min(duration_s, 8.0)
        sample_count = 24
        anchor = min(max(start_time_s, 0.0), max(0.0, duration_s - target_span))
        stride = max(1, int(round(fps * target_span / sample_count)))
        capture.set(cv2.CAP_PROP_POS_MSEC, anchor * 1000.0)
        frame_index = 0
        for index in range(sample_count):
            target = index * stride
            while frame_index < target:
                if not capture.grab():
                    break
                frame_index += 1
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frame_index += 1
            motion_samples.append((min(duration_s - 0.001, anchor + target / fps), frame))
    capture.release()
    if not samples:
        raise ValueError(f"video contains no decodable frames: {path}")
    features = [_frame_features(frame) for _, frame in samples]
    source_meta = {
        "filename": path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
        "start_time_s": start_time_s,
        "selected_bbox": list(bbox) if bbox is not None else None,
    }
    local = _local_context(
        path,
        samples,
        features,
        bbox=bbox,
        start_time_s=start_time_s,
        source_meta=source_meta,
        motion_samples=motion_samples or samples,
    )
    if use_external_vision is None:
        use_external_vision = _vision_api_configured()
    warnings: list[str] = []
    # Decide WHAT to track: local ranking always runs (CPU, instant); a single
    # lightweight VLM call classifies among the drawn candidates when a
    # provider is configured.  Advisory only — failures never block analysis.
    vision_chain: list[str] = []
    if use_external_vision and _vision_api_configured():
        vision_chain = _vision_model_chain(vision_api_url())
    try:
        target_selection = select_track_target(
            samples,
            features,
            (local.get("features_summary") or {}).get("temporal_motion") or {},
            source_meta,
            user_bbox=bbox,
            vision=(
                {
                    "url": vision_api_url(),
                    "key": vision_api_key(),
                    "model": (vision_chain or [""])[0],
                    "models": vision_chain,
                    "timeout_s": 7.0,
                }
                if vision_chain
                else None
            ),
        )
    except Exception as error:  # noqa: BLE001 - target selection is advisory
        target_selection = None
        warnings.append(f"target selection skipped: {str(error)[:200]}")
    if target_selection is not None:
        local["target_selection"] = target_selection
        if target_selection.get("suggested_bbox"):
            local["suggested_bbox"] = target_selection["suggested_bbox"]
            local["suggested_start_time_s"] = target_selection.get(
                "suggested_start_time_s", local.get("suggested_start_time_s", 0.0)
            )
        warnings.extend(target_selection.get("warnings") or [])
        prior = target_selection.get("size_prior")
        if isinstance(prior, dict) and prior.get("m_per_px"):
            local.setdefault("estimates", []).append({
                **_estimate(
                    "reference_size",
                    f"metric scale from {prior.get('object_name') or prior.get('object_key')}",
                    confidence=0.45 * float(prior.get("match_confidence") or 0.5),
                    basis=str(prior.get("basis") or "standard-object size prior"),
                    value=float(prior["m_per_px"]),
                    unit="m/px",
                    assumptions=[
                        "reference object and tracked subject sit at similar depth from the camera",
                        "object identification is correct",
                    ],
                    limitations=[
                        "estimate_not_measurement; size-prior σ propagates into every SI value",
                    ],
                    method="standard_object_size_prior",
                ),
                "sigma": prior.get("sigma_m_per_px"),
            })
    result = local
    if use_external_vision and _vision_api_configured():
        try:
            response = _call_vision_api(path, samples, local, bbox=bbox, start_time_s=start_time_s)
            result = _merge_vision_response(local, response["parsed"], response["provider"])
            if isinstance(response.get("attempts"), list):
                result["vision_attempts"] = response["attempts"]
            if response.get("fallback_used"):
                result["vision_fallback_used"] = True
        except _VisionAPIError as error:
            warnings.append(str(error))
            result = dict(local)
            result["limitations"] = list(local.get("limitations", [])) + [
                "optional external vision provider was unavailable; local heuristics remain",
            ]
    result["warnings"] = warnings
    return result


__all__ = ["CONTEXT_SCHEMA_VERSION", "estimate_observation_context"]
