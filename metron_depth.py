"""Lightweight CPU monocular depth backend (MiDaS v2.1 Small ONNX via OpenCV DNN).

This is an optional existing-project integration: the learned model does the
heavy lifting for single-view relative depth, while Metron uses the resulting
depth maps to build a 3D scene surface and lift tracked 2D pixels to 3D for
visualization.  The output is a **relative monocular depth prior**, never a
metric measurement; scale remains arbitrary unless externally calibrated.

The ONNX model is not bundled in git.  Put it at
``var/models/midas_v21_small.onnx`` (or set ``METRON_DEPTH_MODEL``), or run
``python tools/download_depth_model.py``.  If the model is absent, Metron's
3D pipeline falls back to its sparse OpenCV reconstruction / honest bearing
projection.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEPTH_ALGORITHM_VERSION = "metron_depth.midas_v21_small.onnx.v1"
DEFAULT_MODEL_FILENAME = "midas_v21_small.onnx"
MODEL_URL = (
    "https://huggingface.co/simonguest/midas_v21_small_256x256-ONNX/"
    "resolve/main/onnx/model.onnx"
)
_MODEL_CACHE: dict[str, Any] = {}


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def depth_model_candidates() -> list[Path]:
    candidates: list[Path] = []
    explicit = os.environ.get("METRON_DEPTH_MODEL", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    root = repo_root()
    candidates.append(root / "var" / "models" / DEFAULT_MODEL_FILENAME)
    candidates.append(root / "models" / DEFAULT_MODEL_FILENAME)
    data_dir = os.environ.get("METRON_DATA_DIR", "").strip()
    if data_dir:
        candidates.append(Path(data_dir).expanduser() / "models" / DEFAULT_MODEL_FILENAME)
    cache = Path.home() / ".cache" / "metron" / "models" / DEFAULT_MODEL_FILENAME
    candidates.append(cache)
    return candidates


def find_depth_model() -> Path | None:
    if os.environ.get("METRON_DEPTH_ENABLED", "1").strip().lower() in {"0", "false", "no", "off", "disabled"}:
        return None
    for candidate in depth_model_candidates():
        try:
            if candidate.is_file() and candidate.stat().st_size > 1024:
                return candidate
        except OSError:
            continue
    return None


def depth_model_available() -> bool:
    return find_depth_model() is not None


def _load_net(model_path: Path) -> Any:
    key = str(model_path.resolve())
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        net = cv2.dnn.readNetFromONNX(str(model_path))
    except cv2.error as error:
        raise RuntimeError(f"could not load depth ONNX model {model_path}: {error}") from error
    _MODEL_CACHE[key] = net
    return net


def estimate_inverse_depth(bgr_frame: np.ndarray) -> np.ndarray | None:
    """Return normalized relative inverse depth (larger = closer) in [0, 1].

    Returns ``None`` if the depth model is unavailable or inference fails.
    The input frame is resized to the model's square input internally; the
    output map is resized back to the frame resolution with bicubic
    interpolation.
    """
    model_path = find_depth_model()
    if model_path is None or bgr_frame is None or bgr_frame.size == 0:
        return None
    try:
        net = _load_net(model_path)
        try:
            input_size = int(os.environ.get("METRON_DEPTH_INPUT_SIZE", "256"))
        except ValueError:
            input_size = 256
        input_size = max(64, min(1024, input_size))
        swap_rb = os.environ.get("METRON_DEPTH_SWAP_RB", "1").strip().lower() not in {"0", "false", "no", "off"}
        blob = cv2.dnn.blobFromImage(
            bgr_frame,
            scalefactor=1.0 / 255.0,
            size=(input_size, input_size),
            mean=(0.0, 0.0, 0.0),
            swapRB=swap_rb,
            crop=False,
        )
        net.setInput(blob)
        output = net.forward()
    except Exception:
        return None
    array = np.asarray(output, dtype=np.float32)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2 or not np.isfinite(array).any():
        return None
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.percentile(array, [2.0, 98.0])
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or high - low < 1e-6:
        return None
    normalized = np.clip((array - low) / (high - low), 0.0, 1.0).astype(np.float32)
    height, width = bgr_frame.shape[:2]
    if normalized.shape != (height, width):
        normalized = cv2.resize(normalized, (width, height), interpolation=cv2.INTER_CUBIC)
        normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    return normalized


def inverse_depth_to_distance(inverse_depth: np.ndarray) -> np.ndarray:
    """Convert normalized inverse depth (near=1) to relative distance (near small)."""
    return 1.0 / (np.clip(inverse_depth, 0.0, 1.0) * 0.92 + 0.08)


def depth_backend_info() -> dict[str, Any]:
    model = find_depth_model()
    return {
        "available": model is not None,
        "provider": "midas_depth_cpu",
        "project": "Intel ISL MiDaS v2.1 Small (ONNX, via OpenCV DNN)",
        "url": "https://github.com/isl-org/MiDaS",
        "model_url": MODEL_URL,
        "model_path": str(model) if model else None,
        "requires": ["var/models/midas_v21_small.onnx or METRON_DEPTH_MODEL"],
        "kind": "cpu_monocular_depth_prior",
        "note": (
            "Relative single-view depth prior used to build a 3D scene surface and lift tracked "
            "pixels; scale is arbitrary and outputs are never metric measurements."
        ),
    }


__all__ = [
    "DEFAULT_MODEL_FILENAME",
    "DEPTH_ALGORITHM_VERSION",
    "MODEL_URL",
    "depth_backend_info",
    "depth_model_available",
    "estimate_inverse_depth",
    "find_depth_model",
    "inverse_depth_to_distance",
]
