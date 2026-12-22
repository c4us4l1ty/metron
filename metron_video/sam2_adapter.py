"""Optional SAM 2 video-mask propagation backend.

Install Meta's SAM 2 package, PyTorch, and a compatible checkpoint separately;
this optional adapter is deliberately not a mandatory project dependency.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from .tracking import TrackedPoint, TrackingError, TrackingResult, _valid_bbox


def mask_logits_to_point(frame_index: int, timestamp_s: float, logits: np.ndarray) -> TrackedPoint | None:
    """Convert one mask-logit field to a centroid and raw mask-logit diagnostic."""
    mask_logits = np.asarray(logits, dtype=np.float32).squeeze()
    if mask_logits.ndim != 2 or not np.isfinite(mask_logits).all():
        return None
    foreground = mask_logits > 0.0
    y_coordinates, x_coordinates = np.nonzero(foreground)
    if len(x_coordinates) == 0:
        return None
    score = float(mask_logits[foreground].mean())
    return TrackedPoint(
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        x_px=float(x_coordinates.mean()),
        y_px=float(y_coordinates.mean()),
        match_score=score,
        score_metric="mean_positive_mask_logit",
        score_provider="facebookresearch_sam2",
    )


def _video_metadata(video_path: str | Path) -> tuple[int, int, float, list[float], str]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise TrackingError(f"could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoder_times: list[float] = []
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoder_times.append(float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0)
    capture.release()
    if not decoder_times:
        raise TrackingError("video contains no decodable frames")
    valid = (
        bool(decoder_times)
        and all(math.isfinite(value) and value >= 0 for value in decoder_times)
        and all(b > a for a, b in zip(decoder_times, decoder_times[1:]))
    )
    if valid:
        return width, height, fps, decoder_times, "decoder_presentation_timestamp"
    if not math.isfinite(fps) or fps <= 0:
        raise TrackingError("video provides neither monotonic timestamps nor a usable FPS fallback")
    return width, height, fps, [i / fps for i in range(len(decoder_times))], "frame_index_over_reported_fps"


def track_sam2(
    video_path: str | Path,
    bbox: tuple[int, int, int, int],
    *,
    checkpoint: str | Path,
    model_config: str,
    device: str | None = None,
    predictor=None,
    torch_module=None,
) -> TrackingResult:
    """Prompt SAM 2 with a first-frame box and propagate the mask through video.

    The returned point is the centroid of each propagated mask. The recorded
    score is a raw positive-mask logit summary, not a probability or physical
    uncertainty. Model/checkpoint installation and terms are the caller's
    responsibility; this function never downloads code or weights implicitly.
    """
    build_predictor = None
    torch = torch_module
    if predictor is None or torch is None:
        try:
            import torch as installed_torch
            torch = torch or installed_torch
            if predictor is None:
                from sam2.build_sam import build_sam2_video_predictor
                build_predictor = build_sam2_video_predictor
        except ImportError as error:
            raise TrackingError(
                "SAM 2 backend requires PyTorch and Meta's SAM 2 package; see docs/RESEARCH.md"
            ) from error

    video_path = Path(video_path)
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise TrackingError(f"SAM 2 checkpoint does not exist: {checkpoint}")
    if not model_config.strip():
        raise TrackingError("model_config cannot be empty")
    if not video_path.is_file():
        raise TrackingError(f"video does not exist: {video_path}")
    selected_device = device or ("cuda" if torch is not None and torch.cuda.is_available() else "cpu")
    width, height, fps, timestamps, time_basis = _video_metadata(video_path)
    if not _valid_bbox(bbox, width, height):
        raise TrackingError(f"initial bounding box {bbox} is outside {width}x{height} video")

    if predictor is None:
        predictor = build_predictor(
            model_config,
            str(checkpoint),
            device=selected_device,
        )
    state = predictor.init_state(
        video_path=str(video_path),
        offload_video_to_cpu=True,
        offload_state_to_cpu=(selected_device == "cuda"),
    )
    x, y, box_width, box_height = bbox
    points_by_frame: dict[int, TrackedPoint] = {}
    warnings: list[str] = []

    def consume_output(frame_index, object_ids, mask_logits) -> None:
        if 1 not in object_ids:
            warnings.append(f"frame {frame_index}: prompted object ID missing from model output")
            return
        if frame_index < 0 or frame_index >= len(timestamps):
            warnings.append(f"frame {frame_index}: predictor returned an out-of-range frame index")
            return
        object_index = object_ids.index(1)
        logits = mask_logits[object_index]
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        point = mask_logits_to_point(frame_index, timestamps[frame_index], logits)
        if point is None:
            warnings.append(f"frame {frame_index}: propagated mask was empty or invalid")
            return
        points_by_frame[frame_index] = point

    initial_output = predictor.add_new_points_or_box(
        state,
        frame_idx=0,
        obj_id=1,
        box=np.array([x, y, x + box_width, y + box_height], dtype=np.float32),
    )
    inference_context = torch.inference_mode() if torch is not None else nullcontext()
    with inference_context:
        consume_output(*initial_output)
        for output in predictor.propagate_in_video(state):
            consume_output(*output)

    points = list(points_by_frame.values())
    if len(points) < 2:
        raise TrackingError("SAM 2 produced fewer than two usable masks for the prompted object")
    return TrackingResult(
        source_id=video_path.name,
        points=tuple(sorted(points, key=lambda point: point.frame_index)),
        width=width,
        height=height,
        fps=fps,
        time_basis=time_basis,
        warnings=tuple(warnings),
    )
