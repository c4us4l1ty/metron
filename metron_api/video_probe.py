"""Lightweight video probing for upload validation and metadata reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class VideoProbeError(RuntimeError):
    """The file could not be opened or decoded as a video."""


def probe_video(path: str | Path) -> dict[str, Any]:
    """Return basic container metadata for a video file.

    Uses OpenCV only to read container properties and confirm that one frame
    is decodable. It does not extract frames or perform tracking.
    """
    try:
        import cv2
    except ImportError as error:  # pragma: no cover
        raise VideoProbeError("OpenCV is required to probe videos") from error

    video_path = Path(path)
    if not video_path.is_file():
        raise VideoProbeError(f"video does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise VideoProbeError(f"could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise VideoProbeError("video contains no decodable frames")
    duration = frame_count / fps if fps and fps > 0 and frame_count > 0 else None
    return {
        "path": str(video_path),
        "filename": video_path.name,
        "size_bytes": video_path.stat().st_size,
        "width": width,
        "height": height,
        "fps": fps if fps > 0 else None,
        "frame_count": frame_count if frame_count > 0 else None,
        "duration_s": duration,
        "decodable": True,
        "first_frame_shape": list(frame.shape),
    }
