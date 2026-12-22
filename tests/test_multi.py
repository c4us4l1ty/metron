import json
import tempfile
import unittest
from pathlib import Path

from metron_video import TrackingError, track_bright_blobs_multi


def _write_video(path: Path, trajectories, frames: int = 60, size=(320, 120), fps: float = 20.0) -> Path:
    try:
        import cv2
        import numpy as np
    except ImportError:
        raise unittest.SkipTest("OpenCV/NumPy unavailable")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise unittest.SkipTest("MJPG encoder unavailable")
    for index in range(frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        for x, y in trajectories(index):
            cv2.circle(frame, (int(round(x)), int(round(y))), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


class MultiObjectTests(unittest.TestCase):
    def test_tracks_two_independent_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            video = _write_video(
                Path(directory) / "two.avi",
                lambda index: [(20.0 + 3.0 * index, 40.0), (123.0 + 3.0 * index, 80.0)],
            )
            outcome = track_bright_blobs_multi(video)
            self.assertEqual(len(outcome.tracks), 2)
            for track in outcome.tracks:
                self.assertEqual(len(track.points), 60)
                self.assertEqual(track.points[0].frame_index, 0)
                self.assertEqual(track.points[-1].frame_index, 59)
            heights = sorted(
                sum(point.y_px for point in track.points) / len(track.points)
                for track in outcome.tracks
            )
            self.assertAlmostEqual(heights[0], 40.0, delta=2.0)
            self.assertAlmostEqual(heights[1], 80.0, delta=2.0)

