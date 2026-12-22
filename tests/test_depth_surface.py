"""End-to-end test of the conditioned monocular depth surface.

The MiDaS ONNX model is not bundled in git (and cannot be downloaded in
offline environments), so the depth *model* is mocked while the real
sampling, conditioning, mapping and unprojection code paths run against a
synthetic video. This pins the visual-quality contract: bounded depth
range (no infinite flat background slab), no NaNs, no single-cell spikes,
and a full rows×cols textured surface.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - core dependency
    cv2 = None


def _write_clip(path: Path, *, width: int = 320, height: int = 240, frames: int = 24) -> bool:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (width, height))
    if not writer.isOpened():
        return False
    background = np.full((height, width, 3), 40, np.uint8)
    for gy in range(16, height, 24):
        for gx in range(16, width, 24):
            cv2.rectangle(background, (gx, gy), (gx + 10, gy + 10), (90, 100, 110), -1)
    for index in range(frames):
        frame = background.copy()
        cv2.circle(frame, (40 + index * 8, height // 2), 10, (60, 220, 240), -1)
        writer.write(frame)
    writer.release()
    return True


@unittest.skipIf(cv2 is None, "OpenCV unavailable")
class DepthSurfaceTests(unittest.TestCase):
    def test_conditioned_surface_is_bounded_and_spike_free(self):
        from metron_3d import _depth_scene_reconstruction

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.avi"
            if not _write_clip(video):
                self.skipTest("MJPG encoder unavailable")

            def fake_inverse_depth(frame: np.ndarray) -> np.ndarray:
                height, width = frame.shape[:2]
                gradient = np.linspace(0.1, 0.9, width, dtype=np.float32)[None, :]
                gradient = np.repeat(gradient, height, axis=0)
                noise = np.random.default_rng(7).normal(0.0, 0.02, gradient.shape)
                return np.clip(gradient + noise.astype(np.float32), 0.0, 1.0)

            observations = [
                {"timestamp_s": 0.2, "u": 0.4, "v": 0.5, "normalized": True},
                {"timestamp_s": 0.8, "u": 0.6, "v": 0.5, "normalized": True},
            ]
            with mock.patch("metron_3d.find_depth_model", return_value=Path("/dev/null")), \
                    mock.patch("metron_3d.estimate_inverse_depth", side_effect=fake_inverse_depth):
                payload = _depth_scene_reconstruction(
                    video, [0.15, 0.35, 0.55, 0.75], observations
                )

        self.assertIsNotNone(payload, "depth reconstruction should succeed with the mocked model")
        self.assertEqual(payload["provider"], "midas_depth_cpu")
        surface = payload["surface"]
        rows, cols = surface["rows"], surface["cols"]
        self.assertGreater(rows, 4)
        self.assertGreater(cols, 4)
        points = np.asarray(surface["points"], dtype=np.float64)
        self.assertEqual(points.shape, (rows * cols, 3))
        self.assertTrue(np.isfinite(points).all())

        # The old hard-clipped depth field stretched the background into an
        # infinite flat slab; the conditioned field must stay bounded.
        z = points[:, 2]
        self.assertGreaterEqual(float(z.min()), 0.05)
        self.assertLessEqual(float(z.max()), 8.5)

        # No single-cell spikes: adjacent cells on the smooth gradient must
        # not jump by more than a small tolerance.
        grid = z.reshape(rows, cols)
        step = max(
            float(np.percentile(np.abs(np.diff(grid, axis=1)), 99.5)),
            float(np.percentile(np.abs(np.diff(grid, axis=0)), 99.5)),
        )
        self.assertLess(step, 0.5, "surface grid contains spike discontinuities")

        self.assertEqual(len(surface["colors"]), rows * cols)
        trajectory = payload["object_trajectory"]
        self.assertEqual(len(trajectory), 2)
        self.assertTrue(all(item["position"] is not None for item in trajectory))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
