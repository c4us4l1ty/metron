import csv
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from metron_video import (
    TrackingError,
    mask_logits_to_point,
    track_bright_blob,
    track_motion_blobs,
    track_sam2,
    track_template,
)


class VideoTrackingTests(unittest.TestCase):
    def test_sam2_mask_logits_are_reduced_to_a_provider_labeled_centroid(self):
        logits = np.full((1, 6, 8), -2.0, dtype=np.float32)
        logits[0, 1:4, 2:6] = 2.0
        point = mask_logits_to_point(7, 0.7, logits)
        self.assertEqual(point.frame_index, 7)
        self.assertEqual((point.x_px, point.y_px), (3.5, 2.0))
        self.assertEqual(point.match_score, 2.0)
        self.assertEqual(point.score_metric, "mean_positive_mask_logit")
        self.assertEqual(point.score_provider, "facebookresearch_sam2")
        self.assertIsNone(mask_logits_to_point(8, 0.8, np.full((1, 5, 5), -1.0)))

    def make_video(self, directory: str, centers=(30, 35, 40, 45, 50)) -> Path:
        path = Path(directory) / "moving-target.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 80)
        )
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG encoder unavailable")
        for center_x in centers:
            frame = np.zeros((80, 120, 3), dtype=np.uint8)
            if center_x is not None:
                cv2.circle(frame, (center_x, 35), 7, (20, 210, 245), -1)
                cv2.line(frame, (center_x - 3, 32), (center_x + 4, 32), (255, 255, 255), 2)
                cv2.circle(frame, (center_x + 2, 38), 1, (0, 0, 0), -1)
            writer.write(frame)
        writer.release()
        return path

    def test_tracks_initialized_template_and_writes_kernel_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_video(directory)
            result = track_template(video, (20, 25, 20, 20), search_radius=12)

        self.assertGreaterEqual(len(result.points), 4)
        self.assertEqual(result.source_id, "moving-target.avi")
        self.assertTrue(all(p.match_score >= 0.65 for p in result.points[1:]))
        xs = [point.x_px for point in result.points]
        self.assertTrue(all(later > earlier for earlier, later in zip(xs, xs[1:])))
        self.assertTrue(all(later > earlier for earlier, later in zip(
            [point.timestamp_s for point in result.points],
            [point.timestamp_s for point in result.points][1:],
        )))

        output = io.StringIO()
        result.write_csv(output)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), len(result.points))
        self.assertEqual(rows[0]["source_id"], "moving-target.avi")
        self.assertEqual(set(rows[0]), {
            "id", "source_id", "timestamp_s", "x_px", "y_px",
            "perception_score", "perception_score_metric", "perception_provider",
        })
        self.assertEqual(rows[0]["perception_score"], "")
        self.assertEqual(rows[1]["perception_score_metric"], "tm_ccoeff_normed")

    def test_rejects_missing_video_and_out_of_frame_box(self):
        with self.assertRaises(TrackingError):
            track_template("/no/such/video.avi", (0, 0, 10, 10))
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_video(directory)
            with self.assertRaisesRegex(TrackingError, "outside"):
                track_template(video, (110, 70, 20, 20))

    def test_sam2_adapter_runs_prompt_and_propagation_contract_with_fake_model(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        class FakePredictor:
            def __init__(self):
                self.box = None

            def init_state(self, **kwargs):
                return {"video_path": kwargs["video_path"]}

            def mask(self, center_x):
                logits = np.full((1, 80, 120), -1.0, dtype=np.float32)
                logits[0, 32:39, center_x - 3:center_x + 4] = 2.0
                return logits[None, ...]

            def add_new_points_or_box(self, state, **kwargs):
                self.box = kwargs["box"]
                return 0, [1], self.mask(30)

            def propagate_in_video(self, state):
                for frame_index, center_x in enumerate((30, 35, 40)):
                    yield frame_index, [1], self.mask(center_x)

        with tempfile.TemporaryDirectory() as directory:
            video = self.make_video(directory)
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"test-only fake checkpoint")
            fake_predictor = FakePredictor()
            fake_torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: False),
                inference_mode=nullcontext,
            )
            result = track_sam2(
                video,
                (20, 25, 20, 20),
                checkpoint=checkpoint,
                model_config="test-config",
                predictor=fake_predictor,
                torch_module=fake_torch,
            )
        self.assertEqual(fake_predictor.box.tolist(), [20.0, 25.0, 40.0, 45.0])
        self.assertEqual(len(result.points), 3)
        self.assertAlmostEqual(result.points[1].x_px, 35.0)
        self.assertEqual(result.points[1].score_provider, "facebookresearch_sam2")

    def test_reacquires_after_short_occlusion_with_expanded_search(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_video(directory, centers=(30, 35, None, None, 50, 55))
            result = track_template(
                video, (20, 25, 20, 20), search_radius=8, maximum_search_radius=40
            )
        self.assertEqual([point.frame_index for point in result.points], [0, 1, 4, 5])
        self.assertTrue(any("reacquired target after 2 missed frame(s)" in warning for warning in result.warnings))
        self.assertTrue(any("search_radius=32" in warning for warning in result.warnings))

    def test_rejects_bad_threshold_and_search_radius(self):
        with self.assertRaisesRegex(TrackingError, "search_radius"):
            track_template("missing.avi", (0, 0, 10, 10), search_radius=0)
        with self.assertRaisesRegex(TrackingError, "maximum_search_radius"):
            track_template("missing.avi", (0, 0, 10, 10), search_radius=16, maximum_search_radius=8)
        with self.assertRaisesRegex(TrackingError, "minimum_match_score"):
            track_template("missing.avi", (0, 0, 10, 10), minimum_match_score=2.0)

    def make_bright_video(self, directory: str, centers=(30, 35, 40, 45, 50)) -> Path:
        path = Path(directory) / "bright-target.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 80)
        )
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG encoder unavailable")
        for center_x in centers:
            frame = np.zeros((80, 120, 3), dtype=np.uint8)
            if center_x is not None:
                cv2.circle(frame, (center_x, 35), 6, (255, 255, 255), -1)
            writer.write(frame)
        writer.release()
        return path

    def test_bright_blob_tracks_white_circle_and_labels_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_bright_video(directory)
            result = track_bright_blob(video, min_area=20, min_fill=0.4)
        self.assertEqual([point.frame_index for point in result.points], [0, 1, 2, 3, 4])
        self.assertEqual([round(point.x_px) for point in result.points], [30, 35, 40, 45, 50])
        self.assertAlmostEqual(result.points[0].y_px, 35.0, delta=1.0)
        self.assertTrue(all(point.match_score >= 0.4 for point in result.points))
        self.assertEqual({point.score_metric for point in result.points}, {"bright_blob_fill_fraction"})
        self.assertEqual({point.score_provider for point in result.points}, {"opencv_bright_blob"})

    def test_bright_blob_region_excludes_bright_decoy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "decoy.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 80))
            if not writer.isOpened():
                self.skipTest("OpenCV MJPG encoder unavailable")
            for center_x in (30, 35, 40):
                frame = np.zeros((80, 120, 3), dtype=np.uint8)
                cv2.circle(frame, (110, 15), 8, (255, 255, 255), -1)
                cv2.circle(frame, (center_x, 35), 6, (255, 255, 255), -1)
                writer.write(frame)
            writer.release()
            result = track_bright_blob(path, region=(0.0, 0.0, 0.6, 1.0), min_area=20, min_fill=0.4)
        self.assertEqual([round(point.x_px) for point in result.points], [30, 35, 40])

    def make_motion_video(self, directory: str, frames=30, step=2) -> Path:
        path = Path(directory) / "moving-target-motion.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 80)
        )
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG encoder unavailable")
        background = np.full((80, 160, 3), 25, dtype=np.uint8)
        for index in range(frames):
            frame = background.copy()
            cv2.circle(frame, (20 + step * index, 35), 7, (240, 240, 240), -1)
            writer.write(frame)
        writer.release()
        return path

    def test_motion_provider_tracks_moving_blob_without_a_box(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_motion_video(directory)
            result = track_motion_blobs(video, min_area=20, min_fill=0.3)
        self.assertGreaterEqual(len(result.points), 15)
        xs = [point.x_px for point in result.points]
        self.assertTrue(all(later > earlier for earlier, later in zip(xs, xs[1:])))
        self.assertGreater(xs[-1] - xs[0], 20.0)
        self.assertTrue(all(point.match_score >= 0.3 for point in result.points))
        self.assertEqual({point.score_metric for point in result.points}, {"motion_blob_fill_fraction"})
        self.assertEqual({point.score_provider for point in result.points}, {"opencv_mog2_motion"})

    def test_motion_provider_finds_nothing_when_scene_is_static(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "static.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 80))
            if not writer.isOpened():
                self.skipTest("OpenCV MJPG encoder unavailable")
            for _ in range(10):
                frame = np.full((80, 120, 3), 25, dtype=np.uint8)
                cv2.circle(frame, (40, 35), 7, (240, 240, 240), -1)
                writer.write(frame)
            writer.release()
            with self.assertRaises(TrackingError):
                track_motion_blobs(path, min_area=20, min_fill=0.3)

    def test_motion_provider_rejects_bad_config(self):
        with self.assertRaisesRegex(TrackingError, "history"):
            track_motion_blobs("missing.avi", history=0)
        with self.assertRaisesRegex(TrackingError, "learning_rate"):
            track_motion_blobs("missing.avi", learning_rate=2.0)
        with self.assertRaisesRegex(TrackingError, "region"):
            track_motion_blobs("missing.avi", region=(0.5, 0.0, 0.2, 1.0))

    def test_bright_blob_omits_blank_frames_and_rejects_bad_config(self):
        with tempfile.TemporaryDirectory() as directory:
            video = self.make_bright_video(directory, centers=(30, None, 40))
            result = track_bright_blob(video, min_area=20, min_fill=0.4, on_missing="omit")
        self.assertEqual([point.frame_index for point in result.points], [0, 2])
        self.assertTrue(any("no plausible bright blob" in warning for warning in result.warnings))
        with self.assertRaisesRegex(TrackingError, "min_area"):
            track_bright_blob(video, min_area=0)
        with self.assertRaisesRegex(TrackingError, "region"):
            track_bright_blob(video, region=(0.5, 0.0, 0.2, 1.0))


if __name__ == "__main__":
    unittest.main()
