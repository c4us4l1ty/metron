"""Video Lab: selected region tracking and motion/growth/colour science."""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from metron_pipeline.video_lab import analyze_video_lab
from metron_video import track_selected_region

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


def _write_leaf_video(path: Path, frames: int = 60, width: int = 320, height: int = 240, fps: float = 4.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    for index in range(frames):
        t = index / fps
        frame = np.full((height, width, 3), (225, 230, 235), dtype=np.uint8)
        radius = 10.0 * math.exp(0.04 * t)
        center = (160, 120)
        cv2.ellipse(frame, center, (int(radius * 1.5), int(radius)), 30, 0, 360, (35, 110, 45), -1)
        cv2.line(frame, center, (center[0] + int(radius * 1.4), center[1] - 10), (25, 85, 35), 2)
        writer.write(frame)
    writer.release()
    return True


def _write_bouncing_ball(path: Path, frames: int = 60, width: int = 160, height: int = 120, fps: float = 20.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    gravity = 600.0
    floor = 100.0
    apex = 27.0
    rebound = math.sqrt(2.0 * gravity * apex)
    period = 2.0 * rebound / gravity
    for index in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        elapsed = ((index / fps) % period)
        y = floor - rebound * elapsed + 0.5 * gravity * elapsed * elapsed
        cv2.circle(frame, (80, int(round(y))), 8, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return True


def _write_color_fade(path: Path, frames: int = 40, width: int = 200, height: int = 160, fps: float = 5.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    for index in range(frames):
        t = index / fps
        factor = math.exp(-0.06 * t)
        frame = np.full((height, width, 3), (240, 240, 240), dtype=np.uint8)
        color = (int(30 * factor), int(40 + 70 * factor), int(210 * factor))
        cv2.rectangle(frame, (70, 45), (130, 115), color, -1)
        writer.write(frame)
    writer.release()
    return True


class VideoLabTests(unittest.TestCase):
    def test_region_tracker_segments_growing_leaf_area_accurately(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "leaf.avi"
            if not _write_leaf_video(video):
                self.skipTest("MJPG encoder unavailable")
            track = track_selected_region(video, (145, 100, 30, 40), mode="growth")
        self.assertEqual(track.failure_status, "ok")
        self.assertEqual(len(track.samples), 60)
        self.assertEqual(track.coverage, 1.0)
        # The true growing ellipse area at t=0 is ~471 px² and ~2288 px² at
        # t=14.75s; segmentation should track the projected area within ~15%.
        first_area = track.samples[0].area_px
        last_area = track.samples[-1].area_px
        last_t = track.samples[-1].timestamp_s
        true_last = 1.5 * math.pi * (10.0 * math.exp(0.04 * last_t)) ** 2
        self.assertLess(abs(first_area - 471.0) / 471.0, 0.2)
        self.assertLess(abs(last_area - true_last) / true_last, 0.15)
        self.assertAlmostEqual(track.samples[0].x_px, 160.0, delta=3.0)
        self.assertAlmostEqual(track.samples[-1].x_px, 160.0, delta=3.0)
        self.assertTrue(all(sample.area_px > 0.0 for sample in track.samples))

    def test_video_lab_motion_recovers_velocity_acceleration_momentum_and_gravity(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ball.avi"
            if not _write_bouncing_ball(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(
                video,
                (72, 92, 16, 16),
                mode="motion",
                analysis_id="lab-motion",
                mass_kg=0.5,
            )
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["result_kind"], "video_lab")
        self.assertEqual(result["mode"], "motion")
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertGreater(measured["peak-speed"]["value"], 100.0)
        self.assertGreater(measured["peak-acceleration"]["value"], 100.0)
        # Momentum follows p = m * speed with the supplied mass.
        self.assertAlmostEqual(
            measured["peak-momentum"]["value"],
            0.5 * measured["peak-speed"]["value"],
            places=6,
        )
        self.assertIn("Kg", measured["peak-momentum"]["unit"].title())
        if "gravity" in measured:
            self.assertAlmostEqual(measured["gravity"]["value"], 600.0, delta=150.0)
        chart_ids = {chart["id"] for chart in result["charts"]}
        self.assertTrue({"speed", "acceleration", "momentum"}.issubset(chart_ids))
        series_ids = {series["id"] for series in result["series"]}
        self.assertIn("speed", series_ids)
        self.assertIn("acceleration", series_ids)
        self.assertIn("momentum", series_ids)
        self.assertGreaterEqual(len(result["path"]), 40)
        self.assertEqual(result["provenance"]["mass_kg"], 0.5)

    def test_video_lab_motion_calibration_converts_units(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ball.avi"
            if not _write_bouncing_ball(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(
                video,
                (72, 92, 16, 16),
                mode="motion",
                calibration={
                    "reference_px": 100.0,
                    "reference_m": 1.0,
                    "origin_x": 0.0,
                    "origin_y": 0.0,
                },
                mass_kg=1.0,
            )
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measured["peak-speed"]["unit"], "m/s")
        self.assertEqual(measured["peak-acceleration"]["unit"], "m/s²")
        if "gravity" in measured:
            self.assertEqual(measured["gravity"]["unit"], "m/s²")
            self.assertAlmostEqual(measured["gravity"]["value"], 6.0, delta=1.5)
        self.assertIn("kg·m/s", measured["peak-momentum"]["unit"])
        self.assertEqual(result["provenance"]["length_unit"], "m")

    def test_video_lab_growth_recovers_exponential_rate_and_doubling_time(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "leaf.avi"
            if not _write_leaf_video(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(video, (145, 100, 30, 40), mode="growth", analysis_id="lab-growth")
        json.dumps(result, allow_nan=False)
        measured = {item["id"]: item for item in result["measurements"]}
        # Radius grows exp(0.04 t), so projected area grows exp(0.08 t).
        self.assertAlmostEqual(measured["growth-rate"]["value"], 0.08, delta=0.02)
        self.assertAlmostEqual(
            measured["doubling-time"]["value"], math.log(2.0) / 0.08, delta=2.5
        )
        self.assertGreater(measured["area-change"]["value"], 100.0)
        self.assertIn("biology_growth", result["domain_results"])
        chart_ids = {chart["id"] for chart in result["charts"]}
        self.assertIn("area", chart_ids)
        series_ids = {series["id"] for series in result["series"]}
        self.assertTrue({"area", "width", "height", "red", "green", "blue"}.issubset(series_ids))

    def test_video_lab_color_tracks_colour_change(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "fade.avi"
            if not _write_color_fade(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(video, (65, 40, 70, 80), mode="color", analysis_id="lab-color")
        json.dumps(result, allow_nan=False)
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertGreater(measured["delta-e-max"]["value"], 10.0)
        self.assertLess(measured["brightness-change"]["value"], 0.0)
        chart_ids = {chart["id"] for chart in result["charts"]}
        self.assertIn("delta-e", chart_ids)
        self.assertTrue(any("not a calibrated absorbance" in item for item in result["limitations"]))


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class VideoLabApiTests(unittest.TestCase):
    def setUp(self):
        from metron_api.app import create_app
        from metron_api.jobs import JobStore

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {
                "METRON_DATA_DIR": self.temp.name,
                "METRON_JOBS_DIR": str(Path(self.temp.name) / "jobs"),
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = JobStore(Path(self.temp.name) / "jobs")
        self.app = create_app(store=self.store)
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.addCleanup(self.app.state.world_store.close)

    def _upload(self, path: Path) -> dict:
        response = self.client.post(
            "/v1/videos",
            files={"file": (path.name, io.BytesIO(path.read_bytes()), "video/x-msvideo")},
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def _run_lab_job(self, payload):
        created = self.client.post("/v1/lab/jobs", json=payload)
        self.assertEqual(created.status_code, 202, created.text)
        job_id = created.json()["id"]
        for _ in range(300):
            current = self.client.get(f"/v1/lab/jobs/{job_id}").json()
            if current["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.025)
        self.assertEqual(current["status"], "succeeded", current)
        return self.client.get(f"/v1/lab/jobs/{job_id}/result").json()

    def test_lab_job_tracks_selected_leaf_and_reports_growth(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "leaf.avi"
        if not _write_leaf_video(path):
            self.skipTest("MJPG encoder unavailable")
        video = self._upload(path)
        body = self._run_lab_job({
            "analysis_id": "api-leaf",
            "video_id": video["video_id"],
            "bbox": [145, 100, 30, 40],
            "mode": "growth",
        })
        self.assertEqual(body["analysis_id"], "api-leaf")
        self.assertEqual(body["mode"], "growth")
        self.assertEqual(body["video_id"], video["video_id"])
        measured = {item["id"]: item for item in body["measurements"]}
        self.assertAlmostEqual(measured["growth-rate"]["value"], 0.08, delta=0.02)
        self.assertEqual(body["tracking"]["status"], "ok")
        self.assertEqual(body["tracking"]["provider"], "metron_region_tracker")

    def test_lab_job_motion_with_pixels_per_meter_and_mass(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "ball.avi"
        if not _write_bouncing_ball(path):
            self.skipTest("MJPG encoder unavailable")
        video = self._upload(path)
        body = self._run_lab_job({
            "video_id": video["video_id"],
            "bbox": [72, 92, 16, 16],
            "mode": "motion",
            "mass_kg": 2.0,
            "pixels_per_meter": 100.0,
        })
        measured = {item["id"]: item for item in body["measurements"]}
        self.assertEqual(measured["peak-speed"]["unit"], "m/s")
        self.assertEqual(measured["peak-momentum"]["unit"], "kg\u00b7m/s")
        self.assertIn("kg", measured["peak-momentum"]["note"].lower())

    def test_lab_job_rejects_bad_inputs(self):
        response = self.client.post("/v1/lab/jobs", json={"video_id": "missing", "bbox": [1, 2, 3, 4]})
        self.assertEqual(response.status_code, 404)
        path = Path(self.temp.name) / "leaf.avi"
        if _write_leaf_video(path, frames=10):
            video = self._upload(path)
            bad_bbox = self.client.post(
                "/v1/lab/jobs",
                json={"video_id": video["video_id"], "bbox": [1, 2], "mode": "growth"},
            )
            self.assertEqual(bad_bbox.status_code, 422)
            bad_mode = self.client.post(
                "/v1/lab/jobs",
                json={"video_id": video["video_id"], "bbox": [145, 100, 30, 40], "mode": "nope"},
            )
            self.assertEqual(bad_mode.status_code, 422)
            bad_mass = self.client.post(
                "/v1/lab/jobs",
                json={"video_id": video["video_id"], "bbox": [145, 100, 30, 40], "mass_kg": -1},
            )
            self.assertEqual(bad_mass.status_code, 422)
            bad_ppm = self.client.post(
                "/v1/lab/jobs",
                json={"video_id": video["video_id"], "bbox": [145, 100, 30, 40], "pixels_per_meter": 0},
            )
            self.assertEqual(bad_ppm.status_code, 422)


if __name__ == "__main__":
    unittest.main()
