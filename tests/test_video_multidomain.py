"""Multi-domain Video Lab tests: particle tracking, photometry, diffusion."""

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

import numpy as np

from metron_domains import DomainError, analyze_domain, validate_domain_result
from metron_pipeline.video_lab import analyze_video_lab

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


def _write_particles(path: Path, frames: int = 36, width: int = 200, height: int = 160):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (width, height))
    if not writer.isOpened():
        return False
    rng = np.random.default_rng(7)
    positions = np.array([[40.0, 40.0], [80.0, 100.0], [130.0, 50.0], [160.0, 120.0]])
    velocities = np.array([[1.5, 0.4], [-0.7, 1.1], [0.3, -0.8], [0.9, 0.2]])
    for _ in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for x, y in positions:
            cv2.circle(frame, (int(round(x)), int(round(y))), 3, (230, 230, 230), -1)
        writer.write(frame)
        positions = positions + velocities + rng.normal(0.0, 1.2, size=positions.shape)
        positions[:, 0] = np.clip(positions[:, 0], 6, width - 6)
        positions[:, 1] = np.clip(positions[:, 1], 6, height - 6)
    writer.release()
    return True


def _write_periodic_led(path: Path, frames: int = 80, width: int = 160, height: int = 120, fps: float = 20.0):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    for index in range(frames):
        t = index / fps
        frame = np.full((height, width, 3), 20, dtype=np.uint8)
        value = int(180 + 60 * math.sin(2.0 * math.pi * t / 1.0))
        cv2.circle(frame, (80, 60), 12, (value, value, value), -1)
        writer.write(frame)
    writer.release()
    return True


class DiffusionDomainTests(unittest.TestCase):
    def test_diffusion_recovers_exact_brownian_coefficient(self):
        lags = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
        diffusion = 0.42
        msd = [4.0 * diffusion * lag for lag in lags]
        result = analyze_domain(
            "physics", "diffusion",
            input_spec={"type": "series", "x": lags, "y": msd},
            parameters={"dimension": 2, "x_label": "s", "y_label": "um2"},
            analysis_id="diffusion-exact",
        )
        self.assertTrue(validate_domain_result(result))
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measured["diffusion-coefficient"]["value"][0], diffusion, places=5)
        self.assertAlmostEqual(measured["anomalous-exponent"]["value"][0], 1.0, places=5)
        self.assertAlmostEqual(measured["msd-fit-r-squared"]["value"][0], 1.0, places=5)
        self.assertEqual(measured["diffusion-coefficient"]["unit"], "um2/s")

    def test_diffusion_detects_subdiffusion_and_rejects_bad_input(self):
        lags = [0.1, 0.2, 0.4, 0.8, 1.6]
        msd = [0.8 * (lag ** 0.5) for lag in lags]
        result = analyze_domain(
            "physics", "diffusion",
            input_spec={"type": "series", "x": lags, "y": msd},
            analysis_id="subdiff",
        )
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measured["anomalous-exponent"]["value"][0], 0.5, places=5)
        self.assertTrue(any("subdiffusive" in warning for warning in result["warnings"]))
        with self.assertRaises(DomainError):
            analyze_domain(
                "physics", "diffusion",
                input_spec={"type": "series", "x": [0, 1, 2, 3], "y": [1, 2, 3, 4]},
                analysis_id="bad-lag",
            )
        with self.assertRaises(DomainError):
            analyze_domain(
                "physics", "diffusion",
                input_spec={"type": "series", "x": [1, 2, 3, 4], "y": [1, -2, 3, 4]},
                analysis_id="bad-msd",
            )


class MultiDomainVideoLabTests(unittest.TestCase):
    def test_particle_mode_detects_tracks_and_computes_msd(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "particles.avi"
            if not _write_particles(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(video, mode="particles", analysis_id="particles-lab")
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["mode"], "particles")
        self.assertEqual(len(result["tracks"]), 4)
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measured["particle-count"]["value"], 4)
        self.assertIn("diffusion-coefficient", measured)
        self.assertIn("anomalous-exponent", measured)
        self.assertIn("physics_diffusion", result["domain_results"])
        self.assertIn("msd", {chart["id"] for chart in result["charts"]})
        self.assertGreaterEqual(len(result["tracks"][0]["points"]), 20)
        self.assertTrue(any("MSD" in item for item in result["limitations"]))

    def test_particle_mode_accepts_roi_and_scale(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "particles.avi"
            if not _write_particles(video):
                self.skipTest("MJPG encoder unavailable")
            # Restrict ROI to the left half: only the two left particles.
            result = analyze_video_lab(
                video,
                (0, 0, 110, 160),
                mode="particles",
                calibration={
                    "reference_px": 100.0,
                    "reference_m": 0.001,
                    "origin_x": 0.0,
                    "origin_y": 0.0,
                },
                analysis_id="particles-roi",
            )
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measured["particle-count"]["value"], 2)
        self.assertEqual(result["provenance"]["length_unit"], "m")
        self.assertIn("m/s", measured["mean-speed"]["unit"])
        self.assertEqual(measured["diffusion-coefficient"]["unit"], "m²/s")

    def test_photometry_mode_recovers_periodic_signal(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "led.avi"
            if not _write_periodic_led(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(video, (68, 48, 24, 24), mode="photometry", analysis_id="led-lab")
        json.dumps(result, allow_nan=False)
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measured["period"]["value"], 1.0, delta=0.02)
        self.assertGreater(measured["relative-variability"]["value"], 10.0)
        self.assertGreater(measured["periodicity-r2"]["value"], 0.9)
        self.assertIn("astronomy_periodicity", result["domain_results"])
        self.assertIn("lightcurve", {chart["id"] for chart in result["charts"]})
        self.assertTrue(any("calibrated" in item for item in result["limitations"]))

    def test_video_lab_api_exposes_particles_photometry(self):
        if TestClient is None:
            self.skipTest("fastapi/httpx not installed")
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_api.app import create_app

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(
                os.environ,
                {
                    "METRON_DATA_DIR": directory,
                    "METRON_JOBS_DIR": str(Path(directory) / "jobs"),
                },
            ):
                app = create_app()
                client = TestClient(app, raise_server_exceptions=False)
                try:
                    particles_path = Path(directory) / "particles.avi"
                    if not _write_particles(particles_path):
                        self.skipTest("MJPG encoder unavailable")
                    uploaded = client.post(
                        "/v1/videos",
                        files={"file": ("particles.avi", io.BytesIO(particles_path.read_bytes()), "video/x-msvideo")},
                    )
                    self.assertEqual(uploaded.status_code, 201, uploaded.text)
                    video_id = uploaded.json()["video_id"]
                    created = client.post(
                        "/v1/lab/jobs",
                        json={
                            "video_id": video_id,
                            "mode": "particles",
                            "parameters": {"max_blobs": 20, "min_points": 4},
                        },
                    )
                    self.assertEqual(created.status_code, 202, created.text)
                    job_id = created.json()["id"]
                    for _ in range(300):
                        current = client.get(f"/v1/lab/jobs/{job_id}").json()
                        if current["status"] in ("succeeded", "failed"):
                            break
                        time.sleep(0.025)
                    self.assertEqual(current["status"], "succeeded", current)
                    body = client.get(f"/v1/lab/jobs/{job_id}/result").json()
                    self.assertEqual(body["mode"], "particles")
                    self.assertEqual(body["selection"]["roi_selected"], False)
                    self.assertGreaterEqual(body["measurements"][0]["value"], 1)

                    missing_bbox = client.post(
                        "/v1/lab/jobs",
                        json={"video_id": video_id, "mode": "photometry"},
                    )
                    self.assertEqual(missing_bbox.status_code, 422)
                finally:
                    app.state.world_store.close()


if __name__ == "__main__":
    unittest.main()
