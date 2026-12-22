"""API contract tests. FastAPI-dependent tests skip when the extra is absent."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - extra not installed
    TestClient = None

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        from metron_api.app import create_app
        from metron_api.jobs import JobStore

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {"METRON_DATA_DIR": self.temp.name, "METRON_JOBS_DIR": str(Path(self.temp.name) / "jobs")},
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = JobStore(Path(self.temp.name) / "jobs")
        self.app = create_app(store=self.store)
        self.client = TestClient(self.app)

    def sample_csv(self):
        return (
            "id,source_id,timestamp_s,x_px,y_px,perception_score,perception_score_metric,perception_provider\n"
            "f0,clip,0.0,20.30,60.40,,,\n"
            "f1,clip,0.1,24.20,85.35,0.93,tm_ccoeff_normed,opencv_template_matching\n"
            "f2,clip,0.2,29.30,112.00,0.95,tm_ccoeff_normed,opencv_template_matching\n"
            "f3,clip,0.3,33.20,140.35,0.92,tm_ccoeff_normed,opencv_template_matching\n"
            "f4,clip,0.4,38.30,168.60,0.94,tm_ccoeff_normed,opencv_template_matching\n"
            "f5,clip,0.5,42.20,198.55,0.91,tm_ccoeff_normed,opencv_template_matching\n"
            "f6,clip,0.6,47.30,230.20,0.90,tm_ccoeff_normed,opencv_template_matching\n"
            "f7,clip,0.7,51.20,261.75,0.89,tm_ccoeff_normed,opencv_template_matching\n"
            "f8,clip,0.8,56.30,245.30,0.87,tm_ccoeff_normed,opencv_template_matching\n"
            "f9,clip,0.9,60.20,230.55,0.91,tm_ccoeff_normed,opencv_template_matching\n"
            "f10,clip,1.0,65.30,215.70,0.90,tm_ccoeff_normed,opencv_template_matching\n"
            "f11,clip,1.1,69.20,202.55,0.92,tm_ccoeff_normed,opencv_template_matching\n"
            "f12,clip,1.2,74.30,191.10,0.88,tm_ccoeff_normed,opencv_template_matching\n"
            "f13,clip,1.3,78.20,179.55,0.90,tm_ccoeff_normed,opencv_template_matching\n"
            "f14,clip,1.4,83.30,169.70,0.86,tm_ccoeff_normed,opencv_template_matching\n"
        )

    def test_health_reports_schema_and_kernel_backend(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["schema_version"], 3)
        self.assertIn(body["kernel_backend"], ("rust", "python_fallback"))

    def test_synchronous_csv_analysis_returns_valid_v3_result(self):
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "api-demo",
            "input": {"type": "csv", "csv_text": self.sample_csv()},
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["analysis_id"], "api-demo")
        self.assertEqual(body["schema_version"], 3)
        self.assertEqual(body["result"]["schema_version"], 3)
        self.assertEqual(body["summary"]["observation_count"], 15)
        measurements = {item["id"]: item for item in body["result"]["world_model"]["measurements"]}
        self.assertIn("trajectory-velocity-fit", measurements)
        self.assertIn("quadratic-acceleration", measurements)
        self.assertIn("bounce-velocity-change", measurements)
        self.assertEqual(measurements["bounce-velocity-change"]["event_status"], "confirmed")
        backend = body["progress"]["kernel_backend"]
        if backend == "python_fallback":
            self.assertTrue(any("measurement kernel ran on the" in warning for warning in body["warnings"]))
        else:
            self.assertEqual(backend, "rust")
        events = body["result"]["world_model"]["event_hypotheses"]
        self.assertEqual(events[0]["event_type"], "bounce")
        self.assertEqual(events[0]["event_status"], "confirmed")
        # Schema conformance when jsonschema is available.
        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            return
        schema = json.loads((ROOT / "docs/schemas/metron-result-v3.schema.json").read_text())
        Draft202012Validator(schema).validate(body["result"])

    def test_calibrated_analysis_reports_metric_units_and_calibration(self):
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "calibrated",
            "input": {"type": "csv", "csv_text": self.sample_csv()},
            "calibration": {"reference_px": 100, "reference_m": 0.5, "origin_x": 0, "origin_y": 0},
        })
        self.assertEqual(response.status_code, 200, response.text)
        world = response.json()["result"]["world_model"]
        self.assertEqual(world["calibrations"][0]["meters_per_pixel"], 0.005)
        velocity = world["measurements"][0]
        self.assertEqual(velocity["status"], "calibrated_estimate")
        self.assertEqual(velocity["unit"], "m/s")
        self.assertIn("user-scale-reference", velocity["evidence_ids"])
        quadratic = next(item for item in world["measurements"] if item["id"] == "quadratic-acceleration")
        self.assertEqual(quadratic["unit"], "m/s^2")
        self.assertEqual(quadratic["status"], "calibrated_estimate")
        bounce = next(item for item in world["measurements"] if item["id"] == "bounce-velocity-change")
        self.assertEqual(bounce["unit"], "m/s")
        self.assertEqual(bounce["status"], "calibrated_estimate")

    def test_inline_observations_input_is_accepted(self):
        observations = [
            {"id": f"p{i}", "source_id": "inline", "timestamp_s": i * 0.1,
             "coordinates": [10 + 5 * i, 20 + 2 * i]}
            for i in range(6)
        ]
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "inline",
            "input": {"type": "observations", "observations": observations},
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["summary"]["observation_count"], 6)
        velocity = body["result"]["world_model"]["measurements"][0]
        self.assertAlmostEqual(velocity["value"][0], 50.0, places=6)
        self.assertAlmostEqual(velocity["value"][1], 20.0, places=6)

    def test_invalid_requests_return_structured_errors(self):
        response = self.client.post("/v1/analyses", json={"analysis_id": "x", "input": {"type": "csv", "csv_text": "bad"}})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "analysis_error")

        response = self.client.post("/v1/analyses", json={"analysis_id": "x", "input": "not-an-object"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "analysis_error")

        response = self.client.post("/v1/analyses", json={
            "analysis_id": "x",
            "input": {"type": "csv", "csv_text": self.sample_csv()},
            "calibration": {"reference_px": 100},
        })
        self.assertEqual(response.status_code, 422)
        self.assertIn("calibration", response.json()["error"]["message"])


    def test_video_upload_probe_and_tracking_analysis(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "moving-target.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 100))
        if not writer.isOpened():
            self.skipTest("MJPG encoder unavailable")
        for index in range(12):
            frame = np.zeros((100, 160, 3), dtype=np.uint8)
            center_x = 30 + index * 4
            cv2.circle(frame, (center_x, 50), 8, (20, 210, 245), -1)
            cv2.line(frame, (center_x - 3, 47), (center_x + 4, 47), (255, 255, 255), 2)
            cv2.circle(frame, (center_x + 2, 53), 1, (0, 0, 0), -1)
            writer.write(frame)
        writer.release()
        upload = self.client.post(
            "/v1/videos",
            files={"file": ("moving-target.avi", io.BytesIO(path.read_bytes()), "video/x-msvideo")},
        )
        self.assertEqual(upload.status_code, 201, upload.text)
        video = upload.json()
        self.assertEqual(video["width"], 160)
        self.assertEqual(video["height"], 100)
        self.assertAlmostEqual(video["fps"], 10.0, places=3)
        self.assertTrue(video["decodable"])
        self.assertEqual(self.client.get(f"/v1/videos/{video['video_id']}").status_code, 200)

        for method in ("template", "optical_flow"):
            response = self.client.post("/v1/analyses", json={
                "analysis_id": f"video-{method}",
                "input": {
                    "type": "video",
                    "video_id": video["video_id"],
                    "bbox": [22, 42, 16, 16],
                    "method": method,
                    "tracking": {"search_radius": 16},
                },
            })
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertGreaterEqual(body["summary"]["observation_count"], 10)
            tracking = body["progress"]["tracking"]
            self.assertEqual(tracking["method"], method)
            self.assertEqual(tracking["point_count"], body["summary"]["observation_count"])
            observations = body["result"]["world_model"]["observations"]
            provider = "opencv_template_matching" if method == "template" else "opencv_lucas_kanade_flow"
            self.assertEqual(observations[1]["perception_score"]["provider"], provider)
            velocity = body["result"]["world_model"]["measurements"][0]
            self.assertGreater(velocity["value"][0], 0.0)

    def test_video_analysis_accepts_bright_blob_method_without_bbox(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "bright-target.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 100))
        if not writer.isOpened():
            self.skipTest("MJPG encoder unavailable")
        for index in range(12):
            frame = np.zeros((100, 160, 3), dtype=np.uint8)
            cv2.circle(frame, (40 + index * 4, 50), 8, (255, 255, 255), -1)
            writer.write(frame)
        writer.release()
        upload = self.client.post(
            "/v1/videos",
            files={"file": ("bright-target.avi", io.BytesIO(path.read_bytes()), "video/x-msvideo")},
        )
        self.assertEqual(upload.status_code, 201, upload.text)
        video = upload.json()
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "video-bright-blob",
            "input": {
                "type": "video",
                "video_id": video["video_id"],
                "method": "bright_blob",
                "region": [0.0, 0.0, 1.0, 1.0],
                "tracking": {"min_area": 20},
            },
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["progress"]["tracking"]["method"], "bright_blob")
        observations = body["result"]["world_model"]["observations"]
        self.assertEqual(observations[0]["perception_score"]["provider"], "opencv_bright_blob")
        self.assertEqual(observations[0]["perception_score"]["metric"], "bright_blob_fill_fraction")
        missing_bbox = self.client.post("/v1/analyses", json={
            "analysis_id": "video-template-no-bbox",
            "input": {"type": "video", "video_id": video["video_id"], "method": "template"},
        })
        self.assertEqual(missing_bbox.status_code, 422)
        self.assertEqual(missing_bbox.json()["error"]["code"], "analysis_error")

    def test_video_analysis_accepts_motion_method_without_bbox(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "moving-motion.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (240, 100))
        if not writer.isOpened():
            self.skipTest("MJPG encoder unavailable")
        background = np.full((100, 240, 3), 25, dtype=np.uint8)
        for index in range(30):
            frame = background.copy()
            cv2.circle(frame, (20 + 2 * index, 50), 8, (240, 240, 240), -1)
            writer.write(frame)
        writer.release()
        upload = self.client.post(
            "/v1/videos",
            files={"file": ("moving-motion.avi", io.BytesIO(path.read_bytes()), "video/x-msvideo")},
        )
        self.assertEqual(upload.status_code, 201, upload.text)
        video = upload.json()
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "video-motion",
            "input": {"type": "video", "video_id": video["video_id"], "method": "motion"},
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["progress"]["tracking"]["method"], "motion")
        observations = body["result"]["world_model"]["observations"]
        self.assertEqual(observations[0]["perception_score"]["provider"], "opencv_mog2_motion")
        self.assertGreater(len(observations), 10)

    def test_upload_rejects_non_video_and_empty_payloads(self):
        response = self.client.post(
            "/v1/videos",
            files={"file": ("notes.txt", io.BytesIO(b"not a video"), "text/plain")},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "undecodable_video")
        response = self.client.post(
            "/v1/videos",
            files={"file": ("empty.avi", io.BytesIO(b""), "video/x-msvideo")},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "empty_upload")


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class AuthTests(unittest.TestCase):
    def test_api_key_is_enforced_on_v1_routes_when_configured(self):
        from metron_api.app import create_app
        from metron_api.jobs import JobStore

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(os.environ, {"METRON_API_KEY": "secret-key", "METRON_DATA_DIR": directory}):
                client = TestClient(create_app(store=JobStore(Path(directory) / "jobs")))
                self.assertEqual(client.get("/health").status_code, 200)
                denied = client.post("/v1/analyses", json={})
                self.assertEqual(denied.status_code, 401)
                self.assertEqual(denied.json()["error"]["code"], "unauthorized")
                allowed = client.post(
                    "/v1/analyses",
                    headers={"X-API-Key": "secret-key"},
                    json={
                        "analysis_id": "auth",
                        "input": {
                            "type": "csv",
                            "csv_text": "id,source_id,timestamp_s,x_px,y_px\na,clip,0,0,0\nb,clip,1,1,1\n",
                        },
                    },
                )
                self.assertEqual(allowed.status_code, 200)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class WorldViewAndChannelTests(unittest.TestCase):
    def setUp(self):
        from metron_api.app import create_app
        from metron_api.jobs import JobStore

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {"METRON_DATA_DIR": self.temp.name, "METRON_JOBS_DIR": str(Path(self.temp.name) / "jobs")},
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.app = create_app(store=JobStore(Path(self.temp.name) / "jobs"))
        self.client = TestClient(self.app)

    def bounce_csv(self):
        rows = ["id,source_id,timestamp_s,x_px,y_px"]
        for index in range(15):
            timestamp = round(index * 0.1, 3)
            if timestamp <= 0.7:
                x = 20 + 45 * timestamp
                y = 60 + 250 * timestamp + 0.5 * 110 * timestamp ** 2
            else:
                elapsed = timestamp - 0.7
                x = 20 + 45 * timestamp
                y = 60 + 250 * 0.7 + 0.5 * 110 * 0.49 - 170 * elapsed + 0.5 * 110 * elapsed ** 2
            rows.append(f"frame-{index},clip,{timestamp},{x:.4f},{y:.4f}")
        return "\n".join(rows) + "\n"

    def test_sensor_channel_alignment_is_reported_and_warned(self):
        series = [
            {"timestamp_s": round(index * 0.1, 3), "value": index * 2.0}
            for index in range(15)
        ]
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "aligned",
            "input": {"type": "csv", "csv_text": self.bounce_csv()},
            "align_channel": {"name": "accelerometer", "series": series, "max_skew_s": 0.05},
        })
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        alignment = body["result"]["channel_alignment"]
        self.assertEqual(alignment["name"], "accelerometer")
        self.assertEqual(alignment["matched_samples"], 15)
        self.assertEqual(alignment["unmatched_track_samples"], 0)
        self.assertLessEqual(alignment["max_skew_s"], 0.05)
        self.assertEqual(len(alignment["matched_pairs"]), 15)
        # An aligned envelope must still satisfy the v3 result schema:
        # channel_alignment is a sanctioned optional top-level field, not a
        # contract violation hidden from the schema tests.
        try:
            from jsonschema import Draft202012Validator
        except ImportError:  # pragma: no cover - dev extra absent
            pass
        else:
            schema = json.loads((ROOT / "docs/schemas/metron-result-v3.schema.json").read_text())
            Draft202012Validator(schema).validate(body["result"])

        misaligned = self.client.post("/v1/analyses", json={
            "analysis_id": "misaligned",
            "input": {"type": "csv", "csv_text": self.bounce_csv()},
            "align_channel": {
                "name": "late-sensor",
                "series": [{"timestamp_s": 100.0 + index * 0.1, "value": index} for index in range(5)],
                "max_skew_s": 0.01,
            },
        })
        self.assertEqual(misaligned.status_code, 200)
        self.assertIn(
            "no late-sensor samples matched within 0.01 s; channels are not time-aligned",
            misaligned.json()["warnings"],
        )

    def test_invalid_channel_series_is_rejected(self):
        response = self.client.post("/v1/analyses", json={
            "analysis_id": "bad-channel",
            "input": {"type": "csv", "csv_text": self.bounce_csv()},
            "align_channel": {"name": "broken", "series": [{"value": 1.0}]},
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "invalid_request")

    def test_world3d_viewer_and_splat_export_routes(self):
        from metron_api import lab_store

        summary = lab_store.save_analysis({
            "analysis_id": "viewer-case",
            "mode": "motion",
            "world3d": {
                "schema_version": 1,
                "provider": "opencv_sfm",
                "status": "reconstructed",
                "point_cloud": {
                    "count": 3,
                    "points": [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                    "colors": [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                },
                "camera": {"poses": [], "trajectory": []},
                "object_trajectory": [],
                "accuracy": {"scale_calibrated": False},
            },
        })
        self.assertEqual(summary["analysis_id"], "viewer-case")
        self.assertTrue(summary["has_3d"])

        viewer = self.client.get("/v1/world3d/viewer")
        self.assertEqual(viewer.status_code, 200)
        self.assertIn("GAUSSIAN SPLAT", viewer.text)
        self.assertNotIn("https://cdn.", viewer.text)

        ply = self.client.get("/v1/lab/analyses/viewer-case/splats.ply")
        self.assertEqual(ply.status_code, 200)
        self.assertTrue(ply.content.startswith(b"ply\n"))
        self.assertIn(b"element vertex 3", ply.content)
        self.assertIn("attachment", ply.headers.get("content-disposition", ""))

        missing = self.client.get("/v1/lab/analyses/no-such-analysis/splats.ply")
        self.assertEqual(missing.status_code, 404)

        listing = self.client.get("/v1/lab/analyses").json()
        self.assertTrue(any(item.get("has_3d") for item in listing["analyses"]))



@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class StandardObjectCatalogueTests(unittest.TestCase):
    """Scale & mass → reference object needs a public catalogue endpoint."""

    def setUp(self):
        from metron_api.app import create_app
        from metron_api.jobs import JobStore

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env = mock.patch.dict(
            os.environ,
            {"METRON_DATA_DIR": self.temp.name, "METRON_JOBS_DIR": str(Path(self.temp.name) / "jobs")},
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.app = create_app(store=JobStore(Path(self.temp.name) / "jobs"))
        self.client = TestClient(self.app)

    def test_catalogue_exposes_valid_size_priors(self):
        response = self.client.get("/v1/lab/standard_objects")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        keys = {item["key"] for item in payload["objects"]}
        self.assertIn("tennis_ball", keys)
        self.assertIn("bouncy_ball", keys)
        for item in payload["objects"]:
            self.assertGreater(item["mean_m"], 0.0, item)
            self.assertGreater(item["sigma_m"], 0.0, item)
            self.assertTrue(item["aliases"], item)
