"""Workflow tests for async Video Lab jobs, context estimates and the common evidence contract."""

from __future__ import annotations

import io
import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from metron_domains import analyze_domain
from metron_evidence import (
    COMMON_EVIDENCE_CONTRACT,
    attach_common_evidence,
    project_common_evidence,
    validate_common_evidence,
)
from metron_pipeline.video_lab import analyze_video_lab

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


def _write_delayed_ball(path: Path, *, frames: int = 40, width: int = 200, height: int = 150, fps: float = 20.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    start_frame = 10
    # True parabolic bounces (gravity 800 px/s^2, restitution 0.78) so the
    # fixture exercises ballistic arc fitting rather than a sinusoid fit.
    gravity = 800.0
    floor_y = 110.0
    restitution = 0.78
    y = 20.0
    vy = 0.0
    resting = False
    for index in range(frames):
        frame = np.full((height, width, 3), (15, 15, 15), dtype=np.uint8)
        if index >= start_frame:
            if index > start_frame and not resting:
                vy += gravity / fps
                y += vy / fps
                if y >= floor_y:
                    y = floor_y
                    vy = -vy * restitution
                    if abs(vy) < 30.0:
                        vy = 0.0
                        resting = True
            cv2.circle(frame, (100, int(round(y))), 10, (240, 240, 240), -1)
        writer.write(frame)
    writer.release()
    return True


def _write_scene_cut_ball(path: Path, *, frames: int = 60, width: int = 180, height: int = 120, fps: float = 20.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    for index in range(frames):
        if index < 35:
            frame = np.full((height, width, 3), (10, 10, 10), dtype=np.uint8)
            y = 20 + 70 * abs(math.sin(2.0 * math.pi * 0.9 * index / fps))
            cv2.circle(frame, (90, int(round(y))), 9, (235, 235, 235), -1)
        else:
            frame = np.full((height, width, 3), (225, 225, 225), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return True


def _write_large_plant(path: Path, *, frames: int = 48, width: int = 240, height: int = 180, fps: float = 4.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    for index in range(frames):
        t = index / fps
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[int(height * 0.72):, :] = (35, 55, 85)
        radius = 18.0 * math.exp(0.025 * t)
        cv2.ellipse(frame, (120, 70), (int(radius * 1.2), int(radius)), 20, 0, 360, (40, 170, 55), -1)
        writer.write(frame)
    writer.release()
    return True


def _write_pendulum_with_texture(path: Path, *, frames: int = 75, width: int = 240, height: int = 180, fps: float = 20.0):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        return False
    rng = np.random.default_rng(3)
    texture_points = [(int(rng.integers(10, width - 10)), int(rng.integers(70, height - 10))) for _ in range(28)]
    pivot = (width // 2, 24)
    length = 104.0
    for index in range(frames):
        t = index / fps
        frame = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)
        for x, y in texture_points:
            cv2.circle(frame, (x, y), 2, (205, 205, 205), -1)
        angle = 0.85 * math.sin(2.0 * math.pi * t / 1.2)
        cx = int(round(pivot[0] + length * math.sin(angle)))
        cy = int(round(pivot[1] + length * math.cos(angle)))
        cv2.line(frame, pivot, (cx, cy), (180, 180, 180), 2)
        cv2.circle(frame, (cx, cy), 10, (245, 245, 245), -1)
        writer.write(frame)
    writer.release()
    return True

class VideoLabWorkflowTests(unittest.TestCase):
    def test_mass_not_supplied_reports_indeterminate_momentum_and_energy(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "delay.avi"
            if not _write_delayed_ball(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(
                video,
                (88, 18, 24, 24),
                mode="motion",
                start_time_s=0.5,
                parameters={"processing_max_dim": 200},
            )
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertIsNone(measured["peak-momentum"]["value"])
        self.assertEqual(measured["peak-momentum"]["status"], "indeterminate")
        self.assertIsNone(measured["peak-kinetic-energy"]["value"])
        self.assertEqual(result["provenance"]["parameter_origins"]["mass_kg"], "unidentifiable")
        self.assertFalse(any(chart["id"] in ("momentum", "energy") for chart in result["charts"]))
        self.assertTrue(any("mass not supplied" in warning for warning in result["warnings"]))
        self.assertGreaterEqual(result["path"][0][0], 0.49)
        self.assertEqual(result["tracking"]["start_time_s"], 0.5)
        self.assertEqual(result["tracking"]["processing_max_dim"], 200)

    def test_scene_cut_stops_motion_tracking_and_downscale_preserves_coordinates(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "cut.avi"
            if not _write_scene_cut_ball(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(
                video, (81, 18, 18, 18), mode="motion", parameters={"processing_max_dim": 90}
            )
        self.assertEqual(result["tracking"]["stop_reason"], "scene_cut")
        self.assertLess(result["tracking"]["tracked_frame_count"], 40)
        self.assertTrue(any("scene cut" in warning for warning in result["warnings"]))
        path = result["path"]
        self.assertTrue(all(40 <= point[1] <= 140 for point in path))
        self.assertTrue(any(point[1] > 70 for point in path))

    def test_context_uses_local_heuristics_and_labels_estimates(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "plant.avi"
            if not _write_large_plant(video):
                self.skipTest("MJPG encoder unavailable")
            from metron_pipeline.vision_context import estimate_observation_context

            context = estimate_observation_context(video, use_external_vision=False)
        self.assertEqual(context["provider"], "local_heuristics")
        self.assertEqual(context["suggested_mode"], "growth")
        self.assertEqual(context["recommended_domain"], "biology")
        self.assertTrue(context["estimates"])
        for estimate in context["estimates"]:
            self.assertEqual(estimate["status"], "estimate_not_measurement")
            self.assertIn(estimate["confidence_label"], ("low", "medium", "high"))
            self.assertLessEqual(estimate["confidence"], 1.0)

    def test_pendulum_with_textured_background_is_not_called_particles(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "pendulum.avi"
            if not _write_pendulum_with_texture(video):
                self.skipTest("MJPG encoder unavailable")
            from metron_pipeline.vision_context import estimate_observation_context

            context = estimate_observation_context(video, use_external_vision=False)
        self.assertEqual(context["suggested_mode"], "motion")
        self.assertEqual(context["recommended_domain"], "mechanics")
        self.assertEqual(context["content_type"], "pendulum_or_oscillator_motion")
        self.assertEqual(context["suggested_operation"], "oscillation")
        self.assertTrue(context["features_summary"]["temporal_motion"]["compact_moving_object"])
        self.assertTrue(context["features_summary"]["temporal_motion"]["periodic_motion"])
        self.assertNotEqual(context["content_type"], "particle_or_microscopy_field")

    def test_optional_vision_provider_is_merged_but_not_authoritative(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "plant.avi"
            if not _write_large_plant(video):
                self.skipTest("MJPG encoder unavailable")
            from metron_pipeline import vision_context

            fake = {
                "provider": "openai_compatible:test-model",
                "parsed": {
                    "content_type": "seedling timelapse",
                    "domain": "biology",
                    "suggested_mode": "growth",
                    "summary": "A small green seedling grows above a brown substrate.",
                    "estimates": [
                        {
                            "category": "plant_type",
                            "label": "legume seedling (candidate)",
                            "confidence": 0.4,
                            "basis": "two broad green leaves",
                            "assumptions": ["visual appearance only"],
                            "limitations": ["species cannot be confirmed from RGB video"],
                        }
                    ],
                },
            }
            with mock.patch.object(vision_context, "_call_vision_api", return_value=fake), mock.patch.object(
                vision_context, "_vision_api_configured", return_value=True
            ):
                context = vision_context.estimate_observation_context(
                    video, use_external_vision=True
                )
        self.assertEqual(context["provider"], "openai_compatible:test-model")
        api_estimates = [item for item in context["estimates"] if item["method"] == "openai_compatible:test-model"]
        self.assertTrue(api_estimates)
        self.assertEqual(api_estimates[0]["status"], "estimate_not_measurement")
        self.assertTrue(any("unverified model output" in item for item in context["limitations"]))


    def test_vision_api_handles_openrouter_json_and_request_options(self):
        from metron_pipeline import vision_context
        import json
        import numpy as np

        class FakeResponse:
            def __init__(self, payload: bytes):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._payload

        captured: dict = {}

        def fake_urlopen(request, timeout=None):
            captured["timeout"] = timeout
            captured["headers"] = dict(request.header_items())
            captured["body"] = json.loads(request.data.decode("utf-8"))
            content = (
                "<think>Likely a pendulum with a textured background.</think>\n"
                "```json\n"
                '{"content_type":"pendulum_or_oscillator_motion","domain":"mechanics",'
                '"suggested_mode":"motion","suggested_operation":"oscillation","confidence":0.9,'
                '"summary":"A pendulum swings back and forth.","estimates":[]}\n'
                "```"
            )
            payload = {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content, "reasoning": "hidden"},
                    }
                ]
            }
            return FakeResponse(json.dumps(payload).encode("utf-8"))

        frames = [
            (0.0, np.full((48, 64, 3), 40, dtype=np.uint8)),
            (1.0, np.full((48, 64, 3), 80, dtype=np.uint8)),
        ]
        base_env = {
            "METRON_VISION_API_URL": "https://openrouter.ai/api/v1/chat/completions",
            "METRON_VISION_API_KEY": "sk-or-test",
            "METRON_VISION_MODEL": "google/gemma-4-26b-a4b-it:free",
            "METRON_VISION_TIMEOUT_S": "18",
        }
        with mock.patch.object(vision_context.urllib.request, "urlopen", side_effect=fake_urlopen):
            with mock.patch.dict(os.environ, base_env, clear=False):
                result = vision_context._call_vision_api(
                    Path("video.mp4"),
                    frames,
                    {"suggested_mode": "motion", "content_type": "generic_video"},
                    bbox=None,
                    start_time_s=0.0,
                )
                self.assertEqual(result["provider"], "openai_compatible:google/gemma-4-26b-a4b-it:free")
                self.assertEqual(result["parsed"]["suggested_operation"], "oscillation")
                self.assertEqual(captured["timeout"], 18.0)
                self.assertEqual(captured["body"]["model"], "google/gemma-4-26b-a4b-it:free")
                self.assertEqual(captured["body"]["response_format"], {"type": "json_object"})
                image_parts = [
                    part for part in captured["body"]["messages"][0]["content"]
                    if part.get("type") == "image_url"
                ]
                self.assertTrue(image_parts)
                self.assertTrue(image_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            with mock.patch.dict(
                os.environ,
                {**base_env, "METRON_VISION_JSON_MODE": "0", "METRON_VISION_REASONING_EFFORT": "none"},
                clear=False,
            ):
                vision_context._call_vision_api(
                    Path("video.mp4"),
                    frames,
                    {"suggested_mode": "motion", "content_type": "generic_video"},
                    bbox=None,
                    start_time_s=0.0,
                )
                self.assertNotIn("response_format", captured["body"])
                self.assertEqual(captured["body"]["reasoning"], {"enabled": False})


    def test_vision_api_falls_back_from_rate_limited_model_to_decisions_api(self):
        from metron_pipeline import vision_context
        import json
        import numpy as np
        import urllib.error

        class FakeResponse:
            def __init__(self, payload: dict):
                self._payload = json.dumps(payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._payload

        calls: list[dict] = []

        def fake_urlopen(request, timeout=None):
            calls.append({
                "url": request.full_url,
                "timeout": timeout,
                "body": json.loads(request.data.decode("utf-8")),
            })
            if request.full_url.endswith("/chat/completions"):
                raise urllib.error.HTTPError(
                    request.full_url,
                    429,
                    "Too Many Requests",
                    {},
                    io.BytesIO(b'{"error":{"message":"temporarily rate-limited upstream"}}'),
                )
            return FakeResponse({
                "model": "perplexity/pplx-decider-flash-v1.3-20261112",
                "answers": {
                    "suggested_mode": {
                        "type": "choice",
                        "choice": "motion",
                        "probabilities": {"motion": 0.992, "growth": 0.002, "color": 0.003, "particles": 0.002, "photometry": 0.001},
                        "confidence": 0.992,
                    },
                    "content_type": {
                        "type": "choice",
                        "choice": "pendulum_or_oscillator_motion",
                        "probabilities": {"pendulum_or_oscillator_motion": 0.95, "motion_recording": 0.04, "generic_video": 0.01},
                        "confidence": 0.95,
                    },
                },
            })

        frames = [
            (0.0, np.full((48, 64, 3), 40, dtype=np.uint8)),
            (1.0, np.full((48, 64, 3), 80, dtype=np.uint8)),
        ]
        env = {
            "METRON_VISION_API_URL": "https://openrouter.ai/api/v1/chat/completions",
            "METRON_VISION_API_KEY": "sk-or-test",
            "METRON_VISION_MODEL": "google/gemma-4-26b-a4b-it:free",
            "METRON_VISION_FALLBACK_MODELS": (
                "nvidia/nemotron-3.5-embed-1b:free,"
                "perplexity/pplx-decider-flash-v1.3:free"
            ),
            "METRON_VISION_TIMEOUT_S": "10",
            "METRON_VISION_TOTAL_TIMEOUT_S": "20",
        }
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            vision_context.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            result = vision_context._call_vision_api(
                Path("video.mp4"),
                frames,
                {"suggested_mode": "motion", "content_type": "generic_video", "recommended_domain": "mechanics"},
                bbox=None,
                start_time_s=0.0,
            )
        self.assertEqual(result["provider"], "openrouter_decisions:perplexity/pplx-decider-flash-v1.3:free")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["parsed"]["suggested_mode"], "motion")
        self.assertEqual(result["parsed"]["content_type"], "pendulum_or_oscillator_motion")
        self.assertEqual(result["parsed"]["recommended_domain"] if "recommended_domain" in result["parsed"] else result["parsed"]["domain"], "mechanics")
        self.assertEqual(result["parsed"]["suggested_operation"], "oscillation")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["url"].endswith("/chat/completions"))
        self.assertTrue(calls[1]["url"].endswith("/decisions"))
        self.assertIn("questions", calls[1]["body"])
        self.assertEqual(calls[1]["body"]["model"], "perplexity/pplx-decider-flash-v1.3:free")
        self.assertEqual(result["attempts"][0]["ok"], False)
        self.assertFalse(result["attempts"][1]["ok"])
        self.assertIn("embedding", result["attempts"][1]["error"])
        self.assertTrue(result["attempts"][2]["ok"])

    def test_openrouter_default_model_chain_includes_vision_fallbacks(self):
        from metron_pipeline import vision_context

        with mock.patch.dict(
            os.environ,
            {"METRON_VISION_API_URL": "https://openrouter.ai/api/v1/chat/completions"},
            clear=True,
        ):
            chain = vision_context._vision_model_chain("https://openrouter.ai/api/v1/chat/completions")
        # Fast image-capable routing: Nemotron VL first, Gemma 4 multimodal
        # fallbacks, cheap paid Nemotron VL as the never-fail last resort.
        self.assertEqual(chain[0], "nvidia/nemotron-3.5-super-vl:free")
        self.assertIn("google/gemma-4-26b-a4b-it:free", chain)
        self.assertIn("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", chain)
        self.assertIn("google/gemma-4-31b-it:free", chain)
        self.assertEqual(chain[-1], "nvidia/nemotron-3.5-super-vl")
        self.assertFalse(any("decider" in item for item in chain),
                         "default image chain must not include text-only decider models")


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class VideoLabAsyncApiTests(unittest.TestCase):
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

    def test_async_lab_job_progress_and_start_time(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "delay.avi"
        if not _write_delayed_ball(path):
            self.skipTest("MJPG encoder unavailable")
        video = self._upload(path)
        response = self.client.post(
            "/v1/lab/jobs",
            json={
                "video_id": video["video_id"],
                "bbox": [88, 18, 24, 24],
                "mode": "motion",
                "start_time_s": 0.5,
                "parameters": {"processing_max_dim": 200},
            },
        )
        self.assertEqual(response.status_code, 202, response.text)
        job = response.json()
        self.assertEqual(job["kind"], "video_lab")
        self.assertEqual(job["result_url"], f"/v1/lab/jobs/{job['id']}/result")
        for _ in range(200):
            current = self.client.get(f"/v1/lab/jobs/{job['id']}").json()
            if current["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.025)
        self.assertEqual(current["status"], "succeeded", current)
        result_response = self.client.get(f"/v1/lab/jobs/{job['id']}/result")
        self.assertEqual(result_response.status_code, 200, result_response.text)
        body = result_response.json()
        self.assertEqual(body["tracking"]["start_time_s"], 0.5)
        self.assertEqual(body["common_evidence"]["contract"], COMMON_EVIDENCE_CONTRACT)
        self.assertTrue(body["estimates"])

    def test_context_and_evidence_projection_endpoints(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        path = Path(self.temp.name) / "plant.avi"
        if not _write_large_plant(path):
            self.skipTest("MJPG encoder unavailable")
        video = self._upload(path)
        context_response = self.client.post(
            "/v1/lab/context",
            json={
                "video_id": video["video_id"],
                "bbox": [85, 35, 70, 70],
                "start_time_s": 0.0,
                "use_external_vision": False,
            },
        )
        self.assertEqual(context_response.status_code, 200, context_response.text)
        context = context_response.json()["context"]
        self.assertEqual(context["suggested_mode"], "growth")
        domain = analyze_domain(
            "biology",
            "growth",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4], "y": [1.0, 1.2, 1.5, 1.9, 2.4]},
            analysis_id="common-evidence-domain",
        )
        self.assertEqual(domain["common_evidence"]["contract"], COMMON_EVIDENCE_CONTRACT)
        j = 0.0
        # A minimal v3 world-model-shaped envelope projects into the same contract.
        v3 = {
            "schema_version": 3,
            "analysis_id": "common-evidence-v3",
            "world_model": {
                "observations": [
                    {"id": "obs-1", "timestamp_s": j, "x_px": 1.0, "y_px": 2.0, "coordinate_frame": "image_pixels"},
                    {"id": "obs-2", "timestamp_s": 1.0, "x_px": 2.0, "y_px": 3.0, "coordinate_frame": "image_pixels"},
                ],
                "measurements": [
                    {
                        "id": "v",
                        "quantity": "velocity_x",
                        "value": [1.0],
                        "uncertainty": None,
                        "unit": "px/s",
                        "coordinate_frame": "image_pixels",
                        "status": "estimated",
                        "event_status": "indeterminate",
                        "method": "ols",
                        "evidence_ids": ["obs-1", "obs-2"],
                        "limitations": ["pixel space"],
                        "uncertainty_status": {"status": "not_quantified", "reason": "test"},
                    }
                ],
                "entities": [],
                "calibrations": [],
                "relationships": [],
                "event_hypotheses": [],
            },
        }
        v3_projection = project_common_evidence(v3)
        self.assertEqual(v3_projection["contract"], COMMON_EVIDENCE_CONTRACT)
        self.assertEqual(v3_projection["source_kind"], "world_model_v3")
        self.assertTrue(validate_common_evidence(v3_projection))

    def test_knowledge_record_includes_claims_and_derivation(self):
        analysis_id = "knowledge-api-domain"
        response = self.client.post(
            "/v1/domains/chemistry/calibration",
            json={
                "analysis_id": analysis_id,
                "input": {
                    "type": "series",
                    "x": [0.0, 1.0, 2.0, 3.0],
                    "y": [0.1, 0.316, 0.532, 0.748],
                },
                "parameters": {"absorbance": 0.532},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        record = self.client.get(f"/v1/knowledge/records/{analysis_id}")
        self.assertEqual(record.status_code, 200, record.text)
        body = record.json()
        self.assertEqual(body["common_evidence"]["source_kind"], "domain_analysis")
        self.assertEqual(body["common_evidence"]["domain"], "chemistry")
        self.assertEqual(body["common_evidence"]["modality"], "scalar_series")
        self.assertTrue(body["claims"])
        claim = body["claims"][0]
        for key in ("statement", "evidence_ids", "assumptions", "alternatives", "falsifiers", "validation", "uncertainty"):
            self.assertIn(key, claim)
        self.assertTrue(body["derivation"]["nodes"])
        for node in body["derivation"]["nodes"]:
            for key in ("inputs", "operation", "algorithm_version", "parameters", "outputs", "software", "uncertainty_transform", "validation"):
                self.assertIn(key, node)
    def test_cross_domain_astronomy_operation_compiles_claim_and_dag(self):
        response = self.client.post(
            "/v1/domains/astronomy/periodicity",
            json={
                "analysis_id": "cross-domain-astronomy",
                "input": {
                    "type": "series",
                    "x": [i * 0.1 for i in range(120)],
                    "y": [1.0 + 0.2 * math.sin(2 * math.pi * i * 0.1 / 1.25) for i in range(120)],
                },
                "parameters": {
                    "min_period": 0.4,
                    "max_period": 5.0,
                    "frequency_grid": 300,
                    "bootstrap_samples": 12,
                    "seed": 5,
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        record = self.client.get("/v1/knowledge/records/cross-domain-astronomy").json()
        self.assertEqual(record["common_evidence"]["domain"], "astronomy")
        self.assertTrue(record["claims"])
        self.assertTrue(record["derivation"]["nodes"])
        self.assertTrue(record["derivation"]["validation"]["valid"])


class EvidenceSemanticsTests(unittest.TestCase):
    def test_domain_measurements_have_parameter_origins_and_assumptions(self):
        domain = analyze_domain(
            "physics",
            "decay",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4, 5], "y": [10, 8.2, 6.6, 5.5, 4.4, 3.7]},
            analysis_id="semantics-decay",
        )
        measured = {item["id"]: item for item in domain["measurements"]}
        self.assertEqual(measured["decay-rate"]["parameter_origins"]["model_parameters"], "estimated_from_observations")
        self.assertIn("assumptions", measured["decay-rate"])
        projection = project_common_evidence(domain)
        projected = {item["id"]: item for item in projection["measurements"]}
        self.assertEqual(projected["decay-rate"]["uncertainty_semantics"]["status"], "quantified")
        self.assertIn("not a complete physical", projected["decay-rate"]["uncertainty_semantics"]["interpretation"].lower())

    def test_error_budget_and_model_selection_state_scope_limits(self):
        from metron_analysis.model_selection import compare_models
        from metron_analysis.uncertainty import propagate_error_budget

        result = compare_models([0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6])
        self.assertIn("not posterior probabilities", result["weights_interpretation"])
        envelope = {
            "schema_version": 3,
            "analysis_id": "u",
            "world_model": {
                "observations": [
                    {"id": "o1", "timestamp_s": 0.0, "x_px": 0.0, "y_px": 0.0, "coordinate_frame": "image_pixels"},
                    {"id": "o2", "timestamp_s": 1.0, "x_px": 1.0, "y_px": 0.0, "coordinate_frame": "image_pixels"},
                    {"id": "o3", "timestamp_s": 2.0, "x_px": 2.0, "y_px": 0.0, "coordinate_frame": "image_pixels"},
                ],
                "measurements": [],
                "entities": [],
                "calibrations": [],
                "relationships": [],
                "event_hypotheses": [],
            },
        }
        budget = propagate_error_budget(envelope)
        self.assertEqual(budget["uncertainty_semantics"]["model_uncertainty"], "not_quantified")
        self.assertIn("not a complete physical", budget["uncertainty_semantics"]["interpretation"])


    def test_evidence_integrity_rejects_fabricated_and_unresolved_references(self):
        domain = analyze_domain(
            "biology",
            "growth",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4], "y": [1.0, 1.2, 1.5, 1.9, 2.4]},
            analysis_id="integrity-domain",
        )
        common = project_common_evidence(domain)
        self.assertTrue(validate_common_evidence(common))
        missing = {
            **common,
            "measurements": [{**common["measurements"][0], "evidence_ids": []}],
            "identifiability": {**common["identifiability"], "indeterminate_measurements": []},
        }
        with self.assertRaises(ValueError):
            validate_common_evidence(missing)
        unresolved = {
            **common,
            "measurements": [{**common["measurements"][0], "evidence_ids": ["obs-does-not-exist"]}],
            "identifiability": {**common["identifiability"], "indeterminate_measurements": []},
        }
        with self.assertRaises(ValueError):
            validate_common_evidence(unresolved)
        bad_origin = dict(common)
        bad_origin["parameter_origins"] = {"input_series": "made_up_origin"}
        with self.assertRaises(ValueError):
            validate_common_evidence(bad_origin)
        indeterminate_measurement = {
            **common["measurements"][0],
            "status": "indeterminate",
            "value": None,
            "uncertainty": None,
            "uncertainty_semantics": {
                **common["measurements"][0]["uncertainty_semantics"],
                "status": "not_applicable_indeterminate",
            },
        }
        indeterminate = {
            **common,
            "measurements": [indeterminate_measurement],
            "identifiability": {**common["identifiability"], "indeterminate_measurements": [indeterminate_measurement["id"]]},
        }
        self.assertTrue(validate_common_evidence(indeterminate))
        bad_indeterminate = {**indeterminate, "measurements": [{**indeterminate["measurements"][0], "value": 5.0}]}
        with self.assertRaises(ValueError):
            validate_common_evidence(bad_indeterminate)

    def test_domain_source_calibration_and_modality_are_preserved(self):
        domain = analyze_domain(
            "physics",
            "decay",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4], "y": [10, 8, 6.4, 5.2, 4.1]},
            analysis_id="metadata-domain",
        )
        domain["source"] = {"instrument": "spectrometer", "channel": "A"}
        domain["modality"] = "time_series"
        domain["calibrations"] = [{"id": "cal-1", "type": "wavelength", "parameters": {"nm_per_px": 0.5}}]
        common = project_common_evidence(domain)
        self.assertEqual(common["source"], {"instrument": "spectrometer", "channel": "A"})
        self.assertEqual(common["modality"], "time_series")
        self.assertEqual(common["calibrations"][0]["id"], "cal-1")
        self.assertTrue(validate_common_evidence(common))

    def test_derivation_dag_node_contract_and_invalidation(self):
        from metron_derivation import build_knowledge_artifacts, invalidate_dependents

        domain = analyze_domain(
            "biology",
            "growth",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4], "y": [1.0, 1.2, 1.5, 1.9, 2.4]},
            analysis_id="dag-domain",
        )
        artifacts = build_knowledge_artifacts(domain)
        dag = artifacts["derivation"]
        self.assertEqual(dag["contract"], "metron.derivation_dag.v1")
        self.assertTrue(dag["validation"]["valid"])
        kinds = {node["kind"] for node in dag["nodes"]}
        self.assertTrue({"source_asset", "observation", "measurement", "scientific_claim"} <= kinds)
        measurement = next(node for node in dag["nodes"] if node["kind"] == "measurement")
        self.assertEqual(measurement["algorithm_version"], "1")
        self.assertIn("software", measurement)
        self.assertIn("version", measurement["software"])
        self.assertIn("uncertainty_transform", measurement)
        self.assertIn("validation", measurement)
        impact = invalidate_dependents(dag, measurement["id"])
        self.assertTrue(impact["requires_recomputation"])
        self.assertTrue(impact["impacted_claim_ids"])
        known_nodes = {node["id"] for node in dag["nodes"]}
        self.assertTrue(all(item in known_nodes for item in impact["impacted_node_ids"]))

    def test_video_lab_claims_include_alternatives_falsifiers_and_indeterminate_mass_claim(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_derivation import build_knowledge_artifacts

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "delay.avi"
            if not _write_delayed_ball(video):
                self.skipTest("MJPG encoder unavailable")
            result = analyze_video_lab(
                video,
                (88, 18, 24, 24),
                mode="motion",
                start_time_s=0.5,
                parameters={"processing_max_dim": 200},
                analysis_id="claims-video",
            )
        artifacts = build_knowledge_artifacts(result)
        claims = {claim["id"]: claim for claim in artifacts["claims"]}
        self.assertIn("claim-ballistic-consistency", claims)
        ballistic = claims["claim-ballistic-consistency"]
        self.assertTrue(ballistic["falsifiers"])
        self.assertTrue(ballistic["alternatives"])
        self.assertTrue(ballistic["assumptions"])
        self.assertTrue(ballistic["validation"])
        self.assertIn("not proof", ballistic["validity_scope"])
        self.assertIn("claim-momentum-energy-indeterminate", claims)
        self.assertEqual(claims["claim-momentum-energy-indeterminate"]["status"], "indeterminate")
        self.assertTrue(artifacts["derivation"]["validation"]["valid"])


if __name__ == "__main__":
    unittest.main()
