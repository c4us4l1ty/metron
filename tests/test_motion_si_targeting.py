"""Edge-case coverage for the general motion-model, SI-estimation and
target-selection layers.

Covers the three failure classes the user reported (hand tracking, broken
oscillator graphs, free-flight 'gravity' on pendulums) plus adversarial
edge cases: bounce trains masquerading as oscillations, tracker glitches,
degenerate SI inputs, and hostile VLM selections.
"""
from __future__ import annotations

import base64
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from metron_motion_models import (
    analytic_kinematics,
    damped_oscillator_fit,
    fit_track_models,
    gravity_from_scale,
    small_angle_period,
)
from metron_si import (
    build_si_estimation,
    match_object_guess,
    scale_from_prior,
    si_convert,
)
from metron_pipeline.target_selection import (
    annotate_candidates,
    bbox_iou,
    select_track_target,
    skin_fraction,
    validate_vlm_selection,
)


def _damped_pendulum_series(duration: float = 6.0, fps: float = 30.0,
                            period: float = 1.2, beta: float = 0.12,
                            radius_px: float = 250.0, noise_px: float = 1.0,
                            seed: int = 5):
    """Pendulum x/y tracks: angle decays, coordinates follow the circle."""
    rng = np.random.default_rng(seed)
    times = np.arange(0.0, duration, 1.0 / fps)
    theta = 0.35 * np.exp(-beta * times) * np.cos(2.0 * np.pi * times / period)
    xs = 300.0 + radius_px * np.sin(theta) + rng.normal(0.0, noise_px, times.size)
    ys = 100.0 + radius_px * np.cos(theta) + rng.normal(0.0, noise_px, times.size)
    return times, xs, ys


def _ideal_bounce_series(times: np.ndarray, *, gravity: float = 1200.0,
                         restitution: float = 0.75, y0: float = 55.0,
                         floor: float = 173.0) -> np.ndarray:
    """Deterministic bounce train sampled at ``times`` (y-down, instant flips)."""
    fine_dt = 1.0 / 600.0
    t_end = float(times[-1]) + 0.5
    fine_t: list[float] = []
    fine_y: list[float] = []
    y, vy, t = y0, 0.0, 0.0
    while t <= t_end:
        vy += gravity * fine_dt
        y += vy * fine_dt
        if y >= floor:
            y = floor
            vy = -restitution * vy
        fine_t.append(t)
        fine_y.append(y)
        t += fine_dt
    return np.interp(times, np.asarray(fine_t), np.asarray(fine_y))


class MotionModelTests(unittest.TestCase):
    def test_pendulum_claims_oscillator_with_uncertainty(self):
        times, xs, ys = _damped_pendulum_series()
        # Both axes are offered; the harmonic rule must prefer the fundamental
        # (x at T=1.2 s) over y's half-period coordinate (T≈0.6 s).
        models = fit_track_models(times, xs, ys)
        self.assertEqual(models["family"], "damped_oscillator")
        self.assertEqual(models["axis"], "x")
        period = float(models["fit"]["period_s"])
        self.assertAlmostEqual(period, 1.2, delta=0.05)
        self.assertGreater(float(models["fit"]["period_s_se"]), 0.0)
        self.assertGreaterEqual(float(models["fit"]["r_squared"]), 0.9)
        self.assertGreaterEqual(float(models["fit"]["cycles_observed"]), 4.0)

    def test_bounce_train_is_rejected_despite_high_r2(self):
        """Constant-restitution bounces decay exponentially — a damped sinusoid
        fits them at R²>0.9.  The piecewise-ballistic AIC race must win."""
        times = np.arange(0.0, 6.0, 1.0 / 30.0)
        ys = _ideal_bounce_series(times)
        self.assertIsNone(
            damped_oscillator_fit(times, ys),
            "bounce trains must not be claimed as oscillators",
        )

    def test_short_bounce_with_rest_tail_is_rejected(self):
        """claims-video fixture shape: a few bounces then resting (30 samples)."""
        times = np.arange(0.0, 1.5, 1.0 / 20.0)
        ys = _ideal_bounce_series(times, gravity=800.0, restitution=0.78,
                                  y0=20.0, floor=110.0)
        rest_from = 12
        ys[rest_from:] = ys[rest_from - 1]
        self.assertIsNone(damped_oscillator_fit(times, ys))

    def test_tracker_glitch_after_hampel_cleaning_keeps_claim(self):
        from metron_kinematics import clean_track_outliers
        times, xs, ys = _damped_pendulum_series()
        glitched = ys.copy()
        glitched[87] += 40.0
        _cx, cy, info = clean_track_outliers(times, xs, glitched)
        self.assertGreaterEqual(int(info.get("repaired_count") or 0), 1)
        self.assertIsNotNone(
            damped_oscillator_fit(times, cy),
            "an isolated repaired glitch must not veto a real oscillation",
        )

    def test_noise_only_linear_and_empty_rejected(self):
        rng = np.random.default_rng(11)
        times = np.arange(0.0, 6.0, 1.0 / 30.0)
        self.assertIsNone(damped_oscillator_fit(times, rng.normal(0, 3, times.size)))
        self.assertIsNone(damped_oscillator_fit(times, 100 + 30 * times))
        self.assertIsNone(damped_oscillator_fit([], []))
        self.assertIsNone(damped_oscillator_fit([0, 1, 2], [1, 2, 3]))

    def test_nan_hole_and_subsampling_do_not_break_fit(self):
        times, xs, ys = _damped_pendulum_series(noise_px=2.0)
        holed_y = ys.copy()
        holed_y[60:90] = np.nan
        models = fit_track_models(times, xs, holed_y)
        self.assertEqual(models["family"], "damped_oscillator")
        self.assertAlmostEqual(float(models["fit"]["period_s"]), 1.2, delta=0.08)

    def test_analytic_kinematics_correlate_with_numerical(self):
        times, xs, ys = _damped_pendulum_series(noise_px=0.0)
        models = fit_track_models(times, xs, ys)
        self.assertEqual(models["family"], "damped_oscillator")
        kin = analytic_kinematics(models, times)
        self.assertIsNotNone(kin, "outer fit_track_models payloads must be accepted")
        axis_series = xs if models.get("axis") == "x" else ys
        velocity = np.gradient(axis_series, times)
        acceleration = np.gradient(velocity, times)
        corr_v = float(np.corrcoef(kin["velocity"], velocity)[0, 1])
        corr_a = float(np.corrcoef(kin["acceleration"], acceleration)[0, 1])
        self.assertGreater(corr_v, 0.95)
        self.assertGreater(corr_a, 0.90)

    def test_pivot_recovery_and_small_angle_period(self):
        times, xs, ys = _damped_pendulum_series(noise_px=0.0, seed=9)
        points = np.column_stack([xs, ys])
        models = fit_track_models(times, xs, ys, m_per_px=4e-4)
        pivot = models.get("pivot")
        self.assertIsNotNone(pivot, "circular arc must yield a pivot")
        self.assertLess(abs(float(pivot["center"][0]) - 300.0), 5.0)
        self.assertLess(abs(float(pivot["center"][1]) - 100.0), 5.0)
        self.assertIsNotNone(points)
        self.assertAlmostEqual(float(small_angle_period(1.2, math.radians(20))),
                               1.19087, places=4)
        self.assertIsNone(small_angle_period(1.2, math.radians(40)))

    def test_gravity_late_binding_uses_scale_and_none_without(self):
        times, xs, ys = _damped_pendulum_series(noise_px=0.0)
        models = fit_track_models(times, xs, ys, m_per_px=None)
        self.assertEqual(models["family"], "damped_oscillator")
        self.assertNotIn("gravity_from_period", models)
        self.assertIsNone(gravity_from_scale(models, None))
        gravity = gravity_from_scale(models, 4e-4, 1e-5)
        self.assertIsNotNone(gravity)
        length = float(gravity["length_m"])
        t0 = float(gravity["period_used_s"])
        expected = 4.0 * math.pi ** 2 * length / (t0 * t0)
        self.assertAlmostEqual(float(gravity["value"]), expected, places=6)
        self.assertGreater(float(gravity["sigma"]), 0.0)
        # Non-oscillator payloads never yield g.
        self.assertIsNone(gravity_from_scale({"family": "none"}, 4e-4))


class SIEstimationTests(unittest.TestCase):
    def test_catalogue_and_scale_propagation(self):
        scale = scale_from_prior("tennis_ball", 120)
        self.assertIsNotNone(scale)
        expected = 0.067 / 120
        self.assertAlmostEqual(scale["m_per_px"], expected, places=12)
        converted = si_convert(1000, scale, "speed")
        self.assertIsNotNone(converted)
        self.assertEqual(converted["unit"], "m/s")
        self.assertGreater(float(converted["sigma"]), 0.0)
        self.assertAlmostEqual(float(converted["value"]), 1000 * expected, places=9)

    def test_degenerate_inputs_return_none(self):
        self.assertIsNone(scale_from_prior("tennis_ball", 0))
        self.assertIsNone(scale_from_prior("tennis_ball", float("nan")))
        self.assertIsNone(scale_from_prior("definitely_not_in_catalogue", 100))
        scale = {"m_per_px": 1e-3, "sigma_m_per_px": 1e-6}
        self.assertIsNone(si_convert(0, {"m_per_px": 0.0}, "speed"))
        self.assertIsNone(si_convert(float("nan"), scale, "speed"))
        self.assertIsNone(si_convert(100, scale, "nonsense_unit"))
        self.assertIsNone(si_convert(100, {}, "speed"))

    def test_object_guess_matching(self):
        self.assertEqual(match_object_guess("a yellow tennis ball")[0], "tennis_ball")
        key, score = match_object_guess("Tennis Ball")
        self.assertEqual(key, "tennis_ball")
        self.assertGreaterEqual(score, 0.99)
        self.assertEqual(match_object_guess("petri dish")[0], "petri_dish")
        self.assertEqual(match_object_guess("quarter")[0], "coin_us_quarter")
        # Play-balls: the VLM's "rubber bouncy ball" wording must reach the
        # wide-σ bouncy-ball prior (this was the SI gap on bouncing-ball videos).
        self.assertEqual(match_object_guess("rubber bouncy ball")[0], "bouncy_ball")
        self.assertEqual(match_object_guess("a red superball")[0], "bouncy_ball")
        self.assertIsNone(match_object_guess("")[0])
        self.assertIsNone(match_object_guess(None)[0])
        self.assertIsNone(match_object_guess("vague blob thing")[0])

    def test_momentum_energy_and_msd_stamping(self):
        scale = scale_from_prior("tennis_ball", 120)
        momentum = si_convert(50.0, scale, "momentum")
        self.assertIsNotNone(momentum)
        self.assertEqual(momentum["unit"], "kg·m/s")
        self.assertAlmostEqual(momentum["value"], 50.0 * scale["m_per_px"], places=12)
        energy = si_convert(50.0, scale, "energy")
        self.assertEqual(energy["unit"], "kg·m²/s²")
        msd = si_convert(4.0, scale, "msd_rate")
        self.assertEqual(msd["unit"], "m²/s")
        measurements = [
            {"id": "peak-momentum", "value": 10.0, "unit": "kg·px/s", "status": "measured"},
            {"id": "peak-kinetic-energy", "value": 5.0, "unit": "kg·px²/s²", "status": "measured"},
            {"id": "diffusion", "value": 2.0, "unit": "px²/s", "status": "measured"},
            {"id": "oscillation-period", "value": 1.0, "unit": "s", "status": "measured"},
            {"id": "calibrated-speed", "value": 1.0, "unit": "m/s", "status": "measured"},
        ]
        block = build_si_estimation(scale, measurements=measurements)
        self.assertIsNotNone(block)
        self.assertEqual(measurements[0]["si"]["unit"], "kg·m/s")
        self.assertEqual(measurements[1]["si"]["unit"], "kg·m²/s²")
        self.assertEqual(measurements[2]["si"]["unit"], "m²/s")
        self.assertIsNone(measurements[3].get("si"), "seconds are not a length scale")
        self.assertIsNone(measurements[4].get("si"),
                          "metric units must never be multiplied by the scale again")

    def test_build_si_estimation_stamps_measurements(self):
        scale = scale_from_prior("tennis_ball", 120)
        measurements = [
            {"id": "speed-x", "value": 1000.0, "unit": "px/s", "status": "measured"},
            {"id": "length", "value": 120.0, "unit": "px", "status": "measured"},
            {"id": "ratio", "value": 1.5, "unit": "", "status": "measured"},
        ]
        block = build_si_estimation(scale, measurements=measurements)
        self.assertIsNotNone(block)
        self.assertEqual(block["source"], "standard_object_size_prior")
        self.assertEqual(block["status"], "estimate_not_measurement")
        speed_si = measurements[0].get("si")
        self.assertIsNotNone(speed_si)
        self.assertEqual(speed_si["unit"], "m/s")
        self.assertEqual(speed_si["scale_source"], "standard_object_size_prior")
        self.assertIsNotNone(measurements[1].get("si"))
        self.assertIsNone(measurements[2].get("si"), "dimensionless stays unconverted")
        calibrated = {**scale, "source": "calibration"}
        block2 = build_si_estimation(calibrated, measurements=measurements)
        self.assertEqual(block2["source"], "calibration")
        self.assertEqual(measurements[0]["si"]["scale_source"], "calibration")
        self.assertIsNone(build_si_estimation(None))


class TargetSelectionTests(unittest.TestCase):
    SOURCE = {"width": 640, "height": 480, "fps": 30.0}
    CANDIDATES = [
        {"bbox": [100, 100, 80, 80], "label": "candidate a"},
        {"bbox": [300, 200, 60, 90], "label": "candidate b"},
    ]

    def test_bbox_iou_degenerate(self):
        self.assertEqual(bbox_iou([0, 0, 0, 0], [0, 0, 10, 10]), 0.0)
        self.assertAlmostEqual(bbox_iou([10, 10, 20, 20], [10, 10, 20, 20]), 1.0)
        self.assertEqual(bbox_iou(None, [1, 2, 3, 4]), 0.0)

    def test_vlm_selection_happy_path(self):
        index, box, name = validate_vlm_selection(
            {"target_index": 2, "refined_box_norm": [0.47, 0.41, 0.10, 0.19],
             "object_name": "Tennis Ball"},
            self.CANDIDATES, self.SOURCE,
        )
        self.assertEqual(index, 1)
        self.assertIsNotNone(box)
        self.assertEqual(name, "tennis ball")

    def test_vlm_selection_index_and_name_fail_independently(self):
        # Out-of-range index: 1-based semantics, 0 and overflow are invalid.
        index, _box, name = validate_vlm_selection(
            {"target_index": 0, "object_name": "bob"}, self.CANDIDATES, self.SOURCE)
        self.assertIsNone(index)
        self.assertEqual(name, "bob")
        index, _box, _name = validate_vlm_selection(
            {"target_index": 99}, self.CANDIDATES, self.SOURCE)
        self.assertIsNone(index)
        index, _box, name = validate_vlm_selection(
            {"target_index": "abc", "object_name": "x" * 200},
            self.CANDIDATES, self.SOURCE)
        self.assertIsNone(index)
        self.assertIsNone(name, "oversized names are rejected")

    def test_vlm_selection_box_sanity(self):
        # Absurd area (50 % of the frame) rejected.
        _index, box, _name = validate_vlm_selection(
            {"target_index": 1, "refined_box_norm": [0.0, 0.0, 0.7, 0.7]},
            self.CANDIDATES, self.SOURCE)
        self.assertIsNone(box)
        # Disjoint box with non-trivial area rejected (IoU floor).
        _index, box, _name = validate_vlm_selection(
            {"target_index": 1, "refined_box_norm": [0.75, 0.0, 0.15, 0.3]},
            self.CANDIDATES, self.SOURCE)
        self.assertIsNone(box)
        # Negative/zero sizes rejected.
        _index, box, _name = validate_vlm_selection(
            {"target_index": 1, "refined_box_norm": [0.2, 0.2, -0.1, 0.1]},
            self.CANDIDATES, self.SOURCE)
        self.assertIsNone(box)
        # Missing meta → everything degrades.
        self.assertEqual(
            validate_vlm_selection({"target_index": 1}, self.CANDIDATES, {}),
            (None, None, None),
        )

    def test_annotate_candidates_round_trip(self):
        try:
            __import__("cv2")
        except ImportError:
            self.skipTest("OpenCV unavailable")
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        encoded = annotate_candidates(frame, [
            {"bbox": [10, 10, 40, 40], "label": "bob", "score": 0.8, "origins": ["temporal_dominant"]},
        ])
        self.assertTrue(encoded)
        raw = base64.b64decode(encoded)
        self.assertTrue(raw.startswith(b"\xff\xd8"), "must be a JPEG payload")

    def test_skin_fraction_discriminates(self):
        try:
            __import__("cv2")
        except ImportError:
            self.skipTest("OpenCV unavailable")
        blue = np.zeros((60, 60, 3), dtype=np.uint8)
        blue[:, :] = (255, 0, 0)
        self.assertLess(skin_fraction(blue, (0, 0, 60, 60)), 0.1)
        ycrcb = np.zeros((60, 60, 3), dtype=np.uint8)
        ycrcb[:, :] = (120, 150, 110)  # Y, Cr, Cb inside the skin envelope
        bgr = __import__("cv2").cvtColor(ycrcb, __import__("cv2").COLOR_YCrCb2BGR)
        self.assertGreaterEqual(skin_fraction(bgr, (0, 0, 60, 60)), 0.9)

    def test_select_track_target_local_payload_and_edges(self):
        rng = np.random.default_rng(2)
        samples = []
        for step in range(5):
            frame = np.full((120, 160, 3), 20, dtype=np.uint8)
            y = int(60 + 10 * np.sin(step))
            frame[y - 8:y + 8, 70:86] = (0, 255, 0)  # the moving compact target
            frame = np.clip(frame.astype(np.int16) + rng.integers(-3, 4, frame.shape), 0, 255).astype(np.uint8)
            samples.append((step * 0.1, frame))
        temporal = {"dominant_bbox_norm": [0.40, 0.40, 0.14, 0.16], "dominant_time_s": 0.2}
        payload = select_track_target(samples, [], temporal, {"width": 160, "height": 120, "fps": 30.0})
        self.assertIsNotNone(payload)
        for key in ("algorithm_version", "suggested_bbox", "suggested_start_time_s",
                    "source", "confidence", "candidates", "warnings"):
            self.assertIn(key, payload)
        self.assertEqual(payload["source"], "local_heuristics")
        bx, by, bw, bh = payload["suggested_bbox"]
        self.assertTrue(0 <= bx < 160 and 0 <= by < 120 and bw > 0 and bh > 0)
        self.assertIsNone(select_track_target([], [], {}, self.SOURCE))

    def test_user_bbox_skin_warning(self):
        try:
            __import__("cv2")
        except ImportError:
            self.skipTest("OpenCV unavailable")
        ycrcb = np.zeros((80, 80, 3), dtype=np.uint8)
        ycrcb[:, :] = (120, 150, 110)
        skin_frame = __import__("cv2").cvtColor(ycrcb, __import__("cv2").COLOR_YCrCb2BGR)
        temporal = {"dominant_bbox_norm": [0.5, 0.5, 0.2, 0.2], "dominant_time_s": 0.0}
        payload = select_track_target(
            [(0.0, skin_frame)], [], temporal, {"width": 80, "height": 80},
            user_bbox=(10, 10, 60, 60),
        )
        self.assertIsNotNone(payload)
        self.assertTrue(any("hand" in warning for warning in payload["warnings"]))


class VisionKeyConfigTests(unittest.TestCase):
    def test_env_key_and_url_take_precedence(self):
        from metron_pipeline.vision_context import vision_api_key, vision_api_url
        saved = {name: os.environ.get(name) for name in
                 ("METRON_VISION_API_KEY", "METRON_VISION_API_URL")}
        try:
            os.environ["METRON_VISION_API_KEY"] = "env-key-123"
            os.environ["METRON_VISION_API_URL"] = "http://localhost:11434/v1/chat/completions"
            self.assertEqual(vision_api_key(), "env-key-123")
            self.assertEqual(vision_api_url(),
                             "http://localhost:11434/v1/chat/completions")
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_unconfigured_never_returns_garbage(self):
        from metron_pipeline.vision_context import vision_api_key
        saved = os.environ.pop("METRON_VISION_API_KEY", None)
        try:
            key = vision_api_key()
            self.assertIsInstance(key, str)
            if not key:
                self.assertEqual(key, "")
        finally:
            if saved is not None:
                os.environ["METRON_VISION_API_KEY"] = saved


class VisionRoutingTests(unittest.TestCase):
    """Model routing for the target-selection VLM call: fast image-capable
    models first, OpenRouter-native failover, honest provenance."""

    OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"

    def test_default_chain_is_image_capable_and_fast_first(self):
        from metron_pipeline import vision_context
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("METRON_VISION_MODEL", None)
            os.environ.pop("METRON_VISION_FALLBACK_MODELS", None)
            chain = vision_context._vision_model_chain(self.OPENROUTER)
        self.assertTrue(chain)
        self.assertTrue(chain[0].startswith("nvidia/"), chain)
        self.assertTrue(all("/" in item for item in chain))
        self.assertFalse(any("decider" in item for item in chain))
        # Paid last resort so drained free quotas never block selection.
        self.assertEqual(chain[-1], "nvidia/nemotron-3.5-super-vl")

    def test_env_overrides_model_and_fallbacks(self):
        from metron_pipeline import vision_context
        env = {
            "METRON_VISION_MODEL": "custom/fast-vision-1",
            "METRON_VISION_FALLBACK_MODELS": "custom/second, custom/third ,",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            chain = vision_context._vision_model_chain(self.OPENROUTER)
        self.assertEqual(chain, ["custom/fast-vision-1", "custom/second", "custom/third"])

    def test_openrouter_request_carries_failover_list_and_served_model(self):
        import json as jsonlib
        from metron_pipeline import target_selection

        captured: dict[str, object] = {}

        class _Resp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self) -> bytes:
                return self._data

        def fake_urlopen(request, timeout=None):  # noqa: ANN001
            captured["body"] = jsonlib.loads(request.data.decode("utf-8"))
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            return _Resp(jsonlib.dumps({
                "model": "google/gemma-4-26b-a4b-it:free",
                "choices": [{"message": {"content":
                    '{"target_index": 1, "refined_box_norm": [0.4, 0.4, 0.1, 0.1], "object_name": "bob"}'}}],
            }).encode())

        frame = np.zeros((100, 140, 3), dtype=np.uint8)
        frame[40:60, 60:80] = 255
        candidates = [{"bbox": [50, 30, 40, 40], "label": "bob", "origins": ["temporal_dominant"]}]
        chain = ["nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-26b-a4b-it:free",
                 "nvidia/nemotron-3.5-super-vl"]
        with mock.patch.object(target_selection.urllib.request, "urlopen", fake_urlopen):
            parsed = target_selection.vlm_pick_target(
                frame, candidates, url=self.OPENROUTER, key="test-key",
                model=chain[0], models=chain, timeout_s=3.0,
            )
        self.assertIsNotNone(parsed)
        body = captured["body"]
        self.assertEqual(body["model"], chain[0])
        self.assertEqual(body["models"], chain, "OpenRouter must receive the ordered failover list")
        self.assertEqual(parsed["_served_model"], "google/gemma-4-26b-a4b-it:free")
        self.assertEqual(parsed["target_index"], 1)

    def test_local_endpoint_gets_single_model_only(self):
        import json as jsonlib
        from metron_pipeline import target_selection

        captured: dict[str, object] = {}

        class _Resp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self) -> bytes:
                return self._data

        def fake_urlopen(request, timeout=None):  # noqa: ANN001
            captured["body"] = jsonlib.loads(request.data.decode("utf-8"))
            return _Resp(jsonlib.dumps({
                "model": "local-vlm",
                "choices": [{"message": {"content": '{"target_index": 1}'}}],
            }).encode())

        frame = np.zeros((60, 60, 3), dtype=np.uint8)
        candidates = [{"bbox": [5, 5, 20, 20], "label": "x", "origins": ["bright_blob"]}]
        with mock.patch.object(target_selection.urllib.request, "urlopen", fake_urlopen):
            parsed = target_selection.vlm_pick_target(
                frame, candidates, url="http://localhost:11434/v1/chat/completions",
                key="", model="qwen-vl", models=["qwen-vl", "other"],
            )
        self.assertIsNotNone(parsed)
        self.assertNotIn("models", captured["body"],
                         "non-OpenRouter endpoints must not receive the failover array")
        self.assertEqual(captured["body"]["model"], "qwen-vl")

    def test_select_track_target_provenance_records_served_model(self):
        import json as jsonlib
        from metron_pipeline import target_selection

        class _Resp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self) -> bytes:
                return self._data

        def fake_urlopen(request, timeout=None):  # noqa: ANN001
            return _Resp(jsonlib.dumps({
                "model": "google/gemma-4-31b-it:free",
                "choices": [{"message": {"content": '{"target_index": 1}'}}],
            }).encode())

        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        frame[30:50, 30:50] = 220
        temporal = {"dominant_bbox_norm": [0.35, 0.35, 0.3, 0.3], "dominant_time_s": 0.0}
        vision = {
            "url": self.OPENROUTER,
            "key": "k",
            "model": "nvidia/nemotron-3.5-super-vl:free",
            "models": ["nvidia/nemotron-3.5-super-vl:free", "google/gemma-4-31b-it:free"],
            "timeout_s": 2.0,
        }
        with mock.patch.object(target_selection.urllib.request, "urlopen", fake_urlopen):
            payload = target_selection.select_track_target(
                [(0.0, frame)], [], temporal, {"width": 80, "height": 80},
                vision=vision,
            )
        self.assertIsNotNone(payload)
        self.assertEqual(payload["source"], "openrouter:google/gemma-4-31b-it:free")


class AttachSiIntegrationTests(unittest.TestCase):
    def test_late_si_block_and_period_gravity(self):
        from metron_pipeline.video_lab import _attach_si_and_models
        times, xs, ys = _damped_pendulum_series(noise_px=0.0)
        parametric = fit_track_models(times, xs, ys, m_per_px=None)
        self.assertEqual(parametric["family"], "damped_oscillator")
        result = {
            "mode": "motion",
            "measurements": [
                {"id": "oscillation-period", "value": 1.2, "unit": "s",
                 "status": "quantified", "sigma": 0.01},
                {"id": "speed-x", "value": 500.0, "unit": "px/s", "status": "measured"},
            ],
            "motion_model": {"parametric": parametric},
        }
        prior = scale_from_prior("tennis_ball", 60)
        context = {"target_selection": {"size_prior": {**prior, "object_name": "tennis ball"}}}
        _attach_si_and_models(result, context)
        self.assertIn("si_estimation", result)
        speed_si = result["measurements"][1].get("si")
        self.assertIsNotNone(speed_si)
        self.assertEqual(speed_si["unit"], "m/s")
        ids = [item["id"] for item in result["measurements"]]
        self.assertIn("gravity-from-period", ids)
        gravity_measurement = result["measurements"][ids.index("gravity-from-period")]
        self.assertGreater(float(gravity_measurement["value"]), 0.0)
        self.assertGreater(float(gravity_measurement["uncertainty"]), 0.0)
        self.assertIn("gravity_from_period", parametric)
        # Already-metric results are left alone (calibration ran upstream).
        metric_result = {
            "mode": "motion",
            "measurements": [{"id": "speed", "value": 1.0, "unit": "m/s"}],
        }
        _attach_si_and_models(metric_result, context)
        self.assertNotIn("si_estimation", metric_result)
        # A metric momentum/energy unit alone also counts as calibrated…
        momentum_metric = {
            "mode": "motion",
            "measurements": [{"id": "peak-momentum", "value": 1.0, "unit": "kg·m/s"}],
        }
        _attach_si_and_models(momentum_metric, context)
        self.assertNotIn("si_estimation", momentum_metric)
        # …but seconds/hertz in an UNCALIBRATED result must not suppress the
        # size-prior block (periods are always in seconds).
        uncalibrated = {
            "mode": "motion",
            "measurements": [
                {"id": "oscillation-period", "value": 1.0, "unit": "s"},
                {"id": "speed-x", "value": 100.0, "unit": "px/s", "status": "measured"},
            ],
            "motion_model": {"parametric": parametric},
        }
        _attach_si_and_models(uncalibrated, context)
        self.assertIn("si_estimation", uncalibrated)
        speed_si = uncalibrated["measurements"][1].get("si")
        self.assertIsNotNone(speed_si)
        self.assertEqual(speed_si["unit"], "m/s")

    def test_user_size_reference_unlocks_si_without_any_context(self):
        """Scale & mass → reference object must work with vision unavailable."""
        from metron_pipeline.video_lab import _attach_si_and_models

        reference = scale_from_prior("tennis_ball", 100)
        self.assertIsNotNone(reference)
        # No context at all (vision models unreachable) — still convert.
        result = {
            "mode": "motion",
            "measurements": [{"id": "speed-x", "value": 1000.0, "unit": "px/s", "status": "measured"}],
        }
        _attach_si_and_models(result, None, size_reference_scale=reference)
        self.assertIn("si_estimation", result)
        self.assertEqual(result["si_estimation"]["source"], "user_size_reference")
        self.assertFalse(result["si_estimation"]["calibrated"])
        stamp = result["measurements"][0].get("si")
        self.assertIsNotNone(stamp)
        self.assertEqual(stamp["unit"], "m/s")
        self.assertAlmostEqual(stamp["value"], 1000.0 * float(reference["m_per_px"]), places=9)
        # Priority: the explicit user reference wins over a VLM context prior.
        other = scale_from_prior("basketball", 100)
        context = {"target_selection": {"size_prior": {**other, "object_name": "basketball"}}}
        contested = {
            "mode": "motion",
            "measurements": [{"id": "speed-x", "value": 1000.0, "unit": "px/s"}],
        }
        _attach_si_and_models(contested, context, size_reference_scale=reference)
        self.assertEqual(
            (contested["si_estimation"].get("reference_object") or {}).get("key"),
            "tennis_ball",
        )
        self.assertEqual(contested["si_estimation"]["source"], "user_size_reference")


class VideoLabPendulumEndToEndTests(unittest.TestCase):
    """Full pipeline on a synthetic pendulum video: period measurements with
    uncertainty, fit overlays on the graphs, and no bogus free-flight g."""

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("OpenCV unavailable")
        from metron_pipeline.video_lab import analyze_video_lab

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "pendulum.mp4"
            width, height, fps = 320, 240, 30.0
            duration = 6.0
            frames = int(fps * duration)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width, height))
            if not writer.isOpened():
                raise unittest.SkipTest("MP4V encoder unavailable")
            pivot = (160.0, 40.0)
            length_px = 110.0
            period = 1.0
            rng = np.random.default_rng(21)
            for index in range(frames):
                t = index / fps
                theta = 0.45 * math.sin(2.0 * math.pi * t / period)
                bx = pivot[0] + length_px * math.sin(theta)
                by = pivot[1] + length_px * math.cos(theta)
                frame = np.full((height, width, 3), 12, dtype=np.uint8)
                # String.
                cv2.line(frame, (int(pivot[0]), int(pivot[1])), (int(round(bx)), int(round(by))),
                         (70, 70, 70), 1)
                # Bob: bright disc with a dark rim (tracker-friendly).
                cv2.circle(frame, (int(round(bx)), int(round(by))), 7, (245, 245, 245), -1)
                cv2.circle(frame, (int(round(bx)), int(round(by))), 7, (30, 30, 30), 2)
                noise = rng.normal(0, 1.0, frame.shape).astype(np.int16)
                writer.write(np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8))
            writer.release()
            cls.result = analyze_video_lab(
                video,
                (int(pivot[0]) - 24, int(pivot[1] + length_px) - 24, 48, 48),
                mode="motion",
                analysis_id="pendulum-e2e",
                parameters={"processing_max_dim": 320},
            )

    def test_parametric_model_present(self):
        model = self.result.get("motion_model") or {}
        parametric = model.get("parametric") or {}
        self.assertEqual(parametric.get("family"), "damped_oscillator",
                         f"expected oscillator, got {parametric.get('family')}")

    def test_period_frequency_damping_measurements_with_uncertainty(self):
        measurements = {item["id"]: item for item in self.result.get("measurements", [])}
        period = measurements.get("oscillation-period")
        self.assertIsNotNone(period, f"ids: {sorted(measurements)}")
        self.assertAlmostEqual(float(period["value"]), 1.0, delta=0.12)
        self.assertGreater(float(period.get("uncertainty") or 0.0), 0.0)
        frequency = measurements.get("oscillation-frequency")
        self.assertIsNotNone(frequency)
        self.assertAlmostEqual(float(frequency["value"]), 1.0, delta=0.15)
        damping = measurements.get("oscillation-damping-rate")
        self.assertIsNotNone(damping)
        self.assertIn("damping", str(damping.get("note", "")).lower()
                      + str(damping.get("label", "")).lower())

    def test_graphs_carry_fit_overlays_and_notes(self):
        graphs = self.result.get("graphs") or []
        by_id = {str(item.get("recipe_id") or ""): item for item in graphs}
        position = by_id.get("position_time") or {}
        labels = [str(series.get("label") or "") for series in position.get("series", [])]
        self.assertTrue(any("damped-sinusoid fit" in label for label in labels),
                        f"position series: {labels}")
        roles = [str(series.get("role") or "") for series in position.get("series", [])]
        self.assertIn("fit", roles)
        acceleration = by_id.get("acceleration_time") or {}
        notes = " ".join(str(note) for note in acceleration.get("notes", []))
        self.assertIn("damped-sinusoid fit", notes)

    def test_free_flight_gravity_is_not_reported_on_pendulum(self):
        model = self.result.get("motion_model") or {}
        self.assertIsNone(
            model.get("gravity_fit"),
            "a pendulum must not produce a free-flight arc gravity fit",
        )
        warnings = " ".join(self.result.get("warnings") or [])
        self.assertIn("oscillatory motion detected", warnings)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
