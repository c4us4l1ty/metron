"""Tests for deterministic scientific graphs, AI graph selection, and optional 3D."""

from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from metron_graphs import (
    build_domain_graphs,
    build_video_lab_graphs,
    local_graph_selection,
    recipes_for_profile,
)


def _moving_camera_video(path: Path, *, width: int = 640, height: int = 360, frames: int = 24) -> bool:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (width, height))
    if not writer.isOpened():
        return False
    rng = np.random.default_rng(2)
    big = np.zeros((height + 120, width + 220, 3), np.uint8)
    for _ in range(160):
        x = int(rng.integers(0, big.shape[1]))
        y = int(rng.integers(0, big.shape[0]))
        color = [int(v) for v in rng.integers(40, 240, 3)]
        cv2.circle(big, (x, y), int(rng.integers(5, 26)), color, -1)
    for _ in range(10):
        x = int(rng.integers(20, big.shape[1] - 70))
        y = int(rng.integers(20, big.shape[0] - 70))
        cv2.rectangle(
            big,
            (x, y),
            (x + int(rng.integers(20, 60)), y + int(rng.integers(20, 60))),
            [int(v) for v in rng.integers(40, 240, 3)],
            -1,
        )
    for index in range(frames):
        dx = int(index * 6)
        dy = int(index * 2)
        writer.write(big[dy : dy + height, dx : dx + width])
    writer.release()
    return True


def _static_camera_video(path: Path, *, width: int = 320, height: int = 240, frames: int = 30) -> bool:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (width, height))
    if not writer.isOpened():
        return False
    background = np.full((height, width, 3), 30, np.uint8)
    for gy in range(20, height, 32):
        for gx in range(20, width, 32):
            cv2.rectangle(background, (gx, gy), (gx + 12, gy + 12), (70, 85, 95), -1)
            cv2.line(background, (gx, gy), (gx + 16, gy + 16), (110, 110, 80), 1)
    for index in range(frames):
        frame = background.copy()
        x = int(40 + index * (width - 80) / max(1, frames - 1))
        cv2.circle(frame, (x, height // 2), 12, (40, 220, 240), -1)
        writer.write(frame)
    writer.release()
    return True


def _gentle_pan_video(path: Path, *, width: int = 480, height: int = 360, frames: int = 48) -> bool:
    """A low-amplitude pan (~0.4 % of the frame diagonal per keyframe).

    This used to fall just under the parallax gate and was mislabelled as a
    static camera; it now has to reconstruct densely.
    """
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24.0, (width, height))
    if not writer.isOpened():
        return False
    rng = np.random.default_rng(7)
    background = rng.integers(40, 200, (height, width, 3), dtype=np.uint8)
    background = cv2.GaussianBlur(background, (0, 0), 3)
    for _ in range(40):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(background, (x, y), int(rng.integers(5, 25)), color, -1)
    for index in range(frames):
        dx = int(6 * np.sin(2 * np.pi * index / frames))
        dy = int(3 * np.cos(2 * np.pi * index / frames))
        frame = cv2.warpAffine(
            background,
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (width, height),
            borderMode=cv2.BORDER_REFLECT,
        )
        cx = int(width * 0.2 + (width * 0.6) * index / frames)
        cy = int(height * 0.5 + 40 * np.sin(index / 4))
        cv2.circle(frame, (cx, cy), 14, (30, 30, 240), -1)
        writer.write(frame)
    writer.release()
    return True


def _motion_series() -> tuple[list[dict], list[list[float]]]:
    times = [index * 0.05 for index in range(41)]
    x = [10.0 + 30.0 * math.sin(t) for t in times]
    y = [100.0 - 60.0 * (t - 1.0) ** 2 for t in times]
    vx = [30.0 * math.cos(t) for t in times]
    vy = [-120.0 * (t - 1.0) for t in times]
    speed = [math.hypot(a, b) for a, b in zip(vx, vy)]
    ax = [-30.0 * math.sin(t) for t in times]
    ay = [-120.0 for _ in times]
    acceleration = [math.hypot(a, b) for a, b in zip(ax, ay)]

    def series(series_id: str, label: str, unit: str, values: list[float]) -> dict:
        return {"id": series_id, "label": label, "unit": unit, "points": [[t, v] for t, v in zip(times, values)]}

    series_list = [
        series("position_x", "X position", "px", x),
        series("position_y", "Y position", "px", y),
        series("velocity_x", "Horizontal velocity", "px/s", vx),
        series("velocity_y", "Vertical velocity", "px/s", vy),
        series("speed", "Speed", "px/s", speed),
        series("acceleration_x", "Horizontal acceleration", "px/s²", ax),
        series("acceleration_y", "Vertical acceleration", "px/s²", ay),
        series("acceleration", "Acceleration magnitude", "px/s²", acceleration),
    ]
    path = [[t, px, py] for t, px, py in zip(times, x, y)]
    return series_list, path


class GraphCatalogTests(unittest.TestCase):
    def test_local_graph_profile_maps_newtonian_and_oscillator(self):
        motion = local_graph_selection({"suggested_mode": "motion", "content_type": "motion_recording"})
        self.assertEqual(motion["graph_profile"], "newtonian_mechanics")
        for recipe in ("position_time", "velocity_time", "acceleration_time", "velocity_vs_s", "acceleration_vs_s", "phase_portrait"):
            self.assertIn(recipe, motion["suggested_graphs"])
        oscillator = local_graph_selection({
            "suggested_mode": "motion",
            "content_type": "pendulum_or_oscillator_motion",
            "suggested_operation": "oscillation",
        })
        self.assertEqual(oscillator["graph_profile"], "oscillator_mechanics")
        self.assertIn("oscillation_fit", oscillator["suggested_graphs"])
        self.assertEqual(local_graph_selection({"suggested_mode": "growth"})["graph_profile"], "growth_biology")
        self.assertEqual(local_graph_selection({"suggested_mode": "particles"})["graph_profile"], "particle_tracking")
        self.assertEqual(local_graph_selection({"suggested_mode": "photometry"})["graph_profile"], "photometry_astronomy")
        self.assertEqual(local_graph_selection({"suggested_mode": "color"})["graph_profile"], "colour_chemistry")

    def test_ai_graph_selection_accepts_only_catalog_recipe_ids(self):
        from metron_pipeline import vision_context

        local = vision_context._local_context  # ensure module import path
        self.assertTrue(callable(local))
        base = {
            "suggested_mode": "motion",
            "content_type": "motion_recording",
            "recommended_domain": "mechanics",
            "confidence": 0.7,
            "candidates": [],
            "estimates": [],
            "limitations": [],
            "summary": "test",
        }
        base.update(local_graph_selection(base))
        parsed = {
            "content_type": "bounce_motion",
            "domain": "mechanics",
            "suggested_mode": "motion",
            "confidence": 0.9,
            "summary": "bouncing ball",
            "estimates": [],
            "graph_profile": "newtonian_mechanics",
            "suggested_graphs": ["velocity_time", "not_a_real_recipe", "acceleration_vs_s"],
        }
        merged = vision_context._merge_vision_response(base, parsed, "openai_compatible:test-model")
        self.assertEqual(merged["graph_profile"], "newtonian_mechanics")
        self.assertEqual(merged["graph_selection_source"], "openai_compatible:test-model")
        self.assertNotIn("not_a_real_recipe", merged["suggested_graphs"])
        self.assertIn("velocity_time", merged["suggested_graphs"])
        self.assertIn("acceleration_vs_s", merged["suggested_graphs"])
        # Profile defaults stay first so the selected family remains coherent.
        self.assertEqual(merged["suggested_graphs"][: len(recipes_for_profile("newtonian_mechanics"))], recipes_for_profile("newtonian_mechanics"))

    def test_decisions_api_can_select_graph_profile(self):
        from metron_pipeline import vision_context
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
            calls.append({"url": request.full_url, "body": json.loads(request.data.decode("utf-8"))})
            if request.full_url.endswith("/chat/completions"):
                raise urllib.error.HTTPError(
                    request.full_url, 429, "rate limited", {}, io.BytesIO(b'{"error":{"message":"rate limited"}}')
                )
            return FakeResponse({
                "answers": {
                    "suggested_mode": {"type": "choice", "choice": "motion", "confidence": 0.99, "probabilities": {"motion": 0.99}},
                    "content_type": {"type": "choice", "choice": "pendulum_or_oscillator_motion", "confidence": 0.96},
                    "graph_profile": {"type": "choice", "choice": "oscillator_mechanics", "confidence": 0.94},
                }
            })

        frames = [
            (0.0, np.full((48, 64, 3), 40, dtype=np.uint8)),
            (1.0, np.full((48, 64, 3), 80, dtype=np.uint8)),
        ]
        env = {
            "METRON_VISION_API_URL": "https://openrouter.ai/api/v1/chat/completions",
            "METRON_VISION_API_KEY": "sk-or-test",
            "METRON_VISION_MODEL": "google/gemma-4-26b-a4b-it:free",
            "METRON_VISION_FALLBACK_MODELS": "perplexity/pplx-decider-flash-v1.3:free",
            "METRON_VISION_TIMEOUT_S": "10",
            "METRON_VISION_TOTAL_TIMEOUT_S": "20",
        }
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            vision_context.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            result = vision_context._call_vision_api(
                Path("video.mp4"),
                frames,
                {"suggested_mode": "motion", "content_type": "pendulum_or_oscillator_motion"},
                bbox=None,
                start_time_s=0.0,
            )
        self.assertEqual(result["provider"], "openrouter_decisions:perplexity/pplx-decider-flash-v1.3:free")
        self.assertEqual(result["parsed"]["graph_profile"], "oscillator_mechanics")
        self.assertIn("oscillation_fit", result["parsed"]["suggested_graphs"])
        decisions_calls = [call for call in calls if call["url"].endswith("/decisions")]
        self.assertEqual(len(decisions_calls), 1)
        self.assertIn("graph_profile", decisions_calls[0]["body"]["questions"])
        self.assertIn("oscillator_mechanics", decisions_calls[0]["body"]["questions"]["graph_profile"]["criteria"])

    def test_video_lab_newtonian_graphs_include_vt_at_vs_as(self):
        series_list, path = _motion_series()
        result = {
            "mode": "motion",
            "series": series_list,
            "events": [{"id": "bounce-1", "type": "bounce", "time_s": 1.0, "status": "estimated"}],
            "path": path,
            "provenance": {"length_unit": "px", "mass_kg": None},
            "domain_results": {},
        }
        graphs = build_video_lab_graphs(result, {
            "suggested_mode": "motion",
            "content_type": "motion_recording",
            "graph_profile": "newtonian_mechanics",
            "suggested_graphs": recipes_for_profile("newtonian_mechanics"),
            "graph_selection_source": "local_heuristics",
        })
        by_id = {graph["recipe_id"]: graph for graph in graphs}
        for recipe_id, short in (
            ("velocity_time", "v–t"),
            ("acceleration_time", "a–t"),
            ("velocity_vs_s", "v–s"),
            ("acceleration_vs_s", "a–s"),
        ):
            graph = by_id[recipe_id]
            self.assertEqual(graph["status"], "computed", recipe_id)
            self.assertEqual(graph["short_label"], short)
            self.assertTrue(graph["recommended"])
            self.assertGreaterEqual(len(graph["series"]), 1)
            self.assertGreaterEqual(len(graph["series"][0]["points"]), 10)
            for point in graph["series"][0]["points"]:
                self.assertTrue(math.isfinite(point[0]) and math.isfinite(point[1]))
        self.assertEqual(by_id["velocity_time"]["series"][0]["unit"], "px/s")
        self.assertEqual(by_id["acceleration_time"]["series"][0]["unit"], "px/s²")
        self.assertEqual(by_id["velocity_vs_s"]["x_unit"], "px")
        self.assertEqual(by_id["velocity_vs_s"]["series"][0]["unit"], "px/s")
        self.assertEqual(by_id["acceleration_vs_s"]["series"][0]["unit"], "px/s²")
        self.assertEqual(by_id["energy_time"]["status"], "indeterminate")
        self.assertIn("mass not supplied", by_id["energy_time"]["notes"][0])
        self.assertIn("specific_kinetic_energy_time", by_id)
        self.assertEqual(by_id["specific_kinetic_energy_time"]["status"], "computed")
        # v-s graph pairs displacement with the dominant-axis velocity component.
        self.assertIn("displacement s (y)", by_id["velocity_vs_s"]["x_label"])
        self.assertEqual(by_id["velocity_vs_s"]["series"][0]["label"], "v_y vs s_y")
        self.assertTrue(by_id["position_time"]["markers"])

    def test_video_lab_graphs_support_mass_and_other_domains(self):
        series_list, path = _motion_series()
        times = [point[0] for point in series_list[0]["points"]]
        speeds = [point[1] for point in series_list[4]["points"]]
        mass = 0.5
        series_list.append({"id": "kinetic_energy", "label": "Kinetic energy", "unit": "kg·px²/s²", "points": [[t, 0.5 * mass * v * v] for t, v in zip(times, speeds)]})
        series_list.append({"id": "momentum", "label": "Momentum magnitude", "unit": "kg·px/s", "points": [[t, mass * v] for t, v in zip(times, speeds)]})
        series_list.append({"id": "momentum_x", "label": "Horizontal momentum", "unit": "kg·px/s", "points": [[t, mass * v] for t, v in zip(times, speeds)]})
        series_list.append({"id": "momentum_y", "label": "Vertical momentum", "unit": "kg·px/s", "points": [[t, 0.0] for t in times]})
        result = {
            "mode": "motion",
            "series": series_list,
            "events": [],
            "path": path,
            "provenance": {"length_unit": "px", "mass_kg": mass},
            "domain_results": {},
        }
        by_id = {graph["recipe_id"]: graph for graph in build_video_lab_graphs(result)}
        self.assertEqual(by_id["energy_time"]["status"], "computed")
        self.assertEqual(by_id["momentum_time"]["status"], "computed")

        growth_series = [
            {"id": "area", "label": "Area", "unit": "px²", "points": [[i * 0.1, 100.0 * math.exp(0.2 * i * 0.1)] for i in range(12)]},
            {"id": "width", "label": "Width", "unit": "px", "points": [[i * 0.1, 10.0 + i] for i in range(12)]},
            {"id": "height", "label": "Height", "unit": "px", "points": [[i * 0.1, 15.0 + i] for i in range(12)]},
            {"id": "red", "label": "Red", "unit": "0–255", "points": [[i * 0.1, 80.0] for i in range(12)]},
            {"id": "green", "label": "Green", "unit": "0–255", "points": [[i * 0.1, 140.0] for i in range(12)]},
            {"id": "blue", "label": "Blue", "unit": "0–255", "points": [[i * 0.1, 60.0] for i in range(12)]},
        ]
        growth_result = {
            "mode": "growth",
            "series": growth_series,
            "provenance": {"length_unit": "px"},
            "domain_results": {
                "biology_growth": {
                    "models": [{"growth_rate": 0.2, "ln_initial_signal": math.log(100.0), "r_squared": 0.99}]
                }
            },
        }
        growth_graphs = {graph["recipe_id"]: graph for graph in build_video_lab_graphs(growth_result)}
        self.assertEqual(growth_graphs["growth_curve"]["status"], "computed")
        self.assertTrue(any(s["role"] == "fit" for s in growth_graphs["growth_curve"]["series"]))
        self.assertEqual(growth_graphs["growth_rate_time"]["status"], "computed")
        self.assertEqual(growth_graphs["log_growth_time"]["status"], "computed")
        self.assertEqual(growth_graphs["size_time"]["status"], "computed")

        color_series = [
            {"id": "red", "label": "Red", "unit": "0–255", "points": [[i * 0.2, 200.0 - i * 4] for i in range(6)]},
            {"id": "green", "label": "Green", "unit": "0–255", "points": [[i * 0.2, 120.0] for i in range(6)]},
            {"id": "blue", "label": "Blue", "unit": "0–255", "points": [[i * 0.2, 60.0 + i * 3] for i in range(6)]},
            {"id": "delta_e", "label": "ΔE", "unit": "CIE76", "points": [[i * 0.2, float(i * 3)] for i in range(6)]},
            {"id": "brightness", "label": "Brightness", "unit": "0–255", "points": [[i * 0.2, 150.0 - i] for i in range(6)]},
            {"id": "lab_a", "label": "Lab a*", "unit": "Lab", "points": [[i * 0.2, 140.0 - i * 2] for i in range(6)]},
            {"id": "lab_b", "label": "Lab b*", "unit": "Lab", "points": [[i * 0.2, 160.0 + i] for i in range(6)]},
        ]
        color_graphs = {graph["recipe_id"]: graph for graph in build_video_lab_graphs({"mode": "color", "series": color_series, "provenance": {"length_unit": "px"}})}
        self.assertEqual(color_graphs["chromaticity_ab"]["status"], "computed")
        self.assertEqual(color_graphs["colour_delta_e_time"]["status"], "computed")

        particle_series = [
            {"id": "msd", "label": "MSD", "unit": "px²", "points": [[0.1, 1.0], [0.2, 2.1], [0.3, 3.4]]},
            {"id": "msd_fit", "label": "Fit", "unit": "px²", "points": [[0.1, 1.05], [0.2, 2.05], [0.3, 3.3]]},
            {"id": "speed_histogram", "label": "Speed histogram", "unit": "tracks", "points": [[1.0, 2.0], [2.0, 4.0], [3.0, 1.0]]},
        ]
        particle_result = {
            "mode": "particles",
            "series": particle_series,
            "tracks": [
                {"id": "track-1", "points": [[0.0, 10.0, 10.0], [0.1, 12.0, 11.0]]},
                {"id": "track-2", "points": [[0.0, 20.0, 20.0], [0.1, 23.0, 20.0]]},
            ],
            "measurements": [],
            "provenance": {"length_unit": "px"},
        }
        particle_graphs = {graph["recipe_id"]: graph for graph in build_video_lab_graphs(particle_result)}
        self.assertEqual(particle_graphs["msd_loglog"]["x_scale"], "log")
        self.assertEqual(particle_graphs["msd_loglog"]["y_scale"], "log")
        self.assertEqual(particle_graphs["speed_distribution"]["kind"], "histogram")
        self.assertEqual(particle_graphs["particle_count_time"]["series"][0]["points"][0][1], 2.0)

        photometry_series = [
            {"id": "flux", "label": "Flux", "unit": "brightness (0–255)", "points": [[i * 0.25, 100.0 + 5.0 * math.sin(i)] for i in range(8)]},
            {"id": "flux_fit", "label": "Fit", "unit": "brightness (0–255)", "points": [[i * 0.25, 100.0] for i in range(8)]},
            {"id": "raw_mean", "label": "Raw", "unit": "brightness (0–255)", "points": [[i * 0.25, 130.0] for i in range(8)]},
            {"id": "background", "label": "Background", "unit": "brightness (0–255)", "points": [[i * 0.25, 30.0] for i in range(8)]},
        ]
        photometry_result = {
            "mode": "photometry",
            "series": photometry_series,
            "measurements": [{"id": "period", "label": "Dominant period", "value": 2.0, "unit": "s", "status": "estimated"}],
            "provenance": {},
        }
        photometry_graphs = {graph["recipe_id"]: graph for graph in build_video_lab_graphs(photometry_result)}
        self.assertEqual(photometry_graphs["light_curve"]["status"], "computed")
        self.assertEqual(photometry_graphs["normalized_light_curve"]["status"], "computed")
        self.assertEqual(photometry_graphs["period_folded_light_curve"]["kind"], "scatter")
        self.assertIn("folded with detected period", photometry_graphs["period_folded_light_curve"]["notes"][0])

    def test_domain_graphs_include_models(self):
        from metron_domains import analyze_domain

        growth = analyze_domain(
            "biology",
            "growth",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4], "y": [1.0, 1.2, 1.5, 1.9, 2.4]},
            parameters={"x_label": "time_s", "y_label": "area_m2"},
            analysis_id="graph-domain-growth",
        )
        graphs = build_domain_graphs(growth)
        self.assertGreaterEqual(len(graphs), 1)
        self.assertEqual(graphs[0]["recipe_id"], "domain_series")
        self.assertEqual(graphs[0]["status"], "computed")
        self.assertTrue(any(s["role"] == "fit" for s in graphs[0]["series"]))
        self.assertIn("area_m2", graphs[0]["y_label"])

        physics = analyze_domain(
            "physics",
            "decay",
            input_spec={"type": "series", "x": [i * 0.5 for i in range(8)], "y": [100.0 * math.exp(-0.3 * i * 0.5) for i in range(8)]},
            parameters={"x_label": "time_s", "y_label": "signal"},
            analysis_id="graph-domain-decay",
        )
        decay_graphs = build_domain_graphs(physics)
        self.assertTrue(any(s["role"] == "fit" for s in decay_graphs[0]["series"]))
        self.assertTrue(any("ln(" in graph["title"] for graph in decay_graphs))


class KinematicsAccuracyTests(unittest.TestCase):
    def test_ballistic_arc_fits_recover_known_gravity(self):
        from metron_kinematics import compute_arc_fits, detect_bounces, smooth_kinematics

        dt = 0.01
        times = np.arange(0.0, 2.6, dt)
        gravity = 1000.0
        floor = 160.0
        ys: list[float] = []
        xs: list[float] = []
        bounce_truth: list[float] = []
        y = 20.0
        vy = 0.0
        x = 30.0
        vx = 80.0
        for t in times:
            ys.append(y)
            xs.append(x)
            y_next = y + vy * dt + 0.5 * gravity * dt * dt
            vy_next = vy + gravity * dt
            if y_next >= floor:
                # Reflect velocity at the floor with restitution 0.8.
                penetration = y_next - floor
                y_next = floor - penetration * 0.8
                vy_next = -0.8 * vy_next
                bounce_truth.append(float(t + dt))
            y, vy = y_next, vy_next
            x += vx * dt
        times_arr = np.asarray(times)
        ys_arr = np.asarray(ys)
        xs_arr = np.asarray(xs)
        self.assertGreaterEqual(len(bounce_truth), 2)
        detected = detect_bounces(times_arr, ys_arr, min_prominence_fraction=0.01, min_separation_s=0.15)
        self.assertGreaterEqual(len(detected), 2)
        arcs = compute_arc_fits(times_arr, xs_arr, ys_arr, detected)
        self.assertTrue(arcs["gravity_fit"])
        self.assertAlmostEqual(arcs["gravity_fit"]["value"], gravity, delta=0.08 * gravity)
        self.assertGreaterEqual(arcs["gravity_fit"]["r_squared_median"], 0.98)
        self.assertGreaterEqual(len(arcs["arc_fits"]), 2)
        first = arcs["arc_fits"][0]
        self.assertTrue(first["position_fit_points"])
        self.assertTrue(first["velocity_fit_points"])
        self.assertTrue(first["residual_points"])
        self.assertLess(first["residual_rms"], 3.0)
        kinematics = smooth_kinematics(times_arr, xs_arr, ys_arr, break_times=detected)
        # Before the first detected bounce, free-flight acceleration should be g.
        pre_bounce = np.abs(times_arr - detected[0]) > 0.08
        pre_bounce &= times_arr > 0.1
        acceleration_samples = kinematics["ay"][pre_bounce & (times_arr < detected[0])]
        self.assertAlmostEqual(float(np.median(acceleration_samples)), gravity, delta=0.12 * gravity)
        self.assertGreater(len(kinematics["metadata"]["break_times_s"]), 0)

    def test_outlier_cleaner_repairs_isolated_spike_without_touching_real_turn(self):
        from metron_kinematics import clean_track_outliers

        times = np.arange(0.0, 2.0, 0.01)
        ys = 100.0 - 200.0 * (times - 0.6) ** 2
        xs = 50.0 + 40.0 * times
        ys_corrupt = ys.copy()
        ys_corrupt[120] += 60.0
        cleaned_x, cleaned_y, info = clean_track_outliers(times, xs, ys_corrupt)
        self.assertEqual(info["repaired_count"], 1)
        self.assertIn(120, info["repaired_indices"])
        self.assertLess(abs(cleaned_y[120] - ys[120]), 2.0)
        peak_index = int(np.argmin(ys))  # smooth real turning point
        self.assertFalse(info["repaired_indices"] and peak_index in info["repaired_indices"])

    def test_outlier_cleaner_truncates_persistent_reacquisition_jump(self):
        from metron_kinematics import clean_track_outliers

        times = np.arange(0.0, 4.0, 1.0 / 30.0)
        xs = 100.0 + 60.0 * times
        ys = 100.0 + 300.0 * np.sin(3.0 * times)
        jump_at = 60
        xs_bad = xs.copy()
        ys_bad = ys.copy()
        # Tracker loses the object and locks onto a static background patch.
        xs_bad[jump_at:] = 620.0
        ys_bad[jump_at:] = 40.0
        cleaned_x, cleaned_y, info = clean_track_outliers(times, xs_bad, ys_bad)
        self.assertEqual(info["truncated_at_index"], jump_at)
        self.assertAlmostEqual(info["truncated_at_time_s"], float(times[jump_at - 1]), places=4)
        self.assertIn("jump", info["truncation_reason"])
        # The valid segment before the jump is untouched.
        self.assertLess(float(np.max(np.abs(cleaned_x[:jump_at] - xs[:jump_at]))), 1e-9)

    def test_outlier_cleaner_does_not_truncate_continuous_fast_motion(self):
        from metron_kinematics import clean_track_outliers

        times = np.arange(0.0, 2.0, 1.0 / 60.0)
        xs = 60.0 * times
        ys = 200.0 - 600.0 * times + 0.5 * 980.0 * times ** 2
        _, _, info = clean_track_outliers(times, xs, ys)
        self.assertIsNone(info["truncated_at_index"])


class DemoAccuracyTests(unittest.TestCase):
    def test_logistic_growth_curve_is_preferred_when_it_explains_saturation(self):
        from metron_pipeline.video_lab import _fit_logistic_growth

        times = np.linspace(0.0, 6.0, 40)
        capacity = 5000.0
        rate = 1.2
        areas = capacity / (1.0 + np.exp(-rate * (times - 3.0)))
        model = _fit_logistic_growth(times, areas, area_unit="px²")
        self.assertIsNotNone(model)
        assert model is not None
        self.assertEqual(model["model"], "logistic_growth")
        self.assertGreater(model["r_squared"], 0.99)
        self.assertAlmostEqual(model["carrying_capacity"], capacity, delta=0.05 * capacity)
        self.assertAlmostEqual(model["inflection_time_s"], 3.0, delta=0.1)
        series = [
            {"id": "area", "label": "Area", "unit": "px²", "points": [[float(t), float(a)] for t, a in zip(times, areas)]},
            {"id": "width", "label": "Width", "unit": "px", "points": [[float(t), 10.0] for t in times]},
            {"id": "height", "label": "Height", "unit": "px", "points": [[float(t), 10.0] for t in times]},
        ]
        result = {
            "mode": "growth",
            "series": series,
            "provenance": {"length_unit": "px"},
            "domain_results": {
                "biology_growth": {"models": [{"growth_rate": 0.2, "ln_initial_signal": 5.0, "r_squared": 0.60}]}
            },
            "growth_model": model,
        }
        graphs = {graph["recipe_id"]: graph for graph in build_video_lab_graphs(result)}
        growth = graphs["growth_curve"]
        self.assertTrue(any(series["id"] == "logistic_fit" and series["role"] == "fit" for series in growth["series"]))
        self.assertTrue(any("logistic" in note.lower() for note in growth["notes"]))
        rate_graph = graphs["growth_rate_time"]
        self.assertTrue(any(series["role"] == "fit" for series in rate_graph["series"]))

    def test_live_style_bouncing_ball_yields_fit_overlays_and_depth_scene(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_depth import depth_model_available
        from metron_pipeline.video_lab import analyze_video_lab

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "live_ball.mp4"
            width, height, fps = 420, 240, 40.0
            frames = int(fps * 2.4)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                self.skipTest("MP4V encoder unavailable")
            rng = np.random.default_rng(11)
            background = np.zeros((height, width, 3), np.uint8)
            for y in range(height):
                shade = y / height
                background[y, :] = (int(55 + 25 * shade), int(62 + 22 * shade), int(70 + 20 * shade))
            floor_y = int(height * 0.78)
            for y in range(floor_y, height):
                shade = (y - floor_y) / max(1, height - floor_y)
                background[y, :] = (int(30 + 40 * shade), int(40 + 45 * shade), int(55 + 55 * shade))
            for _ in range(90):
                x = int(rng.integers(0, width))
                y = int(rng.integers(0, floor_y - 4))
                cv2.circle(background, (x, y), int(rng.integers(1, 4)), tuple(int(c) for c in rng.integers(25, 110, 3)), -1)
            gravity = 1200.0
            floor = floor_y - 14
            x = 100.0
            y = 55.0
            vx = 70.0
            vy = 0.0
            radius = 11
            dt = 1.0 / fps
            for _ in range(frames):
                vy += gravity * dt
                x += vx * dt
                y += vy * dt
                if y >= floor:
                    y = floor
                    vy = -0.75 * vy
                frame = background.copy()
                cv2.circle(frame, (int(round(x)), int(round(y))), radius, (40, 90, 240), -1)
                cv2.circle(frame, (int(round(x - 3)), int(round(y - 3))), int(radius * 0.4), (125, 185, 255), -1)
                cv2.circle(frame, (int(round(x)), int(round(y))), radius, (20, 40, 120), 2)
                noise = rng.normal(0, 1.0, frame.shape).astype(np.int16)
                writer.write(np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8))
            writer.release()
            result = analyze_video_lab(
                video,
                (int(x - 20) if False else 70, 25, 60, 60),
                mode="motion",
                analysis_id="live-ball-accuracy",
                parameters={"processing_max_dim": 320},
            )
        motion = result.get("motion_model") or {}
        self.assertTrue(motion.get("gravity_fit"), "free-flight gravity fit should be present")
        self.assertAlmostEqual(float(motion["gravity_fit"]["value"]), 1200.0, delta=0.18 * 1200.0)
        self.assertGreaterEqual(len(motion.get("arc_fits") or []), 2)
        credible = [arc for arc in motion["arc_fits"] if arc.get("fit_credible", True)]
        self.assertGreaterEqual(len(credible), 2)
        self.assertTrue(all(arc["r_squared_y"] > 0.9 for arc in credible[:2]))
        self.assertTrue(any(arc.get("position_fit_points") for arc in credible))
        self.assertTrue(any(arc.get("residual_points") for arc in credible))
        graphs = {graph["recipe_id"]: graph for graph in result.get("graphs") or []}
        for recipe in ("velocity_time", "acceleration_time", "velocity_vs_s", "acceleration_vs_s"):
            self.assertEqual(graphs[recipe]["status"], "computed")
        self.assertTrue(any(series["role"] == "fit" for series in graphs["velocity_time"]["series"]))
        self.assertTrue(any(series["role"] == "fit" for series in graphs["position_time"]["series"]))
        self.assertTrue(any(series["role"] == "fit" for series in graphs["acceleration_time"]["series"]))
        if "kinematics_fit_residuals" in graphs:
            self.assertEqual(graphs["kinematics_fit_residuals"]["status"], "computed")
            self.assertTrue(any(series["id"].startswith("residual_arc_") for series in graphs["kinematics_fit_residuals"]["series"]))
        world3d = result.get("world3d") or {}
        if depth_model_available():
            self.assertEqual(world3d.get("provider"), "midas_depth_cpu")
            self.assertEqual(world3d.get("status"), "depth_estimated")
            surface = world3d.get("surface") or {}
            self.assertGreater(surface.get("rows", 0), 8)
            self.assertGreater(surface.get("cols", 0), 8)
            self.assertGreater(len(world3d.get("object_trajectory") or []), 20)
            self.assertTrue(all(item.get("position") is not None for item in world3d["object_trajectory"][:10]))
        else:
            self.assertIn(world3d.get("provider"), {"opencv_sfm", "midas_depth_cpu"})
        self.assertFalse(world3d.get("world_frame", {}).get("scale_calibrated", False))


class World3DTests(unittest.TestCase):
    def test_monocular_depth_backend_builds_textured_surface_when_model_available(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_depth import depth_model_available
        from metron_3d import reconstruct_video_world3d

        if not depth_model_available():
            self.skipTest("MiDaS ONNX model not present (run tools/download_depth_model.py)")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "static.avi"
            if not _static_camera_video(video):
                self.skipTest("MJPG encoder unavailable")
            payload = reconstruct_video_world3d(
                video,
                observations=[
                    {"timestamp_s": 0.2, "u": 0.4, "v": 0.5, "normalized": True},
                    {"timestamp_s": 0.7, "u": 0.6, "v": 0.5, "normalized": True},
                ],
            )
        self.assertEqual(payload["provider"], "midas_depth_cpu")
        self.assertEqual(payload["status"], "depth_estimated")
        self.assertFalse(payload["world_frame"]["scale_calibrated"])
        self.assertEqual(payload["accuracy"]["depth_status"], "monocular_relative_depth_prior")
        surface = payload.get("surface") or {}
        self.assertGreater(surface.get("rows", 0), 4)
        self.assertGreater(surface.get("cols", 0), 4)
        self.assertGreater(len(surface.get("points", [])), 100)
        self.assertEqual(len(payload["object_trajectory"]), 2)
        self.assertTrue(all(item["status"] == "monocular_depth_prior_at_tracked_pixel" for item in payload["object_trajectory"]))
        self.assertTrue(any("monocular" in item for item in payload["limitations"]))

    def test_static_camera_is_labelled_bearing_only_and_not_metric(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_3d import reconstruct_video_world3d

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "static.avi"
            if not _static_camera_video(video):
                self.skipTest("MJPG encoder unavailable")
            with mock.patch.dict(os.environ, {"METRON_DEPTH_ENABLED": "0"}, clear=False):
                payload = reconstruct_video_world3d(
                    video,
                    observations=[
                        {"timestamp_s": 0.2, "u": 0.4, "v": 0.5, "normalized": True},
                        {"timestamp_s": 0.7, "u": 0.6, "v": 0.5, "normalized": True},
                    ],
                )
        self.assertEqual(payload["provider"], "opencv_sfm")
        self.assertEqual(payload["status"], "static_camera_bearing_only")
        self.assertFalse(payload["world_frame"]["scale_calibrated"])
        self.assertFalse(payload["world_frame"]["depth_recoverable"])
        self.assertGreater(payload["point_cloud"]["count"], 0)
        self.assertEqual(len(payload["object_trajectory"]), 2)
        self.assertTrue(all(item["status"] == "fronto_parallel_bearing_only" for item in payload["object_trajectory"]))
        self.assertTrue(any("depth" in item for item in payload["warnings"]))

    def test_moving_camera_cpu_fallback_reconstructs_scene_and_poses(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_3d import reconstruct_video_world3d

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "pan.avi"
            if not _moving_camera_video(video):
                self.skipTest("MJPG encoder unavailable")
            with mock.patch.dict(os.environ, {"METRON_3D_BACKEND": "opencv_sfm"}, clear=False):
                payload = reconstruct_video_world3d(
                    video,
                    observations=[
                        {"timestamp_s": 0.5, "u": 0.5, "v": 0.5, "normalized": True},
                        {"timestamp_s": 1.2, "u": 0.6, "v": 0.55, "normalized": True},
                    ],
                )
        self.assertEqual(payload["provider"], "opencv_sfm")
        self.assertEqual(payload["status"], "reconstructed")
        self.assertGreaterEqual(len(payload["camera"]["poses"]), 2)
        self.assertGreater(payload["point_cloud"]["count"], 8)
        self.assertTrue(payload["accuracy"]["scale_calibrated"] is False)
        self.assertTrue(any(item["status"] == "estimated_from_local_scene_depth" for item in payload["object_trajectory"]))
        self.assertTrue(any("arbitrary" in item or "scale" in item for item in payload["limitations"]))

    def test_gentle_panning_camera_yields_dense_reconstruction(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_3d import reconstruct_video_world3d

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "gentle.avi"
            if not _gentle_pan_video(video):
                self.skipTest("MJPG encoder unavailable")
            with mock.patch.dict(os.environ, {"METRON_3D_BACKEND": "opencv_sfm"}, clear=False):
                payload = reconstruct_video_world3d(
                    video,
                    observations=[
                        {"timestamp_s": 0.5, "u": 0.5, "v": 0.5, "normalized": True},
                        {"timestamp_s": 1.5, "u": 0.6, "v": 0.55, "normalized": True},
                    ],
                )
        # Regression: gentle pans just under 0.4 % of the sampled frame
        # diagonal per keyframe were rejected by the parallax gate and came
        # back as static_camera_bearing_only with a 700-point cloud.
        self.assertEqual(payload["provider"], "opencv_sfm")
        self.assertNotEqual(payload["status"], "static_camera_bearing_only")
        self.assertIn(payload["status"], {"reconstructed", "sparse_scene_only"})
        self.assertGreaterEqual(len(payload["camera"]["poses"]), 2)
        self.assertGreater(payload["point_cloud"]["count"], 1500)
        self.assertIsNotNone(payload["accuracy"]["reprojection_error_px_median"])

    def test_gaussian_splat_export_matches_inria_ply_layout(self):
        from metron_3d import gaussian_splats_from_world3d, gaussian_splats_to_ply

        payload = {
            "point_cloud": {
                "count": 3,
                "points": [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
                "colors": [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            }
        }
        splats = gaussian_splats_from_world3d(payload)
        self.assertEqual(splats["count"], 3)
        self.assertEqual(splats["positions"].shape, (3, 3))
        self.assertTrue(np.isfinite(splats["scales"]).all())
        self.assertTrue((splats["scales"] > 0).all())
        self.assertEqual(splats["rotations"].shape, (3, 4))
        data = gaussian_splats_to_ply(splats)
        header, body = data.split(b"end_header\n", 1)
        header_text = header.decode("ascii")
        self.assertIn("format binary_little_endian 1.0", header_text)
        self.assertIn("element vertex 3", header_text)
        for prop in ("x", "f_dc_0", "opacity", "scale_0", "rot_3"):
            self.assertIn(f"property float {prop}\n", header_text)
        self.assertEqual(len(body), 3 * 17 * 4)
        # Empty clouds still serialise to a valid vertex-less PLY.
        empty = gaussian_splats_from_world3d({"point_cloud": {"points": [], "colors": []}})
        self.assertEqual(empty["count"], 0)
        self.assertIn(b"element vertex 0", gaussian_splats_to_ply(empty))

    def test_external_command_adapter_uses_result_contract(self):
        from metron_3d import reconstruct_video_world3d

        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            script = work / "fake_3d.py"
            script.write_text(
                "import json, sys\n"
                "out = sys.argv[2]\n"
                "payload = {\n"
                "  'provider': 'vggt', 'status': 'reconstructed', 'heavy_lifting_project': 'facebookresearch/vggt',\n"
                "  'camera': {'poses': [{'frame_index': 0, 'timestamp_s': 0.0, 'position': [0, 0, 0]}], 'trajectory': [[0, 0, 0]]},\n"
                "  'point_cloud': {'points': [[0, 0, 1], [1, 0, 2]], 'colors': [[255, 0, 0], [0, 255, 0]]},\n"
                "  'observations': [{'timestamp_s': 0.1, 'position': [0.1, 0.2, 0.3], 'confidence': 0.9}],\n"
                "  'world_frame': {'scale': 'arbitrary', 'units': 'model_units', 'scale_calibrated': False},\n"
                "  'accuracy': {'frames': 1},\n"
                "}\n"
                "open(out + '/result.json', 'w').write(json.dumps(payload))\n",
                encoding="utf-8",
            )
            video = work / "dummy.mp4"
            video.write_bytes(b"not-read-by-fake-backend")
            command = f'{sys.executable} "{script}" {{video}} {{output_dir}} {{observations}}'
            env = {
                "METRON_3D_ENABLED": "1",
                "METRON_3D_BACKEND": "external",
                "METRON_3D_COMMAND": command,
            }
            with mock.patch.dict(os.environ, env, clear=False):
                payload = reconstruct_video_world3d(video)
        self.assertEqual(payload["provider"], "external")
        self.assertEqual(payload["status"], "reconstructed")
        self.assertFalse(payload["fallback_used"])
        self.assertEqual(payload["point_cloud"]["count"], 2)
        self.assertEqual(payload["object_trajectory"][0]["position"], [0.1, 0.2, 0.3])
        self.assertEqual(payload["provenance"]["heavy_lifting_project"], "facebookresearch/vggt")
        self.assertFalse(payload["accuracy"]["scale_calibrated"])

    def test_configured_lingbot_failure_falls_back_honestly(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV/NumPy unavailable")
        from metron_3d import reconstruct_video_world3d

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "static.avi"
            if not _static_camera_video(video):
                self.skipTest("MJPG encoder unavailable")
            env = {
                "METRON_3D_ENABLED": "1",
                "METRON_3D_BACKEND": "lingbot-map",
                "LINGBOT_MAP_PYTHON": "",
                "LINGBOT_MAP_MODEL": "",
                "METRON_3D_FALLBACK_OPENCV": "1",
                "METRON_DEPTH_ENABLED": "0",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                payload = reconstruct_video_world3d(video)
        self.assertEqual(payload["provider"], "opencv_sfm")
        self.assertEqual(payload["requested_provider"], "lingbot-map")
        self.assertTrue(payload["fallback_used"])
        self.assertIn("failed", payload["warnings"][0])
        self.assertIn("lingbot", payload["provider_error"].lower())


if __name__ == "__main__":
    unittest.main()
