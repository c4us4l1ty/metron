"""End-to-end tests for Roadmap Stages 3-7 completion."""

import io
import json
import math
import os
import random
import struct
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

from metron_analysis import (
    ExperimentError,
    ModelSelectionError,
    UncertaintyError,
    compare_models,
    plan_experiment,
    plan_model_discriminating_observation,
    propagate_error_budget,
    rank_uncertainty_drivers,
    run_prospective_validation,
)
from metron_domains import DomainError, analyze_domain, describe_domains, validate_domain_result
from metron_video.channels import ChannelError, align_channels

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


def _linear_csv() -> str:
    rows = ["id,source_id,timestamp_s,x_px,y_px"]
    for index in range(8):
        timestamp = round(index * 0.1, 3)
        rows.append(f"f{index},clip,{timestamp},{10 + 40 * timestamp:.4f},{80 - 15 * timestamp:.4f}")
    return "\n".join(rows) + "\n"


def _bounce_csv() -> str:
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


def _write_test_wav(path: Path, *, duration_s: float = 1.5, sample_rate: int = 8000) -> Path:
    frames = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        values = []
        for index in range(frames):
            timestamp = index / sample_rate
            envelope = 0.05 + (0.8 if abs(timestamp - 0.7) < 0.03 else 0.0)
            sample = envelope * math.sin(2.0 * math.pi * 440.0 * timestamp)
            values.append(int(max(-1.0, min(1.0, sample)) * 32767))
        handle.writeframes(b"".join(struct.pack("<h", value) for value in values))
    return path


def _pulse_series(center_s: float, *, duration_s: float = 1.5, step_s: float = 0.01) -> list[dict]:
    return [
        {
            "timestamp_s": round(index * step_s, 6),
            "value": 0.04 + 0.85 * math.exp(-0.5 * ((index * step_s - center_s) / 0.015) ** 2),
        }
        for index in range(int(round(duration_s / step_s)) + 1)
    ]


class Stage4StoreUnitTests(unittest.TestCase):
    def test_store_migration_schema_version(self):
        from metron_api.world_store import WorldStore

        with tempfile.TemporaryDirectory() as directory:
            store = WorldStore(Path(directory) / "worlds.sqlite3")
            self.assertEqual(store.schema_version, 2)
            store.close()


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class RoadmapApiTests(unittest.TestCase):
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
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = JobStore(Path(self.temp.name) / "jobs")
        self.app = create_app(store=self.store)
        self.client = TestClient(self.app)

    def analyze(self, analysis_id: str, csv_text: str, **extra):
        response = self.client.post(
            "/v1/analyses",
            json={"analysis_id": analysis_id, "input": {"type": "csv", "csv_text": csv_text}, **extra},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_stage3_uncertainty_endpoints(self):
        payload = self.analyze(
            "budget-world", _linear_csv(),
            calibration={
                "reference_px": 100.0, "reference_m": 1.0, "origin_x": 0.0, "origin_y": 0.0,
            },
        )
        envelope = payload["result"]
        propagated = self.client.post(
            "/v1/uncertainties/propagate",
            json={
                "result": envelope,
                "calibration_relative_uncertainty": 0.02,
                "timing_uncertainty_s": 0.002,
                "tracking_position_uncertainty": 0.5,
                "tracking_correlation_time_s": 0.05,
            },
        )
        self.assertEqual(propagated.status_code, 200, propagated.text)
        body = propagated.json()
        self.assertEqual(body["report_kind"], "error_budget")
        velocity = next(
            item for item in body["measurements"] if item["measurement_id"] == "trajectory-velocity-fit"
        )
        self.assertIsNotNone(velocity["combined_half_width"])
        self.assertIsNotNone(velocity["statistical_half_width"])
        for index in range(len(velocity["combined_half_width"])):
            self.assertGreaterEqual(
                velocity["combined_half_width"][index], velocity["statistical_half_width"][index]
            )
        self.assertIn("calibration", velocity["systematic_components"])
        by_world = self.client.post(
            "/v1/uncertainties/propagate",
            json={"analysis_id": "budget-world", "uncertainty": {"calibration_relative_uncertainty": 0.02}},
        )
        self.assertEqual(by_world.status_code, 200, by_world.text)
        bad = self.client.post(
            "/v1/uncertainties/propagate",
            json={"result": envelope, "calibration_relative_uncertainty": -1},
        )
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(bad.json()["error"]["code"], "uncertainty_error")

    def test_stage6_domains_and_model_comparison_endpoints(self):
        domains = {entry["domain"] for entry in describe_domains()}
        self.assertTrue({"earth", "neuroscience", "chemistry", "mechanics"} <= domains)
        listing = self.client.get("/v1/domains")
        self.assertEqual(listing.status_code, 200)
        self.assertIn("earth", {item["domain"] for item in listing.json()["domains"]})

        times = [index * 0.1 for index in range(100)]
        values = [10.0 + 0.5 * t + 3.0 * math.cos(2.0 * math.pi * t - 0.7) for t in times]
        earth = self.client.post(
            "/v1/domains/earth/seasonal_trend",
            json={
                "analysis_id": "earth-api",
                "input": {"type": "series", "x": times, "y": values},
                "parameters": {"period": 1.0},
            },
        )
        self.assertEqual(earth.status_code, 200, earth.text)
        measured = {item["id"]: item for item in earth.json()["measurements"]}
        self.assertAlmostEqual(measured["trend-slope"]["value"][0], 0.5, places=5)
        self.assertAlmostEqual(measured["seasonal-amplitude"]["value"][0], 3.0, places=4)
        self.assertAlmostEqual(measured["seasonal-phase"]["value"][0], 0.7, places=4)
        self.assertTrue(validate_domain_result(earth.json()))

        rng = random.Random(3)
        spike_times = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
        trace_t = [index * 0.001 for index in range(1001)]
        trace_y = [
            rng.gauss(0.0, 0.2)
            + sum(5.0 * math.exp(-0.5 * ((t - center) / 0.005) ** 2) for center in spike_times)
            for t in trace_t
        ]
        neuro = self.client.post(
            "/v1/domains/neuroscience/spike_rate",
            json={
                "analysis_id": "neuro-api",
                "input": {"type": "series", "x": trace_t, "y": trace_y},
                "parameters": {"threshold_sigma": 4.5},
            },
        )
        self.assertEqual(neuro.status_code, 200, neuro.text)
        neuro_measured = {item["id"]: item for item in neuro.json()["measurements"]}
        self.assertEqual(int(neuro_measured["spike-count"]["value"][0]), 6)
        self.assertAlmostEqual(neuro_measured["firing-rate"]["value"][0], 6.0, delta=0.1)
        self.assertEqual(len(neuro.json()["events"]), 6)
        self.assertEqual(
            neuro_measured["firing-rate"]["uncertainty_status"]["status"], "quantified"
        )

        comparison = self.client.post(
            "/v1/models/compare",
            json={
                "analysis_id": "model-api",
                "input": {
                    "type": "csv",
                    "csv_text": "x,y\n" + "\n".join(
                        f"{index * 0.2},{2 + 1.5 * index * 0.2 - 0.3 * (index * 0.2) ** 2:.6f}"
                        for index in range(40)
                    ) + "\n",
                },
            },
        )
        self.assertEqual(comparison.status_code, 200, comparison.text)
        comparison_body = comparison.json()
        self.assertEqual(comparison_body["best_model"], "quadratic")
        valid_weights = [
            item["weight"] for item in comparison_body["models"] if item["fit_status"] == "ok"
        ]
        self.assertAlmostEqual(sum(valid_weights), 1.0, places=9)
        forbidden = self.client.post(
            "/v1/models/compare",
            json={"input": {"type": "csv", "path": "/etc/passwd"}},
        )
        self.assertEqual(forbidden.status_code, 403)
        bad_model = self.client.post(
            "/v1/models/compare",
            json={"input": {"type": "series", "x": [1, 1, 1, 1], "y": [1, 2, 3, 4]}},
        )
        self.assertEqual(bad_model.status_code, 422)

    def test_stage7_experiment_endpoints_and_validation(self):
        plan_response = self.client.post(
            "/v1/experiments/plan",
            json={
                "mode": "parameter_estimation",
                "model": "linear",
                "existing_x": [0, 1, 2, 3],
                "budget": 2,
                "objective": "D",
                "lower": -2,
                "upper": 10,
                "candidate_count": 120,
            },
        )
        self.assertEqual(plan_response.status_code, 200, plan_response.text)
        plan_body = plan_response.json()
        self.assertEqual(len(plan_body["planned_times"]), 2)
        self.assertLess(
            plan_body["expected_design"]["target_variance"],
            plan_body["existing_design"]["target_variance"],
        )

        discrimination = self.client.post(
            "/v1/experiments/plan",
            json={
                "mode": "model_discrimination",
                "input": {
                    "type": "csv",
                    "csv_text": "x,y\n" + "\n".join(
                        f"{index * 0.2},{2 + 1.5 * index * 0.2 - 0.3 * (index * 0.2) ** 2:.6f}"
                        for index in range(40)
                    ) + "\n",
                },
                "model_a": "linear",
                "model_b": "quadratic",
                "budget": 1,
            },
        )
        self.assertEqual(discrimination.status_code, 200, discrimination.text)
        self.assertEqual(discrimination.json()["report_kind"], "model_discrimination_plan")
        self.assertEqual(len(discrimination.json()["selected_times"]), 1)

        analyze = self.analyze(
            "drivers-world", _linear_csv(),
            calibration={
                "reference_px": 100.0, "reference_m": 1.0, "origin_x": 0.0, "origin_y": 0.0,
            },
        )
        drivers = self.client.post(
            "/v1/experiments/plan",
            json={
                "analysis_id": "drivers-world",
                "calibration_relative_uncertainty": 0.05,
                "timing_uncertainty_s": 0.0001,
            },
        )
        self.assertEqual(drivers.status_code, 200, drivers.text)
        driver_body = drivers.json()
        self.assertEqual(driver_body["report_kind"], "uncertainty_driver_ranking")
        self.assertEqual(driver_body["dominant_driver"], "calibration")
        self.assertAlmostEqual(
            sum(item["variance_share"] for item in driver_body["drivers"]), 1.0, places=6
        )

        invalid = self.client.post("/v1/experiments/plan", json={"existing_x": [0, 0], "model": "linear"})
        self.assertEqual(invalid.status_code, 422)


class Stage6UnitTests(unittest.TestCase):
    def test_earth_and_neuroscience_units_validate_over_time(self):
        times = [index * 0.1 for index in range(80)]
        values = [5.0 - 0.2 * t + 2.0 * math.cos(2.0 * math.pi * t - 0.4) for t in times]
        result = analyze_domain(
            "earth", "seasonal_trend",
            input_spec={"type": "series", "x": times, "y": values},
            parameters={"period": 1.0}, analysis_id="earth-unit",
        )
        self.assertTrue(validate_domain_result(result))
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measured["trend-slope"]["value"][0], -0.2, places=6)
        self.assertAlmostEqual(measured["seasonal-amplitude"]["value"][0], 2.0, places=4)
        with self.assertRaises(DomainError):
            analyze_domain(
                "earth", "seasonal_trend",
                input_spec={"type": "series", "x": times[:4], "y": values[:4]},
                analysis_id="earth-too-short",
            )
        with self.assertRaises(DomainError):
            analyze_domain(
                "earth", "seasonal_trend",
                input_spec={"type": "series", "x": times, "y": values},
                parameters={"period": 0}, analysis_id="earth-bad-period",
            )

        # Millisecond trace with two clean spikes and an explicit threshold.
        trace_t = [index * 1.0 for index in range(500)]
        trace_y = [
            0.05 * math.sin(index) + 6.0 * math.exp(-0.5 * ((index - 100) / 3.0) ** 2)
            + 6.0 * math.exp(-0.5 * ((index - 350) / 3.0) ** 2)
            for index in range(500)
        ]
        ms_result = analyze_domain(
            "neuroscience", "spike_rate",
            input_spec={"type": "series", "x": trace_t, "y": trace_y},
            parameters={"time_unit": "ms", "threshold": 2.0, "min_interval_s": 0.01},
            analysis_id="neuro-ms",
        )
        ms_measured = {item["id"]: item for item in ms_result["measurements"]}
        self.assertEqual(ms_measured["firing-rate"]["unit"], "Hz")
        self.assertEqual(ms_measured["spike-count"]["value"], [2.0])
        self.assertAlmostEqual(
            ms_measured["firing-rate"]["value"][0], 2.0 / 0.499, delta=0.01
        )
        self.assertEqual(len(ms_result["events"]), 2)
        self.assertAlmostEqual(ms_result["events"][0]["time"], 0.100, delta=0.002)
        with self.assertRaises(DomainError):
            analyze_domain(
                "neuroscience", "spike_rate",
                input_spec={"type": "series", "x": [0, 1, 2, 3, 4], "y": [1, 1, 1, 1, 1]},
                analysis_id="neuro-flat",
            )

    def test_model_selection_ranking_skips_and_discrimination(self):
        rng = random.Random(7)
        xs = [index * 0.1 for index in range(60)]
        quadratic = [1.0 + 0.4 * x - 0.08 * x * x + rng.gauss(0.0, 0.02) for x in xs]
        report = compare_models(xs, quadratic)
        self.assertEqual(report["best_model"], "quadratic")
        self.assertTrue(report["weights_sum_to_one"])
        self.assertIn("quadratic", report["ranking"][:2])
        best = next(item for item in report["models"] if item["name"] == "quadratic")
        self.assertLess(abs(best["parameters"]["curvature"] + 0.08), 0.02)
        self.assertTrue(best["assumptions"])
        self.assertTrue(best["limitations"])
        self.assertIn("residual_series", best)
        self.assertIn("worst_residual", best)

        sinusoidal = [2.0 + 1.5 * math.cos(2.0 * math.pi * x / 3.0) for x in xs]
        report_sin = compare_models(xs, sinusoidal)
        self.assertEqual(report_sin["best_model"], "sinusoid")
        sinusoid = next(item for item in report_sin["models"] if item["name"] == "sinusoid")
        self.assertAlmostEqual(sinusoid["parameters"]["period"], 3.0, delta=0.05)

        mixed_sign = [math.sin(x) for x in xs]
        report_mixed = compare_models(xs, mixed_sign)
        exponential = next(item for item in report_mixed["models"] if item["name"] == "exponential")
        self.assertEqual(exponential["fit_status"], "not_applicable")
        with self.assertRaises(ModelSelectionError):
            compare_models([1, 1, 1, 1], [1, 2, 3, 4])
        with self.assertRaises(ModelSelectionError):
            compare_models([0, 1, 2, 3], [5, 5, 5, 5])

        discrimination = plan_model_discriminating_observation(
            xs, quadratic, model_a="linear", model_b="quadratic", budget=2
        )
        self.assertEqual(len(discrimination["selected_times"]), 2)
        first = discrimination["top_candidates"][0]
        self.assertGreater(first["standardized_separation"], 1.0)


class Stage7UnitTests(unittest.TestCase):
    def test_greedy_planning_matches_brute_force_single_step(self):
        for objective in ("D", "A", "c"):
            plan = plan_experiment(
                [0.0, 0.5, 1.0, 2.0, 3.0],
                model="linear",
                candidate_x=[-1.0, 0.0, 1.0, 2.0, 4.0, 6.0],
                budget=1,
                objective=objective,
                target_parameter="slope",
                noise_sigma=0.5,
            )
            self.assertEqual(len(plan["planned_times"]), 1)
            self.assertLessEqual(
                plan["expected_design"]["target_variance"],
                plan["existing_design"]["target_variance"] + 1e-12,
            )
            # The selected point must be optimal among single-point candidates under the criterion.
            best_time = plan["planned_times"][0]
            single = next(
                step for step in plan["steps"] if step["step"] == 1
            )
            self.assertEqual(single["selected_time"], best_time)
            if objective == "c":
                target = "slope"
                candidate_differences = []
                base = plan["existing_design"]["parameter_variances"]
                for candidate in [-1.0, 0.0, 1.0, 2.0, 4.0, 6.0]:
                    single_plan = plan_experiment(
                        [0.0, 0.5, 1.0, 2.0, 3.0],
                        model="linear",
                        candidate_x=[candidate],
                        budget=1,
                        objective="c",
                        target_parameter=target,
                        noise_sigma=0.5,
                    )
                    candidate_differences.append(
                        (single_plan["expected_design"]["target_variance"], candidate)
                    )
                self.assertAlmostEqual(
                    min(candidate_differences)[0],
                    plan["expected_design"]["target_variance"],
                    places=12,
                )
        with self.assertRaises(ExperimentError):
            plan_experiment([0, 0], model="linear", budget=1)
        with self.assertRaises(ExperimentError):
            plan_experiment([0, 1, 2], model="cubic", budget=1)
        with self.assertRaises(ExperimentError):
            plan_experiment([0, 1, 2], model="linear", budget=0)

    def test_prospective_validation_passes_and_driver_ranking(self):
        for model in ("linear", "quadratic"):
            result = run_prospective_validation(model=model, trials=60, budget=2, seed=5)
            self.assertTrue(result["summary"]["passed"], result["summary"])
            self.assertLess(
                result["summary"]["planned_mean_slope_variance"],
                result["summary"]["random_mean_slope_variance"],
            )
        with self.assertRaises(ExperimentError):
            run_prospective_validation(trials=2)
        # Driver ranking on a constructed budget.
        envelope = {
            "schema_version": 3,
            "analysis_id": "rank",
            "world_model": {
                "observations": [
                    {"id": f"o{index}", "timestamp_s": index * 0.1}
                    for index in range(6)
                ],
                "entities": [],
                "calibrations": [{
                    "calibration_id": "cal", "source_frame": "image_px",
                    "world_frame": "calibrated_plane_m", "origin_px": [0.0, 0.0],
                    "meters_per_pixel": 0.01,
                }],
                "measurements": [{
                    "id": "trajectory-velocity-fit", "quantity": "mean_coordinate_velocity",
                    "value": [1.0, 0.0], "uncertainty": [0.01, 0.01],
                    "unit": "m/s", "coordinate_frame": "calibrated_plane_m",
                    "status": "calibrated_estimate", "event_status": "indeterminate",
                    "method": "ols", "evidence_ids": [f"o{i}" for i in range(6)],
                    "limitations": ["test"],
                    "uncertainty_status": {"status": "quantified", "method": "t", "confidence_level": 0.95, "assumptions": []},
                }],
                "relationships": [], "event_hypotheses": [],
            },
        }
        ranking = rank_uncertainty_drivers(envelope, calibration_relative_uncertainty=0.04)
        self.assertEqual(ranking["dominant_driver"], "calibration")
        self.assertAlmostEqual(sum(item["variance_share"] for item in ranking["drivers"]), 1.0)
        self.assertTrue(all(item["suggested_action"] for item in ranking["drivers"]))

