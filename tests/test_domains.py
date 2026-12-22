"""Tests for multi-domain scientific analysis modules and API endpoints."""

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from metron_domains import DomainError, analyze_domain, describe_domains, validate_domain_result

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover
    TestClient = None


class DomainAlgorithmTests(unittest.TestCase):
    def test_chemistry_spectrum_recovers_two_gaussian_peaks(self):
        xs = [350.0 + index for index in range(400)]
        ys = [
            math.exp(-0.5 * ((x - 450.0) / 12.0) ** 2)
            + 0.5 * math.exp(-0.5 * ((x - 620.0) / 18.0) ** 2)
            for x in xs
        ]
        result = analyze_domain(
            "chemistry", "spectrum",
            input_spec={"type": "series", "x": xs, "y": ys},
            parameters={"min_prominence_fraction": 0.05},
            analysis_id="chem-spectrum",
        )
        self.assertTrue(validate_domain_result(result))
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["peak-1-center"]["value"][0], 450.0, places=2)
        self.assertAlmostEqual(measurements["peak-2-center"]["value"][0], 620.0, places=2)
        self.assertAlmostEqual(measurements["peak-1-height"]["value"][0], 1.0, places=2)
        self.assertAlmostEqual(measurements["peak-2-height"]["value"][0], 0.5, places=2)
        self.assertAlmostEqual(measurements["peak-1-fwhm"]["value"][0], 2.35482 * 12.0, delta=0.2)
        self.assertEqual(measurements["peak-1-center"]["uncertainty_status"]["status"], "quantified")
        self.assertEqual(len(result["events"]), 2)
        self.assertEqual(result["events"][0]["event_type"], "spectral_peak")

    def test_chemistry_spectrum_no_peaks_reports_warning_not_fake_peak(self):
        xs = [300.0 + index for index in range(20)]
        ys = [1.0 / (1.0 + index) for index in range(20)]
        result = analyze_domain(
            "chemistry", "spectrum",
            input_spec={"type": "series", "x": xs, "y": ys},
            parameters={"min_prominence_fraction": 0.5},
            analysis_id="chem-flat",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measurements["spectrum-peak-count"]["value"], [0.0])
        self.assertEqual(result["events"], [])
        self.assertTrue(result["warnings"])

    def test_chemistry_calibration_recovers_slope_and_inverse_prediction(self):
        concentration = [0.0, 1.0, 2.0, 3.0]
        absorbance = [0.1 + 0.216 * value for value in concentration]
        result = analyze_domain(
            "chemistry", "calibration",
            input_spec={
                "type": "csv",
                "csv_text": "concentration,absorbance\n" + "\n".join(
                    f"{x},{y}" for x, y in zip(concentration, absorbance)
                ) + "\n",
            },
            parameters={"absorbance": 0.532},
            analysis_id="chem-cal",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["calibration-slope"]["value"][0], 0.216, places=6)
        self.assertAlmostEqual(measurements["calibration-intercept"]["value"][0], 0.1, places=6)
        self.assertAlmostEqual(measurements["calibration-inferred-concentration"]["value"][0], 2.0, places=5)
        self.assertEqual(measurements["calibration-slope"]["uncertainty_status"]["status"], "quantified")
        self.assertEqual(measurements["calibration-inferred-concentration"]["uncertainty_status"]["status"], "quantified")

    def test_biology_growth_rate_and_doubling_time(self):
        times = [index * 0.5 for index in range(10)]
        signals = [0.1 * math.exp(0.45 * time) for time in times]
        result = analyze_domain(
            "biology", "growth",
            input_spec={"type": "series", "x": times, "y": signals},
            analysis_id="bio-growth",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["growth-rate"]["value"][0], 0.45, places=6)
        self.assertAlmostEqual(measurements["doubling-time"]["value"][0], math.log(2) / 0.45, places=5)
        self.assertEqual(measurements["growth-rate"]["uncertainty_status"]["status"], "quantified")

    def test_biology_growth_rejects_nonpositive_signal_when_insufficient(self):
        with self.assertRaises(DomainError):
            analyze_domain(
                "biology", "growth",
                input_spec={"type": "series", "x": [0, 1, 2, 3], "y": [0, 0, 0, 0]},
                analysis_id="bio-bad",
            )

    def test_biology_michaelis_menten_recovers_vmax_and_km(self):
        substrate = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        velocity = [10.0 * s / (2.0 + s) for s in substrate]
        result = analyze_domain(
            "biology", "michaelis_menten",
            input_spec={"type": "series", "x": substrate, "y": velocity},
            analysis_id="bio-mm",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["mm-vmax"]["value"][0], 10.0, places=5)
        self.assertAlmostEqual(measurements["mm-km"]["value"][0], 2.0, places=5)
        self.assertEqual(measurements["mm-vmax"]["uncertainty_status"]["status"], "quantified")

    def test_physics_decay_rate_and_half_life(self):
        times = [index * 0.5 for index in range(15)]
        values = [100.0 * math.exp(-0.2 * time) for time in times]
        result = analyze_domain(
            "physics", "decay",
            input_spec={"type": "series", "x": times, "y": values},
            analysis_id="phys-decay",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["decay-rate"]["value"][0], 0.2, places=6)
        self.assertAlmostEqual(measurements["decay-half-life"]["value"][0], math.log(2) / 0.2, places=5)
        self.assertEqual(measurements["decay-half-life"]["uncertainty_status"]["status"], "quantified")

    def test_physics_oscillation_period_and_damping(self):
        times = [index * 0.05 for index in range(201)]
        values = [2.0 * math.cos(2.0 * math.pi * 0.5 * time) for time in times]
        result = analyze_domain(
            "physics", "oscillation",
            input_spec={"type": "series", "x": times, "y": values},
            analysis_id="phys-osc",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["oscillation-period"]["value"][0], 2.0, delta=0.02)
        self.assertAlmostEqual(measurements["oscillation-frequency"]["value"][0], 0.5, delta=0.01)
        self.assertGreaterEqual(len(result["events"]), 3)

    def test_physics_oscillation_insufficient_peaks_is_indeterminate(self):
        result = analyze_domain(
            "physics", "oscillation",
            input_spec={"type": "series", "x": [0, 1, 2, 3, 4, 5], "y": [0, 1, 0.5, 0.2, 0.1, 0.05]},
            analysis_id="phys-osc-indet",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measurements["oscillation-period"]["status"], "indeterminate")
        self.assertIsNone(measurements["oscillation-period"]["value"])

    def test_astronomy_periodicity_recovers_dominant_period(self):
        rng = np.random.default_rng(1)
        times = np.sort(rng.uniform(0.0, 20.0, 120))
        flux = 1.0 + 0.1 * np.sin(2.0 * np.pi * times / 5.0) + rng.normal(0.0, 0.01, size=len(times))
        result = analyze_domain(
            "astronomy", "periodicity",
            input_spec={"type": "series", "x": list(times), "y": list(flux)},
            parameters={
                "min_period": 0.5,
                "max_period": 15.0,
                "frequency_grid": 600,
                "bootstrap_samples": 24,
                "seed": 7,
            },
            analysis_id="astro-period",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["periodicity-period"]["value"][0], 5.0, delta=0.1)
        self.assertIsNotNone(measurements["periodicity-period"]["uncertainty"])
        self.assertEqual(measurements["periodicity-period"]["uncertainty_status"]["status"], "quantified")
        self.assertGreater(measurements["periodicity-r-squared"]["value"][0], 0.8)

    def test_materials_stress_strain_youngs_modulus(self):
        strain = [index * 0.001 for index in range(10)]
        stress = [200000.0 * value for value in strain]
        result = analyze_domain(
            "materials", "stress_strain",
            input_spec={"type": "series", "x": strain, "y": stress},
            analysis_id="mat-elastic",
        )
        measurements = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measurements["elastic-modulus"]["value"][0], 200000.0, places=3)
        self.assertEqual(measurements["elastic-modulus"]["uncertainty_status"]["status"], "quantified")

    def test_describe_domains_lists_all_science_domains(self):
        domains = {entry["domain"] for entry in describe_domains()}
        self.assertTrue({"chemistry", "biology", "physics", "astronomy", "materials", "mechanics"} <= domains)
        with self.assertRaises(DomainError):
            analyze_domain("alchemy", "transmute", input_spec={"type": "series", "x": [1, 2], "y": [1, 2]})


@unittest.skipIf(TestClient is None, "API extras (fastapi/httpx) are not installed")
class DomainApiTests(unittest.TestCase):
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
        self.client = TestClient(create_app(store=JobStore(Path(self.temp.name) / "jobs")))

    def test_domain_listing_and_chemistry_spectrum_endpoint(self):
        listing = self.client.get("/v1/domains")
        self.assertEqual(listing.status_code, 200)
        names = {item["domain"] for item in listing.json()["domains"]}
        self.assertIn("chemistry", names)
        self.assertIn("astronomy", names)

        xs = [350.0 + index for index in range(300)]
        ys = [
            math.exp(-0.5 * ((x - 500.0) / 14.0) ** 2)
            for x in xs
        ]
        response = self.client.post(
            "/v1/domains/chemistry/spectrum",
            json={
                "analysis_id": "api-spectrum",
                "input": {"type": "series", "x": xs, "y": ys},
                "parameters": {"min_prominence_fraction": 0.05},
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["domain"], "chemistry")
        self.assertEqual(body["operation"], "spectrum")
        self.assertEqual(body["analysis_id"], "api-spectrum")
        measurements = {item["id"]: item for item in body["measurements"]}
        self.assertAlmostEqual(measurements["peak-1-center"]["value"][0], 500.0, delta=0.2)

    def test_domain_api_path_confinement_and_errors(self):
        response = self.client.post(
            "/v1/domains/physics/decay",
            json={"input": {"type": "csv", "path": "/etc/passwd"}},
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"]["code"], "path_not_allowed")
        bad = self.client.post(
            "/v1/domains/physics/decay",
            json={"input": {"type": "series", "x": [0, 1, 2, 3], "y": [1, 1, 1, 1]}},
        )
        self.assertEqual(bad.status_code, 200)
        # Flat signal is valid input but yields indeterminate decay, not fake numbers.
        measurements = {item["id"]: item for item in bad.json()["measurements"]}
        self.assertEqual(measurements["decay-rate"]["status"], "indeterminate")
        invalid = self.client.post(
            "/v1/domains/chemistry/spectrum",
            json={"input": {"type": "series", "x": [1, 2], "y": [1]}},
        )
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(invalid.json()["error"]["code"], "domain_error")
        unknown = self.client.post(
            "/v1/domains/chemistry/unknown",
            json={"input": {"type": "series", "x": [1, 2, 3, 4], "y": [1, 2, 3, 4]}},
        )
        self.assertEqual(unknown.status_code, 404)
        mechanics = self.client.post(
            "/v1/domains/mechanics/video_kinematics",
            json={"input": {"type": "series", "x": [1, 2, 3, 4], "y": [1, 2, 3, 4]}},
        )
        self.assertEqual(mechanics.status_code, 422)

    def test_domain_api_csv_text_and_all_operations(self):
        cases = [
            ("biology", "growth", "time_min,od600\n" + "\n".join(
                f"{i * 10},{0.1 * math.exp(0.02 * i * 10):.6f}" for i in range(8)
            ) + "\n"),
            ("physics", "oscillation", "time_s,angle\n" + "\n".join(
                f"{i * 0.05},{math.cos(2 * math.pi * 0.5 * i * 0.05):.6f}" for i in range(120)
            ) + "\n"),
            ("astronomy", "periodicity", "time_days,flux\n" + "\n".join(
                f"{i * 0.1},{1.0 + 0.1 * math.sin(2 * math.pi * i * 0.1 / 2.0):.6f}" for i in range(100)
            ) + "\n"),
            ("materials", "stress_strain", "strain,stress_mpa\n" + "\n".join(
                f"{i * 0.001},{2.0 * i * 0.001:.6f}" for i in range(8)
            ) + "\n"),
        ]
        for domain, operation, csv_text in cases:
            response = self.client.post(
                f"/v1/domains/{domain}/{operation}",
                json={"input": {"type": "csv", "csv_text": csv_text}},
            )
            self.assertEqual(response.status_code, 200, (domain, operation, response.text))
            self.assertEqual(response.json()["domain"], domain)
            self.assertEqual(response.json()["operation"], operation)


if __name__ == "__main__":
    unittest.main()
