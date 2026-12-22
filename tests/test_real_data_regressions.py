"""Regression and statistical-accuracy tests motivated by real-data validation."""

import math
import random
import unittest
from types import SimpleNamespace

from metron_domains import DomainError, analyze_domain, validate_domain_result
from metron_video.timing import source_timing_from_points


class RealDataParsingRegressionTests(unittest.TestCase):
    def test_csv_with_metadata_columns_blank_header_and_auto_delimiter(self):
        # Text metadata columns and a blank index header must not break numeric selection.
        csv_text = (
            ',state,conc,rate\n'
            '1,treated,0.02,76\n'
            '2,treated,0.06,97\n'
            '3,treated,0.20,120\n'
            '4,treated,0.56,150\n'
            '5,treated,1.10,170\n'
        )
        result = analyze_domain(
            "biology", "michaelis_menten",
            input_spec={"type": "csv", "csv_text": csv_text},
            parameters={"x_column": "conc", "y_column": "rate"},
            analysis_id="metadata-columns",
        )
        self.assertTrue(validate_domain_result(result))
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertGreater(measured["mm-vmax"]["value"][0], 0.0)
        self.assertGreater(measured["mm-km"]["value"][0], 0.0)

        tsv = "# comment line\ntime_min\tod600\n0\t0.1\n10\t0.15\n20\t0.22\n30\t0.33\n40\t0.5\n"
        tsv_result = analyze_domain(
            "biology", "growth",
            input_spec={"type": "csv", "csv_text": tsv},
            analysis_id="tsv-input",
        )
        self.assertEqual(tsv_result["input_summary"]["observation_count"], 5)
        semicolon = "time;value\n0;1\n1;0.8\n2;0.64\n3;0.512\n4;0.4096\n"
        semicolon_result = analyze_domain(
            "physics", "decay",
            input_spec={"type": "csv", "csv_text": semicolon},
            analysis_id="semicolon-input",
        )
        measured_decay = {item["id"]: item for item in semicolon_result["measurements"]}
        self.assertAlmostEqual(measured_decay["decay-rate"]["value"][0], math.log(1.25), places=5)


class DomainAccuracyRegressionTests(unittest.TestCase):
    def test_gaussian_peak_with_sloped_background_recovers_center(self):
        xs = [300.0 + index for index in range(500)]
        ys = [
            2.0 + 0.004 * (x - 300.0) + 5.0 * math.exp(-0.5 * ((x - 520.0) / 12.0) ** 2)
            for x in xs
        ]
        result = analyze_domain(
            "chemistry", "spectrum",
            input_spec={"type": "series", "x": xs, "y": ys},
            parameters={"min_prominence_fraction": 0.05},
            analysis_id="sloped-baseline",
        )
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertAlmostEqual(measured["peak-1-center"]["value"][0], 520.0, delta=0.3)
        self.assertEqual(measured["peak-1-center"]["uncertainty_status"]["status"], "quantified")
        model = result["models"][0]
        self.assertTrue(model["fit_ok"])
        self.assertAlmostEqual(model["fwhm"], 2.35482 * 12.0, delta=0.5)

    def test_michaelis_menten_nls_is_accurate_with_noise(self):
        rng = random.Random(7)
        true_vmax, true_km = 180.0, 0.8
        substrate = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        velocity = [
            true_vmax * s / (true_km + s) + rng.gauss(0.0, 2.0)
            for s in substrate
        ]
        result = analyze_domain(
            "biology", "michaelis_menten",
            input_spec={"type": "series", "x": substrate, "y": velocity},
            analysis_id="mm-noisy",
        )
        measured = {item["id"]: item for item in result["measurements"]}
        vmax = measured["mm-vmax"]["value"][0]
        km = measured["mm-km"]["value"][0]
        self.assertLess(abs(vmax - true_vmax) / true_vmax, 0.08)
        self.assertLess(abs(km - true_km) / true_km, 0.2)
        self.assertEqual(measured["mm-vmax"]["uncertainty_status"]["status"], "quantified")
        self.assertEqual(measured["mm-km"]["uncertainty_status"]["status"], "quantified")

    def test_oscillation_periodogram_recovers_dominant_mixed_tide_period(self):
        # Realistic mixed semidiurnal signal: dominant M2 12.42h + diurnal 24h + noise.
        rng = random.Random(11)
        times = [index * 0.1 for index in range(3600)]
        values = [
            math.cos(2.0 * math.pi * time / 12.4206)
            + 0.45 * math.cos(2.0 * math.pi * time / 24.0 + 0.7)
            + rng.gauss(0.0, 0.03)
            for time in times
        ]
        result = analyze_domain(
            "physics", "oscillation",
            input_spec={"type": "series", "x": times, "y": values},
            parameters={"min_peak_fraction": 0.1},
            analysis_id="mixed-tide",
        )
        measured = {item["id"]: item for item in result["measurements"]}
        period = measured["oscillation-period"]["value"][0]
        self.assertLess(abs(period - 12.4206) / 12.4206, 0.005)
        self.assertEqual(measured["oscillation-period"]["uncertainty_status"]["status"], "quantified")
        self.assertGreaterEqual(len(result["events"]), 20)


class NeuroscienceRobustnessTests(unittest.TestCase):
    def test_duplicate_timestamps_collapse_and_preserve_spike_count(self):
        # Two spikes on a 0.1 ms grid with repeated rows and an appended sentinel.
        times = []
        values = []
        for index in range(1200):
            time_ms = index * 0.1
            voltage = -70.0 + (1.0 * index / 1200.0)
            if 30.0 <= time_ms <= 34.0 or 95.0 <= time_ms <= 99.0:
                voltage = 35.0
            times.append(time_ms)
            values.append(voltage)
            if index in (100, 400, 800):
                times.append(time_ms)
                values.append(voltage)
        result = analyze_domain(
            "neuroscience", "spike_rate",
            input_spec={"type": "series", "x": times, "y": values},
            parameters={"time_unit": "ms", "threshold": 0.0},
            analysis_id="duplicate-times",
        )
        self.assertTrue(validate_domain_result(result))
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measured["spike-count"]["value"], [2.0])
        self.assertEqual(result["models"][0]["duplicate_timestamps_collapsed"], 3)
        self.assertEqual(result["input_summary"]["observation_count"], 1200)
        self.assertTrue(any("duplicate timestamp" in warning for warning in result["warnings"]))

    def test_subthreshold_trace_reports_zero_spikes_not_error(self):
        times = [index * 0.5 for index in range(200)]
        values = [-65.0 + 0.2 * math.sin(index / 9.0) for index in range(200)]
        result = analyze_domain(
            "neuroscience", "spike_rate",
            input_spec={"type": "series", "x": times, "y": values},
            parameters={"time_unit": "ms"},
            analysis_id="no-spikes",
        )
        self.assertTrue(validate_domain_result(result))
        measured = {item["id"]: item for item in result["measurements"]}
        self.assertEqual(measured["spike-count"]["value"], [0.0])
        self.assertEqual(measured["firing-rate"]["value"], [0.0])
        self.assertEqual(measured["firing-rate"]["status"], "estimated")
        self.assertIsNone(measured["firing-rate"]["uncertainty"])
        self.assertEqual(measured["firing-rate"]["uncertainty_status"]["status"], "not_quantified")
        self.assertIsNone(measured["mean-isi"]["value"])
        self.assertEqual(measured["mean-isi"]["status"], "indeterminate")
        self.assertTrue(any("no upward threshold crossings" in warning for warning in result["warnings"]))

    def test_unsorted_timestamps_are_sorted_and_degenerate_signals_rejected(self):
        # Unsorted rows are reordered by time before detection, so the same two
        # spikes are recovered regardless of input row order.
        times = [index * 0.5 for index in range(100)]
        values = [-65.0 + 0.1 * index for index in range(100)]
        values[20] = 40.0
        values[70] = 40.0
        order = list(reversed(range(len(times))))
        unsorted_result = analyze_domain(
            "neuroscience", "spike_rate",
            input_spec={
                "type": "series",
                "x": [times[index] for index in order],
                "y": [values[index] for index in order],
            },
            parameters={"time_unit": "ms", "threshold": 0.0},
            analysis_id="unsorted",
        )
        measured = {item["id"]: item for item in unsorted_result["measurements"]}
        self.assertEqual(measured["spike-count"]["value"], [2.0])
        self.assertTrue(validate_domain_result(unsorted_result))

        # Degenerate inputs still produce clean domain errors, not crashes.
        with self.assertRaises(DomainError):
            analyze_domain(
                "neuroscience", "spike_rate",
                input_spec={"type": "series", "x": [0.0] * 10, "y": [0.0] * 10},
                parameters={"time_unit": "s"},
                analysis_id="zero-span",
            )
        with self.assertRaises(DomainError):
            analyze_domain(
                "neuroscience", "spike_rate",
                input_spec={"type": "series", "x": list(range(10)), "y": [5.0] * 10},
                parameters={"time_unit": "s"},
                analysis_id="constant-signal",
            )


class TimingRegressionTests(unittest.TestCase):
    def test_source_timing_ignores_omitted_frame_gaps(self):
        points = [
            SimpleNamespace(frame_index=0, timestamp_s=0.0),
            SimpleNamespace(frame_index=3, timestamp_s=0.3),
            SimpleNamespace(frame_index=5, timestamp_s=0.5),
            SimpleNamespace(frame_index=11, timestamp_s=1.1),
        ]
        timing = source_timing_from_points(points)
        self.assertLess(timing["jitter_cv"], 1e-12)
        self.assertTrue(timing["is_uniform"])
        self.assertEqual(timing["duplicate_count"], 0)
        # Actual non-uniform source clocks must still be detected.
        jittered = [
            SimpleNamespace(frame_index=0, timestamp_s=0.0),
            SimpleNamespace(frame_index=1, timestamp_s=0.1),
            SimpleNamespace(frame_index=2, timestamp_s=0.3),
            SimpleNamespace(frame_index=3, timestamp_s=0.35),
        ]
        self.assertFalse(source_timing_from_points(jittered)["is_uniform"])


class ParameterValidationRegressionTests(unittest.TestCase):
    def test_invalid_parameters_raise_domain_error_not_runtime_error(self):
        cases = [
            ("chemistry", "spectrum", {"type": "series", "x": [1, 2, 3, 4, 5], "y": [1, 2, 3, 2, 1]}, {"max_peaks": "bad"}),
            ("materials", "stress_strain", {"type": "series", "x": [0, 1, 2, 3], "y": [0, 1, 2, 3]}, {"strain_max": "bad"}),
            ("physics", "oscillation", {"type": "series", "x": [0, 1, 2, 3, 4, 5, 6], "y": [0, 1, 0, 1, 0, 1, 0]}, {"frequency_grid": "bad"}),
            ("astronomy", "periodicity", {"type": "series", "x": list(range(10)), "y": [1] * 10}, {"bootstrap_samples": "bad"}),
        ]
        for domain, operation, input_spec, parameters in cases:
            with self.assertRaises(DomainError):
                analyze_domain(domain, operation, input_spec=input_spec, parameters=parameters, analysis_id="bad")


class MonteCarloCoverageTests(unittest.TestCase):
    def test_nominal_95_interval_coverage_across_scalar_domains(self):
        rng = random.Random(123)
        trials = 120

        def coverage(estimator, truth_generator, input_generator, measurement_id):
            covered = 0
            for _ in range(trials):
                truth = truth_generator()
                result = estimator(input_generator(truth, rng))
                measured = {item["id"]: item for item in result["measurements"]}[measurement_id]
                value = measured["value"][0]
                half = measured["uncertainty"][0]
                if abs(value - truth) <= half:
                    covered += 1
            return covered / trials

        calibration_coverage = coverage(
            lambda payload: analyze_domain(
                "chemistry", "calibration",
                input_spec={"type": "series", "x": payload[0], "y": payload[1]},
                analysis_id="mc-cal",
            ),
            lambda: 1.5 + 1.5 * rng.random(),
            lambda slope, r: (
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                [0.1 + slope * x + r.gauss(0.0, 0.02) for x in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]],
            ),
            "calibration-slope",
        )
        growth_coverage = coverage(
            lambda payload: analyze_domain(
                "biology", "growth",
                input_spec={"type": "series", "x": payload[0], "y": payload[1]},
                analysis_id="mc-growth",
            ),
            lambda: 0.25 + 0.5 * rng.random(),
            lambda rate, r: (
                [index * 0.5 for index in range(12)],
                [0.2 * math.exp(rate * index * 0.5 + r.gauss(0.0, 0.02)) for index in range(12)],
            ),
            "growth-rate",
        )
        decay_coverage = coverage(
            lambda payload: analyze_domain(
                "physics", "decay",
                input_spec={"type": "series", "x": payload[0], "y": payload[1]},
                analysis_id="mc-decay",
            ),
            lambda: 0.1 + 0.5 * rng.random(),
            lambda rate, r: (
                [index * 0.5 for index in range(14)],
                [100.0 * math.exp(-rate * index * 0.5 + r.gauss(0.0, 0.02)) for index in range(14)],
            ),
            "decay-rate",
        )
        material_coverage = coverage(
            lambda payload: analyze_domain(
                "materials", "stress_strain",
                input_spec={"type": "series", "x": payload[0], "y": payload[1]},
                analysis_id="mc-material",
            ),
            lambda: 50.0 + 150.0 * rng.random(),
            lambda modulus, r: (
                [index * 0.01 for index in range(10)],
                [modulus * index * 0.01 + r.gauss(0.0, 0.1) for index in range(10)],
            ),
            "elastic-modulus",
        )
        for name, value in (
            ("calibration", calibration_coverage),
            ("growth", growth_coverage),
            ("decay", decay_coverage),
            ("materials", material_coverage),
        ):
            self.assertGreaterEqual(value, 0.85, f"{name} interval coverage {value:.3f} below 0.85")
            self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
