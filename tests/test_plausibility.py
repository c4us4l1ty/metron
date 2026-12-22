"""Log-space plausibility checks plus the contract fixes they rely on.

Covers: log10 divergence vs surface gravity, uncalibrated-unit honesty,
frame-index time-base detection, the motion-correlation matcher, inline
observation frame rejection, and calibrated unit unification.
"""

import unittest

import numpy as np

from metron_plausibility import (
    assess_gravity,
    gravity_divergence_warnings,
    is_metric_acceleration_unit,
    log10_divergence,
)


class LogDivergenceTests(unittest.TestCase):
    def test_decade_distance_is_symmetric(self):
        self.assertAlmostEqual(log10_divergence(98.1, 9.81), 1.0, places=6)
        self.assertAlmostEqual(log10_divergence(9.81, 98.1), 1.0, places=6)
        self.assertAlmostEqual(log10_divergence(9.81, 9.81), 0.0, places=6)

    def test_non_positive_or_missing_inputs_are_none(self):
        self.assertIsNone(log10_divergence(0.0, 9.81))
        self.assertIsNone(log10_divergence(None, 9.81))
        self.assertIsNone(log10_divergence(float("nan"), 9.81))
        self.assertIsNone(log10_divergence(-1.0, 9.81))

    def test_unit_detection(self):
        self.assertTrue(is_metric_acceleration_unit("m/s²"))
        self.assertTrue(is_metric_acceleration_unit("m/s^2"))
        self.assertTrue(is_metric_acceleration_unit("M/S^2"))
        self.assertFalse(is_metric_acceleration_unit("px/s²"))
        self.assertFalse(is_metric_acceleration_unit(None))


class GravityAssessmentTests(unittest.TestCase):
    def test_uncalibrated_units_never_fake_a_ratio(self):
        report = assess_gravity(1200.0, unit="px/s²")
        self.assertEqual(report["status"], "uncalibrated_units")
        self.assertIsNone(report["log10_divergence"])
        self.assertIsNone(report["ratio"])
        self.assertIn("spatial calibration", " ".join(report["likely_causes"]))
        self.assertTrue(report["remediation"])
        warnings = gravity_divergence_warnings(report)
        self.assertEqual(len(warnings), 1)
        self.assertIn("px/s²", warnings[0])

    def test_metric_plausible_report_is_quiet(self):
        report = assess_gravity(9.4, unit="m/s²")
        self.assertEqual(report["status"], "plausible")
        self.assertLess(report["log10_divergence"], 0.30)
        self.assertEqual(gravity_divergence_warnings(report), [])

    def test_orders_of_magnitude_report_names_causes(self):
        report = assess_gravity(9806.65, unit="m/s²")  # 1000x high
        self.assertEqual(report["status"], "orders_of_magnitude")
        self.assertAlmostEqual(report["log10_divergence"], 3.0, places=3)
        warnings = gravity_divergence_warnings(report)
        self.assertEqual(len(warnings), 1)
        self.assertIn("log10 divergence 3.00", warnings[0])
        self.assertIn("fps", warnings[0])

    def test_missing_value_is_not_available(self):
        report = assess_gravity(None, unit="m/s²")
        self.assertEqual(report["status"], "not_available")
        self.assertEqual(gravity_divergence_warnings(report), [])


class KinematicsWiringTests(unittest.TestCase):
    def _ballistic_track(self, g_px_s2: float = 980.0):
        times = np.linspace(0.0, 1.0, 30)
        ys = 40.0 + 60.0 * times + 0.5 * g_px_s2 * times ** 2
        xs = 10.0 + 40.0 * times
        return times, xs, ys

    def test_gravity_fit_carries_plausibility_in_image_units(self):
        from metron_kinematics import compute_arc_fits

        times, xs, ys = self._ballistic_track()
        result = compute_arc_fits(times, xs, ys, [])
        self.assertTrue(result["gravity_fit"])
        plausibility = result["gravity_fit"]["plausibility"]
        self.assertEqual(plausibility["status"], "uncalibrated_units")
        self.assertIsNone(plausibility["log10_divergence"])

    def test_calibrated_gravity_lands_near_reference(self):
        from metron_kinematics import compute_arc_fits

        # 100 px/m: g = 980 px/s² -> 9.8 m/s².
        times, xs, ys = self._ballistic_track(g_px_s2=980.0)
        result = compute_arc_fits(
            times, xs, ys, [],
            length_scale=0.01, length_unit="m", speed_unit="m/s",
            acceleration_unit="m/s²",
        )
        plausibility = result["gravity_fit"]["plausibility"]
        self.assertEqual(plausibility["status"], "plausible")
        self.assertLess(plausibility["log10_divergence"], 0.30)


class TimingHeuristicTests(unittest.TestCase):
    def test_frame_index_like_timestamps_are_flagged(self):
        from metron_video.timing import analyze_timestamps

        report = analyze_timestamps([0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertTrue(any("frame indices" in w for w in report.warnings()))

    def test_real_seconds_are_not_flagged(self):
        from metron_video.timing import analyze_timestamps

        report = analyze_timestamps([round(i / 30.0, 6) for i in range(12)])
        self.assertFalse(any("frame indices" in w for w in report.warnings()))


class MotionCorrelationTests(unittest.TestCase):
    def test_uniform_track_produces_samples(self):
        from metron_api.channel_alignment import _motion_correlation

        observations = [
            {"timestamp_s": round(index * 0.1, 3),
             "coordinates": [2.0 * index, 3.0 * index * index]}
            for index in range(8)
        ]
        envelope = {"world_model": {"observations": observations}}
        pairs = tuple(
            (item["timestamp_s"], item["timestamp_s"], float(index))
            for index, item in enumerate(observations)
        )
        result = _motion_correlation(envelope, pairs)
        self.assertEqual(result["samples"], 8)
        self.assertIsNotNone(result["pearson_r_speed"])
        self.assertIsNotNone(result["pearson_r_vertical_speed"])


class FrameContractTests(unittest.TestCase):
    def test_inline_observations_reject_foreign_frames(self):
        from metron_api.kernel import KernelError
        from metron_api.service import observations_to_csv

        with self.assertRaises(KernelError):
            observations_to_csv([
                {"id": "a", "source_id": "s", "timestamp_s": 0.0,
                 "coordinates": [1.0, 2.0], "coordinate_frame": "calibrated_plane_m"},
                {"id": "b", "source_id": "s", "timestamp_s": 1.0,
                 "coordinates": [2.0, 3.0], "coordinate_frame": "calibrated_plane_m"},
            ])

    def test_image_px_observations_still_serialize(self):
        from metron_api.service import observations_to_csv

        text = observations_to_csv([
            {"id": "a", "source_id": "s", "timestamp_s": 0.0, "coordinates": [1.0, 2.0]},
        ])
        self.assertIn("id,source_id,timestamp_s,x_px,y_px", text)


class CalibratedUnitTests(unittest.TestCase):
    def test_every_calibrated_measurement_reports_si_units(self):
        from metron_api.kernel import python_fallback

        rows = ["id,source_id,timestamp_s,x_px,y_px"]
        for index in range(8):
            t = index * 0.1
            y = 60.0 + 100.0 * t + 0.5 * 200.0 * t * t
            rows.append(f"f{index},clip,{t:.2f},{20 + 40 * t:.4f},{y:.4f}")
        envelope = python_fallback(
            "\n".join(rows) + "\n",
            analysis_id="units",
            calibration={"reference_px": 100.0, "reference_m": 1.0,
                         "origin_x": 0.0, "origin_y": 0.0},
        )
        units = {
            item["id"]: item["unit"]
            for item in envelope["world_model"]["measurements"]
        }
        self.assertEqual(units["trajectory-velocity-fit"], "m/s")
        self.assertEqual(units["quadratic-velocity"], "m/s")
        self.assertEqual(units["quadratic-acceleration"], "m/s^2")
        self.assertEqual(units["bounce-velocity-change"], "m/s")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
