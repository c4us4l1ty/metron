"""Ground-truth physics recovery: known g and restitution in, measure error.

The synthetic track is piecewise-exact: each free-flight segment is an
analytic parabola, contact happens exactly at the floor, and restitution is
applied to the velocity AT contact. On this data the estimator must recover:

* gravity to within 2% (pooled shared-acceleration fit),
* restitution to within 8% (pooled shared-impact-baseline apex-height
  regression), across restitution 0.45-0.95, fps 15-60 and g 600-1600.

These tolerances are generous relative to the observed error (<=0.2% on the
current algorithm) so the test pins behaviour without being brittle; it is
the regression net for the impact-baseline, stable-quadratic and
credible-arc fixes.
"""

from __future__ import annotations

import unittest

import numpy as np

from metron_kinematics import compute_arc_fits, detect_bounces


def ideal_bounce_track(
    gravity: float,
    restitution: float,
    fps: int,
    *,
    duration_s: float = 5.0,
    y0: float = 60.0,
    floor: float = 380.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise-exact ballistic bounce train (image y increases downward)."""
    dt = 1.0 / fps
    times = np.arange(0.0, duration_s, dt)
    ys = np.full_like(times, np.nan)
    xs = 100.0 + 40.0 * times
    intervals: list[tuple[float, float, float, float]] = []
    cur_t, cur_y, cur_v = 0.0, y0, 0.0
    for _ in range(400):
        a, b, c = 0.5 * gravity, cur_v, cur_y - floor
        disc = max(b * b - 4.0 * a * c, 0.0)
        if cur_v >= 0.0:
            tau = (-b + np.sqrt(disc)) / (2.0 * a)
            if tau <= 1e-9:
                break  # resting on the floor
            t_star = cur_t + tau
            intervals.append((cur_t, min(t_star, duration_s), cur_y, cur_v))
            if t_star >= duration_s:
                break
            cur_t, cur_y, cur_v = t_star, floor, -restitution * (cur_v + gravity * tau)
        else:
            tau_apex = -cur_v / gravity
            y_apex = cur_y + cur_v * tau_apex + 0.5 * gravity * tau_apex * tau_apex
            tau = tau_apex + np.sqrt(2.0 * max(floor - y_apex, 0.0) / gravity)
            t_star = cur_t + tau
            intervals.append((cur_t, min(t_star, duration_s), cur_y, cur_v))
            if t_star >= duration_s or tau <= 0.5 * dt:
                break  # bounce train converged below the frame rate
            cur_t, cur_y, cur_v = t_star, floor, -restitution * abs(cur_v)
    for t0, t1, y_start, v_start in intervals:
        mask = (times >= t0 - 1e-12) & (times < t1 - 1e-12)
        tau = times[mask] - t0
        ys[mask] = y_start + v_start * tau + 0.5 * gravity * tau * tau
    unsettled = np.isnan(ys)
    if unsettled.any():
        ys[unsettled] = floor  # settled: rest on the floor
    return times, ys, xs


class GroundTruthPhysicsTests(unittest.TestCase):
    SCENARIOS = [
        # (gravity px/s^2, restitution, fps)
        (900.0, 0.75, 30),
        (900.0, 0.60, 60),
        (1600.0, 0.80, 30),
        (900.0, 0.85, 30),
        (800.0, 0.78, 20),
        (900.0, 0.65, 30),
        (900.0, 0.90, 30),
        (700.0, 0.55, 30),
        (1200.0, 0.70, 60),
        (900.0, 0.75, 24),
        (600.0, 0.50, 30),
        (900.0, 0.45, 30),
        (1500.0, 0.95, 60),
        (800.0, 0.70, 15),
        (1100.0, 0.62, 25),
    ]

    def _recover(self, gravity: float, restitution: float, fps: int) -> dict:
        times, ys, xs = ideal_bounce_track(gravity, restitution, fps)
        bounces = detect_bounces(times, ys)
        self.assertGreaterEqual(len(bounces), 2, "bounce detection found too few impacts")
        return compute_arc_fits(times, xs, ys, bounces)

    def test_gravity_recovers_within_two_percent(self):
        for gravity, restitution, fps in self.SCENARIOS:
            with self.subTest(g=gravity, e=restitution, fps=fps):
                out = self._recover(gravity, restitution, fps)
                self.assertIsNotNone(out["gravity_fit"], "gravity fit missing")
                value = float(out["gravity_fit"]["value"])
                self.assertLess(
                    abs(value / gravity - 1.0), 0.02,
                    f"g={gravity} recovered {value} (fps={fps}, e={restitution})",
                )

    def test_restitution_recovers_within_eight_percent(self):
        for gravity, restitution, fps in self.SCENARIOS:
            with self.subTest(g=gravity, e=restitution, fps=fps):
                out = self._recover(gravity, restitution, fps)
                self.assertIsNotNone(out["restitution_fit"], "restitution fit missing")
                value = float(out["restitution_fit"]["value"])
                self.assertLess(
                    abs(value / restitution - 1.0), 0.08,
                    f"e={restitution} recovered {value} (g={gravity}, fps={fps})",
                )

    def test_restitution_never_exceeds_one_on_passive_bounces(self):
        # A passive bounce cannot create energy; on exact data no scenario
        # may report e > 1 (the old per-impact median produced e up to 1.03).
        for gravity, restitution, fps in self.SCENARIOS:
            with self.subTest(g=gravity, e=restitution, fps=fps):
                out = self._recover(gravity, restitution, fps)
                value = float(out["restitution_fit"]["value"])
                self.assertLessEqual(value, 1.0)
                self.assertGreater(value, 0.0)

    def test_pooled_fit_reports_diagnostics(self):
        out = self._recover(900.0, 0.75, 30)
        gravity = out["gravity_fit"]
        self.assertEqual(gravity["method"], "pooled_shared_acceleration_ballistic_fit")
        self.assertGreaterEqual(gravity["arc_count"], 2)
        restitution = out["restitution_fit"]
        self.assertIn("pooled_shared_impact_baseline", restitution["method"])
        self.assertTrue(restitution["height_pairs"])
        for h_fall, h_rebound in restitution["height_pairs"]:
            self.assertGreater(h_fall, 0.0)
            self.assertGreater(h_rebound, 0.0)

    def test_nonfinite_track_yields_no_garbage_arcs(self):
        # Degenerate input (fall-through / non-finite samples) must not put
        # NaN or inf into the arc payload (JSON allow_nan=False would fail).
        import json

        times = np.arange(0.0, 2.0, 1.0 / 30.0)
        ys = np.full_like(times, 60.0)
        ys[10:14] = np.inf
        ys[20] = np.nan
        xs = 100.0 + 40.0 * times
        out = compute_arc_fits(times, xs, ys, [])
        json.dumps(out, allow_nan=False)
        for arc in out["arc_fits"]:
            self.assertTrue(np.isfinite(arc["acceleration_y"]))
            self.assertTrue(np.isfinite(arc["r_squared_y"]))
            self.assertTrue(np.isfinite(arc["residual_rms"]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
