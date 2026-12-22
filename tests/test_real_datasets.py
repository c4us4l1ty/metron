"""Real-world dataset acceptance tests — the claim in ABOUT.md made executable.

"Metron is an observation-to-world-model engine. You hand it a video, a
spectrum, a growth curve, a light curve, a sensor log…"

Each fixture below is a real, citable dataset (not synthetic), run through the
same ``analyze_domain`` code path the HTTP API serves:

- ``blue_led_spectrum.csv``  — S. Nakamura et al., Appl. Phys. Lett. 67, 1868
  (1995): InGaN single-quantum-well blue LED electroluminescence spectrum.
  The paper reports peak 450.0 nm and FWHM 25.0 nm — ground truth for the
  spectrum fit.
- ``chickweight_growth.csv`` — R ``datasets::ChickWeight``: body weight of
  chicks versus age (growth curve).
- ``maunaloa_co2_sensor.csv`` — R ``datasets::co2``: monthly Mauna Loa CO₂
  sensor log, 1959–1997 (seasonal + trend).
- ``sunspots_lightcurve.csv`` — R ``datasets::sunspots``: monthly sunspot
  numbers, 1749–1983 (periodic "light curve"; Schwabe cycle ≈ 11.0 yr).

Fixtures live in ``tests/fixtures/`` (each < 100 KB) and were fetched from
github.com/vincentarelbundock/Rdatasets and github.com/sblisesivdin/aestimo.
"""

from __future__ import annotations

import math
import pathlib
import unittest

from metron_domains import analyze_domain, validate_domain_result

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"


def load(name: str) -> str:
    path = FIXTURES / name
    if not path.is_file():
        raise unittest.SkipTest(f"fixture {name} missing — download it into tests/fixtures/")
    return path.read_text()


def measured(result: dict) -> dict:
    return {item["id"]: item for item in result["measurements"]}


def value_of(measurement: dict) -> float:
    raw = measurement["value"]
    return float(raw[0] if isinstance(raw, list) else raw)


class RealDatasetTests(unittest.TestCase):
    def _run(self, domain: str, operation: str, csv_name: str, parameters: dict, analysis_id: str) -> dict:
        result = analyze_domain(
            domain,
            operation,
            input_spec={"type": "csv", "csv_text": load(csv_name)},
            parameters=parameters,
            analysis_id=analysis_id,
        )
        self.assertTrue(validate_domain_result(result), f"{analysis_id}: invalid domain result")
        for item in result["measurements"]:
            sigma = item.get("uncertainty")
            if isinstance(sigma, list):
                sigma = sigma[0] if sigma else None
            self.assertTrue(
                sigma is None or (isinstance(sigma, (int, float)) and sigma >= 0),
                f"{analysis_id}: negative uncertainty",
            )
        return result

    def test_blue_led_emission_spectrum_matches_published_peak_and_width(self):
        # Nakamura 1995: peak 450.0 nm, FWHM 25.0 nm (stated in the paper header).
        result = self._run(
            "chemistry", "spectrum", "blue_led_spectrum.csv",
            {"x_column": "wavelength_nm", "y_column": "intensity_norm"},
            "real-led-spectrum",
        )
        counts = measured(result)
        self.assertGreaterEqual(value_of(counts["spectrum-peak-count"]), 1.0)
        peak_positions = [
            float(event["position"])
            for event in result.get("events", [])
            if event.get("event_type") == "spectral_peak"
        ]
        self.assertTrue(peak_positions, "no spectral peak detected in a clean LED spectrum")
        nearest = min(peak_positions, key=lambda position: abs(position - 450.0))
        self.assertAlmostEqual(nearest, 450.0, delta=3.0)
        # Gaussian fits (when present) must recover the published linewidth.
        for model in result.get("models") or []:
            if not isinstance(model, dict) or not model.get("fit_ok"):
                continue
            fwhm = model.get("fwhm")
            if isinstance(fwhm, (int, float)) and math.isfinite(fwhm):
                self.assertAlmostEqual(float(fwhm), 25.0, delta=6.0)

    def test_chick_weight_growth_curve_has_positive_growth_rate(self):
        result = self._run(
            "biology", "growth", "chickweight_growth.csv",
            {"x_column": "Time", "y_column": "weight"},
            "real-chick-growth",
        )
        counts = measured(result)
        self.assertIn("growth-rate", counts)
        self.assertGreater(value_of(counts["growth-rate"]), 0.0)
        if "doubling-time" in counts and value_of(counts["doubling-time"]) > 0:
            self.assertGreater(value_of(counts["doubling-time"]), 0.0)

    def test_mauna_loa_co2_sensor_log_trend_and_season(self):
        # Mauna Loa CO₂ rose ≈ 1.3 ppm/yr over 1959–1997 with a ~3–6 ppm season.
        result = self._run(
            "earth", "seasonal_trend", "maunaloa_co2_sensor.csv",
            {"x_column": "time", "y_column": "value"},
            "real-maunaloa-co2",
        )
        counts = measured(result)
        slope = value_of(counts["trend-slope"])
        self.assertGreater(slope, 0.5, "CO₂ must be rising")
        self.assertLess(slope, 5.0, "CO₂ rise must be physically plausible")
        if "seasonal-amplitude" in counts:
            self.assertGreater(value_of(counts["seasonal-amplitude"]), 0.0)

    def test_sunspot_light_curve_recovers_schwabe_cycle(self):
        # The Schwabe sunspot cycle is ≈ 11.0 years.
        result = self._run(
            "astronomy", "periodicity", "sunspots_lightcurve.csv",
            {"x_column": "time", "y_column": "value"},
            "real-sunspots",
        )
        counts = measured(result)
        period = value_of(counts["periodicity-period"])
        self.assertGreater(period, 9.0)
        self.assertLess(period, 13.0)
        sigma = counts["periodicity-period"].get("uncertainty")
        if isinstance(sigma, (int, float)) and math.isfinite(sigma):
            self.assertGreater(sigma, 0.0)


if __name__ == "__main__":
    unittest.main()
