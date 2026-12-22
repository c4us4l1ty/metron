"""Astronomy domain: dominant periodicity in unevenly sampled light curves."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from metron_api.stats import t_critical_two_sided

from .base import (
    DomainError,
    param_float,
    param_int,
    build_domain_result,
    make_measurement,
    not_quantified,
    quantified,
    resolve_xy,
)

TIME_ALIASES = ["time_days", "time_day", "bjd", "hjd", "jd", "time_h", "time_s", "time", "t", "x"]
FLUX_ALIASES = ["flux", "relative_flux", "normalized_flux", "brightness", "magnitude", "mag", "signal", "y"]


def _design_terms(times: np.ndarray, frequencies: np.ndarray):
    angles = 2.0 * np.pi * frequencies[:, None] * times[None, :]
    cos_matrix = np.cos(angles)
    sin_matrix = np.sin(angles)
    scc = np.sum(cos_matrix * cos_matrix, axis=1)
    sss = np.sum(sin_matrix * sin_matrix, axis=1)
    scs = np.sum(cos_matrix * sin_matrix, axis=1)
    det = scc * sss - scs * scs
    det = np.where(np.abs(det) < 1e-18, 1e-18, det)
    return cos_matrix, sin_matrix, scc, sss, scs, det


def _scan_power(y: np.ndarray, cos_matrix, sin_matrix, scc, sss, scs, det):
    rhs_c = cos_matrix @ y
    rhs_s = sin_matrix @ y
    beta_c = (sss * rhs_c - scs * rhs_s) / det
    beta_s = (scc * rhs_s - scs * rhs_c) / det
    power = beta_c * rhs_c + beta_s * rhs_s
    return power, beta_c, beta_s


def analyze_periodicity(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=FLUX_ALIASES, notes=notes)
    if len(xs) < 8:
        raise DomainError("periodicity analysis requires at least eight observations")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    order = sorted(range(len(xs)), key=lambda index: xs[index])
    xs = [xs[index] for index in order]
    ys = [ys[index] for index in order]
    if any(second <= first for first, second in zip(xs, xs[1:])):
        raise DomainError("periodicity time values must be strictly increasing (duplicate times not allowed)")
    times = np.asarray(xs, dtype=np.float64)
    values = np.asarray(ys, dtype=np.float64)
    span = float(times[-1] - times[0])
    if span <= 0.0:
        raise DomainError("time span must be positive")
    intervals = np.diff(times)
    median_dt = float(np.median(intervals))
    if median_dt <= 0.0:
        raise DomainError("median time spacing must be positive")
    min_period = parameters.get("min_period")
    max_period = parameters.get("max_period")
    min_period = max(2.5 * median_dt, 0.02 * span) if min_period is None else float(min_period)
    max_period = 0.9 * span if max_period is None else float(max_period)
    if not (math.isfinite(min_period) and math.isfinite(max_period)) or min_period <= 0.0 or max_period <= min_period:
        raise DomainError("require 0 < min_period < max_period with finite values")
    grid_size = param_int(parameters, "frequency_grid", 1200)
    if grid_size < 64 or grid_size > 50000:
        raise DomainError("frequency_grid must be within [64, 50000]")
    bootstrap_count = param_int(parameters, "bootstrap_samples", 48)
    if bootstrap_count < 8 or bootstrap_count > 500:
        raise DomainError("bootstrap_samples must be within [8, 500]")
    seed = param_int(parameters, "seed", 0)

    f_min = 1.0 / max_period
    f_max = 1.0 / min_period
    frequencies = np.linspace(f_min, f_max, grid_size)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        centered_times = times - times.mean()
        centered_values = values - values.mean()
        stt = float(centered_values @ centered_values)
        if not math.isfinite(stt):
            raise DomainError("flux magnitudes are too large for a stable periodicity analysis")
        if stt <= 0.0:
            raise DomainError("signal has zero variance; periodicity is not identifiable")
        terms = _design_terms(centered_times, frequencies)
        cos_matrix, sin_matrix, scc, sss, scs, det = terms
        power, beta_c, beta_s = _scan_power(centered_values, cos_matrix, sin_matrix, scc, sss, scs, det)
        if not np.isfinite(power).all():
            raise DomainError("numeric overflow in periodogram; flux magnitudes are too large")
        best_index = int(np.argmax(power))
        best_frequency = float(frequencies[best_index])
    if 0 < best_index < len(frequencies) - 1:
        left, center, right = power[best_index - 1], power[best_index], power[best_index + 1]
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-18:
            offset = 0.5 * (left - right) / denominator
            if abs(offset) <= 1.0:
                step = float(frequencies[1] - frequencies[0])
                best_frequency = float(np.clip(frequencies[best_index] + offset * step, f_min, f_max))
    # Refine coefficients at the refined frequency.
    cos_best = np.cos(2.0 * np.pi * best_frequency * centered_times)
    sin_best = np.sin(2.0 * np.pi * best_frequency * centered_times)
    design = np.vstack([cos_best, sin_best]).T
    beta_c_best, beta_s_best = np.linalg.lstsq(design, centered_values, rcond=None)[0]
    model_values = beta_c_best * cos_best + beta_s_best * sin_best
    residuals = centered_values - model_values
    sse = float(residuals @ residuals)
    r_squared = max(0.0, 1.0 - sse / stt)
    amplitude = float(math.hypot(beta_c_best, beta_s_best))
    phase = float(math.atan2(-beta_s_best, beta_c_best))
    period = 1.0 / best_frequency

    rng = np.random.default_rng(seed)
    bootstrap_periods: list[float] = []
    for _ in range(bootstrap_count):
        sampled_residuals = residuals[rng.integers(0, len(residuals), size=len(residuals))]
        synthetic = model_values + sampled_residuals
        power_b, _, _ = _scan_power(synthetic, cos_matrix, sin_matrix, scc, sss, scs, det)
        index_b = int(np.argmax(power_b))
        frequency_b = float(frequencies[index_b])
        if 0 < index_b < len(frequencies) - 1:
            left, center, right = power_b[index_b - 1], power_b[index_b], power_b[index_b + 1]
            denominator = left - 2.0 * center + right
            if abs(denominator) > 1e-18:
                offset = 0.5 * (left - right) / denominator
                if abs(offset) <= 1.0:
                    step = float(frequencies[1] - frequencies[0])
                    frequency_b = float(np.clip(frequencies[index_b] + offset * step, f_min, f_max))
        bootstrap_periods.append(1.0 / frequency_b)
    period_bootstrap_std = float(np.std(bootstrap_periods, ddof=1))
    try:
        critical = t_critical_two_sided(1.0 - confidence_level, float(bootstrap_count - 1))
    except ValueError as error:  # pragma: no cover - defensive
        raise DomainError(str(error)) from error
    period_half_width = float(critical * period_bootstrap_std)
    frequency_half_width = period_half_width / (period * period)
    frequency = best_frequency
    evidence_ids = [f"obs-{index}" for index in range(len(xs))]
    warnings: list[str] = []
    if best_index in (0, len(frequencies) - 1) or best_frequency <= f_min * 1.01 or best_frequency >= f_max * 0.99:
        warnings.append("dominant frequency is near the search boundary; extend min_period/max_period to check")
    if r_squared < 0.3:
        warnings.append(f"dominant sinusoid explains little variance (R²={r_squared:.3f}); periodicity may be weak or non-sinusoidal")
    # A single extreme point can dominate total variance and drag the
    # periodogram peak/amplitude with it while still yielding a high R².
    _max_sq_dev = float(np.max(centered_values * centered_values)) if len(centered_values) else 0.0
    if stt > 0.0 and _max_sq_dev / stt > 0.5:
        warnings.append(
            f"a single observation contributes {_max_sq_dev / stt:.0%} of total variance; "
            "period/amplitude may be driven by one outlier rather than a repeating signal"
        )
    assumptions = [
        "signal is modeled as a single sinusoid plus exchangeable residuals",
        "sampling times are exact and free of timing-systematic error",
        "residual bootstrap preserves the observed residual distribution",
    ]
    measurements = [
        make_measurement(
            "periodicity-period",
            "astronomy.dominant_period",
            [float(period)],
            uncertainty=[float(period_half_width)],
            uncertainty_status=quantified(
                "least_squares_sinusoid_periodogram_residual_bootstrap",
                confidence_level,
                assumptions,
            ),
            unit=x_label,
            method="least_squares_sinusoid_grid_search_with_residual_bootstrap",
            evidence_ids=evidence_ids,
            limitations=[
                "only one dominant sinusoidal period is searched; harmonics/multiple periods are not separated",
                "period uncertainty assumes residual bootstrap captures timing/noise structure",
                "alias periods from sampling cadence are not exhaustively tested",
            ],
        ),
        make_measurement(
            "periodicity-frequency",
            "astronomy.dominant_frequency",
            [float(frequency)],
            uncertainty=[float(frequency_half_width)],
            uncertainty_status=quantified(
                "delta_method_from_bootstrap_period",
                confidence_level,
                assumptions + ["frequency = 1 / period"],
            ),
            unit=f"1/{x_label}",
            method="inverse_period",
            evidence_ids=evidence_ids,
            limitations=["frequency uncertainty inherits bootstrap period assumptions"],
        ),
        make_measurement(
            "periodicity-amplitude",
            "astronomy.sinusoid_amplitude",
            [float(amplitude)],
            uncertainty=None,
            uncertainty_status=not_quantified("amplitude interval is not computed by this bootstrap estimator"),
            unit=y_label,
            method="least_squares_sinusoid_fit",
            evidence_ids=evidence_ids,
            limitations=["amplitude is half peak-to-peak amplitude about the mean in a single-sinusoid model"],
        ),
        make_measurement(
            "periodicity-r-squared",
            "astronomy.sinusoid_r_squared",
            [float(r_squared)],
            uncertainty=None,
            uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
            unit="dimensionless",
            method="least_squares_sinusoid_fit",
            evidence_ids=evidence_ids,
            limitations=["R² does not establish a physical period or rule out red noise"],
        ),
    ]
    return build_domain_result(
        analysis_id=analysis_id,
        domain="astronomy",
        operation="periodicity",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters={
            **parameters,
            "min_period": min_period,
            "max_period": max_period,
            "frequency_grid": grid_size,
            "bootstrap_samples": bootstrap_count,
            "seed": seed,
        },
        measurements=measurements,
        models=[{
            "model": "sinusoid_plus_mean",
            "equation": f"{y_label} = mean + amplitude * cos(2*pi*{x_label}/period + phase)",
            "frequency": frequency,
            "period": period,
            "amplitude": amplitude,
            "phase_at_mean_time_rad": phase,
            "r_squared": r_squared,
            "residual_rms": math.sqrt(sse / len(xs)),
            "observation_count": len(xs),
            "frequency_grid": [f_min, f_max, grid_size],
            "bootstrap_samples": bootstrap_count,
            "bootstrap_period_std": period_bootstrap_std,
            "confidence_level": confidence_level,
        }],
        events=[],
        warnings=notes + warnings,
        limitations=[
            "periodogram searches a single sinusoid, not arbitrary periodic waveforms",
            "false-alarm probability and red-noise significance are not computed",
            "irregular sampling and window aliases require cadence-aware validation",
        ],
        provenance={"estimator": "least_squares_sinusoid_grid_search", "bootstrap_seed": seed},
    )


__all__ = ["analyze_periodicity"]
