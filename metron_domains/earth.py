"""Earth/environment domain: seasonal trend decomposition in time series.

Fits a linear trend plus one fixed-period sinusoidal seasonal component using
ordinary least squares with Student-t coefficient intervals (delta method for
amplitude and phase). This is intentionally a small, transparent baseline model
for environmental series such as atmospheric CO2, temperature, or hydrology;
it does not model abrupt change points, varying seasonal amplitude, or
multi-harmonic seasonality.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from metron_api.stats import t_critical_two_sided

from .base import (
    DomainError,
    param_float,
    build_domain_result,
    make_measurement,
    not_quantified,
    quantified,
    resolve_xy,
)

TIME_ALIASES = [
    "time_year", "year", "decimal_year", "time_days", "day", "date",
    "time_s", "time", "t", "x",
]
VALUE_ALIASES = [
    "value", "co2", "co2_ppm", "temperature", "temp", "anomaly",
    "precipitation", "discharge", "sea_level", "signal", "y",
]


def analyze_seasonal_trend(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=VALUE_ALIASES, notes=notes)
    if len(xs) < 6:
        raise DomainError("seasonal_trend analysis requires at least six observations")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    period = param_float(parameters, "period", 1.0)
    if not math.isfinite(period) or period <= 0.0:
        raise DomainError("period must be a positive finite number (in the x-axis units)")
    order = sorted(range(len(xs)), key=lambda index: xs[index])
    xs = [xs[index] for index in order]
    ys = [ys[index] for index in order]
    if any(second <= first for first, second in zip(xs, xs[1:])):
        raise DomainError("seasonal_trend time values must be strictly increasing")
    times = np.asarray(xs, dtype=np.float64)
    values = np.asarray(ys, dtype=np.float64)
    origin = float(times[0])
    centered = times - origin
    omega = 2.0 * math.pi / period
    design = np.column_stack([
        np.ones_like(centered),
        centered,
        np.cos(omega * centered),
        np.sin(omega * centered),
    ])
    count = len(times)
    if np.linalg.matrix_rank(design) < 4:
        phases = np.unique(np.round(np.mod(centered, period), 9))
        if len(phases) < 4:
            raise DomainError(
                f"cannot fit a {period:g}-unit cycle to this data: the {count} time values land on only "
                f"{len(phases)} distinct phase(s) inside one period "
                f"(x spans {float(times.min()):g} to {float(times.max()):g}). "
                f"A cycle needs at least four different points within each period — for an annual cycle "
                f"use monthly or daily readings, or pick a longer period."
            )
        raise DomainError(
            "design matrix is rank-deficient: the trend and cycle terms are collinear for this "
            "time spacing; try a different period"
        )
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    predicted = design @ coefficients
    residuals = values - predicted
    sse = float(residuals @ residuals)
    degrees_of_freedom = count - 4
    if degrees_of_freedom < 1:
        raise DomainError("seasonal_trend requires at least five observations for residual variance")
    covariance = (sse / degrees_of_freedom) * np.linalg.inv(design.T @ design)
    try:
        critical = t_critical_two_sided(1.0 - confidence_level, float(degrees_of_freedom))
    except ValueError as error:
        raise DomainError(str(error)) from error
    intercept, slope, cos_coefficient, sin_coefficient = [float(value) for value in coefficients]
    amplitude = math.hypot(cos_coefficient, sin_coefficient)
    if amplitude > 0.0:
        phase = math.atan2(sin_coefficient, cos_coefficient)
        grad_amplitude = np.asarray([
            0.0, 0.0, cos_coefficient / amplitude, sin_coefficient / amplitude,
        ])
        grad_phase = np.asarray([
            0.0, 0.0, -sin_coefficient / (amplitude ** 2),
            cos_coefficient / (amplitude ** 2),
        ])
        amplitude_variance = max(float(grad_amplitude @ covariance @ grad_amplitude), 0.0)
        phase_variance = max(float(grad_phase @ covariance @ grad_phase), 0.0)
        amplitude_half_width = float(critical * math.sqrt(amplitude_variance))
        phase_half_width = float(critical * math.sqrt(phase_variance))
    else:
        phase = 0.0
        amplitude_half_width = None
        phase_half_width = None
    slope_half_width = float(critical * math.sqrt(max(float(covariance[1, 1]), 0.0)))
    intercept_half_width = float(critical * math.sqrt(max(float(covariance[0, 0]), 0.0)))
    mean_value = float(values.mean())
    total_sum_squares = float(np.sum((values - mean_value) ** 2))
    r_squared = (
        1.0 - sse / total_sum_squares
        if total_sum_squares > 0.0 else (1.0 if sse <= 1e-18 else 0.0)
    )
    warnings: list[str] = []
    if r_squared < 0.5:
        warnings.append(
            f"linear-trend plus single-harmonic fit explains little variance (R²={r_squared:.3f}); "
            "model may be misspecified"
        )
    if degrees_of_freedom < 4:
        warnings.append("few residual degrees of freedom; intervals are wide/unstable")
    phase_status = (
        quantified(
            "ols_linear_harmonic_delta_method_student_t",
            confidence_level,
            [
                "series = intercept + linear trend + one fixed-period sinusoid",
                "residuals are independent, zero-mean, equal-variance, and Gaussian",
                "seasonal period is known/fixed, not estimated",
            ],
        )
        if phase_half_width is not None else
        not_quantified("seasonal amplitude is zero; phase is undefined")
    )
    measurements = [
        make_measurement(
            "trend-slope", "earth.trend_slope", [slope],
            uncertainty=[slope_half_width],
            uncertainty_status=quantified(
                "ols_linear_harmonic_student_t", confidence_level,
                [
                    "linear trend plus fixed-period sinusoidal seasonality",
                    "independent equal-variance Gaussian residuals",
                ],
            ),
            unit=f"{y_label}/{x_label}", method="ordinary_least_squares_seasonal_trend",
            evidence_ids=[f"obs-{index}" for index in range(count)],
            limitations=[
                "a single linear trend cannot represent nonlinear or abrupt changes",
                "residual autocorrelation biases ordinary least-squares intervals",
            ],
        ),
        make_measurement(
            "trend-intercept", "earth.trend_value_at_origin", [intercept],
            uncertainty=[intercept_half_width],
            uncertainty_status=quantified(
                "ols_linear_harmonic_student_t", confidence_level,
                ["intercept is the fitted trend value at the first observation time"],
            ),
            unit=y_label, method="ordinary_least_squares_seasonal_trend",
            evidence_ids=[f"obs-{index}" for index in range(count)],
            limitations=["intercept depends on the chosen time origin (first sample)"],
        ),
        make_measurement(
            "seasonal-amplitude", "earth.seasonal_amplitude", [amplitude],
            uncertainty=[amplitude_half_width] if amplitude_half_width is not None else None,
            uncertainty_status=(
                quantified(
                    "ols_linear_harmonic_delta_method_student_t", confidence_level,
                    ["sinusoid amplitude = hypot(cos_coefficient, sin_coefficient)"],
                )
                if amplitude_half_width is not None else
                not_quantified("seasonal amplitude is identically zero")
            ),
            unit=y_label, method="ordinary_least_squares_seasonal_trend",
            evidence_ids=[f"obs-{index}" for index in range(count)],
            limitations=["assumes a single fixed period and constant seasonal amplitude"],
        ),
        make_measurement(
            "seasonal-phase", "earth.seasonal_phase_rad", [phase],
            uncertainty=[phase_half_width] if phase_half_width is not None else None,
            uncertainty_status=phase_status,
            unit="rad", method="ordinary_least_squares_seasonal_trend",
            evidence_ids=[f"obs-{index}" for index in range(count)],
            limitations=[
                "phase follows y ≈ A*cos(ω*(t-t0) - phase); periodic wrapping applies to intervals",
                "phase is undefined when seasonal amplitude is zero",
            ],
        ),
        make_measurement(
            "seasonal-trend-r-squared", "earth.seasonal_trend_r_squared", [r_squared],
            uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
            unit="dimensionless", method="ordinary_least_squares_seasonal_trend",
            evidence_ids=[f"obs-{index}" for index in range(count)],
            limitations=["high R² does not prove a causal seasonal mechanism"],
        ),
    ]
    return build_domain_result(
        analysis_id=analysis_id,
        domain="earth",
        operation="seasonal_trend",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters=parameters,
        measurements=measurements,
        models=[{
            "model": "linear_trend_plus_fixed_period_sinusoid",
            "equation": (
                f"{y_label} = intercept + slope*({x_label}-t0) + "
                f"A*cos(2*pi*({x_label}-t0)/period - phase)"
            ),
            "period": period,
            "origin_time": origin,
            "intercept": intercept,
            "slope": slope,
            "cos_coefficient": cos_coefficient,
            "sin_coefficient": sin_coefficient,
            "seasonal_amplitude": amplitude,
            "seasonal_phase_rad": phase,
            "r_squared": r_squared,
            "residual_rms": math.sqrt(sse / count),
            "observation_count": count,
            "degrees_of_freedom": degrees_of_freedom,
            "confidence_level": confidence_level,
            "coefficient_covariance": [
                [float(value) for value in row] for row in covariance
            ],
        }],
        events=[],
        warnings=notes + warnings,
        limitations=[
            "assumes one fixed seasonal period and a strictly linear trend",
            "cannot represent nonlinear trends, regime shifts, or changing seasonal amplitude",
            "ordinary least-squares intervals assume independent equal-variance residuals; environmental series are often autocorrelated",
        ],
        provenance={"estimator": "ordinary_least_squares_linear_harmonic", "period_fixed": period},
    )


__all__ = ["VALUE_ALIASES", "TIME_ALIASES", "analyze_seasonal_trend"]
