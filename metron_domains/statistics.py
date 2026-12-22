"""Shared statistical primitives for scientific domain modules."""

from __future__ import annotations

import math

import numpy as np

from metron_api.stats import t_critical_two_sided


class StatisticsError(ValueError):
    """Input data cannot support the requested statistical fit."""


def ols_polynomial(
    x: list[float],
    y: list[float],
    degree: int,
    *,
    confidence_level: float = 0.95,
) -> dict:
    """Ordinary least-squares polynomial fit with Student-t coefficient intervals."""
    if not isinstance(degree, int) or degree < 1:
        raise StatisticsError("degree must be a positive integer")
    count = len(x)
    if count != len(y):
        raise StatisticsError("x and y must have the same length")
    if count <= degree + 1:
        raise StatisticsError(
            f"at least {degree + 2} observations are required for a degree-{degree} fit with intervals"
        )
    if not (0.0 < confidence_level < 1.0):
        raise StatisticsError("confidence_level must be strictly between 0 and 1")
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
        raise StatisticsError("x and y must contain finite values")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        design = np.vstack([x_array ** power for power in range(degree + 1)]).T
        try:
            xtx_inverse = np.linalg.inv(design.T @ design)
        except np.linalg.LinAlgError as error:
            raise StatisticsError("design matrix is singular (timestamps/coordinates repeat)") from error
        coefficients = xtx_inverse @ design.T @ y_array
        predicted = design @ coefficients
        residuals = y_array - predicted
        sse = float(residuals @ residuals)
    if not (
        np.isfinite(coefficients).all()
        and np.isfinite(xtx_inverse).all()
        and math.isfinite(sse)
    ):
        raise StatisticsError(
            "numeric overflow or singularity: input magnitudes are too large for a stable fit"
        )
    count = len(x)
    dof = count - degree - 1
    variance = sse / dof if dof > 0 else None
    covariance = variance * xtx_inverse if variance is not None else None
    standard_errors = (
        np.sqrt(np.maximum(np.diag(covariance), 0.0)) if covariance is not None else None
    )
    if standard_errors is not None and not np.isfinite(standard_errors).all():
        raise StatisticsError("numeric overflow: fit standard errors are not finite")
    critical = None
    if dof > 0:
        try:
            critical = t_critical_two_sided(1.0 - confidence_level, float(dof))
        except ValueError as error:
            raise StatisticsError(str(error)) from error
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        stt = float(np.sum((y_array - y_array.mean()) ** 2))
        r_squared = 1.0 - sse / stt if stt > 0.0 else (1.0 if sse <= 1e-18 else 0.0)
    if not (math.isfinite(stt) and math.isfinite(r_squared)):
        raise StatisticsError(
            "numeric overflow: input magnitudes are too large for a stable fit"
        )
    return {
        "coefficients": [float(value) for value in coefficients],
        "covariance": (
            [[float(value) for value in row] for row in covariance]
            if covariance is not None else None
        ),
        "standard_errors": (
            [float(value) for value in standard_errors]
            if standard_errors is not None else None
        ),
        "confidence_level": confidence_level,
        "critical_value": float(critical) if critical is not None else None,
        "half_widths": (
            [float(critical * value) for value in standard_errors]
            if critical is not None and standard_errors is not None else None
        ),
        "sse": sse,
        "residual_rms": math.sqrt(sse / count),
        "r_squared": float(r_squared),
        "degrees_of_freedom": dof,
        "observation_count": count,
        "x_mean": float(np.mean(x_array)),
        "x_centered": False,
    }


def ols_linear(
    x: list[float],
    y: list[float],
    *,
    confidence_level: float = 0.95,
) -> dict:
    """Linear fit returning slope/intercept, covariance, confidence intervals, R²."""
    fit = ols_polynomial(x, y, 1, confidence_level=confidence_level)
    intercept, slope = fit["coefficients"]
    covariance = fit["covariance"]
    # Reorder covariance from [intercept, slope] (already this order).
    return {
        **fit,
        "intercept": intercept,
        "slope": slope,
        "slope_se": fit["standard_errors"][1] if fit["standard_errors"] else None,
        "intercept_se": fit["standard_errors"][0] if fit["standard_errors"] else None,
        "slope_half_width": fit["half_widths"][1] if fit["half_widths"] else None,
        "intercept_half_width": fit["half_widths"][0] if fit["half_widths"] else None,
        "covariance": covariance,
    }


__all__ = ["StatisticsError", "ols_linear", "ols_polynomial"]
