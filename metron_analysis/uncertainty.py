"""First-order error-budget propagation for v3 mechanics envelopes.

Statistical intervals in the kernel cover residual scatter around a fitted
model. This module adds the systematic components that roadmap Stage 3 calls
out: planar calibration scale uncertainty, timestamp uncertainty, and
correlated tracking error inflation not captured by independent-residual OLS.
Components are combined in quadrature at a requested confidence level.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np


class UncertaintyError(ValueError):
    """Uncertainty model inputs or envelope structure are invalid."""


def _finite_nonnegative(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise UncertaintyError(f"{name} must be a number") from error
    if not math.isfinite(number) or number < 0.0:
        raise UncertaintyError(f"{name} must be finite and non-negative")
    return number


def _design_inverse(times: list[float], degree: int) -> tuple[float, float, np.ndarray]:
    array = np.asarray(times, dtype=np.float64)
    reference = float(array.mean())
    scale = float(np.max(np.abs(array - reference)))
    if scale <= 0.0:
        raise UncertaintyError("at least two distinct observation timestamps are required")
    z = (array - reference) / scale
    design = np.vstack([z ** power for power in range(degree + 1)]).T
    inverse = np.linalg.pinv(design.T @ design)
    return reference, scale, inverse


def _is_calibrated(measurement: dict[str, Any]) -> bool:
    unit = str(measurement.get("unit", ""))
    frame = str(measurement.get("coordinate_frame", ""))
    return "calibrated" in frame or unit in ("m", "m/s", "m/s^2") or unit.startswith("calibrated_plane_m")


def propagate_error_budget(
    envelope: dict[str, Any],
    *,
    calibration_relative_uncertainty: float = 0.0,
    timing_uncertainty_s: float = 0.0,
    tracking_position_uncertainty: float = 0.0,
    tracking_correlation_time_s: float = 0.0,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Propagate systematic error components onto mechanics measurements.

    All input uncertainties are standard (1-sigma) component magnitudes unless
    stated otherwise; output half-widths are at ``confidence_level``. The
    statistical component is taken from the envelope's existing quantified
    half-widths; combined half-widths are quadrature sums.
    """
    if not isinstance(envelope, dict) or not isinstance(envelope.get("world_model"), dict):
        raise UncertaintyError("uncertainty propagation requires a v3-envelope-shaped object")
    calibration = _finite_nonnegative(calibration_relative_uncertainty, "calibration_relative_uncertainty")
    timing_sigma = _finite_nonnegative(timing_uncertainty_s, "timing_uncertainty_s")
    position_sigma = _finite_nonnegative(tracking_position_uncertainty, "tracking_position_uncertainty")
    correlation_time = _finite_nonnegative(tracking_correlation_time_s, "tracking_correlation_time_s")
    if not 0.0 < float(confidence_level) < 1.0:
        raise UncertaintyError("confidence_level must be strictly between 0 and 1")
    critical = NormalDist().inv_cdf(0.5 + 0.5 * float(confidence_level))
    world = envelope["world_model"]
    observations = sorted(
        [item for item in world.get("observations", []) if isinstance(item, dict)],
        key=lambda item: float(item.get("timestamp_s", 0.0)),
    )
    times = [float(item.get("timestamp_s", 0.0)) for item in observations]
    if len(times) < 2 or any(second <= first for first, second in zip(times, times[1:])):
        raise UncertaintyError("envelope requires at least two strictly increasing observation timestamps")
    span = times[-1] - times[0]
    intervals = [second - first for first, second in zip(times, times[1:])]
    median_dt = float(np.median(intervals))
    inflation = 1.0
    correlation_rho = 0.0
    if correlation_time > 0.0 and median_dt > 0.0:
        correlation_rho = min(math.exp(-median_dt / correlation_time), 0.999999)
        inflation = (1.0 + correlation_rho) / (1.0 - correlation_rho)
    linear_inverse = _design_inverse(times, 1)
    quadratic_inverse = _design_inverse(times, 2) if len(times) >= 3 else None

    def tracking_half_width(measurement: dict[str, Any], axis_count: int) -> list[float]:
        if position_sigma <= 0.0:
            return [0.0] * axis_count
        measurement_id = str(measurement.get("id", ""))
        quantity = str(measurement.get("quantity", ""))
        if measurement_id == "trajectory-velocity-fit":
            _, scale, inverse = linear_inverse
            se = position_sigma * math.sqrt(max(float(inflation * inverse[1, 1]), 0.0)) / scale
        elif measurement_id in ("quadratic-acceleration",) or "acceleration" in quantity:
            if quadratic_inverse is None:
                return [0.0] * axis_count
            _, scale, inverse = quadratic_inverse
            se = 2.0 * position_sigma * math.sqrt(max(float(inflation * inverse[2, 2]), 0.0)) / (scale * scale)
        elif measurement_id == "quadratic-velocity" or "velocity" in quantity or measurement_id == "bounce-velocity-change":
            if "quadratic-velocity" in measurement_id and quadratic_inverse is not None:
                _, scale, inverse = quadratic_inverse
                se = position_sigma * math.sqrt(max(float(inflation * inverse[1, 1]), 0.0)) / scale
            else:
                _, scale, inverse = linear_inverse
                se = position_sigma * math.sqrt(max(float(inflation * inverse[1, 1]), 0.0)) / scale
        else:
            return [0.0] * axis_count
        return [critical * se] * axis_count

    budgets: list[dict[str, Any]] = []
    for measurement in world.get("measurements", []):
        if not isinstance(measurement, dict):
            continue
        value = measurement.get("value")
        if not isinstance(value, list):
            budgets.append({
                "measurement_id": measurement.get("id"),
                "quantity": measurement.get("quantity"),
                "unit": measurement.get("unit"),
                "value": None,
                "status": "indeterminate",
                "statistical_half_width": None,
                "systematic_components": None,
                "combined_half_width": None,
                "note": "no numeric value; error budget is not applicable",
            })
            continue
        dimension = len(value)
        unit = str(measurement.get("unit", ""))
        quantity = str(measurement.get("quantity", ""))
        statistical_available = (
            isinstance(measurement.get("uncertainty_status"), dict)
            and measurement["uncertainty_status"].get("status") == "quantified"
            and isinstance(measurement.get("uncertainty"), list)
            and len(measurement["uncertainty"]) == dimension
        )
        statistical = [float(entry) for entry in measurement["uncertainty"]] if statistical_available else [0.0] * dimension
        calibrated = _is_calibrated(measurement)
        calibration_component = [
            critical * calibration * abs(float(entry)) if calibrated and calibration > 0.0 else 0.0
            for entry in value
        ]
        timing_factor = 0
        if "acceleration" in quantity:
            timing_factor = 2.0
        elif "velocity" in quantity or "bounce.velocity_change" == quantity:
            timing_factor = 1.0
        timing_component = [
            critical * abs(float(entry)) * timing_factor * math.sqrt(2.0) * timing_sigma / span
            if timing_sigma > 0.0 and timing_factor > 0.0 and span > 0.0 else 0.0
            for entry in value
        ]
        tracking_component = tracking_half_width(measurement, dimension)
        combined = [
            math.sqrt(
                statistical[index] ** 2
                + calibration_component[index] ** 2
                + timing_component[index] ** 2
                + tracking_component[index] ** 2
            )
            for index in range(dimension)
        ]
        budgets.append({
            "measurement_id": measurement.get("id"),
            "quantity": quantity,
            "unit": unit,
            "value": [float(entry) for entry in value],
            "status": "combined_estimate",
            "statistical_quantified": statistical_available,
            "statistical_half_width": statistical if statistical_available else None,
            "systematic_components": {
                "calibration": calibration_component,
                "timing": timing_component,
                "correlated_tracking": tracking_component,
            },
            "combined_half_width": combined,
            "coverage_level": float(confidence_level),
            "method": "quadrature_sum_of_residual_statistical_and_first_order_systematic_half_widths",
        })
    return {
        "schema_version": 1,
        "report_kind": "error_budget",
        "analysis_id": envelope.get("analysis_id"),
        "uncertainty_semantics": {
            "combined_half_width": "first-order quadrature combination of residual-statistical and explicitly supplied systematic components at the requested coverage level",
            "not_included": [
                "model misspecification uncertainty",
                "structural uncertainty (identity swaps, occlusion, missing physics)",
                "cross-axis covariance unless supplied through the input components",
                "calibration/observation uncertainty not explicitly passed as parameters",
            ],
            "interpretation": "the combined half-width is not a complete physical measurement uncertainty, and statistical residuals are not total measurement error",
            "model_uncertainty": "not_quantified",
            "structural_uncertainty": "not_quantified",
        },
        "inputs": {
            "calibration_relative_uncertainty": calibration,
            "timing_uncertainty_s": timing_sigma,
            "tracking_position_uncertainty": position_sigma,
            "tracking_correlation_time_s": correlation_time,
            "inferred_tracking_ar1_rho": correlation_rho,
            "tracking_variance_inflation": inflation,
            "confidence_level": float(confidence_level),
            "normal_critical_value": float(critical),
            "observation_span_s": span,
            "observation_count": len(observations),
        },
        "measurements": budgets,
        "limitations": [
            "systematic components are first-order approximations combined in quadrature with residual statistical intervals",
            "calibration uncertainty is treated as a uniform relative scale error with a normal confidence conversion",
            "timing uncertainty is approximated by a slope-sensitivity factor; exact timestamp-error propagation requires a full errors-in-variables model",
            "correlated tracking error is modeled as an AR(1) inflation factor based on median sampling interval and stated correlation time",
            "nonlinear model misspecification and cross-axis covariance are not included",
        ],
    }


__all__ = ["UncertaintyError", "propagate_error_budget"]
