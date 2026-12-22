"""Candidate model fitting and information-criterion comparison.

Fits a curated set of simple scalar models (linear, quadratic, exponential,
power law, single sinusoid), reports residuals and assumptions, and ranks
models with AIC, small-sample corrected AICc, and BIC plus Akaike/BIC weights.
The scores are relative fit criteria under stated error assumptions, not proof
that the best-ranked model is the true mechanism.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from metron_domains.base import DomainError, resolve_xy

MODEL_NAMES = ("linear", "quadratic", "exponential", "power_law", "sinusoid")

X_ALIASES = ["x", "time", "time_s", "time_min", "time_days", "time_year", "strain", "concentration", "substrate", "wavelength_nm"]
Y_ALIASES = ["y", "value", "signal", "response", "rate", "flux", "stress", "absorbance", "weight"]

ASSUMPTIONS = {
    "linear": ["residuals are independent, zero-mean, equal-variance, and approximately normal"],
    "quadratic": ["residuals are independent, zero-mean, equal-variance, and approximately normal"],
    "exponential": [
        "positive response follows A*exp(b*x) with multiplicative log-normal noise",
        "original-scale residuals are not equal-variance when log errors are homoscedastic",
    ],
    "power_law": [
        "positive x and y follow A*x^b with multiplicative log-normal noise",
        "requires strictly positive x and y; zero/negative values make this model inapplicable",
    ],
    "sinusoid": [
        "signal is a single constant-amplitude sinusoid plus additive equal-variance noise",
        "frequency is estimated from the data and adds one degree of freedom",
    ],
}

LIMITATIONS = {
    "linear": ["cannot represent curvature, saturation, thresholds, or multiple regimes"],
    "quadratic": ["polynomial extrapolation diverges outside observed x range; inflection/asymmetry limited"],
    "exponential": ["cannot cross or touch zero; outliers in small values strongly influence log-space fit"],
    "power_law": ["not applicable to non-positive values; cannot represent offsets or saturation"],
    "sinusoid": ["assumes one dominant stationary frequency; multi-mode or amplitude-modulated signals violate it"],
}


class ModelSelectionError(ValueError):
    """Invalid or unsupported model-comparison input."""


def resolve_model_input(
    input_spec: Any,
    parameters: dict[str, Any] | None = None,
) -> tuple[list[float], list[float], str, str]:
    """Normalize a series/CSV input using the shared domain resolver."""
    try:
        return resolve_xy(
            input_spec,
            parameters or {},
            x_aliases=X_ALIASES,
            y_aliases=Y_ALIASES,
        )
    except DomainError as error:
        raise ModelSelectionError(str(error)) from error


def _linear_solution(x: np.ndarray, y: np.ndarray, design: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    predicted = design @ coefficients
    residual = y - predicted
    return coefficients, predicted, float(residual @ residual)


def _fit_sinusoid_at_frequency(
    x: np.ndarray, y: np.ndarray, frequency: float
) -> tuple[np.ndarray, np.ndarray, float]:
    angle = 2.0 * np.pi * frequency * x
    design = np.column_stack([np.ones_like(x), np.cos(angle), np.sin(angle)])
    return _linear_solution(x, y, design)


def _fit_sinusoid(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_period: float | None,
    max_period: float | None,
    frequency_grid: int,
) -> dict[str, Any]:
    span = float(x.max() - x.min())
    intervals = np.diff(np.sort(x))
    median_dt = float(np.median(intervals)) if len(intervals) else 0.0
    if span <= 0.0 or median_dt <= 0.0:
        raise ModelSelectionError("sinusoid fit requires positive x span and spacing")
    low_period = max(2.5 * median_dt, span / 100.0) if min_period is None else float(min_period)
    high_period = span if max_period is None else float(max_period)
    if low_period <= 0.0 or high_period <= low_period:
        raise ModelSelectionError("require 0 < min_period < max_period for sinusoid fit")
    if frequency_grid < 32 or frequency_grid > 20000:
        raise ModelSelectionError("frequency_grid must be within [32, 20000]")
    frequencies = np.linspace(1.0 / high_period, 1.0 / low_period, frequency_grid)
    best_frequency = float(frequencies[0])
    best_sse = float("inf")
    best_coefficients: np.ndarray | None = None
    best_predicted: np.ndarray | None = None
    for frequency in frequencies:
        coefficients, predicted, sse = _fit_sinusoid_at_frequency(x, y, float(frequency))
        if sse < best_sse:
            best_sse = sse
            best_frequency = float(frequency)
            best_coefficients = coefficients
            best_predicted = predicted
    assert best_coefficients is not None and best_predicted is not None
    # Golden-section refinement around the best grid frequency.
    index = int(np.argmin([abs(frequency - best_frequency) for frequency in frequencies]))
    low = float(frequencies[max(0, index - 1)])
    high = float(frequencies[min(len(frequencies) - 1, index + 1)])
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    left_probe = high - golden * (high - low)
    right_probe = low + golden * (high - low)
    left_fit = _fit_sinusoid_at_frequency(x, y, left_probe)
    right_fit = _fit_sinusoid_at_frequency(x, y, right_probe)
    for _ in range(60):
        if high - low <= 1e-12 * max(1.0, best_frequency):
            break
        if left_fit[2] <= right_fit[2]:
            high = right_probe
            right_probe = left_probe
            right_fit = left_fit
            left_probe = high - golden * (high - low)
            left_fit = _fit_sinusoid_at_frequency(x, y, left_probe)
        else:
            low = left_probe
            left_probe = right_probe
            left_fit = right_fit
            right_probe = low + golden * (high - low)
            right_fit = _fit_sinusoid_at_frequency(x, y, right_probe)
    refined_frequency = 0.5 * (low + high)
    refined = _fit_sinusoid_at_frequency(x, y, refined_frequency)
    if refined[2] <= best_sse:
        best_coefficients, best_predicted, best_sse = refined
        best_frequency = refined_frequency
    offset, cos_coefficient, sin_coefficient = [float(value) for value in best_coefficients]
    amplitude = math.hypot(cos_coefficient, sin_coefficient)
    phase = math.atan2(sin_coefficient, cos_coefficient)
    return {
        "coefficients": best_coefficients,
        "predicted": best_predicted,
        "sse": best_sse,
        "parameters": {
            "offset": offset,
            "cos_coefficient": cos_coefficient,
            "sin_coefficient": sin_coefficient,
            "amplitude": amplitude,
            "phase_rad": phase,
            "frequency": best_frequency,
            "period": 1.0 / best_frequency,
        },
        "equation": "y = offset + A*cos(2*pi*frequency*x - phase)",
    }


def _criterion_scores(sse: float, count: int, parameter_count: int) -> dict[str, float | None]:
    safe_sse = max(sse, 1e-300)
    aic = count * math.log(safe_sse / count) + 2.0 * parameter_count
    bic = count * math.log(safe_sse / count) + parameter_count * math.log(count)
    aicc = (
        aic + (2.0 * parameter_count * (parameter_count + 1)) / (count - parameter_count - 1)
        if count > parameter_count + 1 else None
    )
    return {"aic": float(aic), "aicc": float(aicc) if aicc is not None else None, "bic": float(bic)}


def _residual_summary(
    x: np.ndarray, y: np.ndarray, predicted: np.ndarray, residual: np.ndarray
) -> dict[str, Any]:
    count = len(y)
    mean_y = float(y.mean())
    total_sum_squares = float(np.sum((y - mean_y) ** 2))
    sse = float(residual @ residual)
    r_squared = (
        1.0 - sse / total_sum_squares
        if total_sum_squares > 0.0 else (1.0 if sse <= 1e-18 else 0.0)
    )
    worst_index = int(np.argmax(np.abs(residual)))
    lag1 = None
    if count >= 3 and float(residual @ residual) > 0.0:
        lag1 = float(
            np.sum(residual[1:] * residual[:-1])
            / math.sqrt(float(np.sum(residual[1:] ** 2) * np.sum(residual[:-1] ** 2)))
        ) if float(np.sum(residual[1:] ** 2) * np.sum(residual[:-1] ** 2)) > 0.0 else None
    return {
        "sse": sse,
        "rmse": math.sqrt(sse / count),
        "mae": float(np.mean(np.abs(residual))),
        "r_squared": float(r_squared),
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
        "max_abs_residual": float(abs(residual[worst_index])),
        "worst_residual": {
            "index": worst_index,
            "x": float(x[worst_index]),
            "observed": float(y[worst_index]),
            "predicted": float(predicted[worst_index]),
            "residual": float(residual[worst_index]),
        },
        "residual_lag1_autocorrelation": lag1,
        "residual_series": [float(value) for value in residual],
    }


def compare_models(
    x: list[float],
    y: list[float],
    *,
    analysis_id: str = "model-comparison",
    min_period: float | None = None,
    max_period: float | None = None,
    frequency_grid: int = 800,
) -> dict[str, Any]:
    """Fit and rank candidate models by AIC/AICc/BIC."""
    if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
        raise ModelSelectionError("x and y must be lists of equal length")
    if len(x) < 4:
        raise ModelSelectionError("model comparison requires at least four observations")
    try:
        x_array = np.asarray(x, dtype=np.float64)
        y_array = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ModelSelectionError(f"x and y must be numeric: {error}") from error
    if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
        raise ModelSelectionError("x and y must be finite")
    count = len(x_array)
    if len(np.unique(x_array)) < 2:
        raise ModelSelectionError("at least two distinct x values are required")
    if np.all(y_array == y_array[0]):
        raise ModelSelectionError("y is constant; relative model comparison is undefined")

    models: list[dict[str, Any]] = []
    warnings: list[str] = []

    def add_fit(
        name: str,
        parameter_count: int,
        parameters: dict[str, Any],
        predicted: np.ndarray,
        sse: float,
        equation: str,
        **extra: Any,
    ) -> None:
        residual = y_array - predicted
        residual_payload = _residual_summary(x_array, y_array, predicted, residual)
        scores = _criterion_scores(float(sse), count, parameter_count)
        models.append({
            "name": name,
            "fit_status": "ok",
            "equation": equation,
            "parameters": parameters,
            "parameter_count": parameter_count,
            "observation_count": count,
            "degrees_of_freedom": count - parameter_count,
            **scores,
            **residual_payload,
            "converged": True,
            "assumptions": ASSUMPTIONS[name],
            "limitations": LIMITATIONS[name],
            **extra,
        })

    def add_skipped(name: str, reason: str) -> None:
        models.append({
            "name": name,
            "fit_status": "not_applicable",
            "reason": reason,
            "equation": None,
            "parameters": None,
            "parameter_count": None,
            "observation_count": count,
            "degrees_of_freedom": None,
            "aic": None,
            "aicc": None,
            "bic": None,
            "sse": None,
            "rmse": None,
            "mae": None,
            "r_squared": None,
            "converged": False,
            "assumptions": ASSUMPTIONS[name],
            "limitations": LIMITATIONS[name],
        })

    # Linear and quadratic share an OLS design.
    linear_design = np.column_stack([np.ones_like(x_array), x_array])
    coefficients, predicted, sse = _linear_solution(x_array, y_array, linear_design)
    intercept, slope = [float(value) for value in coefficients]
    add_fit(
        "linear", 2, {"intercept": intercept, "slope": slope}, predicted, sse,
        "y = intercept + slope*x",
    )
    quadratic_design = np.column_stack([np.ones_like(x_array), x_array, x_array ** 2])
    coefficients, predicted, sse = _linear_solution(x_array, y_array, quadratic_design)
    intercept, slope, curvature = [float(value) for value in coefficients]
    add_fit(
        "quadratic", 3,
        {"intercept": intercept, "slope": slope, "quadratic": curvature, "curvature": curvature},
        predicted, sse, "y = intercept + slope*x + curvature*x^2",
    )

    # Exponential y = A*exp(b*x) via log-linear OLS (requires same-sign nonzero y).
    if np.all(y_array > 0.0) or np.all(y_array < 0.0):
        sign = 1.0 if np.all(y_array > 0.0) else -1.0
        log_abs_y = np.log(np.abs(y_array))
        log_design = np.column_stack([np.ones_like(x_array), x_array])
        coefficients, log_predicted, log_sse = _linear_solution(x_array, log_abs_y, log_design)
        log_amplitude, rate = [float(value) for value in coefficients]
        amplitude = sign * math.exp(log_amplitude)
        predicted = amplitude * np.exp(rate * x_array)
        sse = float(np.sum((y_array - predicted) ** 2))
        add_fit(
            "exponential", 2,
            {"amplitude": amplitude, "rate": rate, "log_amplitude": log_amplitude},
            predicted, sse, "y = amplitude*exp(rate*x)",
            log_space_sse=log_sse,
        )
    else:
        add_skipped("exponential", "exponential model requires all y strictly positive or all strictly negative")

    # Power law y = A*x^b via log-log OLS (requires x>0 and y same sign).
    if np.all(x_array > 0.0) and (np.all(y_array > 0.0) or np.all(y_array < 0.0)):
        sign = 1.0 if np.all(y_array > 0.0) else -1.0
        log_x = np.log(x_array)
        log_abs_y = np.log(np.abs(y_array))
        log_design = np.column_stack([np.ones_like(log_x), log_x])
        coefficients, _log_predicted, log_sse = _linear_solution(log_x, log_abs_y, log_design)
        log_amplitude, exponent = [float(value) for value in coefficients]
        amplitude = sign * math.exp(log_amplitude)
        predicted = amplitude * np.power(x_array, exponent)
        sse = float(np.sum((y_array - predicted) ** 2))
        add_fit(
            "power_law", 2,
            {"amplitude": amplitude, "exponent": exponent, "log_amplitude": log_amplitude},
            predicted, sse, "y = amplitude*x^exponent",
            log_space_sse=log_sse,
        )
    else:
        add_skipped("power_law", "power-law model requires strictly positive x and all y same-sign nonzero")

    # Single sinusoid.
    if count >= 6:
        try:
            fit = _fit_sinusoid(
                x_array, y_array,
                min_period=min_period, max_period=max_period,
                frequency_grid=frequency_grid,
            )
            add_fit(
                "sinusoid", 4, fit["parameters"], fit["predicted"], fit["sse"], fit["equation"],
            )
        except ModelSelectionError as error:
            add_skipped("sinusoid", str(error))
    else:
        add_skipped("sinusoid", "sinusoid model requires at least six observations")

    valid = [model for model in models if model["fit_status"] == "ok"]
    # Prefer AICc when it is defined for all valid models, else AIC.
    criterion = "aicc" if valid and all(model["aicc"] is not None for model in valid) else "aic"
    minimum = min(float(model[criterion]) for model in valid)
    weights_total = sum(math.exp(-0.5 * (float(model[criterion]) - minimum)) for model in valid)
    for model in models:
        if model["fit_status"] != "ok":
            model["delta_criterion"] = None
            model["weight"] = None
            model["delta_aicc"] = None
            model["aicc_weight"] = None
            model["delta_bic"] = None
            model["bic_weight"] = None
            continue
        score = float(model[criterion])
        delta = score - minimum
        weight = math.exp(-0.5 * delta) / weights_total
        bic_minimum = min(float(item["bic"]) for item in valid)
        bic_weights_total = sum(
            math.exp(-0.5 * (float(item["bic"]) - bic_minimum)) for item in valid
        )
        model["delta_criterion"] = float(delta)
        model["weight"] = float(weight)
        model["selection_criterion"] = criterion
        if model["aicc"] is not None:
            aicc_min = min(float(item["aicc"]) for item in valid if item["aicc"] is not None)
            model["delta_aicc"] = float(float(model["aicc"]) - aicc_min)
            model["aicc_weight"] = float(
                math.exp(-0.5 * model["delta_aicc"])
                / sum(
                    math.exp(-0.5 * (float(item["aicc"]) - aicc_min))
                    for item in valid if item["aicc"] is not None
                )
            )
        else:
            model["delta_aicc"] = None
            model["aicc_weight"] = None
        model["delta_bic"] = float(float(model["bic"]) - bic_minimum)
        model["bic_weight"] = float(math.exp(-0.5 * model["delta_bic"]) / bic_weights_total)
    ranking = [
        model["name"] for model in sorted(valid, key=lambda item: (float(item[criterion]), item["name"]))
    ]
    bic_ranking = [model["name"] for model in sorted(valid, key=lambda item: (float(item["bic"]), item["name"]))]
    best_model = ranking[0] if ranking else None
    plausible = [
        model["name"] for model in valid if float(model["weight"]) >= 0.05
    ]
    if len(plausible) > 1:
        warnings.append(
            "multiple candidate models have non-negligible weight (>=0.05): "
            + ", ".join(plausible)
        )
    best_fit = next((model for model in valid if model["name"] == best_model), None)
    if best_fit is not None and best_fit["r_squared"] is not None and best_fit["r_squared"] < 0.5:
        warnings.append(f"best-ranked model explains little variance (R²={best_fit['r_squared']:.3f})")
    if best_fit is not None and best_fit["residual_lag1_autocorrelation"] is not None and abs(
        best_fit["residual_lag1_autocorrelation"]
    ) > 0.5:
        warnings.append(
            "best-ranked model residuals show strong lag-1 autocorrelation; independent-error assumptions may be violated"
        )
    return {
        "schema_version": 1,
        "report_kind": "model_comparison",
        "analysis_id": analysis_id,
        "input_summary": {
            "observation_count": count,
            "x_range": [float(x_array.min()), float(x_array.max())],
            "y_range": [float(y_array.min()), float(y_array.max())],
            "candidate_models": list(MODEL_NAMES),
        },
        "selection_criterion": criterion,
        "models": models,
        "ranking": ranking,
        "bic_ranking": bic_ranking,
        "best_model": best_model,
        "plausible_models": plausible,
        "weights_sum_to_one": abs(sum(float(model["weight"]) for model in valid) - 1.0) < 1e-9,
        "weights_interpretation": "relative support within the stated candidate set under AIC/AICc or BIC assumptions; not posterior probabilities and not proof of the underlying mechanism",
        "warnings": warnings,
        "limitations": [
            "information criteria compare relative fit among the candidate set; an omitted model cannot win",
            "the best-ranked model is not proof of the underlying mechanism",
            "model scores assume the stated residual/noise structures and independent observations",
            "parameter uncertainty and prediction intervals are not propagated in this comparison endpoint",
        ],
    }


__all__ = [
    "MODEL_NAMES",
    "ModelSelectionError",
    "compare_models",
    "resolve_model_input",
]
