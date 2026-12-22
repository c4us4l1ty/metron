"""Fisher-information experiment planning and prospective validation (Stage 7).

Supports three related questions:
* which additional sampling times reduce parameter variance most under a
  chosen polynomial model (D-, A-, or c-optimal greedy design via the
  Sherman-Morrison rank-one update);
* which candidate observation best discriminates two fitted candidate models;
* which uncertainty component (calibration, timing, tracking, statistical)
  dominates an existing error budget and therefore merits new evidence.

Recommendations are explicitly design heuristics under stated assumptions, not
established scientific conclusions. Prospective validation compares planned
versus random additional sampling in controlled simulations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .model_selection import ModelSelectionError, compare_models, resolve_model_input
from .uncertainty import UncertaintyError, propagate_error_budget


class ExperimentError(ValueError):
    """Experiment-planning inputs are invalid."""


def payload_int(payload: dict[str, Any], field: str, default: int) -> int:
    """Read an integer field from a request payload.

    ``int(payload.get(field, default))`` raises ``TypeError`` on an explicit
    JSON ``null``, because the default only applies when the key is absent.
    That error escapes as a raw Python message. Here a missing or ``null``
    value means "use the documented default", and anything unparseable is
    rejected by field name.
    """
    value = payload.get(field, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ExperimentError(f"{field} must be an integer, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ExperimentError(f"{field} must be an integer, got {value!r}") from error
    if not math.isfinite(number) or not number.is_integer():
        raise ExperimentError(f"{field} must be an integer, got {value!r}")
    return int(number)


def payload_float(payload: dict[str, Any], field: str, default: float) -> float:
    """Read a finite float field from a request payload; see :func:`payload_int`."""
    value = payload.get(field, default)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ExperimentError(f"{field} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ExperimentError(f"{field} must be a number, got {value!r}") from error
    if not math.isfinite(number):
        raise ExperimentError(f"{field} must be a finite number")
    return number


def _feature_vector(time_value: float, model: str) -> np.ndarray:
    if model == "linear":
        return np.asarray([1.0, time_value], dtype=np.float64)
    if model == "quadratic":
        return np.asarray([1.0, time_value, time_value ** 2], dtype=np.float64)
    raise ExperimentError("model must be 'linear' or 'quadratic'")


def _design_matrix(times: list[float], model: str) -> np.ndarray:
    if not times:
        raise ExperimentError("existing design requires at least one time point")
    return np.vstack([_feature_vector(float(value), model) for value in times])


def _parameter_names(model: str) -> list[str]:
    return ["intercept", "slope"] if model == "linear" else ["intercept", "slope", "curvature"]


def _objective_value(
    information_inverse: np.ndarray,
    sigma_squared: float,
    objective: str,
    target_vector: np.ndarray,
) -> float:
    if objective == "D":
        determinant = float(np.linalg.det(information_inverse))
        if determinant <= 0.0 or not math.isfinite(determinant):
            raise ExperimentError("information matrix inverse is numerically singular")
        # logdet(M) = -logdet(M^{-1}) where M = P / sigma^2; P^{-1}=sigma^2 M^{-1}
        return float(-math.log(determinant) - len(target_vector) * math.log(sigma_squared))
    if objective == "A":
        return float(sigma_squared * np.trace(information_inverse))
    if objective == "c":
        return float(sigma_squared * target_vector @ information_inverse @ target_vector)
    raise ExperimentError("objective must be 'D', 'A', or 'c'")


def plan_experiment(
    existing_x: list[float],
    *,
    model: str = "linear",
    candidate_x: list[float] | None = None,
    budget: int = 1,
    objective: str = "D",
    target_parameter: str = "slope",
    noise_sigma: float = 1.0,
    lower: float | None = None,
    upper: float | None = None,
    candidate_count: int = 200,
) -> dict[str, Any]:
    """Greedily select additional sampling times by Fisher information."""
    if model not in ("linear", "quadratic"):
        raise ExperimentError("model must be 'linear' or 'quadratic'")
    if not isinstance(existing_x, list) or not existing_x:
        raise ExperimentError("existing_x must be a non-empty list")
    try:
        existing = [float(value) for value in existing_x]
    except (TypeError, ValueError) as error:
        raise ExperimentError("existing_x must be numeric") from error
    if any(not math.isfinite(value) for value in existing):
        raise ExperimentError("existing_x must be finite")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1 or budget > 100:
        raise ExperimentError("budget must be an integer within [1, 100]")
    if not math.isfinite(noise_sigma) or noise_sigma <= 0.0:
        raise ExperimentError("noise_sigma must be positive and finite")
    parameter_names = _parameter_names(model)
    if target_parameter not in parameter_names:
        raise ExperimentError(
            f"target_parameter must be one of {', '.join(parameter_names)}"
        )
    target_vector = np.asarray(
        [1.0 if name == target_parameter else 0.0 for name in parameter_names],
        dtype=np.float64,
    )
    if candidate_x is None:
        low = min(existing) if lower is None else float(lower)
        high = max(existing) if upper is None else float(upper)
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            raise ExperimentError("require finite lower < upper candidate range")
        if candidate_count < 2 or candidate_count > 10000:
            raise ExperimentError("candidate_count must be within [2, 10000]")
        candidates = [float(value) for value in np.linspace(low, high, candidate_count)]
    else:
        try:
            candidates = sorted({float(value) for value in candidate_x})
        except (TypeError, ValueError) as error:
            raise ExperimentError("candidate_x must be numeric") from error
        if not candidates or any(not math.isfinite(value) for value in candidates):
            raise ExperimentError("candidate_x must be a non-empty list of finite numbers")
    design = _design_matrix(existing, model)
    parameter_count = len(parameter_names)
    information = design.T @ design
    if np.linalg.matrix_rank(information) < parameter_count:
        raise ExperimentError(
            "existing design is rank-deficient for this model; add distinct supporting x values first"
        )
    sigma_squared = float(noise_sigma) ** 2
    information_inverse = np.linalg.inv(information)
    baseline_variance = sigma_squared * information_inverse
    initial_objective = _objective_value(
        information_inverse, sigma_squared, objective, target_vector
    )

    def target_variance(inverse_proxy: np.ndarray) -> float:
        return float(sigma_squared * target_vector @ inverse_proxy @ target_vector)

    def metrics(inverse_proxy: np.ndarray, current_information: np.ndarray) -> dict[str, Any]:
        covariance = sigma_squared * inverse_proxy
        sign, logdet = np.linalg.slogdet(current_information / sigma_squared)
        return {
            "log_determinant_fisher_information": float(logdet) if sign > 0 else None,
            "trace_inverse_information": float(np.trace(covariance)),
            "target_variance": target_variance(inverse_proxy),
            "parameter_variances": {
                name: float(covariance[index, index])
                for index, name in enumerate(parameter_names)
            },
        }

    current_inverse = information_inverse.copy()
    current_information = information.copy()
    planned_times: list[float] = []
    steps: list[dict[str, Any]] = []
    for step in range(1, budget + 1):
        best: dict[str, Any] | None = None
        for candidate in candidates:
            feature = _feature_vector(candidate, model)
            denominator = 1.0 + float(feature @ current_inverse @ feature)
            if denominator <= 0.0:
                continue
            updated_inverse = (
                current_inverse
                - np.outer(current_inverse @ feature, feature @ current_inverse) / denominator
            )
            updated_information = current_information + np.outer(feature, feature)
            try:
                score = _objective_value(updated_inverse, sigma_squared, objective, target_vector)
            except ExperimentError:
                continue
            if best is None:
                improved = True
            elif objective == "D":
                improved = score > best["score"]
            else:
                improved = score < best["score"]
            if best is None or improved or (
                abs(score - best["score"]) <= 1e-12 and candidate < best["candidate"]
            ):
                best = {
                    "candidate": candidate,
                    "score": score,
                    "inverse": updated_inverse,
                    "information": updated_information,
                }
        if best is None:
            raise ExperimentError("no candidate point improved the information criterion")
        before_metrics = metrics(current_inverse, current_information)
        after_metrics = metrics(best["inverse"], best["information"])
        planned_times.append(best["candidate"])
        steps.append({
            "step": step,
            "selected_time": best["candidate"],
            "objective_before": initial_objective if step == 1 else steps[-1]["objective_after"],
            "objective_after": float(best["score"]),
            "metrics_before": before_metrics,
            "metrics_after": after_metrics,
            "target_variance_before": before_metrics["target_variance"],
            "target_variance_after": after_metrics["target_variance"],
            "target_variance_reduction_fraction": (
                (before_metrics["target_variance"] - after_metrics["target_variance"])
                / before_metrics["target_variance"]
                if before_metrics["target_variance"] > 0.0 else None
            ),
        })
        current_inverse = best["inverse"]
        current_information = best["information"]

    final_metrics = steps[-1]["metrics_after"] if steps else metrics(current_inverse, current_information)
    return {
        "schema_version": 1,
        "report_kind": "experiment_plan",
        "model": model,
        "objective": objective,
        "target_parameter": target_parameter,
        "noise_sigma": float(noise_sigma),
        "existing_design": {
            "times": existing,
            "observation_count": len(existing),
            "parameter_count": parameter_count,
            **metrics(information_inverse, information),
        },
        "planned_times": planned_times,
        "steps": steps,
        "expected_design": {
            "times": existing + planned_times,
            "observation_count": len(existing) + len(planned_times),
            **final_metrics,
            "target_variance_reduction_fraction": (
                (steps[0]["target_variance_before"] - final_metrics["target_variance"])
                / steps[0]["target_variance_before"]
                if steps and steps[0]["target_variance_before"] > 0.0 else None
            ),
        },
        "assumptions": [
            "model structure (linear or quadratic) is correct for variance calculations",
            "observation errors are independent with known constant noise_sigma",
            "local linearization around the design is adequate; Fisher information is additive",
            "each planned time yields one independent observation",
        ],
        "limitations": [
            "optimal design depends on the assumed model; a misspecified model biases the plan",
            "noise_sigma and candidate range are user-supplied assumptions, not estimated here",
            "greedy sequential selection is not guaranteed globally optimal for multi-observation designs",
            "recommended times are suggestions for data collection, not established scientific conclusions",
        ],
    }


def _predict_named_model(name: str, parameters: dict[str, Any], x: np.ndarray) -> np.ndarray:
    if name == "linear":
        return parameters["intercept"] + parameters["slope"] * x
    if name == "quadratic":
        return (
            parameters["intercept"] + parameters["slope"] * x
            + parameters["curvature"] * x ** 2
        )
    if name == "exponential":
        return parameters["amplitude"] * np.exp(parameters["rate"] * x)
    if name == "power_law":
        if np.any(x <= 0.0):
            raise ExperimentError("power-law candidate x must be strictly positive")
        return parameters["amplitude"] * np.power(x, parameters["exponent"])
    if name == "sinusoid":
        return parameters["offset"] + parameters["amplitude"] * np.cos(
            2.0 * np.pi * parameters["frequency"] * x - parameters["phase_rad"]
        )
    raise ExperimentError(f"unsupported model {name!r}")


def plan_model_discriminating_observation(
    x: list[float],
    y: list[float],
    *,
    model_a: str = "linear",
    model_b: str = "quadratic",
    candidate_x: list[float] | None = None,
    budget: int = 1,
    candidate_count: int = 200,
) -> dict[str, Any]:
    """Rank candidate x values by standardized separation of two fitted models."""
    if not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
        raise ExperimentError("x and y must be lists of equal length")
    if model_a == model_b:
        raise ExperimentError("model_a and model_b must differ")
    if candidate_x is None:
        low, high = min(x), max(x)
        span = high - low
        if span <= 0.0:
            raise ExperimentError("x must span a positive range")
        # Include extrapolation just outside the observed domain as candidates.
        candidates = [float(value) for value in np.linspace(low - 0.1 * span, high + 0.1 * span, candidate_count)]
    else:
        candidates = [float(value) for value in candidate_x]
        if not candidates or any(not math.isfinite(value) for value in candidates):
            raise ExperimentError("candidate_x must be a non-empty list of finite numbers")
    try:
        comparison = compare_models(x, y, analysis_id="model-discrimination-fit")
    except ModelSelectionError as error:
        raise ExperimentError(str(error)) from error
    by_name = {item["name"]: item for item in comparison["models"]}
    for name in (model_a, model_b):
        if name not in by_name:
            raise ExperimentError(f"unknown model {name!r}; available: {', '.join(by_name)}")
        if by_name[name]["fit_status"] != "ok":
            raise ExperimentError(f"model {name!r} could not be fitted: {by_name[name].get('reason')}")
    fit_a = by_name[model_a]
    fit_b = by_name[model_b]
    candidate_array = np.asarray(candidates, dtype=np.float64)
    prediction_a = _predict_named_model(model_a, fit_a["parameters"], candidate_array)
    prediction_b = _predict_named_model(model_b, fit_b["parameters"], candidate_array)
    scale = math.hypot(float(fit_a["rmse"]), float(fit_b["rmse"]))
    if scale <= 1e-12:
        scale = 1e-12
    separation = np.abs(prediction_a - prediction_b)
    standardized = separation / scale
    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda index: (-float(standardized[index]), candidates[index]),
    )
    selected = [candidates[index] for index in ranked_indices[:budget]]
    top_scores = [
        {
            "x": float(candidates[index]),
            "prediction_model_a": float(prediction_a[index]),
            "prediction_model_b": float(prediction_b[index]),
            "absolute_difference": float(separation[index]),
            "standardized_separation": float(standardized[index]),
        }
        for index in ranked_indices[: min(20, len(ranked_indices))]
    ]
    return {
        "schema_version": 1,
        "report_kind": "model_discrimination_plan",
        "model_a": model_a,
        "model_b": model_b,
        "fitted_models": {
            "model_a": {"rmse": fit_a["rmse"], "r_squared": fit_a["r_squared"], "parameters": fit_a["parameters"]},
            "model_b": {"rmse": fit_b["rmse"], "r_squared": fit_b["r_squared"], "parameters": fit_b["parameters"]},
        },
        "candidate_count": len(candidates),
        "candidate_range": [min(candidates), max(candidates)],
        "standardized_separation_basis": "|prediction_a - prediction_b| / hypot(rmse_a, rmse_b)",
        "selected_times": selected,
        "top_candidates": top_scores,
        "recommendation": {
            "method": "greedy_max_standardized_model_separation",
            "note": (
                "selected x where the two fitted candidate models disagree most relative to "
                "their residual scales; predictions outside the observed range are extrapolations"
            ),
        },
        "assumptions": [
            "the two candidate models are fitted to the current data and held fixed",
            "residual RMSE is a rough proxy for predictive uncertainty of each model",
            "the candidate grid includes the region where a discriminating observation is feasible",
        ],
        "limitations": [
            "model predictions far outside observed x may be unreliable",
            "separation is relative to fitted residual scale, not a formal Bayes factor",
            "a selected observation only distinguishes these two models, not all possible alternatives",
        ],
    }


def _polynomial_design(times: list[float], model: str) -> np.ndarray:
    return _design_matrix(times, model)


def _fit_polynomial_parameters(times: list[float], values: list[float], model: str) -> np.ndarray:
    design = _polynomial_design(times, model)
    coefficients, *_ = np.linalg.lstsq(design, np.asarray(values, dtype=np.float64), rcond=None)
    return coefficients


def run_prospective_validation(
    *,
    model: str = "linear",
    trials: int = 120,
    budget: int = 2,
    seed: int = 11,
    noise_sigma: float = 0.05,
) -> dict[str, Any]:
    """Compare planned vs random additional sampling in controlled simulations."""
    if model not in ("linear", "quadratic"):
        raise ExperimentError("model must be 'linear' or 'quadratic'")
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 5 or trials > 5000:
        raise ExperimentError("trials must be an integer within [5, 5000]")
    if not math.isfinite(noise_sigma) or noise_sigma <= 0.0:
        raise ExperimentError("noise_sigma must be positive and finite")
    existing_x = [0.0, 1.0, 2.0, 3.0, 4.0] if model == "quadratic" else [0.0, 1.0, 2.0, 3.0]
    candidate_grid = [round(index * 0.1, 3) for index in range(0, 101)]
    plan = plan_experiment(
        existing_x,
        model=model,
        candidate_x=candidate_grid,
        budget=budget,
        objective="D",
        noise_sigma=noise_sigma,
        target_parameter="slope",
    )
    planned_x = plan["planned_times"]
    true_parameters = (
        np.asarray([1.2, 0.7], dtype=np.float64)
        if model == "linear"
        else np.asarray([1.2, 0.5, -0.02], dtype=np.float64)
    )
    rng = np.random.default_rng(seed)
    parameter_count = len(true_parameters)

    def simulate(additional_times: list[float]) -> np.ndarray:
        times = existing_x + additional_times
        design = _design_matrix(times, model)
        values = design @ true_parameters + rng.normal(0.0, noise_sigma, size=len(times))
        return _fit_polynomial_parameters(times, list(values), model)

    planned_errors = []
    random_errors = []
    planned_target_errors = []
    random_target_errors = []
    planned_variances = []
    random_variances = []
    planned_parameter_variances = []
    random_parameter_variances = []
    random_design_times: list[list[float]] = []
    sigma_squared = noise_sigma ** 2
    for _trial in range(trials):
        fitted_planned = simulate(planned_x)
        planned_errors.append((fitted_planned - true_parameters) ** 2)
        planned_target_errors.append(float(fitted_planned[1] - true_parameters[1]) ** 2)
        # Random additional times sampled uniformly (with replacement) from the candidate grid.
        chosen = sorted(float(rng.choice(candidate_grid)) for _ in range(budget))
        random_design_times.append(chosen)
        fitted_random = simulate(chosen)
        random_errors.append((fitted_random - true_parameters) ** 2)
        random_target_errors.append(float(fitted_random[1] - true_parameters[1]) ** 2)
        for times, storage, parameter_storage in (
            (existing_x + planned_x, planned_variances, planned_parameter_variances),
            (existing_x + chosen, random_variances, random_parameter_variances),
        ):
            design = _design_matrix(times, model)
            information = design.T @ design
            try:
                inverse = np.linalg.inv(information)
                storage.append(sigma_squared * float(inverse[1, 1]))
                parameter_storage.append(sigma_squared * float(np.trace(inverse)))
            except np.linalg.LinAlgError:
                storage.append(float("inf"))
                parameter_storage.append(float("inf"))
    planned_mse = float(np.mean(np.sum(planned_errors, axis=1)))
    random_mse = float(np.mean(np.sum(random_errors, axis=1)))
    planned_target_mse = float(np.mean(planned_target_errors))
    random_target_mse = float(np.mean(random_target_errors))
    planned_mean_variance = float(np.mean(planned_variances))
    random_mean_variance = float(np.mean(random_variances))
    planned_mean_parameter_variance = float(np.mean(planned_parameter_variances))
    random_mean_parameter_variance = float(np.mean(random_parameter_variances))
    checks = [
        {
            "name": "planned_expected_parameter_variance_better_than_random",
            "passed": planned_mean_parameter_variance < random_mean_parameter_variance,
            "planned_expected_parameter_variance": planned_mean_parameter_variance,
            "random_expected_parameter_variance": random_mean_parameter_variance,
            "note": (
                "Rao-Blackwellized expected parameter MSE = sigma^2 * trace((X'X)^-1); "
                "reported alongside finite-trial empirical MSE"
            ),
        },
        {
            "name": "planned_slope_mse_better_than_random",
            "passed": planned_target_mse < random_target_mse,
            "planned_slope_mse": planned_target_mse,
            "random_slope_mse": random_target_mse,
        },
        {
            "name": "planned_theoretical_slope_variance_lower",
            "passed": planned_mean_variance < random_mean_variance,
            "planned_mean_slope_variance": planned_mean_variance,
            "random_mean_slope_variance": random_mean_variance,
        },
    ]
    failed = [check for check in checks if not check["passed"]]
    return {
        "schema_version": 1,
        "report_kind": "experiment_planning_validation",
        "seed": seed,
        "trials": trials,
        "noise_sigma": noise_sigma,
        "model": model,
        "existing_design": existing_x,
        "candidate_grid": {"minimum": min(candidate_grid), "maximum": max(candidate_grid), "count": len(candidate_grid)},
        "plan": plan,
        "random_design_example": random_design_times[:5],
        "summary": {
            "checks_passed": len(checks) - len(failed),
            "checks_total": len(checks),
            "failed_checks": failed,
            "passed": not failed,
            "planned_expected_parameter_variance": planned_mean_parameter_variance,
            "random_expected_parameter_variance": random_mean_parameter_variance,
            "planned_empirical_parameter_mse": planned_mse,
            "random_empirical_parameter_mse": random_mse,
            "planned_slope_mse": planned_target_mse,
            "random_slope_mse": random_target_mse,
            "planned_mean_slope_variance": planned_mean_variance,
            "random_mean_slope_variance": random_mean_variance,
        },
        "checks": checks,
        "assumptions": [
            "the model is correctly specified and errors are independent Gaussian with known sigma",
            "planned times are chosen from the same candidate grid as random times",
            "existing observations remain fixed while additional times are compared",
        ],
        "limitations": [
            "in-silico validation cannot guarantee improvement under unmodeled real-world cost or model discrepancy",
            "random baseline is one sampling strategy; other designs may perform differently",
            "planning assumes i.i.d. observations and no temporal drift or correlated noise",
        ],
    }


def rank_uncertainty_drivers(
    envelope: dict[str, Any],
    *,
    calibration_relative_uncertainty: float = 0.0,
    timing_uncertainty_s: float = 0.0,
    tracking_position_uncertainty: float = 0.0,
    tracking_correlation_time_s: float = 0.0,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Rank which error-budget component dominates current uncertainty."""
    try:
        budget = propagate_error_budget(
            envelope,
            calibration_relative_uncertainty=calibration_relative_uncertainty,
            timing_uncertainty_s=timing_uncertainty_s,
            tracking_position_uncertainty=tracking_position_uncertainty,
            tracking_correlation_time_s=tracking_correlation_time_s,
            confidence_level=confidence_level,
        )
    except UncertaintyError as error:
        raise ExperimentError(str(error)) from error
    contributions: dict[str, float] = {
        "statistical": 0.0,
        "calibration": 0.0,
        "timing": 0.0,
        "correlated_tracking": 0.0,
    }
    affected: dict[str, set[str]] = {key: set() for key in contributions}
    for measurement in budget["measurements"]:
        if measurement.get("status") != "combined_estimate":
            continue
        measurement_id = str(measurement.get("measurement_id"))
        statistical = measurement.get("statistical_half_width") or [0.0]
        components = measurement.get("systematic_components") or {}
        for key, values in (
            ("statistical", statistical),
            ("calibration", components.get("calibration") or [0.0]),
            ("timing", components.get("timing") or [0.0]),
            ("correlated_tracking", components.get("correlated_tracking") or [0.0]),
        ):
            squared = sum(float(value) ** 2 for value in values)
            if squared > 0.0:
                contributions[key] += squared
                affected[key].add(measurement_id)
    total = sum(contributions.values())
    actions = {
        "statistical": "collect more observations or extend the observation time span to reduce residual statistical uncertainty",
        "calibration": "refine or re-measure the planar scale reference / calibration with a known uncertainty",
        "timing": "stabilize or verify frame/sensor timing, or use a higher-precision clock",
        "correlated_tracking": "reduce correlated tracking error with an independent view, better detector, or denser sampling",
    }
    drivers = []
    for component, squared in sorted(contributions.items(), key=lambda item: -item[1]):
        share = squared / total if total > 0.0 else 0.0
        drivers.append({
            "component": component,
            "variance_contribution": squared,
            "variance_share": share,
            "expected_information_gain_if_removed": round(share, 4),
            "affected_measurement_ids": sorted(affected[component]),
            "suggested_action": actions[component],
        })
    return {
        "schema_version": 1,
        "report_kind": "uncertainty_driver_ranking",
        "analysis_id": envelope.get("analysis_id") if isinstance(envelope, dict) else None,
        "inputs": budget["inputs"],
        "drivers": drivers,
        "dominant_driver": drivers[0]["component"] if drivers and total > 0 else None,
        "total_variance_contribution": total,
        "measurements": budget["measurements"],
        "assumptions": [
            "error components combine in quadrature as in the error-budget model",
            "variance shares estimate which component to reduce; they are not calibrated probabilities",
        ],
        "limitations": budget.get("limitations", []) + [
            "driver ranking inherits all first-order uncertainty-propagation assumptions",
            "reducing one component yields diminishing returns once it is no longer dominant",
        ],
    }


def plan_from_payload(payload: dict[str, Any], *, envelope: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch an experiment-planning API payload to the appropriate planner."""
    if not isinstance(payload, dict):
        raise ExperimentError("request body must be a JSON object")
    if envelope is not None:
        return rank_uncertainty_drivers(
            envelope,
            calibration_relative_uncertainty=payload.get("calibration_relative_uncertainty", 0.0),
            timing_uncertainty_s=payload.get("timing_uncertainty_s", 0.0),
            tracking_position_uncertainty=payload.get("tracking_position_uncertainty", 0.0),
            tracking_correlation_time_s=payload.get("tracking_correlation_time_s", 0.0),
            confidence_level=payload.get("confidence_level", 0.95),
        )
    mode = str(payload.get("mode") or "parameter_estimation")
    if mode in ("model_discrimination", "discrimination"):
        parameters = payload.get("parameters") if isinstance(payload.get("parameters"), dict) else {}
        if "input" in payload:
            try:
                x, y, _, _ = resolve_model_input(payload.get("input"), parameters)
            except ModelSelectionError as error:
                raise ExperimentError(str(error)) from error
        else:
            x = payload.get("x")
            y = payload.get("y")
        if not isinstance(x, list) or not isinstance(y, list):
            raise ExperimentError("model_discrimination requires x and y or an input object")
        return plan_model_discriminating_observation(
            x, y,
            model_a=str(payload.get("model_a") or "linear"),
            model_b=str(payload.get("model_b") or "quadratic"),
            candidate_x=payload.get("candidate_x"),
            budget=payload_int(payload, "budget", 1),
            candidate_count=payload_int(payload, "candidate_count", 200),
        )
    existing_x = payload.get("existing_x")
    if existing_x is None and "input" in payload:
        try:
            existing_x, _, _, _ = resolve_model_input(
                payload.get("input"),
                payload.get("parameters") if isinstance(payload.get("parameters"), dict) else {},
            )
        except ModelSelectionError as error:
            raise ExperimentError(str(error)) from error
    if not isinstance(existing_x, list):
        raise ExperimentError("parameter_estimation planning requires existing_x or input observations")
    return plan_experiment(
        existing_x,
        model=str(payload.get("model") or "linear"),
        candidate_x=payload.get("candidate_x"),
        budget=payload_int(payload, "budget", 1),
        objective=str(payload.get("objective") or "D"),
        target_parameter=str(payload.get("target_parameter") or "slope"),
        noise_sigma=payload_float(payload, "noise_sigma", 1.0),
        lower=payload.get("lower"),
        upper=payload.get("upper"),
        candidate_count=payload_int(payload, "candidate_count", 200),
    )


__all__ = [
    "ExperimentError",
    "payload_float",
    "payload_int",
    "plan_experiment",
    "plan_from_payload",
    "plan_model_discriminating_observation",
    "rank_uncertainty_drivers",
    "run_prospective_validation",
]
