"""Biology domain: growth curves and Michaelis-Menten enzyme kinetics."""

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
from .statistics import StatisticsError, ols_linear

TIME_ALIASES = ["time_min", "time_h", "time_s", "time", "hours", "minutes", "seconds", "t", "x"]
SIGNAL_ALIASES = ["od600", "od", "absorbance", "fluorescence", "cell_count", "biomass", "signal", "y"]
SUBSTRATE_ALIASES = ["substrate", "substrate_concentration", "s", "concentration", "conc", "x"]
RATE_ALIASES = ["velocity", "initial_rate", "v0", "rate", "v", "y"]


def analyze_growth(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=SIGNAL_ALIASES, notes=notes)
    if len(xs) < 4:
        raise DomainError("growth analysis requires at least four observations")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    order = sorted(range(len(xs)), key=lambda index: xs[index])
    xs = [xs[index] for index in order]
    ys = [ys[index] for index in order]
    used_indices = [index for index, value in enumerate(ys) if value > 0.0]
    warnings: list[str] = []
    if len(used_indices) < len(ys):
        warnings.append(f"ignored {len(ys) - len(used_indices)} non-positive signal observation(s) in log-space fit")
    if len(used_indices) < 4:
        raise DomainError("growth analysis requires at least four positive signal observations")
    fit_x = [xs[index] for index in used_indices]
    if len(set(fit_x)) < 2:
        raise DomainError("growth analysis requires at least two distinct time points")
    fit_y = [math.log(ys[index]) for index in used_indices]
    try:
        fit = ols_linear(fit_x, fit_y, confidence_level=confidence_level)
    except StatisticsError as error:
        raise DomainError(str(error)) from error
    evidence_ids = [f"obs-{index}" for index in used_indices]
    slope = fit["slope"]
    slope_half_width = fit["slope_half_width"]
    assumptions = [
        "signal is proportional to biomass/cell quantity in the selected exponential phase",
        "log-space residuals are independent, zero-mean, and equal-variance",
        "no lag, stationary, or death phase is modeled in this fit",
    ]
    measurements: list[dict[str, Any]] = []
    if slope > 0.0:
        growth_status = (
            quantified("ordinary_least_squares_log_linear_growth_rate", confidence_level, assumptions)
            if slope_half_width is not None else
            not_quantified("fewer than three positive standards or degenerate time design")
        )
        measurements.append(make_measurement(
            "growth-rate",
            "biology.specific_growth_rate",
            [float(slope)],
            uncertainty=[float(slope_half_width)] if slope_half_width is not None else None,
            uncertainty_status=growth_status,
            unit=f"1/{x_label}",
            method="ordinary_least_squares_on_log_signal",
            evidence_ids=evidence_ids,
            limitations=[
                "specific growth rate is only valid over the exponential phase used in the fit",
                "lag phase and saturation are not modeled",
                "log-space assumptions convert multiplicative noise to additive residuals",
            ],
        ))
        doubling = math.log(2.0) / slope
        doubling_half_width = (
            abs(math.log(2.0) / (slope * slope)) * slope_half_width
            if slope_half_width is not None else None
        )
        measurements.append(make_measurement(
            "doubling-time",
            "biology.doubling_time",
            [float(doubling)],
            uncertainty=[float(doubling_half_width)] if doubling_half_width is not None else None,
            uncertainty_status=(
                quantified(
                    "delta_method_from_log_linear_growth_rate",
                    confidence_level,
                    assumptions + ["doubling time = ln(2) / growth_rate"],
                )
                if doubling_half_width is not None else
                not_quantified("growth-rate interval is unavailable")
            ),
            unit=x_label,
            method="delta_method_from_log_linear_growth_rate",
            evidence_ids=evidence_ids,
            limitations=[
                "doubling time inherits the exponential-phase model assumption",
                "interval covers model scatter only",
            ],
        ))
    else:
        warnings.append("no positive exponential growth was detected (fitted slope <= 0)")
        measurements.append(make_measurement(
            "growth-rate",
            "biology.specific_growth_rate",
            None,
            uncertainty_status=not_quantified("log-linear slope is non-positive; exponential growth is not identified"),
            unit=f"1/{x_label}",
            method="ordinary_least_squares_on_log_signal",
            evidence_ids=evidence_ids,
            limitations=["a non-positive slope does not prove death; it only fails to identify exponential growth"],
        ))
        measurements.append(make_measurement(
            "doubling-time",
            "biology.doubling_time",
            None,
            uncertainty_status=not_quantified("positive growth rate is required for doubling time"),
            unit=x_label,
            method="ln2_over_growth_rate",
            evidence_ids=evidence_ids,
            limitations=["doubling time is undefined without resolved positive growth"],
        ))
    measurements.append(make_measurement(
        "growth-log-fit-r-squared",
        "biology.log_linear_r_squared",
        [float(fit["r_squared"])],
        uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
        unit="dimensionless",
        method="ordinary_least_squares_on_log_signal",
        evidence_ids=evidence_ids,
        limitations=["high R² does not prove exponential biology; it only describes log-linearity in this window"],
    ))
    if fit["r_squared"] < 0.9:
        warnings.append(f"log-linear growth fit R² is low ({fit['r_squared']:.3f}); exponential phase may be misspecified")
    return build_domain_result(
        analysis_id=analysis_id,
        domain="biology",
        operation="growth",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters=parameters,
        measurements=measurements,
        models=[{
            "model": "exponential_growth",
            "equation": f"ln({y_label}) = ln(N0) + growth_rate * {x_label}",
            "growth_rate": slope,
            "ln_initial_signal": fit["intercept"],
            "r_squared": fit["r_squared"],
            "residual_rms_log": fit["residual_rms"],
            "observation_count": fit["observation_count"],
            "used_observation_indices": used_indices,
            "degrees_of_freedom": fit["degrees_of_freedom"],
            "confidence_level": confidence_level,
        }],
        events=[],
        warnings=notes + warnings,
        limitations=[
            "only a single exponential phase is modeled; no automatic phase segmentation is performed",
            "signal-to-biomass proportionality and instrument linearity are assumed",
            "correlated census/sampling errors are not modeled",
        ],
        provenance={"fit": "ordinary_least_squares_on_log_signal"},
    )


def _fit_michaelis_menten_nls(
    substrate: list[float],
    velocity: list[float],
    *,
    confidence_level: float,
) -> dict[str, Any]:
    """Fit ``v = Vmax*S/(Km+S)`` by unweighted Levenberg-Marquardt NLS."""
    s = np.asarray(substrate, dtype=np.float64)
    v = np.asarray(velocity, dtype=np.float64)
    count = len(s)
    if count < 3:
        raise DomainError("Michaelis-Menten nonlinear fit requires at least three positive pairs")
    warnings: list[str] = []
    initialization = "lineweaver_burk_initialization"
    initial_vmax = None
    initial_km = None
    try:
        linearized = ols_linear(
            [1.0 / value for value in substrate],
            [1.0 / value for value in velocity],
            confidence_level=confidence_level,
        )
        if linearized["intercept"] > 0.0 and linearized["slope"] > 0.0:
            initial_vmax = 1.0 / linearized["intercept"]
            initial_km = linearized["slope"] / linearized["intercept"]
    except StatisticsError:
        linearized = None
    if (
        initial_vmax is None
        or initial_km is None
        or not math.isfinite(initial_vmax)
        or not math.isfinite(initial_km)
        or initial_vmax <= 0.0
        or initial_km <= 0.0
    ):
        initialization = "heuristic_initialization"
        initial_vmax = max(float(np.max(v)) * 1.5, 1e-9)
        positive_s = [value for value in substrate if value > 0.0]
        initial_km = float(np.median(positive_s)) if positive_s else 1.0
        warnings.append(
            "linearized parameters were not positive; using heuristic nonlinear-fit initialization"
        )
    theta = np.log(np.asarray([initial_vmax, initial_km], dtype=np.float64))

    def evaluate(parameters: np.ndarray):
        if not np.isfinite(parameters).all() or np.max(np.abs(parameters)) > 60.0:
            return None
        vmax = float(np.exp(parameters[0]))
        km = float(np.exp(parameters[1]))
        denominator = km + s
        predicted = vmax * s / denominator
        residual = v - predicted
        sse = float(residual @ residual)
        jacobian = np.column_stack([
            predicted,
            -predicted * km / denominator,
        ])
        return {
            "vmax": vmax,
            "km": km,
            "predicted": predicted,
            "residual": residual,
            "sse": sse,
            "jacobian": jacobian,
        }

    current = evaluate(theta)
    if current is None:
        raise DomainError("Michaelis-Menten nonlinear fit failed to initialize numerically")
    damping = 1e-3
    converged = False
    iterations = 0
    for iteration in range(1, 201):
        iterations = iteration
        jacobian = current["jacobian"]
        residual = current["residual"]
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residual
        diagonal = np.maximum(np.diag(normal), 1e-12)
        try:
            step = np.linalg.solve(
                normal + damping * np.diag(diagonal),
                gradient,
            )
        except np.linalg.LinAlgError:
            damping *= 10.0
            if damping > 1e12:
                break
            continue
        candidate_theta = theta + step
        candidate = evaluate(candidate_theta)
        if candidate is not None and candidate["sse"] < current["sse"]:
            improvement = (current["sse"] - candidate["sse"]) / max(current["sse"], 1e-300)
            theta = candidate_theta
            current = candidate
            damping = max(damping / 3.0, 1e-12)
            if np.linalg.norm(step) < 1e-10 or improvement < 1e-13:
                converged = True
                break
        else:
            damping *= 10.0
            if damping > 1e12:
                break
    if not converged:
        # Accept when the gradient is negligible even if the last step improved little.
        gradient_norm = float(np.linalg.norm(current["jacobian"].T @ current["residual"]))
        if gradient_norm <= 1e-8 * max(1.0, float(np.linalg.norm(current["residual"]))):
            converged = True
    vmax = current["vmax"]
    km = current["km"]
    sse = current["sse"]
    jacobian = current["jacobian"]
    variance = sse / (count - 2) if count > 2 else None
    covariance_log = None
    vmax_half_width = None
    km_half_width = None
    critical = None
    if variance is not None:
        try:
            information_inverse = np.linalg.inv(jacobian.T @ jacobian)
        except np.linalg.LinAlgError:
            information_inverse = None
        if information_inverse is not None:
            covariance_log = variance * information_inverse
            try:
                critical = t_critical_two_sided(1.0 - confidence_level, float(count - 2))
            except ValueError:
                critical = None
            if critical is not None:
                se_log_vmax = math.sqrt(max(float(covariance_log[0, 0]), 0.0))
                se_log_km = math.sqrt(max(float(covariance_log[1, 1]), 0.0))
                vmax_half_width = float(critical * vmax * se_log_vmax)
                km_half_width = float(critical * km * se_log_km)
    mean_velocity = float(np.mean(v))
    total_sum_squares = float(np.sum((v - mean_velocity) ** 2))
    r_squared = 1.0 - sse / total_sum_squares if total_sum_squares > 0.0 else (1.0 if sse <= 1e-18 else 0.0)
    if not converged:
        warnings.append("Michaelis-Menten nonlinear least squares did not reach strict convergence tolerance")
    return {
        "vmax": vmax,
        "km": km,
        "vmax_half_width": vmax_half_width,
        "km_half_width": km_half_width,
        "r_squared": r_squared,
        "residual_rms": math.sqrt(sse / count),
        "sse": sse,
        "observation_count": count,
        "degrees_of_freedom": count - 2,
        "confidence_level": confidence_level,
        "converged": converged,
        "iterations": iterations,
        "initialization": initialization,
        "initial_vmax": initial_vmax,
        "initial_km": initial_km,
        "linearized_fit": (
            {
                "intercept": linearized["intercept"],
                "slope": linearized["slope"],
                "r_squared": linearized["r_squared"],
            }
            if linearized is not None else None
        ),
        "warnings": warnings,
    }


def analyze_michaelis_menten(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=SUBSTRATE_ALIASES, y_aliases=RATE_ALIASES, notes=notes)
    if len(xs) < 3:
        raise DomainError("Michaelis-Menten analysis requires at least three substrate/rate pairs")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    used_indices = [
        index for index, (xv, yv) in enumerate(zip(xs, ys))
        if xv > 0.0 and yv > 0.0
    ]
    warnings: list[str] = []
    if len(used_indices) < len(xs):
        warnings.append(f"ignored {len(xs) - len(used_indices)} non-positive substrate/rate observation(s)")
    if len(used_indices) < 3:
        raise DomainError("Michaelis-Menten fit requires at least three positive pairs")
    substrate = [xs[index] for index in used_indices]
    velocity = [ys[index] for index in used_indices]
    if len(set(substrate)) < 2:
        raise DomainError("Michaelis-Menten fit requires at least two distinct substrate concentrations")
    fit = _fit_michaelis_menten_nls(substrate, velocity, confidence_level=confidence_level)
    warnings.extend(fit["warnings"])
    evidence_ids = [f"obs-{index}" for index in used_indices]
    assumptions = [
        "velocities follow the single-site Michaelis-Menten model v = Vmax*S/(Km+S)",
        "initial-rate velocity residuals are independent, zero-mean, and equal-variance on the original scale",
        "substrate concentration is exact or its error is negligible",
        "no cooperativity, substrate inhibition, or enzyme inactivation is present",
    ]
    diagnostics = (
        quantified(
            "levenberg_marquardt_nonlinear_least_squares_jacobian_covariance",
            confidence_level,
            assumptions,
        )
        if fit["vmax_half_width"] is not None and fit["km_half_width"] is not None else
        not_quantified("nonlinear least-squares covariance is unavailable")
    )
    measurements: list[dict[str, Any]] = []
    for measurement_id, quantity, value, half_width, unit, description in (
        ("mm-vmax", "biology.michaelis_menten_vmax", fit["vmax"], fit["vmax_half_width"], y_label, "maximum velocity Vmax"),
        ("mm-km", "biology.michaelis_menten_km", fit["km"], fit["km_half_width"], x_label, "Michaelis constant Km"),
    ):
        measurements.append(make_measurement(
            measurement_id,
            quantity,
            [float(value)],
            uncertainty=[float(half_width)] if half_width is not None else None,
            uncertainty_status=diagnostics if half_width is not None else not_quantified("nonlinear covariance unavailable"),
            unit=unit,
            method="levenberg_marquardt_nonlinear_least_squares",
            evidence_ids=evidence_ids,
            limitations=[
                f"{description} is estimated by unweighted nonlinear least squares on original-scale velocities",
                "outliers, heteroscedasticity, substrate inhibition, and enzyme inactivation are not modeled",
                "uncertainty is based on a local linearized covariance (delta method in log-parameter space)",
            ],
        ))
    measurements.append(make_measurement(
        "mm-fit-r-squared",
        "biology.michaelis_menten_r_squared",
        [float(fit["r_squared"])],
        uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
        unit="dimensionless",
        method="levenberg_marquardt_nonlinear_least_squares",
        evidence_ids=evidence_ids,
        limitations=["high R² does not prove the Michaelis-Menten mechanism"],
    ))
    if fit["r_squared"] < 0.9:
        warnings.append(f"Michaelis-Menten fit R² is low ({fit['r_squared']:.3f}); kinetic model may be misspecified")
    # Identifiability: when Km lies far outside the sampled substrate
    # range (or collapses to ~0), the data only constrain some
    # combination of parameters — reporting Vmax/Km without qualification
    # would be misleading even at R²=1.0 (e.g. purely linear v vs S data).
    _s_max = max(substrate) if substrate else 0.0
    _v_max = max(velocity) if velocity else 0.0
    if _s_max > 0.0 and fit["km"] > 10.0 * _s_max:
        warnings.append(
            f"fitted Km ({fit['km']:.6g}) is far above the largest sampled substrate "
            f"concentration ({_s_max:.6g}); saturation was not observed, so Vmax and Km "
            "are not separately identifiable — only their ratio Vmax/Km is constrained"
        )
    if _s_max > 0.0 and fit["km"] < 1e-9 * _s_max:
        warnings.append(
            "fitted Km collapsed to ~0; the data show no saturable concentration dependence "
            "within the sampled range (step-like or non-Michaelis-Menten kinetics)"
        )
    if _v_max > 0.0 and fit["vmax"] > 100.0 * _v_max:
        warnings.append(
            f"fitted Vmax ({fit['vmax']:.6g}) extrapolates far beyond the largest observed "
            f"rate ({_v_max:.6g}); treat Vmax as an extrapolated bound, not a measured plateau"
        )
    return build_domain_result(
        analysis_id=analysis_id,
        domain="biology",
        operation="michaelis_menten",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters=parameters,
        measurements=measurements,
        models=[{
            "model": "michaelis_menten",
            "equation": f"{y_label} = Vmax * {x_label} / (Km + {x_label})",
            "vmax": fit["vmax"],
            "km": fit["km"],
            "r_squared": fit["r_squared"],
            "residual_rms": fit["residual_rms"],
            "observation_count": fit["observation_count"],
            "used_observation_indices": used_indices,
            "degrees_of_freedom": fit["degrees_of_freedom"],
            "confidence_level": confidence_level,
            "converged": fit["converged"],
            "iterations": fit["iterations"],
            "initialization": fit["initialization"],
            "linearized_initial_fit": fit["linearized_fit"],
        }],
        events=[],
        warnings=notes + warnings,
        limitations=[
            "unweighted nonlinear least squares assumes additive equal-variance velocity errors",
            "only initial-rate, non-cooperative Michaelis-Menten kinetics are modeled",
            "units of Vmax and Km follow the supplied column labels",
        ],
        provenance={"fit": "levenberg_marquardt_nonlinear_least_squares"},
    )


__all__ = ["analyze_growth", "analyze_michaelis_menten"]
