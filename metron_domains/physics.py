"""Physics domain: exponential decay and oscillatory motion analysis."""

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
from .statistics import StatisticsError, ols_linear

TIME_ALIASES = ["time_s", "time_ms", "time_min", "time_h", "time", "t", "x"]
VALUE_ALIASES = ["value", "signal", "counts", "activity", "displacement", "angle", "voltage", "y"]


def _student_t(alpha: float, dof: float) -> float:
    try:
        return t_critical_two_sided(alpha, dof)
    except ValueError as error:  # pragma: no cover - defensive
        raise DomainError(str(error)) from error


def analyze_decay(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=VALUE_ALIASES, notes=notes)
    if len(xs) < 4:
        raise DomainError("decay analysis requires at least four observations")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    order = sorted(range(len(xs)), key=lambda index: xs[index])
    xs = [xs[index] for index in order]
    ys = [ys[index] for index in order]
    used_indices = [index for index, value in enumerate(ys) if value > 0.0]
    warnings: list[str] = []
    if len(used_indices) < len(ys):
        warnings.append(f"ignored {len(ys) - len(used_indices)} non-positive observation(s) in log-space fit")
    if len(used_indices) < 4:
        raise DomainError("decay analysis requires at least four positive observations")
    fit_x = [xs[index] for index in used_indices]
    if len(set(fit_x)) < 2:
        raise DomainError("decay analysis requires at least two distinct time points")
    fit_y = [math.log(ys[index]) for index in used_indices]
    try:
        fit = ols_linear(fit_x, fit_y, confidence_level=confidence_level)
    except StatisticsError as error:
        raise DomainError(str(error)) from error
    slope = fit["slope"]
    slope_width = fit["slope_half_width"]
    evidence_ids = [f"obs-{index}" for index in used_indices]
    assumptions = [
        "signal follows a single exponential decay with no background offset in the model",
        "log-space residuals are independent, zero-mean, and equal-variance",
        "time origin and time units follow the supplied column",
    ]
    measurements: list[dict[str, Any]] = []
    if slope < 0.0:
        decay_rate = -slope
        rate_width = slope_width
        rate_status = (
            quantified("ordinary_least_squares_log_linear_decay_rate", confidence_level, assumptions)
            if rate_width is not None else
            not_quantified("fewer than three positive observations prevents interval estimation")
        )
        measurements.append(make_measurement(
            "decay-rate",
            "physics.exponential_decay_rate",
            [float(decay_rate)],
            uncertainty=[float(rate_width)] if rate_width is not None else None,
            uncertainty_status=rate_status,
            unit=f"1/{x_label}",
            method="ordinary_least_squares_on_log_signal",
            evidence_ids=evidence_ids,
            limitations=[
                "decay rate assumes a single exponential component",
                "background offset must be subtracted before log transformation",
                "log-space assumptions convert multiplicative noise to additive residuals",
            ],
        ))
        # A near-zero fitted rate (e.g. a constant signal) makes the
        # half-life explode to meaningless magnitudes; report it as
        # indeterminate instead of a spurious astronomically large value.
        _x_span = (max(xs) - min(xs)) if xs else 0.0
        _rate_identifiable = decay_rate > 0.0 and decay_rate * _x_span > 1e-6
        if not _rate_identifiable:
            warnings.append(
                "fitted decay rate is effectively zero over the observed window; "
                "half-life is not identifiable from this signal"
            )
        half_life = math.log(2.0) / decay_rate if _rate_identifiable else None
        half_life_width = (
            math.log(2.0) / (decay_rate * decay_rate) * rate_width
            if rate_width is not None and _rate_identifiable else None
        )
        measurements.append(make_measurement(
            "decay-half-life",
            "physics.half_life",
            [float(half_life)] if half_life is not None else None,
            uncertainty=[float(half_life_width)] if half_life_width is not None else None,
            uncertainty_status=(
                quantified(
                    "delta_method_from_log_linear_decay_rate",
                    confidence_level,
                    assumptions + ["half_life = ln(2) / decay_rate"],
                )
                if half_life_width is not None else
                not_quantified("decay-rate interval is unavailable")
            ),
            unit=x_label,
            method="delta_method_from_log_linear_decay_rate",
            evidence_ids=evidence_ids,
            limitations=[
                "half-life inherits single-exponential model assumptions",
                "interval covers model scatter only",
            ],
        ))
    else:
        warnings.append("no positive exponential decay was detected (fitted log slope >= 0)")
        measurements.append(make_measurement(
            "decay-rate",
            "physics.exponential_decay_rate",
            None,
            uncertainty_status=not_quantified("log-linear slope is non-negative; exponential decay is not identified"),
            unit=f"1/{x_label}",
            method="ordinary_least_squares_on_log_signal",
            evidence_ids=evidence_ids,
            limitations=["failure to identify decay does not prove a non-decaying process"],
        ))
        measurements.append(make_measurement(
            "decay-half-life",
            "physics.half_life",
            None,
            uncertainty_status=not_quantified("positive decay rate is required for half-life"),
            unit=x_label,
            method="ln2_over_decay_rate",
            evidence_ids=evidence_ids,
            limitations=["half-life is undefined without resolved exponential decay"],
        ))
    measurements.append(make_measurement(
        "decay-log-fit-r-squared",
        "physics.log_linear_r_squared",
        [float(fit["r_squared"])],
        uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
        unit="dimensionless",
        method="ordinary_least_squares_on_log_signal",
        evidence_ids=evidence_ids,
        limitations=["high R² does not prove a single exponential mechanism"],
    ))
    if fit["r_squared"] < 0.9:
        warnings.append(f"log-linear decay fit R² is low ({fit['r_squared']:.3f}); single-exponential model may be misspecified")
    return build_domain_result(
        analysis_id=analysis_id,
        domain="physics",
        operation="decay",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters=parameters,
        measurements=measurements,
        models=[{
            "model": "exponential_decay",
            "equation": f"{y_label} = A * exp(-decay_rate * {x_label})",
            "decay_rate": -slope if slope < 0.0 else None,
            "log_fit_slope": slope,
            "amplitude": math.exp(fit["intercept"]),
            "r_squared": fit["r_squared"],
            "residual_rms_log": fit["residual_rms"],
            "observation_count": fit["observation_count"],
            "used_observation_indices": used_indices,
            "confidence_level": confidence_level,
        }],
        events=[],
        warnings=notes + warnings,
        limitations=[
            "only a single exponential decay without offset is modeled",
            "zero/negative readings are excluded from log-space estimation",
            "correlated measurement errors are not modeled",
        ],
        provenance={"fit": "ordinary_least_squares_on_log_signal"},
    )


def _moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return list(values)
    half = window // 2
    result: list[float] = []
    for index in range(len(values)):
        low = max(0, index - half)
        high = min(len(values), index + half + 1)
        result.append(sum(values[low:high]) / (high - low))
    return result


def _sinusoid_power(times: np.ndarray, values: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    power = np.empty(len(frequencies), dtype=np.float64)
    chunk_size = 256
    for start in range(0, len(frequencies), chunk_size):
        block = frequencies[start:start + chunk_size]
        angles = 2.0 * np.pi * np.abs(block)[:, None] * times[None, :]
        cos_matrix = np.cos(angles)
        sin_matrix = np.sin(angles)
        scc = np.sum(cos_matrix * cos_matrix, axis=1)
        sss = np.sum(sin_matrix * sin_matrix, axis=1)
        scs = np.sum(cos_matrix * sin_matrix, axis=1)
        det = scc * sss - scs * scs
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        rhs_c = cos_matrix @ values
        rhs_s = sin_matrix @ values
        beta_c = (sss * rhs_c - scs * rhs_s) / det
        beta_s = (scc * rhs_s - scs * rhs_c) / det
        power[start:start + len(block)] = beta_c * rhs_c + beta_s * rhs_s
    return power


def _fit_sinusoid(frequency: float, times: np.ndarray, values: np.ndarray):
    angle = 2.0 * np.pi * frequency * times
    cos_values = np.cos(angle)
    sin_values = np.sin(angle)
    design = np.column_stack([cos_values, sin_values])
    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    predicted = design @ beta
    residual = values - predicted
    sse = float(residual @ residual)
    return float(beta[0]), float(beta[1]), sse


def _estimate_oscillation_spectral(
    times: np.ndarray,
    values: np.ndarray,
    *,
    min_period: float,
    max_period: float,
    grid_size: int,
    confidence_level: float,
) -> dict[str, Any]:
    centered_times = times - times.mean()
    centered_values = values - values.mean()
    stt = float(centered_values @ centered_values)
    if stt <= 0.0:
        return {"ok": False, "reason": "signal has zero variance"}
    frequencies = np.linspace(1.0 / max_period, 1.0 / min_period, grid_size)
    power = _sinusoid_power(centered_times, centered_values, frequencies)
    best_index = int(np.argmax(power))
    best_frequency = float(frequencies[best_index])
    if 0 < best_index < len(frequencies) - 1:
        low = float(frequencies[best_index - 1])
        high = float(frequencies[best_index + 1])
        golden = (math.sqrt(5.0) - 1.0) / 2.0
        left_probe = high - golden * (high - low)
        right_probe = low + golden * (high - low)
        left_value = _fit_sinusoid(left_probe, centered_times, centered_values)[2]
        right_value = _fit_sinusoid(right_probe, centered_times, centered_values)[2]
        for _ in range(70):
            if high - low <= 1e-12 * max(1.0, best_frequency):
                break
            if left_value <= right_value:
                high = right_probe
                right_probe = left_probe
                right_value = left_value
                left_probe = high - golden * (high - low)
                left_value = _fit_sinusoid(left_probe, centered_times, centered_values)[2]
            else:
                low = left_probe
                left_probe = right_probe
                left_value = right_value
                right_probe = low + golden * (high - low)
                right_value = _fit_sinusoid(right_probe, centered_times, centered_values)[2]
        best_frequency = float(0.5 * (low + high))
    beta_c, beta_s, sse = _fit_sinusoid(best_frequency, centered_times, centered_values)
    amplitude = math.hypot(beta_c, beta_s)
    r_squared = max(0.0, 1.0 - sse / stt) if stt > 0.0 else 0.0
    period = 1.0 / best_frequency
    frequency_half_width = None
    status_reason = None
    count = len(times)
    dof = count - 2
    if dof > 0:
        step = float(frequencies[1] - frequencies[0]) if len(frequencies) > 1 else best_frequency * 0.01
        delta = max(best_frequency * 1e-3, min(step, best_frequency * 1e-2), 1e-6)
        _, _, sse_plus = _fit_sinusoid(min(best_frequency + delta, frequencies[-1]), centered_times, centered_values)
        _, _, sse_minus = _fit_sinusoid(max(best_frequency - delta, frequencies[0]), centered_times, centered_values)
        curvature = (sse_plus - 2.0 * sse + sse_minus) / (delta * delta)
        if curvature > 1e-18:
            variance = sse / dof
            try:
                critical = _student_t(1.0 - confidence_level, float(dof))
            except DomainError:
                critical = None
            if critical is not None:
                frequency_half_width = float(critical * math.sqrt(2.0 * variance / curvature))
        else:
            status_reason = "periodogram curvature is not positive; frequency interval is unavailable"
    if frequency_half_width is None and status_reason is None:
        status_reason = "fewer than three observations prevents frequency interval estimation"
    period_half_width = (
        frequency_half_width / (best_frequency * best_frequency)
        if frequency_half_width is not None else None
    )
    return {
        "ok": True,
        "frequency": best_frequency,
        "period": period,
        "frequency_half_width": frequency_half_width,
        "period_half_width": period_half_width,
        "amplitude": amplitude,
        "r_squared": r_squared,
        "sse": sse,
        "residual_rms": math.sqrt(sse / count),
        "beta_cos": beta_c,
        "beta_sin": beta_s,
        "frequency_range": [float(frequencies[0]), float(frequencies[-1])],
        "grid_size": grid_size,
        "boundary_peak": best_index in (0, len(frequencies) - 1),
        "uncertainty_reason": status_reason,
        "critical_value": (
            _student_t(1.0 - confidence_level, float(dof)) if dof > 0 else None
        ),
        "confidence_level": confidence_level,
    }


def analyze_oscillation(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=VALUE_ALIASES, notes=notes)
    if len(xs) < 6:
        raise DomainError("oscillation analysis requires at least six observations")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    order = sorted(range(len(xs)), key=lambda index: xs[index])
    xs = [xs[index] for index in order]
    ys = [ys[index] for index in order]
    if any(second <= first for first, second in zip(xs, xs[1:])):
        raise DomainError("oscillation time values must be strictly increasing after sorting (duplicates not allowed)")
    times_array = np.asarray(xs, dtype=np.float64)
    values_array = np.asarray(ys, dtype=np.float64)
    intervals = np.diff(times_array)
    median_dt = float(np.median(intervals))
    span = float(times_array[-1] - times_array[0])
    if median_dt <= 0.0 or span <= 0.0:
        raise DomainError("oscillation time span and spacing must be positive")
    min_period = parameters.get("min_period")
    max_period = parameters.get("max_period")
    min_period = max(3.0 * median_dt, span / 500.0) if min_period is None else float(min_period)
    max_period = 0.9 * span if max_period is None else float(max_period)
    if not (math.isfinite(min_period) and math.isfinite(max_period)) or min_period <= 0.0 or max_period <= min_period:
        raise DomainError("require 0 < min_period < max_period with finite values")
    grid_size = param_int(parameters, "frequency_grid", 1600)
    if grid_size < 64 or grid_size > 50000:
        raise DomainError("frequency_grid must be within [64, 50000]")
    smooth_window = param_int(parameters, "smooth_window", 1)
    if smooth_window < 1:
        raise DomainError("smooth_window must be a positive integer")
    smoothed = _moving_average(ys, smooth_window)
    mean_value = sum(smoothed) / len(smoothed)
    centered = [value - mean_value for value in smoothed]
    max_positive = max(centered)
    if max_positive <= 0.0:
        raise DomainError("oscillation analysis requires a positive-varying signal around its mean")
    min_peak_fraction = param_float(parameters, "min_peak_fraction", 0.2)
    if not 0.0 <= min_peak_fraction <= 1.0:
        raise DomainError("min_peak_fraction must be within [0, 1]")
    spectral = _estimate_oscillation_spectral(
        times_array,
        np.asarray(smoothed, dtype=np.float64),
        min_period=min_period,
        max_period=max_period,
        grid_size=grid_size,
        confidence_level=confidence_level,
    )
    threshold = min_peak_fraction * max_positive
    raw_peak_indices: list[int] = []
    for index in range(1, len(centered) - 1):
        if centered[index] > centered[index - 1] and centered[index] >= centered[index + 1] and centered[index] >= threshold:
            raw_peak_indices.append(index)
    # Filter peak candidates closer than half the spectral period, keeping the
    # largest amplitude in each local neighborhood. This suppresses ripples and
    # shoulders on real oscillatory signals while preserving cycle peaks.
    peak_indices: list[int] = []
    if spectral.get("ok"):
        min_distance = 0.5 * float(spectral["period"])
        candidates = sorted(raw_peak_indices, key=lambda index: -centered[index])
        for candidate in candidates:
            if all(abs(xs[candidate] - xs[existing]) >= min_distance for existing in peak_indices):
                peak_indices.append(candidate)
        peak_indices.sort()
    else:
        peak_indices = raw_peak_indices
    peak_times = [xs[index] for index in peak_indices]
    peak_values = [centered[index] for index in peak_indices]
    inter_peak_intervals = [later - earlier for earlier, later in zip(peak_times, peak_times[1:])]
    observation_ids = [f"obs-{index}" for index in range(len(xs))]
    measurements: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    warnings: list[str] = []
    for peak_number, (index, time_value, amplitude) in enumerate(zip(peak_indices, peak_times, peak_values), start=1):
        local_evidence = observation_ids[max(0, index - 1): min(len(xs), index + 2)]
        events.append({
            "id": f"oscillation-peak-{peak_number}",
            "event_type": "oscillation_peak",
            "time": float(time_value),
            "displacement_from_mean": float(amplitude),
            "x_label": x_label,
            "event_status": "provisional",
            "confidence": None,
            "confidence_basis": None,
            "evidence_observation_ids": local_evidence,
        })
    if spectral.get("ok") and len(peak_indices) >= 2:
        period = float(spectral["period"])
        period_width = spectral.get("period_half_width")
        frequency = float(spectral["frequency"])
        frequency_width = spectral.get("frequency_half_width")
        if spectral.get("uncertainty_reason"):
            warnings.append(str(spectral["uncertainty_reason"]))
        period_status = (
            quantified(
                "sinusoid_periodogram_curvature_student_t",
                confidence_level,
                [
                    "signal is modeled as a single dominant sinusoid plus independent equal-variance residuals",
                    "time values are exact and uniform sampling is not required",
                    "interval derives from local periodogram curvature at the fitted frequency",
                ],
            )
            if period_width is not None else
            not_quantified(str(spectral.get("uncertainty_reason") or "period interval is unavailable"))
        )
        frequency_status = (
            quantified(
                "delta_method_from_periodogram_period",
                confidence_level,
                ["frequency = 1 / period", "period interval derives from sinusoid periodogram curvature"],
            )
            if frequency_width is not None else
            not_quantified(str(spectral.get("uncertainty_reason") or "frequency interval is unavailable"))
        )
        evidence_ids = observation_ids
        measurements.append(make_measurement(
            "oscillation-period",
            "physics.oscillation_period",
            [period],
            uncertainty=[float(period_width)] if period_width is not None else None,
            uncertainty_status=period_status,
            unit=x_label,
            method="least_squares_sinusoid_periodogram_with_peak_events",
            evidence_ids=evidence_ids,
            limitations=[
                "period estimate assumes a single dominant sinusoidal component",
                "multi-mode/forced/non-sinusoidal signals can bias the dominant frequency",
                "period uncertainty uses local periodogram curvature under a white-residual assumption",
            ],
        ))
        measurements.append(make_measurement(
            "oscillation-frequency",
            "physics.oscillation_frequency",
            [frequency],
            uncertainty=[float(frequency_width)] if frequency_width is not None else None,
            uncertainty_status=frequency_status,
            unit=f"1/{x_label}",
            method="inverse_period",
            evidence_ids=evidence_ids,
            limitations=["frequency uncertainty inherits periodogram assumptions"],
        ))
        # Damping is estimated from the envelope of detected peaks when positive
        # amplitudes exist; constant-amplitude periodic forcing yields ~0 decrement.
        if peak_values and peak_values[0] > 0.0 and peak_values[-1] > 0.0 and len(peak_values) >= 2:
            log_decrement = math.log(peak_values[0] / peak_values[-1]) / (len(peak_values) - 1)
            damping_ratio = log_decrement / math.sqrt((2.0 * math.pi) ** 2 + log_decrement ** 2)
            damping_rate = log_decrement / period
            if len(peak_values) >= 3:
                log_amplitudes = [math.log(max(value, 1e-12)) for value in peak_values]
                try:
                    envelope_fit = ols_linear(peak_times, log_amplitudes, confidence_level=confidence_level)
                    if envelope_fit["r_squared"] < 0.5:
                        warnings.append(
                            "peak-envelope damping fit is weak (R²<0.5); damping estimate is approximate"
                        )
                except StatisticsError:
                    pass
            measurements.append(make_measurement(
                "oscillation-damping-ratio",
                "physics.damping_ratio",
                [float(damping_ratio)],
                uncertainty_status=not_quantified("damping envelope uncertainty is not modeled"),
                unit="dimensionless",
                method="logarithmic_decrement_of_peak_envelope",
                evidence_ids=evidence_ids,
                limitations=[
                    "damping estimate assumes viscous underdamped single-mode decay",
                    "amplitude noise and peak thresholding bias logarithmic decrement",
                ],
            ))
            measurements.append(make_measurement(
                "oscillation-damping-rate",
                "physics.damping_rate",
                [float(damping_rate)],
                uncertainty_status=not_quantified("damping envelope uncertainty is not modeled"),
                unit=f"1/{x_label}",
                method="logarithmic_decrement_over_period",
                evidence_ids=evidence_ids,
                limitations=["damping rate assumes exponential envelope decay between detected peaks"],
            ))
        else:
            measurements.append(make_measurement(
                "oscillation-damping-ratio",
                "physics.damping_ratio",
                None,
                uncertainty_status=not_quantified("positive peak amplitudes are required for logarithmic decrement"),
                unit="dimensionless",
                method="logarithmic_decrement_of_peak_envelope",
                evidence_ids=observation_ids,
                limitations=["damping is not identifiable when no positive peak envelope is resolved"],
            ))
            measurements.append(make_measurement(
                "oscillation-damping-rate",
                "physics.damping_rate",
                None,
                uncertainty_status=not_quantified("positive peak amplitudes are required for logarithmic decrement"),
                unit=f"1/{x_label}",
                method="logarithmic_decrement_over_period",
                evidence_ids=observation_ids,
                limitations=["damping rate is not identifiable without resolved decaying peaks"],
            ))
        mean_peak_interval = sum(inter_peak_intervals) / len(inter_peak_intervals) if inter_peak_intervals else None
        if mean_peak_interval is not None and abs(mean_peak_interval - period) > 0.1 * period:
            warnings.append(
                f"mean peak spacing ({mean_peak_interval:.4g} {x_label}) differs from periodogram period "
                f"({period:.4g} {x_label}); signal may contain multiple modes or asymmetric cycles"
            )
        if spectral.get("boundary_peak"):
            warnings.append("dominant frequency is near the search boundary; expand min_period/max_period")
        models.append({
            "model": "harmonic_oscillation",
            "peak_times": peak_times,
            "peak_amplitudes_centered": peak_values,
            "inter_peak_intervals": inter_peak_intervals,
            "mean_peak_interval": mean_peak_interval,
            "period": period,
            "frequency": frequency,
            "amplitude": spectral.get("amplitude"),
            "r_squared": spectral.get("r_squared"),
            "residual_rms": spectral.get("residual_rms"),
            "period_search": spectral.get("frequency_range"),
            "frequency_grid": grid_size,
            "damping_ratio": measurements[-2]["value"][0] if measurements[-2]["value"] is not None else None,
            "damping_rate": measurements[-1]["value"][0] if measurements[-1]["value"] is not None else None,
            "observation_count": len(xs),
            "confidence_level": confidence_level,
        })
    else:
        warnings.append(
            f"only {len(peak_indices)} oscillation peak(s) detected; period and frequency are indeterminate"
        )
        measurements.append(make_measurement(
            "oscillation-period",
            "physics.oscillation_period",
            None,
            uncertainty_status=not_quantified("at least two resolved local maxima are required for a period"),
            unit=x_label,
            method="least_squares_sinusoid_periodogram_with_peak_events",
            evidence_ids=observation_ids,
            limitations=["insufficient oscillation cycles or threshold too high to locate peaks"],
        ))
        measurements.append(make_measurement(
            "oscillation-frequency",
            "physics.oscillation_frequency",
            None,
            uncertainty_status=not_quantified("period is indeterminate"),
            unit=f"1/{x_label}",
            method="inverse_period",
            evidence_ids=observation_ids,
            limitations=["frequency is not identifiable without a period"],
        ))
        measurements.append(make_measurement(
            "oscillation-damping-ratio",
            "physics.damping_ratio",
            None,
            uncertainty_status=not_quantified("too few peaks for logarithmic decrement"),
            unit="dimensionless",
            method="logarithmic_decrement_of_peak_envelope",
            evidence_ids=observation_ids,
            limitations=["damping ratio requires at least two resolved positive peaks"],
        ))
        measurements.append(make_measurement(
            "oscillation-damping-rate",
            "physics.damping_rate",
            None,
            uncertainty_status=not_quantified("too few peaks for logarithmic decrement"),
            unit=f"1/{x_label}",
            method="logarithmic_decrement_over_period",
            evidence_ids=observation_ids,
            limitations=["damping rate requires at least two resolved positive peaks"],
        ))
        models.append({
            "model": "harmonic_oscillation",
            "peak_times": peak_times,
            "peak_amplitudes_centered": peak_values,
            "inter_peak_intervals": inter_peak_intervals,
            "period": None,
            "frequency": None,
            "observation_count": len(xs),
            "confidence_level": confidence_level,
        })
    return build_domain_result(
        analysis_id=analysis_id,
        domain="physics",
        operation="oscillation",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters={
            **parameters,
            "smooth_window": smooth_window,
            "min_period": min_period,
            "max_period": max_period,
            "frequency_grid": grid_size,
        },
        measurements=measurements,
        models=models,
        events=events,
        warnings=notes + warnings,
        limitations=[
            "period estimation assumes a dominant single sinusoidal mode",
            "multi-mode/forced/non-sinusoidal oscillations can bias period and damping estimates",
            "peak-based events are sensitive to noise, sampling rate, and waveform shape",
            "sampling below Nyquist can alias the true frequency",
        ],
        provenance={"smooth_window": smooth_window, "estimator": "sinusoid_periodogram"},
    )



def _trajectory_msd_series(input_spec, parameters):
    """Compute MSD(lag) for a raw trajectory/track input, or return None.

    Accepts {"type": "trajectories"|"track", "points": [[x, y], ...]} (single
    track), {"type": "trajectories", "tracks": [[[x, y], ...], ...]} ensemble,
    with "t"/"times"/"timestamp_s" per-sample times, or "fps"/"dt" sampling.
    Returns (lags_s, msd_values, x_label, y_label) for the log-log fit path.
    """
    if not isinstance(input_spec, dict):
        return None
    tracks_raw = None
    if "tracks" in input_spec:
        tracks_raw = input_spec.get("tracks")
    elif "points" in input_spec:
        tracks_raw = [input_spec.get("points")]
    elif "track" in input_spec:
        tracks_raw = [input_spec.get("track")]
    if not tracks_raw:
        return None
    times_raw = input_spec.get("t") or input_spec.get("times") or input_spec.get("timestamp_s")
    dt = None
    if times_raw:
        diffs = [float(b) - float(a) for a, b in zip(times_raw, times_raw[1:]) if float(b) > float(a)]
        if diffs:
            diffs_sorted = sorted(diffs)
            dt = diffs_sorted[len(diffs_sorted) // 2]
    if dt is None:
        fps = input_spec.get("fps") or parameters.get("fps")
        if fps:
            dt = 1.0 / float(fps)
    if dt is None:
        dt_param = input_spec.get("dt") or parameters.get("dt_s") or parameters.get("dt")
        if dt_param:
            dt = float(dt_param)
    if dt is None or dt <= 0:
        return None
    tracks = []
    for raw in tracks_raw:
        pts = []
        for point in raw or []:
            if isinstance(point, dict):
                px = point.get("x_px", point.get("x"))
                py = point.get("y_px", point.get("y"))
            else:
                px, py = point[0], point[1]
            if px is None or py is None:
                continue
            pts.append((float(px), float(py)))
        if len(pts) >= 8:
            tracks.append(pts)
    if not tracks:
        return None
    min_len = min(len(track) for track in tracks)
    max_lag = max(1, min(min_len // 2, 200))
    lags = []
    msd_values = []
    for lag in range(1, max_lag + 1):
        total = 0.0
        count = 0
        for pts in tracks:
            stride = max(1, len(pts) // 2000)
            for i in range(0, len(pts) - lag, stride):
                dx = pts[i + lag][0] - pts[i][0]
                dy = pts[i + lag][1] - pts[i][1]
                total += dx * dx + dy * dy
                count += 1
        if count:
            lags.append(lag * dt)
            msd_values.append(total / count)
    if len(lags) < 4:
        return None
    unit = str(parameters.get("coordinate_unit") or input_spec.get("coordinate_unit") or "px")
    return lags, msd_values, "lag_s", f"{unit}^2"


def analyze_diffusion(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit MSD(lag) = K * lag^alpha and report D = K/dimension.

    For normal 2D Brownian motion MSD = 4 D tau (alpha = 1). The fit is a
    log-log OLS regression; alpha < 1 indicates subdiffusion, alpha > 1
    superdiffusion/ballistic transport. The caller supplies dimension (1, 2,
    or 3) and the axis labels/units of the MSD curve.
    """
    parameters = parameters or {}
    notes: list[str] = []
    traj_series = _trajectory_msd_series(input_spec, parameters)
    if traj_series is not None:
        xs, ys, x_label, y_label = traj_series
        notes.append("MSD(lag) computed from the supplied trajectory/track points over overlapping windows")
    else:
        xs, ys, x_label, y_label = resolve_xy(
            input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=["msd", "msd_px2", "msd_m2", "value", "y"], notes=notes
        )
    if len(xs) < 4:
        raise DomainError("diffusion analysis requires at least four MSD lag points")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    dimension = param_int(parameters, "dimension", 2)
    if dimension not in (1, 2, 3):
        raise DomainError("dimension must be 1, 2, or 3")
    order = sorted(range(len(xs)), key=lambda index: xs[index])
    xs = [xs[index] for index in order]
    ys = [ys[index] for index in order]
    if any(not value > 0.0 for value in xs):
        raise DomainError("diffusion lag times must be strictly positive")
    if any(not value > 0.0 for value in ys):
        raise DomainError("mean squared displacement values must be strictly positive for log-log fitting")
    if any(second <= first for first, second in zip(xs, xs[1:])):
        raise DomainError("diffusion lag times must be unique")
    log_x = [math.log(value) for value in xs]
    log_y = [math.log(value) for value in ys]
    try:
        fit = ols_linear(log_x, log_y, confidence_level=confidence_level)
    except StatisticsError as error:
        raise DomainError(str(error)) from error
    alpha = float(fit["slope"])
    alpha_width = fit["slope_half_width"]
    intercept = float(fit["intercept"])
    intercept_width = fit["intercept_half_width"]
    if not all(math.isfinite(item) for item in (alpha, intercept)):
        raise DomainError("diffusion log-log fit is not finite")
    prefactor = math.exp(intercept)
    diffusion = prefactor / (2.0 * float(dimension))
    diffusion_width = (
        diffusion * float(intercept_width)
        if intercept_width is not None else None
    )
    assumptions = [
        "mean squared displacement follows a power law in lag time",
        "particle motion is stationary and ensembles/segments are statistically comparable",
        "Theil-Sen/OLS linearity holds in log-log space with independent residuals",
    ]
    measurements = [
        make_measurement(
            "diffusion-coefficient",
            "physics.diffusion_coefficient",
            [float(diffusion)],
            uncertainty=[float(diffusion_width)] if diffusion_width is not None else None,
            uncertainty_status=(
                quantified("delta_method_from_log_log_msd_fit", confidence_level, assumptions)
                if diffusion_width is not None else
                not_quantified("too few lag points for an interval")
            ),
            unit=f"{y_label}/{x_label}",
            method="log_log_msd_power_law_fit",
            evidence_ids=[f"obs-{index}" for index in range(len(xs))],
            limitations=[
                "D assumes MSD = 2*dimension*D*t^alpha (= 4 D t in 2D) for alpha=1; the fitted alpha is reported separately",
                "finite track length and localization error bias the MSD curve",
                "batch/ensemble averaging hides heterogeneous populations",
            ],
        ),
        make_measurement(
            "anomalous-exponent",
            "physics.anomalous_diffusion_exponent",
            [alpha],
            uncertainty=[float(alpha_width)] if alpha_width is not None else None,
            uncertainty_status=(
                quantified("ordinary_least_squares_log_log_slope", confidence_level, assumptions)
                if alpha_width is not None else
                not_quantified("too few lag points for an interval")
            ),
            unit="dimensionless",
            method="ordinary_least_squares_log_msd_vs_log_lag",
            evidence_ids=[f"obs-{index}" for index in range(len(xs))],
            limitations=[
                "alpha near 1 is consistent with Brownian diffusion; values away from 1 can reflect drift, confinement, active transport, or artifacts",
                "log-log regression weights short and long lags unevenly",
            ],
        ),
        make_measurement(
            "msd-fit-r-squared",
            "physics.msd_power_law_r_squared",
            [float(fit["r_squared"])],
            uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
            unit="dimensionless",
            method="ordinary_least_squares_log_msd_vs_log_lag",
            evidence_ids=[f"obs-{index}" for index in range(len(xs))],
            limitations=["high R² does not prove Brownian diffusion; inspect residuals and lag range"],
        ),
    ]
    warnings: list[str] = list(notes)
    if alpha < 0.85:
        warnings.append(f"anomalous exponent {alpha:.3f} < 0.85: subdiffusive or confined motion")
    elif alpha > 1.15:
        warnings.append(f"anomalous exponent {alpha:.3f} > 1.15: superdiffusive/ballistic motion or drift")
    if fit["r_squared"] < 0.9:
        warnings.append(f"MSD power-law fit R² is low ({fit['r_squared']:.3f}); transport regime may be mixed")
    return build_domain_result(
        analysis_id=analysis_id,
        domain="physics",
        operation="diffusion",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters={**parameters, "dimension": dimension, "confidence_level": confidence_level},
        measurements=measurements,
        models=[{
            "model": "anomalous_diffusion_msd_power_law",
            "equation": f"{y_label} = K * {x_label}^alpha, K = {2 * dimension} * D",
            "dimension": dimension,
            "prefactor_K": prefactor,
            "diffusion_coefficient": diffusion,
            "anomalous_exponent": alpha,
            "r_squared": fit["r_squared"],
            "residual_rms_log": fit["residual_rms"],
            "observation_count": len(xs),
            "confidence_level": confidence_level,
        }],
        events=[],
        warnings=warnings,
        limitations=[
            "MSD power-law fitting is descriptive; multiple physical mechanisms can produce the same exponent",
            "single-particle or short-track MSD estimates are biased downward by finite track length",
            "lag-time points are correlated, so the reported interval underestimates full uncertainty",
        ],
        provenance={"estimator": "log_log_msd_power_law_fit", "dimension": dimension},
    )


__all__ = ["analyze_decay", "analyze_diffusion", "analyze_oscillation"]
