"""Chemistry domain: spectroscopy peak analysis and Beer-Lambert calibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import (
    DomainError,
    param_float,
    param_optional_float,
    param_int,
    build_domain_result,
    make_measurement,
    not_quantified,
    quantified,
    resolve_xy,
)
from .statistics import StatisticsError, ols_linear, ols_polynomial

X_ALIASES = ["wavelength_nm", "wavelength", "wavenumber_cm_1", "wavenumber", "x", "shift"]
Y_ALIASES = ["absorbance", "absorbance_au", "intensity", "transmittance", "signal", "y"]
CONC_ALIASES = ["concentration", "conc", "standard_concentration", "c", "x"]
ABS_ALIASES = ["absorbance", "absorbance_au", "signal", "response", "y"]


def _trapezoid_area(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    return float(sum(0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]) for i in range(len(x) - 1)))


def _local_peaks(
    x: list[float],
    y: list[float],
    *,
    min_prominence: float,
    max_peaks: int,
    min_distance: float | None = None,
) -> list[dict[str, Any]]:
    count = len(y)
    candidates: list[dict[str, Any]] = []
    for index in range(1, count - 1):
        if not (y[index] > y[index - 1] and y[index] >= y[index + 1]):
            continue
        left_min = y[index]
        left_min_index = index
        left_index = index - 1
        while left_index >= 0 and y[left_index] <= y[index]:
            if y[left_index] < left_min:
                left_min = y[left_index]
                left_min_index = left_index
            left_index -= 1
        right_min = y[index]
        right_min_index = index
        right_index = index + 1
        while right_index < count and y[right_index] <= y[index]:
            if y[right_index] < right_min:
                right_min = y[right_index]
                right_min_index = right_index
            right_index += 1
        base_level = max(left_min, right_min)
        prominence = y[index] - base_level
        if prominence >= min_prominence and prominence > 0.0:
            candidates.append({
                "index": index,
                "x": x[index],
                "y": y[index],
                "prominence": prominence,
                "base_level": base_level,
                "left_base_index": left_min_index,
                "right_base_index": right_min_index,
            })
    candidates.sort(key=lambda item: (-item["prominence"], item["index"]))
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        if len(selected) >= max_peaks:
            break
        if min_distance is not None and any(abs(candidate["x"] - item["x"]) < min_distance for item in selected):
            continue
        selected.append(candidate)
    selected.sort(key=lambda item: item["index"])
    return selected


def _local_corrected_region(
    x: list[float],
    y: list[float],
    left_index: int,
    right_index: int,
) -> tuple[list[float], list[float]]:
    if left_index == right_index or x[right_index] == x[left_index]:
        base = y[left_index]
        return list(x[left_index:right_index + 1]), [
            value - base for value in y[left_index:right_index + 1]
        ]
    slope = (y[right_index] - y[left_index]) / (x[right_index] - x[left_index])
    region_x = x[left_index:right_index + 1]
    region_y = [
        value - (y[left_index] + slope * (x_value - x[left_index]))
        for x_value, value in zip(region_x, y[left_index:right_index + 1])
    ]
    return region_x, region_y


def _fit_gaussian_peak(
    x: list[float],
    y: list[float],
    peak: dict[str, Any],
    *,
    confidence_level: float,
) -> dict[str, Any]:
    count = len(x)
    peak_index = peak["index"]
    left_base = int(peak.get("left_base_index", max(0, peak_index - 1)))
    right_base = int(peak.get("right_base_index", min(count - 1, peak_index + 1)))
    if left_base >= peak_index:
        left_base = max(0, peak_index - 1)
    if right_base <= peak_index:
        right_base = min(count - 1, peak_index + 1)
    region_x_full, region_corr_full = _local_corrected_region(x, y, left_base, right_base)
    offset = peak_index - left_base
    if offset < 0 or offset >= len(region_corr_full):
        return {"fit_ok": False, "reason": "peak lies outside local baseline region"}
    peak_height = region_corr_full[offset]
    if peak_height <= 0.0:
        return {"fit_ok": False, "reason": "peak height above local baseline is not positive"}
    threshold = max(peak_height * 0.12, 1e-9)
    start_offset = offset
    while start_offset > 0 and region_corr_full[start_offset - 1] >= threshold:
        start_offset -= 1
    end_offset = offset
    while end_offset + 1 < len(region_corr_full) and region_corr_full[end_offset + 1] >= threshold:
        end_offset += 1
    region_x = region_x_full[start_offset:end_offset + 1]
    region_y = region_corr_full[start_offset:end_offset + 1]
    start = left_base + start_offset
    end = left_base + end_offset
    if len(region_x) < 5:
        return {"fit_ok": False, "reason": "too few positive samples above threshold for Gaussian fit"}
    log_y = [math.log(max(value, 1e-12)) for value in region_y]
    try:
        fit = ols_polynomial(region_x, log_y, 2, confidence_level=confidence_level)
    except StatisticsError as error:
        return {"fit_ok": False, "reason": str(error)}
    c0, c1, c2 = fit["coefficients"]
    if c2 >= 0.0 or abs(c2) <= 1e-300:
        return {"fit_ok": False, "reason": "log-quadratic curvature is not negative"}
    center = -c1 / (2.0 * c2)
    sigma = math.sqrt(-1.0 / (2.0 * c2))
    log_amplitude = c0 - c1 * c1 / (4.0 * c2)
    if not math.isfinite(log_amplitude) or log_amplitude > 700.0 or log_amplitude < -700.0:
        return {"fit_ok": False, "reason": "fitted Gaussian amplitude is numerically out of range"}
    amplitude = math.exp(log_amplitude)
    fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma
    area = amplitude * sigma * math.sqrt(2.0 * math.pi)
    baseline_low = min(x[left_base], x[right_base])
    baseline_high = max(x[left_base], x[right_base])
    region_span = abs(x[end] - x[start])
    if (
        not all(math.isfinite(value) for value in (center, sigma, amplitude, fwhm, area))
        or center < baseline_low
        or center > baseline_high
        or fwhm <= 0.0
        or fwhm > max(1.25 * region_span, 1e-12)
        or amplitude > 10.0 * max(peak_height, 1e-12)
        or amplitude < 0.05 * max(peak_height, 1e-12)
    ):
        return {
            "fit_ok": False,
            "reason": "Gaussian fit center/width/amplitude is not supported by the local peak region",
        }
    covariance = fit["covariance"]
    critical = fit["critical_value"]
    center_width = None
    amplitude_width = None
    if covariance is not None and critical is not None:
        cov = np.asarray(covariance, dtype=np.float64)
        grad_center = np.asarray([0.0, -1.0 / (2.0 * c2), c1 / (2.0 * c2 * c2)])
        center_var = float(grad_center @ cov @ grad_center)
        if center_var >= 0.0:
            center_width = float(critical * math.sqrt(center_var))
        grad_amplitude = np.asarray([
            1.0,
            -c1 / (2.0 * c2),
            c1 * c1 / (4.0 * c2 * c2),
        ])
        amplitude_var = float(grad_amplitude @ cov @ grad_amplitude)
        if amplitude_var >= 0.0:
            amplitude_width = float(amplitude * critical * math.sqrt(max(amplitude_var, 0.0)))
    result = {
        "fit_ok": True,
        "center": center,
        "sigma": sigma,
        "amplitude": amplitude,
        "fwhm": fwhm,
        "area": area,
        "r_squared": fit["r_squared"],
        "residual_rms": fit["residual_rms"],
        "observation_count": fit["observation_count"],
        "confidence_level": confidence_level,
        "critical_value": critical,
        "center_half_width": center_width,
        "amplitude_half_width": amplitude_width,
        "region_start": start,
        "region_end": end,
        "local_baseline": [left_base, right_base],
        "local_peak_height": peak_height,
    }
    return result


def _fallback_peak(x: list[float], y: list[float], peak: dict[str, Any]) -> dict[str, Any]:
    count = len(x)
    index = peak["index"]
    left_base = int(peak.get("left_base_index", max(0, index - 1)))
    right_base = int(peak.get("right_base_index", min(count - 1, index + 1)))
    if left_base >= index:
        left_base = max(0, index - 1)
    if right_base <= index:
        right_base = min(count - 1, index + 1)
    region_x_full, corrected_full = _local_corrected_region(x, y, left_base, right_base)
    offset = index - left_base
    peak_height = corrected_full[offset] if 0 <= offset < len(corrected_full) else peak["y"]
    half = max(peak_height * 0.5, 0.0)
    left_offset = offset
    while left_offset > 0 and corrected_full[left_offset - 1] > half:
        left_offset -= 1
    right_offset = offset
    while right_offset + 1 < len(corrected_full) and corrected_full[right_offset + 1] > half:
        right_offset += 1
    if right_offset > left_offset:
        fwhm = abs(region_x_full[right_offset] - region_x_full[left_offset])
    else:
        fwhm = 0.0
    return {
        "fit_ok": False,
        "center": x[index],
        "sigma": fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0))) if fwhm > 0 else None,
        "amplitude": peak_height,
        "fwhm": fwhm if fwhm > 0 else None,
        "area": _trapezoid_area(
            region_x_full[left_offset:right_offset + 1],
            corrected_full[left_offset:right_offset + 1],
        ),
        "center_half_width": None,
        "amplitude_half_width": None,
        "region_start": left_base + left_offset,
        "region_end": left_base + right_offset,
        "local_baseline": [left_base, right_base],
        "local_peak_height": peak_height,
    }


def analyze_spectrum(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=X_ALIASES, y_aliases=Y_ALIASES, notes=notes)
    if len(xs) < 4:
        raise DomainError("spectrum analysis requires at least four data points")
    if any(second <= first for first, second in zip(xs, xs[1:])):
        # Sort by x to support unsorted input while preserving evidence by value.
        ordering = sorted(range(len(xs)), key=lambda index: xs[index])
        xs = [xs[index] for index in ordering]
        ys = [ys[index] for index in ordering]
    if len(set(xs)) != len(xs):
        raise DomainError("spectrum x values must be unique")
    baseline_correction = str(parameters.get("baseline_correction", "none")).lower()
    corrected = list(ys)
    if baseline_correction in ("endpoint_linear", "linear"):
        if xs[-1] == xs[0]:
            raise DomainError("spectrum x span is zero")
        slope = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
        corrected = [
            value - (ys[0] + slope * (x_value - xs[0]))
            for x_value, value in zip(xs, ys)
        ]
    elif baseline_correction not in ("none", "off"):
        raise DomainError("baseline_correction must be 'none' or 'endpoint_linear'")
    amplitude_span = max(corrected) - min(corrected)
    if amplitude_span <= 0.0:
        amplitude_span = max(abs(value) for value in corrected) or 1.0
    default_prominence_fraction = param_float(parameters, "min_prominence_fraction", 0.03)
    if not 0.0 <= default_prominence_fraction <= 1.0:
        raise DomainError("min_prominence_fraction must be within [0, 1]")
    min_prominence = param_float(parameters, "min_prominence", default_prominence_fraction * amplitude_span)
    if not math.isfinite(min_prominence) or min_prominence < 0.0:
        raise DomainError("min_prominence must be finite and non-negative")
    max_peaks = param_int(parameters, "max_peaks", 10)
    if max_peaks < 1:
        raise DomainError("max_peaks must be positive")
    min_distance = param_optional_float(parameters, "min_peak_distance")
    if min_distance is not None and (not math.isfinite(min_distance) or min_distance < 0.0):
        raise DomainError("min_peak_distance must be finite and non-negative")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")

    # Noise-aware prominence floor: a fixed fraction of the spectral span
    # admits pure-noise maxima on flat baselines (a 1%-of-span threshold is
    # ~3 sigma of typical detector noise). Estimate sigma robustly from
    # first differences and require prominences above ~6 sigma unless the
    # caller explicitly supplied min_prominence. Detection runs on a lightly
    # smoothed copy; fitting still uses the unsmoothed corrected spectrum.
    _diffs = [abs(b - a) for a, b in zip(corrected, corrected[1:])]
    _sorted_diffs = sorted(_diffs)
    _med_diff = _sorted_diffs[len(_sorted_diffs) // 2] if _sorted_diffs else 0.0
    _devs = sorted(abs(d - _med_diff) for d in _diffs)
    _mad = _devs[len(_devs) // 2] if _devs else 0.0
    noise_sigma = 1.4826 * _mad / math.sqrt(2.0)
    prominence_note: str | None = None
    if "min_prominence" not in parameters and noise_sigma > 0.0:
        _floor = 6.0 * noise_sigma
        if _floor > min_prominence:
            prominence_note = (
                f"peak-detection prominence floor raised to {_floor:.4g} "
                f"(~6x estimated noise sigma {noise_sigma:.4g}) to reject noise maxima"
            )
            min_prominence = _floor
    detection = list(corrected)
    if len(corrected) >= 3:
        detection = [corrected[0]] + [
            0.25 * corrected[i - 1] + 0.5 * corrected[i] + 0.25 * corrected[i + 1]
            for i in range(1, len(corrected) - 1)
        ] + [corrected[-1]]
    peaks = _local_peaks(
        xs,
        detection,
        min_prominence=min_prominence,
        max_peaks=max_peaks,
        min_distance=min_distance,
    )
    observation_ids = [f"obs-{index}" for index in range(len(xs))]
    measurements: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    warnings: list[str] = []
    if prominence_note:
        warnings.append(prominence_note)

    for peak_number, peak in enumerate(peaks, start=1):
        fitted = _fit_gaussian_peak(xs, corrected, peak, confidence_level=confidence_level)
        if not fitted.get("fit_ok"):
            fallback = _fallback_peak(xs, corrected, peak)
            fitted = {**fallback, "reason": fitted.get("reason")}
        start = int(fitted["region_start"])
        end = int(fitted["region_end"])
        peak_evidence = observation_ids[start:end + 1] or [observation_ids[peak["index"]]]
        center = float(fitted["center"])
        center_width = fitted.get("center_half_width")
        center_status = (
            quantified(
                "log_gaussian_quadratic_least_squares_delta_method",
                confidence_level,
                [
                    "log-space residuals are treated as independent and normally distributed",
                    "peak is modeled as a single isolated Gaussian without overlap deconvolution",
                    "confidence interval covers model scatter only, not instrument wavelength calibration",
                ],
            )
            if fitted.get("fit_ok") and center_width is not None else
            not_quantified(
                fitted.get("reason") or "Gaussian log-quadratic fit did not yield a standard error"
            )
        )
        measurements.append(make_measurement(
            f"peak-{peak_number}-center",
            "spectrum.peak_center",
            [center],
            uncertainty=[center_width] if center_width is not None else None,
            uncertainty_status=center_status,
            unit=x_label,
            method="log_gaussian_quadratic_least_squares",
            evidence_ids=peak_evidence,
            limitations=[
                "peak position is a model estimate in the input x units",
                "overlapping peaks and non-Gaussian line shapes can bias the center",
                "wavelength/wavenumber calibration uncertainty is not included",
            ],
        ))
        height = float(fitted["amplitude"])
        height_width = fitted.get("amplitude_half_width")
        height_status = (
            quantified(
                "log_gaussian_quadratic_least_squares_delta_method",
                confidence_level,
                [
                    "log-space residuals are treated as independent and normally distributed",
                    "amplitude interval uses delta-method propagation from log-quadratic coefficients",
                ],
            )
            if fitted.get("fit_ok") and height_width is not None else
            not_quantified(fitted.get("reason") or "peak height uncertainty requires a successful Gaussian fit")
        )
        measurements.append(make_measurement(
            f"peak-{peak_number}-height",
            "spectrum.peak_height",
            [height],
            uncertainty=[height_width] if height_width is not None else None,
            uncertainty_status=height_status,
            unit=y_label,
            method="log_gaussian_quadratic_least_squares" if fitted.get("fit_ok") else "local_maximum",
            evidence_ids=peak_evidence,
            limitations=[
                "height is relative to the selected baseline correction",
                "detector response nonlinearity and saturation are not modeled",
            ],
        ))
        fwhm_value = fitted.get("fwhm")
        if fwhm_value is None:
            measurements.append(make_measurement(
                f"peak-{peak_number}-fwhm",
                "spectrum.peak_fwhm",
                None,
                uncertainty=None,
                uncertainty_status=not_quantified("peak width is narrower than the sampling resolution"),
                unit=x_label,
                method="half_maximum_crossing",
                evidence_ids=peak_evidence,
                limitations=["width could not be resolved on the sampling grid; value is indeterminate"],
            ))
        else:
            measurements.append(make_measurement(
                f"peak-{peak_number}-fwhm",
                "spectrum.peak_fwhm",
                [float(fwhm_value)],
                uncertainty=None,
                uncertainty_status=not_quantified("FWHM uncertainty requires a full nonlinear line-shape fit"),
                unit=x_label,
                method="log_gaussian_quadratic_least_squares" if fitted.get("fit_ok") else "half_maximum_crossing",
                evidence_ids=peak_evidence,
                limitations=["width is an apparent width in the input x units; instrumental broadening is not deconvolved"],
            ))
        measurements.append(make_measurement(
            f"peak-{peak_number}-area",
            "spectrum.peak_area",
            [float(fitted["area"])],
            uncertainty=None,
            uncertainty_status=not_quantified("peak area uncertainty requires covariance propagation of amplitude and width"),
            unit=f"{x_label}*{y_label}",
            method="gaussian_area_estimate" if fitted.get("fit_ok") else "trapezoidal_integration",
            evidence_ids=peak_evidence,
            limitations=["area depends on isolated-Gaussian or local-trapezoid approximation and baseline choice"],
        ))
        models.append({
            "model": "gaussian_peak",
            "peak_id": f"peak-{peak_number}",
            "fit_ok": bool(fitted.get("fit_ok")),
            "center": center,
            "sigma": fitted.get("sigma"),
            "amplitude": height,
            "fwhm": float(fwhm_value) if fwhm_value is not None else None,
            "area": float(fitted["area"]),
            "prominence": float(peak["prominence"]),
            "r_squared": fitted.get("r_squared"),
            "residual_rms": fitted.get("residual_rms"),
            "fit_observation_count": fitted.get("observation_count"),
            "region_indices": [start, end],
            "local_baseline_indices": fitted.get("local_baseline"),
            **({"fallback_reason": fitted.get("reason")} if not fitted.get("fit_ok") else {}),
        })
        events.append({
            "id": f"peak-{peak_number}",
            "event_type": "spectral_peak",
            "position": float(peak["x"]),
            "height": float(peak["y"]),
            "x_label": x_label,
            "y_label": y_label,
            "prominence": float(peak["prominence"]),
            "event_status": "provisional",
            "confidence": None,
            "confidence_basis": None,
            "evidence_observation_ids": peak_evidence,
        })

    total_area = _trapezoid_area(xs, corrected)
    measurements.append(make_measurement(
        "spectrum-integrated-area",
        "spectrum.integrated_signal_area",
        [total_area],
        uncertainty=None,
        uncertainty_status=not_quantified("trapezoidal integral does not carry a sampling/calibration error model"),
        unit=f"{x_label}*{y_label}",
        method="trapezoidal_integration",
        evidence_ids=observation_ids,
        limitations=[
            "integral uses the trapezoid rule over the supplied sampling grid",
            "baseline correction choice changes the integral",
        ],
    ))
    measurements.append(make_measurement(
        "spectrum-peak-count",
        "spectrum.significant_peak_count",
        [float(len(peaks))],
        uncertainty=None,
        uncertainty_status=not_quantified("peak count is threshold-dependent, not a statistical estimate"),
        unit="count",
        method="local_maximum_prominence_detection",
        evidence_ids=observation_ids,
        limitations=["count depends on min_prominence/min_peak_distance and noise; not a truth claim"],
    ))
    if not peaks:
        warnings.append("no spectral peak exceeded the prominence threshold")
    if baseline_correction in ("endpoint_linear", "linear"):
        warnings.append("endpoint-linear baseline correction was applied before peak analysis")
    limitations = [
        "spectral assignments/chemical identifications are not performed; peaks are measured features only",
        "peak detection is threshold-based and assumes peaks are local maxima",
        "isolated-Gaussian fitting cannot deconvolve overlapping bands",
        "instrument response, slit function, and wavelength calibration uncertainty are not modeled",
    ]
    return build_domain_result(
        analysis_id=analysis_id,
        domain="chemistry",
        operation="spectrum",
        x=xs,
        y=corrected,
        x_label=x_label,
        y_label=y_label,
        parameters={**parameters, "baseline_correction": baseline_correction},
        measurements=measurements,
        models=models,
        events=events,
        warnings=notes + warnings,
        limitations=limitations,
        provenance={"baseline_correction": baseline_correction, "input_y": y_label},
    )


def analyze_calibration(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=CONC_ALIASES, y_aliases=ABS_ALIASES, notes=notes)
    if len(xs) < 3:
        raise DomainError("calibration requires at least three standards for a quantified slope")
    if len(set(xs)) < 2:
        raise DomainError("calibration requires at least two distinct x values")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    try:
        fit = ols_linear(xs, ys, confidence_level=confidence_level)
    except StatisticsError as error:
        raise DomainError(str(error)) from error
    evidence_ids = [f"obs-{index}" for index in range(len(xs))]
    assumptions = [
        "linear response over the calibrated range",
        "residuals are independent, zero-mean, and equal-variance",
        "reference concentration uncertainties are negligible or already encoded in residual scatter",
    ]
    quantified_slope = (
        quantified("ordinary_least_squares_beer_lambert_calibration", confidence_level, assumptions)
        if fit["slope_half_width"] is not None else
        not_quantified("fewer than three standards or degenerate design prevents interval estimation")
    )
    mappings = [
        ("slope", "calibration.slope", fit["slope"], fit["slope_half_width"], f"{y_label}/{x_label}", "calibration response slope"),
        ("intercept", "calibration.intercept", fit["intercept"], fit["intercept_half_width"], y_label, "calibration intercept"),
    ]
    measurements: list[dict[str, Any]] = []
    for name, quantity, value, half_width, unit, description in mappings:
        measurements.append(make_measurement(
            f"calibration-{name}",
            quantity,
            [float(value)],
            uncertainty=[float(half_width)] if half_width is not None else None,
            uncertainty_status=(
                quantified("ordinary_least_squares_beer_lambert_calibration", confidence_level, assumptions)
                if half_width is not None else
                not_quantified("fewer than three standards or degenerate design prevents interval estimation")
            ),
            unit=unit,
            method="ordinary_least_squares_linear_calibration",
            evidence_ids=evidence_ids,
            limitations=[
                f"{description} assumes a linear calibration model within the measured range",
                "out-of-range extrapolation is not validated",
            ],
        ))
    measurements.append(make_measurement(
        "calibration-r-squared",
        "calibration.r_squared",
        [float(fit["r_squared"])],
        uncertainty=None,
        uncertainty_status=not_quantified("R² is descriptive and has no confidence interval here"),
        unit="dimensionless",
        method="ordinary_least_squares_linear_calibration",
        evidence_ids=evidence_ids,
        limitations=["high R² does not prove linearity outside the sampled standards"],
    ))
    warnings: list[str] = []
    if fit["slope"] == 0.0:
        warnings.append("fitted calibration slope is zero; inverse concentration prediction is unavailable")
    if fit["r_squared"] < 0.98:
        warnings.append(
            f"linear calibration fit R² is low ({fit['r_squared']:.3f}); "
            "slope/intercept and any inferred concentration are unreliable — "
            "check for outliers, a nonlinear response, or mis-recorded standards"
        )
    unknown_absorbance = parameters.get("absorbance")
    if unknown_absorbance is not None and fit["slope"] != 0.0:
        try:
            observed = float(unknown_absorbance)
        except (TypeError, ValueError) as error:
            raise DomainError("absorbance parameter must be numeric") from error
        if not math.isfinite(observed):
            raise DomainError("absorbance parameter must be finite")
        concentration = (observed - fit["intercept"]) / fit["slope"]
        covariance = fit["covariance"]
        critical = fit["critical_value"]
        uncertainty = None
        status = not_quantified("calibration covariance is unavailable")
        if covariance is not None and critical is not None and fit["slope"] != 0.0:
            cov = np.asarray(covariance, dtype=np.float64)
            gradient = np.asarray([
                -1.0 / fit["slope"],
                -concentration / fit["slope"],
            ])
            variance = float(gradient @ cov @ gradient)
            if variance >= 0.0:
                uncertainty = float(critical * math.sqrt(variance))
                status = quantified(
                    "inverse_linear_calibration_delta_method",
                    confidence_level,
                    assumptions + ["test absorbance is treated as an exact scalar without measurement error"],
                )
        measurements.append(make_measurement(
            "calibration-inferred-concentration",
            "calibration.inferred_concentration",
            [float(concentration)],
            uncertainty=[uncertainty] if uncertainty is not None else None,
            uncertainty_status=status,
            unit=x_label,
            method="inverse_ordinary_least_squares_calibration",
            evidence_ids=evidence_ids,
            limitations=[
                "inverse prediction ignores uncertainty in the new absorbance reading",
                "valid only within/beside the calibrated range for linear response",
            ],
        ))
    return build_domain_result(
        analysis_id=analysis_id,
        domain="chemistry",
        operation="calibration",
        x=xs,
        y=ys,
        x_label=x_label,
        y_label=y_label,
        parameters=parameters,
        measurements=measurements,
        models=[{
            "model": "linear_calibration",
            "equation": f"{y_label} = slope * {x_label} + intercept",
            "slope": fit["slope"],
            "intercept": fit["intercept"],
            "r_squared": fit["r_squared"],
            "residual_rms": fit["residual_rms"],
            "observation_count": fit["observation_count"],
            "degrees_of_freedom": fit["degrees_of_freedom"],
            "confidence_level": confidence_level,
            "quantified": quantified_slope["status"] == "quantified",
        }],
        events=[],
        warnings=notes + warnings,
        limitations=[
            "Beer-Lambert linearity is assumed only over the calibrated range",
            "matrix effects, stray light, and instrument drift are not modeled",
            "slope units depend on the supplied concentration and absorbance units",
        ],
        provenance={"fit": "ordinary_least_squares"},
    )


__all__ = ["analyze_calibration", "analyze_spectrum"]
