"""Video Lab: turn one user-selected object into domain-specific science.

The user uploads a video, draws one box around a ball / leaf / coloured
region, and chooses a question:

* ``motion``  - mechanics: velocity, acceleration, momentum, bounces, gravity;
* ``growth``  - biology: segmented area over time, growth rate, doubling time;
* ``color``   - chemistry-adjacent colour kinetics: RGB/HSV/Lab change.

This module composes the existing region tracker, the evidence-linked Rust /
Python mechanics kernel, and the domain modules. It does not invent physical
units: without calibration, lengths stay in pixels and that is stated in every
unit and limitation.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from metron_domains import DomainError, analyze_domain
from metron_domains.statistics import StatisticsError, ols_linear
from metron_video import extract_aperture_photometry, track_particles, track_selected_region

from .vision_context import estimate_observation_context
from metron_3d import reconstruct_video_world3d
from metron_evidence import attach_common_evidence
from metron_graphs import build_video_lab_graphs, local_graph_selection
from metron_motion_models import fit_track_models, gravity_from_scale
from metron_si import build_si_estimation
from metron_kinematics import (
    clean_track_outliers,
    compute_arc_fits,
    detect_bounces,
    merge_bounce_times,
    smooth_kinematics,
)
from metron_plausibility import assess_gravity, gravity_divergence_warnings

from .pipeline import _analyze_track, _validate_calibration

VALID_LAB_MODES = ("motion", "growth", "color", "particles", "photometry")

COLORS = [
    "#38bdf8",
    "#34d399",
    "#fbbf24",
    "#fb7185",
    "#a78bfa",
    "#22d3ee",
]


def _finite(value: Any) -> Any:
    """Convert numpy/float values to JSON-safe Python numbers."""
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _series(series_id: str, label: str, unit: str, times: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    points = [
        [round(float(time_value), 6), round(float(value), 6)]
        for time_value, value in zip(times, values)
        if math.isfinite(float(value))
    ]
    return {
        "id": series_id,
        "label": label,
        "unit": unit,
        "points": points,
    }


def _measurement(
    measurement_id: str,
    label: str,
    value: Any,
    unit: str,
    *,
    uncertainty: float | None = None,
    note: str | None = None,
    status: str = "estimated",
    method: str = "video_lab",
    limitations: list[str] | None = None,
    assumptions: list[str] | None = None,
    parameter_origins: dict[str, str] | None = None,
    coordinate_frame: str = "image_pixels",
) -> dict[str, Any]:
    clean_value = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else value
    if clean_value is None and status != "indeterminate":
        status = "indeterminate"
    return {
        "id": measurement_id,
        "label": label,
        "value": clean_value,
        "unit": unit,
        "coordinate_frame": coordinate_frame,
        "uncertainty": uncertainty if uncertainty is not None and math.isfinite(uncertainty) else None,
        "note": note,
        "status": status,
        "method": method,
        "limitations": limitations or [],
        "assumptions": list(assumptions or []),
        "parameter_origins": dict(parameter_origins or {}),
    }


def _chart(chart_id: str, label: str, y_unit: str, series_ids: list[str], *, markers: list[float] | None = None) -> dict[str, Any]:
    chart: dict[str, Any] = {
        "id": chart_id,
        "label": label,
        "x_label": "time (s)",
        "y_label": y_unit,
        "series_ids": series_ids,
    }
    if markers:
        chart["markers"] = [round(float(value), 4) for value in markers if math.isfinite(float(value))]
    return chart


def _trim_points(samples: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray([sample.timestamp_s for sample in samples], dtype=np.float64)
    xs = np.asarray([sample.x_px for sample in samples], dtype=np.float64)
    ys = np.asarray([sample.y_px for sample in samples], dtype=np.float64)
    return times, xs, ys


def _mean_measurements(measurements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    "Keep numeric measurements and explicit indeterminate results; drop unlabelled empty slots."
    return [item for item in measurements if item.get("value") is not None or item.get("status") == "indeterminate"]


def _count_video_frames(path: Path) -> int:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return 0
    count = 0
    while capture.grab():
        count += 1
    capture.release()
    return count


def format_number_g(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.4g}"


def _fit_logistic_growth(
    times: np.ndarray,
    areas: np.ndarray,
    *,
    area_unit: str = "px²",
) -> dict[str, Any] | None:
    """Fit a logistic S-curve A(t)=K/(1+exp(-r(t-t_mid))) without SciPy.

    Plant timelapses commonly saturate; an exponential-only model can hide a
    clean sigmoid. This fit is reported alongside the exponential model and
    is never substituted silently for it. The optimizer is a small
    Levenberg-Marquardt implementation (analytic Jacobian, parameter bounds)
    so the base install needs no SciPy dependency.
    """
    times = np.asarray(times, dtype=np.float64)
    areas = np.asarray(areas, dtype=np.float64)
    if len(times) < 8 or len(times) != len(areas) or float(np.max(areas)) <= 0.0:
        return None
    t0 = float(times[0])
    span = max(1e-6, float(times[-1] - times[0]))
    t_rel = times - t0
    positive = areas[areas > 0]
    if positive.size < 8:
        return None
    y_max = float(np.max(areas))
    y_min = float(np.min(areas))
    if y_max <= y_min * 1.05:
        return None
    half_target = 0.5 * (y_min + y_max)
    half_candidates = np.where(areas >= half_target)[0]
    t_mid0 = float(t_rel[half_candidates[0]]) if half_candidates.size else 0.5 * span
    r0 = max(1e-4, 5.0 / span)

    def model(t: np.ndarray, capacity: float, rate: float, midpoint: float) -> np.ndarray:
        exponent = np.clip(-rate * (t - midpoint), -60.0, 60.0)
        return capacity / (1.0 + np.exp(exponent))

    lower = np.array([y_max * 0.8, 1e-5, -2.0 * span])
    upper = np.array([y_max * 8.0, 1e3, 3.0 * span])
    params = np.clip(np.array([y_max * 1.12, r0, t_mid0], dtype=np.float64), lower, upper)

    def cost(values: np.ndarray) -> float:
        residual = areas - model(t_rel, float(values[0]), float(values[1]), float(values[2]))
        return float(residual @ residual)

    current_cost = cost(params)
    damping = 1e-3
    for _ in range(300):
        capacity_now, rate_now, midpoint_now = (float(v) for v in params)
        exponent = np.clip(-rate_now * (t_rel - midpoint_now), -60.0, 60.0)
        s = 1.0 / (1.0 + np.exp(exponent))
        predicted_now = capacity_now * s
        residual_now = areas - predicted_now
        ds = s * (1.0 - s)
        jacobian = np.column_stack([
            s,
            capacity_now * ds * (t_rel - midpoint_now),
            -capacity_now * ds * rate_now,
        ])
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residual_now
        scale = np.maximum(np.diag(normal), 1e-300)
        improved = False
        for _attempt in range(50):
            try:
                step = np.linalg.solve(normal + damping * np.diag(scale), gradient)
            except np.linalg.LinAlgError:
                return None
            candidate = np.clip(params + step, lower, upper)
            candidate_cost = cost(candidate)
            if math.isfinite(candidate_cost) and candidate_cost < current_cost:
                improvement = current_cost - candidate_cost
                params = candidate
                current_cost = candidate_cost
                damping = max(damping * 0.3, 1e-12)
                improved = True
                if improvement <= 1e-12 * max(1.0, current_cost):
                    damping = -1.0  # converged sentinel
                break
            damping *= 10.0
            if damping > 1e12:
                break
        if damping == -1.0 or not improved:
            break
    if not np.isfinite(params).all() or not math.isfinite(current_cost):
        return None
    capacity, rate, midpoint_rel = [float(value) for value in params]
    predicted = model(t_rel, capacity, rate, midpoint_rel)
    residual = areas - predicted
    sst = float(np.sum((areas - float(np.mean(areas))) ** 2))
    r_squared = 1.0 - float(np.sum(residual ** 2)) / sst if sst > 1e-12 else 0.0
    if not math.isfinite(r_squared):
        return None
    dense_t = np.linspace(0.0, span, 60)
    dense_pred = model(dense_t, capacity, rate, midpoint_rel)
    dense_rate = rate * dense_pred * (1.0 - dense_pred / capacity)
    return {
        "model": "logistic_growth",
        "equation": f"A(t) = K / (1 + exp(-r (t - t_mid))), K={capacity:.6g} {area_unit}, r={rate:.6g} 1/s",
        "carrying_capacity": round(capacity, 6),
        "carrying_capacity_unit": area_unit,
        "growth_rate_r": round(rate, 8),
        "inflection_time_s": round(t0 + midpoint_rel, 6),
        "max_growth_rate": round(rate * capacity / 4.0, 6),
        "max_growth_rate_unit": f"{area_unit}/s",
        "r_squared": round(r_squared, 6),
        "residual_rms": round(float(np.sqrt(np.mean(residual ** 2))), 6),
        "observation_count": int(len(times)),
        "fit_points": [
            [round(float(t0 + t), 6), round(float(value), 6)]
            for t, value in zip(dense_t.tolist(), dense_pred.tolist())
        ],
        "rate_fit_points": [
            [round(float(t0 + t), 6), round(float(value), 6)]
            for t, value in zip(dense_t.tolist(), dense_rate.tolist())
        ],
        "provenance": {"fit": "levenberg_marquardt_unweighted_least_squares_logistic_numpy"},
    }


def _oscillator_measurements(parametric: dict[str, Any], *, length_unit: str) -> list[dict[str, Any]]:
    """Period / frequency / damping / amplitude measurements from a fit payload.

    Every value carries its Gauss–Newton standard error and the model
    provenance; nothing here is derived from raw numerical derivatives.
    """
    fit = parametric.get("fit") or {}
    axis = parametric.get("axis") or "?"
    cycles = fit.get("cycles_observed")
    r2 = fit.get("r_squared")
    base_note = (
        f"damped-sinusoid global fit on the {axis} axis"
        + (f"; {cycles:.1f} cycles observed" if isinstance(cycles, (int, float)) else "")
        + (f"; R² = {r2:.3f}" if isinstance(r2, (int, float)) else "")
    )
    common_limits = [
        "model-selected family; inspect the phase portrait and residuals before concluding",
        "standard errors cover fit residual noise, not model misspecification",
    ]
    out: list[dict[str, Any]] = []
    period = fit.get("period_s")
    if isinstance(period, (int, float)) and math.isfinite(period) and period > 0:
        out.append(_measurement(
            "oscillation-period", "Oscillation period", float(period), "s",
            uncertainty=float(fit["period_s_se"]) if isinstance(fit.get("period_s_se"), (int, float)) else None,
            note=base_note,
            method="damped_sinusoid_global_fit_with_gauss_newton_uncertainty",
            limitations=common_limits,
            parameter_origins={"model_parameters": "inferred_under_model"},
        ))
        se = fit.get("period_s_se")
        if isinstance(se, (int, float)) and math.isfinite(se) and se > 0:
            out.append(_measurement(
                "oscillation-frequency", "Oscillation frequency", 1.0 / float(period), "Hz",
                uncertainty=(1.0 / float(period ** 2)) * float(se),
                note=base_note + "; f = 1/T with σ_f = σ_T/T²",
                method="inverse_of_fitted_period",
                limitations=common_limits,
                parameter_origins={"model_parameters": "inferred_under_model"},
            ))
    t0 = fit.get("period_small_angle_s")
    if isinstance(t0, (int, float)) and math.isfinite(t0) and t0 > 0:
        theta_deg = parametric.get("pivot", {}).get("theta0_deg")
        out.append(_measurement(
            "oscillation-period-small-angle", "Period (small-angle reduced)", float(t0), "s",
            note=(
                base_note
                + f"; T₀ = T/(1 + θ₀²/16 + 11θ₀⁴/3072) with θ₀ ≈ {theta_deg}°"
                if isinstance(theta_deg, (int, float)) else base_note
            ),
            method="elliptic_series_amplitude_reduction",
            limitations=[
                "reduction valid for θ₀ < ~34°; the implemented series truncates at θ₀⁴",
                "pivot/radius come from an automatic circle fit to the trajectory arc",
            ],
            assumptions=["trajectory is an arc of a circle about a fixed pivot"],
            parameter_origins={"model_parameters": "inferred_under_model"},
        ))
    beta = fit.get("envelope_decay_per_s")
    if isinstance(beta, (int, float)) and math.isfinite(beta):
        log_dec = fit.get("log_decrement")
        cross = ""
        if isinstance(log_dec, dict) and isinstance(log_dec.get("beta"), (int, float)):
            cross = f"; logarithmic-decrement cross-check β = {float(log_dec['beta']):.4g} 1/s"
        out.append(_measurement(
            "oscillation-damping-rate", "Oscillation damping rate", float(beta), "1/s",
            uncertainty=float(fit["envelope_decay_se"]) if isinstance(fit.get("envelope_decay_se"), (int, float)) else None,
            note=base_note + "; envelope A(t) = A₀·e^(−βt)" + cross,
            method="exponential_envelope_of_damped_sinusoid_fit",
            limitations=common_limits + [
                "damping is reported as an envelope decay rate, not a friction coefficient",
            ],
            parameter_origins={"model_parameters": "inferred_under_model"},
        ))
    # Dimensionless damping descriptors — the numbers an engineer or
    # physicist actually compares across experiments (ζ, Q, energy/cycle).
    omega = fit.get("omega_rad_s")
    beta_valid = isinstance(beta, (int, float)) and math.isfinite(beta) and beta >= 0.0
    if (
        isinstance(omega, (int, float)) and math.isfinite(omega) and omega > 0.0
        and beta_valid
    ):
        sigma_omega = fit.get("omega_se")
        sigma_beta = fit.get("envelope_decay_se")
        relative = None
        if (
            isinstance(sigma_omega, (int, float)) and sigma_omega > 0.0
            and isinstance(sigma_beta, (int, float)) and sigma_beta > 0.0 and beta > 0.0
        ):
            relative = math.sqrt((sigma_beta / beta) ** 2 + (sigma_omega / omega) ** 2)
        zeta = beta / omega
        out.append(_measurement(
            "damping-ratio", "Damping ratio ζ", float(zeta), "ratio",
            uncertainty=float(zeta * relative) if relative is not None else None,
            note=base_note + "; ζ = β/ω (envelope decay over angular frequency)",
            method="envelope_decay_over_angular_frequency",
            limitations=common_limits + [
                "ζ is defined for the linear damped-oscillator model; ζ < 1 means underdamped",
            ],
            parameter_origins={"model_parameters": "inferred_under_model"},
        ))
        quality = fit.get("quality_factor")
        if quality is None and beta > 0.0:
            quality = omega / (2.0 * beta)
        if isinstance(quality, (int, float)) and math.isfinite(quality):
            out.append(_measurement(
                "quality-factor", "Quality factor Q", float(quality), "ratio",
                uncertainty=float(quality * relative) if relative is not None else None,
                note=base_note + "; Q = ω/(2β) — stored energy lost per radian ≈ 1/Q",
                method="angular_frequency_over_twice_envelope_decay",
                limitations=common_limits,
                parameter_origins={"model_parameters": "inferred_under_model"},
            ))
    if beta_valid and isinstance(period, (int, float)) and math.isfinite(period) and period > 0.0:
        sigma_beta = fit.get("envelope_decay_se")
        sigma_period = fit.get("period_s_se")
        energy = math.exp(-2.0 * beta * period)
        variance_terms = []
        if isinstance(sigma_beta, (int, float)) and sigma_beta > 0.0:
            variance_terms.append((2.0 * period * sigma_beta) ** 2)
        if isinstance(sigma_period, (int, float)) and sigma_period > 0.0:
            variance_terms.append((2.0 * beta * sigma_period) ** 2)
        energy_sigma = energy * math.sqrt(sum(variance_terms)) if variance_terms else None
        out.append(_measurement(
            "energy-per-cycle", "Energy retained per cycle", float(energy), "ratio",
            uncertainty=float(energy_sigma) if energy_sigma is not None else None,
            note=(
                base_note
                + f"; E(n+1)/E(n) = e^(−2βT) → {(1.0 - energy) * 100.0:.1f}% of energy lost per cycle"
            ),
            method="exponential_energy_decay_from_envelope_and_period",
            limitations=common_limits + [
                "assumes energy ∝ amplitude² for the fitted linear oscillator",
            ],
            parameter_origins={"model_parameters": "inferred_under_model"},
        ))
    amplitude = fit.get("amplitude0")
    if isinstance(amplitude, (int, float)) and math.isfinite(amplitude):
        out.append(_measurement(
            "oscillation-amplitude", "Oscillation amplitude (t = t̄)", float(amplitude), length_unit,
            uncertainty=float(fit["amplitude0_se"]) if isinstance(fit.get("amplitude0_se"), (int, float)) else None,
            note=base_note + "; √(a² + b²) of the fitted sinusoid at the fit reference time",
            method="damped_sinusoid_amplitude",
            limitations=common_limits,
            parameter_origins={"model_parameters": "inferred_under_model"},
        ))
    return out


def _attach_si_and_models(
    result: dict[str, Any],
    context: dict[str, Any] | None,
    *,
    size_reference_scale: dict[str, Any] | None = None,
) -> None:
    """Late-bind metric SI estimates and metric gravity once context exists.

    Order of authority: user calibration (already applied upstream — units are
    metric, so nothing to do here) > user size reference (the analysis box
    tightly wraps a standard object the user picked — works without any
    vision model) > standard-object size prior from target selection.  The
    chosen scale adds an ``si_estimation`` block, stamps measurements, and can
    supply ``g = 4π²L/T₀²`` when a pivot fit exists.
    """
    if not isinstance(result, dict):
        return
    measurements = result.get("measurements")
    measurements = measurements if isinstance(measurements, list) else []
    # "Metric" means the LENGTH scale is already SI (m…, J, kg·m/s…).  Seconds
    # and hertz are metric too but appear in uncalibrated results as well, so
    # they must not count as evidence of a calibrated length scale.
    _NON_M_PREFIX_METRIC = {"J", "kg·m/s", "kg·m²/s²"}
    already_metric = any(
        isinstance(item, dict)
        and (
            str(item.get("unit") or "").startswith("m")
            or str(item.get("unit") or "") in _NON_M_PREFIX_METRIC
        )
        for item in measurements
    )
    if already_metric:
        return
    scale: dict[str, Any] | None = None
    if isinstance(size_reference_scale, dict) and size_reference_scale.get("m_per_px"):
        scale = dict(size_reference_scale)
        # Provenance differs from the VLM path: the USER asserted the box
        # content, so record that even though the catalogue size is the same.
        scale["source"] = "user_size_reference"
    else:
        target = (context or {}).get("target_selection") if isinstance(context, dict) else None
        prior = target.get("size_prior") if isinstance(target, dict) else None
        if isinstance(prior, dict) and prior.get("m_per_px"):
            scale = {
                "m_per_px": float(prior["m_per_px"]),
                "sigma_m_per_px": float(prior.get("sigma_m_per_px") or 0.0),
                "source": "standard_object_size_prior",
                "basis": prior.get("basis"),
                "object_key": prior.get("object_key"),
                "reference_size_m": prior.get("reference_size_m"),
                "reference_sigma_m": prior.get("reference_sigma_m"),
            }
    if scale is None:
        return
    block = build_si_estimation(scale, measurements=measurements)
    if block is None:
        return
    result["si_estimation"] = block
    motion_model = result.get("motion_model")
    parametric = motion_model.get("parametric") if isinstance(motion_model, dict) else None
    if isinstance(parametric, dict) and parametric.get("family") == "damped_oscillator":
        gravity = gravity_from_scale(parametric, scale["m_per_px"], scale["sigma_m_per_px"])
        if gravity is not None and "gravity_from_period" not in parametric:
            parametric["gravity_from_period"] = gravity
            if gravity.get("period_reduced_to_small_angle") is False:
                parametric.setdefault("warnings", []).append(
                    "g used the uncorrected period (small-angle reduction unavailable)"
                )
            result.setdefault("measurements", []).append(_measurement(
                "gravity-from-period", "Gravity (from oscillation period)", float(gravity["value"]), "m/s²",
                uncertainty=float(gravity["sigma"]),
                note=(
                    f"g = 4π²L/T₀² with L = {gravity['length_m']:.4g} ± "
                    f"{gravity['length_sigma_m']:.3g} m from the size prior, T₀ = {gravity['period_used_s']:.4g} s"
                ),
                method="pivot_radius_times_size_prior_scale_over_fitted_period",
                status="estimated",
                limitations=[
                    "estimate_not_measurement unless the size prior came from a calibrated reference",
                    "size-prior scale assumes the reference object sits at the same depth as the oscillation plane",
                    "pivot radius approximates the oscillation length to the centre of mass",
                ],
                assumptions=["trajectory arc → circle fit identifies the pivot", "small-angle regime"],
                parameter_origins={"length_scale": "assumed"},
            ))


def _unit_context(calibration: dict[str, float] | None) -> tuple[float, str, str, str, str, str]:
    if calibration is None:
        return 1.0, "px", "px/s", "px/s²", "px²", "px²/s"
    meters_per_pixel = float(calibration["reference_m"]) / float(calibration["reference_px"])
    return meters_per_pixel, "m", "m/s", "m/s²", "m²", "m²/s"


def _ensure_video_lab_evidence(result: dict[str, Any]) -> dict[str, Any]:
    """Attach explicit observation references derived from the track/lightcurve.

    Video Lab measurements and events are computed from the tracked sample
    series. This builder-level step records those references explicitly so the
    common-evidence projection never manufactures fallback links.
    """
    path_points = result.get("path") or []
    boxes = result.get("boxes") or []
    tracks = result.get("tracks") or []
    observation_ids = [f"obs-{index}" for index in range(max(len(path_points), len(boxes)))]
    if not observation_ids and isinstance(tracks, list):
        observation_ids = [
            f"track-{track_index}-point-{point_index}"
            for track_index, track in enumerate(tracks)
            if isinstance(track, dict)
            for point_index in range(len(track.get("points") or []))
        ]
    for measurement in result.get("measurements", []):
        if isinstance(measurement, dict) and not measurement.get("evidence_ids"):
            measurement["evidence_ids"] = list(observation_ids)
    for event in result.get("events", []):
        if isinstance(event, dict) and not event.get("evidence_ids"):
            event["evidence_ids"] = list(observation_ids)
    return result


def _attach_graphs(result: dict[str, Any], context: dict[str, Any] | None) -> None:
    """Attach deterministic graphs selected by the AI profile or local heuristics."""
    context_data = context if isinstance(context, dict) else {}
    local_selection = local_graph_selection({
        **context_data,
        "suggested_mode": context_data.get("suggested_mode") or result.get("mode"),
    })
    graph_profile = context_data.get("graph_profile") or local_selection["graph_profile"]
    suggested_graphs = context_data.get("suggested_graphs") or local_selection["suggested_graphs"]
    graph_selection = {
        "graph_profile": graph_profile,
        "suggested_graphs": list(suggested_graphs),
        "graph_selection_source": context_data.get("graph_selection_source") or local_selection["graph_selection_source"],
        "graph_rationale": context_data.get("graph_rationale") or local_selection["graph_rationale"],
    }
    result["graph_selection"] = graph_selection
    try:
        result["graphs"] = build_video_lab_graphs(result, {**context_data, **graph_selection})
    except Exception as error:  # noqa: BLE001 - graph failure must not fail measurements
        result["graphs"] = []
        result.setdefault("warnings", []).append(f"graph generation skipped: {error}")


def _attach_world3d(result: dict[str, Any], path: Path, progress: Any | None = None) -> None:
    """Run optional 3D world reconstruction without affecting 2D measurements."""
    mode = str(result.get("mode") or "motion")
    all_modes = os.environ.get("METRON_3D_ALL_MODES", "").strip().lower() in {"1", "true", "yes", "on"}
    if mode != "motion" and not all_modes:
        return
    try:
        result["world3d"] = reconstruct_video_world3d(path, result=result, progress=progress)
    except Exception as error:  # noqa: BLE001 - 3D is optional and advisory
        result["world3d"] = {
            "schema_version": 1,
            "provider": "opencv_sfm",
            "status": "failed",
            "warnings": [f"3D reconstruction skipped: {error}"],
            "limitations": ["3D reconstruction failed; 2D measurements are unaffected"],
            "point_cloud": {"count": 0, "points": [], "colors": [], "sampled_from": 0},
            "camera": {"poses": [], "trajectory": []},
            "object_trajectory": [],
            "accuracy": {"scale_calibrated": False},
        }


def _attach_context(
    result: dict[str, Any],
    path: Path,
    *,
    bbox: tuple[int, int, int, int] | None,
    start_time_s: float,
    progress: Any | None = None,
    context: dict[str, Any] | None = None,
    size_reference_scale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach non-authoritative observation context, graphs and optional 3D.

    ``context`` may be a precomputed (cached) observation context — reusing
    it skips the second vision/heuristics pass inside the job, which is the
    slowest part of an analysis when a vision model is involved.
    """
    if context is None:
        if progress is not None:
            try:
                progress({"stage": "estimating_context", "mode": result.get("mode", "video")})
            except Exception:
                pass
        try:
            context = estimate_observation_context(
                path,
                bbox=bbox,
                start_time_s=start_time_s,
            )
        except Exception as error:  # noqa: BLE001 - context is advisory and must not fail measurements
            result.setdefault("warnings", []).append(f"observation context estimate skipped: {error}")
            result["context"] = None
            result["estimates"] = []
            _attach_si_and_models(result, None, size_reference_scale=size_reference_scale)
            _attach_graphs(result, None)
            _attach_world3d(result, path, progress)
            return attach_common_evidence(_ensure_video_lab_evidence(result))
    result["context"] = context
    result["estimates"] = list(context.get("estimates", []))
    if context.get("warnings"):
        result.setdefault("warnings", []).extend(
            f"context: {warning}" for warning in context["warnings"]
        )
    _attach_si_and_models(result, context, size_reference_scale=size_reference_scale)
    _attach_graphs(result, context)
    _attach_world3d(result, path, progress)
    return attach_common_evidence(_ensure_video_lab_evidence(result))


def _analyze_particles_lab(
    path: Path,
    *,
    roi: tuple[int, int, int, int] | None,
    analysis_id: str,
    video_id: str | None,
    calibration: dict[str, float] | None,
    parameters: dict[str, Any] | None,
    progress: Any | None = None,
) -> dict[str, Any]:
    params = dict(parameters or {})
    def notify(stage: str, **extra: Any) -> None:
        if progress is not None:
            try:
                progress({"stage": stage, "mode": "particles", **extra})
            except Exception:
                pass
    notify("detecting", detail="detecting blobs across frames")
    length_scale, length_unit, speed_unit, _, area_unit, diffusion_unit = _unit_context(calibration)
    try:
        max_distance = (
            None if params.get("max_distance_px") is None
            else float(params["max_distance_px"])
        )
        multi = track_particles(
            path,
            roi=roi,
            polarity=str(params.get("polarity", "auto")),
            min_area=int(params.get("min_area", 4)),
            max_area=int(params.get("max_area", 0)),
            threshold_sigma=float(params.get("threshold_sigma", 3.0)),
            blur_sigma=float(params.get("blur_sigma", 1.2)),
            background_sigma=float(params.get("background_sigma", 18.0)),
            max_blobs=int(params.get("max_blobs", 80)),
            max_distance_px=max_distance,
            max_missing=int(params.get("max_missing", 4)),
            min_points=int(params.get("min_points", 4)),
        )
    except ValueError as error:
        raise ValueError(f"invalid particle tracking parameter: {error}") from error

    notify("inferring", tracks=len(multi.tracks))
    tracks_payload: list[dict[str, Any]] = []
    track_speeds: list[float] = []
    track_drifts: list[float] = []
    track_durations: list[float] = []
    point_tracks: list[list[Any]] = []
    unique_frames: set[int] = set()
    max_frame_index = 0
    min_time = math.inf
    max_time = -math.inf
    for index, track in enumerate(multi.tracks):
        points = list(track.points)
        if len(points) < 2:
            continue
        times = np.asarray([point.timestamp_s for point in points], dtype=np.float64)
        xs = np.asarray([point.x_px for point in points], dtype=np.float64)
        ys = np.asarray([point.y_px for point in points], dtype=np.float64)
        deltas = np.diff(times)
        steps = np.hypot(np.diff(xs), np.diff(ys)) * length_scale
        valid = deltas > 0.0
        if valid.any():
            mean_speed = float(np.mean(steps[valid] / deltas[valid]))
        else:
            mean_speed = 0.0
        duration = float(times[-1] - times[0])
        net_distance = float(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) * length_scale)
        drift_speed = net_distance / duration if duration > 0.0 else 0.0
        track_speeds.append(mean_speed)
        track_drifts.append(drift_speed)
        track_durations.append(duration)
        for point in points:
            unique_frames.add(int(point.frame_index))
            max_frame_index = max(max_frame_index, int(point.frame_index))
        min_time = min(min_time, float(times[0]))
        max_time = max(max_time, float(times[-1]))
        xy_points = [
            [round(float(point.timestamp_s), 6), round(float(point.x_px), 4), round(float(point.y_px), 4)]
            for point in points
        ]
        point_tracks.append(xy_points)
        tracks_payload.append({
            "id": f"track-{index + 1}",
            "points": xy_points,
            "mean_speed": round(mean_speed, 6),
            "drift_speed": round(drift_speed, 6),
            "duration_s": round(duration, 6),
        })

    frame_count = max(max_frame_index + 1, 1)
    duration = max(0.0, max_time - min_time) if math.isfinite(min_time) else 0.0
    warnings = list(multi.warnings)
    limitations: list[str] = [
        "particle detection uses grayscale difference-of-Gaussians thresholding; dim, overlapping, or out-of-focus objects may be missed or merged",
        "identity linking uses a Kalman + Hungarian heuristic; trajectories can swap when particles cross with similar appearance",
        "MSD diffusion estimates assume stationary motion over the observed window; finite track length biases D and alpha",
        "intensity-based detection is not a calibrated concentration, viability, or species measurement",
    ]
    series: list[dict[str, Any]] = []
    charts: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    domain_results: dict[str, Any] = {}

    # Mean squared displacement across all tracks and lags.
    max_len = max((len(track.get("points", [])) for track in tracks_payload), default=0)
    max_lag = min(30, max(1, max_len // 3))
    lag_times: list[float] = []
    msd_values: list[float] = []
    for lag in range(1, max_lag + 1):
        dt_pairs: list[float] = []
        msd_pairs: list[float] = []
        for track in multi.tracks:
            points = list(track.points)
            for first in range(0, len(points) - lag):
                second = first + lag
                dt = points[second].timestamp_s - points[first].timestamp_s
                if dt <= 0.0:
                    continue
                dx = (points[second].x_px - points[first].x_px) * length_scale
                dy = (points[second].y_px - points[first].y_px) * length_scale
                dt_pairs.append(float(dt))
                msd_pairs.append(float(dx * dx + dy * dy))
        if len(msd_pairs) >= 2:
            lag_times.append(float(np.mean(dt_pairs)))
            msd_values.append(float(np.mean(msd_pairs)))
    msd_unit = "m²" if length_unit == "m" else "px²"
    lag_array = np.asarray(lag_times, dtype=np.float64)
    msd_array = np.asarray(msd_values, dtype=np.float64)
    fit_values: np.ndarray | None = None
    if len(lag_times) >= 2:
        series.append(_series("msd", "Measured MSD", msd_unit, lag_array, msd_array))
    if len(lag_times) >= 4:
        try:
            diffusion_result = analyze_domain(
                "physics", "diffusion",
                input_spec={"type": "series", "x": lag_times, "y": msd_values},
                parameters={
                    "x_label": "s",
                    "y_label": msd_unit,
                    "dimension": 2,
                    "confidence_level": 0.95,
                },
                analysis_id=f"{analysis_id}-diffusion",
            )
            domain_results["physics_diffusion"] = diffusion_result
            measured = {item["id"]: item for item in diffusion_result.get("measurements", [])}
            coefficient = measured.get("diffusion-coefficient", {})
            exponent = measured.get("anomalous-exponent", {})
            r_squared = measured.get("msd-fit-r-squared", {})
            if coefficient.get("value") is not None:
                unc = coefficient.get("uncertainty")
                measurements.append(_measurement(
                    "diffusion-coefficient", "Diffusion coefficient", float(coefficient["value"][0]),
                    str(coefficient.get("unit") or diffusion_unit),
                    uncertainty=float(unc[0]) if unc else None,
                    note="MSD = 4·D·τ^α (2D)",
                    method="log_log_msd_power_law_fit",
                    limitations=[
                        "D assumes normal diffusive scaling at alpha=1; alpha is reported separately",
                        "finite track length and localization error bias MSD",
                    ],
                ))
            if exponent.get("value") is not None:
                unc = exponent.get("uncertainty")
                measurements.append(_measurement(
                    "anomalous-exponent", "Anomalous exponent", float(exponent["value"][0]), "dimensionless",
                    uncertainty=float(unc[0]) if unc else None,
                    note="1 = Brownian; <1 subdiffusive; >1 superdiffusive",
                    method="ordinary_least_squares_log_msd_vs_log_lag",
                    limitations=["mixed or drifting populations can average to a misleading exponent"],
                ))
            if r_squared.get("value") is not None:
                measurements.append(_measurement(
                    "msd-fit-r2", "MSD fit R²", float(r_squared["value"][0]), "dimensionless",
                    method="ordinary_least_squares_log_msd_vs_log_lag",
                    limitations=["descriptive goodness of fit in log-log space"],
                ))
            model = (diffusion_result.get("models") or [{}])[0]
            prefactor = model.get("prefactor_K")
            alpha = model.get("anomalous_exponent")
            if prefactor is not None and alpha is not None and len(lag_times) >= 2:
                fit_values = np.asarray(prefactor, dtype=np.float64) * (lag_array ** float(alpha))
                series.append(_series("msd_fit", "Power-law fit", msd_unit, lag_array, fit_values))
            warnings.extend(str(item) for item in diffusion_result.get("warnings", []))
        except DomainError as error:
            warnings.append(f"MSD power-law fit skipped: {error}")

    mean_speeds = float(np.mean(track_speeds)) if track_speeds else None
    median_speeds = float(np.median(track_speeds)) if track_speeds else None
    mean_drift = float(np.mean(track_drifts)) if track_drifts else None
    mean_duration = float(np.mean(track_durations)) if track_durations else None
    measurements[:0] = [
        _measurement(
            "particle-count", "Particles tracked", int(len(tracks_payload)), "tracks",
            note="minimum track length enforced",
            method="dog_blob_detection_kalman_hungarian_linking",
            limitations=["count depends on threshold, min_area, and minimum track length"],
        ),
        _measurement(
            "mean-speed", "Mean speed", mean_speeds, speed_unit,
            note=f"median {median_speeds:.3g} {speed_unit}" if median_speeds is not None else None,
            method="track_step_displacement_over_time",
            limitations=["measures projected 2D motion only"],
        ),
        _measurement(
            "mean-drift-speed", "Mean drift speed", mean_drift, speed_unit,
            note="net displacement / track duration",
            method="net_track_displacement_over_time",
            limitations=["directed flow and confined diffusion are not separated"],
        ),
        _measurement(
            "mean-track-duration", "Mean track duration", mean_duration, "s",
            method="mean_track_time_span",
            limitations=["short tracks truncate long-time MSD"],
        ),
    ]
    if len(track_speeds) >= 1:
        bin_count = min(8, max(1, len(track_speeds)))
        counts, edges = np.histogram(np.asarray(track_speeds, dtype=np.float64), bins=bin_count)
        centers = 0.5 * (edges[:-1] + edges[1:])
        series.append(_series("speed_histogram", "Track speed distribution", "tracks", centers, counts.astype(float)))
        charts.append({
            "id": "speed-distribution",
            "label": "Speed distribution",
            "x_label": speed_unit,
            "y_label": "tracks",
            "series_ids": ["speed_histogram"],
        })
    if len(lag_times) >= 2:
        charts.insert(0, {
            "id": "msd",
            "label": "MSD",
            "x_label": "lag time (s)",
            "y_label": msd_unit,
            "series_ids": ["msd", "msd_fit"] if fit_values is not None else ["msd"],
        })

    unique_time_basis = multi.tracks[0].time_basis if multi.tracks else "unknown"
    result = {
        "schema_version": 1,
        "result_kind": "video_lab",
        "analysis_id": analysis_id,
        "video_id": video_id,
        "mode": "particles",
        "source": {
            "filename": path.name,
            "width": multi.width,
            "height": multi.height,
            "fps": multi.fps,
            "frame_count": frame_count,
            "duration_s": duration,
        },
        "selection": {
            "bbox": [int(v) for v in roi] if roi is not None else [0, 0, multi.width, multi.height],
            "roi_selected": roi is not None,
        },
            "tracking": {
            "provider": multi.provider,
            "status": "ok" if len(unique_frames) >= 0.7 * frame_count else "degraded",
            "time_basis": unique_time_basis,
            "frame_count": frame_count,
            "tracked_frame_count": len(unique_frames),
            "sampled_frame_count": frame_count,
            "frame_stride": 1,
            "coverage": len(unique_frames) / frame_count if frame_count else 0.0,
            "warnings": warnings,
            "sources": [multi.provider],
        },
        "series": series,
        "charts": charts,
        "measurements": _mean_measurements(measurements),
        "events": [],
        "path": point_tracks[0] if len(point_tracks) == 1 else [],
        "boxes": [],
        "tracks": tracks_payload,
        "domain_results": domain_results,
        "warnings": warnings,
        "limitations": limitations,
        "provenance": {
            "module": "metron_pipeline.video_lab",
            "tracker": "metron_video.particle_tracker",
            "detection_backend": "opencv_difference_of_gaussians_components",
            "linking_backend": "metron_video.multi.kalman_hungarian",
            "parameters": params,
            "calibration": calibration,
            "length_unit": length_unit,
            "note": "inspired by scikit-image blob detection and trackpy MSD workflows; implemented with numpy/opencv for CPU portability",
        },
    }
    notify("complete", tracks=len(tracks_payload))
    return _finite(result)


def _analyze_photometry_lab(
    path: Path,
    *,
    bbox: tuple[int, int, int, int],
    analysis_id: str,
    video_id: str | None,
    calibration: dict[str, float] | None,
    parameters: dict[str, Any] | None,
    start_time_s: float = 0.0,
    progress: Any | None = None,
) -> dict[str, Any]:
    params = dict(parameters or {})
    ring_raw = params.get("ring_margin")
    ring_margin = None if ring_raw is None else int(ring_raw)
    if progress is not None:
        try:
            progress({"stage": "measuring_lightcurve", "mode": "photometry"})
        except Exception:
            pass
    photometry = extract_aperture_photometry(
        path, tuple(int(v) for v in bbox), ring_margin=ring_margin, start_time_s=start_time_s
    )
    samples = list(photometry.samples)
    times = np.asarray([sample.timestamp_s for sample in samples], dtype=np.float64)
    flux = np.asarray([sample.flux for sample in samples], dtype=np.float64)
    raw = np.asarray([sample.raw_mean for sample in samples], dtype=np.float64)
    background = np.asarray([sample.background_mean for sample in samples], dtype=np.float64)
    duration = float(times[-1] - times[0])
    warnings = list(photometry.warnings)
    limitations = [
        "video luminance is not calibrated magnitude or radiometric flux; camera gain, gamma, exposure and white balance affect the signal",
        "background subtraction assumes the surrounding annulus represents the local sky/background",
        "periodic analysis fits one sinusoid; non-sinusoidal transients, eclipses, or multiple modes need model comparison",
    ]
    mean_flux = float(np.mean(flux)) if flux.size else None
    std_flux = float(np.std(flux)) if flux.size else None
    relative_variability = (
        100.0 * std_flux / abs(mean_flux)
        if mean_flux is not None and std_flux is not None and abs(mean_flux) > 1e-9
        else None
    )
    series = [
        _series("flux", "Background-subtracted flux", "brightness (0–255)", times, flux),
        _series("raw_mean", "Raw aperture mean", "brightness (0–255)", times, raw),
        _series("background", "Background mean", "brightness (0–255)", times, background),
    ]
    charts: list[dict[str, Any]] = [{
        "id": "lightcurve",
        "label": "Light curve",
        "x_label": "time (s)",
        "y_label": "flux",
        "series_ids": ["flux"],
    }]
    measurements: list[dict[str, Any]] = [
        _measurement(
            "mean-flux", "Mean flux", mean_flux, "brightness (0–255)",
            method="mean_luminance_aperture_minus_background_annulus",
            limitations=["arbitrary camera brightness units, not calibrated flux"],
        ),
        _measurement(
            "relative-variability", "Variability", relative_variability, "%",
            note=f"std {std_flux:.3g} brightness units" if std_flux is not None else None,
            method="std_over_abs_mean_background_subtracted_flux",
            limitations=["relative variability depends on aperture and exposure stability"],
        ),
    ]
    domain_results: dict[str, Any] = {}
    if progress is not None:
        try:
            progress({"stage": "inferring", "mode": "photometry"})
        except Exception:
            pass
    if len(times) >= 8 and np.std(flux) > 0.0:
        try:
            periodicity = analyze_domain(
                "astronomy", "periodicity",
                input_spec={"type": "series", "x": times.tolist(), "y": flux.tolist()},
                parameters={
                    "x_label": "time_s",
                    "y_label": "flux",
                    "confidence_level": 0.95,
                    "bootstrap_samples": int(params.get("bootstrap_samples", 48)),
                    "seed": int(params.get("seed", 0)),
                },
                analysis_id=f"{analysis_id}-periodicity",
            )
            domain_results["astronomy_periodicity"] = periodicity
            measured = {item["id"]: item for item in periodicity.get("measurements", [])}
            period = measured.get("periodicity-period", {})
            amplitude = measured.get("periodicity-amplitude", {})
            r2 = measured.get("periodicity-r-squared", {})
            if period.get("value") is not None:
                period_unc = period.get("uncertainty")
                measurements.append(_measurement(
                    "period", "Dominant period", float(period["value"][0]), "s",
                    uncertainty=float(period_unc[0]) if period_unc else None,
                    method="residual_bootstrap_sinusoid_periodogram",
                    limitations=["single-sinusoid model; weak modulation can still produce a period estimate"],
                ))
            if amplitude.get("value") is not None:
                measurements.append(_measurement(
                    "amplitude", "Sinusoid amplitude", float(amplitude["value"][0]), "flux",
                    method="least_squares_sinusoid_fit",
                    limitations=["amplitude is half peak-to-peak of a single sinusoid"],
                ))
            if r2.get("value") is not None:
                measurements.append(_measurement(
                    "periodicity-r2", "Periodic fit R²", float(r2["value"][0]), "dimensionless",
                    method="least_squares_sinusoid_fit",
                    limitations=["R² does not establish a physical period or rule out red noise"],
                ))
            warnings.extend(str(item) for item in periodicity.get("warnings", []))
            model = (periodicity.get("models") or [{}])[0]
            if model.get("period") is not None and model.get("amplitude") is not None:
                fit_flux = (
                    float(np.mean(flux))
                    + float(model["amplitude"])
                    * np.cos(2.0 * np.pi * times / float(model["period"]) + float(model.get("phase_at_mean_time_rad", 0.0)))
                )
                series.append(_series("flux_fit", "Sinusoid fit", "brightness (0–255)", times, fit_flux))
                charts[0]["series_ids"] = ["flux", "flux_fit"]
        except DomainError as error:
            warnings.append(f"periodicity fit skipped: {error}")
    center_x = bbox[0] + bbox[2] / 2.0
    center_y = bbox[1] + bbox[3] / 2.0
    path_payload = [
        [round(float(t), 6), round(float(center_x), 4), round(float(center_y), 4)]
        for t in times
    ]
    boxes_payload = [
        [
            round(float(t), 6),
            round(float(center_x), 4),
            round(float(center_y), 4),
            round(float(bbox[2]), 4),
            round(float(bbox[3]), 4),
        ]
        for t in times
    ]
    frame_count = max(photometry.frame_count, len(samples))
    result = {
        "schema_version": 1,
        "result_kind": "video_lab",
        "analysis_id": analysis_id,
        "video_id": video_id,
        "mode": "photometry",
        "source": {
            "filename": path.name,
            "width": photometry.width,
            "height": photometry.height,
            "fps": photometry.fps,
            "frame_count": frame_count,
            "duration_s": duration,
        },
        "selection": {"bbox": [int(v) for v in bbox], "roi_selected": True},
        "tracking": {
            "provider": "metron_aperture_photometry",
            "status": "ok" if len(samples) >= 0.7 * frame_count else "degraded",
            "time_basis": photometry.time_basis,
            "frame_count": frame_count,
            "tracked_frame_count": len(samples),
            "sampled_frame_count": frame_count,
            "frame_stride": 1,
            "coverage": len(samples) / frame_count if frame_count else 0.0,
            "warnings": warnings,
            "sources": ["metron_aperture_photometry"],
        },
        "series": series,
        "charts": charts,
        "measurements": _mean_measurements(measurements),
        "events": [],
        "path": path_payload,
        "boxes": boxes_payload,
        "tracks": [],
        "domain_results": domain_results,
        "warnings": warnings,
        "limitations": limitations,
        "provenance": {
            "module": "metron_pipeline.video_lab",
            "photometry": "metron_video.photometry.aperture",
            "parameters": params,
            "calibration": calibration,
            "aperture_background": "surrounding annulus",
        },
    }
    if progress is not None:
        try:
            progress({"stage": "complete", "mode": "photometry"})
        except Exception:
            pass
    return _finite(result)


def analyze_video_lab(
    video_path: str | Path,
    bbox: tuple[int, int, int, int] | None = None,
    *,
    mode: str = "motion",
    analysis_id: str | None = None,
    video_id: str | None = None,
    calibration: dict[str, float] | None = None,
    mass_kg: float | None = None,
    parameters: dict[str, Any] | None = None,
    start_time_s: float = 0.0,
    use_rust: bool = True,
    progress: Any | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Track a selected region and compute mode-specific science.

    Parameters are intentionally small: ``bbox`` is ``[x, y, width, height]``
    in video pixels (optional for the ``particles`` mode, where it restricts
    detection to a region of interest), ``mass_kg`` enables momentum, and
    ``calibration`` is the existing Metron ``{reference_px, reference_m,
    origin_x, origin_y}`` map.
    """
    if mode not in VALID_LAB_MODES:
        raise ValueError(f"mode must be one of {', '.join(VALID_LAB_MODES)}")
    calibration = _validate_calibration(calibration)
    if mass_kg is None:
        mass: float | None = None
        mass_assumed = False
    else:
        mass = float(mass_kg)
        if not math.isfinite(mass) or mass <= 0.0:
            raise ValueError("mass_kg must be a positive finite number")
        mass_assumed = False
    path = Path(video_path)
    analysis_id = analysis_id or f"lab-{path.stem}"
    roi: tuple[int, int, int, int] | None = None
    if bbox is not None:
        roi = tuple(int(v) for v in bbox)
    # User size reference: the box tightly wraps a standard object the user
    # picked (Scale & mass → reference object).  Works with zero vision
    # involvement — the same scale_from_prior rule as the VLM size prior.
    size_reference_scale: dict[str, Any] | None = None
    size_ref = parameters.get("size_reference") if isinstance(parameters, dict) else None
    if isinstance(size_ref, dict) and size_ref.get("object_key") and roi is not None:
        from metron_si import scale_from_prior
        scale = scale_from_prior(str(size_ref["object_key"]), float(max(roi[2], roi[3])))
        if scale is not None:
            size_reference_scale = scale
    if mode == "particles":
        result = _analyze_particles_lab(
            path, roi=roi, analysis_id=analysis_id, video_id=video_id,
            calibration=calibration, parameters=parameters, progress=progress,
        )
        return _attach_context(
            result, path, bbox=roi, start_time_s=start_time_s, progress=progress,
            context=context, size_reference_scale=size_reference_scale,
        )
    if roi is None:
        raise ValueError(f"bbox is required for mode {mode!r}")
    if mode == "photometry":
        result = _analyze_photometry_lab(
            path, bbox=roi, analysis_id=analysis_id, video_id=video_id,
            calibration=calibration, parameters=parameters,
            start_time_s=start_time_s, progress=progress,
        )
        return _attach_context(
            result, path, bbox=roi, start_time_s=start_time_s, progress=progress,
            context=context, size_reference_scale=size_reference_scale,
        )
    bbox = roi
    params = dict(parameters or {})
    stride_raw = params.get("frame_stride")
    if stride_raw is None and mode in ("growth", "color"):
        total_frames = _count_video_frames(path)
        default_max_frames = 120 if mode == "color" else 180
        max_frames_raw = params.get("max_frames", default_max_frames)
        try:
            max_frames = int(max_frames_raw)
        except (TypeError, ValueError) as error:
            raise ValueError("max_frames must be an integer") from error
        if max_frames < 20:
            raise ValueError("max_frames must be at least 20")
        stride = max(1, math.ceil(max(total_frames, 1) / max_frames)) if total_frames > 0 else 1
    elif stride_raw is None:
        stride = 1
    else:
        try:
            stride = int(stride_raw)
        except (TypeError, ValueError) as error:
            raise ValueError("frame_stride must be an integer") from error
        if stride < 1:
            raise ValueError("frame_stride must be a positive integer")
    try:
        processing_max_dim = int(params.get("processing_max_dim", 720))
    except (TypeError, ValueError) as error:
        raise ValueError("processing_max_dim must be an integer") from error
    try:
        stop_after_missing_s = float(params.get("stop_after_missing_s", 1.25))
    except (TypeError, ValueError) as error:
        raise ValueError("stop_after_missing_s must be a number") from error
    if not math.isfinite(start_time_s) or start_time_s < 0.0:
        raise ValueError("start_time_s must be a non-negative finite number")
    if progress is not None:
        try:
            progress({"stage": "tracking", "mode": mode, "frame_stride": stride})
        except Exception:
            pass
    track = track_selected_region(
        path,
        tuple(int(v) for v in bbox),
        mode=mode,
        frame_stride=stride,
        start_time_s=start_time_s,
        processing_max_dim=processing_max_dim,
        stop_after_missing_s=stop_after_missing_s,
        progress=progress,
    )
    params["frame_stride"] = stride
    params["start_time_s"] = start_time_s
    params["stop_after_missing_s"] = stop_after_missing_s
    params["processing_max_dim"] = processing_max_dim
    if progress is not None:
        try:
            progress({"stage": "inferring", "mode": mode, "tracked_frames": len(track.samples)})
        except Exception:
            pass
    samples = list(track.samples)
    times, xs, ys = _trim_points(samples)
    if len(times) < 2:
        raise ValueError("at least two tracked frames are required")
    duration = float(times[-1] - times[0])
    outlier_info: dict[str, Any] = {}
    truncation_warning: str | None = None
    if mode == "motion":
        cleaned_x, cleaned_y, outlier_info = clean_track_outliers(times, xs, ys)
        if outlier_info.get("repaired_count", 0) > 0:
            repaired_indices = set(outlier_info.get("repaired_indices", []))
            xs, ys = cleaned_x, cleaned_y
            samples = [
                replace(sample, x_px=float(xs[index]), y_px=float(ys[index]))
                if index in repaired_indices else sample
                for index, sample in enumerate(samples)
            ]
        truncated_index = outlier_info.get("truncated_at_index")
        if isinstance(truncated_index, int) and 4 <= truncated_index < len(samples):
            dropped = len(samples) - truncated_index
            samples = samples[:truncated_index]
            times = times[:truncated_index]
            xs = xs[:truncated_index]
            ys = ys[:truncated_index]
            outlier_info["truncated_count"] = int(truncated_index)
            outlier_info["dropped_samples"] = int(dropped)
            outlier_info["truncated_time_s"] = round(float(times[-1]), 6)
            truncation_warning = (
                f"tracking jumped at {float(times[-1]):.2f}s (reacquisition or scene cut); "
                f"kinematic analysis uses the continuous {len(samples)}-sample segment before the jump"
            )
        # Keep the tracking object consistent with the cleaned/truncated samples
        # so the mechanics kernel sees exactly the same trajectory.
        track = replace(track, samples=tuple(samples))
    meters_per_pixel = (
        float(calibration["reference_m"]) / float(calibration["reference_px"])
        if calibration is not None else None
    )
    length_scale = meters_per_pixel if meters_per_pixel is not None else 1.0
    length_unit = "m" if meters_per_pixel is not None else "px"
    speed_unit = "m/s" if meters_per_pixel is not None else "px/s"
    acceleration_unit = "m/s²" if meters_per_pixel is not None else "px/s²"
    area_scale = length_scale ** 2
    area_unit = "m²" if meters_per_pixel is not None else "px²"
    areas = np.asarray([sample.area_px for sample in samples], dtype=np.float64) * area_scale
    widths = np.asarray([sample.width_px for sample in samples], dtype=np.float64) * length_scale
    heights = np.asarray([sample.height_px for sample in samples], dtype=np.float64) * length_scale
    mean_rgb = np.asarray([sample.mean_rgb for sample in samples], dtype=np.float64)
    mean_hsv = np.asarray([sample.mean_hsv for sample in samples], dtype=np.float64)
    mean_lab = np.asarray([sample.mean_lab for sample in samples], dtype=np.float64)
    warnings = list(track.warnings)
    limitations: list[str] = []
    series: list[dict[str, Any]] = []
    charts: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    domain_results: dict[str, Any] = {}
    events: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}

    def base_series() -> None:
        series.extend([
            _series("position_x", "X position", length_unit, times, xs * length_scale),
            _series("position_y", "Y position", length_unit, times, ys * length_scale),
            _series("width", "Object width", length_unit, times, widths),
            _series("height", "Object height", length_unit, times, heights),
        ])

    if mode == "motion":
        _fw = float(getattr(track, "width", 0) or 0)
        _fh = float(getattr(track, "height", 0) or 0)
        _bw, _bh = float(bbox[2]), float(bbox[3])
        if _fw > 0 and _fh > 0 and (_bw * _bh) / (_fw * _fh) > 0.5:
            warnings.append(
                "selected region covers over half the frame; tracked motion may reflect "
                "camera or scene motion rather than one rigid object"
            )
        _cov = float(getattr(track, "coverage", 0.0) or 0.0)
        if 0.0 < _cov < 0.2:
            warnings.append(
                f"target tracked in only {_cov:.0%} of frames; measurements come from a "
                "short segment and may be unreliable"
            )
        if outlier_info.get("repaired_count", 0) > 0:
            warnings.append(
                f"repaired {outlier_info['repaired_count']} isolated tracker spike(s) before kinematic fitting"
            )
        if truncation_warning:
            warnings.append(truncation_warning)
        # Run the mechanics kernel first for arc/bounce hypotheses and the
        # evidence-linked envelope.
        tracking_result = track.to_tracking_result()
        envelope, arcs, derived = _analyze_track(
            tracking_result,
            source_id=path.name,
            analysis_id=analysis_id,
            calibration=calibration,
            segment_arcs=True,
            use_rust=use_rust,
        )
        extra["mechanics_envelope"] = envelope

        # Detect oscillatory motion before ballistic fitting so a pendulum is
        # never forced into free-fall/bounce interpretations.
        strong_oscillation = False
        best_oscillation: dict[str, Any] | None = None
        best_r2 = -1.0
        best_axis: str | None = None
        try:
            axis_results: dict[str, tuple[float, dict[str, Any]]] = {}
            for axis_name, coordinate in (("x", xs * length_scale), ("y", ys * length_scale)):
                if len(times) < 8:
                    continue
                oscillation = analyze_domain(
                    "physics", "oscillation",
                    input_spec={"type": "series", "x": times.tolist(), "y": coordinate.tolist()},
                    parameters={"x_label": "s", "y_label": length_unit, "confidence_level": 0.95},
                    analysis_id=f"{analysis_id}-osc-{axis_name}",
                )
                model = (oscillation.get("models") or [{}])[0]
                r2 = model.get("r_squared")
                if r2 is not None:
                    axis_results[axis_name] = (float(r2), oscillation)
            # Prefer the horizontal axis when it oscillates strongly: a
            # pendulum's vertical coordinate is a second-order function of
            # the swing angle and oscillates at twice the swing frequency,
            # which previously reported half the true period.
            x_result = axis_results.get("x")
            y_result = axis_results.get("y")
            if x_result is not None and x_result[0] >= 0.6 and (
                y_result is None or y_result[0] < x_result[0] + 0.25
            ):
                best_r2, best_oscillation = x_result
                best_axis = "x"
            elif axis_results:
                best_axis, (best_r2, best_oscillation) = max(
                    axis_results.items(), key=lambda item: item[1][0]
                )
            if best_oscillation is not None and best_r2 >= 0.6:
                strong_oscillation = True
        except DomainError as error:
            warnings.append(f"oscillation check skipped: {error}")

        # General parametric model fit (metron_motion_models): damped-oscillator
        # family with Gauss–Newton uncertainties, analytic derivatives, pivot
        # recovery and amplitude-corrected period.  Independent gates from the
        # domain periodogram above; when it fires, oscillation takes precedence
        # over ballistic interpretation exactly like the periodogram does.
        parametric = fit_track_models(
            times, xs * length_scale, ys * length_scale,
            m_per_px=length_scale if calibration is not None else None,
            m_per_px_sigma=None,
        )
        if parametric.get("family") == "damped_oscillator":
            strong_oscillation = True
            parametric["corroborated_by_domain_periodogram"] = bool(
                best_oscillation is not None and best_r2 >= 0.6
            )

        # Rolling/sliding: near-constant height with substantial horizontal
        # travel. Bounce/gravity arc fits on tracker jitter previously
        # invented ~8 m/s^2 "gravity" and dozens of phantom impacts here.
        _y_range_px = float(np.max(ys) - np.min(ys)) if len(ys) else 0.0
        _x_range_px = float(np.max(xs) - np.min(xs)) if len(xs) else 0.0
        _frame_h = float(getattr(track, "height", 0) or 480)
        rolling_motion = bool(
            len(times) >= 12
            and duration >= 0.5
            and _y_range_px <= max(3.0, 0.008 * _frame_h)
            and _x_range_px >= max(20.0, 8.0 * _y_range_px)
        )
        if rolling_motion:
            warnings.append(
                "rolling/sliding motion detected (near-constant height with horizontal travel); "
                "bounce and gravity arc fits are suppressed"
            )

        kernel_bounces = list(derived.get("bounce_times_s") or [])
        if strong_oscillation or rolling_motion:
            trajectory_bounces: list[float] = []
            bounce_times: list[float] = []
        else:
            trajectory_bounces = detect_bounces(times, ys)
            bounce_times = merge_bounce_times(trajectory_bounces, kernel_bounces)

        # Time-aware Savitzky-Golay-like derivatives. Fit windows are clamped
        # at impact times so a bounce velocity jump is not smoothed away.
        kinematics = smooth_kinematics(
            times, xs, ys,
            break_times=[] if strong_oscillation else bounce_times,
        )
        vx = kinematics["vx"]
        vy = kinematics["vy"]
        ax = kinematics["ax"]
        ay = kinematics["ay"]
        speed = np.hypot(vx, vy)
        acceleration = np.hypot(ax, ay)
        speed_display = speed * length_scale
        acceleration_display = acceleration * length_scale
        has_mass = mass is not None
        energy_unit = "J" if meters_per_pixel is not None else f"kg·{length_unit}²/s²"
        momentum_unit = f"kg·{speed_unit}"
        if has_mass:
            momentum = mass * speed_display
            momentum_x = mass * vx * length_scale
            momentum_y = mass * vy * length_scale
            kinetic_energy = 0.5 * mass * speed_display ** 2
        else:
            momentum = momentum_x = momentum_y = kinetic_energy = np.full_like(speed_display, np.nan)
        base_series()
        series.extend([
            _series("speed", "Speed", speed_unit, times, speed_display),
            _series("velocity_x", "Horizontal velocity", speed_unit, times, vx * length_scale),
            _series("velocity_y", "Vertical velocity", speed_unit, times, vy * length_scale),
            _series("acceleration", "Acceleration magnitude", acceleration_unit, times, acceleration_display),
            _series("acceleration_x", "Horizontal acceleration", acceleration_unit, times, ax * length_scale),
            _series("acceleration_y", "Vertical acceleration", acceleration_unit, times, ay * length_scale),
        ])
        if has_mass:
            series.extend([
                _series("momentum", "Momentum magnitude", momentum_unit, times, momentum),
                _series("momentum_x", "Horizontal momentum", momentum_unit, times, momentum_x),
                _series("momentum_y", "Vertical momentum", momentum_unit, times, momentum_y),
                _series("kinetic_energy", "Kinetic energy", energy_unit, times, kinetic_energy),
            ])

        for bounce_index, bounce_time in enumerate(bounce_times if not strong_oscillation else []):
            events.append({
                "id": f"bounce-{bounce_index + 1}",
                "type": "bounce",
                "time_s": float(bounce_time),
                "status": "provisional",
            })

        if not strong_oscillation and not rolling_motion and len(times) >= 6:
            physics_model = compute_arc_fits(
                times, xs, ys, bounce_times,
                length_scale=length_scale,
                length_unit=length_unit,
                speed_unit=speed_unit,
                acceleration_unit=acceleration_unit,
            )
        else:
            physics_model = {
                "arc_fits": [],
                "gravity_fit": None,
                "restitution_fit": None,
                "bounce_times_s": [],
            }
        motion_model: dict[str, Any] = {
            **physics_model,
            "parametric": parametric,
            "outlier_cleaning": outlier_info,
            "smoothing": kinematics["metadata"],
            "coordinate_frame": "planar_calibrated" if calibration is not None else "image_pixels",
            "length_unit": length_unit,
            "speed_unit": speed_unit,
            "acceleration_unit": acceleration_unit,
            "algorithm_version": "metron_kinematics.v1",
        }
        extra["motion_model"] = motion_model

        peak_speed = float(np.max(speed_display)) if speed_display.size else None
        # Peak acceleration excludes samples adjacent to a detected impact:
        # at normal frame rates the contact acceleration is unresolved and a
        # one-frame velocity jump would otherwise dwarf free-flight physics
        # (values of hundreds of m/s² on a simple bounce). The full series,
        # including impact-adjacent samples, remains available in charts.
        peak_acceleration = float(np.max(acceleration_display)) if acceleration_display.size else None
        if acceleration_display.size and bounce_times and not strong_oscillation:
            _impact_adjacent = np.zeros(acceleration_display.shape, dtype=bool)
            for _bounce_time in bounce_times:
                # Exclude half the acceleration estimation window around each
                # impact: derivative windows overlapping the velocity jump
                # are contaminated well beyond the impact frame itself.
                _impact_adjacent |= np.abs(times - float(_bounce_time)) <= 0.14
        else:
            _impact_adjacent = np.zeros(acceleration_display.shape, dtype=bool)
        # One-sided derivative windows at the track edges are also unreliable;
        # drop samples within 0.12 s of the track ends from the peak when
        # enough samples remain.
        _peak_mask = ~_impact_adjacent
        if acceleration_display.size > 8:
            _dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
            _edge = max(2, int(round(0.12 / _dt))) if _dt > 0 else 2
            _peak_mask[:_edge] = False
            _peak_mask[-_edge:] = False
        _peak_values = acceleration_display[_peak_mask] if acceleration_display.size else acceleration_display
        if _peak_values.size >= 3:
            peak_acceleration = float(np.max(_peak_values))
        peak_momentum = float(np.max(momentum)) if (has_mass and momentum.size) else None
        peak_energy = float(np.max(kinetic_energy)) if (has_mass and kinetic_energy.size) else None
        median_speed = float(np.median(speed_display)) if speed_display.size else None
        mass_origins = {"mass_kg": "user_supplied" if has_mass else "unidentifiable"}
        smoothing_note = (
            f"time-aware local quadratic smoothing "
            f"(v window {kinematics['metadata']['velocity_window_samples']} samples, "
            f"a window {kinematics['metadata']['acceleration_window_samples']} samples)"
        )
        measurements.extend([
            _measurement(
                "peak-speed", "Peak speed", peak_speed, speed_unit,
                note=smoothing_note,
                method="segmented_local_quadratic_derivative_of_tracked_centre",
                limitations=[
                    "depends on tracker accuracy and frame rate",
                    "peak values are sensitive to residual tracking jitter",
                ],
                parameter_origins={"length_scale": "instrument_calibrated" if calibration else "unidentifiable"},
            ),
            _measurement(
                "peak-acceleration", "Peak acceleration", peak_acceleration, acceleration_unit,
                note=smoothing_note,
                method="segmented_local_quadratic_second_derivative",
                limitations=[
                    "samples within one frame of a detected impact are excluded from this peak; the true contact acceleration is unresolved at this frame rate and appears in the acceleration series",
                    "free-flight arc acceleration fits are more robust than this instantaneous peak",
                    "pixel-space unless calibrated",
                ],
                parameter_origins={"length_scale": "instrument_calibrated" if calibration else "unidentifiable"},
            ),
            _measurement(
                "peak-momentum", "Peak |momentum|", peak_momentum, momentum_unit,
                note=(f"mass = {mass:g} kg supplied by user; vector series p_x,p_y included" if has_mass
                      else "mass not supplied: momentum p = m v is indeterminate"),
                method="mass_times_smoothed_velocity" if has_mass else "not_computed_missing_mass",
                status="estimated" if has_mass else "indeterminate",
                limitations=["momentum requires a known constant mass m; without it the quantity is indeterminate",
                             "direction is preserved in momentum_x/momentum_y series when computed"],
                assumptions=["mass is constant over the observed interval"] if has_mass else [],
                parameter_origins=mass_origins,
            ),
            _measurement(
                "peak-kinetic-energy", "Peak kinetic energy", peak_energy, energy_unit,
                note=(f"translational only, mass = {mass:g} kg supplied by user; rotation not observed" if has_mass
                      else "mass not supplied: kinetic energy is indeterminate"),
                method="half_mass_speed_squared" if has_mass else "not_computed_missing_mass",
                status="estimated" if has_mass else "indeterminate",
                limitations=["rotational energy is not included", "requires mass; SI joules additionally require spatial calibration"],
                assumptions=["object moves translationally; mass is constant"] if has_mass else [],
                parameter_origins=mass_origins,
            ),
        ])
        if not has_mass:
            warnings.append("mass not supplied; momentum, impulse and kinetic energy were not fabricated and are reported as indeterminate")
            limitations.append("mass is a required external parameter for momentum/energy; no default mass was assumed")

        # Oscillator measurements come from the parametric fit (period with
        # SE, small-angle reduction, damping with cross-check) — never from
        # ballistic arc language, which does not govern periodic subjects.
        if parametric.get("family") == "damped_oscillator":
            measurements.extend(_oscillator_measurements(parametric, length_unit=length_unit))
            _arc_gravity = physics_model.get("gravity_fit") if isinstance(physics_model, dict) else None
            if isinstance(_arc_gravity, dict) and _arc_gravity.get("value") is not None:
                warnings.append(
                    "subject is oscillatory: free-flight arc 'gravity' is not the governing model here — "
                    "prefer the oscillation-period/frequency measurements from the damped-sinusoid fit"
                )

        confirmed = int(derived.get("confirmed_bounce_count") or 0)
        provisional = int(derived.get("provisional_bounce_count") or 0)
        gravity_fit = physics_model.get("gravity_fit")
        gravity_px = derived.get("gravity_px_s2_median")
        if gravity_fit is not None and gravity_fit.get("value") is not None:
            pooled_fit = gravity_fit.get("method") == "pooled_shared_acceleration_ballistic_fit"
            gravity_method = (
                "pooled_shared_acceleration_ballistic_fit_across_free_flight_arcs"
                if pooled_fit
                else "per_arc_ballistic_quadratic_fit_weighted_median"
            )
            gravity_note = (
                f"{gravity_fit['arc_count']} free-flight arc(s) fitted jointly with one shared acceleration; "
                f"median per-arc R² {gravity_fit['r_squared_median']:.3f}; "
                "image y is downward (magnitude reported)"
                if pooled_fit
                else f"{gravity_fit['arc_count']} free-flight arc(s); duration-weighted median; "
                f"median quadratic R² {gravity_fit['r_squared_median']:.3f}; "
                "image y is downward (magnitude reported)"
            )
            measurements.append(_measurement(
                "gravity", "Gravity (free-flight fit)", float(gravity_fit["value"]), acceleration_unit,
                uncertainty=float(gravity_fit["uncertainty"]) if gravity_fit.get("uncertainty") is not None else None,
                note=gravity_note,
                method=gravity_method,
                limitations=[
                    "requires visible free-flight arcs unaffected by hands/occlusion",
                    "not a calibrated physical constant unless spatial scale is entered",
                    *(
                        ["oscillatory subjects are not governed by free-flight arcs; prefer the oscillation-period measurement"]
                        if parametric.get("family") == "damped_oscillator" else []
                    ),
                ],
            ))
            # Surface the log-space gap vs real-world gravity (and its
            # systematic causes) instead of letting an implausible number
            # ship silently.
            warnings.extend(gravity_divergence_warnings(
                gravity_fit.get("plausibility")
                or assess_gravity(gravity_fit.get("value"), unit=acceleration_unit)
            ))
        elif gravity_px is not None and not strong_oscillation and not rolling_motion:
            gravity_value = float(gravity_px) * (meters_per_pixel if meters_per_pixel is not None else 1.0)
            measurements.append(_measurement(
                "gravity", "Gravity (fit)", gravity_value, acceleration_unit,
                note="median per-arc ballistic acceleration (kernel fallback)",
                method="per_arc_ballistic_quadratic_fit",
                limitations=["requires visible free-flight arcs", "not a calibrated physical constant unless scale is entered"],
            ))
            warnings.extend(gravity_divergence_warnings(
                assess_gravity(gravity_value, unit=acceleration_unit)
            ))
        if not rolling_motion and (confirmed + provisional > 0 or bounce_times):
            bounce_count_value = len(bounce_times) if bounce_times else confirmed + provisional
            measurements.append(_measurement(
                "bounce-count", "Impact candidates", bounce_count_value, "events",
                note=(
                    f"{len(bounce_times)} detected trajectory/kernel impacts"
                    + (f" ({confirmed} kernel-confirmed, {provisional} provisional)" if confirmed + provisional else "")
                ),
                method="trajectory_maxima_and_kernel_arc_hypotheses",
                limitations=["impact events are statistical event candidates, not ground truth contact times"],
            ))
        restitution_fit = physics_model.get("restitution_fit")
        restitution_kernel = derived.get("coefficient_of_restitution_median")
        if restitution_fit is not None and restitution_fit.get("value") is not None:
            restitution_value = float(restitution_fit["value"])
            if "apex_height" in str(restitution_fit.get("method") or ""):
                restitution_note = (
                    f"pooled e = sqrt(sum(h_fall*h_rebound) / sum(h_fall^2)) over "
                    f"{restitution_fit['count']} impact(s) against a shared impact baseline; "
                    "apex heights use parabola interiors and avoid impact-frame centroid bias"
                )
            else:
                restitution_note = f"post/pre-impact fitted vertical speed ratio over {restitution_fit['count']} impact(s)"
            if restitution_value > 1.02:
                warnings.append(
                    f"fitted restitution {restitution_value:.3f} exceeds 1.0, which is energetically implausible "
                    "for a passive bounce; treat it as a fitting artefact rather than a material property"
                )
                restitution_note += " — exceeds 1.0 (check arc fits / impact timing)"
            measurements.append(_measurement(
                "restitution", "Restitution (fit)", restitution_value, "ratio",
                note=restitution_note,
                method="fitted_pre_post_impact_vertical_speed_ratio",
                limitations=["derived from fitted arcs in the clip; sensitive to impact timing and few bounces"],
            ))
        elif restitution_kernel is not None and not rolling_motion:
            measurements.append(_measurement(
                "restitution", "Restitution", float(restitution_kernel), "ratio",
                note="post-impact / pre-impact vertical speed (kernel estimate)",
                method="local_pre_post_impact_vertical_speed_ratio",
                limitations=["derived from bounces in the clip; noisy with few bounces"],
            ))
        # Per-impact apex-height ratios: h_rebound/h_fall ≈ e² per bounce.
        # Median with a robust (MAD) spread cross-checks the pooled restitution
        # fit from an independent geometric route (heights, not velocities).
        height_pairs = restitution_fit.get("height_pairs") if restitution_fit is not None else None
        if isinstance(height_pairs, list):
            ratios = [
                float(rebound) / float(fall)
                for pair in height_pairs
                if isinstance(pair, (list, tuple)) and len(pair) == 2
                for fall, rebound in ((pair[0], pair[1]),)
                if isinstance(fall, (int, float)) and isinstance(rebound, (int, float))
                and math.isfinite(fall) and math.isfinite(rebound) and fall > 0 and rebound > 0
            ]
            if len(ratios) >= 2:
                ordered = sorted(ratios)
                median_ratio = (
                    ordered[len(ordered) // 2]
                    if len(ordered) % 2
                    else 0.5 * (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2])
                )
                deviations = [abs(value - median_ratio) for value in ordered]
                mad = (
                    deviations[len(deviations) // 2]
                    if len(deviations) % 2
                    else 0.5 * (deviations[len(deviations) // 2 - 1] + deviations[len(deviations) // 2])
                )
                robust_sigma = 1.4826 * mad
                measurements.append(_measurement(
                    "bounce-height-decay", "Height ratio per bounce", float(median_ratio), "ratio",
                    uncertainty=float(robust_sigma) if robust_sigma > 0 else None,
                    note=(
                        f"median h_rebound/h_fall over {len(ratios)} fitted apex pair(s); "
                        f"√ratio ≈ {math.sqrt(max(median_ratio, 0.0)):.3f} as an independent restitution check"
                    ),
                    method="median_apex_height_ratio_with_mad_spread",
                    limitations=[
                        "apex heights come from parabola interiors; few bounces give wide spreads",
                        "heights are image-plane vertical extents (scale cancels in the ratio)",
                    ],
                    parameter_origins={"model_parameters": "inferred_under_model"},
                ))
        vertical_change = derived.get("vertical_velocity_change_px_s_median")
        if vertical_change is not None and not rolling_motion and (confirmed + provisional > 0 or bounce_times):
            if has_mass:
                impulse = mass * abs(float(vertical_change)) * length_scale
                measurements.append(_measurement(
                    "impulse", "Median |impulse|", impulse, momentum_unit,
                    note="m × |Δv_y| at detected bounces; mass supplied by user",
                    method="mass_times_vertical_velocity_change",
                    limitations=["average over detected event window; peak contact force is not resolved at normal frame rates"],
                    assumptions=["constant mass", "vertical impulse approximated from pre/post vertical speed change"],
                    parameter_origins=mass_origins,
                ))
            else:
                measurements.append(_measurement(
                    "impulse", "Median |impulse|", None, momentum_unit,
                    note="mass not supplied: impulse m |Δv_y| is indeterminate",
                    method="not_computed_missing_mass",
                    status="indeterminate",
                    limitations=["impulse requires a known mass", "peak contact force is not resolved at normal frame rates"],
                    parameter_origins=mass_origins,
                ))
        measurements.append(_measurement(
            "median-speed", "Median speed", median_speed, speed_unit,
            note=smoothing_note,
            method="segmented_local_quadratic_derivative_of_tracked_centre",
            limitations=["descriptive summary over the observed clip"],
        ))

        if strong_oscillation:
            if best_oscillation is not None:
                best_oscillation["axis"] = best_axis or "y"
                domain_results["physics_oscillation"] = best_oscillation
                osc_measured = {item["id"]: item for item in best_oscillation.get("measurements", [])}
                period = osc_measured.get("oscillation-period", {})
                has_period = any(item.get("id") == "oscillation-period" for item in measurements)
                if period.get("value") is not None and not has_period:
                    period_unc = period.get("uncertainty")
                    measurements.append(_measurement(
                        "oscillation-period", "Oscillation period", float(period["value"][0]), "s",
                        uncertainty=float(period_unc[0]) if period_unc else None,
                        note=f"{best_oscillation['axis']}-axis sinusoid fit R² {best_r2:.2f}",
                        method="golden_section_sinusoid_periodogram",
                        limitations=["single dominant sinusoid model", "not reported when R² < 0.6"],
                    ))
            drop_ids = {"gravity", "bounce-count", "restitution", "impulse"}
            measurements = [item for item in measurements if item["id"] not in drop_ids]
            events = [item for item in events if item.get("type") != "bounce"]
            limitations.append(
                "periodic oscillatory motion was detected; ballistic bounce/gravity interpretations were suppressed to avoid reporting constraints as impacts"
            )
            warnings.append("oscillatory motion detected; bounce/gravity metrics suppressed")
        chart_bounce_times = [] if strong_oscillation else bounce_times
        charts.extend([
            _chart("speed", "Speed", speed_unit, ["speed"], markers=chart_bounce_times),
            _chart("acceleration", "Acceleration", acceleration_unit, ["acceleration"], markers=chart_bounce_times),
            _chart("velocity", "Velocity components", speed_unit, ["velocity_x", "velocity_y"], markers=chart_bounce_times),
            _chart("position", "Position", length_unit, ["position_x", "position_y"], markers=chart_bounce_times),
        ])
        if has_mass:
            charts.extend([
                _chart("momentum", "Momentum", momentum_unit, ["momentum", "momentum_x", "momentum_y"]),
                _chart("energy", "Kinetic energy", energy_unit, ["kinetic_energy"]),
            ])
        limitations.extend([
            "the object is followed in image pixels; without a scale calibration, speed and acceleration are pixel-space quantities",
            "velocity and acceleration use local quadratic smoothing over time-aware windows; impact frames are not instantaneous force measurements",
            "ballistic arc fits assume constant acceleration during free flight and exclude impact samples between arcs",
        ])
    elif mode == "growth":
        base_series()
        series.extend([
            _series("area", "Object area", area_unit, times, areas),
            _series("red", "Mean red", "0–255", times, mean_rgb[:, 0]),
            _series("green", "Mean green", "0–255", times, mean_rgb[:, 1]),
            _series("blue", "Mean blue", "0–255", times, mean_rgb[:, 2]),
        ])
        area_first = float(areas[0])
        area_last = float(areas[-1])
        area_change = area_last - area_first
        area_change_pct = 100.0 * area_change / area_first if area_first > 0 else None
        measurements.append(_measurement(
            "area-change", "Area change", area_change_pct, "%",
            note=f"{area_first:.0f} → {area_last:.0f} {area_unit}",
            method="colour_foreground_segmentation_area",
            limitations=["area comes from colour segmentation against the selected surround", "lighting or shadow changes can bias area"],
        ))
        measurements.append(_measurement(
            "area-start", "Start area", area_first, area_unit,
            method="colour_foreground_segmentation_area",
            limitations=["segmentation assumes the selected object differs from its surround"],
        ))
        measurements.append(_measurement(
            "area-end", "End area", area_last, area_unit,
            method="colour_foreground_segmentation_area",
            limitations=["segmentation assumes the selected object differs from its surround"],
        ))
        # Exponential growth via the shared biology domain.
        try:
            growth_result = analyze_domain(
                "biology", "growth",
                input_spec={"type": "series", "x": times.tolist(), "y": areas.tolist()},
                parameters={"x_label": "time_s", "y_label": area_unit, "confidence_level": 0.95},
                analysis_id=f"{analysis_id}-growth",
            )
            domain_results["biology_growth"] = growth_result
            growth_measured = {item["id"]: item for item in growth_result.get("measurements", [])}
            growth_rate = growth_measured.get("growth-rate", {})
            doubling = growth_measured.get("doubling-time", {})
            r_squared = growth_measured.get("growth-log-fit-r-squared", {})
            if growth_rate.get("value") is not None:
                growth_value = float(growth_rate["value"][0])
                growth_uncertainty = growth_rate.get("uncertainty")
                measurements.append(_measurement(
                    "growth-rate", "Specific growth rate", growth_value, "1/s",
                    uncertainty=float(growth_uncertainty[0]) if growth_uncertainty else None,
                    method="ordinary_least_squares_log_linear_growth_rate",
                    limitations=["assumes exponential phase and area proportional to biomass", "a single exponential ignores lag and saturation"],
                ))
            if doubling.get("value") is not None:
                doubling_uncertainty = doubling.get("uncertainty")
                measurements.append(_measurement(
                    "doubling-time", "Doubling time", float(doubling["value"][0]), "s",
                    uncertainty=float(doubling_uncertainty[0]) if doubling_uncertainty else None,
                    method="ln2_over_log_linear_growth_rate",
                    limitations=["inherits exponential growth assumptions"],
                ))
            if r_squared.get("value") is not None:
                measurements.append(_measurement(
                    "growth-r2", "Log-linear fit R²", float(r_squared["value"][0]), "ratio",
                    note="descriptive goodness of fit",
                    method="ordinary_least_squares_log_linear_growth_rate",
                ))
            warnings.extend(str(item) for item in growth_result.get("warnings", []))
        except DomainError as error:
            warnings.append(f"biology growth fit skipped: {error}")
        logistic = _fit_logistic_growth(times, areas, area_unit=area_unit)
        if logistic is not None:
            extra["growth_model"] = logistic
            exp_measurements = {item["id"]: item for item in measurements}
            exp_r2 = None
            if exp_measurements.get("growth-r2", {}).get("value") is not None:
                exp_r2 = float(exp_measurements["growth-r2"]["value"])
            measurements.extend([
                _measurement(
                    "logistic-r2", "Logistic fit R²", float(logistic["r_squared"]), "ratio",
                    note=(
                        f"S-curve K={format_number_g(logistic['carrying_capacity'])} {area_unit}"
                        + (f"; exponential R² {exp_r2:.3f}" if exp_r2 is not None else "")
                    ),
                    method="unweighted_nonlinear_least_squares_logistic_growth",
                    limitations=["logistic curve assumes a single sigmoid phase and constant carrying capacity"],
                ),
                _measurement(
                    "logistic-capacity", "Carrying capacity K", float(logistic["carrying_capacity"]), area_unit,
                    method="unweighted_nonlinear_least_squares_logistic_growth",
                    limitations=["empirical asymptote of segmented area; not a biological yield measurement"],
                ),
                _measurement(
                    "logistic-max-rate", "Max growth rate (logistic)", float(logistic["max_growth_rate"]), f"{area_unit}/s",
                    note=f"inflection at t ≈ {logistic['inflection_time_s']:.2f} s (r·K/4)",
                    method="unweighted_nonlinear_least_squares_logistic_growth",
                    limitations=["derived from logistic curve; sensitive to sparse points near inflection"],
                ),
            ])
            if exp_r2 is not None and exp_r2 < 0.8 and float(logistic["r_squared"]) > exp_r2 + 0.08:
                warnings.append(
                    f"exponential log-linear fit R² is low ({exp_r2:.2f}); logistic S-curve explains the area series better "
                    f"(R² {logistic['r_squared']:.2f})"
                )
        # Linear area rate is a useful non-exponential summary.
        try:
            linear = ols_linear(times.tolist(), areas.tolist(), confidence_level=0.95)
            rate = linear["slope"]
            rate_half_width = linear.get("slope_half_width")
            measurements.append(_measurement(
                "area-rate", "Area rate", float(rate), f"{area_unit}/s",
                uncertainty=float(rate_half_width) if rate_half_width is not None else None,
                method="ordinary_least_squares_linear_area_rate",
                limitations=["descriptive linear rate; does not imply constant growth"],
            ))
            measurements.append(_measurement(
                "area-r2", "Linear area fit R²", float(linear["r_squared"]), "ratio",
                method="ordinary_least_squares_linear_area_rate",
            ))
        except StatisticsError as error:
            warnings.append(f"linear area fit skipped: {error}")
        charts.extend([
            _chart("area", "Area", area_unit, ["area"]),
            _chart("size", "Bounding size", length_unit, ["width", "height"]),
            _chart("color", "Mean colour", "0–255", ["red", "green", "blue"]),
        ])
        limitations.extend([
            "growth rate refers to segmented pixel area, which is proportional to projected size only for a top-down or flat leaf",
            "colour segmentation assumes stable illumination and contrast between the object and its surround",
            "the exponential growth model is valid only during an exponential phase; compare with the logistic S-curve fit and inspect both R² values",
        ])
    else:  # color
        base_series()
        lab_first = mean_lab[0] if len(mean_lab) else np.zeros(3)
        delta_e = np.sqrt(np.sum((mean_lab - lab_first) ** 2, axis=1))
        hue_lab = np.degrees(np.arctan2(mean_lab[:, 2] - 128.0, mean_lab[:, 1] - 128.0))
        chroma = np.hypot(mean_lab[:, 1] - 128.0, mean_lab[:, 2] - 128.0)
        brightness = mean_hsv[:, 2] if len(mean_hsv) else np.zeros(len(times))
        series.extend([
            _series("red", "Mean red", "0–255", times, mean_rgb[:, 0]),
            _series("green", "Mean green", "0–255", times, mean_rgb[:, 1]),
            _series("blue", "Mean blue", "0–255", times, mean_rgb[:, 2]),
            _series("lab_a", "Lab a*", "Lab", times, mean_lab[:, 1] if len(mean_lab) else np.zeros(len(times))),
            _series("lab_b", "Lab b*", "Lab", times, mean_lab[:, 2] if len(mean_lab) else np.zeros(len(times))),
            _series("hue", "Hue", "degrees", times, hue_lab),
            _series("brightness", "Brightness", "0–255", times, brightness),
            _series("delta_e", "Colour change ΔE", "CIE76", times, delta_e),
            _series("chroma", "Chroma", "Lab", times, chroma),
        ])
        delta_e_max = float(np.max(delta_e)) if delta_e.size else None
        delta_e_end = float(delta_e[-1]) if delta_e.size else None
        brightness_change = (
            100.0 * (float(brightness[-1]) - float(brightness[0])) / float(brightness[0])
            if len(brightness) and float(brightness[0]) > 0 else None
        )
        # Circular hue shift from first to last sample in Lab chromaticity.
        hue_shift = None
        if len(hue_lab) >= 2:
            raw = float(hue_lab[-1] - hue_lab[0])
            hue_shift = (raw + 180.0) % 360.0 - 180.0
        measurements.extend([
            _measurement(
                "delta-e-max", "Peak colour change", delta_e_max, "ΔE (CIE76)",
                note=f"end change {delta_e_end:.2f}" if delta_e_end is not None else None,
                method="lab_colour_distance_from_first_frame",
                limitations=["colour distance depends on camera white balance and lighting"],
            ),
            _measurement(
                "brightness-change", "Brightness change", brightness_change, "%",
                method="mean_hsv_value_first_to_last",
                limitations=["reflectance is not absorbance; illumination changes affect brightness"],
            ),
            _measurement(
                "hue-shift", "Hue shift", hue_shift, "degrees",
                method="lab_chroma_angle_first_to_last",
                limitations=["hue is unstable for low-chroma (grey/white) regions"],
            ),
        ])
        # Optional exponential fading of brightness via the physics module.
        if len(brightness) >= 4 and np.all(brightness > 0):
            try:
                decay_result = analyze_domain(
                    "physics", "decay",
                    input_spec={"type": "series", "x": times.tolist(), "y": brightness.tolist()},
                    parameters={"x_label": "time_s", "y_label": "brightness", "confidence_level": 0.95},
                    analysis_id=f"{analysis_id}-decay",
                )
                decay_measured = {item["id"]: item for item in decay_result.get("measurements", [])}
                r2_measurement = decay_measured.get("decay-log-fit-r-squared", {})
                r2 = float(r2_measurement["value"][0]) if r2_measurement.get("value") is not None else None
                half_life = decay_measured.get("decay-half-life", {})
                if r2 is not None and r2 >= 0.85 and half_life.get("value") is not None:
                    domain_results["physics_decay"] = decay_result
                    measurements.append(_measurement(
                        "brightness-half-life", "Brightness half-life", float(half_life["value"][0]), "s",
                        note=f"single-exponential fit R² {r2:.2f}",
                        method="ordinary_least_squares_log_linear_brightness_decay",
                        limitations=["a fading video signal is not automatically a first-order chemical reaction"],
                    ))
                elif r2 is not None:
                    domain_results["physics_decay"] = decay_result
                    warnings.append(f"brightness decay fit R² is low ({r2:.2f}); no half-life reported")
            except DomainError as error:
                warnings.append(f"brightness decay fit skipped: {error}")
        charts.extend([
            _chart("color", "Colour channels", "0–255", ["red", "green", "blue"]),
            _chart("delta-e", "Colour change ΔE", "ΔE (CIE76)", ["delta_e"]),
            _chart("brightness", "Brightness", "0–255", ["brightness"]),
            _chart("hue", "Hue", "degrees", ["hue"]),
        ])
        limitations.extend([
            "video colour is reflected RGB light, not a calibrated absorbance or emission spectrum",
            "chemical identification needs reference spectra, controls and instrument calibration; this measures colour kinetics only",
            "camera auto-exposure and white balance can masquerade as colour change",
        ])
    series_ids = {item["id"] for item in series}
    charts = [chart for chart in charts if any(sid in series_ids for sid in chart["series_ids"])]
    limitations.extend([
        "the selected object is followed by a transparent classical region tracker; occlusion, motion blur and lighting changes reduce accuracy",
        "no tracker or single-camera measurement is ground truth; uncertainty is not propagated into the pixel-space quantities",
    ])
    path_payload = [
        [round(float(sample.timestamp_s), 6), round(float(sample.x_px), 4), round(float(sample.y_px), 4)]
        for sample in samples
    ]
    boxes_payload = [
        [
            round(float(sample.timestamp_s), 6),
            round(float(sample.x_px), 4),
            round(float(sample.y_px), 4),
            round(float(sample.width_px), 4),
            round(float(sample.height_px), 4),
        ]
        for sample in samples
    ]
    result = {
        "schema_version": 1,
        "result_kind": "video_lab",
        "analysis_id": analysis_id,
        "video_id": video_id,
        "mode": mode,
        "source": {
            "filename": path.name,
            "width": track.width,
            "height": track.height,
            "fps": track.fps,
            "frame_count": track.frame_count,
            "duration_s": duration,
        },
        "selection": {"bbox": [int(value) for value in bbox]},
        "tracking": {
            "provider": track.provider,
            "status": track.failure_status,
            "time_basis": track.time_basis,
            "frame_count": track.frame_count,
            "tracked_frame_count": len(samples),
            "sampled_frame_count": track.sampled_frame_count,
            "frame_stride": track.frame_stride,
            "start_time_s": track.start_time_s,
            "stop_reason": track.stop_reason,
            "processing_max_dim": track.processing_max_dim,
            "coverage": track.coverage,
            "warnings": warnings,
            "sources": sorted({sample.source for sample in samples}),
        },
        "series": series,
        "charts": charts,
        "measurements": _mean_measurements(measurements),
        "events": events,
        "path": path_payload,
        "boxes": boxes_payload,
        "domain_results": domain_results,
        "motion_model": extra.get("motion_model"),
        "growth_model": extra.get("growth_model"),
        "warnings": warnings,
        "limitations": limitations,
        "provenance": {
            "module": "metron_pipeline.video_lab",
            "tracker": "metron_video.region_tracker",
            "mode": mode,
            "mass_kg": mass,
            "mass_assumed": mass_assumed,
            "parameter_origins": {
                "mass_kg": "user_supplied" if mass is not None else "unidentifiable",
                "length_scale": "instrument_calibrated" if calibration else "unidentifiable",
            },
            "calibration": calibration,
            "length_unit": length_unit,
        },
    }
    result = _attach_context(
        result, path, bbox=bbox, start_time_s=start_time_s, progress=progress,
        context=context, size_reference_scale=size_reference_scale,
    )
    if progress is not None:
        try:
            progress({"stage": "complete", "mode": mode, "tracked_frames": len(samples)})
        except Exception:
            pass
    return _finite(result)


__all__ = ["analyze_video_lab"]
