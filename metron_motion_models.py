"""General-purpose parametric motion-model fitting with uncertainty.

This module answers one question for *any* tracked series — "which simple
physical law does this trajectory obey, and with what uncertainty?" — without
assuming a domain.  It currently implements the damped-oscillator family
(pendulums, springs, resonators, but also periodic chemistry/biology signals)
using methods grounded in the experimental-physics literature:

* **Global damped-sinusoid fit** ``x(t) = c0 + c1·(t−t̄) + e^{−βt}(a·cos ωt +
  b·sin ωt)`` — the standard model for underdamped oscillations
  (e.g. ``x0 + A·e^{−βt}·cos(ωt+φ)``, used for period-from-video
  measurements of ``g``).  For fixed ``(ω, β)`` the model is *linear* in the
  remaining parameters, so the optimiser is a deterministic coarse-to-fine
  grid over ``(ω, β)`` with an exact least-squares solve at every node —
  no local minima, no random starts, no SciPy dependency.
* **Uncertainty** from the Gauss–Newton Jacobian at the optimum:
  ``Cov = σ²·(JᵀJ)⁻¹`` over all six parameters, so period, damping and
  amplitude each carry a standard error; ``σ² = SSE/(n−6)``.
* **Damping cross-check by logarithmic decrement** of same-side extrema
  (``β = ⟨ln(Aₙ/Aₙ₊₁)/Δt⟩``), the textbook independent estimator.
* **Amplitude-corrected period** ``T₀ = T/(1 + θ₀²/16 + 11θ₀⁴/3072)``
  (elliptic-integral series) when a pivot fit yields the release angle, and
  ``g = 4π²L/T₀²`` *only* when a metric scale is supplied — this module never
  assumes ``g`` or any other constant.
* **Pivot/length recovery from the trajectory arc** (algebraic circle fit),
  so pendulum videos need no manual pivot clicking.

Every claim is gated: too few samples, too few cycles, or insufficient
variance reduction over a plain drift model ⇒ ``family="none"`` with
diagnostics instead of a hallucinated oscillation.  All inputs are treated as
irregularly sampled; NaN/inf are dropped; empty or degenerate inputs return
``None``/``family="none"`` rather than raising.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MOTION_MODEL_ALGORITHM_VERSION = "metron_motion_models.v1"

# Fitting gates (documented, conservative; see module docstring).
_MIN_FIT_POINTS = 8
_MIN_CYCLES = 1.8          # need ~2 visible cycles before claiming a period
_R2_FLOOR = 0.35           # absolute goodness floor
_IMPROVEMENT_RATIO = 0.55  # oscillatory model must beat plain drift by 45 %
_MIN_EXTREMA_FOR_BOUNCE = 3    # ≥2 full flights needed for the ballistic AIC race
_SMALL_ANGLE_TERMS = (1.0 / 16.0, 11.0 / 3072.0)  # T = T0·(1 + θ²/16 + 11θ⁴/3072 + …)


def _clean_series(times: Any, values: Any) -> tuple[np.ndarray, np.ndarray]:
    """Finite, time-sorted (t, y) pair.  Empty arrays pass through."""
    t = np.asarray(times, dtype=np.float64).ravel()
    y = np.asarray(values, dtype=np.float64).ravel()
    count = min(t.size, y.size)
    t, y = t[:count], y[:count]
    mask = np.isfinite(t) & np.isfinite(y)
    t, y = t[mask], y[mask]
    if t.size == 0:
        return t, y
    order = np.argsort(t, kind="stable")
    return t[order], y[order]


def _robust_sigma(values: np.ndarray) -> float:
    """MAD-based scale (1.4826·MAD); falls back to std, then 0."""
    if values.size == 0:
        return 0.0
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    sigma = 1.4826 * mad
    if not math.isfinite(sigma) or sigma <= 0.0:
        sigma = float(np.std(values))
    return sigma if math.isfinite(sigma) and sigma > 0.0 else 0.0


def _estimate_frequency(times: np.ndarray, values: np.ndarray) -> float | None:
    """Dominant frequency via zero-padded FFT of the detrended series.

    Returns ``None`` when no frequency inside the physically meaningful band
    ``[1/span, 0.4/dt_med]`` carries a clear peak (flat, monotone or
    noise-only series must not claim a period).
    """
    count = times.size
    if count < _MIN_FIT_POINTS:
        return None
    span = float(times[-1] - times[0])
    if span <= 0.0:
        return None
    dt = float(np.median(np.diff(times)))
    if not math.isfinite(dt) or dt <= 0.0:
        return None
    # Uniform resample (frequency estimate only; fits always use raw times).
    grid_n = int(max(256, 8 * count))
    grid = np.linspace(times[0], times[-1], grid_n)
    resampled = np.interp(grid, times, values)
    design = np.column_stack([np.ones(grid_n), grid - float(np.mean(grid))])
    try:
        trend, *_ = np.linalg.lstsq(design, resampled, rcond=None)
        residual = resampled - design @ trend
    except np.linalg.LinAlgError:
        residual = resampled - float(np.mean(resampled))
    if not np.isfinite(residual).all() or _robust_sigma(residual) <= 0.0:
        return None
    # Zero-pad ×8 for finer bin spacing.
    n_fft = 1 << (grid_n * 8 - 1).bit_length()
    spectrum = np.abs(np.fft.rfft(residual, n=n_fft))
    grid_spacing = float(grid[1] - grid[0]) if grid_n > 1 else 1.0
    freqs = np.fft.rfftfreq(n_fft, d=grid_spacing)
    low = 1.0 / span
    high = min(0.4 / dt, float(freqs[-1]))
    if high <= low:
        return None
    band = (freqs >= low) & (freqs <= high)
    if not band.any():
        return None
    band_indices = np.flatnonzero(band)
    peak_local = int(np.argmax(spectrum[band_indices]))
    peak = band_indices[peak_local]
    if spectrum[peak] <= 0.0:
        return None
    # Parabolic interpolation around the peak for sub-bin accuracy.
    f_peak = float(freqs[peak])
    if 0 < peak < spectrum.size - 1:
        y0, y1, y2 = float(spectrum[peak - 1]), float(spectrum[peak]), float(spectrum[peak + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-30:
            shift = 0.5 * (y0 - y2) / denom
            if abs(shift) <= 1.0:
                f_peak += shift * float(freqs[1] - freqs[0])
    if not math.isfinite(f_peak) or f_peak < low or f_peak > high:
        return None
    # Peak prominence: the dominant band peak must stand out over the band mean.
    band_power = float(np.mean(spectrum[band_indices]))
    if band_power > 0.0 and float(spectrum[peak]) < 2.0 * band_power:
        return None
    return f_peak


def _zero_crossings(times: np.ndarray, values: np.ndarray) -> int:
    """Sign changes of a lightly smoothed, mean-removed series."""
    if values.size < 3:
        return 0
    smoothed = np.convolve(values, np.ones(3) / 3.0, mode="same")
    centered = smoothed - float(np.mean(smoothed))
    signs = np.sign(centered)
    signs[signs == 0] = 1.0
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def _solve_linear(times: np.ndarray, y: np.ndarray, omega: float, beta: float, t_ref: float) -> tuple[np.ndarray, float] | None:
    """Exact LS solve for [c0, c1, a, b] at fixed (ω, β).  Returns (coef, sse)."""
    phase = omega * times  # absolute-time phase; the drift column handles (t−t̄)
    envelope = np.exp(-beta * times)
    design = np.column_stack([
        np.ones(times.size),
        times - t_ref,
        envelope * np.cos(phase),
        envelope * np.sin(phase),
    ])
    try:
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(coefficients).all():
        return None
    residual = y - design @ coefficients
    sse = float(residual @ residual)
    if not math.isfinite(sse):
        return None
    return coefficients, sse


def _grid_search(times: np.ndarray, y: np.ndarray, f0: float, span: float) -> tuple[float, float, np.ndarray, float] | None:
    """Deterministic coarse-to-fine search over (ω, β) with closed-form LS."""
    omega_center = 2.0 * math.pi * f0
    beta_hi = max(1.5 * f0, 1.0 / max(span, 1e-9))
    beta_lo = 1.0 / (10.0 * span)
    betas = [0.0]
    if beta_lo < beta_hi:
        betas.extend(float(v) for v in np.logspace(math.log10(beta_lo), math.log10(beta_hi), 10))
    t_ref = float(np.mean(times))
    best: tuple[float, float, np.ndarray, float] | None = None

    def scan(omega_scale: float, beta_scale: float, omega_points: int, beta_points: int) -> None:
        nonlocal best
        omegas = omega_center * omega_scale * np.linspace(0.72, 1.38, omega_points)
        local_betas = [b * beta_scale for b in betas] if beta_points <= 0 else list(
            np.linspace(0.0, beta_hi * beta_scale, beta_points)
        )
        for omega in omegas:
            if omega <= 0.0:
                continue
            for beta in local_betas:
                if beta < 0.0:
                    continue
                solved = _solve_linear(times, y, float(omega), float(beta), t_ref)
                if solved is None:
                    continue
                coefficients, sse = solved
                if best is None or sse < best[3]:
                    best = (float(omega), float(beta), coefficients, sse)

    scan(1.0, 1.0, 45, -1)          # coarse ω band, full β grid
    if best is None:
        return None
    omega0, beta0 = best[0], best[1]
    # Refine ω ±8 %, then ±1.5 %; β around its current value.
    for shrink, points in ((0.08, 21), (0.015, 15)):
        center_scale = omega0 / omega_center
        omegas = omega_center * np.linspace(center_scale - shrink, center_scale + shrink, points)
        betas_local = sorted({0.0, beta0 * 0.5, beta0, beta0 * 1.5 + 1e-12, beta_hi * 0.5})
        for omega in omegas:
            if omega <= 0.0:
                continue
            for beta in betas_local:
                if beta < 0.0 or not math.isfinite(beta):
                    continue
                solved = _solve_linear(times, y, float(omega), float(beta), t_ref)
                if solved is None:
                    continue
                coefficients, sse = solved
                if sse < best[3]:
                    best = (float(omega), float(beta), coefficients, sse)
    return best


def _parameter_uncertainty(
    times: np.ndarray,
    y: np.ndarray,
    coefficients: np.ndarray,
    omega: float,
    beta: float,
    t_ref: float,
    sse: float,
) -> dict[str, float]:
    """Standard errors for all six parameters via the Gauss–Newton Jacobian."""
    n = times.size
    a, b = float(coefficients[2]), float(coefficients[3])
    envelope = np.exp(-beta * times)
    cos_t = np.cos(omega * times)
    sin_t = np.sin(omega * times)
    jacobian = np.column_stack([
        np.ones(n),
        times - t_ref,
        envelope * cos_t,
        envelope * sin_t,
        envelope * (-a * times * sin_t + b * times * cos_t),   # ∂/∂ω
        -times * envelope * (a * cos_t + b * sin_t),           # ∂/∂β
    ])
    dof = max(n - 6, 1)
    sigma2 = max(sse / dof, 0.0)
    try:
        covariance = np.linalg.pinv(jacobian.T @ jacobian) * sigma2
    except np.linalg.LinAlgError:
        covariance = np.full((6, 6), np.nan)
    diag = np.diag(covariance)
    out: dict[str, float] = {}
    for index, key in enumerate(("c0", "c1", "a", "b", "omega", "beta")):
        value = float(diag[index]) if index < diag.size else math.nan
        out[key] = math.sqrt(value) if math.isfinite(value) and value > 0.0 else 0.0
    return out


def _ballistic_beats_oscillator(
    times: np.ndarray,
    y: np.ndarray,
    sse_osc: float,
    n_params_osc: int = 6,
) -> bool:
    """AIC race: can a piecewise-ballistic model explain the series better?

    A constant-restitution bounce train decays exponentially, so it fools even
    an R²≈0.95 damped-sinusoid fit.  What it cannot hide: between turning
    points it *is* free flight — an exact quadratic.  Segment the signal at
    its interior extrema, fit one quadratic per half-cycle, and compare Akaike
    information criteria: ``n·ln(SSE/n) + 2k``.  Ballistic wins on impacts;
    smooth oscillators (pendulum, spring, chemistry/biology cycles) keep their
    place because a quadratic cannot follow curvature that changes sign.
    Returns ``False`` when there are too few extrema to judge — no evidence,
    no veto.
    """
    n = times.size
    if n < 24 or sse_osc <= 0.0:
        return False
    # Light smoothing only for turning-point detection (fits use raw samples).
    smoothed = np.convolve(y, np.ones(3) / 3.0, mode="same")
    span = float(np.ptp(y))
    if span <= 0.0:
        return False
    prominence = max(2.0, 0.03 * span)
    interior = smoothed[1:-1]
    left = smoothed[:-2]
    right = smoothed[2:]
    peak = (interior >= left) & (interior > right)
    valley = (interior <= left) & (interior < right)
    extrema = np.flatnonzero(peak | valley) + 1
    if extrema.size < _MIN_EXTREMA_FOR_BOUNCE:
        return False
    # Prominence screen: wiggle-free half-cycles only.
    kept = [int(extrema[0])]
    for index in extrema[1:]:
        depth = abs(float(smoothed[index]) - float(smoothed[kept[-1]]))
        if depth >= prominence:
            kept.append(int(index))
    if len(kept) < _MIN_EXTREMA_FOR_BOUNCE:
        return False
    sse_ball = 0.0
    dof_points = 0
    segments = 0
    for start, stop in zip(kept[:-1], kept[1:]):
        lo, hi = int(start), int(stop)
        if hi - lo < 3:
            continue
        seg_t = times[lo:hi + 1] - times[lo]
        seg_y = y[lo:hi + 1]
        design = np.column_stack([np.ones(seg_t.size), seg_t, seg_t * seg_t])
        try:
            coeff, *_ = np.linalg.lstsq(design, seg_y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        residual = seg_y - design @ coeff
        seg_sse = float(residual @ residual)
        if not math.isfinite(seg_sse):
            continue
        sse_ball += seg_sse
        dof_points += seg_t.size
        segments += 1
    if segments < 2 or dof_points < 10:
        return False
    n_params_ball = 3 * segments  # independent quadratic (a·t² + b·t + c) per flight
    aic_osc = n * math.log(max(sse_osc, 1e-12) / n) + 2 * n_params_osc
    aic_ball = dof_points * math.log(max(sse_ball, 1e-12) / dof_points) + 2 * n_params_ball
    return aic_ball < aic_osc


def log_decrement_beta(times: np.ndarray, values: np.ndarray, equilibrium: float) -> dict[str, float] | None:
    """Independent damping estimate from same-side extrema (needs ≥3 maxima)."""
    if times.size < 5:
        return None
    smoothed = np.convolve(values, np.ones(3) / 3.0, mode="same")
    maxima: list[tuple[float, float]] = []
    minima: list[tuple[float, float]] = []
    for index in range(1, times.size - 1):
        if smoothed[index] >= smoothed[index - 1] and smoothed[index] > smoothed[index + 1]:
            maxima.append((float(times[index]), float(values[index] - equilibrium)))
        elif smoothed[index] <= smoothed[index - 1] and smoothed[index] < smoothed[index + 1]:
            minima.append((float(times[index]), float(values[index] - equilibrium)))
    estimates: list[float] = []
    for sequence in (maxima, minima):
        amplitudes = [(t, abs(a)) for t, a in sequence if abs(a) > 0.0]
        for (t1, a1), (t2, a2) in zip(amplitudes, amplitudes[1:]):
            delta_t = t2 - t1
            if delta_t <= 0.0 or a1 <= 0.0 or a2 <= 0.0:
                continue
            ratio = a1 / a2
            if ratio <= 0.0 or not math.isfinite(ratio):
                continue
            estimates.append(math.log(ratio) / delta_t)
    if len(estimates) < 2:
        return None
    sane = [e for e in estimates if math.isfinite(e)]
    if len(sane) < 2:
        return None
    beta = float(np.median(sane))
    spread = float(np.std(sane)) / math.sqrt(len(sane))
    if not math.isfinite(beta) or beta < 0.0:
        return None  # overall anti-damping: envelope model does not apply
    return {"beta": beta, "beta_se": spread, "n_intervals": len(sane)}


def damped_oscillator_fit(
    times: Any,
    values: Any,
    *,
    min_cycles: float = _MIN_CYCLES,
) -> dict[str, Any] | None:
    """Fit ``c0 + c1(t−t̄) + e^{−βt}(a·cos ωt + b·sin ωt)`` with uncertainties.

    Returns ``None`` when the series cannot honestly support an oscillation
    claim (too short, no spectral peak, or the oscillatory model does not
    sufficiently beat a plain drift).  See module docstring for method.
    """
    t, y = _clean_series(times, values)
    n = t.size
    if n < _MIN_FIT_POINTS:
        return None
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return None
    f0 = _estimate_frequency(t, y)
    if f0 is None or f0 <= 0.0:
        return None
    period = 1.0 / f0
    if span < min_cycles * period:
        return None
    crossings = _zero_crossings(t, y)
    if crossings < 2:
        return None
    scanned = _grid_search(t, y, f0, span)
    if scanned is None:
        return None
    omega, beta, coefficients, sse = scanned
    t_ref = float(np.mean(t))
    # Variance reduction against a plain linear-drift model (same linear span).
    drift = _solve_linear(t, y, 0.0, 0.0, t_ref)
    if drift is None:
        return None
    sse_drift = drift[1]
    if sse_drift <= 0.0:
        return None  # perfectly linear series: nothing to explain
    improvement = sse / sse_drift
    mean_y = float(np.mean(y))
    sst = float(np.sum((y - mean_y) ** 2))
    r_squared = 1.0 - sse / sst if sst > 0.0 else 0.0
    if improvement > _IMPROVEMENT_RATIO or r_squared < _R2_FLOOR:
        return None
    # Model-competition veto: impacts masquerade as damped oscillations
    # (restitution decay is exponential), but piecewise free-flight quadratics
    # explain them with a far better AIC.  Smooth oscillators survive because
    # a quadratic cannot track sign-changing curvature.
    if _ballistic_beats_oscillator(t, y, sse):
        return None
    standard_errors = _parameter_uncertainty(t, y, coefficients, omega, beta, t_ref, sse)
    c0, c1, a, b = (float(v) for v in coefficients)
    amplitude = math.hypot(a, b)
    phase = math.atan2(b, a)
    sigma_omega = standard_errors["omega"]
    period_se = (2.0 * math.pi / (omega * omega)) * sigma_omega if omega > 0.0 else 0.0
    beta_se = standard_errors["beta"]
    quality_factor = (omega / (2.0 * beta)) if beta > 1e-12 else None
    residual = y - (
        c0 + c1 * (t - t_ref) + np.exp(-beta * t) * (a * np.cos(omega * t) + b * np.sin(omega * t))
    )
    log_dec = log_decrement_beta(t, y, c0)
    return {
        "family": "damped_oscillator",
        "log_decrement": log_dec,
        "n_samples": int(n),
        "duration_s": span,
        "t_ref_s": t_ref,
        "omega_rad_s": omega,
        "omega_se": sigma_omega,
        "period_s": 2.0 * math.pi / omega if omega > 0.0 else math.nan,
        "period_s_se": period_se,
        "frequency_hz": omega / (2.0 * math.pi),
        "envelope_decay_per_s": beta,
        "envelope_decay_se": beta_se,
        "quality_factor": quality_factor,
        "amplitude0": amplitude,
        "amplitude0_se": math.hypot(standard_errors["a"], standard_errors["b"]),
        "phase_rad": phase,
        "equilibrium": c0,
        "linear_drift": c1,
        "residual_rms": float(np.sqrt(np.mean(residual ** 2))) if n else 0.0,
        "r_squared": r_squared,
        "improvement_ratio": improvement,
        "cycles_observed": span / period if period > 0.0 else 0.0,
        "coefficients": {"c0": c0, "c1": c1, "a": a, "b": b},
        "standard_errors": standard_errors,
        "sse": sse,
        "zero_crossings": crossings,
    }


def analytic_kinematics(fit: dict[str, Any], times: Any) -> dict[str, np.ndarray] | None:
    """Noise-free position/velocity/acceleration of a fitted oscillation.

    Velocity and acceleration are *analytic derivatives* of the fit — this is
    what removes the spurious ±10⁵ px/s² spikes that plague numerical second
    derivatives of raw tracks.
    """
    if not isinstance(fit, dict):
        return None
    if fit.get("family") != "damped_oscillator" or fit.get("coefficients") is None:
        # fit_track_models payload: family on the outside, details inside.
        inner = fit.get("fit")
        if (
            isinstance(inner, dict)
            and fit.get("family") == "damped_oscillator"
            and inner.get("coefficients") is not None
        ):
            fit = {**inner, "family": "damped_oscillator"}
        else:
            return None
    coefficients = fit.get("coefficients") or {}
    try:
        c0 = float(coefficients["c0"])
        c1 = float(coefficients["c1"])
        a = float(coefficients["a"])
        b = float(coefficients["b"])
        omega = float(fit["omega_rad_s"])
        beta = float(fit["envelope_decay_per_s"])
        t_ref = float(fit.get("t_ref_s", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    t = np.asarray(times, dtype=np.float64).ravel()
    if t.size == 0:
        return None
    envelope = np.exp(-beta * t)
    cos_t = np.cos(omega * t)
    sin_t = np.sin(omega * t)
    position = c0 + c1 * (t - t_ref) + envelope * (a * cos_t + b * sin_t)
    # d/dt [e^{-βt}·u] = e^{-βt}·(u' − β·u),  u = a·cos ωt + b·sin ωt
    v_cos = -beta * a + omega * b
    v_sin = -omega * a - beta * b
    velocity = c1 + envelope * (v_cos * cos_t + v_sin * sin_t)
    # second derivative with coefficients (ωc2 − βc1, −ωc1 − βc2)
    a_cos = omega * v_sin - beta * v_cos
    a_sin = -omega * v_cos - beta * v_sin
    acceleration = envelope * (a_cos * cos_t + a_sin * sin_t)
    return {"position": position, "velocity": velocity, "acceleration": acceleration}


def small_angle_period(period_s: float, theta0_rad: float) -> float | None:
    """Reduce a measured period to the zero-amplitude limit (elliptic series).

    ``T = T₀·(1 + θ₀²/16 + 11θ₀⁴/3072 + …)`` ⇒ ``T₀ = T/(1 + θ₀²/16 + 11θ₀⁴/3072)``.
    Returns ``None`` outside the trustworthy small-angle regime (θ₀ ≥ 0.6 rad
    ≈ 34°, where the truncated series itself is no longer accurate to ~1 %).
    """
    if not math.isfinite(period_s) or period_s <= 0.0 or not math.isfinite(theta0_rad):
        return None
    theta = abs(theta0_rad)
    if theta >= 0.6:
        return None
    correction = 1.0 + _SMALL_ANGLE_TERMS[0] * theta ** 2 + _SMALL_ANGLE_TERMS[1] * theta ** 4
    return period_s / correction


def pivot_from_trajectory(points: Any, *, min_points: int = 8) -> dict[str, Any] | None:
    """Recover pivot (circle centre) and radius from an arc-shaped trajectory.

    Algebraic (Kåsa) circle fit — the same idea as clicking the pivot in
    Tracker-style tools, but automatic.  Degenerate inputs (too few points,
    near-collinear tracks, fits larger than the frame) return ``None``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < min_points:
        return None
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < min_points:
        return None
    x, y = pts[:, 0], pts[:, 1]
    x_span = float(np.ptp(x))
    y_span = float(np.ptp(y))
    extent = math.hypot(x_span, y_span)
    if extent <= 0.0:
        return None
    # Kåsa: minimise Σ (x² + y² + D·x + E·y + F)².
    design = np.column_stack([x, y, np.ones(x.shape[0])])
    target = -(x ** 2 + y ** 2)
    try:
        solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(solution).all():
        return None
    d, e, f = (float(v) for v in solution)
    cx, cy = -d / 2.0, -e / 2.0
    radius_sq = cx * cx + cy * cy - f
    if radius_sq <= 0.0 or not math.isfinite(radius_sq):
        return None
    radius = math.sqrt(radius_sq)
    distances = np.hypot(x - cx, y - cy)
    rms = float(np.sqrt(np.mean((distances - radius) ** 2)))
    # Reject near-collinear / runaway fits: radius must be comparable to the
    # observed arc, and the fit must be tight relative to the radius.
    if radius > 8.0 * extent or rms > 0.12 * radius:
        return None
    if radius < 0.25 * extent and rms > 0.05 * radius:
        return None
    # Angle from downward vertical (image y down): θ = atan2(dx, dy).
    theta = np.arctan2(x - cx, y - cy)
    theta0 = float(np.max(np.abs(theta - np.median(theta))))
    return {
        "center": [round(cx, 6), round(cy, 6)],
        "radius_px": round(radius, 6),
        "rms_residual_px": round(rms, 6),
        "theta0_rad": theta0,
        "theta0_deg": round(math.degrees(theta0), 3),
        "n_points": int(pts.shape[0]),
    }


def _choose_dominant_axis(
    candidates: list[tuple[str, dict[str, Any]]],
) -> tuple[str, dict[str, Any]]:
    """Pick the axis whose period represents the mechanical cycle.

    Both axes can claim an oscillation with different periods because some
    coordinates are built from the same motion at a harmonic: a pendulum's
    vertical coordinate ``y = L·cos θ`` completes TWO cycles per swing (θ
    passes zero twice).  When the two fitted periods are in a 2:1 relation
    the LONGER one is the fundamental — the system's actual period.  Outside
    a harmonic relation, fall back to the better-supported fit (R²).
    """
    if len(candidates) == 1:
        return candidates[0]
    (name_a, fit_a), (name_b, fit_b) = candidates[0], candidates[1]
    period_a = float(fit_a.get("period_s") or 0.0)
    period_b = float(fit_b.get("period_s") or 0.0)
    if period_a > 0.0 and period_b > 0.0:
        longer, longer_fit, longer_name = (
            (fit_a, fit_a, name_a) if period_a >= period_b else (fit_b, fit_b, name_b)
        )
        shorter = period_b if period_a >= period_b else period_a
        longer_period = max(period_a, period_b)
        if abs(shorter * 2.0 - longer_period) <= 0.10 * longer_period:
            r2_longer = float(longer.get("r_squared") or 0.0)
            r2_other = float((fit_b if period_a >= period_b else fit_a).get("r_squared") or 0.0)
            if r2_longer >= max(0.5, r2_other - 0.25):
                return longer_name, longer_fit
    return max(candidates, key=lambda item: item[1]["r_squared"])


def fit_track_models(
    times: Any,
    xs: Any,
    ys: Any,
    *,
    m_per_px: float | None = None,
    m_per_px_sigma: float | None = None,
) -> dict[str, Any]:
    """Fit the dominant parametric family for a 2-D track (general purpose).

    Tries the damped-oscillator family on both axes and keeps the better
    supported one; a track that fails every gate reports ``family="none"``
    with diagnostics (the caller should trust only its generic kinematics).
    When a metric scale (``m_per_px``) and a valid pivot are available, the
    payload additionally carries ``g = 4π²L/T₀²`` with propagated uncertainty —
    never assuming ``g`` a priori.
    """
    # Joint finite mask so both axes share one time base (a NaN in one axis
    # must not silently drop that axis from model selection).
    raw_t = np.asarray(times, dtype=np.float64).ravel()
    raw_x = np.asarray(xs, dtype=np.float64).ravel()
    raw_y = np.asarray(ys, dtype=np.float64).ravel()
    count = min(raw_t.size, raw_x.size, raw_y.size)
    raw_t, raw_x, raw_y = raw_t[:count], raw_x[:count], raw_y[:count]
    joint = np.isfinite(raw_t) & np.isfinite(raw_x) & np.isfinite(raw_y)
    t, x, y = raw_t[joint], raw_x[joint], raw_y[joint]
    if t.size:
        order = np.argsort(t, kind="stable")
        t, x, y = t[order], x[order], y[order]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "algorithm_version": MOTION_MODEL_ALGORITHM_VERSION,
        "family": "none",
        "axis": None,
        "n_samples": int(t.size),
        "warnings": [],
        "limitations": [
            "parametric families are candidate models; residuals and the raw track should be inspected before concluding a physical law",
            "uncertainties are Gaussian (Gauss–Newton) standard errors from the fit residual and do not cover model misspecification",
        ],
    }
    if t.size < _MIN_FIT_POINTS:
        payload["warnings"].append("fewer than 8 valid samples; no parametric model attempted")
        return payload

    candidates: list[tuple[str, dict[str, Any]]] = []
    for axis_name, series in (("x", x), ("y", y)):
        fit = damped_oscillator_fit(t, series)
        if fit is not None:
            candidates.append((axis_name, fit))
    if not candidates:
        payload["diagnostics"] = {
            "note": "no oscillation claim: series failed spectral/cycle/variance gates",
            "x_reversals": int(_zero_crossings(t, x)) if x.size == t.size else 0,
            "y_reversals": int(_zero_crossings(t, y)) if y.size == t.size else 0,
        }
        return payload
    axis, best = _choose_dominant_axis(candidates)
    payload["family"] = "damped_oscillator"
    payload["axis"] = axis
    payload["fit"] = {key: value for key, value in best.items() if key != "family"}

    # Pivot / length / amplitude-corrected period from the trajectory arc.
    if x.size == t.size and y.size == t.size:
        trajectory = np.column_stack([x, y])
        pivot = pivot_from_trajectory(trajectory)
        if pivot is not None:
            payload["pivot"] = pivot
            theta0 = float(pivot["theta0_rad"])
            t0 = small_angle_period(float(best["period_s"]), theta0)
            if t0 is not None:
                payload["fit"]["period_small_angle_s"] = t0
                payload["fit"]["theta0_used_rad"] = theta0
            elif abs(theta0) >= 0.6:
                payload["warnings"].append(
                    f"release angle ≈ {pivot['theta0_deg']}° exceeds the small-angle regime; "
                    "period reduction to T₀ withheld (elliptic correction beyond implemented series)"
                )
        else:
            payload["warnings"].append("trajectory arc did not support a stable pivot/circle fit")

    # Metric g only when a scale exists — this module never assumes constants.
    gravity = gravity_from_scale(payload, m_per_px, m_per_px_sigma)
    if gravity is not None:
        payload["gravity_from_period"] = gravity
        if payload["fit"].get("period_small_angle_s") is None:
            payload.setdefault("warnings", []).append(
                "g computed from the uncorrected period (small-angle reduction unavailable)"
            )
    return payload


def gravity_from_scale(
    model: dict[str, Any],
    m_per_px: float | None,
    m_per_px_sigma: float | None = None,
) -> dict[str, Any] | None:
    """Late-bind a metric scale to a fitted model → ``g = 4π²L/T₀²`` ± σ.

    Callable any time after the fit (e.g. once a size-prior scale arrives from
    the context stage).  Returns ``None`` without a valid oscillator fit,
    pivot, or positive finite scale — this function never assumes ``g``.
    """
    if not isinstance(model, dict) or model.get("family") != "damped_oscillator":
        return None
    if m_per_px is None or not math.isfinite(m_per_px) or m_per_px <= 0.0:
        return None
    pivot = model.get("pivot")
    fit = model.get("fit") or {}
    if not isinstance(pivot, dict) or not isinstance(fit, dict):
        return None
    t0 = fit.get("period_small_angle_s")
    if t0 is None:
        t0 = fit.get("period_s")
    if not isinstance(t0, (int, float)) or not math.isfinite(t0) or t0 <= 0.0:
        return None
    try:
        radius_px = float(pivot["radius_px"])
    except (KeyError, TypeError, ValueError):
        return None
    length_m = radius_px * m_per_px
    if not math.isfinite(length_m) or length_m <= 0.0:
        return None
    length_sigma = abs(m_per_px_sigma or 0.0) * radius_px
    g_value = 4.0 * math.pi ** 2 * length_m / (t0 * t0)
    t_se = float(fit.get("period_s_se") or 0.0)
    rel_length = (length_sigma / length_m) if length_m > 0 else 0.0
    rel_t = (t_se / t0) if t0 > 0 else 0.0
    g_sigma = abs(g_value) * math.sqrt(rel_length ** 2 + (2.0 * rel_t) ** 2)
    return {
        "value": g_value,
        "sigma": g_sigma,
        "unit": "m/s²",
        "length_m": length_m,
        "length_sigma_m": length_sigma,
        "period_used_s": t0,
        "period_reduced_to_small_angle": fit.get("period_small_angle_s") is not None,
        "basis": "g = 4π²L/T₀² from the fitted period and pivot radius",
        "assumptions": [
            "metric scale (calibration or standard-object size prior) applies to the oscillation plane",
            "pivot radius approximates the oscillation length to the centre of mass",
        ],
    }
