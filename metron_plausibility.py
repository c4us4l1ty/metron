"""Log-space plausibility checks for derived physical quantities.

The observation -> world-model pipeline can only be as metric as its
calibration and time base.  ``log10_divergence`` measures how far a derived
value sits from a known physical reference on a logarithmic scale — the
multiplicative distance that dominates real-world comparisons:

* ``0.0`` — indistinguishable from the reference (same order of magnitude)
* ``1.0`` — one order of magnitude off (10x)
* ``2.0`` — two orders of magnitude off (100x)

Driving this divergence toward zero is achievable for the *systematic*
causes (image units instead of metres, frame-index time bases, wrong fps,
bad scale references); the residual after those are fixed is the honest
measurement noise floor.  ``assess_gravity`` combines the divergence with
those systematic causes so results report **why** they disagree with the
real world instead of silently shipping an implausible number.
"""

from __future__ import annotations

import math
from typing import Any

GRAVITY_REFERENCE_M_S2 = 9.80665
"""Standard surface gravity (m/s^2) used as the plausibility reference."""

#: Below this |log10 ratio| (~2x) an estimate counts as plausible.
DIVERGENCE_WARN_DEX = 0.30
#: At or above this |log10 ratio| (10x) the estimate is off by an order of magnitude.
DIVERGENCE_ORDER_DEX = 1.0


def _normalize_unit(unit: Any) -> str:
    return str(unit or "").strip().lower().replace("²", "^2").replace(" ", "")


def is_metric_acceleration_unit(unit: Any) -> bool:
    """True for SI acceleration units (``m/s^2`` and spelling variants)."""
    text = _normalize_unit(unit)
    return text.startswith("m/") and "s^2" in text


def log10_divergence(value: Any, reference: Any) -> float | None:
    """Absolute log10 ratio between ``value`` and ``reference``.

    Returns ``None`` when either input is missing, non-finite, or
    non-positive (a zero/negative physical magnitude is not comparable on a
    log scale and must not be silently coerced).
    """
    try:
        first = float(value)
        second = float(reference)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(first) and math.isfinite(second)):
        return None
    if first <= 0.0 or second <= 0.0:
        return None
    return abs(math.log10(first / second))


def assess_gravity(
    value: Any,
    *,
    unit: Any = None,
    reference_m_s2: float = GRAVITY_REFERENCE_M_S2,
) -> dict[str, Any]:
    """Compare a fitted gravity magnitude with a physical reference.

    Statuses:

    * ``not_available`` — no value to assess.
    * ``uncalibrated_units`` — the fit is in image units (e.g. ``px/s^2``);
      a numeric ratio to m/s^2 would be meaningless, so divergence is
      ``None`` and the remediation names the missing calibration.
    * ``plausible`` / ``divergent`` / ``orders_of_magnitude`` — metric fit
      with |log10 divergence| below ``DIVERGENCE_WARN_DEX``, below
      ``DIVERGENCE_ORDER_DEX``, or at/above it.
    """
    base: dict[str, Any] = {
        "reference": "earth_surface_gravity",
        "reference_value": reference_m_s2,
        "reference_unit": "m/s²",
        "log10_divergence": None,
        "ratio": None,
        "likely_causes": [],
        "remediation": "",
    }
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = math.nan
    if not math.isfinite(numeric) or numeric <= 0.0:
        base["status"] = "not_available"
        base["remediation"] = "no positive fitted gravity value was produced"
        return base
    if not is_metric_acceleration_unit(unit):
        base["status"] = "uncalibrated_units"
        base["likely_causes"] = [
            "missing spatial calibration: the fit is in image units, so the "
            "ratio to 9.8 m/s² is undefined (this is the classic "
            "orders-of-magnitude gap between an app result and real data)",
            "time base: acceleration scales with 1/dt² — frame indices "
            "mislabelled as seconds inflate every acceleration by fps²",
        ]
        base["remediation"] = (
            "supply a scale reference (calibration.reference_px/reference_m) "
            "and confirm timestamps are seconds (frame index ÷ fps); once "
            "metric, log10_divergence should land below "
            f"{DIVERGENCE_WARN_DEX} (~2x) for clean free-flight video"
        )
        return base
    divergence = log10_divergence(numeric, reference_m_s2)
    base["log10_divergence"] = round(divergence, 3) if divergence is not None else None
    base["ratio"] = round(numeric / reference_m_s2, 3) if reference_m_s2 else None
    if divergence is None:
        base["status"] = "not_available"
        base["remediation"] = "value is not comparable to the reference on a log scale"
        return base
    if divergence < DIVERGENCE_WARN_DEX:
        base["status"] = "plausible"
        base["remediation"] = (
            f"within {DIVERGENCE_WARN_DEX} dex (~2x) of the reference; "
            "residual divergence is the honest measurement-noise floor"
        )
        return base
    base["status"] = (
        "orders_of_magnitude" if divergence >= DIVERGENCE_ORDER_DEX else "divergent"
    )
    base["likely_causes"] = [
        "wrong scale reference: fitted g scales linearly with meters_per_pixel",
        "wrong time base: fitted g scales with 1/fps² (a 30 fps clip read as "
        "1 fps inflates g by 900x — two orders of magnitude)",
        "the arcs are not clean free-flight (hands, drag, spin, or a moving camera)",
        "perspective distortion or rolling shutter bending the parabola",
    ]
    base["remediation"] = (
        "re-check the scale reference length and the video fps/time base first "
        "(they dominate), then re-run; if both are correct, inspect the fitted "
        "arcs — the motion itself is not ballistic"
    )
    return base


def gravity_divergence_warnings(assessment: dict[str, Any]) -> list[str]:
    """Human-readable warnings derived from an :func:`assess_gravity` report.

    Empty for ``plausible`` / ``not_available`` so routine runs stay quiet;
    uncalibrated and divergent fits are called out with the dominant
    systematic causes instead of leaving the user to guess why the app
    disagrees with real-world data by orders of magnitude.
    """
    status = str(assessment.get("status") or "")
    if status in {"divergent", "orders_of_magnitude"}:
        dex = assessment.get("log10_divergence")
        ratio = assessment.get("ratio")
        causes = "; ".join(assessment.get("likely_causes") or [])
        return [
            "gravity plausibility: "
            f"log10 divergence {dex:.2f} (~{ratio:.0f}x) from {GRAVITY_REFERENCE_M_S2:.2f} m/s² "
            f"({status.replace('_', ' ')}); likely causes: {causes}; "
            f"{assessment.get('remediation', '')}"
        ]
    if status == "uncalibrated_units":
        return [
            "gravity is reported in image units (px/s²), not m/s² — the gap "
            f"vs real-world {GRAVITY_REFERENCE_M_S2:.2f} m/s² is dominated by "
            "missing scale calibration and the time base; "
            f"{assessment.get('remediation', '')}"
        ]
    return []


__all__ = [
    "DIVERGENCE_ORDER_DEX",
    "DIVERGENCE_WARN_DEX",
    "GRAVITY_REFERENCE_M_S2",
    "assess_gravity",
    "gravity_divergence_warnings",
    "is_metric_acceleration_unit",
    "log10_divergence",
]
