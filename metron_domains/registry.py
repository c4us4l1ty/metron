"""Registry and dispatcher for Metron scientific domain modules."""

from __future__ import annotations

import uuid
from typing import Any

from . import astronomy, biology, chemistry, earth, materials, neuroscience, physics
from .base import DomainError, validate_domain_result

OPERATIONS: dict[str, dict[str, dict[str, Any]]] = {
    "chemistry": {
        "spectrum": {
            "function": chemistry.analyze_spectrum,
            "description": "Peak detection, isolated-Gaussian fitting, peak centers/heights/FWHM/area from a 1D spectrum.",
            "input_columns": "wavelength_nm/absorbance (or x/y); parameters: baseline_correction, min_prominence_fraction, max_peaks, min_peak_distance, confidence_level",
        },
        "calibration": {
            "function": chemistry.analyze_calibration,
            "description": "Linear Beer-Lambert-style calibration with Student-t intervals and optional inverse prediction.",
            "input_columns": "concentration/absorbance (or x/y); parameters: absorbance (optional unknown), confidence_level",
        },
    },
    "biology": {
        "growth": {
            "function": biology.analyze_growth,
            "description": "Exponential growth rate and doubling time from a log-linear fit with intervals.",
            "input_columns": "time_min/time_s/od600/fluorescence (or x/y); parameters: confidence_level",
        },
        "michaelis_menten": {
            "function": biology.analyze_michaelis_menten,
            "description": "Michaelis-Menten Vmax/Km via Levenberg-Marquardt nonlinear least squares with Jacobian covariance intervals.",
            "input_columns": "substrate/velocity (or x/y); parameters: confidence_level",
        },
    },
    "physics": {
        "decay": {
            "function": physics.analyze_decay,
            "description": "Single-exponential decay rate and half-life with Student-t intervals.",
            "input_columns": "time_s/value (or x/y); parameters: confidence_level",
        },
        "oscillation": {
            "function": physics.analyze_oscillation,
            "description": "Oscillation period/frequency via golden-section-refined sinusoid periodogram with curvature intervals plus log-decrement damping and peak events.",
            "input_columns": "time_s/displacement (or x/y); parameters: smooth_window, min_peak_fraction, min_period, max_period, frequency_grid, confidence_level",
        },
        "diffusion": {
            "function": physics.analyze_diffusion,
            "description": "MSD power-law fit (MSD = K * lag^alpha) for diffusion coefficient and anomalous exponent with intervals.",
            "input_columns": "lag_time_s/msd (or x/y); parameters: dimension, confidence_level",
        },
    },
    "astronomy": {
        "periodicity": {
            "function": astronomy.analyze_periodicity,
            "description": "Dominant sinusoidal period/frequency for unevenly sampled time series with residual-bootstrap intervals.",
            "input_columns": "time_days/flux (or x/y); parameters: min_period, max_period, frequency_grid, bootstrap_samples, seed, confidence_level",
        },
    },
    "materials": {
        "stress_strain": {
            "function": materials.analyze_stress_strain,
            "description": "Linear elastic modulus (slope) and intercept from a stress-strain window with intervals.",
            "input_columns": "strain/stress (or x/y); parameters: strain_min, strain_max, confidence_level",
        },
    },
    "earth": {
        "seasonal_trend": {
            "function": earth.analyze_seasonal_trend,
            "description": "Linear trend plus fixed-period sinusoidal seasonal component with OLS Student-t/delta-method intervals.",
            "input_columns": "time_year/year/time_days/value/co2/temperature (or x/y); parameters: period, confidence_level",
        },
    },
    "neuroscience": {
        "spike_rate": {
            "function": neuroscience.analyze_spike_rate,
            "description": "Robust MAD threshold upward-crossing spike detection with Poisson-approximate firing rate and inter-spike-interval statistics.",
            "input_columns": "time_s/time_ms/voltage/fluorescence (or x/y); parameters: threshold, threshold_sigma, min_interval_s, time_unit, confidence_level",
        },
    },
    "mechanics": {
        "video_kinematics": {
            "function": None,
            "description": "Video observation-to-motion reconstruction, bounce hypotheses, arcs, and derived mechanics estimates (existing pipeline/API).",
            "input_columns": "Use /v1/analyses with CSV/observations/video, or the Video Lab endpoints (/v1/lab/jobs)",
            "api": ["/v1/analyses", "/v1/lab/jobs", "/v1/lab/context"],
        },
    },
}


def describe_domains() -> list[dict[str, Any]]:
    domains: list[dict[str, Any]] = []
    for name, operations in OPERATIONS.items():
        domains.append({
            "domain": name,
            "operations": [
                {
                    "operation": operation,
                    "description": spec["description"],
                    "input_columns": spec["input_columns"],
                    "dispatchable": spec["function"] is not None,
                    **({"api": spec["api"]} if "api" in spec else {}),
                }
                for operation, spec in operations.items()
            ],
        })
    return domains


def analyze_domain(
    domain: str,
    operation: str,
    *,
    input_spec: Any,
    parameters: dict[str, Any] | None = None,
    analysis_id: str | None = None,
) -> dict[str, Any]:
    """Run a registered domain operation and return a validated domain result."""
    if not isinstance(domain, str) or domain not in OPERATIONS:
        raise DomainError(f"unknown domain {domain!r}; available: {', '.join(OPERATIONS)}")
    if not isinstance(operation, str) or operation not in OPERATIONS[domain]:
        available = ", ".join(OPERATIONS[domain])
        raise DomainError(f"unknown operation {operation!r} for {domain}; available: {available}")
    spec = OPERATIONS[domain][operation]
    function = spec["function"]
    if function is None:
        raise DomainError(
            f"{domain}.{operation} is served by the video/mechanics API endpoints "
            f"{', '.join(spec.get('api', []))}"
        )
    identifier = str(analysis_id or uuid.uuid4().hex)
    if not identifier.strip():
        raise DomainError("analysis_id cannot be empty")
    try:
        result = function(input_spec, analysis_id=identifier, parameters=parameters or {})
    except DomainError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError) as error:
        raise DomainError(
            f"invalid input or parameter for {domain}.{operation}: {error}"
        ) from error
    validate_domain_result(result)
    return result


__all__ = ["OPERATIONS", "analyze_domain", "describe_domains"]
