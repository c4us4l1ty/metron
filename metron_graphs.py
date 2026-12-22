"""Versioned graph recipes for scientific observation results.

The vision model is only allowed to choose *recipe identifiers* from a fixed
catalog (or a coarse graph profile).  Every numeric point in a graph is then
computed deterministically on the CPU by this module from the tracked series,
measurements and domain models.  This keeps the AI lightweight and avoids
hallucinated curves: the model selects what to show, Metron computes it.

Graph objects are plain JSON:

``{"schema_version": 1, "recipe_id": "velocity_time", "title": ...,
"x_label": ..., "x_unit": ..., "y_label": ..., "y_unit": ...,
"x_scale": "linear"|"log", "y_scale": "linear"|"log",
"kind": "line"|"scatter"|"histogram",
"series": [{"id": ..., "label": ..., "unit": ..., "points": [[x, y], ...]}],
"markers": [{"x": ..., "label": ...}], "status": "computed"|"indeterminate",
"notes": [...], "limitations": [...], "recommended": bool, ...}``
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

GRAPH_SCHEMA_VERSION = 1
GRAPH_ALGORITHM_VERSION = "metron_graphs.v1"
GRAPH_CATALOG_VERSION = 1
MAX_POINTS_PER_SERIES = 4000

GRAPH_PROFILES: dict[str, dict[str, Any]] = {
    "newtonian_mechanics": {
        "label": "Newtonian mechanics",
        "description": "Kinematics of a macroscopic moving object: x-t, v-t, a-t, v-s, a-s, phase portrait and energy/momentum when supported.",
        "default_recipes": [
            "position_time",
            "velocity_time",
            "acceleration_time",
            "velocity_vs_s",
            "acceleration_vs_s",
            "speed_vs_path",
            "acceleration_vs_path",
            "phase_portrait",
            "specific_kinetic_energy_time",
            "energy_time",
            "momentum_time",
            "kinematics_fit_residuals",
        ],
    },
    "oscillator_mechanics": {
        "label": "Oscillatory mechanics",
        "description": "Periodic/oscillatory motion (pendulum, spring, oscillator): position, velocity, acceleration, phase portrait and sinusoid overlay.",
        "default_recipes": [
            "position_time",
            "velocity_time",
            "acceleration_time",
            "phase_portrait",
            "velocity_vs_s",
            "acceleration_vs_s",
            "specific_kinetic_energy_time",
            "energy_time",
            "oscillation_fit",
        ],
    },
    "growth_biology": {
        "label": "Growth / biology",
        "description": "Biological growth curves: segmented area or size over time, growth rate, log-linear growth and colour changes.",
        "default_recipes": [
            "growth_curve",
            "growth_rate_time",
            "log_growth_time",
            "size_time",
            "colour_time",
        ],
    },
    "colour_chemistry": {
        "label": "Colour / chemistry kinetics",
        "description": "Colour change over time: RGB channels, ΔE, Lab chromaticity trajectory and brightness.",
        "default_recipes": [
            "colour_channels_time",
            "colour_delta_e_time",
            "chromaticity_ab",
            "brightness_time",
        ],
    },
    "particle_tracking": {
        "label": "Particle tracking / microscopy",
        "description": "Particle tracking analytics: log-log MSD vs lag time, speed distribution, track map and tracked particle count.",
        "default_recipes": [
            "msd_loglog",
            "speed_distribution",
            "particle_tracks_xy",
            "particle_count_time",
        ],
    },
    "photometry_astronomy": {
        "label": "Photometry / astronomy",
        "description": "Aperture light curves, normalized flux, raw/background signal and period-folded light curve when a period is resolved.",
        "default_recipes": [
            "light_curve",
            "period_folded_light_curve",
            "normalized_light_curve",
            "raw_background_time",
        ],
    },
    "generic_observation": {
        "label": "Generic observation",
        "description": "Fallback overview plots when the observation type is uncertain.",
        "default_recipes": ["position_time"],
    },
}

GRAPH_RECIPES: dict[str, dict[str, Any]] = {
    "position_time": {
        "title": "Position–time (x–t, y–t)",
        "short_label": "x–t",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "position",
        "description": "Tracked object position components versus time.",
    },
    "velocity_time": {
        "title": "Velocity–time (v–t)",
        "short_label": "v–t",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "velocity",
        "description": "Horizontal/vertical velocity components and speed versus time.",
    },
    "acceleration_time": {
        "title": "Acceleration–time (a–t)",
        "short_label": "a–t",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "acceleration",
        "description": "Horizontal/vertical acceleration components and magnitude versus time.",
    },
    "velocity_vs_s": {
        "title": "Velocity–displacement (v–s)",
        "short_label": "v–s",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "displacement s",
        "y_label": "velocity",
        "description": "Signed velocity component versus signed displacement s along the dominant motion axis.",
    },
    "acceleration_vs_s": {
        "title": "Acceleration–displacement (a–s)",
        "short_label": "a–s",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "displacement s",
        "y_label": "acceleration",
        "description": "Signed acceleration component versus signed displacement s along the dominant motion axis.",
    },
    "speed_vs_path": {
        "title": "Speed–path length (v–s path)",
        "short_label": "v–s path",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "path length s",
        "y_label": "speed",
        "description": "Speed magnitude versus cumulative path length along the trajectory.",
    },
    "acceleration_vs_path": {
        "title": "Acceleration–path length (a–s path)",
        "short_label": "a–s path",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "path length s",
        "y_label": "acceleration",
        "description": "Acceleration magnitude versus cumulative path length along the trajectory.",
    },
    "phase_portrait": {
        "title": "Phase portrait (v vs position)",
        "short_label": "phase",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "position",
        "y_label": "velocity",
        "description": "Parametric velocity–position phase portrait (x vs v_x and y vs v_y).",
    },
    "specific_kinetic_energy_time": {
        "title": "Specific kinetic energy–time (v²/2–t)",
        "short_label": "½v²–t",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "specific kinetic energy",
        "description": "Kinetic energy per unit mass, v²/2, independent of unknown mass.",
    },
    "energy_time": {
        "title": "Kinetic energy–time (E_k–t)",
        "short_label": "E_k–t",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "kinetic energy",
        "description": "Translational kinetic energy versus time; requires a user-supplied mass.",
    },
    "momentum_time": {
        "title": "Momentum–time (p–t)",
        "short_label": "p–t",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "momentum",
        "description": "Momentum components and magnitude versus time; requires a user-supplied mass.",
    },
    "kinematics_fit_residuals": {
        "title": "Ballistic fit residuals",
        "short_label": "fit residual",
        "profile": "newtonian_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "y residual",
        "description": "Residuals of per-arc quadratic ballistic fits in y(t); random scatter near zero supports constant acceleration.",
    },
    "oscillation_fit": {
        "title": "Oscillation fit",
        "short_label": "osc fit",
        "profile": "oscillator_mechanics",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "position",
        "description": "Tracked coordinate with harmonic sinusoid fit at the detected dominant period.",
    },
    "growth_curve": {
        "title": "Growth curve (area–time)",
        "short_label": "growth",
        "profile": "growth_biology",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "area",
        "description": "Segmented object area over time with exponential fit when supported.",
    },
    "growth_rate_time": {
        "title": "Growth rate–time (dA/dt)",
        "short_label": "dA/dt",
        "profile": "growth_biology",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "area rate",
        "description": "Local derivative of segmented area versus time.",
    },
    "log_growth_time": {
        "title": "Log growth (ln area–time)",
        "short_label": "ln A–t",
        "profile": "growth_biology",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "log area",
        "description": "Natural log of area versus time with log-linear fit.",
    },
    "size_time": {
        "title": "Bounding size–time",
        "short_label": "size–t",
        "profile": "growth_biology",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "width / height",
        "description": "Tracked object width and height versus time.",
    },
    "area_time": {
        "title": "Area–time",
        "short_label": "A–t",
        "profile": "growth_biology",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "area",
        "description": "Segmented object area versus time.",
    },
    "colour_time": {
        "title": "Mean colour–time",
        "short_label": "RGB–t",
        "profile": "growth_biology",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "mean colour",
        "description": "Mean red, green and blue channel values over time.",
    },
    "colour_channels_time": {
        "title": "Colour channels–time",
        "short_label": "RGB–t",
        "profile": "colour_chemistry",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "mean colour",
        "description": "Mean red, green and blue channel values over time.",
    },
    "colour_delta_e_time": {
        "title": "Colour change ΔE–time",
        "short_label": "ΔE–t",
        "profile": "colour_chemistry",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "colour distance",
        "description": "CIE76 colour distance from the first frame versus time.",
    },
    "chromaticity_ab": {
        "title": "Chromaticity trajectory (Lab a*–b*)",
        "short_label": "a*–b*",
        "profile": "colour_chemistry",
        "kind": "line",
        "x_label": "Lab a*",
        "y_label": "Lab b*",
        "description": "Parametric trajectory in CIELAB chromaticity space.",
    },
    "brightness_time": {
        "title": "Brightness–time",
        "short_label": "V–t",
        "profile": "colour_chemistry",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "brightness",
        "description": "Mean HSV value channel over time.",
    },
    "msd_loglog": {
        "title": "Mean squared displacement (log–log)",
        "short_label": "MSD",
        "profile": "particle_tracking",
        "kind": "line",
        "x_label": "lag time τ",
        "x_unit": "s",
        "y_label": "MSD",
        "description": "Ensemble mean squared displacement versus lag time on log axes.",
    },
    "particle_tracks_xy": {
        "title": "Particle tracks (x–y)",
        "short_label": "tracks",
        "profile": "particle_tracking",
        "kind": "line",
        "x_label": "x position",
        "x_unit": "px",
        "y_label": "y position",
        "y_unit": "px",
        "description": "Tracked particle paths in image coordinates (y increases downward).",
    },
    "speed_distribution": {
        "title": "Track speed distribution",
        "short_label": "speed hist",
        "profile": "particle_tracking",
        "kind": "histogram",
        "x_label": "speed",
        "y_label": "tracks",
        "y_unit": "tracks",
        "description": "Histogram of mean track speeds.",
    },
    "particle_count_time": {
        "title": "Tracked particles–time",
        "short_label": "N–t",
        "profile": "particle_tracking",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "tracked particles",
        "y_unit": "tracks",
        "description": "Number of active particle tracks observed per frame timestamp.",
    },
    "light_curve": {
        "title": "Light curve (flux–time)",
        "short_label": "light curve",
        "profile": "photometry_astronomy",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "flux",
        "description": "Background-subtracted aperture flux over time with sinusoid fit if detected.",
    },
    "normalized_light_curve": {
        "title": "Normalized light curve (F/mean)",
        "short_label": "norm flux",
        "profile": "photometry_astronomy",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "relative flux",
        "y_unit": "ratio",
        "description": "Background-subtracted flux divided by its mean.",
    },
    "raw_background_time": {
        "title": "Raw aperture and background",
        "short_label": "raw/background",
        "profile": "photometry_astronomy",
        "kind": "line",
        "x_label": "time",
        "x_unit": "s",
        "y_label": "brightness",
        "description": "Raw aperture mean and surrounding annulus background over time.",
    },
    "period_folded_light_curve": {
        "title": "Phase-folded light curve",
        "short_label": "phase fold",
        "profile": "photometry_astronomy",
        "kind": "scatter",
        "x_label": "phase",
        "x_unit": "cycles",
        "y_label": "flux",
        "description": "Aperture flux folded modulo the detected dominant period.",
    },
    "domain_series": {
        "title": "Input series and model",
        "short_label": "series",
        "profile": "domain_analysis",
        "kind": "line",
        "x_label": "x",
        "y_label": "y",
        "description": "Domain analysis input observations with fitted model overlay where available.",
    },
}

# Recipe IDs a vision model may request.  Kept deliberately small and stable.
ALLOWED_GRAPH_RECIPE_IDS: tuple[str, ...] = tuple(
    recipe_id for recipe_id in GRAPH_RECIPES if recipe_id != "domain_series"
)
ALLOWED_GRAPH_PROFILE_IDS: tuple[str, ...] = tuple(
    profile_id for profile_id in GRAPH_PROFILES if profile_id != "domain_analysis"
)

_PROFILE_MODE_MAP = {
    "motion": "newtonian_mechanics",
    "growth": "growth_biology",
    "color": "colour_chemistry",
    "particles": "particle_tracking",
    "photometry": "photometry_astronomy",
}


def graph_recipe_summary() -> dict[str, Any]:
    """Compact catalog for prompts and docs."""
    return {
        "catalog_version": GRAPH_CATALOG_VERSION,
        "profiles": {
            profile_id: {
                "label": profile["label"],
                "recipes": list(profile["default_recipes"]),
            }
            for profile_id, profile in GRAPH_PROFILES.items()
        },
        "recipes": {
            recipe_id: {
                "title": recipe["title"],
                "short_label": recipe["short_label"],
                "description": recipe["description"],
            }
            for recipe_id, recipe in GRAPH_RECIPES.items()
        },
    }


def validate_graph_profile(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    if candidate in ALLOWED_GRAPH_PROFILE_IDS:
        return candidate
    return None


def validate_graph_recipes(values: Any, *, limit: int = 12) -> list[str]:
    if not isinstance(values, (list, tuple)):
        return []
    result: list[str] = []
    for item in values:
        if not isinstance(item, str):
            continue
        candidate = item.strip().lower().replace("-", "_")
        if candidate in ALLOWED_GRAPH_RECIPE_IDS and candidate not in result:
            result.append(candidate)
        if len(result) >= limit:
            break
    return result


def recipes_for_profile(profile_id: str) -> list[str]:
    profile = GRAPH_PROFILES.get(profile_id)
    if not profile:
        return []
    return [recipe for recipe in profile["default_recipes"] if recipe in GRAPH_RECIPES]


def local_graph_selection(context: dict[str, Any]) -> dict[str, Any]:
    """Choose a graph profile and recipes deterministically from context.

    Used both before/without a vision model and as validation fallback.
    """
    mode = str(context.get("suggested_mode") or "motion").lower()
    content_type = str(context.get("content_type") or "").lower()
    operation = str(context.get("suggested_operation") or "").lower()
    if mode == "motion" and (operation == "oscillation" or "pendulum" in content_type or "oscillat" in content_type):
        profile_id = "oscillator_mechanics"
    elif mode in _PROFILE_MODE_MAP:
        profile_id = _PROFILE_MODE_MAP[mode]
    else:
        profile_id = "generic_observation"
    recipes = recipes_for_profile(profile_id)
    return {
        "graph_profile": profile_id,
        "suggested_graphs": recipes,
        "graph_selection_source": "local_heuristics",
        "graph_rationale": (
            f"local context ({content_type or mode}) maps to graph profile "
            f"{profile_id}; recipes computed deterministically by the app"
        ),
    }


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _clean_points(points: Any, limit: int = MAX_POINTS_PER_SERIES) -> list[list[float]]:
    cleaned: list[list[float]] = []
    if not isinstance(points, (list, tuple)):
        return cleaned
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        x = _finite_number(item[0])
        y = _finite_number(item[1])
        if x is None or y is None:
            continue
        cleaned.append([round(x, 8), round(y, 8)])
    if len(cleaned) > limit:
        stride = max(1, int(math.ceil(len(cleaned) / limit)))
        cleaned = cleaned[::stride]
    return cleaned


def _series_entry(
    series_id: str,
    label: str,
    unit: str,
    points: Any,
    *,
    role: str = "data",
) -> dict[str, Any]:
    return {
        "id": series_id,
        "label": label,
        "unit": unit,
        "role": role,
        "points": _clean_points(points),
    }


def _make_graph(
    recipe_id: str,
    *,
    series: list[dict[str, Any]] | None = None,
    status: str = "computed",
    notes: list[str] | None = None,
    limitations: list[str] | None = None,
    markers: list[dict[str, Any]] | None = None,
    x_label: str | None = None,
    x_unit: str | None = None,
    y_label: str | None = None,
    y_unit: str | None = None,
    x_scale: str = "linear",
    y_scale: str = "linear",
    kind: str | None = None,
    selected_by: str = "local_heuristics",
    recommended: bool = False,
    title: str | None = None,
    short_label: str | None = None,
) -> dict[str, Any]:
    meta = GRAPH_RECIPES[recipe_id]
    resolved_series = [entry for entry in (series or []) if entry.get("points")]
    if status == "computed" and not resolved_series:
        status = "indeterminate"
        notes = list(notes or []) + ["no finite data points were available to draw this graph"]
    clean_markers = []
    for marker in markers or []:
        x = _finite_number(marker.get("x") if isinstance(marker, dict) else None)
        if x is None:
            continue
        clean_markers.append({
            "x": round(x, 6),
            "label": str(marker.get("label") or "")[:80] if isinstance(marker, dict) else "",
        })
    x_unit_resolved = x_unit if x_unit is not None else str(meta.get("x_unit") or "")
    y_unit_resolved = y_unit if y_unit is not None else (
        resolved_series[0]["unit"] if resolved_series else str(meta.get("y_unit") or "")
    )
    return {
        "schema_version": GRAPH_SCHEMA_VERSION,
        "recipe_id": recipe_id,
        "title": title or meta["title"],
        "short_label": short_label or meta["short_label"],
        "profile": meta["profile"],
        "kind": kind or meta["kind"],
        "x_label": x_label or meta["x_label"],
        "x_unit": x_unit_resolved,
        "y_label": y_label or meta["y_label"],
        "y_unit": y_unit_resolved,
        "x_scale": x_scale,
        "y_scale": y_scale,
        "series": resolved_series,
        "markers": clean_markers,
        "status": status,
        "notes": list(dict.fromkeys(str(item) for item in (notes or []))),
        "limitations": list(dict.fromkeys(str(item) for item in (limitations or []))),
        "selected_by": selected_by,
        "recommended": bool(recommended),
        "computed_by": "metron_graphs",
        "algorithm_version": GRAPH_ALGORITHM_VERSION,
        "catalog_version": GRAPH_CATALOG_VERSION,
    }


def _indeterminate_graph(recipe_id: str, reason: str, *, selected_by: str, recommended: bool) -> dict[str, Any]:
    return _make_graph(
        recipe_id,
        series=[],
        status="indeterminate",
        notes=[reason],
        limitations=[reason],
        selected_by=selected_by,
        recommended=recommended,
    )


def _series_map(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for item in result.get("series") or []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            mapping[item["id"]] = item
    return mapping


def _time_points(series: dict[str, Any] | None) -> list[list[float]]:
    if not series:
        return []
    return _clean_points(series.get("points"))

def _align_time_values(
    left: dict[str, Any] | None,
    right: dict[str, Any] | None,
) -> list[tuple[float, float, float]]:
    """Align two ``[t, value]`` series on matching timestamps."""
    if not left or not right:
        return []
    right_points = _clean_points(right.get("points"), limit=MAX_POINTS_PER_SERIES * 2)
    if not right_points:
        return []
    right_map = {round(point[0], 6): point[1] for point in right_points}
    aligned: list[tuple[float, float, float]] = []
    for point in _clean_points(left.get("points"), limit=MAX_POINTS_PER_SERIES * 2):
        value = right_map.get(round(point[0], 6))
        if value is not None:
            aligned.append((point[0], point[1], value))
    return aligned


def _derivative(times: np.ndarray, values: np.ndarray, half_window: int = 2) -> np.ndarray:
    count = len(times)
    result = np.zeros(count, dtype=np.float64)
    if count < 2:
        return result
    for index in range(count):
        low = max(0, index - half_window)
        high = min(count, index + half_window + 1)
        if high - low < 3:
            left = max(0, index - 1)
            right = min(count - 1, index + 1)
            dt = float(times[right] - times[left])
            result[index] = float(values[right] - values[left]) / dt if dt > 0 else 0.0
            continue
        dt = times[low:high] - times[index]
        if np.ptp(dt) <= 0.0:
            continue
        design = np.column_stack([np.ones_like(dt), dt, dt * dt])
        try:
            coefficients, *_ = np.linalg.lstsq(design, values[low:high], rcond=None)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(coefficients).all():
            result[index] = float(coefficients[1])
    return result


def _length_unit(result: dict[str, Any]) -> str:
    provenance = result.get("provenance") if isinstance(result.get("provenance"), dict) else {}
    unit = provenance.get("length_unit")
    if unit in ("m", "px"):
        return str(unit)
    # fall back to a position series unit
    for series in result.get("series") or []:
        if isinstance(series, dict) and series.get("id") in ("position_x", "position_y"):
            unit = series.get("unit")
            if unit in ("m", "px"):
                return str(unit)
    calibration = provenance.get("calibration")
    return "m" if calibration else "px"


def _markers_from_events(result: dict[str, Any]) -> list[dict[str, Any]]:
    markers: list[dict[str, Any]] = []
    counters: dict[str, int] = {}
    for event in result.get("events") or []:
        if not isinstance(event, dict):
            continue
        time_value = _finite_number(event.get("time_s"))
        if time_value is None:
            continue
        event_type = str(event.get("type") or "event").replace("_", " ")
        counters[event_type] = counters.get(event_type, 0) + 1
        label = f"{event_type} {counters[event_type]}"
        markers.append({"x": time_value, "label": label})
    return markers


def _motion_model_info(result: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    model = result.get("motion_model")
    if not isinstance(model, dict):
        return [], [], None
    arcs = [arc for arc in (model.get("arc_fits") or []) if isinstance(arc, dict)]
    overlay_arcs = [
        arc for arc in arcs
        if float(arc.get("r_squared_y", 0.0) or 0.0) >= 0.75
        and float(arc.get("duration_s", 0.0) or 0.0) >= 0.12
    ][:3]
    gravity = model.get("gravity_fit") if isinstance(model.get("gravity_fit"), dict) else None
    return arcs, overlay_arcs, gravity


def _gravity_note(gravity: dict[str, Any] | None) -> list[str]:
    if not gravity or gravity.get("value") is None:
        return []
    try:
        value = float(gravity["value"])
        arc_count = int(gravity.get("arc_count") or 0)
        r2 = gravity.get("r_squared_median")
    except (TypeError, ValueError):
        return []
    text = (
        f"free-flight arc fits: |a| = {value:.4g} {gravity.get('unit', '')} from {arc_count} arc(s)"
        + (f"; median quadratic R² = {float(r2):.3f}" if r2 is not None else "")
        + " (image y downward; magnitude reported)"
    )
    return [text]


def _marker_positions_on_axis(
    times_values: list[tuple[float, float]],
    time_markers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not times_values or not time_markers:
        return []
    times = np.asarray([item[0] for item in times_values], dtype=np.float64)
    values = np.asarray([item[1] for item in times_values], dtype=np.float64)
    out: list[dict[str, Any]] = []
    for marker in time_markers:
        target = _finite_number(marker.get("x"))
        if target is None:
            continue
        x = float(np.interp(target, times, values))
        out.append({"x": x, "label": marker.get("label", "")})
    return out


def _motion_graphs(
    result: dict[str, Any],
    series_map: dict[str, dict[str, Any]],
    *,
    selected_by: str,
    selected_recipes: set[str],
) -> dict[str, dict[str, Any]]:
    graphs: dict[str, dict[str, Any]] = {}
    length_unit = _length_unit(result)
    speed_unit = f"{length_unit}/s"
    acceleration_unit = f"{length_unit}/s²"

    def selected(recipe_id: str) -> bool:
        return recipe_id in selected_recipes

    def add(recipe_id: str, graph: dict[str, Any]) -> None:
        graph["recommended"] = bool(selected(recipe_id))
        graphs[recipe_id] = graph

    def unit_of(sid: str, fallback: str) -> str:
        item = series_map.get(sid)
        return str(item.get("unit") or fallback) if item else fallback

    time_markers = _markers_from_events(result)
    fit_arcs_all, fit_arcs, gravity_fit = _motion_model_info(result)
    gravity_notes = _gravity_note(gravity_fit)
    # Parametric (damped-oscillator) model: analytic derivatives are the
    # noise-free truth for periodic subjects; the numerical series stay as
    # the measured data.  Ballistic "gravity" language is suppressed for
    # oscillators because free-flight arcs are not their governing model.
    _motion_model = result.get("motion_model") if isinstance(result.get("motion_model"), dict) else {}
    _parametric = _motion_model.get("parametric") if isinstance(_motion_model, dict) else None
    _parametric = _parametric if isinstance(_parametric, dict) else {}
    oscillator = bool(
        _parametric.get("family") == "damped_oscillator" and isinstance(_parametric.get("fit"), dict)
    )
    model_points: dict[str, list[list[float]]] = {}
    fit_notes: list[str] = []
    if oscillator:
        from metron_motion_models import analytic_kinematics

        _pf = _parametric["fit"]
        _ref = _time_points(series_map.get("position_x")) or _time_points(series_map.get("position_y"))
        _times_fit = [point[0] for point in _ref]
        _kin = analytic_kinematics(_parametric, _times_fit) if _times_fit else None
        if _kin is not None:
            model_points = {
                "position": [[t, float(v)] for t, v in zip(_times_fit, _kin["position"])],
                "velocity": [[t, float(v)] for t, v in zip(_times_fit, _kin["velocity"])],
                "acceleration": [[t, float(v)] for t, v in zip(_times_fit, _kin["acceleration"])],
            }
        _axis = _parametric.get("axis") or "?"
        _period = _pf.get("period_s")
        _t_se = _pf.get("period_s_se")
        _beta = _pf.get("envelope_decay_per_s")
        _b_se = _pf.get("envelope_decay_se")
        _r2 = _pf.get("r_squared")
        _cycles = _pf.get("cycles_observed")
        if isinstance(_period, (int, float)):
            _note = (
                f"damped-sinusoid fit ({_axis} axis): T = {_period:.4g}"
                + (f" ± {_t_se:.3g}" if isinstance(_t_se, (int, float)) and _t_se > 0 else "")
                + " s"
            )
            _t0 = _pf.get("period_small_angle_s")
            if isinstance(_t0, (int, float)):
                _note += f"; T₀ = {_t0:.4g} s (amplitude-corrected)"
            if isinstance(_beta, (int, float)):
                _note += (
                    f"; envelope decay β = {_beta:.4g}"
                    + (f" ± {_b_se:.3g}" if isinstance(_b_se, (int, float)) and _b_se > 0 else "")
                    + " 1/s"
                )
            if isinstance(_r2, (int, float)):
                _note += f"; R² = {_r2:.3f}"
            if isinstance(_cycles, (int, float)):
                _note += f"; {_cycles:.1f} cycles observed"
            _log_dec = _pf.get("log_decrement")
            if isinstance(_log_dec, dict) and isinstance(_log_dec.get("beta"), (int, float)):
                _note += f"; log-decrement cross-check β = {float(_log_dec['beta']):.4g} 1/s"
            fit_notes = [_note]
        _gravity_period = _parametric.get("gravity_from_period")
        if isinstance(_gravity_period, dict) and _gravity_period.get("value") is not None:
            _g_sigma = _gravity_period.get("sigma")
            fit_notes.append(
                f"g from period: 4π²L/T₀² = {float(_gravity_period['value']):.4g}"
                + (f" ± {float(_g_sigma):.3g}" if isinstance(_g_sigma, (int, float)) else "")
                + " m/s² (scale from calibration or size prior)"
            )
        if gravity_fit is not None and gravity_fit.get("value") is not None:
            gravity_notes = [
                "oscillatory subject: free-flight arc fits are not the governing model — "
                "see the damped-sinusoid fit for the authoritative parameters"
            ]
    common_limitations = [
        "velocity/acceleration use time-aware local quadratic smoothing with fit windows clamped at detected impacts",
        "pixel-space units are not physical units without a length calibration",
    ]

    # x-t / y-t
    position_series = [
        _series_entry("position_x", "x position", unit_of("position_x", length_unit), _time_points(series_map.get("position_x"))),
        _series_entry("position_y", "y position", unit_of("position_y", length_unit), _time_points(series_map.get("position_y"))),
    ]
    position_series_full = list(position_series)
    if oscillator and model_points.get("position"):
        position_series_full.append(_series_entry(
            "position_model", "damped-sinusoid fit", length_unit, model_points["position"], role="fit",
        ))
    for arc in fit_arcs:
        fit_points = arc.get("position_fit_points") or []
        if fit_points:
            position_series_full.append(_series_entry(
                f"position_y_arc_{arc.get('arc_index')}",
                f"arc {arc.get('arc_index')} ballistic fit",
                length_unit,
                fit_points,
                role="fit",
            ))
    add("position_time", _make_graph(
        "position_time",
        series=position_series_full,
        markers=time_markers,
        y_unit=length_unit,
        selected_by=selected_by,
        notes=[*gravity_notes, *fit_notes],
        limitations=["image y increases downward unless a calibration flips the axis"],
    ))

    # v-t
    velocity_series = [
        _series_entry("velocity_x", "v_x", unit_of("velocity_x", speed_unit), _time_points(series_map.get("velocity_x"))),
        _series_entry("velocity_y", "v_y", unit_of("velocity_y", speed_unit), _time_points(series_map.get("velocity_y"))),
        _series_entry("speed", "speed |v|", unit_of("speed", speed_unit), _time_points(series_map.get("speed"))),
    ]
    velocity_series_full = list(velocity_series)
    if oscillator and model_points.get("velocity"):
        velocity_series_full.append(_series_entry(
            "velocity_model", "model velocity (analytic)", speed_unit, model_points["velocity"], role="fit",
        ))
    for arc in fit_arcs:
        fit_points = arc.get("velocity_fit_points") or []
        if fit_points:
            velocity_series_full.append(_series_entry(
                f"velocity_y_arc_{arc.get('arc_index')}",
                f"arc {arc.get('arc_index')} linear v_y fit",
                speed_unit,
                fit_points,
                role="fit",
            ))
    add("velocity_time", _make_graph(
        "velocity_time",
        series=velocity_series_full,
        markers=time_markers,
        y_unit=speed_unit,
        selected_by=selected_by,
        notes=[*gravity_notes, *fit_notes],
        limitations=common_limitations,
    ))

    # a-t
    acceleration_series = [
        _series_entry("acceleration_x", "a_x", unit_of("acceleration_x", acceleration_unit), _time_points(series_map.get("acceleration_x"))),
        _series_entry("acceleration_y", "a_y", unit_of("acceleration_y", acceleration_unit), _time_points(series_map.get("acceleration_y"))),
        _series_entry("acceleration", "acceleration |a|", unit_of("acceleration", acceleration_unit), _time_points(series_map.get("acceleration"))),
    ]
    acceleration_series_full = list(acceleration_series)
    if oscillator and model_points.get("acceleration"):
        acceleration_series_full.append(_series_entry(
            "acceleration_model",
            "model acceleration (analytic)",
            acceleration_unit,
            model_points["acceleration"],
            role="fit",
        ))
    for arc in fit_arcs:
        fit_points = arc.get("velocity_fit_points") or []
        if fit_points and arc.get("start_time_s") is not None and arc.get("end_time_s") is not None:
            a_y_fit = _finite_number(arc.get("acceleration_y"))
            if a_y_fit is not None:
                acceleration_series_full.append(_series_entry(
                    f"acceleration_y_arc_{arc.get('arc_index')}",
                    f"arc {arc.get('arc_index')} constant a_y fit",
                    acceleration_unit,
                    [[arc["start_time_s"], a_y_fit], [arc["end_time_s"], a_y_fit]],
                    role="fit",
                ))
    add("acceleration_time", _make_graph(
        "acceleration_time",
        series=acceleration_series_full,
        markers=time_markers,
        y_unit=acceleration_unit,
        selected_by=selected_by,
        notes=[*gravity_notes, *fit_notes],
        limitations=[
            *common_limitations,
            *(
                ["the analytic model curve is noise-free; the numerical series still shows tracker jitter"]
                if oscillator else []
            ),
        ],
    ))

    # Determine dominant axis for signed v-s / a-s graphs.
    px = _clean_points((series_map.get("position_x") or {}).get("points"))
    py = _clean_points((series_map.get("position_y") or {}).get("points"))
    x_range = (max((p[1] for p in px), default=0.0) - min((p[1] for p in px), default=0.0)) if px else 0.0
    y_range = (max((p[1] for p in py), default=0.0) - min((p[1] for p in py), default=0.0)) if py else 0.0
    dominant_axis = "y" if y_range >= x_range else "x"
    position_id = "position_y" if dominant_axis == "y" else "position_x"
    velocity_id = "velocity_y" if dominant_axis == "y" else "velocity_x"
    acceleration_id = "acceleration_y" if dominant_axis == "y" else "acceleration_x"
    position_points = _clean_points((series_map.get(position_id) or {}).get("points"))
    s0 = position_points[0][1] if position_points else 0.0
    displacement = [[p[0], p[1] - s0] for p in position_points]

    def displacement_graph(
        recipe_id: str,
        velocity_series_id: str,
        label: str,
        y_unit: str,
        *,
        title: str | None = None,
        limitations: list[str],
    ) -> dict[str, Any]:
        aligned = _align_time_values({"points": displacement}, series_map.get(velocity_series_id))
        points = [[disp, value] for _time, disp, value in aligned]
        extra_markers = _marker_positions_on_axis(
            [(time_value, disp) for time_value, disp, _value in aligned], time_markers
        )
        graph_series = [_series_entry(recipe_id, label, y_unit, points)]
        # Model trajectory in the same (s, ·) coordinates: for oscillators the
        # v–s curve IS the phase portrait (a spiral inward under damping).
        if oscillator and model_points.get("position"):
            s0 = position_points[0][1] if position_points else 0.0
            y_key = "velocity" if recipe_id == "velocity_vs_s" else "acceleration"
            model_y = model_points.get(y_key) or []
            model_curve = [
                [pos - s0, value]
                for (_mt, pos), (_vt, value) in zip(model_points["position"], model_y)
            ]
            if model_curve:
                graph_series.append(_series_entry(
                    f"{recipe_id}_model",
                    "fitted model trajectory",
                    y_unit,
                    model_curve,
                    role="fit",
                ))
        graph = _make_graph(
            recipe_id,
            series=graph_series,
            markers=extra_markers,
            x_label=f"displacement s ({dominant_axis})",
            x_unit=length_unit,
            y_label="velocity" if recipe_id == "velocity_vs_s" else "acceleration",
            y_unit=y_unit,
            selected_by=selected_by,
            limitations=limitations,
            title=title,
        )
        graph["recommended"] = selected(recipe_id)
        return graph

    graphs["velocity_vs_s"] = displacement_graph(
        "velocity_vs_s",
        velocity_id,
        f"v_{dominant_axis} vs s_{dominant_axis}",
        speed_unit,
        limitations=[
            f"s is signed displacement along the dominant ({dominant_axis}) axis from the first tracked sample",
            "for curved or multi-dimensional motion also inspect speed–path length and the phase portrait",
            *common_limitations,
        ],
    )
    graphs["acceleration_vs_s"] = displacement_graph(
        "acceleration_vs_s",
        acceleration_id,
        f"a_{dominant_axis} vs s_{dominant_axis}",
        acceleration_unit,
        limitations=[
            f"s is signed displacement along the dominant ({dominant_axis}) axis from the first tracked sample",
            "second derivative noise is amplified at bounce/impact frames",
            *common_limitations,
        ],
    )

    if gravity_notes or fit_notes:
        graphs["velocity_vs_s"]["notes"] = list(
            dict.fromkeys([*graphs["velocity_vs_s"]["notes"], *gravity_notes, *fit_notes])
        )
        graphs["acceleration_vs_s"]["notes"] = list(
            dict.fromkeys([*graphs["acceleration_vs_s"]["notes"], *gravity_notes, *fit_notes])
        )

    # Residuals of the per-arc ballistic fits (fit quality diagnostic).
    residual_series = []
    for arc in fit_arcs_all:
        residual_points = arc.get("residual_points") or []
        if residual_points and float(arc.get("r_squared_y", 0.0) or 0.0) >= 0.75:
            residual_series.append(_series_entry(
                f"residual_arc_{arc.get('arc_index')}",
                f"arc {arc.get('arc_index')} residual (RMS {arc.get('residual_rms')} {length_unit})",
                length_unit,
                residual_points,
                role="data",
            ))
    if residual_series:
        add("kinematics_fit_residuals", _make_graph(
            "kinematics_fit_residuals",
            series=residual_series,
            x_label="time",
            x_unit="s",
            y_label="y residual",
            y_unit=length_unit,
            selected_by=selected_by,
            notes=[
                *gravity_notes,
                "residual = tracked y − fitted quadratic y(t) on each free-flight arc; random zero-centred scatter supports constant acceleration",
            ],
            limitations=[
                "systematic curved residuals indicate hidden impacts, occlusion, lens distortion or tracker drift",
                "integer-pixel tracked centroids can quantise residuals at high frame rates",
            ],
        ))
        graphs["kinematics_fit_residuals"]["recommended"] = selected("kinematics_fit_residuals")
    elif selected("kinematics_fit_residuals"):
        graphs["kinematics_fit_residuals"] = _indeterminate_graph(
            "kinematics_fit_residuals",
            "no credible free-flight arcs were resolved for residual analysis",
            selected_by=selected_by,
            recommended=True,
        )

    # Cumulative path length graphs (speed vs path length, acceleration vs path length)
    position_x_points = _clean_points((series_map.get("position_x") or {}).get("points"))
    position_y_points = _clean_points((series_map.get("position_y") or {}).get("points"))
    paired = _align_time_values({"points": position_x_points}, {"points": position_y_points})
    path_times: list[float] = []
    path_lengths: list[float] = []
    if paired:
        cumulative = 0.0
        prev_x = paired[0][1]
        prev_y = paired[0][2]
        path_times.append(paired[0][0])
        path_lengths.append(0.0)
        for time_value, x_value, y_value in paired[1:]:
            cumulative += math.hypot(x_value - prev_x, y_value - prev_y)
            prev_x, prev_y = x_value, y_value
            path_times.append(time_value)
            path_lengths.append(cumulative)
    path_pairs = [[t, s] for t, s in zip(path_times, path_lengths)]
    for recipe_id, source_series_id, label, y_unit in (
        ("speed_vs_path", "speed", "speed |v| vs path length s", speed_unit),
        ("acceleration_vs_path", "acceleration", "acceleration |a| vs path length s", acceleration_unit),
    ):
        aligned = _align_time_values({"points": path_pairs}, series_map.get(source_series_id))
        points = [[path_length, value] for _time, path_length, value in aligned]
        extra_markers = _marker_positions_on_axis(
            [(time_value, path_length) for time_value, path_length, _value in aligned], time_markers
        )
        graphs[recipe_id] = _make_graph(
            recipe_id,
            series=[_series_entry(recipe_id, label, y_unit, points)],
            markers=extra_markers,
            x_label="path length s",
            x_unit=length_unit,
            y_label="speed" if recipe_id == "speed_vs_path" else "acceleration",
            y_unit=y_unit,
            selected_by=selected_by,
            limitations=["s is cumulative arc length along the tracked centre, always non-decreasing", *common_limitations],
        )
        graphs[recipe_id]["recommended"] = selected(recipe_id)

    # Phase portrait (x vs vx, y vs vy)
    phase_series = []
    for axis in ("x", "y"):
        aligned = _align_time_values(series_map.get(f"position_{axis}"), series_map.get(f"velocity_{axis}"))
        phase_series.append(_series_entry(
            f"phase_{axis}",
            f"{axis} vs v_{axis}",
            unit_of(f"velocity_{axis}", speed_unit),
            [[pos, vel] for _time, pos, vel in aligned],
        ))
    if oscillator and model_points.get("position") and model_points.get("velocity"):
        phase_series.append(_series_entry(
            "phase_model",
            "fitted model trajectory",
            speed_unit,
            [
                [pos, vel]
                for (_mt, pos), (_vt, vel) in zip(model_points["position"], model_points["velocity"])
            ],
            role="fit",
        ))
    graphs["phase_portrait"] = _make_graph(
        "phase_portrait",
        series=phase_series,
        x_label="position",
        x_unit=length_unit,
        y_label="velocity",
        y_unit=speed_unit,
        selected_by=selected_by,
        notes=list(fit_notes),
        limitations=[
            "each series is a separate axis (x vs v_x, y vs v_y); they share axes but not a common coordinate vector",
            *(
                ["a damped oscillator traces an inward spiral; the fitted model curve shows the idealised path"]
                if oscillator else []
            ),
        ],
    )
    graphs["phase_portrait"]["recommended"] = selected("phase_portrait")

    # Specific kinetic energy v^2 / 2 (mass-independent)
    speed_points = _clean_points((series_map.get("speed") or {}).get("points"))
    specific_unit = f"{length_unit}²/s²"
    specific_points = [[t, 0.5 * v * v] for t, v in speed_points]
    graphs["specific_kinetic_energy_time"] = _make_graph(
        "specific_kinetic_energy_time",
        series=[_series_entry("specific_ke", "½|v|²", specific_unit, specific_points)],
        y_label="specific kinetic energy",
        y_unit=specific_unit,
        selected_by=selected_by,
        limitations=["mass-independent kinematic energy per unit mass; not the object's kinetic energy"],
    )
    graphs["specific_kinetic_energy_time"]["recommended"] = selected("specific_kinetic_energy_time")

    # Mass-dependent graphs are included as indeterminate when mass is missing.
    provenance = result.get("provenance") if isinstance(result.get("provenance"), dict) else {}
    mass_value = _finite_number(provenance.get("mass_kg"))
    has_mass = mass_value is not None and mass_value > 0.0
    energy_unit = "J" if length_unit == "m" else f"kg·{length_unit}²/s²"
    momentum_unit = f"kg·{length_unit}/s"
    if has_mass and series_map.get("kinetic_energy"):
        graphs["energy_time"] = _make_graph(
            "energy_time",
            series=[_series_entry("kinetic_energy", "kinetic energy", unit_of("kinetic_energy", energy_unit), _time_points(series_map.get("kinetic_energy")))],
            y_unit=energy_unit,
            selected_by=selected_by,
            limitations=["translational only; mass supplied by user; rotational energy not observed"],
            notes=[f"mass = {mass_value:g} kg (user_supplied)"],
        )
        graphs["energy_time"]["recommended"] = selected("energy_time")
    else:
        graphs["energy_time"] = _indeterminate_graph(
            "energy_time",
            "mass not supplied: kinetic energy E_k = ½mv² is indeterminate; see specific kinetic energy ½v² instead",
            selected_by=selected_by,
            recommended=selected("energy_time"),
        )
        graphs["energy_time"]["y_unit"] = energy_unit
        graphs["energy_time"]["x_unit"] = "s"
    if has_mass and series_map.get("momentum"):
        momentum_series = [
            _series_entry("momentum", "p |magnitude|", momentum_unit, _time_points(series_map.get("momentum"))),
            _series_entry("momentum_x", "p_x", momentum_unit, _time_points(series_map.get("momentum_x"))),
            _series_entry("momentum_y", "p_y", momentum_unit, _time_points(series_map.get("momentum_y"))),
        ]
        graphs["momentum_time"] = _make_graph(
            "momentum_time",
            series=momentum_series,
            y_unit=momentum_unit,
            selected_by=selected_by,
            limitations=["requires user-supplied constant mass"],
            notes=[f"mass = {mass_value:g} kg (user_supplied)"],
        )
        graphs["momentum_time"]["recommended"] = selected("momentum_time")
    else:
        graphs["momentum_time"] = _indeterminate_graph(
            "momentum_time",
            "mass not supplied: momentum p = mv is indeterminate",
            selected_by=selected_by,
            recommended=selected("momentum_time"),
        )
        graphs["momentum_time"]["y_unit"] = momentum_unit
        graphs["momentum_time"]["x_unit"] = "s"

    # Oscillation fit overlay when the physics oscillation model detected a period.
    oscillation = result.get("domain_results", {}).get("physics_oscillation") if isinstance(result.get("domain_results"), dict) else None
    if isinstance(oscillation, dict):
        model = (oscillation.get("models") or [{}])[0] if isinstance(oscillation.get("models"), list) else {}
        period = _finite_number(model.get("period")) if isinstance(model, dict) else None
        axis = str(oscillation.get("axis") or model.get("axis") or "y").lower() if isinstance(model, dict) else "y"
        if axis not in ("x", "y"):
            axis = "y"
        observed = _clean_points((series_map.get(f"position_{axis}") or {}).get("points"))
        if period and period > 0.0 and len(observed) >= 4:
            times = np.asarray([point[0] for point in observed], dtype=np.float64)
            values = np.asarray([point[1] for point in observed], dtype=np.float64)
            try:
                design = np.column_stack([
                    np.ones_like(times),
                    np.cos(2.0 * np.pi * times / period),
                    np.sin(2.0 * np.pi * times / period),
                ])
                coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
                fitted = design @ coefficients
                residual = values - fitted
                total_ss = float(np.sum((values - float(np.mean(values))) ** 2))
                r_squared = 1.0 - float(np.sum(residual ** 2)) / total_ss if total_ss > 0 else 0.0
                graphs["oscillation_fit"] = _make_graph(
                    "oscillation_fit",
                    series=[
                        _series_entry(f"position_{axis}", f"measured {axis}(t)", unit_of(f"position_{axis}", length_unit), observed),
                        _series_entry("oscillation_fit", f"sinusoid fit (P = {period:.4g} s)", unit_of(f"position_{axis}", length_unit), [[t, y] for t, y in zip(times.tolist(), fitted.tolist())], role="fit"),
                    ],
                    y_label=f"{axis} position",
                    y_unit=length_unit,
                    selected_by=selected_by,
                    notes=[f"single-sinusoid fit at the detected period {period:.4g} s (R² {r_squared:.3f}); fitted by least squares to the displayed axis"],
                    limitations=["single-mode harmonic model; damping and harmonics are not modeled in this overlay"],
                )
                graphs["oscillation_fit"]["recommended"] = selected("oscillation_fit")
            except np.linalg.LinAlgError:
                pass
    if "oscillation_fit" not in graphs and selected("oscillation_fit"):
        graphs["oscillation_fit"] = _indeterminate_graph(
            "oscillation_fit",
            "no dominant sinusoid fit with a resolved period was available for this clip",
            selected_by=selected_by,
            recommended=True,
        )
    return graphs


def _growth_graphs(
    result: dict[str, Any],
    series_map: dict[str, dict[str, Any]],
    *,
    selected_by: str,
    selected_recipes: set[str],
) -> dict[str, dict[str, Any]]:
    graphs: dict[str, dict[str, Any]] = {}
    length_unit = _length_unit(result)
    area_unit = str((series_map.get("area") or {}).get("unit") or ("m²" if length_unit == "m" else "px²"))

    def add(recipe_id: str, graph: dict[str, Any]) -> None:
        graph["recommended"] = bool(recipe_id in selected_recipes)
        graphs[recipe_id] = graph

    area_points = _clean_points((series_map.get("area") or {}).get("points"))
    model: dict[str, Any] = {}
    domain_results = result.get("domain_results") if isinstance(result.get("domain_results"), dict) else {}
    growth_result = domain_results.get("biology_growth") if isinstance(domain_results, dict) else None
    if isinstance(growth_result, dict) and isinstance(growth_result.get("models"), list) and growth_result["models"]:
        if isinstance(growth_result["models"][0], dict):
            model = growth_result["models"][0]
    growth_rate = _finite_number(model.get("growth_rate"))
    ln_initial = _finite_number(model.get("ln_initial_signal"))
    r_squared = _finite_number(model.get("r_squared"))
    logistic = result.get("growth_model") if isinstance(result.get("growth_model"), dict) else None
    logistic_r2 = _finite_number(logistic.get("r_squared")) if logistic else None
    logistic_points = logistic.get("fit_points") if logistic and isinstance(logistic.get("fit_points"), list) else []
    logistic_rate_points = logistic.get("rate_fit_points") if logistic and isinstance(logistic.get("rate_fit_points"), list) else []
    use_logistic = bool(logistic and logistic_points and logistic_r2 is not None and (r_squared is None or logistic_r2 > r_squared + 0.02))

    growth_series = [_series_entry("area", "segmented area", area_unit, area_points)]
    notes: list[str] = []
    if use_logistic and logistic:
        growth_series.append(_series_entry(
            "logistic_fit",
            f"logistic S-curve fit (K={logistic.get('carrying_capacity')} {area_unit})",
            area_unit,
            logistic_points,
            role="fit",
        ))
        notes.append(
            f"logistic fit A(t)=K/(1+exp(-r(t-t_mid))): K={logistic.get('carrying_capacity')} {area_unit}, "
            f"r={logistic.get('growth_rate_r')} 1/s, inflection t≈{logistic.get('inflection_time_s')} s"
            + (f"; logistic R² {logistic_r2:.3f}" if logistic_r2 is not None else "")
            + (f" vs exponential log-linear R² {r_squared:.3f}" if r_squared is not None else "")
        )
    elif growth_rate is not None and ln_initial is not None and area_points:
        fit_points = [[t, math.exp(ln_initial + growth_rate * t)] for t, _y in area_points]
        growth_series.append(_series_entry("growth_fit", "exponential fit", area_unit, fit_points, role="fit"))
        notes.append(f"exponential fit ln(A) = {ln_initial:.4g} + {growth_rate:.4g}·t" + (f" (R² {r_squared:.3f})" if r_squared is not None else ""))
    if logistic and logistic_r2 is not None and use_logistic:
        notes.append(
            f"exponential log-linear fit R² {r_squared:.3f}; logistic S-curve R² {logistic_r2:.3f} — saturation/lag captured by logistic model"
            if r_squared is not None else f"logistic S-curve R² {logistic_r2:.3f}"
        )
    add("growth_curve", _make_graph(
        "growth_curve",
        series=growth_series,
        y_label="segmented area",
        y_unit=area_unit,
        selected_by=selected_by,
        notes=notes,
        limitations=[
            "area is segmented pixel/colour area, not calibrated biomass",
            "exponential model is valid only during exponential phase; compare logistic vs exponential R² and residuals",
        ],
    ))

    if area_points:
        times = np.asarray([p[0] for p in area_points], dtype=np.float64)
        values = np.asarray([p[1] for p in area_points], dtype=np.float64)
        derivative = _derivative(times, values)
        rate_unit = f"{area_unit}/s"
        rate_series = [_series_entry("area_rate", "dA/dt (local derivative)", rate_unit, [[t, v] for t, v in zip(times.tolist(), derivative.tolist())])]
        rate_notes: list[str] = []
        if use_logistic and logistic_rate_points:
            rate_series.append(_series_entry("logistic_rate_fit", "logistic dA/dt = r·A(1-A/K)", rate_unit, logistic_rate_points, role="fit"))
            rate_notes.append(f"logistic maximum growth rate r·K/4 ≈ {logistic.get('max_growth_rate')} {rate_unit} at inflection t≈{logistic.get('inflection_time_s')} s")
        add("growth_rate_time", _make_graph(
            "growth_rate_time",
            series=rate_series,
            y_label="area rate",
            y_unit=rate_unit,
            selected_by=selected_by,
            notes=rate_notes,
            limitations=["numerical derivative amplifies segmentation jitter; logistic rate curve is a model overlay"],
        ))
        positive = [(t, a) for t, a in area_points if a > 0]
        if len(positive) >= 2:
            log_points = [[t, math.log(a)] for t, a in positive]
            log_series = [_series_entry("ln_area", "ln(area)", f"ln({area_unit})", log_points)]
            if growth_rate is not None and ln_initial is not None:
                log_series.append(_series_entry(
                    "log_fit",
                    "log-linear fit",
                    f"ln({area_unit})",
                    [[t, ln_initial + growth_rate * t] for t, _y in log_points],
                    role="fit",
                ))
            log_notes = []
            if use_logistic:
                log_notes.append("log-linear fit is shown for reference; logistic S-curve better describes the saturating area series")
            add("log_growth_time", _make_graph(
                "log_growth_time",
                series=log_series,
                y_label="log area",
                y_unit=f"ln({area_unit})",
                selected_by=selected_by,
                notes=log_notes,
                limitations=["requires positive area values; zero/negative segmented areas are omitted", "log view stretches saturation; inspect the linear growth curve for full range"],
            ))
    add("area_time", _make_graph(
        "area_time",
        series=[_series_entry("area", "segmented area", area_unit, area_points)],
        y_label="segmented area",
        y_unit=area_unit,
        selected_by=selected_by,
        limitations=["segmented area depends on foreground segmentation and illumination stability"],
    ))
    add("size_time", _make_graph(
        "size_time",
        series=[
            _series_entry("width", "width", (series_map.get("width") or {}).get("unit", length_unit), _time_points(series_map.get("width"))),
            _series_entry("height", "height", (series_map.get("height") or {}).get("unit", length_unit), _time_points(series_map.get("height"))),
        ],
        y_label="bounding size",
        y_unit=length_unit,
        selected_by=selected_by,
        limitations=["bounding box size is orientation- and segmentation-dependent"],
    ))
    add("colour_time", _make_graph(
        "colour_time",
        series=[
            _series_entry("red", "red", "0–255", _time_points(series_map.get("red"))),
            _series_entry("green", "green", "0–255", _time_points(series_map.get("green"))),
            _series_entry("blue", "blue", "0–255", _time_points(series_map.get("blue"))),
        ],
        y_label="mean colour",
        y_unit="0–255",
        selected_by=selected_by,
        limitations=["camera auto-exposure and white balance affect channel values"],
    ))
    return graphs


def _colour_graphs(
    result: dict[str, Any],
    series_map: dict[str, dict[str, Any]],
    *,
    selected_by: str,
    selected_recipes: set[str],
) -> dict[str, dict[str, Any]]:
    graphs: dict[str, dict[str, Any]] = {}

    def add(recipe_id: str, graph: dict[str, Any]) -> None:
        graph["recommended"] = bool(recipe_id in selected_recipes)
        graphs[recipe_id] = graph

    add("colour_channels_time", _make_graph(
        "colour_channels_time",
        series=[
            _series_entry("red", "red", "0–255", _time_points(series_map.get("red"))),
            _series_entry("green", "green", "0–255", _time_points(series_map.get("green"))),
            _series_entry("blue", "blue", "0–255", _time_points(series_map.get("blue"))),
        ],
        y_label="mean colour",
        y_unit="0–255",
        selected_by=selected_by,
        limitations=["video RGB is reflected light, not absorbance or emission spectra"],
    ))
    add("colour_delta_e_time", _make_graph(
        "colour_delta_e_time",
        series=[_series_entry("delta_e", "ΔE from first frame", "ΔE (CIE76)", _time_points(series_map.get("delta_e")))],
        y_label="colour distance",
        y_unit="ΔE (CIE76)",
        selected_by=selected_by,
        limitations=["CIELAB distance from the first sampled frame; depends on camera white balance and lighting"],
    ))
    add("brightness_time", _make_graph(
        "brightness_time",
        series=[_series_entry("brightness", "brightness (HSV V)", "0–255", _time_points(series_map.get("brightness")))],
        y_label="brightness",
        y_unit="0–255",
        selected_by=selected_by,
        limitations=["a fading video signal is not automatically a chemical concentration"],
    ))
    lab_a = _clean_points((series_map.get("lab_a") or {}).get("points"))
    lab_b = _clean_points((series_map.get("lab_b") or {}).get("points"))
    paired = _align_time_values({"points": lab_a}, {"points": lab_b})
    if paired:
        add("chromaticity_ab", _make_graph(
            "chromaticity_ab",
            series=[_series_entry("chromaticity", "Lab a*–b* path", "Lab", [[a, b] for _t, a, b in paired])],
            x_label="Lab a* (green ↔ red)",
            y_label="Lab b* (blue ↔ yellow)",
            y_unit="Lab",
            selected_by=selected_by,
            limitations=["path is parametric in time; markers/order are not drawn unless hovered"],
        ))
    else:
        add("chromaticity_ab", _indeterminate_graph(
            "chromaticity_ab",
            "Lab a*/b* series were not present in this result",
            selected_by=selected_by,
            recommended="chromaticity_ab" in selected_recipes,
        ))
    return graphs


def _particle_graphs(
    result: dict[str, Any],
    series_map: dict[str, dict[str, Any]],
    *,
    selected_by: str,
    selected_recipes: set[str],
) -> dict[str, dict[str, Any]]:
    graphs: dict[str, dict[str, Any]] = {}

    def add(recipe_id: str, graph: dict[str, Any]) -> None:
        graph["recommended"] = bool(recipe_id in selected_recipes)
        graphs[recipe_id] = graph

    msd_points = _clean_points((series_map.get("msd") or {}).get("points"))
    if len(msd_points) >= 2:
        msd_series = [_series_entry("msd", "measured MSD", (series_map.get("msd") or {}).get("unit", "px²"), msd_points)]
        if series_map.get("msd_fit"):
            msd_series.append(_series_entry("msd_fit", "power-law fit", (series_map.get("msd_fit") or {}).get("unit", "px²"), _time_points(series_map.get("msd_fit")), role="fit"))
        add("msd_loglog", _make_graph(
            "msd_loglog",
            series=msd_series,
            x_label="lag time τ",
            x_unit="s",
            y_label="MSD",
            y_unit=(series_map.get("msd") or {}).get("unit", "px²"),
            x_scale="log",
            y_scale="log",
            selected_by=selected_by,
            limitations=["finite track length and localization error bias MSD; log axes omit non-positive values"],
        ))
    else:
        add("msd_loglog", _indeterminate_graph(
            "msd_loglog",
            "mean squared displacement requires at least two lag times with repeated observations",
            selected_by=selected_by,
            recommended="msd_loglog" in selected_recipes,
        ))

    add("speed_distribution", _make_graph(
        "speed_distribution",
        series=[_series_entry("speed_histogram", "track speed distribution", "tracks", _clean_points((series_map.get("speed_histogram") or {}).get("points")))],
        kind="histogram",
        y_unit="tracks",
        selected_by=selected_by,
        limitations=["histogram bin edges depend on the number of tracks; not a probability density"],
    ))

    tracks = [track for track in (result.get("tracks") or []) if isinstance(track, dict) and isinstance(track.get("points"), list)]
    length_unit = _length_unit(result)
    track_series = []
    if tracks:
        # Keep the longest tracks so the chart remains legible.
        ordered = sorted(tracks, key=lambda item: len(item.get("points") or []), reverse=True)[:12]
        for index, track in enumerate(ordered):
            points = [[point[1], point[2]] for point in track["points"] if isinstance(point, (list, tuple)) and len(point) >= 3]
            track_series.append(_series_entry(str(track.get("id") or f"track-{index + 1}"), str(track.get("id") or f"track-{index + 1}"), length_unit, points))
    add("particle_tracks_xy", _make_graph(
        "particle_tracks_xy",
        series=track_series,
        x_label="x position",
        x_unit="px",
        y_label="y position",
        y_unit="px",
        selected_by=selected_by,
        limitations=["shown in image pixel coordinates (y increases downward) unless separately calibrated"],
        notes=[f"showing {len(track_series)} of {len(tracks)} tracks (longest first)"] if tracks else [],
    ))

    # Active track count over time from track observation timestamps.
    counts: dict[float, set[str]] = {}
    for index, track in enumerate(tracks):
        track_id = str(track.get("id") or f"track-{index + 1}")
        for point in track.get("points") or []:
            if not isinstance(point, (list, tuple)) or not point:
                continue
            time_value = _finite_number(point[0])
            if time_value is None:
                continue
            counts.setdefault(round(time_value, 4), set()).add(track_id)
    count_points = [[t, float(len(ids))] for t, ids in sorted(counts.items())]
    add("particle_count_time", _make_graph(
        "particle_count_time",
        series=[_series_entry("particle_count", "active tracks", "tracks", count_points)],
        y_label="tracked particles",
        y_unit="tracks",
        selected_by=selected_by,
        limitations=["counts reflect detected/linked tracks, not true particle concentration"],
    ))
    return graphs


def _photometry_graphs(
    result: dict[str, Any],
    series_map: dict[str, dict[str, Any]],
    *,
    selected_by: str,
    selected_recipes: set[str],
) -> dict[str, dict[str, Any]]:
    graphs: dict[str, dict[str, Any]] = {}

    def add(recipe_id: str, graph: dict[str, Any]) -> None:
        graph["recommended"] = bool(recipe_id in selected_recipes)
        graphs[recipe_id] = graph

    flux_points = _clean_points((series_map.get("flux") or {}).get("points"))
    flux_unit = (series_map.get("flux") or {}).get("unit", "brightness (0–255)")
    light_series = [_series_entry("flux", "background-subtracted flux", flux_unit, flux_points)]
    if series_map.get("flux_fit"):
        light_series.append(_series_entry("flux_fit", "sinusoid fit", flux_unit, _time_points(series_map.get("flux_fit")), role="fit"))
    add("light_curve", _make_graph(
        "light_curve",
        series=light_series,
        y_label="flux",
        y_unit=flux_unit,
        selected_by=selected_by,
        limitations=["video luminance is arbitrary camera brightness, not calibrated radiometric flux or magnitude"],
    ))
    if flux_points:
        values = [point[1] for point in flux_points]
        mean_flux = float(np.mean(values)) if values else 0.0
        if abs(mean_flux) > 1e-9:
            normalized = [[t, v / mean_flux] for t, v in flux_points]
            add("normalized_light_curve", _make_graph(
                "normalized_light_curve",
                series=[_series_entry("normalized_flux", "relative flux (F/mean)", "ratio", normalized)],
                y_label="relative flux",
                y_unit="ratio",
                selected_by=selected_by,
                limitations=["normalization removes mean brightness but not exposure drift"],
            ))
        else:
            add("normalized_light_curve", _indeterminate_graph(
                "normalized_light_curve",
                "mean flux is zero; normalized flux is undefined",
                selected_by=selected_by,
                recommended="normalized_light_curve" in selected_recipes,
            ))
    add("raw_background_time", _make_graph(
        "raw_background_time",
        series=[
            _series_entry("raw_mean", "raw aperture mean", "brightness (0–255)", _time_points(series_map.get("raw_mean"))),
            _series_entry("background", "background annulus", "brightness (0–255)", _time_points(series_map.get("background"))),
        ],
        y_label="brightness",
        y_unit="brightness (0–255)",
        selected_by=selected_by,
        limitations=["annulus background assumes local sky/background is representative"],
    ))

    period_value = None
    for measurement in result.get("measurements") or []:
        if isinstance(measurement, dict) and measurement.get("id") == "period":
            raw = measurement.get("value")
            if isinstance(raw, list) and raw:
                period_value = _finite_number(raw[0])
            else:
                period_value = _finite_number(raw)
            break
    if period_value is not None and period_value > 0.0 and flux_points:
        folded = []
        for time_value, flux_value in flux_points:
            phase = (time_value % period_value) / period_value
            folded.append((phase, time_value, flux_value))
        folded.sort(key=lambda item: item[0])
        add("period_folded_light_curve", _make_graph(
            "period_folded_light_curve",
            series=[_series_entry("folded_flux", "phase-folded flux", flux_unit, [[phase, flux] for phase, _t, flux in folded])],
            kind="scatter",
            x_label="phase",
            x_unit="cycles",
            y_label="flux",
            y_unit=flux_unit,
            selected_by=selected_by,
            notes=[f"folded with detected period {period_value:.6g} s"],
            limitations=["single-sinusoid period; phase zero is arbitrary relative to the clip start"],
        ))
    else:
        add("period_folded_light_curve", _indeterminate_graph(
            "period_folded_light_curve",
            "no resolved dominant period; phase folding is not defined",
            selected_by=selected_by,
            recommended="period_folded_light_curve" in selected_recipes,
        ))
    return graphs


def _order_graphs(
    graphs: dict[str, dict[str, Any]],
    suggested: list[str],
    *,
    default_order: list[str],
) -> list[dict[str, Any]]:
    ordered_ids: list[str] = []
    for recipe_id in [*suggested, *default_order, *graphs.keys()]:
        if recipe_id in graphs and recipe_id not in ordered_ids:
            ordered_ids.append(recipe_id)
    return [graphs[recipe_id] for recipe_id in ordered_ids]


def build_video_lab_graphs(
    result: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compute deterministic graph objects for a Video Lab result.

    ``context`` may carry an AI-selected profile/recipe list.  Unknown or missing
    selections fall back to local deterministic heuristics; all numerical points
    are computed here from ``result`` itself.
    """
    if not isinstance(result, dict):
        return []
    mode = str(result.get("mode") or "motion").lower()
    context = context if isinstance(context, dict) else (result.get("context") if isinstance(result.get("context"), dict) else {})
    local_selection = local_graph_selection({**context, "suggested_mode": context.get("suggested_mode") or mode})
    profile_id = validate_graph_profile(context.get("graph_profile")) or local_selection["graph_profile"]
    suggested = validate_graph_recipes(context.get("suggested_graphs"))
    if not suggested:
        suggested = recipes_for_profile(profile_id)
    source = str(context.get("graph_selection_source") or "local_heuristics")
    selected_recipes = set(suggested)
    series_map = _series_map(result)

    if mode == "motion":
        graphs = _motion_graphs(result, series_map, selected_by=source, selected_recipes=selected_recipes)
        default_order = recipes_for_profile(profile_id)
        # Make sure the Newtonian core graphs are always reachable as tabs.
        default_order = list(dict.fromkeys([*default_order, "position_time", "velocity_time", "acceleration_time", "velocity_vs_s", "acceleration_vs_s", "phase_portrait"]))
    elif mode == "growth":
        graphs = _growth_graphs(result, series_map, selected_by=source, selected_recipes=selected_recipes)
        default_order = recipes_for_profile("growth_biology")
    elif mode == "color":
        graphs = _colour_graphs(result, series_map, selected_by=source, selected_recipes=selected_recipes)
        default_order = recipes_for_profile("colour_chemistry")
    elif mode == "particles":
        graphs = _particle_graphs(result, series_map, selected_by=source, selected_recipes=selected_recipes)
        default_order = recipes_for_profile("particle_tracking")
    elif mode == "photometry":
        graphs = _photometry_graphs(result, series_map, selected_by=source, selected_recipes=selected_recipes)
        default_order = recipes_for_profile("photometry_astronomy")
    else:
        graphs = {}
        default_order = []
    return _order_graphs(graphs, suggested, default_order=default_order)


def _domain_model_fit_points(
    result: dict[str, Any],
    xs: list[float],
) -> tuple[list[list[float]], str | None]:
    """Return a model overlay for common domain models when parameters allow."""
    models = result.get("models") if isinstance(result.get("models"), list) else []
    model = models[0] if models and isinstance(models[0], dict) else {}
    if not model or not xs:
        return [], None
    name = str(model.get("model") or "")
    x_array = np.asarray(xs, dtype=np.float64)
    if name == "exponential_growth":
        rate = _finite_number(model.get("growth_rate"))
        ln0 = _finite_number(model.get("ln_initial_signal"))
        if rate is not None and ln0 is not None:
            return [[t, math.exp(ln0 + rate * t)] for t in xs], f"exponential fit (R² {model.get('r_squared')})" if model.get("r_squared") is not None else "exponential fit"
    if name == "exponential_decay":
        rate = _finite_number(model.get("decay_rate"))
        amplitude = _finite_number(model.get("amplitude"))
        if rate is not None and amplitude is not None:
            return [[t, amplitude * math.exp(-rate * t)] for t in xs], "exponential decay fit"
    if name == "anomalous_diffusion_msd_power_law":
        prefactor = _finite_number(model.get("prefactor_K"))
        exponent = _finite_number(model.get("anomalous_exponent"))
        if prefactor is not None and exponent is not None and np.all(x_array > 0):
            return [[t, prefactor * (t ** exponent)] for t in xs], "power-law fit"
    if name == "harmonic_oscillation":
        period = _finite_number(model.get("period"))
        if period is not None and period > 0.0 and len(xs) >= 4:
            # Recover the sinusoid coefficients from the observations (the
            # model stores period, not phase).
            observations = result.get("observations") if isinstance(result.get("observations"), list) else []
            ys = [
                _finite_number(item.get("y"))
                for item in observations
                if isinstance(item, dict)
            ]
            if len(ys) == len(xs) and all(value is not None for value in ys):
                values = np.asarray(ys, dtype=np.float64)
                design = np.column_stack([
                    np.ones_like(x_array),
                    np.cos(2.0 * np.pi * x_array / period),
                    np.sin(2.0 * np.pi * x_array / period),
                ])
                try:
                    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
                    fitted = design @ coefficients
                    return [[t, float(y)] for t, y in zip(xs, fitted)], f"sinusoid fit (P = {period:.4g})"
                except np.linalg.LinAlgError:
                    pass
    if name in ("sinusoid_periodicity", "periodic_sinusoid", "periodic_lightcurve"):
        period = _finite_number(model.get("period"))
        amplitude = _finite_number(model.get("amplitude"))
        phase = _finite_number(model.get("phase_at_mean_time_rad"))
        if period and period > 0.0 and amplitude is not None and phase is not None:
            observations = result.get("observations") if isinstance(result.get("observations"), list) else []
            ys = [_finite_number(item.get("y")) for item in observations if isinstance(item, dict)]
            if ys and all(value is not None for value in ys):
                mean_value = float(np.mean(ys))
                fitted = mean_value + amplitude * np.cos(2.0 * np.pi * x_array / period + phase)
                return [[t, float(y)] for t, y in zip(xs, fitted)], "sinusoid fit"
    return [], None


def build_domain_graphs(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic plots for a ``domain_analysis`` result."""
    if not isinstance(result, dict):
        return []
    observations = result.get("observations") if isinstance(result.get("observations"), list) else []
    points: list[list[float]] = []
    for item in observations:
        if not isinstance(item, dict):
            continue
        x = _finite_number(item.get("x"))
        y = _finite_number(item.get("y"))
        if x is not None and y is not None:
            points.append([x, y])
    summary = result.get("input_summary") if isinstance(result.get("input_summary"), dict) else {}
    x_label = str(summary.get("x_label") or "x")
    y_label = str(summary.get("y_label") or "y")
    x_unit = x_label if x_label not in ("x", "time", "t") else ("s" if "time" in x_label or x_label == "t" else "")
    if x_label in ("t", "time"):
        x_label_display = "time"
    else:
        x_label_display = x_label
    domain = str(result.get("domain") or "analysis")
    operation = str(result.get("operation") or "series")
    short = operation.replace("_", " ")
    series = [_series_entry("observations", f"{domain}.{short} input", "", points)]
    fit_points, fit_label = _domain_model_fit_points(result, [p[0] for p in points])
    if fit_points:
        series.append(_series_entry("model_fit", fit_label or "model fit", "", fit_points, role="fit"))
    graph = _make_graph(
        "domain_series",
        series=series,
        title=f"{domain.capitalize()} · {short}: {y_label} vs {x_label_display}",
        x_label=x_label_display,
        x_unit=x_unit,
        y_label=y_label,
        y_unit="",
        selected_by="domain_recipe",
        recommended=True,
        notes=[fit_label] if fit_label else [],
        limitations=list(result.get("limitations") or [])[:4],
    )
    graphs = [graph]
    # For log-scale-friendly models, add a log-y companion view.
    model_name = ""
    models = result.get("models") if isinstance(result.get("models"), list) else []
    if models and isinstance(models[0], dict):
        model_name = str(models[0].get("model") or "")
    if model_name in ("exponential_growth", "exponential_decay") and all(p[1] > 0 for p in points):
        log_points = [[p[0], math.log(p[1])] for p in points]
        log_series = [_series_entry("ln_y", f"ln({y_label})", "", log_points)]
        if fit_points and all(p[1] > 0 for p in fit_points):
            log_series.append(_series_entry("log_model_fit", "log-linear fit", "", [[p[0], math.log(p[1])] for p in fit_points], role="fit"))
        graphs.append(_make_graph(
            "domain_series",
            series=log_series,
            title=f"{domain.capitalize()} · {short}: ln({y_label}) vs {x_label_display}",
            short_label="ln view",
            x_label=x_label_display,
            x_unit=x_unit,
            y_label=f"ln({y_label})",
            y_unit="",
            selected_by="domain_recipe",
            recommended=False,
            limitations=["log view omits non-positive values and turns exponential models into lines"],
        ))
    return graphs


__all__ = [
    "GRAPH_ALGORITHM_VERSION",
    "GRAPH_CATALOG_VERSION",
    "GRAPH_PROFILES",
    "GRAPH_RECIPES",
    "GRAPH_SCHEMA_VERSION",
    "ALLOWED_GRAPH_PROFILE_IDS",
    "ALLOWED_GRAPH_RECIPE_IDS",
    "build_domain_graphs",
    "build_video_lab_graphs",
    "graph_recipe_summary",
    "local_graph_selection",
    "recipes_for_profile",
    "validate_graph_profile",
    "validate_graph_recipes",
]
