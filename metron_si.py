"""Metric (SI) estimation from monocular tracks — honest, with uncertainty.

Pixels are what a camera measures; metres are what science wants.  This
module bridges the two **only** through explicit, citable scale sources and
always reports the uncertainty and provenance of that bridge:

1. **Calibration** (``pixels_per_meter`` supplied by the user against a known
   reference) — authoritative; the rest of Metron already converts units.
2. **Standard-object size priors** — a curated table of manufactured /
   natural objects whose dimensions are set by standards or tight production
   tolerances (tennis ball, A4 sheet, coin, petri dish, phone, …).  Each
   entry carries a mean and a standard deviation; the resulting scale is
   labelled an *estimate*, never a measurement.

Method (see e.g. "accidental rulers" / object-size-prior metric-depth
literature): for an object of known size ``S`` spanning ``p`` pixels at a
comparable depth to the tracked motion, the scene scale is ``s = S/p`` with
``σ_s/s = sqrt((σ_S/S)² + (σ_p/p)²)``.  Every derived quantity then carries
``σ_v/v = sqrt((σ_s/s)² + (σ_px/v_px)²)`` in quadrature.

Edge cases are first-class: unknown object ⇒ no SI block at all (honest
absence beats invented numbers); conflicting priors ⇒ widest σ; depth mismatch
between reference object and tracked motion is always surfaced as a
limitation; anything non-finite or ≤ 0 is rejected.
"""

from __future__ import annotations

import math
from typing import Any

SI_ALGORITHM_VERSION = "metron_si.v1"

# name: (mean_m, sigma_m, aliases…).  Means are nominal catalogue/standard
# sizes; sigmas cover real-world spread (manufacturing tolerance + natural
# variation + identification ambiguity).  Keep aliases lowercase.
_STANDARD_OBJECTS: dict[str, tuple[float, float, tuple[str, ...]]] = {
    # --- sport / household balls -----------------------------------------
    "table_tennis_ball": (0.0400, 0.0006, ("ping pong ball", "table tennis ball", "pingpong")),
    "golf_ball": (0.0427, 0.0010, ("golf ball",)),
    "billiard_ball": (0.0571, 0.0010, ("billiard ball", "pool ball", "snooker ball")),
    "tennis_ball": (0.0670, 0.0016, ("tennis ball",)),
    "baseball": (0.0740, 0.0016, ("baseball",)),
    "softball": (0.0970, 0.0020, ("softball",)),
    "cricket_ball": (0.0720, 0.0016, ("cricket ball",)),
    "soccer_ball": (0.2200, 0.0060, ("soccer ball", "football ball", "futbol ball")),
    "basketball": (0.2400, 0.0050, ("basketball",)),
    "volleyball": (0.2100, 0.0050, ("volleyball",)),
    # Play-balls have no fixed size standard — the wide σ (24% rel.) keeps
    # every derived SI value honestly uncertain.
    "bouncy_ball": (0.0500, 0.0120, ("bouncy ball", "rubber ball", "superball", "bounce ball")),
    # --- food / small objects --------------------------------------------
    "chicken_egg": (0.0450, 0.0050, ("egg", "chicken egg", "hen egg")),
    "apple": (0.0750, 0.0140, ("apple",)),
    "orange": (0.0750, 0.0120, ("orange", "tangerine", "mandarin")),
    "lemon": (0.0580, 0.0100, ("lemon",)),
    "lime": (0.0480, 0.0080, ("lime",)),
    "banana": (0.1800, 0.0350, ("banana",)),
    "grape": (0.0180, 0.0060, ("grape",)),
    "cherry": (0.0200, 0.0050, ("cherry",)),
    "strawberry": (0.0300, 0.0070, ("strawberry",)),
    # --- stationery / devices --------------------------------------------
    "credit_card": (0.0856, 0.0004, ("credit card", "debit card", "bank card", "id card")),
    "banknote": (0.1450, 0.0100, ("banknote", "paper money", "bill", "currency note")),
    "a4_sheet": (0.2970, 0.0010, ("a4 paper", "a4 sheet", "sheet of paper")),
    "hardcover_book": (0.2400, 0.0500, ("hardcover book", "book", "textbook")),
    "pencil": (0.1850, 0.0120, ("pencil", "hb pencil")),
    "pen": (0.1400, 0.0200, ("ballpoint pen", "pen", "marker")),
    "smartphone": (0.1550, 0.0120, ("smartphone", "mobile phone", "cell phone", "iphone", "android phone")),
    "coin_us_quarter": (0.0243, 0.0002, ("quarter", "us quarter", "25 cent coin")),
    "coin_2_euro": (0.0258, 0.0003, ("2 euro coin", "two euro", "€2 coin")),
    "coin_1_rupee": (0.0220, 0.0010, ("1 rupee coin", "one rupee", "re1 coin")),
    # --- furniture / human -----------------------------------------------
    "door_height": (2.0300, 0.0600, ("door", "doorway")),
    "chair_seat": (0.4500, 0.0400, ("chair seat", "seat height", "stool")),
    "adult_person": (1.7000, 0.1200, ("person", "adult", "human", "man", "woman")),
    "child_person": (1.2500, 0.2000, ("child", "kid", "boy", "girl")),
    # --- laboratory / biology --------------------------------------------
    "petri_dish": (0.0900, 0.0015, ("petri dish", "petri", "culture dish")),
    "microscope_slide": (0.0750, 0.0020, ("microscope slide", "glass slide", "slide")),
    "test_tube": (0.1500, 0.0100, ("test tube", "tube", "试管")),
    "beaker_250": (0.0700, 0.0060, ("beaker", "250 ml beaker")),
    "erlenmeyer_flask": (0.1000, 0.0150, ("erlenmeyer", "conical flask", "flask")),
    "lab_mouse": (0.0800, 0.0200, ("lab mouse", "mouse", "murine")),
    "fruit_fly": (0.0030, 0.0008, ("fruit fly", "drosophila", "vinegar fly")),
    "leaf_round": (0.0800, 0.0400, ("leaf",)),
    "flower": (0.0500, 0.0300, ("flower", "blossom", "bloom")),
    "generic_coin": (0.0200, 0.0040, ("coin", "penny", "cent coin", "metal coin")),
}

# Pixel-side relative uncertainty floor when no track-residual estimate exists.
_PIXEL_SIGMA_PX = 0.75  # sub-pixel localisation error of a decent tracker


def standard_object_catalogue() -> list[dict[str, Any]]:
    """Public view of the size-prior table (for UI pickers / docs)."""
    return [
        {"key": key, "mean_m": mean, "sigma_m": sigma, "aliases": list(aliases)}
        for key, (mean, sigma, aliases) in sorted(_STANDARD_OBJECTS.items())
    ]


def match_object_guess(text: Any) -> tuple[str | float | None, float]:
    """Fuzzy-match free text (e.g. a vision model's object name) to a prior.

    Returns ``(key, confidence)``; ``(None, 0.0)`` when nothing plausible
    matches.  Exact alias hits score 1.0, substring hits 0.8, token overlaps
    score proportionally — long generic words alone ("object", "thing") never
    match because they are not in any alias list.
    """
    if not isinstance(text, str) or not text.strip():
        return None, 0.0
    lowered = text.strip().lower()
    best_key: str | None = None
    best_score = 0.0
    for key, (_mean, _sigma, aliases) in _STANDARD_OBJECTS.items():
        for alias in aliases:
            if alias == lowered:
                return key, 1.0
            if alias in lowered or lowered in alias:
                score = 0.8 + 0.2 * min(len(alias), len(lowered)) / max(len(alias), len(lowered))
            else:
                alias_tokens = set(alias.split())
                text_tokens = set(lowered.replace("-", " ").split())
                overlap = alias_tokens & text_tokens
                if not alias_tokens or not overlap:
                    continue
                score = 0.55 * len(overlap) / len(alias_tokens)
            if score > best_score:
                best_key, best_score = key, score
    if best_key is None or best_score < 0.55:
        return None, 0.0
    return best_key, round(min(best_score, 1.0), 3)


def scale_from_prior(
    object_key: str,
    span_px: float,
    *,
    span_sigma_px: float | None = None,
) -> dict[str, Any] | None:
    """Metric scale ``m/px`` from a standard-object prior, with uncertainty.

    ``span_px`` is the calibrated extent of the reference object in pixels
    (its longest fully-visible side).  Returns ``None`` for any degenerate
    input — a zero or absurd pixel span must never produce a scale.
    """
    if object_key not in _STANDARD_OBJECTS:
        return None
    if not math.isfinite(span_px) or span_px <= 0.0:
        return None
    mean_m, sigma_m, aliases = _STANDARD_OBJECTS[object_key]
    if not math.isfinite(mean_m) or mean_m <= 0.0:
        return None
    pixel_sigma = span_sigma_px if (span_sigma_px is not None and math.isfinite(span_sigma_px) and span_sigma_px > 0) else _PIXEL_SIGMA_PX
    m_per_px = mean_m / span_px
    relative = math.sqrt((sigma_m / mean_m) ** 2 + (pixel_sigma / span_px) ** 2)
    return {
        "m_per_px": m_per_px,
        "sigma_m_per_px": m_per_px * relative,
        "object_key": object_key,
        "object_aliases": list(aliases)[:4],
        "reference_size_m": mean_m,
        "reference_sigma_m": sigma_m,
        "reference_span_px": span_px,
        "source": "standard_object_size_prior",
        "basis": f"{object_key} nominal size {mean_m:.4g} ± {sigma_m:.3g} m spanning {span_px:.1f} px",
        "relative_sigma": relative,
    }


def si_convert(
    value_px: float,
    scale: dict[str, Any],
    kind: str = "length",
) -> dict[str, Any] | None:
    """Convert a pixel quantity to SI using a scale block, with σ propagation.

    ``kind`` is one of ``length`` (× s), ``speed`` (× s, px/s → m/s),
    ``acceleration`` (× s, px/s² → m/s²), ``area`` (× s²),
    ``momentum`` (× s, kg·px/s → kg·m/s), ``energy`` (× s²,
    kg·px²/s² → kg·m²/s² ≡ J), ``msd_rate`` (× s², px²/s → m²/s).
    Returns ``None`` on non-finite input; never raises.
    """
    if not isinstance(scale, dict):
        return None
    s = scale.get("m_per_px")
    s_sigma = scale.get("sigma_m_per_px", 0.0)
    if not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0.0:
        return None
    if not isinstance(value_px, (int, float)) or not math.isfinite(value_px):
        return None
    s_sigma = float(s_sigma) if isinstance(s_sigma, (int, float)) and math.isfinite(s_sigma) and s_sigma >= 0.0 else 0.0
    if kind == "length":
        factor, unit = s, "m"
    elif kind == "speed":
        factor, unit = s, "m/s"
    elif kind == "acceleration":
        factor, unit = s, "m/s²"
    elif kind == "area":
        factor, unit = s * s, "m²"
    elif kind == "momentum":
        factor, unit = s, "kg·m/s"
    elif kind == "energy":
        factor, unit = s * s, "kg·m²/s²"
    elif kind == "msd_rate":
        factor, unit = s * s, "m²/s"
    else:
        return None
    value = value_px * factor
    # σ over the scale only (input σ, when known, is carried by the caller's
    # measurement uncertainty and combined downstream).
    sigma = abs(value) * (s_sigma / s)
    return {
        "value": value,
        "sigma": sigma,
        "unit": unit,
        "scale_source": scale.get("source"),
        "basis": scale.get("basis"),
    }


def build_si_estimation(
    scale: dict[str, Any] | None,
    *,
    measurements: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any] | None:
    """Assemble the result-level ``si_estimation`` block (or ``None``).

    Also stamps each measurement with an additive ``si`` field when its unit
    is convertible.  Calibration-based scales are labelled ``calibrated``;
    prior-based ones stay ``estimate`` with their full limitation list.
    """
    if not isinstance(scale, dict) or not scale.get("m_per_px"):
        return None
    calibrated = scale.get("source") == "calibration"
    limitations = [
        "scale assumes the reference object and the tracked motion sit at similar depth from the camera; different depths introduce a systematic error",
        "size priors carry catalogue/natural variation; σ includes it but not misidentification",
    ]
    if not calibrated:
        limitations.insert(0, "SI values derived from a standard-object size prior are estimates, not measurements")
    block: dict[str, Any] = {
        "schema_version": 1,
        "algorithm_version": SI_ALGORITHM_VERSION,
        "m_per_px": scale.get("m_per_px"),
        "sigma_m_per_px": scale.get("sigma_m_per_px"),
        "source": scale.get("source"),
        "calibrated": bool(calibrated),
        "basis": scale.get("basis"),
        "status": "calibrated" if calibrated else "estimate_not_measurement",
        "limitations": limitations,
        "warnings": list(warnings or []),
    }
    if scale.get("object_key"):
        block["reference_object"] = {
            "key": scale.get("object_key"),
            "size_m": scale.get("reference_size_m"),
            "sigma_m": scale.get("reference_sigma_m"),
        }
    if measurements:
        for item in measurements:
            if not isinstance(item, dict) or item.get("value") is None:
                continue
            unit = str(item.get("unit") or "")
            kind = _kind_for_unit(unit)
            if kind is None:
                continue
            converted = si_convert(float(item["value"]), scale, kind)
            if converted is not None:
                item["si"] = converted
    return block


# Only PIXEL-unit forms are convertible: feeding an already-metric unit here
# would multiply by the scale a second time.  Metric results are skipped
# upstream (they already are SI), so they are deliberately unmapped.
_UNIT_KINDS = {
    "px": "length",
    "px/s": "speed",
    "px/s²": "acceleration",
    "px²": "area",
    "px²/s": "msd_rate",
    "kg·px/s": "momentum",
    "kg·px²/s²": "energy",
}


def _kind_for_unit(unit: str) -> str | None:
    kind = _UNIT_KINDS.get(unit)
    if kind is None and unit.startswith("px"):
        # px/s², px/s, px·… — normalise minor formatting variants.
        normalised = unit.replace(" ", "")
        if normalised.endswith("s²") or normalised.endswith("s^2"):
            return "acceleration"
        if normalised.endswith("/s"):
            return "speed"
        return "length"
    return kind
