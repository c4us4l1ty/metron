"""Deciding *what* to track — target selection for any observation video.

The single most damaging failure mode of an automated measurement is
measuring the wrong thing (a hand instead of the pendulum bob).  This module
answers "which object is the subject of the measurement?" in two layers,
following the current research consensus that vision-language models are
reliable at *semantics* but poor at raw coordinate regression:

1. **Local ranking (always runs, CPU-only).**  A small candidate pool is
   assembled from temporal motion evidence and saturated-blob detections,
   then scored with general-purpose cues: size sanity, compactness, temporal
   dominance overlap, periodic-motion support, border entry, and a
   skin-tone penalty that demotes hands/persons without needing a detector.
2. **VLM candidate *selection* (optional, one lightweight call).**  A single
   frame is annotated with a 10 % reference grid and numbered candidate
   boxes; the model returns strict JSON choosing an index plus an optional
   tight refined box and a short object name.  Choosing among drawn
   candidates is a classification task (robust for small VLMs) — the model
   never has to regress raw coordinates from scratch.  The object name is
   then matched against Metron's standard-object size table so metrology
   stays in one place.

Every failure path degrades gracefully: no candidates ⇒ ``None``; VLM
timeout/garbage JSON/invalid index ⇒ local ranking; absurd refined boxes ⇒
rejected.  The result payload always records which layer decided
(``source``) and why, so provenance is never lost.
"""

from __future__ import annotations

import base64
import json
import math
import urllib.error
import urllib.request
from typing import Any

import cv2
import numpy as np

TARGET_SELECTION_VERSION = "metron_target_selection.v1"

_SKIN_YCR_CB = None  # set lazily: (Cr_min, Cr_max, Cb_min, Cb_max)


def _skin_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Heuristic skin-tone mask (YCrCb) — demotes hands/persons in a box."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]
    return ((cr >= 133) & (cr <= 177) & (cb >= 77) & (cb <= 127)).astype(np.uint8)


def skin_fraction(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Fraction of skin-toned pixels inside ``bbox`` (0 on degenerate boxes)."""
    x, y, w, h = (int(v) for v in bbox)
    height, width = frame_bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return 0.0
    mask = _skin_mask(frame_bgr[y0:y1, x0:x1])
    return float(mask.mean())


def bbox_iou(a: Any, b: Any) -> float:
    """IoU of two ``[x, y, w, h]`` boxes (0 for degenerate input)."""
    try:
        ax, ay, aw, ah = (float(v) for v in a)
        bx, by, bw, bh = (float(v) for v in b)
    except (TypeError, ValueError):
        return 0.0
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _clip_bbox(bbox: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    x0 = max(0, min(width - 1, int(round(x))))
    y0 = max(0, min(height - 1, int(round(y))))
    x1 = max(0, min(width, int(round(x + w))))
    y1 = max(0, min(height, int(round(y + h))))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return x0, y0, x1 - x0, y1 - y0


def build_candidate_pool(
    samples: list[tuple[float, np.ndarray]],
    features: list[dict[str, Any]],
    temporal: dict[str, Any],
    source_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Assemble deduplicated tracking candidates from local evidence.

    Candidates: the temporal dominant mover (when the motion analysis found
    one) and the largest saturated blob per sampled frame.  Boxes are
    converted to original-resolution pixels using ``source_meta``.
    """
    width = int(source_meta.get("width") or 0)
    height = int(source_meta.get("height") or 0)
    if width <= 0 or height <= 0 or not samples:
        return []
    pool: list[dict[str, Any]] = []

    def add_candidate(bbox_norm: list[float], origin: str, time_s: float, label: str) -> None:
        clipped = _clip_bbox(
            [bbox_norm[0] * width, bbox_norm[1] * height, bbox_norm[2] * width, bbox_norm[3] * height],
            width, height,
        )
        if clipped is None:
            return
        for existing in pool:
            if bbox_iou(existing["bbox"], clipped) >= 0.45:
                existing["origins"].append(origin)
                return
        pool.append({
            "bbox": list(clipped),
            "origins": [origin],
            "time_s": float(time_s),
            "label": label,
        })

    dominant = temporal.get("dominant_bbox_norm") if isinstance(temporal, dict) else None
    dominant_time = float(temporal.get("dominant_time_s") or 0.0) if isinstance(temporal, dict) else 0.0
    if isinstance(dominant, (list, tuple)) and len(dominant) == 4:
        add_candidate([float(v) for v in dominant], "temporal_dominant", dominant_time, "dominant mover")

    # Largest saturated blob on each sampled frame (cap the pool small).
    best: tuple[float, int, list[float]] | None = None
    for index, feature in enumerate(features):
        blob = feature.get("largest_saturated_blob") if isinstance(feature, dict) else None
        if not blob:
            continue
        fraction = float(blob.get("area_fraction") or 0.0)
        if best is None or fraction > best[0]:
            sample_time = float(samples[index][0]) if index < len(samples) else 0.0
            best = (fraction, index, [float(v) for v in blob["bbox_norm"]])
    if best is not None and best[0] >= 0.0004:
        sample_time = float(samples[best[1]][0])
        add_candidate(best[2], "bright_blob", sample_time, "largest saturated blob")
    return pool[:6]


def score_candidate(
    candidate: dict[str, Any],
    frame: np.ndarray,
    temporal: dict[str, Any],
    source_meta: dict[str, Any],
) -> dict[str, Any]:
    """Score one candidate in [0, 1] with a transparent breakdown.

    General cues only — no domain assumptions: the subject of a measurement
    is a compact, temporally dominant, non-skin, non-border-hugging region.
    """
    width = int(source_meta.get("width") or frame.shape[1])
    height = int(source_meta.get("height") or frame.shape[0])
    bbox = candidate["bbox"]
    area_fraction = (bbox[2] * bbox[3]) / max(1.0, width * height)
    score = 0.55
    breakdown: dict[str, float] = {"base": 0.55}

    def bump(key: str, delta: float) -> None:
        nonlocal score
        score += delta
        breakdown[key] = round(delta, 3)

    # Size sanity: subjects are small-to-medium; hands/people are large.
    if 0.0004 <= area_fraction <= 0.10:
        bump("size_ok", 0.15)
    elif area_fraction > 0.28:
        bump("oversized", -0.45)
    elif area_fraction > 0.12:
        bump("large", -0.15)
    else:
        bump("tiny", -0.10)

    # Skin tone: hands and arms are the classic distractor.
    skin = skin_fraction(frame, bbox)
    if skin >= 0.45:
        bump("skin_dominant", -0.75)
    elif skin >= 0.20:
        bump("skin_present", -0.35)
    else:
        bump("non_skin", +0.10)

    # Border contact: things entering/leaving the frame are usually people.
    x, y, w, h = bbox
    touches = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
    if touches:
        bump("touches_border", -0.30)

    # Compactness: measurement subjects are blob-like, not streaks.
    aspect = w / max(1, h)
    if 0.2 <= aspect <= 5.0:
        bump("compact", +0.08)
    else:
        bump("elongated", -0.18)

    # Temporal evidence: overlap with the dominant mover / periodicity bonus.
    dominant = temporal.get("dominant_bbox_norm") if isinstance(temporal, dict) else None
    if isinstance(dominant, (list, tuple)) and len(dominant) == 4:
        dominant_px = [
            float(dominant[0]) * width, float(dominant[1]) * height,
            float(dominant[2]) * width, float(dominant[3]) * height,
        ]
        overlap = bbox_iou(bbox, dominant_px)
        if overlap >= 0.3:
            bump("temporal_support", min(0.35, 0.35 * overlap / 0.35))
        if temporal.get("periodic_motion"):
            bump("periodic_subject", +0.15)

    if "temporal_dominant" in candidate.get("origins", []):
        bump("is_dominant_origin", +0.10)

    score = max(0.0, min(1.0, score))
    return {"score": round(score, 3), "breakdown": breakdown, "skin_fraction": round(skin, 3)}


def _extract_json(text: Any) -> dict[str, Any]:
    """First balanced top-level JSON object in a model response (fences ok)."""
    raw = str(text or "")
    for start, char in enumerate(raw):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(raw)):
            current = raw[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(raw[start:index + 1])
                    except json.JSONDecodeError:
                        break
                    return parsed if isinstance(parsed, dict) else {}
    return {}


def annotate_candidates(frame: np.ndarray, candidates: list[dict[str, Any]]) -> str:
    """JPEG (base64) of the frame with a 10 % grid and numbered candidate boxes."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    # 10 % reference grid with tick labels every 10 %.
    for percent in range(1, 10):
        x = int(width * percent / 10)
        y = int(height * percent / 10)
        cv2.line(canvas, (x, 0), (x, height), (70, 70, 70), 1, cv2.LINE_AA)
        cv2.line(canvas, (0, y), (width, y), (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{percent * 10}", (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{percent * 10}", (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    colors = [(80, 220, 255), (255, 120, 80), (120, 255, 140), (220, 140, 255), (255, 230, 90), (140, 200, 255)]
    for index, candidate in enumerate(candidates):
        x, y, w, h = candidate["bbox"]
        color = colors[index % len(colors)]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
        tag = f"#{index + 1}"
        cv2.putText(canvas, tag, (x + 4, max(22, y + 26)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def vlm_pick_target(
    frame: np.ndarray,
    candidates: list[dict[str, Any]],
    *,
    url: str,
    key: str,
    model: str,
    models: list[str] | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any] | None:
    """One lightweight VLM call: pick the measurement target among candidates.

    ``models`` is an ordered routing chain (fast vision models first).
    Against OpenRouter the whole chain rides in the request's ``models``
    array, which failovers server-side on any error — including free-tier
    rate limits — inside this single call; other endpoints get ``model``
    only.  Returns the parsed selection dict (with ``_served_model`` when
    the provider reports which model answered) or ``None`` on any failure.
    The model classifies among drawn candidates — it never has to invent
    coordinates unaided.
    """
    image_b64 = annotate_candidates(frame, candidates)
    if not image_b64 or not url:
        return None
    candidate_rows = [
        {"index": index + 1, "label": candidate.get("label"), "origins": candidate.get("origins")}
        for index, candidate in enumerate(candidates)
    ]
    prompt = (
        "This is a scientific measurement video frame. The image has a 10% reference "
        "grid (labels show percent of width/height) and numbered candidate boxes around "
        "possible measurement targets. Choose the candidate that is the OBJECT BEING "
        "MEASURED — the subject whose motion or change is the point of the experiment "
        "(for example a pendulum bob, a bouncing ball, a plant shoot, a reacting "
        "substance). Reject hands, people, background clutter and the camera rig.\n"
        f"Candidates: {json.dumps(candidate_rows)}\n"
        "Reply with ONLY this JSON and nothing else:\n"
        '{"target_index": <int>, "refined_box_norm": [x, y, w, h], '
        '"object_name": "<short english name>"}\n'
        "refined_box_norm is an optional tight box around the chosen target in "
        "normalized [0,1] coordinates read against the 10% grid; omit it if unsure."
    )
    chain = [str(item) for item in (models or []) if isinstance(item, str) and item]
    if not chain and model:
        chain = [model]
    if not chain:
        return None  # no model configured — never POST an empty model id
    primary = chain[0]
    body: dict[str, Any] = {
        "model": primary,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 300,
    }
    if len(chain) > 1 and "openrouter.ai" in url.lower():
        # Ordered failover list: OpenRouter moves to the next model on any
        # error (404 model id, 429 free-tier rate limit, provider outage)
        # without a second round-trip from us.
        body["models"] = chain
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    parsed = _extract_json(content)
    if not parsed:
        return None
    served = payload.get("model")
    if isinstance(served, str) and served:
        parsed["_served_model"] = served
    return parsed


def validate_vlm_selection(
    parsed: dict[str, Any],
    candidates: list[dict[str, Any]],
    source_meta: dict[str, Any],
) -> tuple[int | None, tuple[int, int, int, int] | None, str | None]:
    """Validate a VLM selection against sanity rules (edge cases live here).

    Returns ``(candidate_index, refined_box_px_or_None, object_name_or_None)``.
    Invalid index/box/name each degrade independently to ``None``.
    """
    width = int(source_meta.get("width") or 0)
    height = int(source_meta.get("height") or 0)
    if not isinstance(parsed, dict) or not candidates or width <= 0 or height <= 0:
        return None, None, None
    index: int | None = None
    raw_index = parsed.get("target_index")
    try:
        candidate_index = int(raw_index)
        if 1 <= candidate_index <= len(candidates):
            index = candidate_index - 1
    except (TypeError, ValueError):
        index = None
    refined: tuple[int, int, int, int] | None = None
    raw_box = parsed.get("refined_box_norm")
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            rx, ry, rw, rh = (float(v) for v in raw_box)
        except (TypeError, ValueError):
            rx = ry = rw = rh = math.nan
        if all(math.isfinite(v) for v in (rx, ry, rw, rh)) and rw > 0 and rh > 0:
            # Normalized → pixels, clipped; reject absurd or empty boxes.
            candidate_box = candidates[index]["bbox"] if index is not None else None
            box_px = _clip_bbox([rx * width, ry * height, rw * width, rh * height], width, height)
            area_fraction = rw * rh
            plausible = 0.0002 <= area_fraction <= 0.30
            if box_px is not None and plausible:
                if candidate_box is None or bbox_iou(box_px, candidate_box) >= 0.05 or area_fraction <= 0.02:
                    refined = box_px
    object_name: str | None = None
    raw_name = parsed.get("object_name")
    if isinstance(raw_name, str) and 0 < len(raw_name.strip()) <= 80:
        object_name = raw_name.strip().lower()
    return index, refined, object_name


def select_track_target(
    samples: list[tuple[float, np.ndarray]],
    features: list[dict[str, Any]],
    temporal: dict[str, Any],
    source_meta: dict[str, Any],
    *,
    user_bbox: tuple[int, int, int, int] | None = None,
    vision: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Full target-selection pipeline: pool → local rank → optional VLM.

    ``vision`` maps (``url``, ``key``, ``model``, ``timeout_s``); when ``None``
    only local heuristics run.  Returns ``None`` when no candidate exists at
    all (caller should keep whatever the user supplied).  The payload never
    contains raw frame data — only boxes, scores and provenance.
    """
    if not samples:
        return None
    pool = build_candidate_pool(samples, features, temporal, source_meta)
    if not pool:
        return None
    width = int(source_meta.get("width") or samples[0][1].shape[1])
    height = int(source_meta.get("height") or samples[0][1].shape[0])

    # Score every candidate on its own reference frame.
    scored: list[dict[str, Any]] = []
    for candidate in pool:
        frame = min(samples, key=lambda item: abs(item[0] - candidate["time_s"]))[1]
        verdict = score_candidate(candidate, frame, temporal, source_meta)
        scored.append({**candidate, **verdict})
    scored.sort(key=lambda item: item["score"], reverse=True)
    local_best = scored[0]
    source = "local_heuristics"
    warnings: list[str] = []
    object_name: str | None = None
    refined: tuple[int, int, int, int] | None = None

    # Optional VLM classification among candidates — the full model chain is
    # routed in ONE request (OpenRouter `models` failover), and provenance
    # records whichever model actually answered.
    if vision and isinstance(vision, dict) and vision.get("url"):
        reference_frame = min(samples, key=lambda item: abs(item[0] - local_best["time_s"]))[1]
        vision_chain = [
            str(item) for item in (vision.get("models") or []) if isinstance(item, str) and item
        ]
        primary_model = str(vision.get("model") or (vision_chain[0] if vision_chain else "") or "")
        if not vision_chain and primary_model:
            vision_chain = [primary_model]
        parsed = vlm_pick_target(
            reference_frame,
            scored[:6],
            url=str(vision.get("url")),
            key=str(vision.get("key") or ""),
            model=primary_model,
            models=vision_chain,
            timeout_s=float(vision.get("timeout_s") or 8.0),
        )
        if parsed:
            index, refined_box, vlm_name = validate_vlm_selection(parsed, scored, source_meta)
            if index is not None:
                served = parsed.get("_served_model")
                source = f"openrouter:{served or primary_model or 'vision'}"
                # Re-rank: the VLM's explicit choice becomes primary.
                chosen = scored[index]
                chosen["score"] = max(chosen["score"], 0.9)
                chosen["vlm_selected"] = True
                scored = [chosen] + [item for pos, item in enumerate(scored) if pos != index]
                local_best = chosen
                refined = refined_box
                object_name = vlm_name
            else:
                warnings.append("vision model returned an unusable target selection; kept local ranking")
        else:
            tried = ", ".join(vision_chain[:4]) or "configured vision model"
            warnings.append(
                f"vision models failed for target selection ({tried}); kept local ranking"
            )

    chosen_box = refined or tuple(local_best["bbox"])
    clipped = _clip_bbox(chosen_box, width, height)
    if clipped is None:
        warnings.append("selected target box was degenerate after clipping; kept local ranking")
        clipped = tuple(local_best["bbox"])

    # Size prior only when the tracked subject itself is a standard object.
    size_prior = None
    if object_name:
        try:
            from metron_si import match_object_guess, scale_from_prior
        except ImportError:  # pragma: no cover - module always present in-repo
            match_object_guess, scale_from_prior = None, None
        if match_object_guess is not None:
            key, confidence = match_object_guess(object_name)
            if key is not None:
                span_px = max(clipped[2], clipped[3])
                scale = scale_from_prior(str(key), float(span_px))
                if scale is not None:
                    size_prior = {**scale, "object_name": object_name, "match_confidence": confidence}

    # A user-drawn box that is skin-dominated deserves a gentle warning.
    if user_bbox is not None:
        frame = samples[len(samples) // 2][1]
        skin = skin_fraction(frame, tuple(int(v) for v in user_bbox))
        if skin >= 0.45:
            warnings.append(
                "your selected region is dominated by skin tones — it may be tracking a hand; "
                "consider tightening the box around the measured object"
            )
    # Same warning when the LOCAL heuristic itself lands on skin (e.g. the
    # hand moves most in frame and no other candidate exists).
    local_skin = local_best.get("skin_fraction")
    if isinstance(local_skin, (int, float)) and float(local_skin) >= 0.45:
        warnings.append(
            "the best local candidate is dominated by skin tones — it may be tracking a hand; "
            "verify the box or draw it manually around the measured object"
        )

    payload: dict[str, Any] = {
        "algorithm_version": TARGET_SELECTION_VERSION,
        "suggested_bbox": list(clipped),
        "suggested_start_time_s": round(float(local_best["time_s"]), 3),
        "source": source,
        "confidence": float(local_best["score"]),
        "object_guess": object_name,
        "size_prior": size_prior,
        "candidates": [
            {
                "label": item.get("label"),
                "bbox": list(item["bbox"]),
                "score": item["score"],
                "origins": item.get("origins"),
                "skin_fraction": item.get("skin_fraction"),
                "breakdown": item.get("breakdown"),
                "vlm_selected": bool(item.get("vlm_selected")),
            }
            for item in scored[:6]
        ],
        "warnings": warnings,
    }
    if local_best["score"] < 0.35:
        payload["warnings"].append(
            "no high-confidence measurement target found; verify the selection before analysing"
        )
    return payload
