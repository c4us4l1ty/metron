"""Derivation DAGs and scientific claim compilation for Metron.

Measurements alone are not scientific knowledge.  This module records *how*
each result was obtained as a versioned derivation DAG and compiles explicit,
falsifiable scientific claims from the common evidence contract.

Design rules:

* Every node names its input references, operation, algorithm/version,
  configuration, outputs, and validation context.  Nodes are inspectable and
  can be invalidated downstream when an input changes.
* Claims distinguish support-under-assumptions from proof.  Each claim lists
  its evidence, measurements/models, assumptions, alternatives, falsifiers,
  validation checks, and uncertainty semantics.
* No claim is fabricated from a missing value: indeterminate measurements
  produce explicitly indeterminate claims.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

from metron_evidence import project_common_evidence, validate_common_evidence

DERIVATION_SCHEMA_VERSION = 1
CLAIM_SCHEMA_VERSION = 1
DERIVATION_CONTRACT = "metron.derivation_dag.v1"
CLAIM_CONTRACT = "metron.scientific_claim.v1"


class DerivationError(ValueError):
    """A result cannot be compiled into a derivation graph or claim."""


def _software_version() -> str:
    try:
        return importlib.metadata.version("metron-video")
    except importlib.metadata.PackageNotFoundError:
        return "0.3.0"


def _node(
    node_id: str,
    kind: str,
    operation: str,
    *,
    inputs: list[str],
    outputs: list[str],
    parameters: dict[str, Any] | None = None,
    evidence_ids: list[str] | None = None,
    algorithm_version: str = "1",
    uncertainty_transform: dict[str, Any] | None = None,
    validation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "kind": kind,
        "operation": operation,
        "algorithm_version": str(algorithm_version),
        "inputs": list(dict.fromkeys(inputs)),
        "outputs": list(dict.fromkeys(outputs)),
        "parameters": dict(parameters or {}),
        "evidence_ids": list(evidence_ids or []),
        "software": {"package": "metron", "version": _software_version()},
        "uncertainty_transform": uncertainty_transform,
        "validation": validation or {},
    }


def _observation_ids(common: dict[str, Any]) -> list[str]:
    ids = [str(item["id"]) for item in common.get("observations", []) if isinstance(item, dict) and item.get("id")]
    ref = common.get("observations_ref") or {}
    if isinstance(ref, dict) and isinstance(ref.get("observation_ids"), list):
        for item in ref["observation_ids"]:
            if isinstance(item, str) and item not in ids:
                ids.append(item)
    return ids


def _observation_node_map(common: dict[str, Any], analysis_id: str) -> tuple[dict[str, str], list[str]]:
    """Return evidence-id -> DAG node-id map and node ids for observation nodes."""
    mapping: dict[str, str] = {}
    node_ids: list[str] = []
    observations = common.get("observations") or []
    if observations:
        for observation in observations:
            obs_id = str(observation["id"])
            node_id = f"observation:{obs_id}"
            mapping[obs_id] = node_id
            if node_id not in node_ids:
                node_ids.append(node_id)
        return mapping, node_ids
    ref = common.get("observations_ref") or {}
    obs_ids = ref.get("observation_ids") if isinstance(ref, dict) else None
    aggregate_id = f"observations:{analysis_id}"
    if isinstance(obs_ids, list) and obs_ids:
        for obs_id in obs_ids:
            mapping[str(obs_id)] = aggregate_id
    node_ids.append(aggregate_id)
    return mapping, node_ids


def _evidence_inputs(evidence_ids: list[str], mapping: dict[str, str], aggregate_id: str) -> list[str]:
    inputs: list[str] = []
    for evidence_id in evidence_ids:
        node_id = mapping.get(evidence_id)
        if node_id is None:
            # Missing evidence is not hidden: point at the aggregate/source so
            # validation can report the unresolved reference explicitly.
            node_id = aggregate_id
        if node_id not in inputs:
            inputs.append(node_id)
    return inputs or [aggregate_id]


def _summary_value(value: Any, unit: Any) -> str:
    if value is None:
        return "indeterminate"
    if isinstance(value, list):
        rendered = ", ".join(f"{item:.4g}" if isinstance(item, (int, float)) else str(item) for item in value)
    elif isinstance(value, (int, float)):
        rendered = f"{value:.4g}"
    else:
        rendered = str(value)
    return f"{rendered} {unit}".strip() if unit else rendered


def _claim(
    analysis_id: str,
    claim_id: str,
    claim_type: str,
    statement: str,
    *,
    evidence_ids: list[str],
    measurement_ids: list[str],
    model_ids: list[str],
    derivation_node_ids: list[str],
    assumptions: list[str],
    alternatives: list[dict[str, Any]],
    falsifiers: list[str],
    validation: list[str],
    status: str,
    uncertainty: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": CLAIM_SCHEMA_VERSION,
        "contract": CLAIM_CONTRACT,
        "id": claim_id,
        "analysis_id": analysis_id,
        "claim_type": claim_type,
        "statement": statement,
        "status": status,
        "evidence_ids": sorted(set(evidence_ids)),
        "measurement_ids": sorted(set(measurement_ids)),
        "model_ids": sorted(set(model_ids)),
        "derivation_node_ids": sorted(set(derivation_node_ids)),
        "assumptions": list(dict.fromkeys(assumptions)),
        "alternatives": alternatives,
        "falsifiers": falsifiers,
        "validation": validation,
        "uncertainty": uncertainty or {
            "status": "see_measurement_uncertainty_semantics",
            "note": "Claim support is model-dependent; statistical intervals are not total physical uncertainty.",
        },
        "validity_scope": "supported under the listed assumptions and validation checks; not proof of mechanism",
        "challenges": [],
    }


def _measurement_uncertainty(measurements: dict[str, dict[str, Any]], measurement_ids: list[str]) -> dict[str, Any]:
    entries = []
    for measurement_id in measurement_ids:
        measurement = measurements.get(measurement_id)
        if not measurement:
            continue
        semantics = measurement.get("uncertainty_semantics") or {}
        entries.append({
            "measurement_id": measurement_id,
            "value": measurement.get("value"),
            "unit": measurement.get("unit"),
            "uncertainty": measurement.get("uncertainty"),
            "status": semantics.get("status"),
            "interpretation": semantics.get("interpretation"),
        })
    return {
        "measurements": entries,
        "note": "Statistical intervals cover model residual assumptions; model/structural/calibration uncertainty are not collapsed into a single confidence score.",
    }


def _status_from_warnings(measurements: dict[str, dict[str, Any]], measurement_ids: list[str], warnings: list[str]) -> str:
    if not measurement_ids:
        return "indeterminate"
    if all(measurements.get(item, {}).get("value") is None for item in measurement_ids):
        return "indeterminate"
    warning_text = " ".join(warnings).lower()
    if any(token in warning_text for token in ("low", "weak", "not detected", "failed", "fewer", "misspecified", "near zero")):
        return "provisional"
    return "supported_under_assumptions"


def _claims_for_mechanics(result: dict[str, Any], common: dict[str, Any], dag: dict[str, Any]) -> list[dict[str, Any]]:
    analysis_id = str(result.get("analysis_id") or common.get("analysis_id"))
    measurements = {item["id"]: item for item in common.get("measurements", []) if isinstance(item, dict)}
    warnings = list(common.get("warnings") or [])
    assumptions = list(common.get("assumptions") or [])
    claims: list[dict[str, Any]] = []
    node_lookup = _evidence_node_lookup(dag)
    mode = result.get("mode") or common.get("operation")
    oscillation = (result.get("domain_results") or {}).get("physics_oscillation")
    if mode == "motion":
        primary_ids = [item for item in ("gravity", "peak-acceleration", "bounce-count", "restitution") if item in measurements]
        evidence = [eid for item in primary_ids for eid in measurements[item].get("evidence_ids", [])]
        gravity = measurements.get("gravity")
        bounces = measurements.get("bounce-count")
        if gravity and gravity.get("value") is not None:
            statement = (
                f"The tracked trajectory is consistent with a ballistic constant-acceleration model "
                f"over the analyzed segment (fitted gravitational acceleration {_summary_value(gravity.get('value'), gravity.get('unit'))}; "
                f"{_summary_value(bounces.get('value'), bounces.get('unit')) if bounces else 'bounce count unavailable'})."
            )
            alternatives = [
                {"hypothesis": "constant-velocity linear motion", "status": "competing", "discriminator": "acceleration interval overlapping zero and linear residual fit"},
                {"hypothesis": "periodic constrained oscillation", "status": "suppressed_by_oscillation_check" if oscillation else "not_supported_by_primary_fit", "discriminator": "single sinusoid versus ballistic arc fit on both axes"},
                {"hypothesis": "tracking/calibration artifact", "status": "requires_review", "discriminator": "residual structure, coordinate-frame calibration, tracker source audit"},
            ]
            falsifiers = [
                "systematic residual curvature inconsistent with constant acceleration",
                "acceleration varying significantly within free-flight intervals",
                "an unmodeled collision or camera cut inside fitted arcs",
                "calibration inconsistency changing the inferred acceleration",
            ]
            validation = [
                f"evidence references resolved: {all(eid for eid in evidence)}",
                f"tracking status: {(common.get('observations_ref') or {}).get('tracking', {}).get('status', 'not recorded')}",
                "bounce events are model-based hypotheses, not ground truth",
            ] + [f"warning: {item}" for item in warnings[:5]]
            claims.append(_claim(
                analysis_id,
                "claim-ballistic-consistency",
                "model_consistency",
                statement,
                evidence_ids=evidence,
                measurement_ids=primary_ids,
                model_ids=[],
                derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in primary_ids],
                assumptions=assumptions + [
                    "motion is approximately planar in the calibrated/image plane",
                    "segmented tracking follows the same physical entity across the segment",
                ],
                alternatives=alternatives,
                falsifiers=falsifiers,
                validation=validation,
                status=_status_from_warnings(measurements, primary_ids, warnings),
                uncertainty=_measurement_uncertainty(measurements, primary_ids),
            ))
        if oscillation:
            period = measurements.get("oscillation-period")
            osc_ids = ["oscillation-period"] if period else []
            osc_evidence = period.get("evidence_ids", []) if period else []
            r2_note = period.get("note") if period else None
            claims.append(_claim(
                analysis_id,
                "claim-sinusoidal-oscillation",
                "model_consistency",
                "The tracked trajectory is consistent with a single dominant sinusoidal oscillation" + (
                    f" (period {_summary_value(period.get('value'), period.get('unit'))})." if period else "."
                ),
                evidence_ids=osc_evidence,
                measurement_ids=osc_ids,
                model_ids=["physics_oscillation"],
                derivation_node_ids=[node_lookup.get(f"model:{analysis_id}:physics_oscillation", "model:physics_oscillation")],
                assumptions=assumptions + ["single stationary sinusoid dominates the observed axis motion"],
                alternatives=[
                    {"hypothesis": "ballistic bounce motion", "status": "suppressed", "discriminator": "parabolic free-flight arcs versus single sinusoid"},
                    {"hypothesis": "multi-mode or amplitude-modulated motion", "status": "not_tested", "discriminator": "residual periodogram and harmonic components"},
                ],
                falsifiers=[
                    "systematic residual structure beyond the single sinusoid",
                    "competing ballistic or multi-mode model explaining the data comparably",
                    "frequency drift or damping not modeled by constant amplitude",
                ],
                validation=[r2_note or "oscillation fit evaluated by sinusoid periodogram", *[f"warning: {item}" for item in warnings[:3]]],
                status="supported_under_assumptions" if period else "provisional",
                uncertainty=_measurement_uncertainty(measurements, osc_ids),
            ))
        # Indeterminate mass-dependent claim
        mass_ids = [item for item in ("peak-momentum", "peak-kinetic-energy", "impulse") if item in measurements]
        if mass_ids and all(measurements[item].get("value") is None for item in mass_ids):
            evidence = [eid for item in mass_ids for eid in measurements[item].get("evidence_ids", [])]
            claims.append(_claim(
                analysis_id,
                "claim-momentum-energy-indeterminate",
                "identifiability",
                "Momentum, impulse and kinetic energy are indeterminate because mass was not supplied; no default mass was assumed.",
                evidence_ids=evidence,
                measurement_ids=mass_ids,
                model_ids=[],
                derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in mass_ids],
                assumptions=["momentum p=mv and energy require a known constant mass"],
                alternatives=[
                    {"hypothesis": "user supplies a measured mass", "status": "resolves_indeterminacy", "discriminator": "independent mass measurement with uncertainty"},
                ],
                falsifiers=["a supplied or independently measured mass would make these quantities identifiable"],
                validation=["mass parameter origin recorded as unidentifiable"],
                status="indeterminate",
                uncertainty=_measurement_uncertainty(measurements, mass_ids),
            ))
    elif mode == "growth":
        ids = [item for item in ("area-change", "growth-rate", "growth-r2", "area-rate") if item in measurements]
        if ids:
            evidence = [eid for item in ids for eid in measurements[item].get("evidence_ids", [])]
            area = measurements.get("area-change")
            rate = measurements.get("growth-rate")
            r2 = measurements.get("growth-r2") or measurements.get("area-r2")
            if rate and rate.get("value") is not None:
                statement = (
                    f"Projected area of the segmented plant/object is consistent with positive growth over the observed window "
                    f"(area change {_summary_value(area.get('value'), area.get('unit')) if area else 'see measurements'}, "
                    f"fitted exponential rate {_summary_value(rate.get('value'), rate.get('unit'))})."
                )
            else:
                statement = (
                    f"Projected area of the segmented region changed by {_summary_value(area.get('value'), area.get('unit')) if area else 'an unresolved amount'} over the observed window; "
                    "an exponential growth model was not identified."
                )
            claims.append(_claim(
                analysis_id,
                "claim-plant-growth",
                "model_consistency",
                statement,
                evidence_ids=evidence,
                measurement_ids=ids,
                model_ids=[],
                derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in ids],
                assumptions=assumptions + [
                    "segmented projected area is a proxy for visible plant structure, not biomass",
                    "camera viewpoint and illumination do not dominate area changes",
                ],
                alternatives=[
                    {"hypothesis": "linear or saturating growth", "status": "competing", "discriminator": "phase-specific growth rates and model comparison"},
                    {"hypothesis": "segmentation/lighting drift", "status": "requires_review", "discriminator": "color/luminance stability and independent mask audit"},
                ],
                falsifiers=[
                    "area change explained by lighting or segmentation threshold drift",
                    "exponential rate interval overlapping zero or R² showing misspecification",
                    "scene cut or changed camera perspective inside the fitted interval",
                ],
                validation=[f"fit R² descriptive value: {r2.get('value') if r2 else 'not reported'}", *[f"warning: {item}" for item in warnings[:5]]],
                status=_status_from_warnings(measurements, ids, warnings),
                uncertainty=_measurement_uncertainty(measurements, ids),
            ))
    elif mode == "color":
        ids = [item for item in ("delta-e-max", "brightness-change", "hue-shift", "brightness-half-life") if item in measurements]
        if ids:
            evidence = [eid for item in ids for eid in measurements[item].get("evidence_ids", [])]
            delta_e = measurements.get("delta-e-max")
            claims.append(_claim(
                analysis_id,
                "claim-colour-change",
                "observed_change",
                f"The selected region shows measurable RGB/Lab colour change "
                f"(maximum ΔE {_summary_value(delta_e.get('value'), delta_e.get('unit')) if delta_e else 'see measurements'}).",
                evidence_ids=evidence,
                measurement_ids=ids,
                model_ids=[],
                derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in ids],
                assumptions=assumptions + ["camera exposure and white balance are stable or do not dominate the measured change"],
                alternatives=[
                    {"hypothesis": "illumination or auto-exposure drift", "status": "requires_review", "discriminator": "reference patch or fixed-exposure control"},
                    {"hypothesis": "calibrated chemical concentration change", "status": "not_established", "discriminator": "calibrated absorbance/spectrum and kinetic model"},
                ],
                falsifiers=[
                    "change explained by exposure, white balance or lighting drift",
                    "no independent calibration connecting colour to concentration",
                ],
                validation=["video colour is reflected RGB light, not a calibrated absorbance spectrum", *[f"warning: {item}" for item in warnings[:4]]],
                status=_status_from_warnings(measurements, ids, warnings),
                uncertainty=_measurement_uncertainty(measurements, ids),
            ))
    elif mode == "particles":
        ids = [item for item in ("diffusion-coefficient", "anomalous-exponent", "msd-fit-r2", "particle-count") if item in measurements]
        if ids:
            evidence = [eid for item in ids for eid in measurements[item].get("evidence_ids", [])]
            alpha = measurements.get("anomalous-exponent")
            coeff = measurements.get("diffusion-coefficient")
            claims.append(_claim(
                analysis_id,
                "claim-diffusive-transport",
                "model_consistency",
                f"Tracked particle ensemble is consistent with a power-law mean-squared-displacement transport regime "
                f"(D {_summary_value(coeff.get('value'), coeff.get('unit')) if coeff else 'not reported'}, "
                f"anomalous exponent α {_summary_value(alpha.get('value'), alpha.get('unit')) if alpha else 'not reported'}).",
                evidence_ids=evidence,
                measurement_ids=ids,
                model_ids=[],
                derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in ids],
                assumptions=assumptions + ["particle identity linking is accurate over the observed lag times", "ensemble is stationary over the window"],
                alternatives=[
                    {"hypothesis": "directed flow or drift", "status": "competing", "discriminator": "velocity autocorrelation and drift-corrected MSD"},
                    {"hypothesis": "confinement/measurement localization noise", "status": "competing", "discriminator": "lag-time MSD curvature and localization error budget"},
                ],
                falsifiers=["α significantly away from the stated transport regime", "MSD fit residual structure or short-track bias", "tracking swaps mimicking diffusion"],
                validation=["identity linking is heuristic; MSD fit R² is descriptive", *[f"warning: {item}" for item in warnings[:4]]],
                status=_status_from_warnings(measurements, ids, warnings),
                uncertainty=_measurement_uncertainty(measurements, ids),
            ))
    elif mode == "photometry":
        ids = [item for item in ("period", "relative-variability", "amplitude", "periodicity-r2") if item in measurements]
        if ids:
            evidence = [eid for item in ids for eid in measurements[item].get("evidence_ids", [])]
            period = measurements.get("period")
            claims.append(_claim(
                analysis_id,
                "claim-periodic-flux",
                "model_consistency",
                "The aperture light curve shows a dominant sinusoidal component" + (
                    f" at period {_summary_value(period.get('value'), period.get('unit'))}." if period else "."
                ),
                evidence_ids=evidence,
                measurement_ids=ids,
                model_ids=[],
                derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in ids],
                assumptions=assumptions + ["camera brightness is stable and background annulus represents local background"],
                alternatives=[
                    {"hypothesis": "sampling alias or red noise", "status": "not_ruled_out", "discriminator": "false-alarm probability, window function, red-noise model comparison"},
                    {"hypothesis": "non-sinusoidal transient or eclipse", "status": "competing", "discriminator": "harmonic analysis and event shape fitting"},
                    {"hypothesis": "exposure/gain drift", "status": "requires_review", "discriminator": "reference star or fixed-exposure control"},
                ],
                falsifiers=["period disappears under detrending or jackknife", "red-noise/alias model explains the light curve equally well", "flux variability dominated by exposure drift"],
                validation=["video luminance is not calibrated radiometric flux or magnitude", *[f"warning: {item}" for item in warnings[:4]]],
                status=_status_from_warnings(measurements, ids, warnings),
                uncertainty=_measurement_uncertainty(measurements, ids),
            ))
    return claims


def _claims_for_domain(result: dict[str, Any], common: dict[str, Any], dag: dict[str, Any]) -> list[dict[str, Any]]:
    analysis_id = str(result.get("analysis_id") or common.get("analysis_id"))
    domain = str(result.get("domain") or common.get("domain") or "domain")
    operation = str(result.get("operation") or common.get("operation") or "analysis")
    measurements = {item["id"]: item for item in common.get("measurements", []) if isinstance(item, dict)}
    warnings = list(common.get("warnings") or [])
    assumptions = list(common.get("assumptions") or [])
    node_lookup = _evidence_node_lookup(dag)
    claims: list[dict[str, Any]] = []
    numeric_ids = [mid for mid, item in measurements.items() if item.get("value") is not None]
    if not numeric_ids:
        numeric_ids = list(measurements)
    primary_ids = numeric_ids[:4]
    evidence = [eid for mid in primary_ids for eid in measurements[mid].get("evidence_ids", [])]
    model_ids = [str(model.get("id")) for model in common.get("models", []) if isinstance(model, dict) and model.get("id")]
    primary = " ; ".join(
        f"{measurements[mid].get('quantity')} = {_summary_value(measurements[mid].get('value'), measurements[mid].get('unit'))}"
        for mid in primary_ids
    )
    model = (common.get("models") or [{}])[0]
    equation = model.get("equation") if isinstance(model, dict) else None
    statement = f"{domain}.{operation} analysis estimates {primary}" + (f" under model {equation}." if equation else ".")
    validation = [
        f"observation count: {len(common.get('observations', []))}",
        f"evidence references resolve: {all(measurements[mid].get('evidence_ids') for mid in primary_ids)}",
        *[f"warning: {item}" for item in warnings[:5]],
    ]
    status = _status_from_warnings(measurements, primary_ids, warnings)
    claims.append(_claim(
        analysis_id,
        f"claim-{domain}-{operation.replace('_', '-')}",
        "parameter_estimate",
        statement,
        evidence_ids=evidence,
        measurement_ids=primary_ids,
        model_ids=model_ids,
        derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}") for mid in primary_ids],
        assumptions=assumptions + [
            "observations and units match the declared input columns",
            "selected domain model is an adequate approximation within the observed range",
        ],
        alternatives=[
            {"hypothesis": "alternative model form or omitted variable", "status": "not_ruled_out", "discriminator": "model comparison with residual diagnostics and held-out prediction"},
            {"hypothesis": "calibration or sampling artifact", "status": "requires_review", "discriminator": "instrument calibration and sampling sensitivity analysis"},
        ],
        falsifiers=[
            "residual structure or held-out error inconsistent with the model",
            "calibration/unit error changing the estimated parameter",
            "a competing documented model explaining the observations comparably or better",
        ],
        validation=validation,
        status=status,
        uncertainty=_measurement_uncertainty(measurements, primary_ids),
    ))
    # Measurement-specific claims make every numeric measurement traceable.
    for mid in numeric_ids:
        measurement = measurements[mid]
        if mid in primary_ids and len(numeric_ids) <= 4:
            continue
        evidence_ids = list(measurement.get("evidence_ids") or [])
        claims.append(_claim(
            analysis_id,
            f"claim-measurement-{mid}",
            "measurement",
            f"{measurement.get('quantity')} is estimated as {_summary_value(measurement.get('value'), measurement.get('unit'))} "
            f"using {measurement.get('method')}.",
            evidence_ids=evidence_ids,
            measurement_ids=[mid],
            model_ids=model_ids if mid == primary_ids[0] else [],
            derivation_node_ids=[node_lookup.get(f"measurement:{analysis_id}:{mid}", f"measurement:{mid}")],
            assumptions=list(measurement.get("assumptions") or assumptions),
            alternatives=[
                {"hypothesis": "model or calibration bias", "status": "not_ruled_out", "discriminator": "sensitivity to model form, calibration and outliers"},
            ],
            falsifiers=[
                "recomputed value inconsistent under stated method/units",
                "evidence references failing to support the measurement",
            ],
            validation=["measurement uncertainty semantics: " + str((measurement.get("uncertainty_semantics") or {}).get("interpretation"))],
            status="indeterminate" if measurement.get("value") is None else (
                "provisional" if warnings else "supported_under_assumptions"
            ),
            uncertainty=_measurement_uncertainty(measurements, [mid]),
        ))
    return claims


def _claims_for_v3(result: dict[str, Any], common: dict[str, Any], dag: dict[str, Any]) -> list[dict[str, Any]]:
    # v3 envelopes have the same mechanics meaning; synthesize a motion-like result view.
    view = dict(result)
    view.setdefault("mode", "motion")
    return _claims_for_mechanics(view, common, dag) or _claims_for_domain(
        {**view, "domain": "mechanics", "operation": "video_kinematics"}, common, dag
    )


def _claims_for_report(result: dict[str, Any], common: dict[str, Any], dag: dict[str, Any]) -> list[dict[str, Any]]:
    return _claims_for_domain(
        {
            **result,
            "domain": common.get("domain") or "analysis",
            "operation": common.get("operation") or "report",
        },
        common,
        dag,
    )


def _evidence_node_lookup(dag: dict[str, Any]) -> dict[str, str]:
    if isinstance(dag.get("_lookup"), dict):
        return dag["_lookup"]
    lookup: dict[str, str] = {}
    for node in dag.get("nodes", []):
        node_id = node.get("id", "")
        lookup[node_id] = node_id
        for output in node.get("outputs", []):
            lookup[f"{node.get('kind')}:{output}"] = node_id
    return lookup


def compile_scientific_claims(
    result: dict[str, Any],
    common: dict[str, Any] | None = None,
    dag: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compile inspectable scientific claims for a supported result."""
    if not isinstance(result, dict):
        raise DerivationError("result must be a JSON object")
    common = common or result.get("common_evidence") or project_common_evidence(result)
    base_dag = dag or {"nodes": []}
    analysis_id = str(result.get("analysis_id") or common.get("analysis_id") or "")
    node_lookup: dict[str, str] = {}
    for node in base_dag.get("nodes", []):
        node_id = str(node.get("id"))
        node_lookup[node_id] = node_id
        for output in node.get("outputs", []):
            node_lookup[f"{node.get('kind')}:{output}"] = node_id
            node_lookup[f"{node.get('kind')}:{analysis_id}:{output}"] = node_id
    claim_dag = {**base_dag, "_lookup": node_lookup}
    kind = result.get("result_kind")
    if kind == "video_lab":
        claims = _claims_for_mechanics(result, common, claim_dag)
    elif kind == "domain_analysis":
        claims = _claims_for_domain(result, common, claim_dag)
    elif kind == "pipeline" or isinstance(result.get("world_model"), dict):
        claims = _claims_for_v3(result, common, claim_dag)
    else:
        claims = _claims_for_report(result, common, claim_dag)
    for claim in claims:
        claim["derivation_node_ids"] = sorted({
            node_lookup.get(node_id, node_id) for node_id in claim.get("derivation_node_ids", [])
        })
    return claims


def build_derivation_dag(
    result: dict[str, Any],
    *,
    common: dict[str, Any] | None = None,
    claims: list[dict[str, Any]] | None = None,
    validation_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a versioned derivation DAG for a supported result."""
    if not isinstance(result, dict):
        raise DerivationError("result must be a JSON object")
    common = common or result.get("common_evidence") or project_common_evidence(result)
    analysis_id = str(result.get("analysis_id") or common.get("analysis_id") or "")
    if not analysis_id:
        raise DerivationError("result requires analysis_id")
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def add_edge(source: str, target: str, relation: str) -> None:
        edges.append({"from": source, "to": target, "relation": relation})

    source_id = f"source:{analysis_id}"
    nodes.append(_node(
        source_id,
        "source_asset",
        "observation_ingestion",
        inputs=[],
        outputs=[analysis_id],
        parameters={"source": common.get("source"), "modality": common.get("modality")},
        algorithm_version="ingest-1",
    ))
    obs_map, observation_node_ids = _observation_node_map(common, analysis_id)
    aggregate_id = f"observations:{analysis_id}"
    if common.get("observations"):
        for observation in common["observations"]:
            obs_id = str(observation["id"])
            node_id = obs_map[obs_id]
            nodes.append(_node(
                node_id,
                "observation",
                str(common.get("modality") or "observation"),
                inputs=[source_id],
                outputs=[obs_id],
                parameters={
                    "coordinate_frame": observation.get("coordinate_frame"),
                    "timestamp_or_index": observation.get("timestamp_or_index"),
                    "source_id": observation.get("source_id"),
                },
                algorithm_version="1",
            ))
            add_edge(source_id, node_id, "ingested_from")
    else:
        ref = common.get("observations_ref") or {}
        tracking = ref.get("tracking") if isinstance(ref, dict) else {}
        nodes.append(_node(
            aggregate_id,
            "observation_set",
            "region_tracking" if common.get("modality") == "video" else "observation_extraction",
            inputs=[source_id],
            outputs=list(ref.get("observation_ids") or [f"count:{ref.get('count', 0)}"]) if isinstance(ref, dict) else [f"count:{len(_observation_ids(common))}"],
            parameters={
                "count": len(_observation_ids(common)),
                "coordinate_frame": ref.get("coordinate_frame") if isinstance(ref, dict) else None,
                "tracking": tracking,
                "result_field": ref.get("result_field") if isinstance(ref, dict) else None,
            },
            evidence_ids=_observation_ids(common),
            algorithm_version=str((tracking or {}).get("frame_stride", "1")) if isinstance(tracking, dict) else "1",
        ))
        add_edge(source_id, aggregate_id, "ingested_from")

    measurement_nodes: list[str] = []
    for measurement in common.get("measurements", []):
        if not isinstance(measurement, dict):
            continue
        mid = str(measurement.get("id"))
        node_id = f"measurement:{analysis_id}:{mid}"
        inputs = _evidence_inputs(list(measurement.get("evidence_ids") or []), obs_map, aggregate_id)
        nodes.append(_node(
            node_id,
            "measurement",
            str(measurement.get("method") or "measurement"),
            inputs=inputs,
            outputs=[mid],
            parameters={
                "quantity": measurement.get("quantity"),
                "value": measurement.get("value"),
                "unit": measurement.get("unit"),
                "coordinate_frame": measurement.get("coordinate_frame"),
                "status": measurement.get("status"),
                "parameter_origins": measurement.get("parameter_origins") or {},
                "assumptions": measurement.get("assumptions") or [],
                "limitations": measurement.get("limitations") or [],
            },
            evidence_ids=list(measurement.get("evidence_ids") or []),
            algorithm_version="1",
            uncertainty_transform=measurement.get("uncertainty_semantics"),
            validation={"status": measurement.get("status"), "evidence_status": measurement.get("evidence_status")},
        ))
        for input_node in inputs:
            if input_node != source_id:
                add_edge(input_node, node_id, "measured_from")
        measurement_nodes.append(node_id)

    model_nodes: list[str] = []
    for model in common.get("models", []):
        if not isinstance(model, dict):
            continue
        model_id = str(model.get("id"))
        node_id = f"model:{analysis_id}:{model_id}"
        inputs = _evidence_inputs(list(model.get("evidence_ids") or []), obs_map, aggregate_id)
        nodes.append(_node(
            node_id,
            "model_fit",
            str(model.get("equation") or "model"),
            inputs=inputs,
            outputs=[model_id],
            parameters={"parameters": model.get("parameters") or {}, "assumptions": model.get("assumptions") or []},
            evidence_ids=list(model.get("evidence_ids") or []),
            algorithm_version="1",
        ))
        for input_node in inputs:
            if input_node != source_id:
                add_edge(input_node, node_id, "fitted_from")
        model_nodes.append(node_id)

    event_nodes: list[str] = []
    for event in common.get("events", []):
        if not isinstance(event, dict):
            continue
        event_id = str(event.get("id"))
        node_id = f"event:{analysis_id}:{event_id}"
        inputs = _evidence_inputs(list(event.get("evidence_ids") or []), obs_map, aggregate_id)
        nodes.append(_node(
            node_id,
            "event_hypothesis",
            str(event.get("type") or "event"),
            inputs=inputs,
            outputs=[event_id],
            parameters={"time": event.get("time"), "status": event.get("status"), "details": event.get("details") or {}},
            evidence_ids=list(event.get("evidence_ids") or []),
            algorithm_version="1",
        ))
        for input_node in inputs:
            if input_node != source_id:
                add_edge(input_node, node_id, "hypothesized_from")
        event_nodes.append(node_id)

    validation_checks: dict[str, Any]
    if validation_result is not None:
        validation_checks = validation_result
    else:
        try:
            validate_common_evidence(common)
            validation_checks = {"valid": True, "errors": [], "checked_contract": common.get("contract")}
        except ValueError as error:
            validation_checks = {"valid": False, "errors": [str(error)], "checked_contract": common.get("contract")}
    validation_inputs = measurement_nodes + model_nodes + event_nodes
    validation_node_id = f"validation:{analysis_id}"
    nodes.append(_node(
        validation_node_id,
        "validation",
        "evidence_and_semantic_validation",
        inputs=validation_inputs,
        outputs=[f"validation:{analysis_id}"],
        parameters={
            "evidence_resolved": validation_checks.get("valid", False),
            "indeterminate_measurement_count": len(common.get("identifiability", {}).get("indeterminate_measurements", [])),
            "warning_count": len(common.get("warnings") or []),
            "limitations": list(common.get("limitations") or []),
        },
        validation=validation_checks,
        algorithm_version="common-evidence-validator-1",
    ))
    for input_node in validation_inputs:
        add_edge(input_node, validation_node_id, "validated_by")

    claim_nodes: list[str] = []
    for claim in claims or []:
        claim_node_id = f"claim:{claim['id']}"
        inputs = list(claim.get("derivation_node_ids") or [validation_node_id])
        nodes.append(_node(
            claim_node_id,
            "scientific_claim",
            str(claim.get("claim_type") or "claim"),
            inputs=inputs,
            outputs=[claim["id"]],
            parameters={
                "statement": claim.get("statement"),
                "status": claim.get("status"),
                "assumptions": claim.get("assumptions") or [],
                "alternatives": claim.get("alternatives") or [],
                "falsifiers": claim.get("falsifiers") or [],
                "validation": claim.get("validation") or [],
            },
            evidence_ids=list(claim.get("evidence_ids") or []),
            algorithm_version="claim-compiler-1",
            uncertainty_transform=claim.get("uncertainty"),
        ))
        for input_node in inputs:
            add_edge(input_node, claim_node_id, "supports_claim")
        add_edge(validation_node_id, claim_node_id, "validated_by")
        claim_nodes.append(claim_node_id)

    return {
        "schema_version": DERIVATION_SCHEMA_VERSION,
        "contract": DERIVATION_CONTRACT,
        "analysis_id": analysis_id,
        "source_kind": common.get("source_kind"),
        "domain": common.get("domain"),
        "operation": common.get("operation"),
        "nodes": nodes,
        "edges": edges,
        "validation": validation_checks,
        "counts": {
            "nodes": len(nodes),
            "edges": len(edges),
            "observations": len(observation_node_ids),
            "measurements": len(measurement_nodes),
            "models": len(model_nodes),
            "events": len(event_nodes),
            "claims": len(claim_nodes),
        },
        "reproducibility": {
            "software_version": _software_version(),
            "configuration": common.get("provenance") or {},
            "assumptions": common.get("assumptions") or [],
            "limitations": common.get("limitations") or [],
        },
    }


def build_knowledge_artifacts(result: dict[str, Any]) -> dict[str, Any]:
    """Build common evidence, claims and the complete derivation DAG for a result."""
    if not isinstance(result, dict):
        raise DerivationError("result must be a JSON object")
    common = result.get("common_evidence")
    if not isinstance(common, dict):
        common = project_common_evidence(result)
    base_dag = build_derivation_dag(result, common=common, claims=[])
    claims = compile_scientific_claims(result, common=common, dag=base_dag)
    dag = build_derivation_dag(result, common=common, claims=claims)
    return {"common_evidence": common, "derivation": dag, "claims": claims}


def invalidate_dependents(dag: dict[str, Any], changed_node_id: str) -> dict[str, Any]:
    """Return downstream nodes and claims affected by a changed node."""
    adjacency: dict[str, list[str]] = {}
    for edge in dag.get("edges", []):
        source = edge.get("from")
        target = edge.get("to")
        if isinstance(source, str) and isinstance(target, str):
            adjacency.setdefault(source, []).append(target)
    known = {node.get("id") for node in dag.get("nodes", []) if isinstance(node, dict)}
    if changed_node_id not in known:
        raise DerivationError(f"unknown derivation node {changed_node_id!r}")
    impacted: list[str] = []
    stack = list(adjacency.get(changed_node_id, []))
    seen: set[str] = {changed_node_id}
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        impacted.append(current)
        stack.extend(adjacency.get(current, []))
    nodes_by_id = {node.get("id"): node for node in dag.get("nodes", []) if isinstance(node, dict)}
    impacted_claims = [
        str(nodes_by_id[node_id].get("outputs", [node_id])[0])
        for node_id in impacted
        if nodes_by_id.get(node_id, {}).get("kind") == "scientific_claim"
    ]
    return {
        "changed_node_id": changed_node_id,
        "impacted_node_ids": sorted(impacted),
        "impacted_claim_ids": sorted(impacted_claims),
        "requires_recomputation": bool(impacted),
    }


__all__ = [
    "CLAIM_CONTRACT",
    "DERIVATION_CONTRACT",
    "DerivationError",
    "build_derivation_dag",
    "build_knowledge_artifacts",
    "compile_scientific_claims",
    "invalidate_dependents",
]
