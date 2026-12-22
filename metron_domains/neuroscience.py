"""Neuroscience domain: threshold-crossing spike detection and firing statistics.

This module provides a transparent baseline for extracellular voltage or
calcium-indicator traces: robust baseline/threshold estimation, upward
threshold-crossing event detection, firing rate with a Poisson normal
approximation, and inter-spike-interval statistics. It is not a spike-sorting
or deconvolution algorithm and does not claim single-unit isolation.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np

from .base import (
    DomainError,
    param_float,
    param_optional_float,
    build_domain_result,
    make_measurement,
    not_quantified,
    quantified,
    resolve_xy,
)

TIME_ALIASES = ["time_s", "time_ms", "time", "t", "seconds", "ms", "x"]
SIGNAL_ALIASES = [
    "voltage_mv", "voltage", "membrane_potential", "fluorescence", "df_f",
    "dfof", "calcium", "signal", "amplitude", "y",
]



def _spike_times_from_events(input_spec):
    """Return (times, duration_s) for spike-time inputs, else None."""
    if not isinstance(input_spec, dict):
        return None
    times = None
    keys = ("times", "spike_times", "t") if input_spec.get("type") == "events" else ("spike_times",)
    for key in keys:
        if input_spec.get(key) is not None:
            times = input_spec.get(key)
            break
    if times is None and input_spec.get("times") is not None and "y" not in input_spec and "signal" not in input_spec and "x" not in input_spec:
        times = input_spec.get("times")
    if times is None:
        return None
    duration = input_spec.get("duration_s", input_spec.get("duration"))
    try:
        duration_s = float(duration) if duration is not None else None
    except (TypeError, ValueError):
        duration_s = None
    return list(times), duration_s


def _spike_rate_from_events(event_times, duration_s, *, input_spec, analysis_id, parameters):
    """Rate and ISI statistics computed directly from supplied spike times."""
    parameters = parameters or {}
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    time_unit = str(parameters.get("time_unit") or (input_spec.get("time_unit") if isinstance(input_spec, dict) else "") or "s").strip().lower()
    if time_unit not in ("s", "ms"):
        raise DomainError("time_unit must be 's' or 'ms'")
    scale = 0.001 if time_unit == "ms" else 1.0
    try:
        times = sorted(float(value) * scale for value in event_times)
    except (TypeError, ValueError) as error:
        raise DomainError(f"spike times must be numeric: {error}") from error
    if any(not math.isfinite(value) for value in times):
        raise DomainError("spike times must be finite")
    deduped: list[float] = []
    duplicates = 0
    for value in times:
        if deduped and value == deduped[-1]:
            duplicates += 1
            continue
        deduped.append(value)
    times = deduped
    if duration_s is None:
        duration_s = param_optional_float(parameters, "duration_s")
    if duration_s is not None:
        duration_s = float(duration_s) * scale
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise DomainError("duration_s must be positive and finite")
    elif len(times) >= 2:
        duration_s = times[-1] - times[0]
    else:
        raise DomainError("spike-time input requires duration_s (or at least two distinct spike times)")
    if times and duration_s < (times[-1] - times[0]):
        raise DomainError("duration_s is shorter than the span of the supplied spike times")
    count = len(times)
    firing_rate = count / duration_s
    z_value = NormalDist().inv_cdf(0.5 + 0.5 * confidence_level)
    # build_domain_result requires at least one evidence reference per
    # measurement, even when the spike list is legitimately empty; the
    # synthetic zero-time observation below provides it.
    observations = [f"obs-{index}" for index in range(count)] or ["obs-0"]
    warnings: list[str] = []
    if duplicates:
        warnings.append(f"collapsed {duplicates} duplicate spike time(s)")
    if count == 0:
        warnings.append("no spike times supplied; zero firing rate over the stated duration")
    assumptions = [
        "supplied spike times are complete detections (no missed/false events)",
        "spike counts follow a stationary Poisson process over the observation window",
    ]
    rate_status = (
        quantified("poisson_normal_approximation", confidence_level, assumptions)
        if count > 0 else
        not_quantified("zero spikes observed; Poisson upper confidence limit is not reported by the normal approximation")
    )
    measurements = [
        make_measurement(
            "spike-count", "neuroscience.spike_count", [float(count)],
            uncertainty_status=not_quantified("supplied event count is exact for the given spike list"),
            unit="events", method="direct_count_of_supplied_spike_times",
            evidence_ids=observations,
            limitations=["count depends on the upstream detector that produced the spike times"],
        ),
        make_measurement(
            "firing-rate", "neuroscience.firing_rate", [float(firing_rate)],
            uncertainty=[float(z_value * math.sqrt(count) / duration_s)] if count > 0 else None,
            uncertainty_status=rate_status,
            unit="Hz", method="count_over_duration_poisson_normal",
            evidence_ids=observations,
            limitations=[
                "assumes stationary Poisson firing over the stated duration",
                "normal approximation is poor for very small spike counts",
            ],
        ),
    ]
    intervals = [b - a for a, b in zip(times, times[1:])]
    mean_isi = sum(intervals) / len(intervals) if intervals else None
    mean_isi_half_width = None
    isi_cv = None
    if len(intervals) >= 2 and mean_isi is not None:
        variance_u = sum((v - mean_isi) ** 2 for v in intervals) / (len(intervals) - 1)
        mean_isi_half_width = float(_student_t_critical(1.0 - confidence_level, len(intervals) - 1) * math.sqrt(variance_u / len(intervals)))
        variance_p = sum((v - mean_isi) ** 2 for v in intervals) / len(intervals)
        if mean_isi > 0.0:
            isi_cv = math.sqrt(variance_p) / mean_isi
    if mean_isi is not None:
        measurements.append(make_measurement(
            "mean-isi", "neuroscience.mean_inter_spike_interval", [float(mean_isi)],
            uncertainty=[mean_isi_half_width] if mean_isi_half_width is not None else None,
            uncertainty_status=(
                quantified("student_t_interval_over_inter_spike_intervals", confidence_level,
                           ["consecutive inter-spike intervals are independent and identically distributed"])
                if mean_isi_half_width is not None else
                not_quantified("at least two inter-spike intervals are required for an interval")
            ),
            unit="s", method="difference_of_consecutive_supplied_spike_times",
            evidence_ids=observations,
            limitations=["intervals are computed from the supplied spike times as given"],
        ))
        measurements.append(make_measurement(
            "isi-cv", "neuroscience.isi_coefficient_of_variation", [float(isi_cv)] if isi_cv is not None else None,
            uncertainty_status=not_quantified("ISI coefficient of variation is descriptive without a sampling interval here"),
            unit="dimensionless", method="population_std_over_mean_isi",
            evidence_ids=observations,
            limitations=["small spike counts bias ISI CV; no confidence interval is reported"],
        ))
    else:
        measurements.append(make_measurement(
            "mean-isi", "neuroscience.mean_inter_spike_interval", None,
            uncertainty_status=not_quantified("fewer than two spikes supplied"),
            unit="s", method="difference_of_consecutive_supplied_spike_times",
            evidence_ids=observations,
            limitations=["inter-spike intervals require at least two spikes"],
        ))
        measurements.append(make_measurement(
            "isi-cv", "neuroscience.isi_coefficient_of_variation", None,
            uncertainty_status=not_quantified("fewer than two spikes supplied"),
            unit="dimensionless", method="population_std_over_mean_isi",
            evidence_ids=observations,
            limitations=["inter-spike interval variability requires at least two spikes"],
        ))
    events = [{
        "id": f"spike-{n}", "event_type": "spike", "time": tvalue,
        "crossing_time_s": None, "peak_value": None, "threshold": None,
        "event_status": "provisional", "confidence": None,
        "confidence_basis": None, "evidence_observation_ids": [f"obs-{n - 1}"],
    } for n, tvalue in enumerate(times, start=1)]
    return build_domain_result(
        analysis_id=analysis_id,
        domain="neuroscience",
        operation="spike_rate",
        x=times if count else [0.0],
        y=[1.0] * count if count else [0.0],
        x_label="time_s",
        y_label="spike_event",
        parameters={**parameters, "time_unit": time_unit, "duration_s": duration_s},
        measurements=measurements,
        models=[{
            "model": "spike_time_count",
            "duration_s": duration_s,
            "spike_count": count,
            "firing_rate_hz": firing_rate,
            "mean_isi_s": mean_isi,
            "isi_cv": isi_cv,
            "duplicate_times_collapsed": duplicates,
            "observation_count": count,
            "confidence_level": confidence_level,
        }],
        events=events,
        warnings=warnings,
        limitations=[
            "spike times are taken as given; detection/thresholding quality is the caller's responsibility",
            "firing-rate interval assumes stationary Poisson counts",
        ],
        provenance={"estimator": "direct_count_of_supplied_spike_times", "time_unit": time_unit},
    )


def analyze_spike_rate(
    input_spec: Any,
    *,
    analysis_id: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parameters = parameters or {}
    _events = _spike_times_from_events(input_spec)
    if _events is not None:
        _times_in, _duration_in = _events
        return _spike_rate_from_events(
            _times_in, _duration_in,
            input_spec=input_spec, analysis_id=analysis_id, parameters=parameters,
        )
    notes: list[str] = []
    xs, ys, x_label, y_label = resolve_xy(input_spec, parameters, x_aliases=TIME_ALIASES, y_aliases=SIGNAL_ALIASES, notes=notes)
    if len(xs) < 5:
        raise DomainError("spike_rate analysis requires at least five observations")
    confidence_level = param_float(parameters, "confidence_level", 0.95)
    if not 0.0 < confidence_level < 1.0:
        raise DomainError("confidence_level must be strictly between 0 and 1")
    time_unit = str(parameters.get("time_unit") or "").strip().lower()
    if not time_unit:
        lowered = x_label.strip().lower()
        time_unit = "ms" if lowered in ("ms", "time_ms", "milliseconds") or lowered.endswith("_ms") else "s"
    if time_unit not in ("s", "ms"):
        raise DomainError("time_unit must be 's' or 'ms'")
    scale = 0.001 if time_unit == "ms" else 1.0
    times = [value * scale for value in xs]
    x_label_seconds = "time_s"
    order = sorted(range(len(times)), key=lambda index: times[index])
    times = [times[index] for index in order]
    ys = [ys[index] for index in order]
    if any(second < first for first, second in zip(times, times[1:])):
        raise DomainError("spike_rate time values must be non-decreasing")
    # Real acquisition exports sometimes repeat a timestamp (duplicate rows or
    # an appended sentinel sample). Collapse exact duplicates by averaging the
    # signal so the trace remains analyzable and the collapse is reported.
    dedup_times: list[float] = []
    dedup_ys: list[float] = []
    collapsed_duplicates = 0
    position = 0
    while position < len(times):
        end = position
        total = float(ys[position])
        while end + 1 < len(times) and times[end + 1] == times[position]:
            end += 1
            total += float(ys[end])
        dedup_times.append(float(times[position]))
        dedup_ys.append(total / (end - position + 1))
        collapsed_duplicates += end - position
        position = end + 1
    times = dedup_times
    ys = dedup_ys
    if any(second <= first for first, second in zip(times, times[1:])):
        raise DomainError("spike_rate time values must be strictly increasing after collapsing duplicates")
    duration = times[-1] - times[0]
    if duration <= 0.0:
        raise DomainError("spike_rate requires a positive time span")
    values = np.asarray(ys, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        baseline = float(np.median(values))
        deviations = np.abs(values - baseline)
        mad = float(np.median(deviations))
        robust_sigma = 1.4826 * mad
        if not (math.isfinite(baseline) and math.isfinite(mad) and math.isfinite(robust_sigma)):
            raise DomainError("signal magnitudes are too large for robust threshold estimation")
        if robust_sigma <= 0.0:
            standard_deviation = float(np.std(values))
            if not math.isfinite(standard_deviation):
                raise DomainError("signal magnitudes are too large for robust threshold estimation")
            if standard_deviation <= 0.0:
                raise DomainError("signal is constant; spike threshold cannot be determined")
            robust_sigma = standard_deviation
    threshold_parameter = param_optional_float(parameters, "threshold")
    if threshold_parameter is not None:
        threshold = threshold_parameter
        if not math.isfinite(threshold):
            raise DomainError("threshold must be finite")
        threshold_method = "user_supplied_threshold"
    else:
        threshold_sigma = param_float(parameters, "threshold_sigma", 4.5)
        if not math.isfinite(threshold_sigma) or threshold_sigma <= 0.0:
            raise DomainError("threshold_sigma must be positive and finite")
        threshold = baseline + threshold_sigma * robust_sigma
        if not math.isfinite(threshold):
            raise DomainError("spike threshold is not finite; input magnitudes are too large")
        threshold_method = f"robust_baseline_plus_{threshold_sigma:g}_sigma_mad"
    min_interval_s = param_float(parameters, "min_interval_s", 0.0)
    if not math.isfinite(min_interval_s) or min_interval_s < 0.0:
        raise DomainError("min_interval_s must be finite and non-negative")

    # Upward threshold crossings with a lower re-arm threshold (hysteresis) so
    # a single noisy burst is not split into multiple events.
    rearm_threshold = (
        baseline + 0.5 * (threshold - baseline) if threshold > baseline else threshold
    )
    candidates: list[dict[str, Any]] = []
    index = 1
    count = len(times)
    while index < count:
        if ys[index - 1] <= threshold < ys[index]:
            crossing_index = index
            peak_index = index
            cursor = index
            while cursor < count and ys[cursor] > rearm_threshold:
                if ys[cursor] > ys[peak_index]:
                    peak_index = cursor
                cursor += 1
            candidates.append({
                "peak_index": peak_index,
                "crossing_index": crossing_index,
                "time_s": float(times[peak_index]),
                "peak_value": float(ys[peak_index]),
                "crossing_time_s": float(
                    times[crossing_index - 1]
                    + (threshold - ys[crossing_index - 1])
                    / max(ys[crossing_index] - ys[crossing_index - 1], 1e-12)
                    * (times[crossing_index] - times[crossing_index - 1])
                ),
            })
            index = cursor
            continue
        index += 1
    spikes: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: item["time_s"]):
        if spikes and candidate["time_s"] - spikes[-1]["time_s"] < min_interval_s:
            if candidate["peak_value"] > spikes[-1]["peak_value"]:
                spikes[-1] = candidate
            continue
        spikes.append(candidate)
    spike_count = len(spikes)
    firing_rate = spike_count / duration
    z_value = NormalDist().inv_cdf(0.5 + 0.5 * confidence_level)
    if spike_count > 0:
        rate_half_width = float(z_value * math.sqrt(spike_count) / duration)
        rate_status = quantified(
            "poisson_normal_approximation",
            confidence_level,
            [
                "spike counts follow a stationary Poisson process over the observation window",
                "detections are complete above the fixed threshold (no false positives/negatives)",
                "intervals use a normal approximation to the Poisson rate",
            ],
        )
    else:
        rate_half_width = None
        rate_status = not_quantified(
            "zero spikes observed; Poisson upper confidence limit is not reported by the normal approximation"
        )
    inter_spike_intervals = [
        later["time_s"] - earlier["time_s"] for earlier, later in zip(spikes, spikes[1:])
    ]
    mean_isi = sum(inter_spike_intervals) / len(inter_spike_intervals) if inter_spike_intervals else None
    mean_isi_half_width = None
    if len(inter_spike_intervals) >= 2 and mean_isi is not None:
        variance = sum((value - mean_isi) ** 2 for value in inter_spike_intervals) / (
            len(inter_spike_intervals) - 1
        )
        isi_from_t = _student_t_critical(1.0 - confidence_level, len(inter_spike_intervals) - 1)
        mean_isi_half_width = float(isi_from_t * math.sqrt(variance / len(inter_spike_intervals)))
    isi_cv = None
    if len(inter_spike_intervals) >= 2 and mean_isi is not None and mean_isi > 0.0:
        variance = sum((value - mean_isi) ** 2 for value in inter_spike_intervals) / len(
            inter_spike_intervals
        )
        isi_cv = math.sqrt(variance) / mean_isi
    observations = [f"obs-{index}" for index in range(count)]
    events: list[dict[str, Any]] = []
    for number, spike in enumerate(spikes, start=1):
        peak = int(spike["peak_index"])
        local = observations[max(0, peak - 1): min(count, peak + 2)]
        events.append({
            "id": f"spike-{number}",
            "event_type": "spike",
            "time": spike["time_s"],
            "crossing_time_s": spike["crossing_time_s"],
            "peak_value": spike["peak_value"],
            "threshold": threshold,
            "event_status": "provisional",
            "confidence": None,
            "confidence_basis": None,
            "evidence_observation_ids": local,
        })
    warnings: list[str] = []
    if collapsed_duplicates > 0:
        warnings.append(
            f"collapsed {collapsed_duplicates} duplicate timestamp sample(s) by averaging signal values"
        )
    if spike_count == 0:
        warnings.append(
            "no upward threshold crossings detected; zero firing rate depends on the chosen threshold"
        )
    if spike_count > 0 and spike_count < 5:
        warnings.append(
            f"only {spike_count} spike event(s) detected; rate interval and ISI statistics are unstable"
        )
    if count < 10:
        warnings.append("short trace; firing-rate stationarity is not testable")
    measurements = [
        make_measurement(
            "spike-count", "neuroscience.spike_count", [float(spike_count)],
            uncertainty_status=not_quantified("detected event count is threshold-dependent, not a sampled continuous quantity"),
            unit="events", method=threshold_method,
            evidence_ids=observations,
            limitations=[
                "count depends on threshold, sampling rate, and minimum-interval setting",
                "one event is assigned to each contiguous supra-threshold interval",
            ],
        ),
        make_measurement(
            "firing-rate", "neuroscience.firing_rate", [float(firing_rate)],
            uncertainty=[rate_half_width] if rate_half_width is not None else None,
            uncertainty_status=rate_status,
            unit="Hz", method="threshold_crossing_count_over_duration_poisson_normal",
            evidence_ids=observations,
            limitations=[
                "assumes stationary Poisson firing and complete detection above threshold",
                "normal approximation is poor for very small spike counts",
                "threshold-dependent detection; no spike sorting or deconvolution is performed",
            ],
        ),
    ]
    if mean_isi is not None:
        measurements.append(make_measurement(
            "mean-isi", "neuroscience.mean_inter_spike_interval", [float(mean_isi)],
            uncertainty=[mean_isi_half_width] if mean_isi_half_width is not None else None,
            uncertainty_status=(
                quantified(
                    "student_t_interval_over_inter_spike_intervals", confidence_level,
                    ["consecutive inter-spike intervals are independent and identically distributed"],
                )
                if mean_isi_half_width is not None else
                not_quantified("at least two inter-spike intervals are required for an interval")
            ),
            unit="s", method="difference_of_consecutive_detected_spike_times",
            evidence_ids=observations,
            limitations=["event times are peak-sample times on the input sampling grid"],
        ))
        measurements.append(make_measurement(
            "isi-cv", "neuroscience.isi_coefficient_of_variation", [float(isi_cv)] if isi_cv is not None else None,
            uncertainty_status=not_quantified("ISI coefficient of variation is descriptive without a sampling interval here"),
            unit="dimensionless", method="population_std_over_mean_isi",
            evidence_ids=observations,
            limitations=["small spike counts bias ISI CV downward/upward; no confidence interval is reported"],
        ))
    else:
        measurements.append(make_measurement(
            "mean-isi", "neuroscience.mean_inter_spike_interval", None,
            uncertainty_status=not_quantified("fewer than two spikes detected"),
            unit="s", method="difference_of_consecutive_detected_spike_times",
            evidence_ids=observations,
            limitations=["inter-spike intervals require at least two detected spikes"],
        ))
        measurements.append(make_measurement(
            "isi-cv", "neuroscience.isi_coefficient_of_variation", None,
            uncertainty_status=not_quantified("fewer than two spikes detected"),
            unit="dimensionless", method="population_std_over_mean_isi",
            evidence_ids=observations,
            limitations=["inter-spike interval variability requires at least two detected spikes"],
        ))
    return build_domain_result(
        analysis_id=analysis_id,
        domain="neuroscience",
        operation="spike_rate",
        x=times,
        y=ys,
        x_label=x_label_seconds,
        y_label=y_label,
        parameters={**parameters, "time_unit": time_unit, "resolved_threshold": threshold},
        measurements=measurements,
        models=[{
            "model": "threshold_crossing_spike_detector",
            "baseline": baseline,
            "robust_sigma_mad": robust_sigma,
            "threshold": threshold,
            "threshold_method": threshold_method,
            "min_interval_s": min_interval_s,
            "duration_s": duration,
            "duplicate_timestamps_collapsed": collapsed_duplicates,
            "spike_count": spike_count,
            "firing_rate_hz": firing_rate,
            "mean_isi_s": mean_isi,
            "isi_cv": isi_cv,
            "observation_count": count,
            "nominal_sampling_interval_s": (
                float(np.median(np.diff(np.asarray(times, dtype=np.float64))))
                if count > 1 else None
            ),
            "confidence_level": confidence_level,
        }],
        events=events,
        warnings=notes + warnings,
        limitations=[
            "threshold-crossing detection is sensitive to baseline drift, noise, and threshold choice",
            "a calcium indicator/voltage trace is not ground-truth single-unit spiking; deconvolution/sorting are out of scope",
            "firing-rate interval assumes stationary Poisson counts; bursty/refractory dynamics violate this",
            "time_unit inference defaults to seconds unless ms is explicit in parameters or column label",
        ],
        provenance={"estimator": "mad_threshold_upward_crossings", "time_unit": time_unit},
    )


def _student_t_critical(alpha: float, degrees_of_freedom: int) -> float:
    from metron_api.stats import t_critical_two_sided

    try:
        return t_critical_two_sided(alpha, float(degrees_of_freedom))
    except ValueError as error:
        raise DomainError(str(error)) from error


__all__ = ["SIGNAL_ALIASES", "TIME_ALIASES", "analyze_spike_rate"]
