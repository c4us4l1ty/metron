"""Channel-alignment request handling shared by sync and async analyses.

Supports both an inline numeric series and a stored WAV audio channel. Audio
alignment returns the same matched-pair/skew diagnostics as a numeric series
plus descriptive motion-correlation coefficients; it never implies physical
coupling by itself.
"""

from __future__ import annotations

import math
from typing import Any

from metron_video.audio import AudioError, wav_envelope
from metron_video.channels import ChannelError, align_channels

from .audio_store import AudioLookupError, load_audio_record, resolve_audio_path


def _pearson(first: list[float], second: list[float]) -> float | None:
    if len(first) < 3 or len(first) != len(second):
        return None
    mean_x = sum(first) / len(first)
    mean_y = sum(second) / len(second)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(first, second))
    var_x = sum((x - mean_x) ** 2 for x in first)
    var_y = sum((y - mean_y) ** 2 for y in second)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    return float(cov / math.sqrt(var_x * var_y))


def _motion_correlation(
    envelope: dict[str, Any],
    matched_pairs: tuple[tuple[float, float, float], ...],
) -> dict[str, Any]:
    observations = [
        item for item in envelope.get("world_model", {}).get("observations", [])
        if isinstance(item, dict) and isinstance(item.get("coordinates"), (list, tuple))
        and len(item["coordinates"]) >= 2
    ]
    ordered = sorted(observations, key=lambda item: float(item.get("timestamp_s", 0.0)))
    speed_by_time: dict[float, float] = {}
    vertical_by_time: dict[float, float] = {}
    # First-order differences keyed by the *observation* timestamps. Speeds
    # previously lived on midpoints between observations, which can never
    # equal a matched track timestamp on a uniform track — every sample then
    # missed and the correlation silently reported zero samples.
    for index, item in enumerate(ordered):
        if len(ordered) < 2:
            break
        neighbor = ordered[index + 1] if index == 0 else ordered[index - 1]
        try:
            t = float(item["timestamp_s"])
            t_neighbor = float(neighbor["timestamp_s"])
            dx = float(item["coordinates"][0]) - float(neighbor["coordinates"][0])
            dy = float(item["coordinates"][1]) - float(neighbor["coordinates"][1])
        except (TypeError, ValueError):
            continue
        dt = t - t_neighbor
        if dt == 0.0:
            continue
        key = round(t, 9)
        speed_by_time[key] = math.hypot(dx, dy) / abs(dt)
        vertical_by_time[key] = dy / dt
    if not matched_pairs or not speed_by_time:
        return {
            "samples": 0,
            "pearson_r_speed": None,
            "pearson_r_vertical_speed": None,
            "note": "temporal correlation is descriptive; it does not establish physical coupling",
        }
    signal: list[float] = []
    speed_values: list[float] = []
    vertical_values: list[float] = []
    step = 0.0
    if len(speed_by_time) >= 2:
        stamps = sorted(speed_by_time)
        step = (stamps[-1] - stamps[0]) / max(1, len(stamps) - 1)
    for track_time, _series_time, value in matched_pairs:
        key = round(float(track_time), 9)
        if key not in speed_by_time and step > 0.0:
            # Tolerant fallback for resampled/quantized clocks: accept the
            # nearest observation only when it is within half a sample step.
            nearest = min(speed_by_time, key=lambda candidate: abs(candidate - track_time))
            if abs(nearest - track_time) <= 0.5 * step:
                key = nearest
        if key not in speed_by_time:
            continue
        signal.append(float(value))
        speed_values.append(speed_by_time[key])
        vertical_values.append(vertical_by_time[key])
    return {
        "samples": len(signal),
        "pearson_r_speed": _pearson(signal, speed_values),
        "pearson_r_vertical_speed": _pearson(signal, vertical_values),
        "note": "temporal correlation is descriptive; it does not establish physical coupling",
    }


def align_channel_spec(
    channel: Any,
    envelope: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Align an inline series or stored audio channel to ``envelope`` timestamps."""
    if not isinstance(channel, dict):
        raise ChannelError("align_channel must be an object")
    timestamps = [
        float(item["timestamp_s"])
        for item in envelope.get("world_model", {}).get("observations", [])
    ]
    try:
        max_skew = float(channel.get("max_skew_s", 0.05))
    except (TypeError, ValueError) as error:
        raise ChannelError("max_skew_s must be a number") from error

    interpolation = str(channel.get("interpolation", "nearest"))
    try:
        clock_offset = float(channel.get("clock_offset_s", 0.0))
    except (TypeError, ValueError) as error:
        raise ChannelError("clock_offset_s must be a number") from error

    channel_type = channel.get("type")
    audio_id = channel.get("audio_id")
    if audio_id is not None or channel_type in ("audio", "audio_wav", "wav"):
        if not isinstance(audio_id, str) or not audio_id.strip():
            raise ChannelError("audio channel requires audio_id")
        record = load_audio_record(audio_id)
        if record is None:
            raise ChannelError(f"unknown audio_id {audio_id!r}")
        try:
            path = resolve_audio_path(record)
        except AudioLookupError as error:
            raise ChannelError(str(error)) from error
        try:
            window_s = float(channel.get("window_s", 0.02))
            hop_s = channel.get("hop_s")
            hop_value = None if hop_s is None else float(hop_s)
            metadata, series = wav_envelope(path, window_s=window_s, hop_s=hop_value)
        except (AudioError, OSError, TypeError, ValueError) as error:
            raise ChannelError(str(error)) from error
        name = str(channel.get("name") or record.get("original_filename") or "audio")
        aligned = align_channels(
            timestamps,
            series,
            name=name,
            max_skew_s=max_skew,
            interpolation=interpolation,
            clock_offset_s=clock_offset,
        )
        payload = aligned.to_dict()
        payload["source"] = {
            "type": "audio_wav",
            "audio_id": audio_id,
            "sample_rate": metadata["sample_rate"],
            "channels": metadata["channels"],
            "window_s": metadata["window_s"],
            "hop_s": metadata["hop_s"],
            "envelope_points": metadata["envelope_points"],
        }
        payload["motion_correlation"] = _motion_correlation(envelope, aligned.matched_pairs)
        return payload, list(aligned.warnings)

    if "series" not in channel:
        raise ChannelError("align_channel requires 'series' or an audio_id")
    aligned = align_channels(
        timestamps,
        channel.get("series"),
        name=str(channel.get("name", "sensor")),
        max_skew_s=max_skew,
        interpolation=interpolation,
        clock_offset_s=clock_offset,
    )
    return aligned.to_dict(), list(aligned.warnings)


def resolve_channel_for_fusion(
    channel: Any,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Resolve an inline series or stored WAV audio channel for fusion.

    Returns ``(name, series, source_metadata)`` without collapsing the source
    provenance; callers preserve source metadata in fusion reports.
    """
    if not isinstance(channel, dict):
        raise ChannelError("channel must be an object")
    channel_type = channel.get("type")
    audio_id = channel.get("audio_id")
    if audio_id is not None or channel_type in ("audio", "audio_wav", "wav"):
        if not isinstance(audio_id, str) or not audio_id.strip():
            raise ChannelError("audio channel requires audio_id")
        record = load_audio_record(audio_id)
        if record is None:
            raise ChannelError(f"unknown audio_id {audio_id!r}")
        try:
            path = resolve_audio_path(record)
        except AudioLookupError as error:
            raise ChannelError(str(error)) from error
        try:
            window_s = float(channel.get("window_s", 0.02))
            hop_s = channel.get("hop_s")
            hop_value = None if hop_s is None else float(hop_s)
            metadata, series = wav_envelope(path, window_s=window_s, hop_s=hop_value)
        except (AudioError, OSError, TypeError, ValueError) as error:
            raise ChannelError(str(error)) from error
        name = str(channel.get("name") or record.get("original_filename") or "audio")
        source = {
            "type": "audio_wav",
            "audio_id": audio_id,
            "sample_rate": metadata["sample_rate"],
            "channels": metadata["channels"],
            "window_s": metadata["window_s"],
            "hop_s": metadata["hop_s"],
            "envelope_points": metadata["envelope_points"],
            "unit": str(channel.get("unit") or "normalized_rms_amplitude"),
        }
        return name, series, source
    if "series" not in channel:
        raise ChannelError("channel requires 'series' or an audio_id")
    source = {
        "type": "inline_series",
        "unit": str(channel.get("unit") or "source_units"),
        "clock_offset_s": float(channel.get("clock_offset_s", 0.0)),
    }
    return str(channel.get("name", "sensor")), channel["series"], source


__all__ = ["align_channel_spec", "resolve_channel_for_fusion"]
