"""WAV audio ingestion and RMS-envelope extraction for channel alignment.

This is a deliberately narrow second-modality adapter: it decodes uncompressed
PCM WAV files with the Python standard library and produces a timestamped RMS
envelope that can be temporally aligned with a video track. It does not claim
that an audio envelope measures the same phenomenon as the video; alignment
and motion-correlation diagnostics are descriptive only.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


class AudioError(ValueError):
    """The WAV file is malformed or the envelope parameters are invalid."""


def probe_wav(path: str | Path) -> dict[str, Any]:
    """Return basic metadata for an uncompressed WAV file."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioError(f"audio file does not exist: {audio_path}")
    try:
        with wave.open(str(audio_path), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frame_count = handle.getnframes()
            compression = handle.getcomptype()
    except (wave.Error, EOFError, OSError) as error:
        raise AudioError(f"could not decode WAV audio: {error}") from error
    if compression != "NONE":
        raise AudioError(f"unsupported WAV compression: {compression}")
    if channels < 1:
        raise AudioError("WAV file reports no channels")
    if sample_rate <= 0:
        raise AudioError("WAV file reports an invalid sample rate")
    if frame_count <= 0:
        raise AudioError("WAV file contains no audio frames")
    if sample_width not in (1, 2, 3, 4):
        raise AudioError(f"unsupported PCM sample width: {sample_width} bytes")
    return {
        "format": "wav_pcm",
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate": sample_rate,
        "frame_count": frame_count,
        "duration_s": frame_count / float(sample_rate),
        "size_bytes": audio_path.stat().st_size,
    }


def _decode_pcm(raw: bytes, sample_width: int, channels: int) -> np.ndarray:
    if sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sample_width == 3:
        bytes_array = np.frombuffer(raw, dtype=np.uint8)
        usable = (len(bytes_array) // 3) * 3
        triples = bytes_array[:usable].reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        data = values.astype(np.float64) / 8388608.0
    else:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    usable_samples = (len(data) // channels) * channels
    data = data[:usable_samples]
    if not len(data):
        return np.zeros(0, dtype=np.float64)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data


def wav_envelope(
    path: str | Path,
    *,
    window_s: float = 0.02,
    hop_s: float | None = None,
    max_points: int = 20000,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Decode a WAV file and return ``(metadata, [{timestamp_s, value}, ...])``.

    Values are linear RMS amplitude in the normalized PCM range ``[0, 1]``.
    Timestamps mark the window center in seconds from the audio start.
    """
    if not math.isfinite(window_s) or window_s <= 0.0:
        raise AudioError("window_s must be positive and finite")
    if hop_s is None:
        hop_s = window_s
    if not math.isfinite(hop_s) or hop_s <= 0.0:
        raise AudioError("hop_s must be positive and finite")
    metadata = probe_wav(path)
    try:
        with wave.open(str(path), "rb") as handle:
            raw = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError, OSError) as error:
        raise AudioError(f"could not read WAV frames: {error}") from error
    samples = _decode_pcm(raw, int(metadata["sample_width_bytes"]), int(metadata["channels"]))
    if samples.size == 0:
        raise AudioError("WAV file contains no decodable samples")
    sample_rate = int(metadata["sample_rate"])
    window_samples = max(1, int(round(window_s * sample_rate)))
    hop_samples = max(1, int(round(hop_s * sample_rate)))
    window_samples = min(window_samples, int(samples.size))
    series: list[dict[str, float]] = []
    for start in range(0, max(int(samples.size) - window_samples + 1, 1), hop_samples):
        chunk = samples[start:start + window_samples]
        if not chunk.size:
            break
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        center = (start + chunk.size / 2.0) / float(sample_rate)
        series.append({"timestamp_s": float(center), "value": rms})
        if start + window_samples >= samples.size:
            break
    if not series:
        raise AudioError("audio envelope produced no samples")
    decimation = 1
    if len(series) > max_points:
        decimation = int(math.ceil(len(series) / max_points))
        series = series[::decimation]
    values = [item["value"] for item in series]
    enriched = {
        **metadata,
        "window_s": float(window_s),
        "hop_s": float(hop_s),
        "envelope_points": len(series),
        "decimation": decimation,
        "peak_rms": max(values) if values else 0.0,
        "mean_rms": sum(values) / len(values) if values else 0.0,
    }
    return enriched, series


__all__ = ["AudioError", "probe_wav", "wav_envelope"]
