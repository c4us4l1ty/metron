"""Storage helpers for uploaded WAV audio channels."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .config import (
    atomic_write_text,
    data_directory,
    is_safe_identifier,
    require_safe_identifier,
)


class AudioLookupError(LookupError):
    """A stored audio channel could not be located."""


def audio_directory() -> Path:
    root = data_directory() / "audio"
    root.mkdir(parents=True, exist_ok=True)
    return root


def audio_metadata_path(audio_id: str) -> Path:
    return audio_directory() / f"{require_safe_identifier(audio_id, 'audio_id')}.json"


def load_audio_record(audio_id: str) -> dict[str, Any] | None:
    if not is_safe_identifier(audio_id):
        return None
    path = data_directory() / "audio" / f"{audio_id}.json"
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(record, dict) or record.get("audio_id") != audio_id:
        return None
    return record


def resolve_audio_path(record: dict[str, Any]) -> Path:
    root = audio_directory().resolve()
    candidates: list[Path] = []
    stored_at = record.get("stored_path")
    if stored_at:
        candidates.append(Path(str(stored_at)))
        candidates.append(root / Path(str(stored_at)).name)
    filename = record.get("stored_filename")
    if filename:
        candidates.append(root / str(filename))
    audio_id = record.get("audio_id")
    if isinstance(audio_id, str) and is_safe_identifier(audio_id):
        for candidate in sorted(root.glob(f"{audio_id}.*")):
            if candidate.suffix != ".json":
                candidates.append(candidate)
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved == root or root not in resolved.parents:
            continue
        if resolved.is_file():
            return resolved
    raise AudioLookupError(f"stored audio file could not be located for {record.get('audio_id')!r}")


def save_audio_record(audio_id: str, record: dict[str, Any]) -> None:
    atomic_write_text(audio_metadata_path(audio_id), json.dumps(record, indent=2))


def list_audio_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in audio_directory().glob("*.json"):
        record = load_audio_record(path.stem)
        if record is not None:
            records.append(record)
    records.sort(key=lambda item: float(item.get("uploaded_at") or 0.0), reverse=True)
    return records


def delete_audio_record(audio_id: str) -> bool:
    record = load_audio_record(audio_id)
    if record is None:
        return False
    try:
        resolve_audio_path(record).unlink(missing_ok=True)
    except AudioLookupError:
        pass
    audio_metadata_path(audio_id).unlink(missing_ok=True)
    return True


def write_audio_metadata(audio_id: str, metadata: dict[str, Any], filename: str) -> dict[str, Any]:
    record = {
        "audio_id": audio_id,
        "original_filename": filename,
        "stored_filename": f"{audio_id}.wav",
        "stored_path": str(audio_directory() / f"{audio_id}.wav"),
        "uploaded_at": time.time(),
        **metadata,
    }
    save_audio_record(audio_id, record)
    return record


__all__ = [
    "AudioLookupError",
    "audio_directory",
    "audio_metadata_path",
    "delete_audio_record",
    "list_audio_records",
    "load_audio_record",
    "resolve_audio_path",
    "save_audio_record",
    "write_audio_metadata",
]
