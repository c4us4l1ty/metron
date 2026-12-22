"""Runtime configuration and filesystem safety helpers for the Metron API.

Environment variables are read on demand rather than at import time so tests
and deployments can override them cleanly. All helpers keep the backend usable
without a database or external broker: the single-node deployment is the
supported default. Storage layout: $METRON_DATA_DIR/{videos,audio,labs,worlds}.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ALLOWED_VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg",
    ".wmv", ".flv", ".ts", ".3gp", ".ogv",
}


def data_directory() -> Path:
    """Root for uploaded videos, scratch files, pipeline output, and jobs."""
    override = os.environ.get("METRON_DATA_DIR")
    if override:
        return Path(override)
    return REPO_ROOT / "var"


def jobs_directory() -> Path:
    override = os.environ.get("METRON_JOBS_DIR")
    if override:
        return Path(override)
    return data_directory() / "jobs"


def max_upload_bytes() -> int:
    raw = os.environ.get("METRON_MAX_VIDEO_BYTES", str(512 * 1024 * 1024))
    try:
        value = int(raw)
    except ValueError:
        value = 512 * 1024 * 1024
    return max(value, 1)


def max_audio_bytes() -> int:
    raw = os.environ.get("METRON_MAX_AUDIO_BYTES", str(128 * 1024 * 1024))
    try:
        value = int(raw)
    except ValueError:
        value = 128 * 1024 * 1024
    return max(value, 1)


def max_request_bytes() -> int:
    raw = os.environ.get("METRON_MAX_REQUEST_BYTES", str(16 * 1024 * 1024))
    try:
        value = int(raw)
    except ValueError:
        value = 16 * 1024 * 1024
    return max(value, 1)


def kernel_timeout_s() -> float:
    raw = os.environ.get("METRON_KERNEL_TIMEOUT_S", "120")
    try:
        value = float(raw)
    except ValueError:
        value = 120.0
    return value if value > 0.0 else 120.0


def api_key() -> str:
    return os.environ.get("METRON_API_KEY", "").strip()


def cors_origins() -> list[str]:
    raw = os.environ.get("METRON_CORS_ORIGINS", "*").strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def allowed_input_roots() -> list[Path]:
    """Filesystem roots from which the HTTP API may read local paths.

    By default only the repository checkout and the Metron data directory are
    readable. This keeps example fixtures usable while preventing a remote
    caller from pointing the service at arbitrary host files. Deployments can
    add explicit roots with ``METRON_ALLOWED_INPUT_ROOTS`` (os.pathsep-separated).
    """
    roots: list[Path] = [REPO_ROOT.resolve(), data_directory().resolve()]
    extra = os.environ.get("METRON_ALLOWED_INPUT_ROOTS", "")
    for item in extra.split(os.pathsep):
        item = item.strip()
        if item:
            roots.append(Path(item).resolve())
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def is_safe_identifier(value: object) -> bool:
    return isinstance(value, str) and bool(SAFE_IDENTIFIER.match(value)) and ".." not in value


def require_safe_identifier(value: object, kind: str = "identifier") -> str:
    if not is_safe_identifier(value):
        raise ValueError(
            f"{kind} must be 1-128 characters matching [A-Za-z0-9][A-Za-z0-9._-]* "
            "and must not contain '..'"
        )
    return str(value)


def resolve_confined_path(raw: str | Path, *, roots: list[Path] | None = None) -> Path:
    """Resolve a user-supplied path and ensure it is inside an allowed root.

    Relative paths resolve against the repository root. Symlinks are resolved
    before the containment check so a link cannot escape the allowed roots.
    """
    if raw is None or str(raw).strip() == "":
        raise FileNotFoundError("path is empty")
    text = str(raw)
    # A NUL or other control character makes the os-level stat/realpath calls
    # raise ValueError, which none of the four call sites catch — that is how a
    # crafted "path" produced a 500. Reject it here as an access violation.
    # C0 controls plus DEL: none of them belong in a path, and several of them
    # make the os-level calls raise.
    if any(ord(character) < 32 or ord(character) == 127 for character in text):
        raise PermissionError(f"path contains invalid control characters: {text!r}")
    try:
        candidate = Path(text)
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        resolved = candidate.resolve()
        allowed = [root.resolve() for root in (roots if roots is not None else allowed_input_roots())]
        inside = False
        for root in allowed:
            if resolved == root or root in resolved.parents:
                inside = True
                break
        if not inside:
            raise PermissionError(f"path is outside the configured allowed input roots: {raw}")
        if not resolved.is_file():
            raise FileNotFoundError(f"file not found: {raw}")
    except (PermissionError, FileNotFoundError):
        raise
    except (ValueError, OSError, RuntimeError) as error:
        # Symlink loops, unrepresentable paths, unexpected os errors: still not
        # a 500. Every caller only ever handles these two exception types.
        raise PermissionError(f"path could not be resolved: {text!r}") from error
    return resolved


def safe_video_storage_suffix(filename: str) -> str:
    """Return a storage suffix that cannot collide with ``<video_id>.json`` metadata."""
    suffix = Path(filename or "").suffix.lower()
    if suffix in ALLOWED_VIDEO_SUFFIXES:
        return suffix
    return ".bin"


def atomic_write_text(path: Path, content: str) -> None:
    """Write a text file atomically via a same-directory temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def parse_bool(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "on"):
            return True
        if lowered in ("0", "false", "no", "off"):
            return False
    raise ValueError("expected a boolean value")


__all__ = [
    "ALLOWED_VIDEO_SUFFIXES",
    "REPO_ROOT",
    "allowed_input_roots",
    "api_key",
    "atomic_write_text",
    "cors_origins",
    "data_directory",
    "is_safe_identifier",
    "jobs_directory",
    "kernel_timeout_s",
    "max_audio_bytes",
    "max_request_bytes",
    "max_upload_bytes",
    "parse_bool",
    "require_safe_identifier",
    "resolve_confined_path",
    "safe_video_storage_suffix",
]
