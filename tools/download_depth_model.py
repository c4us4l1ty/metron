#!/usr/bin/env python3
"""Download the MiDaS v2.1 small ONNX model for Metron's optional depth backend.

The model is not bundled in git.  Running this script saves it to
``var/models/midas_v21_small.onnx`` (the first location ``metron_depth``
searches), after which monocular depth reconstruction becomes available:

    python tools/download_depth_model.py

Requires outbound access to huggingface.co.  Without the model Metron still
works: the 3D pipeline falls back to the built-in OpenCV reconstruction and
labels depth honestly as unavailable.

The URL/filename mirror ``metron_depth.MODEL_URL`` / ``DEFAULT_MODEL_FILENAME``
on purpose — this script stays dependency-free (stdlib only) so it runs with a
bare Python interpreter.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://huggingface.co/simonguest/midas_v21_small_256x256-ONNX/"
    "resolve/main/onnx/model.onnx"
)
MODEL_FILENAME = "midas_v21_small.onnx"


def destination() -> Path:
    return Path(__file__).resolve().parents[1] / "var" / "models" / MODEL_FILENAME


def main() -> int:
    dest = destination()
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {MODEL_URL}\n  -> {dest}")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response, dest.open("wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            written = 0
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                if total:
                    print(f"\r  {written / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            print()
    except (urllib.error.URLError, OSError) as error:
        dest.unlink(missing_ok=True)
        print(f"download failed: {error}", file=sys.stderr)
        print(
            "Download the model manually from the URL above and save it as "
            f"{dest}, or set METRON_DEPTH_MODEL=/path/to/{MODEL_FILENAME}.",
            file=sys.stderr,
        )
        return 1
    if dest.stat().st_size < 1_000_000:
        dest.unlink(missing_ok=True)
        print("download produced an implausibly small file; removed it", file=sys.stderr)
        return 1
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    print("monocular depth backend is now available to the 3D pipeline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
