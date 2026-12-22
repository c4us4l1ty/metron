"""Self-contained WebGL2 gaussian-splat viewer for stored ``world3d`` payloads.

The page is a single static HTML file with no external dependencies (no CDN
fetches, no build step): it renders the analysis point cloud as gaussian
splats with a depth-sorted painter's algorithm, overlays the camera
trajectory and the object's 3D path, and links to the INRIA 3DGS PLY export
for Blender 5.3 / superSplat / the open-source Spark renderer.
"""

from __future__ import annotations

from pathlib import Path

_VIEWER_HTML = Path(__file__).with_name("viewer.html")


def render() -> str:
    """Return the viewer page as an HTML string."""
    return _VIEWER_HTML.read_text(encoding="utf-8")
