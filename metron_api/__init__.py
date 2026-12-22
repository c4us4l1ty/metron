"""Metron backend API.

A thin, dependency-light HTTP boundary around the Metron measurement kernel
and video observation adapter. The API never performs perception itself; it
delegates to ``metron_video`` for video decoding/tracking and to the Rust
``metron-kernel`` binary (or an in-process fallback) for measurement.
"""

__version__ = "0.3.0"
