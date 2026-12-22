"""Replaceable video observation adapter for Metron."""

from .audio import AudioError, probe_wav, wav_envelope
from .bright_blob import track_bright_blob
from .motion import CameraStabilizer, track_motion_blobs
from .region_tracker import RegionSample, RegionTrackResult, track_selected_region
from .multi import (
    MultiTrackResult,
    track_blobs,
    track_bright_blobs_multi,
    track_motion_blobs_multi,
)
from .opencv_tracker import (
    OPENCV_TRACKER_METHODS,
    opencv_tracker_available,
    track_mil,
    track_opencv_tracker,
)
from .particle_tracker import ParticleDetectionConfig, make_particle_detector, track_particles
from .photometry import PhotometryResult, PhotometrySample, extract_aperture_photometry
from .sam2_adapter import mask_logits_to_point, track_sam2
from .timing import TimingReport, analyze_timestamps, source_timing_from_points, timestamp_basis_is_valid
from .tracking import (
    ON_MISSING_POLICIES,
    TrackingError,
    TrackingResult,
    track_optical_flow,
    track_template,
)

__all__ = [
    "AudioError",
    "CameraStabilizer",
    "ON_MISSING_POLICIES",
    "OPENCV_TRACKER_METHODS",
    "TimingReport",
    "TrackingError",
    "TrackingResult",
    "analyze_timestamps",
    "mask_logits_to_point",
    "probe_wav",
    "wav_envelope",
    "ParticleDetectionConfig",
    "PhotometryResult",
    "PhotometrySample",
    "RegionSample",
    "RegionTrackResult",
    "extract_aperture_photometry",
    "make_particle_detector",
    "track_particles",
    "track_selected_region",
    "opencv_tracker_available",
    "source_timing_from_points",
    "timestamp_basis_is_valid",
    "MultiTrackResult",
    "track_bright_blob",
    "track_bright_blobs_multi",
    "track_blobs",
    "track_mil",
    "track_motion_blobs",
    "track_motion_blobs_multi",
    "track_opencv_tracker",
    "track_optical_flow",
    "track_sam2",
    "track_template",
]
