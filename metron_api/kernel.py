"""Bridge between the Python API and the Rust measurement kernel.

The production path executes the compiled ``metron-kernel`` binary
(``crates/metron-kernel``, built in CI or via ``cargo build --release``)
and parses its validated JSON result. When the binary is unavailable
(local development, unit tests) — or when it fails to execute on an
input — a pure-Python mirror of the same estimators runs instead, so
API behavior stays deterministic and the v3 result contract is
identical either way. The backend actually used is reported per
request (``kernel_backend``) and in ``/health``.

Binary lookup order: ``$METRON_KERNEL_BIN``, then ``metron-kernel``
on ``PATH``, then ``target/release`` / ``target/debug`` in the repo.
"""

from __future__ import annotations

import csv as csv_module
import io
import json
import logging
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import kernel_timeout_s
from .stats import t_critical_two_sided

logger = logging.getLogger(__name__)


class KernelError(RuntimeError):
    """Raised when an analysis request cannot be executed."""


@dataclass(frozen=True)
class KernelInvocation:
    backend: str
    envelope: dict
    stderr: str = ""


def find_kernel_binary() -> str | None:
    """Locate the compiled Rust kernel binary, or ``None`` if unavailable."""
    override = os.environ.get("METRON_KERNEL_BIN")
    if override and Path(override).is_file():
        return override
    for candidate in ("metron-kernel", "metron_kernel"):
        located = shutil.which(candidate)
        if located:
            return located
    workspace = Path(__file__).resolve().parent.parent
    for profile in ("release", "debug"):
        candidate = workspace / "target" / profile / "metron-kernel"
        if candidate.is_file():
            return str(candidate)
    return None


# Backwards-compatible private alias used by older call sites/tests.
_t_critical_two_sided = t_critical_two_sided


def parse_csv(csv_text: str) -> list[dict]:
    """Parse the kernel CSV format into observation dictionaries."""
    reader = csv_module.reader(io.StringIO(csv_text))
    rows = [row for row in reader if any(field.strip() for field in row)]
    if not rows:
        raise KernelError("CSV input is empty")
    header = [field.strip() for field in rows[0]]
    base = ["id", "source_id", "timestamp_s", "x_px", "y_px"]
    scored = base + ["perception_score", "perception_score_metric", "perception_provider"]
    if header == scored:
        has_score = True
    elif header == base:
        has_score = False
    else:
        raise KernelError(
            "expected header id,source_id,timestamp_s,x_px,y_px "
            "(optionally followed by perception_score,perception_score_metric,perception_provider)"
        )
    observations: list[dict] = []
    seen_ids: set[str] = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise KernelError(f"line {line_number}: expected {len(header)} columns, got {len(row)}")
        observation_id = row[0].strip()
        source_id = row[1].strip()
        if not observation_id or not source_id:
            raise KernelError(f"line {line_number}: id and source_id cannot be empty")
        if observation_id in seen_ids:
            raise KernelError(f"line {line_number}: duplicate observation id {observation_id!r}")
        seen_ids.add(observation_id)
        try:
            timestamp = float(row[2])
            coordinates = [float(row[3]), float(row[4])]
        except ValueError as error:
            raise KernelError(f"line {line_number}: invalid numeric value: {error}") from error
        if not all(math.isfinite(value) for value in [timestamp, *coordinates]):
            raise KernelError(f"line {line_number}: timestamps and coordinates must be finite")
        observation: dict = {
            "id": observation_id,
            "source_id": source_id,
            "timestamp_s": timestamp,
            "coordinates": coordinates,
            "coordinate_frame": "image_px",
            "perception_score": None,
        }
        if has_score and any(field.strip() for field in row[5:8]):
            if any(not field.strip() for field in row[5:8]):
                raise KernelError(
                    f"line {line_number}: perception score, metric, and provider must be supplied together"
                )
            try:
                score_value = float(row[5])
            except ValueError as error:
                raise KernelError(f"line {line_number}: invalid perception score: {error}") from error
            if not math.isfinite(score_value):
                raise KernelError(f"line {line_number}: perception score must be finite")
            observation["perception_score"] = {
                "value": score_value,
                "metric": row[6].strip(),
                "provider": row[7].strip(),
            }
        observations.append(observation)
    if len(observations) < 2:
        raise KernelError("at least two observation rows are required")
    return observations



def run_kernel(
    csv_text: str,
    *,
    analysis_id: str,
    calibration: dict | None = None,
    confidence_level: float = 0.95,
    acceleration_significance: float = 0.05,
    use_rust: bool = True,
) -> KernelInvocation:
    """Run the Rust kernel when available; otherwise the Python mirror.

    ``use_rust=False`` forces the Python fallback. If the Rust binary
    exists but fails to execute on this input (spawn error, timeout,
    nonzero exit, or invalid JSON), the Python mirror — which
    implements the same estimators — produces the result instead of
    failing the request; the returned ``backend`` records which path
    actually ran.
    """
    binary = find_kernel_binary() if use_rust else None
    if binary is not None:
        invocation = _run_rust_kernel(
            binary,
            csv_text,
            analysis_id=analysis_id,
            calibration=calibration,
            confidence_level=confidence_level,
            acceleration_significance=acceleration_significance,
        )
        if invocation is not None:
            return invocation
    envelope = python_fallback(
        csv_text,
        analysis_id=analysis_id,
        calibration=calibration,
        confidence_level=confidence_level,
        acceleration_significance=acceleration_significance,
    )
    return KernelInvocation("python_fallback", envelope, "")


def _run_rust_kernel(
    binary: str,
    csv_text: str,
    *,
    analysis_id: str,
    calibration: dict | None,
    confidence_level: float,
    acceleration_significance: float,
) -> KernelInvocation | None:
    """Execute the Rust kernel; return ``None`` on any execution failure."""
    command = [binary, "--input", "-", "--analysis-id", analysis_id]
    if calibration is not None:
        command.extend([
            "--reference-px", repr(float(calibration["reference_px"])),
            "--reference-m", repr(float(calibration["reference_m"])),
            "--origin-x", repr(float(calibration["origin_x"])),
            "--origin-y", repr(float(calibration["origin_y"])),
        ])
    if confidence_level != 0.95:
        command.extend(["--confidence-level", repr(float(confidence_level))])
    if acceleration_significance != 0.05:
        command.extend(["--acceleration-significance", repr(float(acceleration_significance))])
    try:
        completed = subprocess.run(
            command,
            input=csv_text,
            capture_output=True,
            text=True,
            timeout=kernel_timeout_s(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        logger.warning(
            "rust kernel timed out after %ss; falling back to the Python mirror",
            kernel_timeout_s(),
        )
        return None
    except OSError as error:
        logger.warning("rust kernel could not be executed (%s); falling back to the Python mirror", error)
        return None
    if completed.returncode != 0:
        logger.warning(
            "rust kernel exited with code %s; falling back to the Python mirror. stderr: %s",
            completed.returncode,
            (completed.stderr or "").strip()[:500],
        )
        return None
    try:
        envelope = json.loads(completed.stdout)
    except json.JSONDecodeError:
        logger.warning(
            "rust kernel produced invalid JSON; falling back to the Python mirror. stderr: %s",
            (completed.stderr or "").strip()[:500],
        )
        return None
    if not isinstance(envelope, dict) or envelope.get("schema_version") != 3:
        logger.warning(
            "rust kernel produced an unexpected envelope (schema_version=%r); falling back to the Python mirror",
            (envelope or {}).get("schema_version") if isinstance(envelope, dict) else type(envelope).__name__,
        )
        return None
    return KernelInvocation("rust", envelope, completed.stderr)


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    augmented = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for pivot in range(n):
        best = max(range(pivot, n), key=lambda row: abs(augmented[row][pivot]))
        if abs(augmented[best][pivot]) <= 1e-300:
            raise KernelError("singular trajectory model")
        augmented[pivot], augmented[best] = augmented[best], augmented[pivot]
        divisor = augmented[pivot][pivot]
        augmented[pivot] = [value / divisor for value in augmented[pivot]]
        for row in range(n):
            if row == pivot:
                continue
            factor = augmented[row][pivot]
            augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[pivot])]
    return [augmented[i][n] for i in range(n)]


def _invert(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    augmented = [matrix[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for pivot in range(n):
        best = max(range(pivot, n), key=lambda row: abs(augmented[row][pivot]))
        augmented[pivot], augmented[best] = augmented[best], augmented[pivot]
        divisor = augmented[pivot][pivot]
        augmented[pivot] = [value / divisor for value in augmented[pivot]]
        for row in range(n):
            if row == pivot:
                continue
            factor = augmented[row][pivot]
            augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[pivot])]
    return [[augmented[i][n + j] for j in range(n)] for i in range(n)]


class _Linear:
    def __init__(self, xs: list[float], ys: list[float]):
        n = len(xs)
        self.n = n
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        sxx = sum((x - mean_x) ** 2 for x in xs)
        if sxx <= 0.0:
            raise KernelError("singular trajectory model")
        self.slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
        self.intercept = mean_y - self.slope * mean_x
        sse = sum((y - (self.intercept + self.slope * x)) ** 2 for x, y in zip(xs, ys))
        self.sse = sse
        self.rms = math.sqrt(sse / n)
        self.variance = sse / (n - 2) if n > 2 else None
        self.df = max(n - 2, 0)
        self._sxx = sxx

    def velocity_at(self, _t: float) -> float:
        return self.slope

    def slope_se(self) -> float | None:
        return math.sqrt(self.variance / self._sxx) if self.variance is not None else None

    def velocity_se(self, _t: float) -> float | None:
        return self.slope_se()

    def position_at(self, t: float) -> float:
        return self.intercept + self.slope * t


class _Quadratic:
    def __init__(self, xs: list[float], ys: list[float]):
        n = len(xs)
        self.n = n
        self.reference = sum(xs) / n
        self.scale = max(abs(x - self.reference) for x in xs)
        if self.scale <= 0.0:
            raise KernelError("singular trajectory model")
        zs = [(x - self.reference) / self.scale for x in xs]
        rows = [[1.0, z, z * z] for z in zs]
        normal = [[sum(row[i] * row[j] for row in rows) for j in range(3)] for i in range(3)]
        rhs = [sum(row[i] * y for row, y in zip(rows, ys)) for i in range(3)]
        self.coefficients = _solve(normal, rhs)
        sse = sum((y - (self.coefficients[0] + self.coefficients[1] * z + self.coefficients[2] * z * z)) ** 2
                  for y, z in zip(ys, zs))
        self.sse = sse
        self.rms = math.sqrt(sse / n)
        self.df = max(n - 3, 0)
        if n > 3:
            variance = sse / (n - 3)
            inverse = _invert(normal)
            self.covariance = [[variance * inverse[i][j] for j in range(3)] for i in range(3)]
        else:
            self.covariance = None

    def _z(self, t: float) -> float:
        return (t - self.reference) / self.scale

    def position_at(self, t: float) -> float:
        z = self._z(t)
        c = self.coefficients
        return c[0] + c[1] * z + c[2] * z * z

    def velocity_at(self, t: float) -> float:
        z = self._z(t)
        return (self.coefficients[1] + 2.0 * self.coefficients[2] * z) / self.scale

    def acceleration(self) -> float:
        return 2.0 * self.coefficients[2] / (self.scale * self.scale)

    def _quad_form(self, vector: list[float]) -> float | None:
        if self.covariance is None:
            return None
        total = sum(vector[i] * self.covariance[i][j] * vector[j] for i in range(3) for j in range(3))
        return math.sqrt(max(total, 0.0))

    def velocity_se(self, t: float) -> float | None:
        z = self._z(t)
        return self._quad_form([0.0, 1.0 / self.scale, 2.0 * z / self.scale])

    def acceleration_se(self) -> float | None:
        return self._quad_form([0.0, 0.0, 2.0 / (self.scale * self.scale)])

    def vertex_time(self) -> float | None:
        if abs(self.coefficients[2]) <= 1e-300:
            return None
        return self.reference - self.scale * self.coefficients[1] / (2.0 * self.coefficients[2])


class _Segment:
    def __init__(self, times: list[float], coordinates: list[list[float]]):
        self.count = len(times)
        self.quadratic = len(times) >= 4
        dimensions = len(coordinates[0])
        if self.quadratic:
            self.fits = [_Quadratic(times, [row[axis] for row in coordinates]) for axis in range(dimensions)]
        else:
            self.fits = [_Linear(times, [row[axis] for row in coordinates]) for axis in range(dimensions)]
        self.sse = sum(fit.sse for fit in self.fits)

    def velocity_at(self, t: float, axis: int) -> float:
        return self.fits[axis].velocity_at(t)

    def velocity_se(self, t: float, axis: int) -> float | None:
        return self.fits[axis].velocity_se(t)

    def acceleration(self, axis: int) -> float | None:
        return self.fits[axis].acceleration() if self.quadratic else None

    def acceleration_se(self, axis: int) -> float | None:
        return self.fits[axis].acceleration_se() if self.quadratic else None

    def df(self) -> float:
        return self.fits[0].df

    def parameters(self) -> float:
        return 3.0 if self.quadratic else 2.0

    def position_at(self, t: float, axis: int) -> float:
        return self.fits[axis].position_at(t)


def _assumptions() -> list[str]:
    return [
        "residuals are treated as independent, zero-mean, equal-variance errors",
        "interval covers scatter around the fitted model only; correlated tracking, timing, and calibration error are not propagated",
    ]


def _event_assumptions() -> list[str]:
    return [
        "piecewise polynomial segments are treated as independent fits",
        "residuals are treated as independent, zero-mean, equal-variance errors",
        "confidence intervals cover model scatter only; not a calibrated event probability",
    ]


def _quantified(method: str, level: float, assumptions: list[str]) -> dict:
    return {"status": "quantified", "method": method, "confidence_level": level, "assumptions": assumptions}




def python_fallback(
    csv_text: str,
    *,
    analysis_id: str,
    calibration: dict | None = None,
    confidence_level: float = 0.95,
    acceleration_significance: float = 0.05,
) -> dict:
    """Mirror of the Rust kernel's v3 output for tests and offline use."""
    observations = parse_csv(csv_text)
    ordered = sorted(observations, key=lambda item: item["timestamp_s"])
    times = [item["timestamp_s"] for item in ordered]
    for first, second in zip(times, times[1:]):
        if second <= first:
            raise KernelError("observations must have strictly increasing timestamps")
    dimensions = 2

    # Optional planar calibration transform.
    source_frame = "image_px"
    meters_per_pixel = None
    if calibration is not None:
        reference_px = float(calibration["reference_px"])
        reference_m = float(calibration["reference_m"])
        if reference_px <= 0 or reference_m <= 0:
            raise KernelError("calibration requires positive reference lengths")
        meters_per_pixel = reference_m / reference_px
        origin_x = float(calibration["origin_x"])
        origin_y = float(calibration["origin_y"])
        source_frame = "calibrated_plane_m"
        ordered = [
            {**item, "coordinates": [
                (item["coordinates"][0] - origin_x) * meters_per_pixel,
                (item["coordinates"][1] - origin_y) * meters_per_pixel,
            ], "coordinate_frame": source_frame}
            for item in ordered
        ]

    ids = [item["id"] for item in ordered]
    model_observations = [
        {
            "id": item["id"],
            "source_id": item["source_id"],
            "timestamp_s": item["timestamp_s"],
            "coordinates": item["coordinates"],
            "coordinate_frame": item["coordinate_frame"],
            "perception_score": item.get("perception_score"),
        }
        for item in ordered
    ]

    measurements: list[dict] = []
    # Linear fit.
    linear_fits = [
        _Linear(times, [item["coordinates"][axis] for item in ordered])
        for axis in range(dimensions)
    ]
    linear_velocity = [fit.slope for fit in linear_fits]
    linear_uncertainty = None
    linear_ok = all(fit.slope_se() is not None for fit in linear_fits)
    if linear_ok:
        critical = _t_critical_two_sided(1.0 - confidence_level, linear_fits[0].df)
        linear_uncertainty = [critical * fit.slope_se() for fit in linear_fits]
    # One metric unit system per envelope: calibrated results always report
    # SI metres (m/s, m/s^2) regardless of which estimator produced them, so
    # consumers never see two different unit strings for one quantity.
    unit_velocity = "m/s" if calibration else f"{source_frame}/s"
    unit_acceleration = "m/s^2" if calibration else f"{source_frame}/s^2"
    velocity_measurement = {
        "id": "trajectory-velocity-fit",
        "quantity": "mean_planar_velocity" if calibration else "mean_coordinate_velocity",
        "value": linear_velocity,
        "uncertainty": linear_uncertainty,
        "unit": unit_velocity,
        "coordinate_frame": source_frame,
        "status": "calibrated_estimate" if calibration else "estimated",
        "event_status": "indeterminate",
        "method": "planar_scale_calibration_then_ordinary_least_squares" if calibration else "ordinary_least_squares_linear_trajectory",
        "evidence_ids": ids + (["user-scale-reference"] if calibration else []),
        "limitations": ["constant-velocity model over the selected interval"],
        "uncertainty_status": (
            _quantified("ordinary_least_squares_slope_standard_error_student_t", confidence_level, _assumptions())
            if linear_ok else
            {"status": "not_quantified", "reason": "fewer than three observations; residual variance is not estimable"}
        ),
    }
    measurements.append(velocity_measurement)

    quadratic_fits = None
    if len(ordered) >= 3:
        quadratic_fits = [
            _Quadratic(times, [item["coordinates"][axis] for item in ordered])
            for axis in range(dimensions)
        ]
        critical_q = None
        if all(fit.covariance is not None for fit in quadratic_fits):
            critical_q = _t_critical_two_sided(1.0 - confidence_level, quadratic_fits[0].df)
        reference = quadratic_fits[0].reference
        q_velocity = [fit.velocity_at(reference) for fit in quadratic_fits]
        q_acceleration = [fit.acceleration() for fit in quadratic_fits]
        q_velocity_widths = None
        q_acceleration_widths = None
        if critical_q is not None:
            q_velocity_widths = [critical_q * fit.velocity_se(reference) for fit in quadratic_fits]
            q_acceleration_widths = [critical_q * fit.acceleration_se() for fit in quadratic_fits]
        calibrated_suffix = ["user-scale-reference"] if calibration else []
        measurements.append({
            "id": "quadratic-velocity",
            "quantity": "coordinate_velocity_at_reference_time",
            "value": q_velocity,
            "uncertainty": q_velocity_widths,
            "unit": unit_velocity,
            "coordinate_frame": source_frame,
            "status": "calibrated_estimate" if calibration else "estimated",
            "event_status": "indeterminate",
            "method": "quadratic_least_squares_trajectory",
            "evidence_ids": ids + calibrated_suffix,
            "limitations": [
                "quadratic trajectory is a model, not direct observation",
                "uncertainty intervals assume independent residuals",
            ],
            "uncertainty_status": (
                _quantified("ordinary_least_squares_coefficient_standard_error_student_t", confidence_level, _assumptions())
                if q_velocity_widths is not None else
                {"status": "not_quantified", "reason": "fewer than four observations; residual variance is not estimable"}
            ),
        })
        resolved_axes = []
        if q_acceleration_widths is not None:
            scale = max([abs(value) for value in q_acceleration] + [1.0])
            floor = 1.0e-6 * scale
            resolved_axes = [axis for axis in range(dimensions)
                             if abs(q_acceleration[axis]) > floor
                             and abs(q_acceleration[axis]) > q_acceleration_widths[axis]]
        classification = "constant_velocity"
        if resolved_axes:
            classification = "ballistic_parabola" if resolved_axes == [1] else "constant_acceleration"
        measurements.append({
            "id": "quadratic-acceleration",
            "quantity": "coordinate_acceleration",
            "value": q_acceleration,
            "uncertainty": q_acceleration_widths,
            "unit": unit_acceleration,
            "coordinate_frame": source_frame,
            "status": "calibrated_estimate" if calibration else "estimated",
            "event_status": "indeterminate",
            "method": "quadratic_least_squares_trajectory",
            "evidence_ids": ids + calibrated_suffix,
            "limitations": [
                "quadratic trajectory is a model, not direct observation",
                "constant acceleration may not hold across collisions or changing forces",
                f"motion classification: {classification}",
            ],
            "uncertainty_status": (
                _quantified("ordinary_least_squares_coefficient_standard_error_student_t", confidence_level, _assumptions())
                if q_acceleration_widths is not None else
                {"status": "not_quantified", "reason": "fewer than four observations; residual variance is not estimable"}
            ),
        })

    event_hypotheses: list[dict] = []
    relationships: list[dict] = []
    if len(ordered) >= 4:
        event_measurement, event = _detect_bounce(
            times, [item["coordinates"] for item in ordered], ids, ordered, source_frame,
            confidence_level, acceleration_significance,
        )
        measurements.append(event_measurement)
        event_hypotheses.append(event)
        evidence = event.get("evidence_observation_ids") or []
        if event.get("event_status") != "indeterminate" and len(evidence) >= 2:
            relationships.append({
                "id": "contact-1",
                "subject_id": "track-1",
                "predicate": "contacts",
                "object_id": "surface-1",
                "evidence_observation_ids": list(evidence),
            })

    entities = [{"id": "track-1", "entity_type": "tracked_object", "label": "Input track"}]
    if relationships:
        entities.append({"id": "surface-1", "entity_type": "contact_surface_hypothesis", "label": None})
    calibrations = []
    if calibration is not None:
        calibrations.append({
            "calibration_id": "user-scale-reference",
            "source_frame": "image_px",
            "world_frame": "calibrated_plane_m",
            "origin_px": [float(calibration["origin_x"]), float(calibration["origin_y"])],
            "meters_per_pixel": meters_per_pixel,
        })
    return {
        "schema_version": 3,
        "analysis_id": analysis_id,
        "world_model": {
            "observations": model_observations,
            "entities": entities,
            "calibrations": calibrations,
            "measurements": measurements,
            "relationships": relationships,
            "event_hypotheses": event_hypotheses,
        },
    }




def _detect_bounce(
    times: list[float],
    coordinates: list[list[float]],
    ids: list[str],
    ordered: list[dict],
    frame: str,
    confidence_level: float,
    alpha: float,
) -> tuple[dict, dict]:
    count = len(ordered)
    unit = "m/s" if frame != "image_px" else "image_px/s"
    dimensions = len(coordinates[0])
    global_fits = [_Quadratic(times, [row[axis] for row in coordinates]) for axis in range(dimensions)]
    global_acceleration = [fit.acceleration() for fit in global_fits]
    reference_axis = max(range(dimensions), key=lambda axis: abs(global_acceleration[axis]))
    vertex_time = global_fits[reference_axis].vertex_time()
    candidates = []

    def evaluate_boundary(boundary: int) -> dict:
        pre = _Segment(times[:boundary], coordinates[:boundary])
        post = _Segment(times[boundary:], coordinates[boundary:])
        t_start = times[boundary - 1]
        t_end = times[boundary]
        t_b = 0.5 * (t_start + t_end)
        pre_velocity = [pre.velocity_at(t_b, axis) for axis in range(dimensions)]
        post_velocity = [post.velocity_at(t_b, axis) for axis in range(dimensions)]
        delta = [post_velocity[axis] - pre_velocity[axis] for axis in range(dimensions)]
        motion_axis = max(range(dimensions), key=lambda axis: abs(delta[axis]))
        reversal = pre_velocity[motion_axis] * post_velocity[motion_axis] < 0.0
        both = pre.quadratic and post.quadratic
        same_sign = None
        if both:
            acceleration_pre = pre.acceleration(motion_axis)
            acceleration_post = post.acceleration(motion_axis)
            if abs(acceleration_pre) > 1e-300 and abs(acceleration_post) > 1e-300:
                same_sign = acceleration_pre * acceleration_post > 0.0
        significant = False
        se_pre = pre.velocity_se(t_b, motion_axis)
        se_post = post.velocity_se(t_b, motion_axis)
        if se_pre is not None and se_post is not None:
            critical = _t_critical_two_sided(alpha, min(pre.df(), post.df()))
            significant = abs(delta[motion_axis]) > critical * math.sqrt(se_pre ** 2 + se_post ** 2)
        parameters = (pre.parameters() + post.parameters()) * dimensions
        dof = max(count * dimensions - parameters, 1.0)
        score = (pre.sse + post.sse) / dof
        return {
            "boundary": boundary, "pre": pre, "post": post,
            "t_start": t_start, "t_end": t_end, "t_b": t_b,
            "pre_velocity": pre_velocity, "post_velocity": post_velocity,
            "delta": delta, "motion_axis": motion_axis, "reversal": reversal,
            "significant": significant, "same_sign": same_sign, "both": both, "score": score,
        }

    # Exhaustive scanning is quadratic in the number of observations. For
    # long tracks locate local velocity-sign reversals with a small window on
    # every boundary, evaluate full segment models only around those reversals,
    # then refine on progressively finer grids.
    local_window = 4
    max_full_candidates = 64
    long_track = count > max_full_candidates + 4
    evaluated: set[int] = set()
    candidates: list[dict] = []
    if not long_track:
        scan_boundaries = list(range(2, count - 1))
    else:
        marked: list[int] = []
        for boundary in range(2, count - 1):
            pre_low = max(boundary - local_window, 0)
            post_high = min(boundary + local_window, count)
            reversed_here = False
            for axis in range(dimensions):
                n_pre = float(boundary - pre_low)
                p_t = sum(times[i] for i in range(pre_low, boundary))
                p_t2 = sum(times[i] * times[i] for i in range(pre_low, boundary))
                p_y = sum(coordinates[i][axis] for i in range(pre_low, boundary))
                p_ty = sum(times[i] * coordinates[i][axis] for i in range(pre_low, boundary))
                denom_pre = n_pre * p_t2 - p_t * p_t
                n_post = float(post_high - boundary)
                s_t = sum(times[i] for i in range(boundary, post_high))
                s_t2 = sum(times[i] * times[i] for i in range(boundary, post_high))
                s_y = sum(coordinates[i][axis] for i in range(boundary, post_high))
                s_ty = sum(times[i] * coordinates[i][axis] for i in range(boundary, post_high))
                denom_post = n_post * s_t2 - s_t * s_t
                if denom_pre <= 0.0 or denom_post <= 0.0:
                    continue
                slope_pre = (n_pre * p_ty - p_t * p_y) / denom_pre
                slope_post = (n_post * s_ty - s_t * s_y) / denom_post
                if slope_pre * slope_post < 0.0:
                    reversed_here = True
                    break
            if reversed_here:
                marked.append(boundary)
        if len(marked) <= max_full_candidates:
            scan_boundaries = marked
        else:
            last = len(marked) - 1
            scan_boundaries = [marked[i * last // (max_full_candidates - 1)]
                               for i in range(max_full_candidates)]
    for boundary in scan_boundaries:
        evaluated.add(boundary)
        candidates.append(evaluate_boundary(boundary))
    if long_track and len(scan_boundaries) > 1:
        coarse = sorted(
            (candidate for candidate in candidates if candidate["reversal"]),
            key=lambda candidate: candidate["score"],
        )[:2]
        for candidate in coarse:
            center = candidate["boundary"]
            position = scan_boundaries.index(center)
            previous = scan_boundaries[position - 1] if position > 0 else 2
            following = scan_boundaries[position + 1] if position + 1 < len(scan_boundaries) else count - 2
            radius = max(center - previous, following - center, 1)
            while radius > 1:
                step = max(radius // 4, 1)
                low = max(center - radius, 2)
                high = min(center + radius, count - 2)
                best: tuple[float, int] | None = None
                for boundary in range(low, high + 1, step):
                    if boundary in evaluated:
                        continue
                    evaluated.add(boundary)
                    result = evaluate_boundary(boundary)
                    if result["reversal"] and (best is None or result["score"] < best[0]):
                        best = (result["score"], boundary)
                    candidates.append(result)
                if best is None:
                    break
                center = best[1]
                radius = step
            for boundary in range(max(center - 1, 2), min(center + 1, count - 2) + 1):
                if boundary not in evaluated:
                    evaluated.add(boundary)
                    candidates.append(evaluate_boundary(boundary))
    reversals = [candidate for candidate in candidates if candidate["reversal"]]
    if not reversals:
        measurement = {
            "id": "bounce-velocity-change",
            "quantity": "bounce.velocity_change",
            "value": None,
            "uncertainty": None,
            "unit": unit,
            "coordinate_frame": frame,
            "status": "indeterminate",
            "event_status": "indeterminate",
            "method": "piecewise_polynomial_kink_analysis",
            "evidence_ids": ids,
            "limitations": [
                f"no observation boundary between t={times[0]} and t={times[-1]} showed a velocity reversal on the dominant axis",
                "a single-camera track cannot distinguish a bounce from other velocity discontinuities",
                "event status is indeterminate rather than a negative detection",
            ],
            "uncertainty_status": {"status": "not_quantified", "reason": "no candidate event was localized"},
        }
        event = {
            "id": "bounce-1", "event_type": "bounce",
            "start_time_s": times[0], "end_time_s": times[-1],
            "participant_entity_ids": ["track-1"], "evidence_observation_ids": ids,
            "confidence": None, "confidence_basis": None,
            "event_status": "indeterminate",
            "uncertainty": {"status": "not_quantified", "reason": "no candidate event was localized"},
        }
        return measurement, event
    best_score = min(candidate["score"] for candidate in reversals)
    tolerance = best_score * 1.25 + 1e-12
    eligible = [candidate for candidate in reversals if candidate["score"] <= tolerance]
    def distance(candidate):
        return abs(candidate["t_b"] - vertex_time) if vertex_time is not None else 0.0
    eligible.sort(key=lambda candidate: (
        distance(candidate),
        -min(candidate["pre"].count, candidate["post"].count),
        candidate["boundary"],
    ))
    candidate = eligible[0]

    def acceleration_resolved() -> bool:
        if not candidate["both"]:
            return True
        for axis in range(dimensions):
            for segment in (candidate["pre"], candidate["post"]):
                value = segment.acceleration(axis)
                se = segment.acceleration_se(axis)
                if value is None or se is None:
                    return False
                critical = _t_critical_two_sided(1.0 - confidence_level, segment.df())
                if abs(value) <= critical * se and axis == candidate["motion_axis"]:
                    return False
        return True

    confirmed = candidate["significant"] and candidate["same_sign"] is not False and acceleration_resolved()
    event_status = "confirmed" if confirmed else "provisional"
    widths = []
    available = True
    for axis in range(dimensions):
        se_pre = candidate["pre"].velocity_se(candidate["t_b"], axis)
        se_post = candidate["post"].velocity_se(candidate["t_b"], axis)
        if se_pre is None or se_post is None:
            available = False
            break
        critical = _t_critical_two_sided(1.0 - confidence_level, min(candidate["pre"].df(), candidate["post"].df()))
        widths.append(critical * math.sqrt(se_pre ** 2 + se_post ** 2))
    method = {
        (True, True): "piecewise_quadratic_kink_analysis",
        (False, False): "piecewise_linear_kink_analysis",
    }.get((candidate["pre"].quadratic, candidate["post"].quadratic), "piecewise_polynomial_kink_analysis")
    limitations = [
        f"candidate window [{candidate['t_start']}, {candidate['t_end']}] bracketed by observations "
        f"{ids[candidate['boundary'] - 1]} and {ids[candidate['boundary']]}; true impact time lies inside the window",
        f"dominant axis index {candidate['motion_axis']}; velocity reverses from "
        f"{candidate['pre_velocity'][candidate['motion_axis']]:.4f} to "
        f"{candidate['post_velocity'][candidate['motion_axis']]:.4f} {frame}/s",
        "velocity change exceeds the two-sided Student-t threshold at the configured significance level"
        if candidate["significant"] else
        "velocity change is not statistically resolved at the configured significance level",
        "the boundary was selected by scanning candidate splits, so the t threshold is "
        "post-selection and does not correct for multiple comparisons — treat significance "
        "as a ranking heuristic, not a calibrated false-positive rate",
        "a single-camera track cannot identify surface geometry, restitution, or forces",
        "event confidence is not a calibrated probability and is intentionally left unset",
    ]
    measurement = {
        "id": "bounce-velocity-change",
        "quantity": "bounce.velocity_change",
        "value": candidate["delta"],
        "uncertainty": widths if available else None,
        "unit": unit,
        "coordinate_frame": frame,
        "status": "calibrated_estimate" if frame != "image_px" else "estimated",
        "event_status": event_status,
        "method": method,
        "evidence_ids": ids,
        "limitations": limitations,
        "uncertainty_status": (
            _quantified("student_t_interval_for_velocity_difference", confidence_level, _event_assumptions())
            if available else
            {"status": "not_quantified", "reason": "at least one observation side has fewer than three samples; velocity standard error is not estimable"}
        ),
    }
    event = {
        "id": "bounce-1", "event_type": "bounce",
        "start_time_s": candidate["t_start"], "end_time_s": candidate["t_end"],
        "participant_entity_ids": ["track-1"],
        "evidence_observation_ids": [ids[candidate["boundary"] - 1], ids[candidate["boundary"]]],
        "confidence": None, "confidence_basis": None,
        "event_status": event_status,
        "uncertainty": measurement["uncertainty_status"],
    }
    return measurement, event


__all__ = ["KernelError", "KernelInvocation", "find_kernel_binary", "parse_csv", "python_fallback", "run_kernel"]
