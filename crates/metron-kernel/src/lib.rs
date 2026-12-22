//! Metron's deterministic, framework-independent measurement kernel.
//!
//! The kernel operates on timestamped coordinates. It estimates motion,
//! quantifies model-based estimation uncertainty, and tests simple event
//! hypotheses (for example an apparent bounce) without pretending that a
//! single-camera track identifies a physical world state.

use std::fmt;

pub mod result;
pub mod stats;
pub mod world;
pub use result::{ResultEnvelope, ResultValidationError, RESULT_SCHEMA_VERSION};
pub use world::{Entity, EventHypothesis, Relationship, WorldModel, WorldModelError};

#[derive(Debug, Clone, PartialEq)]
pub struct PerceptionScore {
    /// Raw score as produced by the provider; not necessarily a probability.
    pub value: f64,
    pub metric: String,
    pub provider: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub id: String,
    pub source_id: String,
    pub timestamp_s: f64,
    pub coordinates: Vec<f64>,
    pub coordinate_frame: String,
    pub perception_score: Option<PerceptionScore>,
}

/// Status of an event hypothesis attached to a measurement record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventStatus {
    /// The supported estimators found statistically significant evidence.
    Confirmed,
    /// A candidate event exists but does not meet the confirmation criteria.
    Provisional,
    /// The evidence does not support an event, or leaves it unresolved.
    Indeterminate,
}

impl EventStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            EventStatus::Confirmed => "confirmed",
            EventStatus::Provisional => "provisional",
            EventStatus::Indeterminate => "indeterminate",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Measurement {
    pub id: String,
    pub quantity: String,
    /// Estimated value(s), or `None` when the quantity is indeterminate.
    pub value: Option<Vec<f64>>,
    /// Half-width of the confidence interval for each component, when quantified.
    pub uncertainty: Option<Vec<f64>>,
    pub unit: String,
    pub coordinate_frame: String,
    pub status: ResultStatus,
    pub event_status: EventStatus,
    pub method: String,
    pub evidence_ids: Vec<String>,
    pub limitations: Vec<String>,
    pub uncertainty_status: UncertaintyStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResultStatus {
    Estimated,
    CalibratedEstimate,
    Indeterminate,
}

impl ResultStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            ResultStatus::Estimated => "estimated",
            ResultStatus::CalibratedEstimate => "calibrated_estimate",
            ResultStatus::Indeterminate => "indeterminate",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum UncertaintyStatus {
    NotQuantified {
        reason: String,
    },
    Quantified {
        method: String,
        confidence_level: f64,
        assumptions: Vec<String>,
    },
}

impl UncertaintyStatus {
    pub fn is_quantified(&self) -> bool {
        matches!(self, UncertaintyStatus::Quantified { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EstimateError {
    TooFewObservations,
    EmptyCoordinates { observation_id: String },
    DimensionMismatch { observation_id: String },
    FrameMismatch { observation_id: String },
    InvalidTimestamp { observation_id: String },
    NonIncreasingTimestamps { first_id: String, second_id: String },
    NonFiniteCoordinate { observation_id: String },
    InvalidCalibration,
    ExpectedPlanarCoordinates,
    CalibrationFrameMismatch,
    InsufficientSamplesForModel,
    SingularTrajectoryModel,
    InvalidConfidenceLevel,
    EventNotLocatable,
}

impl fmt::Display for EstimateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for EstimateError {}

/// Solve a 3x3 linear system with partial pivoting (Gaussian elimination).
pub(crate) fn solve_3x3(
    mut matrix: [[f64; 3]; 3],
    mut rhs: [f64; 3],
) -> Result<[f64; 3], EstimateError> {
    for pivot in 0..3 {
        let mut best = pivot;
        for row in pivot + 1..3 {
            if matrix[row][pivot].abs() > matrix[best][pivot].abs() {
                best = row;
            }
        }
        if matrix[best][pivot].abs() <= f64::EPSILON {
            return Err(EstimateError::SingularTrajectoryModel);
        }
        matrix.swap(pivot, best);
        rhs.swap(pivot, best);
        let divisor = matrix[pivot][pivot];
        for value in &mut matrix[pivot][pivot..] {
            *value /= divisor;
        }
        rhs[pivot] /= divisor;
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            for column in pivot..3 {
                matrix[row][column] -= factor * matrix[pivot][column];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    if rhs.iter().any(|value| !value.is_finite()) {
        return Err(EstimateError::SingularTrajectoryModel);
    }
    Ok(rhs)
}

/// Shared estimator configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct FitOptions {
    /// Confidence level for reported intervals, strictly between 0 and 1.
    pub confidence_level: f64,
    /// Significance level used to confirm an event hypothesis.
    pub acceleration_significance: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            confidence_level: 0.95,
            acceleration_significance: 0.05,
        }
    }
}

fn validate_options(options: &FitOptions) -> Result<(), EstimateError> {
    let valid_level = options.confidence_level.is_finite()
        && options.confidence_level > 0.0
        && options.confidence_level < 1.0;
    let valid_significance = options.acceleration_significance.is_finite()
        && options.acceleration_significance > 0.0
        && options.acceleration_significance < 1.0;
    if valid_level && valid_significance {
        Ok(())
    } else {
        Err(EstimateError::InvalidConfidenceLevel)
    }
}

/// Validate observations, sort them by source time, and check consistency.
fn prepare_observations(
    observations: &[Observation],
    minimum: usize,
    too_few: EstimateError,
) -> Result<Vec<Observation>, EstimateError> {
    if observations.len() < minimum {
        return Err(too_few);
    }
    for observation in observations {
        if !observation.timestamp_s.is_finite() {
            return Err(EstimateError::InvalidTimestamp {
                observation_id: observation.id.clone(),
            });
        }
        if observation.coordinates.is_empty() {
            return Err(EstimateError::EmptyCoordinates {
                observation_id: observation.id.clone(),
            });
        }
        if observation
            .coordinates
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(EstimateError::NonFiniteCoordinate {
                observation_id: observation.id.clone(),
            });
        }
    }
    let mut ordered = observations.to_vec();
    ordered.sort_by(|a, b| a.timestamp_s.total_cmp(&b.timestamp_s));
    let first = &ordered[0];
    for observation in ordered.iter().skip(1) {
        if observation.coordinates.len() != first.coordinates.len() {
            return Err(EstimateError::DimensionMismatch {
                observation_id: observation.id.clone(),
            });
        }
        if observation.coordinate_frame != first.coordinate_frame {
            return Err(EstimateError::FrameMismatch {
                observation_id: observation.id.clone(),
            });
        }
    }
    if let Some(pair) = ordered
        .windows(2)
        .find(|pair| pair[1].timestamp_s <= pair[0].timestamp_s)
    {
        return Err(EstimateError::NonIncreasingTimestamps {
            first_id: pair[0].id.clone(),
            second_id: pair[1].id.clone(),
        });
    }
    Ok(ordered)
}

const OLS_ASSUMPTIONS: [&str; 2] = [
    "residuals are treated as independent, zero-mean, equal-variance errors",
    "interval covers scatter around the fitted model only; correlated tracking, timing, and calibration error are not propagated",
];

/// Estimate interval velocities from source-time-ordered coordinates.
///
/// Coordinates are not rescaled: `image_px` yields `image_px/s`, not m/s.
/// Input is sorted by timestamp, and every interval cites its two source
/// observations. Localization/timing uncertainty is explicitly unquantified.
pub fn estimate_velocity(observations: &[Observation]) -> Result<Vec<Measurement>, EstimateError> {
    let ordered = prepare_observations(observations, 2, EstimateError::TooFewObservations)?;
    let mut measurements = Vec::with_capacity(ordered.len() - 1);
    for (index, pair) in ordered.windows(2).enumerate() {
        let (start, end) = (&pair[0], &pair[1]);
        let dt = end.timestamp_s - start.timestamp_s;
        let value = start
            .coordinates
            .iter()
            .zip(&end.coordinates)
            .map(|(a, b)| (b - a) / dt)
            .collect();
        measurements.push(Measurement {
            id: format!("velocity-{index}"),
            quantity: "coordinate_velocity".into(),
            value: Some(value),
            uncertainty: None,
            unit: format!("{}/s", start.coordinate_frame),
            coordinate_frame: start.coordinate_frame.clone(),
            status: ResultStatus::Estimated,
            event_status: EventStatus::Indeterminate,
            method: "two_point_finite_difference".into(),
            evidence_ids: vec![start.id.clone(), end.id.clone()],
            limitations: vec![
                "interval estimate; sensitive to localization and timestamp noise".into(),
                "no calibration is applied; physical meaning depends on the input coordinate frame"
                    .into(),
            ],
            uncertainty_status: UncertaintyStatus::NotQuantified {
                reason: "localization and timestamp error are not propagated".into(),
            },
        });
    }
    Ok(measurements)
}

/// A deliberately limited planar scale calibration.
///
/// This converts coordinates in one image plane to a metric plane using one
/// known scale. It is valid only when the measured motion lies in the calibrated
/// plane and perspective distortion is negligible or already corrected. It
/// cannot recover depth or general 3D geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanarScaleCalibration {
    pub calibration_id: String,
    pub source_frame: String,
    pub world_frame: String,
    pub origin_px: [f64; 2],
    pub meters_per_pixel: f64,
}

impl PlanarScaleCalibration {
    pub fn from_reference_length(
        calibration_id: impl Into<String>,
        source_frame: impl Into<String>,
        world_frame: impl Into<String>,
        origin_px: [f64; 2],
        reference_length_px: f64,
        reference_length_m: f64,
    ) -> Result<Self, EstimateError> {
        if !reference_length_px.is_finite()
            || !reference_length_m.is_finite()
            || reference_length_px <= 0.0
            || reference_length_m <= 0.0
            || origin_px.iter().any(|v| !v.is_finite())
        {
            return Err(EstimateError::InvalidCalibration);
        }
        let meters_per_pixel = reference_length_m / reference_length_px;
        if !meters_per_pixel.is_finite() || meters_per_pixel <= 0.0 {
            return Err(EstimateError::InvalidCalibration);
        }
        Ok(Self {
            calibration_id: calibration_id.into(),
            source_frame: source_frame.into(),
            world_frame: world_frame.into(),
            origin_px,
            meters_per_pixel,
        })
    }

    pub fn transform_point(&self, point_px: [f64; 2]) -> Result<[f64; 2], EstimateError> {
        if point_px.iter().any(|v| !v.is_finite())
            || !self.meters_per_pixel.is_finite()
            || self.meters_per_pixel <= 0.0
        {
            return Err(EstimateError::InvalidCalibration);
        }
        let transformed = [
            (point_px[0] - self.origin_px[0]) * self.meters_per_pixel,
            (point_px[1] - self.origin_px[1]) * self.meters_per_pixel,
        ];
        if transformed.iter().any(|v| !v.is_finite()) {
            return Err(EstimateError::InvalidCalibration);
        }
        Ok(transformed)
    }
}

/// Global least-squares linear trajectory fit against actual source time.
///
/// This returns a constant-velocity model and an RMS position residual. It is
/// appropriate only as a descriptive fit over the selected interval; curvature,
/// collisions, camera movement, and correlated detection error can invalidate
/// its interpretation. At least two samples are required; more samples improve
/// residual diagnostics but do not guarantee physical validity.
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryFit {
    pub velocity: Measurement,
    pub intercept: Vec<f64>,
    pub residual_rms: f64,
    pub sample_count: usize,
}

pub fn fit_linear_trajectory(observations: &[Observation]) -> Result<TrajectoryFit, EstimateError> {
    fit_linear_trajectory_with_options(observations, &FitOptions::default())
}

pub fn fit_linear_trajectory_with_options(
    observations: &[Observation],
    options: &FitOptions,
) -> Result<TrajectoryFit, EstimateError> {
    validate_options(options)?;
    let ordered = prepare_observations(observations, 2, EstimateError::TooFewObservations)?;
    let first = &ordered[0];
    let times: Vec<f64> = ordered
        .iter()
        .map(|o| o.timestamp_s - first.timestamp_s)
        .collect();
    let dimensions = first.coordinates.len();
    let mut velocity = Vec::with_capacity(dimensions);
    let mut intercept = Vec::with_capacity(dimensions);
    let mut half_widths = Vec::with_capacity(dimensions);
    let mut uncertainty_available = true;
    let mut squared_error = 0.0;
    let mut minimum_df = f64::INFINITY;
    for axis in 0..dimensions {
        let values: Vec<f64> = ordered.iter().map(|o| o.coordinates[axis]).collect();
        let fit = stats::ols_linear(&times, &values)?;
        velocity.push(fit.slope);
        intercept.push(fit.intercept);
        squared_error += fit.residual_rms * fit.residual_rms * times.len() as f64;
        let df = fit.degrees_of_freedom();
        minimum_df = minimum_df.min(df);
        match fit.slope_standard_error() {
            Some(standard_error) => {
                let critical = if df > 0.0 {
                    stats::student_t_critical_two_sided(1.0 - options.confidence_level, df)
                        .ok_or(EstimateError::InvalidConfidenceLevel)?
                } else {
                    0.0
                };
                half_widths.push(critical * standard_error);
            }
            None => uncertainty_available = false,
        }
    }
    let residual_rms = (squared_error / (ordered.len() * dimensions) as f64).sqrt();
    let (uncertainty, uncertainty_status) = if uncertainty_available {
        (
            Some(half_widths),
            UncertaintyStatus::Quantified {
                method: "ordinary_least_squares_slope_standard_error_student_t".into(),
                confidence_level: options.confidence_level,
                assumptions: OLS_ASSUMPTIONS.iter().map(|s| s.to_string()).collect(),
            },
        )
    } else {
        (
            None,
            UncertaintyStatus::NotQuantified {
                reason: "fewer than three observations; residual variance is not estimable".into(),
            },
        )
    };
    let mut limitations = vec![
        "constant-velocity model over the selected interval".into(),
        "no calibration is applied; physical meaning depends on the input coordinate frame".into(),
        "RMS residual is descriptive, not a per-point bound".into(),
    ];
    if uncertainty.is_some() {
        limitations
            .push("confidence interval is model-based and assumes independent residuals".into());
    }
    Ok(TrajectoryFit {
        velocity: Measurement {
            id: "trajectory-velocity-fit".into(),
            quantity: "mean_coordinate_velocity".into(),
            value: Some(velocity),
            uncertainty,
            unit: format!("{}/s", first.coordinate_frame),
            coordinate_frame: first.coordinate_frame.clone(),
            status: ResultStatus::Estimated,
            event_status: EventStatus::Indeterminate,
            method: "ordinary_least_squares_linear_trajectory".into(),
            evidence_ids: ordered.iter().map(|o| o.id.clone()).collect(),
            limitations,
            uncertainty_status,
        },
        intercept,
        residual_rms,
        sample_count: ordered.len(),
    })
}

/// Classification assigned to a quadratic motion model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionClassification {
    /// Acceleration is not distinguishable from zero.
    ConstantVelocity,
    /// A statistically resolved acceleration exists in a non-vertical or
    /// multi-axis pattern, or in more than one axis.
    ConstantAcceleration,
    /// Resolved acceleration is confined to the vertical (second) image axis,
    /// consistent with ballistic motion under gravity.
    BallisticParabola,
}

impl MotionClassification {
    pub fn as_str(&self) -> &'static str {
        match self {
            MotionClassification::ConstantVelocity => "constant_velocity",
            MotionClassification::ConstantAcceleration => "constant_acceleration",
            MotionClassification::BallisticParabola => "ballistic_parabola",
        }
    }
}

/// Quadratic least-squares motion model in each coordinate axis.
///
/// Position is modeled as `p(t) = p0 + v0 * (t - t_ref) + 0.5 * a *
/// (t - t_ref)^2`. The estimated velocity and acceleration are evaluated at
/// `t_ref`, the mean observation timestamp. This smooth model fit avoids direct
/// second differences but does not by itself establish that constant
/// acceleration is physically appropriate.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticTrajectoryFit {
    pub position_at_reference: Vec<f64>,
    pub velocity_at_reference: Measurement,
    pub acceleration: Measurement,
    /// `Some(true)` when the acceleration confidence interval excludes zero
    /// along at least one axis; `None` when intervals are unavailable.
    pub acceleration_resolved: Option<bool>,
    pub reference_timestamp_s: f64,
    pub residual_rms: f64,
    pub sample_count: usize,
}

impl QuadraticTrajectoryFit {
    pub fn motion_classification(&self) -> MotionClassification {
        let Some(value) = self.acceleration.value.as_ref() else {
            return MotionClassification::ConstantVelocity;
        };
        let widths = self.acceleration.uncertainty.as_ref();
        let scale = value
            .iter()
            .map(|item| item.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        // A component counts as resolved only when it exceeds its interval AND
        // is not numerical noise relative to the largest acceleration axis.
        let floor = 1.0e-6 * scale;
        let resolved = |axis: usize| -> bool {
            let magnitude = value[axis].abs();
            magnitude > floor
                && match widths {
                    Some(widths) => magnitude > widths[axis],
                    None => magnitude > floor,
                }
        };
        let resolved_axes: Vec<usize> = (0..value.len()).filter(|axis| resolved(*axis)).collect();
        if resolved_axes.is_empty() {
            return MotionClassification::ConstantVelocity;
        }
        if value.len() >= 2 && resolved_axes == vec![1] {
            MotionClassification::BallisticParabola
        } else {
            MotionClassification::ConstantAcceleration
        }
    }
}

pub fn fit_quadratic_trajectory(
    observations: &[Observation],
) -> Result<QuadraticTrajectoryFit, EstimateError> {
    fit_quadratic_trajectory_with_options(observations, &FitOptions::default())
}

pub fn fit_quadratic_trajectory_with_options(
    observations: &[Observation],
    options: &FitOptions,
) -> Result<QuadraticTrajectoryFit, EstimateError> {
    validate_options(options)?;
    let ordered =
        prepare_observations(observations, 3, EstimateError::InsufficientSamplesForModel)?;
    let first = &ordered[0];
    let times: Vec<f64> = ordered.iter().map(|o| o.timestamp_s).collect();
    let dimensions = first.coordinates.len();
    let mut positions = Vec::with_capacity(dimensions);
    let mut velocities = Vec::with_capacity(dimensions);
    let mut accelerations = Vec::with_capacity(dimensions);
    let mut velocity_widths = Vec::with_capacity(dimensions);
    let mut acceleration_widths = Vec::with_capacity(dimensions);
    let mut velocity_uncertain = true;
    let mut acceleration_uncertain = true;
    let mut squared_error = 0.0;
    let mut reference_timestamp_s = 0.0;
    for axis in 0..dimensions {
        let values: Vec<f64> = ordered.iter().map(|o| o.coordinates[axis]).collect();
        let fit = stats::ols_quadratic(&times, &values)?;
        let reference = fit.reference_time;
        reference_timestamp_s = reference;
        positions.push(fit.position_at(reference));
        velocities.push(fit.velocity_at(reference));
        accelerations.push(fit.acceleration());
        squared_error += fit.residual_rms * fit.residual_rms * times.len() as f64;
        let critical = if fit.sample_count > 3 {
            stats::student_t_critical_two_sided(
                1.0 - options.confidence_level,
                fit.degrees_of_freedom(),
            )
            .ok_or(EstimateError::InvalidConfidenceLevel)?
        } else {
            0.0
        };
        match fit.velocity_standard_error(reference) {
            Some(se) => velocity_widths.push(critical * se),
            None => velocity_uncertain = false,
        }
        match fit.acceleration_standard_error() {
            Some(se) => acceleration_widths.push(critical * se),
            None => acceleration_uncertain = false,
        }
    }
    let residual_rms = (squared_error / (ordered.len() * dimensions) as f64).sqrt();
    let evidence_ids: Vec<String> = ordered.iter().map(|o| o.id.clone()).collect();
    let frame = first.coordinate_frame.clone();
    let assumptions: Vec<String> = OLS_ASSUMPTIONS.iter().map(|s| s.to_string()).collect();
    let (velocity_uncertainty, velocity_status) = if velocity_uncertain {
        (
            Some(velocity_widths),
            UncertaintyStatus::Quantified {
                method: "ordinary_least_squares_coefficient_standard_error_student_t".into(),
                confidence_level: options.confidence_level,
                assumptions: assumptions.clone(),
            },
        )
    } else {
        (
            None,
            UncertaintyStatus::NotQuantified {
                reason: "fewer than four observations; residual variance is not estimable".into(),
            },
        )
    };
    let (acceleration_uncertainty, acceleration_status) = if acceleration_uncertain {
        (
            Some(acceleration_widths.clone()),
            UncertaintyStatus::Quantified {
                method: "ordinary_least_squares_coefficient_standard_error_student_t".into(),
                confidence_level: options.confidence_level,
                assumptions,
            },
        )
    } else {
        (
            None,
            UncertaintyStatus::NotQuantified {
                reason: "fewer than four observations; residual variance is not estimable".into(),
            },
        )
    };
    let acceleration_scale = accelerations
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let acceleration_floor = 1.0e-6 * acceleration_scale;
    let acceleration_resolved = if acceleration_uncertain {
        Some(
            accelerations
                .iter()
                .zip(&acceleration_widths)
                .any(|(value, width)| value.abs() > acceleration_floor && value.abs() > *width),
        )
    } else {
        None
    };
    let acceleration_limitations = vec![
        "quadratic trajectory is a model, not direct observation".into(),
        "constant acceleration may not hold across collisions or changing forces".into(),
    ];
    let mut fit = QuadraticTrajectoryFit {
        position_at_reference: positions,
        velocity_at_reference: Measurement {
            id: "quadratic-velocity".into(),
            quantity: "coordinate_velocity_at_reference_time".into(),
            value: Some(velocities),
            uncertainty: velocity_uncertainty,
            unit: format!("{frame}/s"),
            coordinate_frame: frame.clone(),
            status: ResultStatus::Estimated,
            event_status: EventStatus::Indeterminate,
            method: "quadratic_least_squares_trajectory".into(),
            evidence_ids: evidence_ids.clone(),
            limitations: vec![
                "quadratic trajectory is a model, not direct observation".into(),
                "uncertainty intervals assume independent residuals".into(),
            ],
            uncertainty_status: velocity_status,
        },
        acceleration: Measurement {
            id: "quadratic-acceleration".into(),
            quantity: "coordinate_acceleration".into(),
            value: Some(accelerations),
            uncertainty: acceleration_uncertainty,
            unit: format!("{frame}/s^2"),
            coordinate_frame: frame,
            status: ResultStatus::Estimated,
            event_status: EventStatus::Indeterminate,
            method: "quadratic_least_squares_trajectory".into(),
            evidence_ids,
            limitations: acceleration_limitations,
            uncertainty_status: acceleration_status,
        },
        acceleration_resolved,
        reference_timestamp_s,
        residual_rms,
        sample_count: ordered.len(),
    };
    let classification = fit.motion_classification();
    fit.acceleration.limitations.push(format!(
        "motion classification: {}",
        classification.as_str()
    ));
    Ok(fit)
}

/// Fit a constant-velocity trajectory after applying an explicit planar scale.
///
/// This is the supported path to a calibrated metric velocity in the initial
/// kernel. The calibration model is intentionally weak (uniform scale only).
/// The returned estimate remains limited to the calibrated plane and has no
/// propagated calibration uncertainty; the calibration identifier is included
/// as evidence. Statistical velocity uncertainty is propagated with the same
/// confidence level as the uncalibrated fit.
pub fn fit_calibrated_planar_trajectory(
    observations: &[Observation],
    calibration: &PlanarScaleCalibration,
) -> Result<TrajectoryFit, EstimateError> {
    fit_calibrated_planar_trajectory_with_options(observations, calibration, &FitOptions::default())
}

pub fn fit_calibrated_planar_trajectory_with_options(
    observations: &[Observation],
    calibration: &PlanarScaleCalibration,
    options: &FitOptions,
) -> Result<TrajectoryFit, EstimateError> {
    if observations
        .iter()
        .any(|o| o.coordinate_frame != calibration.source_frame)
    {
        return Err(EstimateError::CalibrationFrameMismatch);
    }
    let mut transformed = Vec::with_capacity(observations.len());
    for observation in observations {
        if observation.coordinates.len() != 2 {
            return Err(EstimateError::ExpectedPlanarCoordinates);
        }
        let position = calibration
            .transform_point([observation.coordinates[0], observation.coordinates[1]])?;
        transformed.push(Observation {
            id: observation.id.clone(),
            source_id: observation.source_id.clone(),
            timestamp_s: observation.timestamp_s,
            coordinates: position.to_vec(),
            coordinate_frame: calibration.world_frame.clone(),
            perception_score: observation.perception_score.clone(),
        });
    }
    // Transformed coordinates are already in meters, so the fitted velocity
    // (and its standard-error width) is already metric.
    let mut fit = fit_linear_trajectory_with_options(&transformed, options)?;
    fit.velocity.quantity = "mean_planar_velocity".into();
    fit.velocity.unit = "m/s".into();
    fit.velocity.status = ResultStatus::CalibratedEstimate;
    fit.velocity.method = "planar_scale_calibration_then_ordinary_least_squares".into();
    fit.velocity
        .evidence_ids
        .push(calibration.calibration_id.clone());
    fit.velocity.limitations = vec![
        "metric estimate applies only in the calibrated plane".into(),
        "assumes uniform scale and negligible or corrected perspective distortion".into(),
        "constant-velocity model over the selected interval".into(),
        "uncertainty covers statistical scatter only; calibration and timing error are not propagated"
            .into(),
    ];
    if !fit.velocity.uncertainty_status.is_quantified() {
        fit.velocity.uncertainty_status = UncertaintyStatus::NotQuantified {
            reason: "observation, timing, calibration, and model uncertainty are not propagated"
                .into(),
        };
    }
    Ok(fit)
}

/// A fitted polynomial segment used by piecewise event analysis.
enum SegmentFits {
    Quadratic(Vec<stats::QuadraticFit>),
    Linear(Vec<stats::LinearFit>),
}

struct Segment {
    fits: SegmentFits,
    count: usize,
    sse: f64,
}

impl Segment {
    fn fit(observations: &[Observation]) -> Result<Self, EstimateError> {
        if observations.len() < 2 {
            return Err(EstimateError::InsufficientSamplesForModel);
        }
        let times: Vec<f64> = observations.iter().map(|o| o.timestamp_s).collect();
        let dimensions = observations[0].coordinates.len();
        let mut sse = 0.0;
        if observations.len() >= 4 {
            let mut fits = Vec::with_capacity(dimensions);
            for axis in 0..dimensions {
                let values: Vec<f64> = observations.iter().map(|o| o.coordinates[axis]).collect();
                let fit = stats::ols_quadratic(&times, &values)?;
                sse += fit.residual_rms * fit.residual_rms * times.len() as f64;
                fits.push(fit);
            }
            Ok(Self {
                fits: SegmentFits::Quadratic(fits),
                count: times.len(),
                sse,
            })
        } else {
            let mut fits = Vec::with_capacity(dimensions);
            for axis in 0..dimensions {
                let values: Vec<f64> = observations.iter().map(|o| o.coordinates[axis]).collect();
                let fit = stats::ols_linear(&times, &values)?;
                sse += fit.residual_rms * fit.residual_rms * times.len() as f64;
                fits.push(fit);
            }
            Ok(Self {
                fits: SegmentFits::Linear(fits),
                count: times.len(),
                sse,
            })
        }
    }

    fn velocity_at(&self, t: f64, axis: usize) -> f64 {
        match &self.fits {
            SegmentFits::Quadratic(fits) => fits[axis].velocity_at(t),
            SegmentFits::Linear(fits) => fits[axis].slope,
        }
    }

    fn velocity_se(&self, t: f64, axis: usize) -> Option<f64> {
        match &self.fits {
            SegmentFits::Quadratic(fits) => fits[axis].velocity_standard_error(t),
            SegmentFits::Linear(fits) => fits[axis].slope_standard_error(),
        }
    }

    fn acceleration(&self, axis: usize) -> Option<f64> {
        match &self.fits {
            SegmentFits::Quadratic(fits) => Some(fits[axis].acceleration()),
            SegmentFits::Linear(_) => None,
        }
    }

    fn acceleration_se(&self, axis: usize) -> Option<f64> {
        match &self.fits {
            SegmentFits::Quadratic(fits) => fits[axis].acceleration_standard_error(),
            SegmentFits::Linear(_) => None,
        }
    }

    fn degrees_of_freedom(&self) -> f64 {
        match &self.fits {
            SegmentFits::Quadratic(fits) => fits[0].degrees_of_freedom(),
            SegmentFits::Linear(fits) => fits[0].degrees_of_freedom(),
        }
    }

    fn is_quadratic(&self) -> bool {
        matches!(self.fits, SegmentFits::Quadratic(_))
    }

    fn parameters_per_axis(&self) -> f64 {
        if self.is_quadratic() {
            3.0
        } else {
            2.0
        }
    }
}

struct BounceCandidate {
    boundary: usize,
    t_start: f64,
    t_end: f64,
    t_b: f64,
    pre: Segment,
    post: Segment,
    pre_velocity: Vec<f64>,
    post_velocity: Vec<f64>,
    delta_v: Vec<f64>,
    motion_axis: usize,
    reversal: bool,
    score: f64,
    significant: bool,
    same_acceleration_sign: Option<bool>,
    both_quadratic: bool,
}

struct BounceAnalysis {
    ordered: Vec<Observation>,
    dimensions: usize,
    frame: String,
    candidate: Option<BounceCandidate>,
}

fn quadratic_vertex_time(fit: &stats::QuadraticFit) -> Option<f64> {
    let [_, c1, c2] = fit.normalized_coefficients;
    if c2.abs() <= f64::EPSILON {
        return None;
    }
    Some(fit.reference_time - fit.time_scale * c1 / (2.0 * c2))
}

fn evaluate_bounce_boundary(
    ordered: &[Observation],
    boundary: usize,
    dimensions: usize,
    count: usize,
    alpha: f64,
) -> Result<BounceCandidate, EstimateError> {
    let pre = Segment::fit(&ordered[..boundary])?;
    let post = Segment::fit(&ordered[boundary..])?;
    let t_start = ordered[boundary - 1].timestamp_s;
    let t_end = ordered[boundary].timestamp_s;
    let t_b = 0.5 * (t_start + t_end);
    let pre_velocity: Vec<f64> = (0..dimensions)
        .map(|axis| pre.velocity_at(t_b, axis))
        .collect();
    let post_velocity: Vec<f64> = (0..dimensions)
        .map(|axis| post.velocity_at(t_b, axis))
        .collect();
    let delta_v: Vec<f64> = pre_velocity
        .iter()
        .zip(&post_velocity)
        .map(|(pre, post)| post - pre)
        .collect();
    let motion_axis = delta_v
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let reversal = pre_velocity[motion_axis] * post_velocity[motion_axis] < 0.0;
    let both_quadratic = pre.is_quadratic() && post.is_quadratic();
    let same_acceleration_sign = if both_quadratic {
        let a_pre = pre.acceleration(motion_axis).unwrap_or(0.0);
        let a_post = post.acceleration(motion_axis).unwrap_or(0.0);
        if a_pre.abs() <= f64::EPSILON || a_post.abs() <= f64::EPSILON {
            Some(false)
        } else {
            Some(a_pre * a_post > 0.0)
        }
    } else {
        None
    };
    let significant = match (
        pre.velocity_se(t_b, motion_axis),
        post.velocity_se(t_b, motion_axis),
    ) {
        (Some(se_pre), Some(se_post)) => {
            let df = pre.degrees_of_freedom().min(post.degrees_of_freedom());
            let critical = stats::student_t_critical_two_sided(alpha, df)
                .ok_or(EstimateError::InvalidConfidenceLevel)?;
            let combined = (se_pre * se_pre + se_post * se_post).sqrt();
            delta_v[motion_axis].abs() > critical * combined
        }
        _ => false,
    };
    let parameters = (pre.parameters_per_axis() + post.parameters_per_axis()) * dimensions as f64;
    let dof = (count * dimensions) as f64 - parameters;
    let score = (pre.sse + post.sse) / dof.max(1.0);
    Ok(BounceCandidate {
        boundary,
        t_start,
        t_end,
        t_b,
        pre,
        post,
        pre_velocity,
        post_velocity,
        delta_v,
        motion_axis,
        reversal,
        score,
        significant,
        same_acceleration_sign,
        both_quadratic,
    })
}

#[allow(clippy::too_many_arguments)]
fn refine_bounce_region(
    ordered: &[Observation],
    dimensions: usize,
    count: usize,
    alpha: f64,
    start: usize,
    radius: usize,
    candidates: &mut Vec<BounceCandidate>,
    evaluated: &mut [bool],
) -> Result<(), EstimateError> {
    let mut center = start;
    let mut radius = radius;
    while radius > 1 {
        let step = (radius / 4).max(1);
        let low = center.saturating_sub(radius).max(2);
        let high = (center + radius).min(count - 2);
        let mut best: Option<(f64, usize)> = None;
        let mut boundary = low;
        while boundary <= high {
            if !evaluated[boundary] {
                evaluated[boundary] = true;
                let candidate =
                    evaluate_bounce_boundary(ordered, boundary, dimensions, count, alpha)?;
                let better = candidate.reversal
                    && best
                        .map(|(score, _)| candidate.score < score)
                        .unwrap_or(true);
                if better {
                    best = Some((candidate.score, boundary));
                }
                candidates.push(candidate);
            }
            boundary += step;
        }
        match best {
            Some((_, next_center)) => {
                center = next_center;
                radius = step;
            }
            None => break,
        }
    }
    let low = center.saturating_sub(1).max(2);
    let high = (center + 1).min(count - 2);
    for boundary in low..=high {
        if !evaluated[boundary] {
            evaluated[boundary] = true;
            candidates.push(evaluate_bounce_boundary(
                ordered, boundary, dimensions, count, alpha,
            )?);
        }
    }
    Ok(())
}

fn analyze_bounce(
    observations: &[Observation],
    options: &FitOptions,
) -> Result<BounceAnalysis, EstimateError> {
    validate_options(options)?;
    let ordered =
        prepare_observations(observations, 4, EstimateError::InsufficientSamplesForModel)?;
    let count = ordered.len();
    let dimensions = ordered[0].coordinates.len();
    let frame = ordered[0].coordinate_frame.clone();

    // Global quadratic model for context (vertex location, acceleration axis).
    let times: Vec<f64> = ordered.iter().map(|o| o.timestamp_s).collect();
    let mut global_fits = Vec::with_capacity(dimensions);
    for axis in 0..dimensions {
        let values: Vec<f64> = ordered.iter().map(|o| o.coordinates[axis]).collect();
        global_fits.push(stats::ols_quadratic(&times, &values)?);
    }
    let global_acceleration: Vec<f64> = global_fits.iter().map(|fit| fit.acceleration()).collect();
    let _ = &global_acceleration;
    let global_vertex_time = if dimensions >= 2 {
        // Use the axis with the largest absolute acceleration to locate the apex.
        let axis = global_acceleration
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(index, _)| index)
            .unwrap_or(0);
        quadratic_vertex_time(&global_fits[axis])
    } else {
        quadratic_vertex_time(&global_fits[0])
    };
    let alpha = options.acceleration_significance;

    // Candidate windows are scanned over every boundary for short tracks. For
    // long tracks (thousands of video frames) an exhaustive scan is quadratic
    // in the number of observations: locate local velocity-sign reversals on
    // every boundary with a small O(1)-per-boundary window, evaluate the full
    // segment models only around those reversals, then refine on finer grids.
    const LOCAL_WINDOW: usize = 4;
    const MAX_FULL_CANDIDATES: usize = 64;
    let long_track = count > MAX_FULL_CANDIDATES + 4;
    let scan_boundaries: Vec<usize> = if !long_track {
        (2..=count - 2).collect()
    } else {
        let mut marked: Vec<usize> = Vec::new();
        for boundary in 2..=count - 2 {
            let pre_low = boundary.saturating_sub(LOCAL_WINDOW).max(0);
            let post_high = (boundary + LOCAL_WINDOW).min(count);
            let mut reversed = false;
            for axis in 0..dimensions {
                let mut p_t = 0.0;
                let mut p_t2 = 0.0;
                let mut p_y = 0.0;
                let mut p_ty = 0.0;
                for index in pre_low..boundary {
                    let t = times[index];
                    let y = ordered[index].coordinates[axis];
                    p_t += t;
                    p_t2 += t * t;
                    p_y += y;
                    p_ty += t * y;
                }
                let n_pre = (boundary - pre_low) as f64;
                let denom_pre = n_pre * p_t2 - p_t * p_t;
                let mut s_t = 0.0;
                let mut s_t2 = 0.0;
                let mut s_y = 0.0;
                let mut s_ty = 0.0;
                for index in boundary..post_high {
                    let t = times[index];
                    let y = ordered[index].coordinates[axis];
                    s_t += t;
                    s_t2 += t * t;
                    s_y += y;
                    s_ty += t * y;
                }
                let n_post = (post_high - boundary) as f64;
                let denom_post = n_post * s_t2 - s_t * s_t;
                if denom_pre <= 0.0 || denom_post <= 0.0 {
                    continue;
                }
                let slope_pre = (n_pre * p_ty - p_t * p_y) / denom_pre;
                let slope_post = (n_post * s_ty - s_t * s_y) / denom_post;
                if slope_pre * slope_post < 0.0 {
                    reversed = true;
                    break;
                }
            }
            if reversed {
                marked.push(boundary);
            }
        }
        if marked.len() <= MAX_FULL_CANDIDATES {
            marked
        } else {
            let last = marked.len() - 1;
            (0..MAX_FULL_CANDIDATES)
                .map(|index| marked[index * last / (MAX_FULL_CANDIDATES - 1)])
                .collect()
        }
    };
    let mut candidates: Vec<BounceCandidate> = Vec::new();
    let mut evaluated = vec![false; count + 1];
    for &boundary in &scan_boundaries {
        evaluated[boundary] = true;
        candidates.push(evaluate_bounce_boundary(
            &ordered, boundary, dimensions, count, alpha,
        )?);
    }
    if long_track && scan_boundaries.len() > 1 {
        let mut reversal_indices: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| candidate.reversal)
            .map(|(index, _)| index)
            .collect();
        reversal_indices.sort_by(|a, b| candidates[*a].score.total_cmp(&candidates[*b].score));
        reversal_indices.truncate(2);
        for index in reversal_indices {
            let start = candidates[index].boundary;
            let position = scan_boundaries
                .iter()
                .position(|boundary| *boundary == start)
                .unwrap_or(0);
            let previous = if position > 0 {
                scan_boundaries[position - 1]
            } else {
                2
            };
            let next = if position + 1 < scan_boundaries.len() {
                scan_boundaries[position + 1]
            } else {
                count - 2
            };
            let radius = (start - previous).max(next - start).max(1);
            refine_bounce_region(
                &ordered,
                dimensions,
                count,
                alpha,
                start,
                radius,
                &mut candidates,
                &mut evaluated,
            )?;
        }
    }

    let reversal_candidates: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| candidate.reversal)
        .map(|(index, _)| index)
        .collect();
    let candidate = if reversal_candidates.is_empty() {
        None
    } else {
        let best_score = reversal_candidates
            .iter()
            .map(|index| candidates[*index].score)
            .fold(f64::INFINITY, f64::min);
        let tolerance = best_score * 1.25 + 1.0e-12;
        let mut eligible: Vec<usize> = reversal_candidates
            .into_iter()
            .filter(|index| candidates[*index].score <= tolerance)
            .collect();
        // Prefer the candidate whose window is closest to the global apex, then
        // the most balanced support, then the earliest boundary.
        let vertex = global_vertex_time;
        eligible.sort_by(|a, b| {
            let ca = &candidates[*a];
            let cb = &candidates[*b];
            let distance = |candidate: &BounceCandidate| match vertex {
                Some(time) => (candidate.t_b - time).abs(),
                None => 0.0,
            };
            distance(ca)
                .total_cmp(&distance(cb))
                .then_with(|| {
                    let balance =
                        |candidate: &BounceCandidate| candidate.pre.count.min(candidate.post.count);
                    balance(cb).cmp(&balance(ca))
                })
                .then_with(|| ca.boundary.cmp(&cb.boundary))
        });
        let chosen = eligible[0];
        Some(candidates.swap_remove(chosen))
    };

    let _ = global_vertex_time;
    Ok(BounceAnalysis {
        ordered,
        dimensions,
        frame,
        candidate,
    })
}

/// Result of a single-candidate bounce event analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct EventDetection {
    /// Hypothesis record suitable for embedding in a `WorldModel`.
    pub event: EventHypothesis,
    /// Numeric evidence: the estimated velocity change across the candidate
    /// window, or `None` when the event is indeterminate.
    pub measurement: Measurement,
}

fn event_assumptions() -> Vec<String> {
    vec![
        "piecewise polynomial segments are treated as independent fits".into(),
        "residuals are treated as independent, zero-mean, equal-variance errors".into(),
        "confidence intervals cover model scatter only; not a calibrated event probability".into(),
    ]
}

/// Test whether a track contains evidence of a single bounce-like collision.
///
/// The test looks for a boundary between consecutive observations where the
/// fitted velocity along the dominant motion axis reverses sign, then compares
/// the velocity change against a two-sided Student-t threshold built from each
/// side's velocity standard error. The event is:
///
/// * **confirmed** when the reversal is statistically resolved and any
///   quadratic side models agree on acceleration sign;
/// * **provisional** when a reversal is observed but support is insufficient;
/// * **indeterminate** when no boundary shows a velocity reversal.
///
/// The reported window is the pair of source timestamps bracketing the boundary
/// (the full track range for an indeterminate event). Confidence is not a
/// calibrated probability and is left unset.
pub fn detect_bounce(
    observations: &[Observation],
    options: &FitOptions,
) -> Result<EventDetection, EstimateError> {
    let analysis = analyze_bounce(observations, options)?;
    let ordered = &analysis.ordered;
    let all_ids: Vec<String> = ordered.iter().map(|o| o.id.clone()).collect();
    let frame = analysis.frame.clone();
    let unit = format!("{frame}/s");
    let dimensions = analysis.dimensions;
    let first_time = ordered[0].timestamp_s;
    let last_time = ordered[ordered.len() - 1].timestamp_s;

    let Some(candidate) = &analysis.candidate else {
        let measurement = Measurement {
            id: "bounce-velocity-change".into(),
            quantity: "bounce.velocity_change".into(),
            value: None,
            uncertainty: None,
            unit: unit.clone(),
            coordinate_frame: frame,
            status: ResultStatus::Indeterminate,
            event_status: EventStatus::Indeterminate,
            method: "piecewise_polynomial_kink_analysis".into(),
            evidence_ids: all_ids.clone(),
            limitations: vec![
                format!(
                    "no observation boundary between t={first_time} and t={last_time} showed a velocity reversal on the dominant axis"
                ),
                "a single-camera track cannot distinguish a bounce from other velocity discontinuities".into(),
                "event status is indeterminate rather than a negative detection".into(),
            ],
            uncertainty_status: UncertaintyStatus::NotQuantified {
                reason: "no candidate event was localized".into(),
            },
        };
        let event = EventHypothesis {
            id: "bounce-1".into(),
            event_type: "bounce".into(),
            start_time_s: first_time,
            end_time_s: last_time,
            participant_entity_ids: Vec::new(),
            evidence_observation_ids: all_ids,
            confidence: None,
            confidence_basis: None,
            event_status: EventStatus::Indeterminate,
            uncertainty_status: UncertaintyStatus::NotQuantified {
                reason: "no candidate event was localized".into(),
            },
        };
        return Ok(EventDetection { event, measurement });
    };

    let confirmed = candidate.significant
        && candidate.same_acceleration_sign != Some(false)
        && quadratic_side_accelerations_resolved(candidate, options, dimensions);
    let event_status = if confirmed {
        EventStatus::Confirmed
    } else {
        EventStatus::Provisional
    };

    let mut half_widths = Vec::with_capacity(dimensions);
    let mut uncertainty_available = true;
    for axis in 0..dimensions {
        match (
            candidate.pre.velocity_se(candidate.t_b, axis),
            candidate.post.velocity_se(candidate.t_b, axis),
        ) {
            (Some(se_pre), Some(se_post)) => {
                let df = candidate
                    .pre
                    .degrees_of_freedom()
                    .min(candidate.post.degrees_of_freedom());
                let critical =
                    stats::student_t_critical_two_sided(1.0 - options.confidence_level, df)
                        .ok_or(EstimateError::InvalidConfidenceLevel)?;
                let combined = (se_pre * se_pre + se_post * se_post).sqrt();
                half_widths.push(critical * combined);
            }
            _ => uncertainty_available = false,
        }
    }
    let (uncertainty, uncertainty_status) = if uncertainty_available {
        (
            Some(half_widths),
            UncertaintyStatus::Quantified {
                method: "student_t_interval_for_velocity_difference".into(),
                confidence_level: options.confidence_level,
                assumptions: event_assumptions(),
            },
        )
    } else {
        (
            None,
            UncertaintyStatus::NotQuantified {
                reason:
                    "at least one observation side has fewer than three samples; velocity standard error is not estimable"
                        .into(),
            },
        )
    };
    let method = match (candidate.pre.is_quadratic(), candidate.post.is_quadratic()) {
        (true, true) => "piecewise_quadratic_kink_analysis",
        (false, false) => "piecewise_linear_kink_analysis",
        _ => "piecewise_polynomial_kink_analysis",
    };
    let limitations = vec![
        format!(
            "candidate window [{}, {}] bracketed by observations {} and {}; true impact time lies inside the window",
            candidate.t_start, candidate.t_end,
            ordered[candidate.boundary - 1].id, ordered[candidate.boundary].id
        ),
        format!(
            "dominant axis index {}; velocity reverses from {:.4} to {:.4} {unit}",
            candidate.motion_axis,
            candidate.pre_velocity[candidate.motion_axis],
            candidate.post_velocity[candidate.motion_axis]
        ),
        if candidate.significant {
            "velocity change exceeds the two-sided Student-t threshold at the configured significance level".into()
        } else {
            "velocity change is not statistically resolved at the configured significance level".into()
        },
        "a single-camera track cannot identify surface geometry, restitution, or forces".into(),
        "event confidence is not a calibrated probability and is intentionally left unset".into(),
    ];
    let measurement = Measurement {
        id: "bounce-velocity-change".into(),
        quantity: "bounce.velocity_change".into(),
        value: Some(candidate.delta_v.clone()),
        uncertainty,
        unit,
        coordinate_frame: frame,
        status: ResultStatus::Estimated,
        event_status,
        method: method.into(),
        evidence_ids: all_ids,
        limitations,
        uncertainty_status,
    };
    let event = EventHypothesis {
        id: "bounce-1".into(),
        event_type: "bounce".into(),
        start_time_s: candidate.t_start,
        end_time_s: candidate.t_end,
        participant_entity_ids: Vec::new(),
        evidence_observation_ids: vec![
            ordered[candidate.boundary - 1].id.clone(),
            ordered[candidate.boundary].id.clone(),
        ],
        confidence: None,
        confidence_basis: None,
        event_status,
        uncertainty_status: measurement.uncertainty_status.clone(),
    };
    Ok(EventDetection { event, measurement })
}

fn quadratic_side_accelerations_resolved(
    candidate: &BounceCandidate,
    options: &FitOptions,
    dimensions: usize,
) -> bool {
    if !candidate.both_quadratic {
        return true;
    }
    for axis in 0..dimensions {
        for segment in [&candidate.pre, &candidate.post] {
            let Some(value) = segment.acceleration(axis) else {
                return false;
            };
            let Some(se) = segment.acceleration_se(axis) else {
                return false;
            };
            let critical = stats::student_t_critical_two_sided(
                1.0 - options.confidence_level,
                segment.degrees_of_freedom(),
            );
            let Some(critical) = critical else {
                return false;
            };
            let width = critical * se;
            if value.abs() <= width && axis == candidate.motion_axis {
                return false;
            }
        }
    }
    true
}

/// Reflect (splice) a post-collision segment into the pre-collision frame so
/// that the combined track is continuous in position and velocity at the
/// candidate boundary while retaining the post-collision acceleration.
///
/// The transformation for post-boundary position `p(t)` with boundary time
/// `t_b` is `q(t) = p_pre(t_b) + (p(t) - p(t_b)) + (v_pre(t_b) - v(t_b)) (t - t_b)`.
/// This produces an "unfolded" single trajectory suitable for fitting one
/// motion model across a bounce. Returned observation IDs are prefixed with
/// `reflected-`; timestamps and perception scores are preserved.
///
/// Returns `EstimateError::EventNotLocatable` when no bounce candidate exists.
pub fn reflect_trajectory(
    observations: &[Observation],
    options: &FitOptions,
) -> Result<Vec<Observation>, EstimateError> {
    let analysis = analyze_bounce(observations, options)?;
    let Some(candidate) = &analysis.candidate else {
        return Err(EstimateError::EventNotLocatable);
    };
    let ordered = &analysis.ordered;
    let dimensions = analysis.dimensions;
    let t_b = candidate.t_b;
    let pre_at_b: Vec<f64> = (0..dimensions)
        .map(|axis| segment_position_at(&candidate.pre, axis, t_b))
        .collect();
    let post_at_b: Vec<f64> = (0..dimensions)
        .map(|axis| segment_position_at(&candidate.post, axis, t_b))
        .collect();
    let mut reflected = Vec::with_capacity(ordered.len());
    for observation in &ordered[..candidate.boundary] {
        reflected.push(observation.clone());
    }
    for observation in &ordered[candidate.boundary..] {
        let elapsed = observation.timestamp_s - t_b;
        let coordinates: Vec<f64> = (0..dimensions)
            .map(|axis| {
                pre_at_b[axis]
                    + (observation.coordinates[axis] - post_at_b[axis])
                    + (candidate.pre_velocity[axis] - candidate.post_velocity[axis]) * elapsed
            })
            .collect();
        reflected.push(Observation {
            id: format!("reflected-{}", observation.id),
            source_id: observation.source_id.clone(),
            timestamp_s: observation.timestamp_s,
            coordinates,
            coordinate_frame: observation.coordinate_frame.clone(),
            perception_score: observation.perception_score.clone(),
        });
    }
    Ok(reflected)
}

/// Evaluate a segment's fitted position at time `t` on one axis.
fn segment_position_at(segment: &Segment, axis: usize, t: f64) -> f64 {
    match &segment.fits {
        SegmentFits::Quadratic(fits) => fits[axis].position_at(t),
        SegmentFits::Linear(fits) => fits[axis].predict(t),
    }
}

/// Linear-segment bounce model comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearBounceCandidates {
    /// Constant-velocity fit on the pre-boundary observations.
    pub pre_model: TrajectoryFit,
    /// Constant-velocity fit on the post-boundary observations.
    pub post_model: TrajectoryFit,
    /// Constant-velocity fit over the single-line (unfolded) interpretation.
    pub unfolded_model: TrajectoryFit,
    /// Implied velocity jump `v_post - v_pre` at the candidate boundary.
    pub velocity_jump: Measurement,
    /// Boundary index (number of observations before the boundary).
    pub boundary_index: usize,
    /// RMS residual of a single constant-velocity fit over the original track.
    pub single_line_residual_rms: f64,
}

/// Fit linear trajectories before and after a candidate bounce and summarize
/// the model comparison, including the implied velocity jump.
///
/// Candidate boundaries require a velocity-sign reversal on the dominant axis.
/// Returns `EstimateError::EventNotLocatable` when no boundary qualifies.
pub fn reflect_linear_candidates(
    observations: &[Observation],
    options: &FitOptions,
) -> Result<LinearBounceCandidates, EstimateError> {
    validate_options(options)?;
    let ordered =
        prepare_observations(observations, 4, EstimateError::InsufficientSamplesForModel)?;
    let count = ordered.len();
    let dimensions = ordered[0].coordinates.len();
    let times: Vec<f64> = ordered.iter().map(|o| o.timestamp_s).collect();

    struct LinearCandidate {
        boundary: usize,
        motion_axis: usize,
        score: f64,
    }
    let mut candidates = Vec::new();
    for boundary in 2..=count - 2 {
        let mut delta = Vec::with_capacity(dimensions);
        let mut sse = 0.0;
        for axis in 0..dimensions {
            let pre_values: Vec<f64> = ordered[..boundary]
                .iter()
                .map(|o| o.coordinates[axis])
                .collect();
            let post_values: Vec<f64> = ordered[boundary..]
                .iter()
                .map(|o| o.coordinates[axis])
                .collect();
            let pre = stats::ols_linear(&times[..boundary], &pre_values)?;
            let post = stats::ols_linear(&times[boundary..], &post_values)?;
            sse += (pre.residual_rms * pre.residual_rms + post.residual_rms * post.residual_rms)
                * count as f64
                / 2.0;
            delta.push(post.slope - pre.slope);
        }
        let motion_axis = delta
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(index, _)| index)
            .unwrap_or(0);
        let pre_slope = {
            let pre_values: Vec<f64> = ordered[..boundary]
                .iter()
                .map(|o| o.coordinates[motion_axis])
                .collect();
            stats::ols_linear(&times[..boundary], &pre_values)?.slope
        };
        let post_slope = {
            let post_values: Vec<f64> = ordered[boundary..]
                .iter()
                .map(|o| o.coordinates[motion_axis])
                .collect();
            stats::ols_linear(&times[boundary..], &post_values)?.slope
        };
        if pre_slope * post_slope < 0.0 {
            let dof = ((count * dimensions) as f64 - 4.0 * dimensions as f64).max(1.0);
            candidates.push(LinearCandidate {
                boundary,
                motion_axis,
                score: sse / dof,
            });
        }
    }
    let Some(best) = candidates.into_iter().min_by(|a, b| {
        a.score
            .total_cmp(&b.score)
            .then(a.boundary.cmp(&b.boundary))
    }) else {
        return Err(EstimateError::EventNotLocatable);
    };

    let mut pre_model = fit_linear_trajectory_with_options(&ordered[..best.boundary], options)?;
    let mut post_model = fit_linear_trajectory_with_options(&ordered[best.boundary..], options)?;
    let single_line = fit_linear_trajectory_with_options(&ordered, options)?;
    let t_b = 0.5 * (ordered[best.boundary - 1].timestamp_s + ordered[best.boundary].timestamp_s);
    let pre_velocity: Vec<f64> = (0..dimensions)
        .map(|axis| {
            pre_model
                .velocity
                .value
                .as_ref()
                .map(|values| values[axis])
                .unwrap_or(0.0)
        })
        .collect();
    let post_velocity: Vec<f64> = (0..dimensions)
        .map(|axis| {
            post_model
                .velocity
                .value
                .as_ref()
                .map(|values| values[axis])
                .unwrap_or(0.0)
        })
        .collect();

    // Build the unfolded (single-line) observations using the linear models.
    let pre_at_b: Vec<f64> = pre_model
        .intercept
        .iter()
        .zip(&pre_velocity)
        .map(|(intercept, slope)| intercept + slope * (t_b - ordered[0].timestamp_s))
        .collect();
    let post_at_b: Vec<f64> = post_model
        .intercept
        .iter()
        .zip(&post_velocity)
        .map(|(intercept, slope)| intercept + slope * (t_b - ordered[best.boundary].timestamp_s))
        .collect();
    let mut unfolded_observations = Vec::with_capacity(count);
    for observation in &ordered[..best.boundary] {
        unfolded_observations.push(observation.clone());
    }
    for observation in &ordered[best.boundary..] {
        let elapsed = observation.timestamp_s - t_b;
        let coordinates: Vec<f64> = (0..dimensions)
            .map(|axis| {
                pre_at_b[axis]
                    + (observation.coordinates[axis] - post_at_b[axis])
                    + (pre_velocity[axis] - post_velocity[axis]) * elapsed
            })
            .collect();
        unfolded_observations.push(Observation {
            id: format!("reflected-{}", observation.id),
            source_id: observation.source_id.clone(),
            timestamp_s: observation.timestamp_s,
            coordinates,
            coordinate_frame: observation.coordinate_frame.clone(),
            perception_score: observation.perception_score.clone(),
        });
    }
    let mut unfolded_model = fit_linear_trajectory_with_options(&unfolded_observations, options)?;

    // Velocity jump with an approximate uncertainty from the slope errors.
    let mut delta = Vec::with_capacity(dimensions);
    let mut widths = Vec::with_capacity(dimensions);
    let mut uncertainty_available = true;
    let mut min_df = f64::INFINITY;
    for axis in 0..dimensions {
        let pre_values: Vec<f64> = ordered[..best.boundary]
            .iter()
            .map(|o| o.coordinates[axis])
            .collect();
        let post_values: Vec<f64> = ordered[best.boundary..]
            .iter()
            .map(|o| o.coordinates[axis])
            .collect();
        let pre_fit = stats::ols_linear(&times[..best.boundary], &pre_values)?;
        let post_fit = stats::ols_linear(&times[best.boundary..], &post_values)?;
        delta.push(post_fit.slope - pre_fit.slope);
        let df = pre_fit
            .degrees_of_freedom()
            .min(post_fit.degrees_of_freedom());
        min_df = min_df.min(df);
        match (
            pre_fit.slope_standard_error(),
            post_fit.slope_standard_error(),
        ) {
            (Some(se_pre), Some(se_post)) => {
                let combined = (se_pre * se_pre + se_post * se_post).sqrt();
                widths.push(combined);
            }
            _ => uncertainty_available = false,
        }
    }
    let (uncertainty, uncertainty_status) = if uncertainty_available {
        let critical = stats::student_t_critical_two_sided(1.0 - options.confidence_level, min_df)
            .ok_or(EstimateError::InvalidConfidenceLevel)?;
        let scaled = widths.into_iter().map(|width| width * critical).collect();
        (
            Some(scaled),
            UncertaintyStatus::Quantified {
                method: "student_t_interval_for_slope_difference".into(),
                confidence_level: options.confidence_level,
                assumptions: event_assumptions(),
            },
        )
    } else {
        (
            None,
            UncertaintyStatus::NotQuantified {
                reason: "at least one segment has fewer than three observations; slope standard error is not estimable".into(),
            },
        )
    };
    let velocity_jump = Measurement {
        id: "linear-bounce-velocity-jump".into(),
        quantity: "bounce.velocity_change".into(),
        value: Some(delta),
        uncertainty,
        unit: format!("{}/s", ordered[0].coordinate_frame),
        coordinate_frame: ordered[0].coordinate_frame.clone(),
        status: ResultStatus::Estimated,
        event_status: EventStatus::Indeterminate,
        method: "two_segment_linear_model_comparison".into(),
        evidence_ids: ordered.iter().map(|o| o.id.clone()).collect(),
        limitations: vec![
            format!(
                "candidate boundary after {} observations between t={} and t={}",
                best.boundary,
                ordered[best.boundary - 1].timestamp_s,
                ordered[best.boundary].timestamp_s
            ),
            format!(
                "dominant axis index {}; linear segments ignore curvature",
                best.motion_axis
            ),
            "model comparison, not a confirmed event: use detect_bounce for hypothesis status"
                .into(),
        ],
        uncertainty_status,
    };

    pre_model.velocity.id = "pre-bounce-linear-velocity".into();
    post_model.velocity.id = "post-bounce-linear-velocity".into();
    unfolded_model.velocity.id = "unfolded-linear-velocity".into();
    Ok(LinearBounceCandidates {
        pre_model,
        post_model,
        unfolded_model,
        velocity_jump,
        boundary_index: best.boundary,
        single_line_residual_rms: single_line.residual_rms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(id: &str, time: f64, xy: Vec<f64>, frame: &str) -> Observation {
        Observation {
            id: id.into(),
            source_id: "clip-1".into(),
            timestamp_s: time,
            coordinates: xy,
            coordinate_frame: frame.into(),
            perception_score: None,
        }
    }

    fn bounce_track() -> Vec<Observation> {
        // Ball under gravity (y down) bouncing at t = 0.35 s.
        // Pre-impact: y = 100 + 300 t + 0.5 * 200 t^2 on [0, 0.35]
        // Post-impact: v_y flips; y = 100 + 300*0.35 + 100*0.35^2
        //   - 240(t-0.35) + 0.5*200(t-0.35)^2
        let bounce_time = 0.35_f64;
        let impact = 100.0 + 300.0 * bounce_time + 0.5 * 200.0 * bounce_time.powi(2);
        let mut observations = Vec::new();
        for index in 0..13 {
            let t = index as f64 * 0.05;
            // Frames 0..=7 are pre-impact (frame 7 is exactly 0.35 s); frames
            // 8.. are post-impact. Using the index avoids float boundary drift.
            let (x, y) = if index <= 7 {
                (10.0 + 40.0 * t, 100.0 + 300.0 * t + 0.5 * 200.0 * t * t)
            } else {
                let s = t - bounce_time;
                (10.0 + 40.0 * t, impact - 240.0 * s + 0.5 * 200.0 * s * s)
            };
            observations.push(observation(
                &format!("frame-{index}"),
                t,
                vec![x, y],
                "image_px",
            ));
        }
        observations
    }

    fn parabola_only_track() -> Vec<Observation> {
        (0..12)
            .map(|index| {
                let t = index as f64 * 0.05;
                observation(
                    &format!("frame-{index}"),
                    t,
                    vec![10.0 + 40.0 * t, 20.0 + 200.0 * t + 0.5 * 200.0 * t * t],
                    "image_px",
                )
            })
            .collect()
    }

    #[test]
    fn sorts_by_time_and_uses_real_timestamps() {
        let input = vec![
            observation("later", 0.5, vec![4.0, 2.0], "image_px"),
            observation("earlier", 0.0, vec![0.0, 0.0], "image_px"),
        ];
        let result = estimate_velocity(&input).unwrap();
        assert_eq!(result[0].value.as_deref(), Some(&[8.0, 4.0][..]));
        assert_eq!(result[0].evidence_ids, vec!["earlier", "later"]);
        assert_eq!(result[0].unit, "image_px/s");
        assert_eq!(result[0].status, ResultStatus::Estimated);
    }

    #[test]
    fn rejects_duplicate_timestamps() {
        let input = vec![
            observation("a", 1.0, vec![0.0, 0.0], "image_px"),
            observation("b", 1.0, vec![1.0, 0.0], "image_px"),
        ];
        assert!(matches!(
            estimate_velocity(&input),
            Err(EstimateError::NonIncreasingTimestamps { .. })
        ));
    }

    #[test]
    fn rejects_mixed_frames_and_dimensions() {
        assert!(matches!(
            estimate_velocity(&[
                observation("a", 0.0, vec![0.0, 0.0], "image_px"),
                observation("b", 1.0, vec![1.0, 0.0], "world_m"),
            ]),
            Err(EstimateError::FrameMismatch { .. })
        ));
        assert!(matches!(
            estimate_velocity(&[
                observation("a", 0.0, vec![0.0, 0.0], "image_px"),
                observation("b", 1.0, vec![1.0], "image_px"),
            ]),
            Err(EstimateError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn rejects_non_finite_inputs() {
        assert!(matches!(
            estimate_velocity(&[
                observation("a", 0.0, vec![0.0], "image_px"),
                observation("b", f64::NAN, vec![1.0], "image_px"),
            ]),
            Err(EstimateError::InvalidTimestamp { .. })
        ));
    }

    #[test]
    fn planar_calibration_applies_known_scale_and_origin() {
        let calibration = PlanarScaleCalibration::from_reference_length(
            "scale-1",
            "image_px",
            "table_plane_m",
            [10.0, 20.0],
            100.0,
            2.0,
        )
        .unwrap();
        assert_eq!(
            calibration.transform_point([60.0, 70.0]).unwrap(),
            [1.0, 1.0]
        );
        assert_eq!(calibration.world_frame, "table_plane_m");
    }

    #[test]
    fn calibration_rejects_zero_or_invalid_scale() {
        assert_eq!(
            PlanarScaleCalibration::from_reference_length(
                "bad",
                "image_px",
                "world_m",
                [0.0, 0.0],
                0.0,
                1.0,
            ),
            Err(EstimateError::InvalidCalibration)
        );
    }

    #[test]
    fn linear_fit_recovers_known_velocity_with_irregular_sampling() {
        let result = fit_linear_trajectory(&[
            observation("c", 2.0, vec![8.0, -2.0], "image_px"),
            observation("a", 0.0, vec![2.0, 1.0], "image_px"),
            observation("b", 0.5, vec![3.5, 0.25], "image_px"),
        ])
        .unwrap();
        assert!((result.velocity.value.as_ref().unwrap()[0] - 3.0).abs() < 1e-12);
        assert!((result.velocity.value.as_ref().unwrap()[1] + 1.5).abs() < 1e-12);
        assert!(result.residual_rms < 1e-12);
        assert_eq!(result.sample_count, 3);
        assert_eq!(result.velocity.evidence_ids, vec!["a", "b", "c"]);
    }

    #[test]
    fn linear_fit_reports_quantified_velocity_uncertainty() {
        let track: Vec<Observation> =
            [(0.0, 0.0), (1.0, 1.05), (2.0, 1.95), (3.0, 3.1), (4.0, 4.0)]
                .iter()
                .enumerate()
                .map(|(index, (t, y))| {
                    observation(&format!("f{index}"), *t, vec![*y, 0.0], "image_px")
                })
                .collect();
        let fit = fit_linear_trajectory(&track).unwrap();
        let velocity = fit.velocity.value.as_ref().unwrap();
        let uncertainty = fit.velocity.uncertainty.as_ref().unwrap();
        assert!((velocity[0] - 1.0).abs() < 0.1);
        assert!(uncertainty[0] > 0.0 && uncertainty[0] < 0.2);
        assert!(fit.velocity.uncertainty_status.is_quantified());
        assert!(matches!(
            fit.velocity.uncertainty_status,
            UncertaintyStatus::Quantified { confidence_level, .. } if (confidence_level - 0.95).abs() < 1e-12
        ));
        let two_point = fit_linear_trajectory(&track[..2]).unwrap();
        assert!(two_point.velocity.uncertainty.is_none());
        assert!(!two_point.velocity.uncertainty_status.is_quantified());
    }

    #[test]
    fn calibrated_fit_returns_metric_velocity_and_cites_calibration() {
        let calibration = PlanarScaleCalibration::from_reference_length(
            "scale-ref",
            "image_px",
            "table_plane",
            [10.0, 20.0],
            100.0,
            2.0,
        )
        .unwrap();
        let result = fit_calibrated_planar_trajectory(
            &[
                observation("a", 0.0, vec![10.0, 20.0], "image_px"),
                observation("b", 1.0, vec![60.0, 20.0], "image_px"),
                observation("c", 2.0, vec![110.0, 20.0], "image_px"),
            ],
            &calibration,
        )
        .unwrap();
        assert!((result.velocity.value.as_ref().unwrap()[0] - 1.0).abs() < 1e-12);
        assert_eq!(result.velocity.value.as_ref().unwrap()[1], 0.0);
        assert_eq!(result.velocity.unit, "m/s");
        assert_eq!(result.velocity.status, ResultStatus::CalibratedEstimate);
        assert!(result.velocity.evidence_ids.contains(&"scale-ref".into()));
        // Three observations => quantified statistical interval, scaled by meters_per_pixel.
        assert!(result.velocity.uncertainty.is_some());
    }

    #[test]
    fn quadratic_fit_recovers_acceleration_without_second_differences() {
        let result = fit_quadratic_trajectory(&[
            observation(
                "c",
                0.003,
                vec![1.0 + 2.0 * 0.003 + 3.0 * 0.003_f64.powi(2)],
                "image_px",
            ),
            observation("a", 0.0, vec![1.0], "image_px"),
            observation(
                "b",
                0.001,
                vec![1.0 + 2.0 * 0.001 + 3.0 * 0.001_f64.powi(2)],
                "image_px",
            ),
            observation(
                "d",
                0.002,
                vec![1.0 + 2.0 * 0.002 + 3.0 * 0.002_f64.powi(2)],
                "image_px",
            ),
        ])
        .unwrap();
        assert!((result.acceleration.value.as_ref().unwrap()[0] - 6.0).abs() < 1e-8);
        assert!((result.velocity_at_reference.value.as_ref().unwrap()[0] - 2.009).abs() < 1e-8);
        assert!(result.residual_rms < 1e-12);
        assert_eq!(result.acceleration_resolved, Some(true));
        assert_eq!(
            result.motion_classification(),
            MotionClassification::ConstantAcceleration
        );
    }

    #[test]
    fn quadratic_fit_requires_three_unique_times() {
        assert_eq!(
            fit_quadratic_trajectory(&[
                observation("a", 0.0, vec![0.0], "image_px"),
                observation("b", 1.0, vec![1.0], "image_px"),
            ]),
            Err(EstimateError::InsufficientSamplesForModel)
        );
    }

    #[test]
    fn quadratic_fit_classifies_noisy_ballistic_motion_with_uncertainty() {
        let track: Vec<Observation> = (0..20)
            .map(|index| {
                let t = index as f64 * 0.05;
                let noise = if index % 2 == 0 { 0.4 } else { -0.4 };
                observation(
                    &format!("f{index}"),
                    t,
                    vec![
                        5.0 + noise * 0.3,
                        40.0 + 50.0 * t + 0.5 * 98.0 * t * t + noise,
                    ],
                    "image_px",
                )
            })
            .collect();
        let fit = fit_quadratic_trajectory(&track).unwrap();
        let acceleration = fit.acceleration.value.as_ref().unwrap();
        let widths = fit.acceleration.uncertainty.as_ref().unwrap();
        assert!(acceleration[1] > 80.0 && acceleration[1] < 120.0);
        assert!(widths[1] < acceleration[1]);
        assert_eq!(fit.acceleration_resolved, Some(true));
        assert_eq!(
            fit.motion_classification(),
            MotionClassification::BallisticParabola
        );
        // Exactly three samples: coefficients fit, but intervals are unavailable.
        let three = fit_quadratic_trajectory(&track[..3]).unwrap();
        assert!(three.acceleration.uncertainty.is_none());
        assert_eq!(three.acceleration_resolved, None);
        assert!(!three.acceleration.uncertainty_status.is_quantified());
    }

    #[test]
    fn calibrated_fit_rejects_wrong_frame_and_non_planar_observations() {
        let calibration = PlanarScaleCalibration::from_reference_length(
            "scale-ref",
            "image_px",
            "table_plane",
            [0.0, 0.0],
            10.0,
            1.0,
        )
        .unwrap();
        assert_eq!(
            fit_calibrated_planar_trajectory(
                &[observation("a", 0.0, vec![0.0, 0.0], "other_frame")],
                &calibration,
            ),
            Err(EstimateError::CalibrationFrameMismatch)
        );
        assert_eq!(
            fit_calibrated_planar_trajectory(
                &[
                    observation("a", 0.0, vec![0.0, 0.0, 1.0], "image_px"),
                    observation("b", 1.0, vec![1.0, 0.0, 1.0], "image_px"),
                ],
                &calibration,
            ),
            Err(EstimateError::ExpectedPlanarCoordinates)
        );
    }

    #[test]
    fn detects_synthetic_bounce_as_confirmed_with_velocity_reversal() {
        let detection = detect_bounce(&bounce_track(), &FitOptions::default()).unwrap();
        assert_eq!(detection.measurement.event_status, EventStatus::Confirmed);
        assert_eq!(detection.measurement.quantity, "bounce.velocity_change");
        let delta = detection.measurement.value.as_ref().unwrap();
        assert!(delta[1] < 0.0, "expected downward jump, got {delta:?}");
        assert!((delta[1] + 610.0).abs() < 20.0, "delta {delta:?}");
        // Window brackets t=0.35 with 0.05 s sampling: (0.35, 0.40].
        assert!(detection.event.start_time_s <= 0.35 + 1e-9);
        assert!(detection.event.end_time_s >= 0.35 - 1e-9);
        assert!((detection.event.end_time_s - detection.event.start_time_s - 0.05).abs() < 1e-9);
        assert!(detection.event.end_time_s > detection.event.start_time_s);
        assert!(detection.measurement.uncertainty.is_some());
        assert!(detection.measurement.uncertainty_status.is_quantified());
        assert!(detection.event.confidence.is_none());
        assert!(!detection.event.evidence_observation_ids.is_empty());
    }

    #[test]
    fn free_flight_parabola_is_not_reported_as_a_bounce() {
        let detection = detect_bounce(&parabola_only_track(), &FitOptions::default()).unwrap();
        assert_eq!(
            detection.measurement.event_status,
            EventStatus::Indeterminate
        );
        assert!(detection.measurement.value.is_none());
        assert_eq!(detection.measurement.status, ResultStatus::Indeterminate);
        assert!(detection.event.start_time_s < detection.event.end_time_s);
    }

    #[test]
    fn sparse_bounce_is_provisional_not_confirmed() {
        let track = bounce_track();
        let sparse: Vec<Observation> = vec![
            track[0].clone(),
            track[3].clone(),
            track[7].clone(),
            track[11].clone(),
        ];
        let detection = detect_bounce(&sparse, &FitOptions::default()).unwrap();
        assert!(matches!(
            detection.measurement.event_status,
            EventStatus::Provisional | EventStatus::Indeterminate
        ));
        assert_ne!(detection.measurement.event_status, EventStatus::Confirmed);
    }

    #[test]
    fn detect_bounce_requires_four_observations_and_valid_options() {
        assert_eq!(
            detect_bounce(&bounce_track()[..3], &FitOptions::default()),
            Err(EstimateError::InsufficientSamplesForModel)
        );
        let bad = FitOptions {
            confidence_level: 1.5,
            acceleration_significance: 0.05,
        };
        assert_eq!(
            detect_bounce(&bounce_track(), &bad),
            Err(EstimateError::InvalidConfidenceLevel)
        );
    }

    #[test]
    fn reflection_unfolds_bounce_into_one_ballistic_trajectory() {
        let track = bounce_track();
        let reflected = reflect_trajectory(&track, &FitOptions::default()).unwrap();
        assert_eq!(reflected.len(), track.len());
        assert_eq!(reflected[0].id, "frame-0");
        assert!(reflected.last().unwrap().id.starts_with("reflected-"));
        assert!(reflected
            .windows(2)
            .all(|pair| pair[1].timestamp_s > pair[0].timestamp_s));
        let fit = fit_quadratic_trajectory(&reflected).unwrap();
        assert!(
            fit.residual_rms < 1e-6,
            "reflected track should fit one parabola, rms {}",
            fit.residual_rms
        );
        let acceleration = fit.acceleration.value.as_ref().unwrap();
        assert!((acceleration[1] - 200.0).abs() < 1e-3);
    }

    #[test]
    fn reflection_reports_when_event_cannot_be_located() {
        assert_eq!(
            reflect_trajectory(&parabola_only_track(), &FitOptions::default()),
            Err(EstimateError::EventNotLocatable)
        );
    }

    #[test]
    fn linear_candidates_compare_models_and_report_velocity_jump() {
        let track: Vec<Observation> = (0..10)
            .map(|index| {
                let t = index as f64 * 0.1;
                let x = 10.0 + 50.0 * t;
                let y = if t <= 0.5 {
                    20.0 + 100.0 * t
                } else {
                    70.0 - 60.0 * (t - 0.5)
                };
                observation(&format!("frame-{index}"), t, vec![x, y], "image_px")
            })
            .collect();
        let result = reflect_linear_candidates(&track, &FitOptions::default()).unwrap();
        assert_eq!(result.boundary_index, 6);
        let jump = result.velocity_jump.value.as_ref().unwrap();
        assert!((jump[1] + 160.0).abs() < 1e-6, "jump {jump:?}");
        assert!(result.pre_model.residual_rms < 1e-9);
        assert!(result.post_model.residual_rms < 1e-9);
        assert!(result.unfolded_model.residual_rms < 1e-6);
        assert!(result.single_line_residual_rms > 1.0);
        assert!(result.velocity_jump.uncertainty.is_some());
    }
}
