//! Small, dependency-free statistical routines used by the measurement kernel.
//!
//! The methods are textbook ordinary least squares with residual-based standard
//! errors and Student-t critical values. They quantify scatter around a fitted
//! model; they do not capture correlated detector error, calibration error, or
//! unmodelled dynamics.

use crate::EstimateError;

/// Natural logarithm of the gamma function (Lanczos approximation, g = 7).
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().ln() - ln_gamma(1.0 - x)
    } else {
        let x = x - 1.0;
        let t = x + G + 0.5;
        let mut a = C[0];
        for (index, coefficient) in C.iter().enumerate().skip(1) {
            a += coefficient / (x + index as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERATIONS: usize = 200;
    const EPSILON: f64 = 3.0e-14;
    const MINIMUM: f64 = 1.0e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < MINIMUM {
        d = MINIMUM;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITERATIONS {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < MINIMUM {
            d = MINIMUM;
        }
        c = 1.0 + aa / c;
        if c.abs() < MINIMUM {
            c = MINIMUM;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < MINIMUM {
            d = MINIMUM;
        }
        c = 1.0 + aa / c;
        if c.abs() < MINIMUM {
            c = MINIMUM;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPSILON {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)`.
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_front = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let front = ln_front.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * betacf(a, b, x) / a
    } else {
        1.0 - front * betacf(b, a, 1.0 - x) / b
    }
}

/// Cumulative distribution function of Student's t distribution.
pub fn student_t_cdf(t: f64, degrees_of_freedom: f64) -> f64 {
    if !t.is_finite() || degrees_of_freedom <= 0.0 || !degrees_of_freedom.is_finite() {
        return f64::NAN;
    }
    let x = degrees_of_freedom / (degrees_of_freedom + t * t);
    let tail = 0.5 * regularized_incomplete_beta(0.5 * degrees_of_freedom, 0.5, x);
    if t >= 0.0 {
        1.0 - tail
    } else {
        tail
    }
}

/// Upper critical value `c` with `P(T > c) = alpha` for Student's t with the
/// given degrees of freedom (i.e. the one-sided critical value; double it for a
/// symmetric two-sided interval).
pub fn student_t_critical(alpha: f64, degrees_of_freedom: f64) -> Option<f64> {
    if !(alpha > 0.0 && alpha < 1.0) || degrees_of_freedom <= 0.0 || !degrees_of_freedom.is_finite()
    {
        return None;
    }
    let target = 1.0 - alpha;
    let mut low = 0.0;
    let mut high = 1.0;
    while student_t_cdf(high, degrees_of_freedom) < target {
        high *= 2.0;
        if high > 1.0e12 {
            return None;
        }
    }
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if student_t_cdf(middle, degrees_of_freedom) < target {
            low = middle;
        } else {
            high = middle;
        }
        if (high - low) < 1.0e-12 * (1.0 + high) {
            break;
        }
    }
    Some(0.5 * (low + high))
}

/// Two-sided critical value for a `(1 - alpha)` confidence interval.
pub fn student_t_critical_two_sided(alpha: f64, degrees_of_freedom: f64) -> Option<f64> {
    student_t_critical(0.5 * alpha, degrees_of_freedom)
}

/// Ordinary least squares fit of `y = slope * x + intercept`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearFit {
    pub slope: f64,
    pub intercept: f64,
    pub residual_rms: f64,
    pub sample_count: usize,
    mean_x: f64,
    sum_squared_x: f64,
    residual_variance: Option<f64>,
}

impl LinearFit {
    /// Degrees of freedom used for residual variance (`n - 2`).
    pub fn degrees_of_freedom(&self) -> f64 {
        self.sample_count.saturating_sub(2) as f64
    }

    pub fn predict(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }

    /// Standard error of the fitted mean response at `x`, when `n >= 3`.
    pub fn predict_standard_error(&self, x: f64) -> Option<f64> {
        let variance = self.residual_variance?;
        let offset = x - self.mean_x;
        let leverage = 1.0 / self.sample_count as f64 + offset * offset / self.sum_squared_x;
        Some((variance * leverage).sqrt())
    }

    /// Standard error of the slope, when `n >= 3`.
    pub fn slope_standard_error(&self) -> Option<f64> {
        let variance = self.residual_variance?;
        Some((variance / self.sum_squared_x).sqrt())
    }
}

/// Fit a straight line by ordinary least squares.
pub fn ols_linear(x: &[f64], y: &[f64]) -> Result<LinearFit, EstimateError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(EstimateError::TooFewObservations);
    }
    if x.iter().chain(y.iter()).any(|value| !value.is_finite()) {
        return Err(EstimateError::NonFiniteCoordinate {
            observation_id: "<statistics input>".into(),
        });
    }
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let sum_squared_x = x.iter().map(|value| (value - mean_x).powi(2)).sum::<f64>();
    if sum_squared_x <= 0.0 || !sum_squared_x.is_finite() {
        return Err(EstimateError::SingularTrajectoryModel);
    }
    let covariance = x
        .iter()
        .zip(y)
        .map(|(x_value, y_value)| (x_value - mean_x) * (y_value - mean_y))
        .sum::<f64>();
    let slope = covariance / sum_squared_x;
    let intercept = mean_y - slope * mean_x;
    let sum_squared_error = x
        .iter()
        .zip(y)
        .map(|(x_value, y_value)| {
            let residual = y_value - (intercept + slope * x_value);
            residual * residual
        })
        .sum::<f64>();
    let residual_rms = (sum_squared_error / x.len() as f64).sqrt();
    let residual_variance = if x.len() > 2 {
        let variance = sum_squared_error / (x.len() - 2) as f64;
        Some(variance)
    } else {
        None
    };
    Ok(LinearFit {
        slope,
        intercept,
        residual_rms,
        sample_count: x.len(),
        mean_x,
        sum_squared_x,
        residual_variance,
    })
}

/// Invert a 3x3 matrix with partial pivoting.
fn invert_3x3(matrix: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], EstimateError> {
    let mut augmented = [[0.0_f64; 6]; 3];
    for row in 0..3 {
        for column in 0..3 {
            augmented[row][column] = matrix[row][column];
        }
        augmented[row][3 + row] = 1.0;
    }
    for pivot in 0..3 {
        let mut best = pivot;
        for row in pivot + 1..3 {
            if augmented[row][pivot].abs() > augmented[best][pivot].abs() {
                best = row;
            }
        }
        if augmented[best][pivot].abs() <= f64::EPSILON {
            return Err(EstimateError::SingularTrajectoryModel);
        }
        augmented.swap(pivot, best);
        let divisor = augmented[pivot][pivot];
        for value in &mut augmented[pivot] {
            *value /= divisor;
        }
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = augmented[row][pivot];
            for column in 0..6 {
                augmented[row][column] -= factor * augmented[pivot][column];
            }
        }
    }
    let mut inverse = [[0.0_f64; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            inverse[row][column] = augmented[row][3 + column];
        }
    }
    Ok(inverse)
}

/// Quadratic least squares fit in normalized time.
///
/// The model is `y(t) = c0 + c1 * z + c2 * z^2` with `z = (t - t_ref) / s`.
/// Time normalization improves conditioning for short or high-frame-rate clips.
#[derive(Debug, Clone, PartialEq)]
pub struct QuadraticFit {
    pub reference_time: f64,
    pub time_scale: f64,
    /// Coefficients in normalized time: `[c0, c1, c2]`.
    pub normalized_coefficients: [f64; 3],
    /// Covariance of the normalized coefficients, when `n >= 4`.
    pub normalized_covariance: Option<[[f64; 3]; 3]>,
    pub residual_rms: f64,
    pub sample_count: usize,
}

impl QuadraticFit {
    /// Degrees of freedom used for residual variance (`n - 3`).
    pub fn degrees_of_freedom(&self) -> f64 {
        self.sample_count.saturating_sub(3) as f64
    }

    fn normalized_z(&self, t: f64) -> f64 {
        (t - self.reference_time) / self.time_scale
    }

    /// Fitted position at time `t`.
    pub fn position_at(&self, t: f64) -> f64 {
        let z = self.normalized_z(t);
        let [c0, c1, c2] = self.normalized_coefficients;
        c0 + c1 * z + c2 * z * z
    }

    /// Fitted velocity at time `t`.
    pub fn velocity_at(&self, t: f64) -> f64 {
        let z = self.normalized_z(t);
        let [_, c1, c2] = self.normalized_coefficients;
        (c1 + 2.0 * c2 * z) / self.time_scale
    }

    /// Fitted acceleration at time `t` (constant in this model).
    pub fn acceleration(&self) -> f64 {
        2.0 * self.normalized_coefficients[2] / (self.time_scale * self.time_scale)
    }

    /// Standard error of the fitted position at `t`.
    pub fn position_standard_error(&self, t: f64) -> Option<f64> {
        let covariance = self.normalized_covariance?;
        let z = self.normalized_z(t);
        Some(quadratic_form(&covariance, &[1.0, z, z * z]).sqrt())
    }

    /// Standard error of the fitted velocity at `t`.
    pub fn velocity_standard_error(&self, t: f64) -> Option<f64> {
        let covariance = self.normalized_covariance?;
        let z = self.normalized_z(t);
        let scale = 1.0 / self.time_scale;
        Some(quadratic_form(&covariance, &[0.0, scale, 2.0 * z * scale]).sqrt())
    }

    /// Standard error of the fitted (constant) acceleration.
    pub fn acceleration_standard_error(&self) -> Option<f64> {
        let covariance = self.normalized_covariance?;
        let scale = 2.0 / (self.time_scale * self.time_scale);
        Some(quadratic_form(&covariance, &[0.0, 0.0, scale]).sqrt())
    }
}

fn quadratic_form(covariance: &[[f64; 3]; 3], vector: &[f64; 3]) -> f64 {
    let mut total = 0.0;
    for row in 0..3 {
        for column in 0..3 {
            total += vector[row] * covariance[row][column] * vector[column];
        }
    }
    total.max(0.0)
}

/// Fit a quadratic polynomial by ordinary least squares.
pub fn ols_quadratic(x: &[f64], y: &[f64]) -> Result<QuadraticFit, EstimateError> {
    if x.len() != y.len() || x.len() < 3 {
        return Err(EstimateError::InsufficientSamplesForModel);
    }
    if x.iter().chain(y.iter()).any(|value| !value.is_finite()) {
        return Err(EstimateError::NonFiniteCoordinate {
            observation_id: "<statistics input>".into(),
        });
    }
    let reference_time = x.iter().sum::<f64>() / x.len() as f64;
    let time_scale = x
        .iter()
        .map(|value| (value - reference_time).abs())
        .fold(0.0_f64, f64::max);
    if !time_scale.is_finite() || time_scale <= 0.0 {
        return Err(EstimateError::SingularTrajectoryModel);
    }
    let z_values = x
        .iter()
        .map(|value| (value - reference_time) / time_scale)
        .collect::<Vec<_>>();
    let rows = z_values
        .iter()
        .map(|z| [1.0, *z, z * z])
        .collect::<Vec<_>>();
    let mut normal = [[0.0_f64; 3]; 3];
    for row in &rows {
        for i in 0..3 {
            for j in 0..3 {
                normal[i][j] += row[i] * row[j];
            }
        }
    }
    let rhs = std::array::from_fn(|index| {
        rows.iter()
            .zip(y)
            .map(|(row, value)| row[index] * value)
            .sum::<f64>()
    });
    let coefficients = crate::solve_3x3(normal, rhs)?;
    let sum_squared_error = rows
        .iter()
        .zip(y)
        .map(|(row, value)| {
            let predicted = coefficients[0] + coefficients[1] * row[1] + coefficients[2] * row[2];
            (value - predicted).powi(2)
        })
        .sum::<f64>();
    let residual_rms = (sum_squared_error / y.len() as f64).sqrt();
    let normalized_covariance = if y.len() > 3 {
        let variance = sum_squared_error / (y.len() - 3) as f64;
        let inverse = invert_3x3(normal)?;
        let mut covariance = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                covariance[i][j] = variance * inverse[i][j];
            }
        }
        Some(covariance)
    } else {
        None
    };
    Ok(QuadraticFit {
        reference_time,
        time_scale,
        normalized_coefficients: coefficients,
        normalized_covariance,
        residual_rms,
        sample_count: y.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_critical_matches_textbook_values() {
        let df1 = student_t_critical_two_sided(0.05, 1.0).unwrap();
        assert!((df1 - 12.706_204_6).abs() < 1.0e-3, "df=1 got {df1}");
        let df2 = student_t_critical_two_sided(0.05, 2.0).unwrap();
        assert!((df2 - 4.302_652_7).abs() < 1.0e-3, "df=2 got {df2}");
        let df10 = student_t_critical_two_sided(0.05, 10.0).unwrap();
        assert!((df10 - 2.228_138_9).abs() < 1.0e-3, "df=10 got {df10}");
    }

    #[test]
    fn student_t_cdf_is_symmetric_and_known_at_zero() {
        assert!((student_t_cdf(0.0, 5.0) - 0.5).abs() < 1.0e-12);
        assert!((student_t_cdf(2.0, 4.0) + student_t_cdf(-2.0, 4.0) - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn linear_fit_recovers_slope_and_standard_error() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y = [1.0, 3.1, 4.9, 7.2, 8.8];
        let fit = ols_linear(&x, &y).unwrap();
        assert!((fit.slope - 1.97).abs() < 0.005, "slope {}", fit.slope);
        assert!(
            (fit.predict(0.0) - 1.06).abs() < 0.01,
            "intercept {}",
            fit.predict(0.0)
        );
        let slope_se = fit.slope_standard_error().unwrap();
        assert!(slope_se > 0.045 && slope_se < 0.065, "slope se {slope_se}");
        assert_eq!(fit.degrees_of_freedom(), 3.0);
        assert!(
            fit.predict_standard_error(2.0).unwrap() < fit.predict_standard_error(10.0).unwrap()
        );
    }

    #[test]
    fn linear_fit_needs_three_points_for_standard_errors() {
        let fit = ols_linear(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
        assert!(fit.slope_standard_error().is_none());
        assert!(ols_linear(&[0.0, 0.0], &[0.0, 1.0]).is_err());
    }

    #[test]
    fn quadratic_fit_matches_known_curve_and_reports_uncertainty() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y = x
            .iter()
            .map(|t| 1.0 + 2.0 * t - 4.9 * t * t)
            .collect::<Vec<_>>();
        let fit = ols_quadratic(&x, &y).unwrap();
        assert!((fit.position_at(2.0) - (1.0 + 4.0 - 19.6)).abs() < 1.0e-9);
        assert!((fit.velocity_at(2.0) - (2.0 - 19.6)).abs() < 1.0e-9);
        assert!((fit.acceleration() + 9.8).abs() < 1.0e-9);
        assert!(fit.acceleration_standard_error().unwrap() < 1.0e-9);
        assert!(ols_quadratic(&[0.0, 1.0], &[0.0, 1.0]).is_err());
    }
}
