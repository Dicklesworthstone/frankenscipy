//! Weighted Gaussian kernel density estimates and exact Gaussian integrals.
//!
//! The public types live in the parent module. Their original unweighted
//! evaluation paths are retained; these methods add weighted covariance,
//! bandwidth selection, log densities, and integrals of Gaussian kernels.

use std::f64::consts::PI;

use super::{
    GaussianKde, GaussianKdeNd, RuntimeMode, StatsError, active_stats_mode,
    gaussian_kde_sorted_copy, hardened_max_pairwise_len, hardened_max_sample_len, kde_whiten_lower,
    standard_normal_cdf,
};

/// Rule for the factor multiplying the sample standard deviation or Cholesky
/// factor in a Gaussian KDE.
///
/// For weighted samples, both automatic rules use the effective sample size
/// `1 / sum(normalized_weight.powi(2))`, as in `scipy.stats.gaussian_kde`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum KdeBandwidth {
    /// Scott's factor: `neff.powf(-1 / (dimensions + 4))`.
    #[default]
    Scott,
    /// Silverman's multivariate factor:
    /// `(neff * (dimensions + 2) / 4).powf(-1 / (dimensions + 4))`.
    Silverman,
    /// A finite, strictly positive factor multiplying the sample standard
    /// deviation. This is not an absolute kernel bandwidth.
    Factor(f64),
}

impl KdeBandwidth {
    fn factor(self, effective_n: f64, dimensions: usize) -> Result<f64, StatsError> {
        let d = dimensions as f64;
        let value = match self {
            Self::Scott => effective_n.powf(-1.0 / (d + 4.0)),
            Self::Silverman => (effective_n * (d + 2.0) / 4.0).powf(-1.0 / (d + 4.0)),
            Self::Factor(value) => value,
        };
        if value.is_finite() && value > 0.0 {
            Ok(value)
        } else {
            Err(StatsError::InvalidArgument(
                "KDE bandwidth factor must be finite and positive".to_string(),
            ))
        }
    }
}

fn sum_compensated(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut correction = 0.0_f64;
    for value in values {
        let next = sum + value;
        if !next.is_finite() {
            sum = next;
            correction = 0.0;
            continue;
        }
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

fn validate_size(n: usize, d: usize) -> Result<(), StatsError> {
    if n < 2 {
        return Err(StatsError::DataTooSmall {
            required: 2,
            got: n,
        });
    }
    if d == 0 {
        return Err(StatsError::InvalidArgument(
            "KDE data must have at least one dimension".to_string(),
        ));
    }
    let storage = n.checked_mul(d).ok_or(StatsError::ResourceExhausted {
        detail: "KDE sample dimensions overflow",
    })?;
    let covariance_storage = d.checked_mul(d).ok_or(StatsError::ResourceExhausted {
        detail: "KDE covariance dimensions overflow",
    })?;
    if active_stats_mode() == RuntimeMode::Hardened
        && (n > hardened_max_pairwise_len()
            || storage > hardened_max_sample_len()
            || covariance_storage > hardened_max_sample_len())
    {
        return Err(StatsError::ResourceExhausted {
            detail: "KDE sample or covariance exceeds the Hardened-mode limit",
        });
    }
    Ok(())
}

/// Divide by the largest weight before summation so finite input weights whose
/// ordinary sum overflows still define the intended probability distribution.
fn normalize_weights(n: usize, weights: Option<&[f64]>) -> Result<(Vec<f64>, f64), StatsError> {
    let Some(weights) = weights else {
        return Ok((vec![1.0 / n as f64; n], n as f64));
    };
    if weights.len() != n {
        return Err(StatsError::ShapeMismatch {
            expected: n,
            actual: weights.len(),
        });
    }
    if weights.iter().any(|weight| !weight.is_finite()) {
        return Err(StatsError::NonFiniteInput {
            argument: "weights",
        });
    }
    if weights.iter().any(|&weight| weight < 0.0) {
        return Err(StatsError::InvalidArgument(
            "KDE weights must be nonnegative".to_string(),
        ));
    }
    let maximum = weights.iter().copied().fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return Err(StatsError::InvalidArgument(
            "KDE weights must have positive total mass".to_string(),
        ));
    }
    let total = sum_compensated(weights.iter().map(|&weight| weight / maximum));
    let normalized: Vec<f64> = weights
        .iter()
        .map(|&weight| (weight / maximum) / total)
        .collect();
    let squares = sum_compensated(normalized.iter().map(|weight| weight * weight));
    if !(squares > 0.0 && squares < 1.0) {
        return Err(StatsError::InvalidArgument(
            "KDE needs more than one effectively weighted observation".to_string(),
        ));
    }
    Ok((normalized, 1.0 / squares))
}

fn weighted_mean(values: impl Iterator<Item = f64> + Clone, weights: &[f64]) -> f64 {
    let maximum = values
        .clone()
        .zip(weights)
        .filter(|(_, weight)| **weight > 0.0)
        .map(|(value, _)| value.abs())
        .fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return 0.0;
    }
    maximum
        * sum_compensated(
            values
                .zip(weights)
                .filter(|(_, weight)| **weight > 0.0)
                .map(|(value, &weight)| weight * (value / maximum)),
        )
}

fn log_kernel_sum(n: usize, weights: Option<&[f64]>, kernel: impl Fn(usize) -> f64) -> f64 {
    let log_uniform = -(n as f64).ln();
    let term = |i: usize| -> Option<f64> {
        let log_weight = match weights {
            Some(weights) if weights[i] == 0.0 => return None,
            Some(weights) => weights[i].ln(),
            None => log_uniform,
        };
        Some(log_weight + kernel(i))
    };
    let mut maximum = f64::NEG_INFINITY;
    for i in 0..n {
        if let Some(value) = term(i) {
            if value.is_nan() {
                return f64::NAN;
            }
            maximum = maximum.max(value);
        }
    }
    if !maximum.is_finite() {
        return maximum;
    }
    let total = sum_compensated((0..n).filter_map(|i| term(i).map(|v| (v - maximum).exp())));
    maximum + total.ln()
}

/// Keep representable standardized residuals when finite coordinates have
/// opposite signs and their subtraction overflows.
fn standardized_difference(left: f64, right: f64, scale: f64) -> f64 {
    let difference = left - right;
    if difference.is_infinite() && left.is_finite() && right.is_finite() && scale.is_finite() {
        left / scale - right / scale
    } else {
        difference / scale
    }
}

fn log_normalizer(chol: &[Vec<f64>]) -> f64 {
    -0.5 * chol.len() as f64 * (2.0 * PI).ln()
        - sum_compensated(chol.iter().enumerate().map(|(i, row)| row[i].ln()))
}

fn cholesky(covariance: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, StatsError> {
    let d = covariance.len();
    let mut chol = vec![vec![0.0_f64; d]; d];
    for i in 0..d {
        for j in 0..=i {
            let mut value = covariance[i][j];
            for k in 0..j {
                value -= chol[i][k] * chol[j][k];
            }
            if i == j {
                if !value.is_finite() || value <= 0.0 {
                    return Err(StatsError::Arithmetic {
                        detail: "KDE covariance must be finite and positive definite".to_string(),
                    });
                }
                chol[i][j] = value.sqrt();
            } else {
                chol[i][j] = value / chol[j][j];
                if !chol[i][j].is_finite() {
                    return Err(StatsError::Arithmetic {
                        detail: "KDE Cholesky factor is not finite".to_string(),
                    });
                }
            }
        }
    }
    Ok(chol)
}

fn scale_cholesky(mut chol: Vec<Vec<f64>>, scale: f64) -> Result<Vec<Vec<f64>>, StatsError> {
    for (i, row) in chol.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate().take(i + 1) {
            *value *= scale;
            if !value.is_finite() || (i == j && *value <= 0.0) {
                return Err(StatsError::Arithmetic {
                    detail: "KDE scaled Cholesky factor is not finite and positive".to_string(),
                });
            }
        }
    }
    Ok(chol)
}

/// Pivoted Cholesky on a scaled covariance accepts singular positive
/// semidefinite matrices, including the point-mass limit. A small relative
/// tolerance absorbs rounding at a zero pivot; an indefinite covariance is
/// rejected even if adding the KDE covariance would make its sum positive.
fn validate_gaussian_covariance(covariance: &[Vec<f64>]) -> Result<(), StatsError> {
    let d = covariance.len();
    let scale = covariance
        .iter()
        .flatten()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(());
    }
    for i in 0..d {
        for j in 0..=i {
            let a = covariance[i][j] / scale;
            let b = covariance[j][i] / scale;
            if (a - b).abs() > 64.0 * f64::EPSILON || (i == j && a < 0.0) {
                return Err(StatsError::InvalidArgument(
                    "Gaussian covariance must be symmetric with nonnegative diagonal".to_string(),
                ));
            }
        }
    }
    let mut work: Vec<Vec<f64>> = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| 0.5 * (covariance[i][j] / scale) + 0.5 * (covariance[j][i] / scale))
                .collect()
        })
        .collect();
    let tolerance = 64.0 * f64::EPSILON * d as f64;
    let invalid = || {
        StatsError::InvalidArgument("Gaussian covariance must be positive semidefinite".to_string())
    };
    for column in 0..d {
        let pivot = (column..d)
            .max_by(|&a, &b| work[a][a].total_cmp(&work[b][b]))
            .unwrap_or(column);
        let diagonal = work[pivot][pivot];
        if !diagonal.is_finite() || diagonal < -tolerance {
            return Err(invalid());
        }
        if diagonal <= tolerance {
            for row in work.iter().skip(column) {
                if row.iter().skip(column).any(|value| value.abs() > tolerance) {
                    return Err(invalid());
                }
            }
            return Ok(());
        }
        work.swap(column, pivot);
        for row in &mut work {
            row.swap(column, pivot);
        }
        for i in (column + 1)..d {
            for j in (column + 1)..=i {
                let value = work[i][j] - work[i][column] * work[j][column] / diagonal;
                work[i][j] = value;
                work[j][i] = value;
            }
        }
    }
    Ok(())
}

impl GaussianKde {
    /// Construct a validated KDE with optional nonnegative sample weights.
    ///
    /// The kernel variance is the unbiased weighted sample variance times the
    /// square of the bandwidth factor. Zero-weight observations do not
    /// contribute. All data must be finite, with positive weighted variance.
    ///
    /// Unlike [`Self::with_bandwidth`], [`KdeBandwidth::Factor`] is relative to
    /// the sample standard deviation. The existing constructors and unweighted
    /// evaluation paths retain their behavior.
    pub fn try_new(
        data: &[f64],
        weights: Option<&[f64]>,
        bandwidth: KdeBandwidth,
    ) -> Result<Self, StatsError> {
        validate_size(data.len(), 1)?;
        if data.iter().any(|value| !value.is_finite()) {
            return Err(StatsError::NonFiniteInput { argument: "data" });
        }
        let (normalized, effective_n) = normalize_weights(data.len(), weights)?;
        let mean = weighted_mean(data.iter().copied(), &normalized);
        let correction = 1.0 - 1.0 / effective_n;
        let variance = sum_compensated(
            data.iter()
                .zip(&normalized)
                .filter(|(_, weight)| **weight > 0.0)
                .map(|(&value, &weight)| {
                    let difference = value - mean;
                    weight * difference * difference
                }),
        ) / correction;
        let factor = bandwidth.factor(effective_n, 1)?;
        let width = variance.sqrt() * factor;
        if !width.is_finite() || width <= 0.0 {
            return Err(StatsError::Arithmetic {
                detail: "KDE needs finite, positive weighted variance and bandwidth".to_string(),
            });
        }
        Ok(Self {
            dataset: data.to_vec(),
            sorted_dataset: gaussian_kde_sorted_copy(data),
            bandwidth: width,
            weights: Some(normalized),
            effective_n,
        })
    }

    /// Fit a weighted KDE using Scott's bandwidth rule.
    pub fn with_weights(data: &[f64], weights: &[f64]) -> Result<Self, StatsError> {
        Self::try_new(data, Some(weights), KdeBandwidth::Scott)
    }

    /// Effective number of observations, `1 / sum(normalized_weights²)`.
    pub fn effective_sample_size(&self) -> f64 {
        self.effective_n
    }

    /// Evaluate the log density directly, preserving finite log likelihoods
    /// even when the ordinary density underflows to zero.
    pub fn logpdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        let logarithm = log_kernel_sum(self.dataset.len(), self.weights.as_deref(), |i| {
            let z = standardized_difference(x, self.dataset[i], self.bandwidth);
            -0.5 * z * z
        });
        logarithm - self.bandwidth.ln() - 0.5 * (2.0 * PI).ln()
    }

    /// Evaluate log densities at multiple points.
    pub fn logpdf_many(&self, points: &[f64]) -> Vec<f64> {
        points.iter().map(|&point| self.logpdf(point)).collect()
    }

    /// Integrate the density between two bounds. Infinite bounds are supported;
    /// reversing the bounds reverses the sign, as in SciPy.
    ///
    /// Positive-tail intervals use survival probabilities, avoiding subtraction
    /// of two CDF values that have both rounded to one.
    pub fn integrate_box_1d(&self, low: f64, high: f64) -> f64 {
        if low.is_nan() || high.is_nan() {
            return f64::NAN;
        }
        if low > high {
            return -self.integrate_box_1d(high, low);
        }
        if low == high {
            return 0.0;
        }
        let uniform = 1.0 / self.dataset.len() as f64;
        sum_compensated(self.dataset.iter().enumerate().filter_map(|(i, &value)| {
            let weight = self.weights.as_ref().map_or(uniform, |weights| weights[i]);
            if weight == 0.0 {
                return None;
            }
            let lo = standardized_difference(low, value, self.bandwidth);
            let hi = standardized_difference(high, value, self.bandwidth);
            let probability = if lo >= 0.0 {
                standard_normal_cdf(-lo) - standard_normal_cdf(-hi)
            } else {
                standard_normal_cdf(hi) - standard_normal_cdf(lo)
            };
            Some(weight * probability)
        }))
    }

    /// Integrate the product with a normal density of the supplied mean and
    /// variance. A zero variance is the point-mass limit and evaluates the KDE
    /// at `mean`.
    pub fn integrate_gaussian(&self, mean: f64, variance: f64) -> Result<f64, StatsError> {
        if !mean.is_finite() || !variance.is_finite() || variance < 0.0 {
            return Err(StatsError::InvalidArgument(
                "Gaussian mean must be finite and variance finite and nonnegative".to_string(),
            ));
        }
        let width = self.bandwidth.hypot(variance.sqrt());
        let logarithm = log_kernel_sum(self.dataset.len(), self.weights.as_deref(), |i| {
            let z = standardized_difference(self.dataset[i], mean, width);
            -0.5 * z * z
        });
        Ok((logarithm - width.ln() - 0.5 * (2.0 * PI).ln()).exp())
    }

    /// Integrate the product of two KDE densities exactly using Gaussian
    /// convolution. Cost is proportional to the product of the sample counts.
    pub fn integrate_kde(&self, other: &Self) -> f64 {
        let width = self.bandwidth.hypot(other.bandwidth);
        let logarithm = log_kernel_sum(self.dataset.len(), self.weights.as_deref(), |i| {
            log_kernel_sum(other.dataset.len(), other.weights.as_deref(), |j| {
                let z = standardized_difference(self.dataset[i], other.dataset[j], width);
                -0.5 * z * z
            })
        });
        (logarithm - width.ln() - 0.5 * (2.0 * PI).ln()).exp()
    }
}

impl GaussianKdeNd {
    /// Construct a validated multivariate KDE (rows are observations).
    ///
    /// The kernel covariance is the unbiased weighted sample covariance times
    /// the squared bandwidth factor. It must be positive definite; singular
    /// data are rejected instead of receiving an artificial diagonal jitter.
    /// Zero-weight observations do not contribute to covariance or evaluation.
    pub fn try_new(
        data: &[Vec<f64>],
        weights: Option<&[f64]>,
        bandwidth: KdeBandwidth,
    ) -> Result<Self, StatsError> {
        let n = data.len();
        let d = data.first().map_or(0, Vec::len);
        validate_size(n, d)?;
        for row in data {
            if row.len() != d {
                return Err(StatsError::ShapeMismatch {
                    expected: d,
                    actual: row.len(),
                });
            }
            if row.iter().any(|value| !value.is_finite()) {
                return Err(StatsError::NonFiniteInput { argument: "data" });
            }
        }
        let (normalized, effective_n) = normalize_weights(n, weights)?;
        if normalized.iter().filter(|&&weight| weight > 0.0).count() <= d {
            return Err(StatsError::InvalidArgument(
                "KDE needs more positive-weight observations than dimensions".to_string(),
            ));
        }
        let factor = bandwidth.factor(effective_n, d)?;
        let correction = 1.0 - 1.0 / effective_n;
        let mean: Vec<f64> = (0..d)
            .map(|dimension| weighted_mean(data.iter().map(|row| row[dimension]), &normalized))
            .collect();
        let mut covariance = vec![vec![0.0_f64; d]; d];
        for i in 0..d {
            for j in 0..=i {
                let value = sum_compensated(
                    data.iter()
                        .zip(&normalized)
                        .filter(|(_, weight)| **weight > 0.0)
                        .map(|(row, &weight)| weight * (row[i] - mean[i]) * (row[j] - mean[j])),
                ) / correction;
                covariance[i][j] = value;
                covariance[j][i] = value;
            }
        }
        // Scale the data Cholesky factor, as SciPy does. Forming factor² times
        // covariance first can underflow even when every scaled diagonal is
        // representable and log densities remain finite.
        let chol = scale_cholesky(cholesky(&covariance)?, factor)?;
        let mut whitened_soa = vec![0.0_f64; n * d];
        for (sample, row) in data.iter().enumerate() {
            if normalized[sample] == 0.0 {
                continue;
            }
            let whitened = kde_whiten_lower(&chol, row, d);
            if whitened.iter().any(|value| !value.is_finite()) {
                return Err(StatsError::Arithmetic {
                    detail: "KDE whitened coordinates are not finite".to_string(),
                });
            }
            for (dimension, value) in whitened.into_iter().enumerate() {
                whitened_soa[dimension * n + sample] = value;
            }
        }
        let norm = log_normalizer(&chol).exp() / n as f64;
        Ok(Self {
            whitened_soa,
            n,
            d,
            chol,
            norm,
            data_finite: true,
            weights: Some(normalized),
            effective_n,
            original_dataset: Some(data.to_vec()),
        })
    }

    /// Fit a weighted multivariate KDE using Scott's bandwidth rule.
    pub fn with_weights(data: &[Vec<f64>], weights: &[f64]) -> Result<Self, StatsError> {
        Self::try_new(data, Some(weights), KdeBandwidth::Scott)
    }

    /// Effective number of observations, `1 / sum(normalized_weights²)`.
    pub fn effective_sample_size(&self) -> f64 {
        self.effective_n
    }

    /// Evaluate a log density without first forming the ordinary density or
    /// covariance determinant. A dimension mismatch or NaN coordinate returns
    /// NaN; an infinite coordinate has log density negative infinity.
    pub fn logpdf(&self, point: &[f64]) -> f64 {
        if point.len() != self.d || point.iter().any(|value| value.is_nan()) {
            return f64::NAN;
        }
        if point.iter().any(|value| value.is_infinite()) {
            return f64::NEG_INFINITY;
        }
        let whitened = kde_whiten_lower(&self.chol, point, self.d);
        let logarithm = log_kernel_sum(self.n, self.weights.as_deref(), |sample| {
            sum_compensated(whitened.iter().enumerate().map(|(dimension, &value)| {
                let difference = value - self.whitened_soa[dimension * self.n + sample];
                -0.5 * difference * difference
            }))
        });
        logarithm + log_normalizer(&self.chol)
    }

    /// Evaluate log densities at multiple points (one point per row).
    pub fn logpdf_many(&self, points: &[Vec<f64>]) -> Vec<f64> {
        points.iter().map(|point| self.logpdf(point)).collect()
    }

    /// Integrate the product with a multivariate Gaussian over all space.
    ///
    /// The mean and covariance must match the KDE dimension, contain finite
    /// values, and the covariance must be symmetric and positive semidefinite.
    /// The covariance check allows relative rounding of 64 epsilon times the
    /// dimension at a zero pivot. A zero covariance is the point-mass limit.
    /// The summed covariance must have a finite, positive definite Cholesky factor.
    pub fn integrate_gaussian(
        &self,
        mean: &[f64],
        covariance: &[Vec<f64>],
    ) -> Result<f64, StatsError> {
        if mean.len() != self.d {
            return Err(StatsError::ShapeMismatch {
                expected: self.d,
                actual: mean.len(),
            });
        }
        if covariance.len() != self.d {
            return Err(StatsError::ShapeMismatch {
                expected: self.d,
                actual: covariance.len(),
            });
        }
        if mean.iter().any(|value| !value.is_finite()) {
            return Err(StatsError::NonFiniteInput { argument: "mean" });
        }
        for row in covariance {
            if row.len() != self.d {
                return Err(StatsError::ShapeMismatch {
                    expected: self.d,
                    actual: row.len(),
                });
            }
            if row.iter().any(|value| !value.is_finite()) {
                return Err(StatsError::NonFiniteInput {
                    argument: "covariance",
                });
            }
        }
        validate_gaussian_covariance(covariance)?;
        let scale = self.cholesky_scale().max(
            covariance
                .iter()
                .flatten()
                .map(|value| value.abs().sqrt())
                .fold(0.0_f64, f64::max),
        );
        let mut sum_covariance = self.scaled_kernel_covariance(scale);
        for i in 0..self.d {
            for j in 0..=i {
                let a = covariance[i][j];
                let b = covariance[j][i];
                let value =
                    sum_covariance[i][j] + 0.5 * (a / scale / scale) + 0.5 * (b / scale / scale);
                sum_covariance[i][j] = value;
                sum_covariance[j][i] = value;
            }
        }
        let chol = scale_cholesky(cholesky(&sum_covariance)?, scale)?;
        let logarithm = log_kernel_sum(self.n, self.weights.as_deref(), |sample| {
            let mut residual = self.original_point(sample);
            for (value, &center) in residual.iter_mut().zip(mean) {
                *value -= center;
            }
            let whitened = kde_whiten_lower(&chol, &residual, self.d);
            sum_compensated(whitened.iter().map(|value| -0.5 * value * value))
        });
        Ok((logarithm + log_normalizer(&chol)).exp())
    }

    /// Integrate the product of two multivariate KDE densities using their
    /// summed kernel covariance. Both KDEs must have the same dimension.
    pub fn integrate_kde(&self, other: &Self) -> Result<f64, StatsError> {
        if self.d != other.d {
            return Err(StatsError::ShapeMismatch {
                expected: self.d,
                actual: other.d,
            });
        }
        let scale = self.cholesky_scale().max(other.cholesky_scale());
        let mut covariance = self.scaled_kernel_covariance(scale);
        let other_covariance = other.scaled_kernel_covariance(scale);
        for (row, other_row) in covariance.iter_mut().zip(&other_covariance) {
            for (value, &other_value) in row.iter_mut().zip(other_row) {
                *value += other_value;
            }
        }
        let chol = scale_cholesky(cholesky(&covariance)?, scale)?;
        let left: Vec<Vec<f64>> = (0..self.n)
            .map(|sample| kde_whiten_lower(&chol, &self.original_point(sample), self.d))
            .collect();
        let right: Vec<Vec<f64>> = (0..other.n)
            .map(|sample| kde_whiten_lower(&chol, &other.original_point(sample), self.d))
            .collect();
        let logarithm = log_kernel_sum(self.n, self.weights.as_deref(), |i| {
            log_kernel_sum(other.n, other.weights.as_deref(), |j| {
                sum_compensated(left[i].iter().zip(&right[j]).map(|(a, b)| {
                    let difference = a - b;
                    -0.5 * difference * difference
                }))
            })
        });
        Ok((logarithm + log_normalizer(&chol)).exp())
    }

    fn cholesky_scale(&self) -> f64 {
        self.chol
            .iter()
            .flatten()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
    }

    // Sum covariance matrices in units of a shared Cholesky scale. This avoids
    // underflowing or overflowing L*Lᵀ when the final Cholesky factor and
    // resulting Gaussian integrals are representable.
    fn scaled_kernel_covariance(&self, scale: f64) -> Vec<Vec<f64>> {
        let mut covariance = vec![vec![0.0_f64; self.d]; self.d];
        for i in 0..self.d {
            for j in 0..=i {
                let value = sum_compensated(
                    (0..=j).map(|k| (self.chol[i][k] / scale) * (self.chol[j][k] / scale)),
                );
                covariance[i][j] = value;
                covariance[j][i] = value;
            }
        }
        covariance
    }

    fn original_point(&self, sample: usize) -> Vec<f64> {
        if let Some(dataset) = &self.original_dataset {
            return dataset[sample].clone();
        }
        self.chol
            .iter()
            .enumerate()
            .map(|(dimension, row)| {
                sum_compensated(
                    (0..=dimension).map(|j| row[j] * self.whitened_soa[j * self.n + sample]),
                )
            })
            .collect()
    }
}
