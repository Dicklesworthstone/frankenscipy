//! Fallible maximum-likelihood fitting with explicit parameter constraints.
//!
//! [`fit_mle`] and [`fit_mle_censored`] minimize the negative log likelihood
//! using Nelder–Mead. The
//! model factory defines the parameterization, including any location and scale
//! parameters; [`MleParameter::Fixed`] holds a parameter exactly constant. This
//! also supports distributions whose concrete type has fixed location or scale.
//! No method-of-moments estimate is returned as a successful MLE.
//!
//! [`LocationScale`] supplies the affine distribution `loc + scale * Z` for any
//! continuous base distribution. [`fit_mle_location_scale`] and
//! [`fit_mle_location_scale_censored`] fit its shapes, location, and scale with
//! the same explicit bounds and fixed-parameter masks.
//!
//! [`fit_mle_discrete`] fits signed integer observations with finite parameter
//! bounds using differential evolution. Integer shape parameters are enforced
//! throughout the search, and equal bounds hold parameters exactly fixed.

pub use fsci_opt::DifferentialEvolutionOptions;
use fsci_opt::{
    MinimizeMethodOptions, MinimizeOptions, OptimizeMethod, differential_evolution, minimize,
};
use rand::Rng;

use crate::{
    CensoredData, ContinuousDistribution, DiscreteDistribution, FitError, RuntimeMode, StatsError,
    active_stats_mode, hardened_max_sample_len,
};

/// The continuous distribution of `X = loc + scale * Z` for a base `Z`.
///
/// Location must be finite and scale must be positive and finite. Parameters
/// are immutable so evaluation cannot invalidate these constraints. The base
/// distribution retains responsibility for validating its own parameters.
/// Log densities, log tails, and inverse survival probabilities delegate to the
/// corresponding base methods without first rounding ordinary probabilities.
///
/// Use [`fit_mle_location_scale`] or [`fit_mle_location_scale_censored`] to fit
/// shapes together with location and scale. A generic adapter cannot infer the
/// base family's shape parameterization, so its trait-level `try_fit` retains
/// the default [`FitError::NotImplemented`] behavior.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocationScale<D> {
    base: D,
    loc: f64,
    scale: f64,
    log_scale: f64,
}

impl<D> LocationScale<D> {
    /// Construct an affine distribution, rejecting a nonfinite location or a
    /// nonpositive/nonfinite scale without panicking.
    pub fn new(base: D, loc: f64, scale: f64) -> Result<Self, StatsError> {
        if !loc.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return Err(StatsError::InvalidArgument(
                "location must be finite and scale must be positive and finite".into(),
            ));
        }
        Ok(Self {
            base,
            loc,
            scale,
            log_scale: scale.ln(),
        })
    }

    /// The base distribution, before the affine transformation.
    #[must_use]
    pub fn base(&self) -> &D {
        &self.base
    }

    /// The additive location parameter.
    #[must_use]
    pub fn loc(&self) -> f64 {
        self.loc
    }

    /// The positive multiplicative scale parameter.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Recover the base distribution and affine parameters.
    #[must_use]
    pub fn into_parts(self) -> (D, f64, f64) {
        (self.base, self.loc, self.scale)
    }

    fn standardize(&self, x: f64) -> f64 {
        let difference = x - self.loc;
        if difference.is_infinite() && x.is_finite() {
            // Opposite-sign finite inputs can overflow subtraction even when
            // their standardized difference is representable. Dividing first
            // is safe here because the two terms cannot cancel.
            x / self.scale - self.loc / self.scale
        } else {
            difference / self.scale
        }
    }

    fn transform(&self, z: f64) -> f64 {
        // A fused operation also handles cancellation when scale*z alone
        // would overflow but adding location gives a finite quantile or mean.
        self.scale.mul_add(z, self.loc)
    }
}

impl<D: ContinuousDistribution> ContinuousDistribution for LocationScale<D> {
    fn pdf(&self, x: f64) -> f64 {
        let z = self.standardize(x);
        let base_density = self.base.pdf(z);
        let density = base_density / self.scale;
        if base_density.is_subnormal() || density == 0.0 || density.is_infinite() {
            // A small scale can rescue a base density that underflows, and a
            // large scale can rescue one that overflows. Subnormal base
            // densities also lose relative precision before the rescaling.
            (self.base.logpdf(z) - self.log_scale).exp()
        } else {
            density
        }
    }

    fn logpdf(&self, x: f64) -> f64 {
        self.base.logpdf(self.standardize(x)) - self.log_scale
    }

    fn cdf(&self, x: f64) -> f64 {
        self.base.cdf(self.standardize(x))
    }

    fn logcdf(&self, x: f64) -> f64 {
        self.base.logcdf(self.standardize(x))
    }

    fn sf(&self, x: f64) -> f64 {
        self.base.sf(self.standardize(x))
    }

    fn logsf(&self, x: f64) -> f64 {
        self.base.logsf(self.standardize(x))
    }

    fn ppf(&self, q: f64) -> f64 {
        self.transform(self.base.ppf(q))
    }

    fn isf(&self, q: f64) -> f64 {
        self.transform(self.base.isf(q))
    }

    fn cdf_sf_is_cheap(&self) -> bool {
        self.base.cdf_sf_is_cheap()
    }

    fn cdf_sf_par_min(&self) -> usize {
        self.base.cdf_sf_par_min()
    }

    fn ppf_isf_is_cheap(&self) -> bool {
        self.base.ppf_isf_is_cheap()
    }

    fn ppf_isf_par_min(&self) -> usize {
        self.base.ppf_isf_par_min()
    }

    fn mean(&self) -> f64 {
        self.transform(self.base.mean())
    }

    fn var(&self) -> f64 {
        // Multiplying the variance first avoids a spurious infinity or zero
        // from scale*scale when the final scaled variance is representable.
        self.scale * (self.scale * self.base.var())
    }

    fn std(&self) -> f64 {
        self.scale * self.base.std()
    }

    fn entropy(&self) -> f64 {
        self.base.entropy() + self.log_scale
    }

    fn try_entropy(&self) -> Result<f64, StatsError> {
        self.base.try_entropy().map(|value| value + self.log_scale)
    }

    fn median(&self) -> f64 {
        self.transform(self.base.median())
    }

    fn mode(&self) -> f64 {
        self.transform(self.base.mode())
    }

    fn skewness(&self) -> f64 {
        self.base.skewness()
    }

    fn try_skewness(&self) -> Result<f64, StatsError> {
        self.base.try_skewness()
    }

    fn kurtosis(&self) -> f64 {
        self.base.kurtosis()
    }

    fn try_kurtosis(&self) -> Result<f64, StatsError> {
        self.base.try_kurtosis()
    }

    fn interval(&self, alpha: f64) -> (f64, f64) {
        let (lower, upper) = self.base.interval(alpha);
        (self.transform(lower), self.transform(upper))
    }

    fn rvs(&self, n: usize, rng: &mut impl Rng) -> Vec<f64> {
        let mut values = self.base.rvs(n, rng);
        for value in &mut values {
            *value = self.transform(*value);
        }
        values
    }
}

/// Borrow both representations so censoring never mutates the caller's data or
/// allocates an observation vector on every likelihood evaluation.
#[derive(Clone, Copy)]
enum MleSample<'a> {
    Exact(&'a [f64]),
    Censored(&'a CensoredData),
}

impl MleSample<'_> {
    fn len(self) -> usize {
        match self {
            Self::Exact(data) => data.len(),
            Self::Censored(data) => data.len(),
        }
    }

    fn validate(self) -> Result<(), FitError> {
        match self {
            Self::Exact(data) => crate::validate_finite_fit_data(data, 1, "maximum likelihood"),
            Self::Censored(data) => {
                if data.is_empty() {
                    return Err(FitError::InsufficientData {
                        required: 1,
                        actual: 0,
                    });
                }
                for (name, values) in [
                    ("uncensored", &data.uncensored),
                    ("left-censored", &data.left),
                    ("right-censored", &data.right),
                ] {
                    if values.iter().any(|value| !value.is_finite()) {
                        return Err(FitError::UnsupportedData(format!(
                            "{name} MLE observations must be finite"
                        )));
                    }
                }
                for (index, &(lower, upper)) in data.interval.iter().enumerate() {
                    if lower.is_nan()
                        || upper.is_nan()
                        || lower > upper
                        || (!lower.is_finite() && !upper.is_finite())
                    {
                        return Err(FitError::UnsupportedData(format!(
                            "MLE interval {index} must have ordered bounds and at least one finite endpoint"
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    fn has_exact(self) -> bool {
        match self {
            Self::Exact(data) => !data.is_empty(),
            Self::Censored(data) => {
                !data.uncensored.is_empty()
                    || data.interval.iter().any(|&(lower, upper)| lower == upper)
            }
        }
    }

    fn log_terms<'a, D: ContinuousDistribution>(
        &'a self,
        distribution: &'a D,
    ) -> impl Iterator<Item = f64> + 'a {
        let (exact, left, right, interval): (&[f64], &[f64], &[f64], &[(f64, f64)]) = match self {
            Self::Exact(data) => (*data, &[], &[], &[]),
            Self::Censored(data) => (&data.uncensored, &data.left, &data.right, &data.interval),
        };
        exact
            .iter()
            .map(move |&x| distribution.logpdf(x))
            .chain(
                left.iter()
                    .map(move |&x| checked_log_probability(distribution.logcdf(x))),
            )
            .chain(
                right
                    .iter()
                    .map(move |&x| checked_log_probability(distribution.logsf(x))),
            )
            .chain(interval.iter().map(move |&(lower, upper)| {
                if lower == upper {
                    distribution.logpdf(lower)
                } else if lower == f64::NEG_INFINITY {
                    checked_log_probability(distribution.logcdf(upper))
                } else if upper == f64::INFINITY {
                    checked_log_probability(distribution.logsf(lower))
                } else {
                    interval_log_probability(distribution, lower, upper)
                }
            }))
    }
}

fn checked_log_probability(value: f64) -> f64 {
    if value > 0.0 { f64::NAN } else { value }
}

/// log(exp(larger) - exp(smaller)), without subtracting rounded probabilities.
fn log_probability_difference(larger: f64, smaller: f64) -> f64 {
    if larger.is_nan() || smaller.is_nan() || larger > 0.0 || smaller > larger {
        return f64::NAN;
    }
    if larger == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    larger + (-(smaller - larger).exp_m1()).ln()
}

fn interval_log_probability<D: ContinuousDistribution>(
    distribution: &D,
    lower: f64,
    upper: f64,
) -> f64 {
    // Use CDF differences in the left tail and SF differences in the right
    // tail. For a normal interval [40, 41], both CDFs round to one and both
    // SFs underflow to zero, but the log survival probabilities remain useful.
    let log_cdf_upper = checked_log_probability(distribution.logcdf(upper));
    let log_sf_lower = checked_log_probability(distribution.logsf(lower));
    if log_cdf_upper.is_nan() || log_sf_lower.is_nan() {
        return f64::NAN;
    }
    let (larger, smaller) = if log_cdf_upper < log_sf_lower {
        (log_cdf_upper, distribution.logcdf(lower))
    } else {
        (log_sf_lower, distribution.logsf(upper))
    };
    let difference = log_probability_difference(larger, smaller);
    if difference.is_nan() {
        // An invalid or decreasing tail must not be repaired by a density
        // integral: the supplied probability model is inconsistent.
        return difference;
    }
    // expm1 preserves a small difference between two *distinct* logarithms,
    // but cannot recover digits already lost in those logarithms. In the
    // centre of a normal distribution, for example, [0, 1e-20] has positive
    // mass although both log-CDFs and both log-SFs round to the same value.
    // Quadrature is only needed where this subtraction is ill-conditioned.
    let cancellation_scale = 1.0_f64.max(larger.abs()).max(smaller.abs());
    if (difference == f64::NEG_INFINITY || larger - smaller < 1.0e-4 * cancellation_scale)
        && let Some(integral) = density_interval_log_probability(distribution, lower, upper)
    {
        return integral;
    }
    difference
}

/// Integrate in unit-interval coordinates and scale by a log density so neither
/// a subnormal interval width nor an underflowing tail density erases its mass.
/// Keep the tail result when the density is singular or the bounded adaptive
/// quadrature cannot establish the requested relative accuracy.
fn density_interval_log_probability<D: ContinuousDistribution>(
    distribution: &D,
    lower: f64,
    upper: f64,
) -> Option<f64> {
    let width = upper - lower;
    if !width.is_finite() || width <= 0.0 {
        return None;
    }
    let midpoint = width.mul_add(0.5, lower);
    if midpoint <= lower || midpoint >= upper {
        // With no representable interior point, evaluating a support endpoint
        // can fabricate mass in an interval that lies entirely outside support.
        return None;
    }
    let log_scale = distribution.logpdf(midpoint);
    if !log_scale.is_finite() {
        return None;
    }
    let relative_tolerance = 1.0e-11;
    let (result, _) = fsci_integrate::quad_full_output(
        |t| (distribution.logpdf(width.mul_add(t, lower)) - log_scale).exp(),
        0.0,
        1.0,
        &[],
        fsci_integrate::QuadOptions {
            epsabs: 0.0,
            epsrel: relative_tolerance,
            limit: 32,
        },
    )
    .ok()?;
    if !result.converged
        || !result.integral.is_finite()
        || result.integral <= 0.0
        || !result.error.is_finite()
        || result.error > relative_tolerance * result.integral
    {
        return None;
    }
    let probability = width.ln() + log_scale + result.integral.ln();
    (probability.is_finite() && probability <= 0.0).then_some(probability)
}

/// Solve the two beta shape scores from logarithmic sufficient statistics.
/// Beta-prime fitting uses the same likelihood after a parameter-independent
/// change of variables, but must retain these logs before its transformed
/// observations round to zero or one.
pub(crate) fn beta_shapes_mle(
    log_x: f64,
    log_one_minus_x: f64,
    initial: (f64, f64),
    family: &str,
) -> Result<(f64, f64), FitError> {
    let (mut a, mut b) = initial;
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        // With very dispersed beta-prime data the moment transform can round
        // to a Bernoulli sample, giving a zero concentration. The geometric
        // means still retain a valid interior starting point. Evaluate their
        // Jensen gap without subtracting a rounded value close to one.
        let gap = if log_x > log_one_minus_x {
            -log_x.exp_m1() - log_one_minus_x.exp()
        } else {
            -log_one_minus_x.exp_m1() - log_x.exp()
        };
        if gap.is_finite() && gap > 0.0 {
            a = -log_one_minus_x.exp_m1() / (2.0 * gap);
            b = -log_x.exp_m1() / (2.0 * gap);
        }
    }
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE has no finite initial shapes for a degenerate sample"
        )));
    }
    let objective = |a: f64, b: f64| {
        crate::unwrap_special_scalar(fsci_special::betaln_scalar(a, b, active_stats_mode()))
            - (a - 1.0) * log_x
            - (b - 1.0) * log_one_minus_x
    };
    let mut value = objective(a, b);

    // The shape log-likelihood is strictly concave. Backtracking keeps the
    // Newton iterates positive and decreases the negative log-likelihood,
    // without imposing artificial upper or lower limits on either shape.
    for _ in 0..200 {
        let psi_a = crate::digamma(a);
        let psi_b = crate::digamma(b);
        let psi_sum = crate::digamma(a + b);
        let ga = psi_a - psi_sum - log_x;
        let gb = psi_b - psi_sum - log_one_minus_x;
        let tri_sum = fsci_special::trigamma(a + b);
        let haa = fsci_special::trigamma(a) - tri_sum;
        let hbb = fsci_special::trigamma(b) - tri_sum;
        let determinant = haa * hbb - tri_sum * tri_sum;
        if !determinant.is_finite() || determinant <= 0.0 {
            break;
        }
        let da = (hbb * ga + tri_sum * gb) / determinant;
        let db = (tri_sum * ga + haa * gb) / determinant;
        if !da.is_finite() || !db.is_finite() {
            break;
        }
        if (da / a).abs().max((db / b).abs()) <= 1e-8 {
            return Ok((a - da, b - db));
        }
        // At large concentration, subtracting digammas can no longer resolve
        // the score although the ill-conditioned Hessian amplifies roundoff
        // into a visible relative step. Preserve the last resolved estimate.
        let score_roundoff_a = 2.0 * f64::EPSILON * (psi_a.abs() + psi_sum.abs() + log_x.abs());
        let score_roundoff_b =
            2.0 * f64::EPSILON * (psi_b.abs() + psi_sum.abs() + log_one_minus_x.abs());
        if ga.abs() <= score_roundoff_a && gb.abs() <= score_roundoff_b {
            return Ok((a, b));
        }
        let mut fraction = 1.0;
        let mut accepted = false;
        for _ in 0..60 {
            let next_a = a - fraction * da;
            let next_b = b - fraction * db;
            if next_a > 0.0 && next_b > 0.0 && next_a.is_finite() && next_b.is_finite() {
                let next_value = objective(next_a, next_b);
                let roundoff = 8.0 * f64::EPSILON * (1.0 + value.abs());
                if next_value.is_finite() && next_value <= value + roundoff {
                    a = next_a;
                    b = next_b;
                    value = next_value;
                    accepted = true;
                    break;
                }
            }
            fraction *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Err(FitError::NonConvergent(format!(
        "{family} MLE score equations did not converge"
    )))
}

pub(crate) fn validate_positive_sample(data: &[f64], family: &str) -> Result<(), FitError> {
    crate::validate_finite_fit_data(data, 2, family)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(FitError::UnsupportedData(format!(
            "{family} MLE with fixed location zero requires positive observations"
        )));
    }
    if data.iter().all(|&x| x == data[0]) {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE requires a nonconstant sample"
        )));
    }
    Ok(())
}

fn validate_shape_sample(
    data: &[f64],
    minimum_sample: usize,
    family: &str,
) -> Result<(), FitError> {
    if active_stats_mode() == RuntimeMode::Hardened && data.len() > hardened_max_sample_len() {
        return Err(FitError::ResourceExhausted {
            detail: "Hardened mode fit sample length exceeds HARDENED_MAX_SAMPLE_LEN",
        });
    }
    crate::validate_finite_fit_data(data, minimum_sample, family)
}

/// The remainder in log Gamma(a) = (a-1/2)log(a)-a+log(2*pi)/2+R(a).
/// Form the remainder directly only for small shapes; cancellation in the
/// three large terms otherwise spoils likelihoods near a normal limit.
fn log_gamma_stirling_error(a: f64) -> f64 {
    if a < 16.0 {
        return crate::ln_gamma(a) - (a - 0.5) * a.ln() + a - 0.5 * std::f64::consts::TAU.ln();
    }
    let inverse = a.recip();
    let squared = inverse * inverse;
    inverse
        * (1.0 / 12.0
            + squared
                * (-1.0 / 360.0
                    + squared
                        * (1.0 / 1260.0
                            + squared
                                * (-1.0 / 1680.0
                                    + squared * (1.0 / 1188.0 - squared * 691.0 / 360360.0)))))
}

/// The positive noncentral-t density integral, in log coordinates centered
/// on its unique peak. With p=df+1 and c=nc*x/sqrt(df+x*x), substitute
/// y=s*sqrt(df+x*x), then y=y_peak*exp(w). The log integrand relative to
/// its peak is exactly
///
///     -p*(expm1(w)-w) - (y_peak*expm1(w))^2/2.
///
/// Both terms are nonpositive; this avoids cancellation in the peak and
/// resolves the origin even for df<1 or enormous observations. The old
/// fixed Simpson grid imposed s>=1e-12 and truncated those likelihoods.
pub(crate) fn noncentral_t_log_density(df: f64, nc: f64, x: f64) -> f64 {
    if df.is_nan() || df <= 0.0 || !nc.is_finite() || x.is_nan() {
        return f64::NAN;
    }
    if df == f64::INFINITY {
        // The public family includes this exact Gaussian limit. Numerical
        // MLE still requires a finite df and rejects boundary suprema.
        return crate::Normal {
            loc: nc,
            scale: 1.0,
        }
        .logpdf(x);
    }
    if x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let central = crate::StudentT { df }.logpdf(x);
    if nc == 0.0 || x == 0.0 {
        return central - 0.5 * nc * nc;
    }
    let p = df + 1.0;
    let root_p = p.sqrt();
    let root_df = df.sqrt();
    let denominator = root_df.hypot(x);
    let c = nc * (x / denominator);
    let discriminant = c.hypot(2.0 * root_p);
    let peak = if c >= 0.0 {
        0.5 * c + 0.5 * discriminant
    } else {
        p / (0.5 * discriminant - 0.5 * c)
    };
    let width = root_p.hypot(peak).recip();
    if !peak.is_finite() || peak <= 0.0 || width <= 0.0 {
        return f64::NAN;
    }
    let log_integrand = |z: f64| {
        let w = z * width;
        let delta = w.exp_m1();
        let first = if w.abs() < 0.125 {
            // (expm1(w)-w)/w^2. Multiplying sqrt(p)*w first also
            // retains the normal limit when w*w would underflow.
            let mut term = 0.5;
            let mut remainder = term;
            for order in 3..=18 {
                term *= w / f64::from(order);
                remainder += term;
            }
            (root_p * w).powi(2) * remainder
        } else {
            p * (delta - w)
        };
        -first - 0.5 * (peak * delta).powi(2)
    };
    let slope = |z: f64| {
        let w = z * width;
        let delta = w.exp_m1();
        -(root_p * width) * (root_p * delta) - (peak * width) * (peak * delta) * w.exp()
    };
    // On the left L'(w)=(1-q)*(p+peak^2*q), q=exp(w), is a
    // concave quadratic in q. Its minimum on [0,q_lower] occurs at
    // an endpoint, so min(p,L'(w_lower)) is a rigorous slope bound.
    // On the right L is concave and its tangent bounds the tail.
    // Compare log bounds to avoid underflow before division by a
    // small slope when nc is large.
    let log_tail_bound = |z: f64| {
        let slope_bound = if z < 0.0 {
            ((root_p * width) * root_p).min(slope(z))
        } else {
            -slope(z)
        };
        if slope_bound > 0.0 {
            log_integrand(z) - slope_bound.ln()
        } else {
            f64::INFINITY
        }
    };
    let tail_tolerance = 1.0e-16_f64.ln();
    let mut lower = -4.0;
    let mut upper = 4.0;
    while log_tail_bound(lower) > tail_tolerance && lower > -128.0 {
        lower *= 2.0;
    }
    while log_tail_bound(upper) > tail_tolerance && upper < 128.0 {
        upper *= 2.0;
    }
    if log_tail_bound(lower) > tail_tolerance || log_tail_bound(upper) > tail_tolerance {
        return f64::NAN;
    }
    let integral = fsci_integrate::quad_full_output(
        |z| log_integrand(z).exp(),
        lower,
        upper,
        &[0.0],
        fsci_integrate::QuadOptions {
            epsabs: 2.0e-13,
            epsrel: 2.0e-13,
            limit: 64,
        },
    );
    let Ok((integral, _)) = integral else {
        return f64::NAN;
    };
    if !integral.converged
        || !integral.integral.is_finite()
        || integral.integral <= 0.0
        || !integral.error.is_finite()
        || integral.error > 2.0e-13 * integral.integral.max(1.0)
    {
        return f64::NAN;
    }
    let s_peak = peak / denominator;
    if df >= 32.0 && (0.5..=2.0).contains(&s_peak) {
        // Near s=1, combining a central-t log density with its noncentral
        // correction would subtract enormous nearly equal terms when
        // x and nc are large. Normalize the original positive integral
        // directly around s=1 instead. Recover u=s_peak-1 from the
        // deflated quadratic without rounding s_peak to exactly one.
        let inverse_denominator = denominator.recip();
        let offset = (x / denominator) * ((x - nc) / denominator)
            - inverse_denominator * inverse_denominator;
        let u = -2.0 * offset / (2.0 - c / denominator + discriminant / denominator);
        let log_s = u.ln_1p();
        let squared_offset = u * (2.0 + u);
        let residual = x.mul_add(u, x - nc);
        return (std::f64::consts::SQRT_2 * root_df * width).ln()
            - std::f64::consts::TAU.ln()
            - log_gamma_stirling_error(0.5 * df)
            + integral.integral.ln()
            + log_s
            + 0.5 * df * fsci_special::log1pmx_scalar(squared_offset)
            - 0.5 * residual * residual;
    }
    let log_peak_ratio = (c / (2.0 * root_p)).asinh();
    let normal_component = nc * (root_df / denominator);
    // c*peak - nc^2 = c*p/peak - (nc*sqrt(df)/sqrt(df+x^2))^2.
    // The second form does not subtract two nearly equal large squares.
    let peak_difference =
        p * log_peak_ratio + 0.5 * c * (p / peak) - 0.5 * normal_component * normal_component;
    let central_integral = 0.5 * std::f64::consts::TAU.ln() + log_gamma_stirling_error(0.5 * p);
    central
        + peak_difference
        + (std::f64::consts::SQRT_2 * root_p * width).ln()
        + integral.integral.ln()
        - central_integral
}

/// Standardized noncentral-t MLE. Starts cover heavy tails and ordinary
/// shapes, but they never bound the admissible positive degrees of freedom.
pub(crate) fn noncentral_t_mle(data: &[f64]) -> Result<crate::NoncentralT, FitError> {
    validate_shape_sample(data, 2, "NoncentralT")?;
    if data.iter().all(|&x| x == data[0]) {
        return Err(FitError::NonConvergent(
            "NoncentralT MLE requires a nonconstant sample".into(),
        ));
    }
    let location_start = crate::median(data);
    let mut best: Option<MleResult<crate::NoncentralT>> = None;
    for initial_df in [0.5, 2.0, 10.0] {
        let fitted = fit_mle(
            data,
            &[
                MleParameter::Positive(initial_df),
                MleParameter::Free(location_start),
            ],
            |parameters| {
                Some(crate::NoncentralT {
                    df: parameters[0],
                    nc: parameters[1],
                })
            },
            MleOptions::default(),
        );
        if let Ok(fitted) = fitted
            && best.as_ref().is_none_or(|current| {
                fitted.negative_log_likelihood < current.negative_log_likelihood
            })
        {
            best = Some(fitted);
        }
    }
    let fitted = best.ok_or_else(|| {
        FitError::NonConvergent("NoncentralT likelihood did not converge to a finite fit".into())
    })?;
    // At df=infinity the family becomes N(nc, 1); its optimum nc is
    // the sample mean. A rounded Gaussian plateau is not a finite MLE.
    let mean = compensated_mean(data.iter().copied(), data.len());
    let normal_nll = -compensated_mean(
        data.iter().map(|&x| {
            crate::Normal {
                loc: mean,
                scale: 1.0,
            }
            .logpdf(x)
        }),
        data.len(),
    );
    let fitted_nll = fitted.negative_log_likelihood / data.len() as f64;
    let margin = 64.0 * f64::EPSILON * (1.0 + normal_nll.abs());
    if normal_nll.is_finite() && fitted_nll >= normal_nll - margin {
        return Err(FitError::NonConvergent(
            "NoncentralT likelihood has no identifiable finite maximum above its Gaussian limit"
                .into(),
        ));
    }
    Ok(fitted.distribution)
}

/// Pearson III in standardized coordinates. The large-alpha branch keeps
/// its normal limit without subtracting O(alpha*log(alpha)) terms.
pub(crate) fn pearson3_log_density(skew: f64, x: f64) -> f64 {
    if !skew.is_finite() || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    if skew.abs() < 1.6e-5 {
        return -0.5 * x * x - 0.5 * std::f64::consts::TAU.ln();
    }
    let beta = 2.0 / skew;
    let alpha = beta * beta;
    let transformed = beta * (x + beta);
    if transformed < 0.0 {
        return f64::NEG_INFINITY;
    }
    if transformed == 0.0 {
        return if alpha < 1.0 {
            f64::INFINITY
        } else if alpha == 1.0 {
            beta.abs().ln()
        } else {
            f64::NEG_INFINITY
        };
    }
    if alpha >= 16.0 {
        let relative = x / beta;
        // Close to the finite endpoint, x+beta retains the representable
        // support distance while 1+x/beta may round to zero or to a
        // different distance. In the interior log1pmx avoids cancellation.
        let (log_ratio, log_remainder) = if relative < -0.5 {
            let log_ratio = ((x + beta) / beta).ln();
            (log_ratio, log_ratio - relative)
        } else {
            (relative.ln_1p(), fsci_special::log1pmx_scalar(relative))
        };
        -0.5 * std::f64::consts::TAU.ln() - log_gamma_stirling_error(alpha) + alpha * log_remainder
            - log_ratio
    } else {
        beta.abs().ln() + (alpha - 1.0) * transformed.ln() - transformed - crate::ln_gamma(alpha)
    }
}

/// The PowerLognorm likelihood score in log-scale coordinates. In the
/// positive normal tail, combine the quadratic terms before rounding:
/// z^2 + (c-1) z hazard(z) = c z^2 + (c-1) z(hazard(z)-z).
fn powerlognorm_scale_score(logs: &[f64], c: f64, s: f64) -> (f64, f64) {
    let contribution = |&log_x: &f64| {
        let z = log_x / s;
        let (quadratic, correction) = if z >= 20.0 {
            let inverse_squared = z.recip().powi(2);
            // Asymptotic inverse Mills ratio, with error below 3e-11 at
            // z=20 and decreasing rapidly. Direct subtraction loses this
            // O(1) remainder once z is large enough that z+1/z rounds to z.
            let remainder = 1.0
                + inverse_squared
                    * (-2.0
                        + inverse_squared
                            * (10.0
                                + inverse_squared
                                    * (-74.0
                                        + inverse_squared * (706.0 - 8162.0 * inverse_squared))));
            ((c * z) * z, (c - 1.0) * remainder)
        } else {
            let correction = if c == 1.0 || z == 0.0 {
                0.0
            } else {
                // Multiplication by a large c can rescue an underflowing
                // normal density in the negative tail.
                let log_magnitude = (c - 1.0).abs().ln() + z.abs().ln()
                    - 0.5 * z * z
                    - 0.5 * std::f64::consts::TAU.ln()
                    - fsci_special::log_ndtr_scalar(-z);
                (c - 1.0).signum() * z.signum() * log_magnitude.exp()
            };
            (z * z, correction)
        };
        (quadratic + correction, quadratic.abs() + correction.abs())
    };
    (
        -1.0 + compensated_mean(logs.iter().map(|x| contribution(x).0), logs.len()),
        1.0 + compensated_mean(logs.iter().map(|x| contribution(x).1), logs.len()),
    )
}

/// Fit both PowerLognorm shapes with location zero and scale one. For a
/// fixed s, the transformed PowerNorm sample has the exact MLE
/// c = -1 / mean(log(Phi(-log(x)/s))); only log(s) needs numerical search.
pub(crate) fn powerlognorm_mle(data: &[f64]) -> Result<crate::PowerLognorm, FitError> {
    validate_shape_sample(data, 4, "PowerLognorm")?;
    validate_positive_sample(data, "PowerLognorm")?;
    let logs: Vec<_> = data.iter().map(|x| x.ln()).collect();
    let largest_log = logs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let scaled_square_mean =
        compensated_mean(logs.iter().map(|&x| (x / largest_log).powi(2)), logs.len());
    let initial = largest_log * scaled_square_mean.sqrt();
    let profile = |s: f64| {
        let standardized: Vec<_> = logs.iter().map(|&x| x / s).collect();
        let normal = crate::PowerNorm::try_fit(&standardized).ok()?;
        let nll = -compensated_mean(
            logs.iter().map(|&x| normal.logpdf(x / s) - x - s.ln()),
            logs.len(),
        );
        Some((normal.c, nll))
    };
    let (c, s) =
        crate::fit_positive_shape_profile(initial, "PowerLognorm", data.len(), profile, |c, s| {
            powerlognorm_scale_score(&logs, c, s)
        })?;

    if logs.iter().all(|&x| x > 0.0) {
        // For c,s -> 0 with c/s^2 fixed, log(X) has a Rayleigh limit.
        // That excluded boundary can beat a finite local maximum. Compare
        // its optimized likelihood rather than declaring a tiny positive
        // shape to be an MLE, or rejecting every all-X>1 sample outright.
        let boundary_nll = 1.0 + 2.0 * largest_log.ln() + scaled_square_mean.ln()
            - std::f64::consts::LN_2
            - compensated_mean(logs.iter().map(|x| x.ln()), logs.len())
            + compensated_mean(logs.iter().copied(), logs.len());
        let fitted_nll = profile(s).map_or(f64::INFINITY, |(_, nll)| nll);
        let roundoff = 128.0 * f64::EPSILON * boundary_nll.abs().max(fitted_nll.abs()).max(1.0);
        if !fitted_nll.is_finite() || fitted_nll >= boundary_nll - roundoff {
            return Err(FitError::NonConvergent(
                "PowerLognorm likelihood reaches only the excluded zero-shape limit".into(),
            ));
        }
    }
    Ok(crate::PowerLognorm { c, s })
}

/// Fixed-location, unit-scale GEV fitting in the extreme-value shape
/// convention xi=-c_scipy. The whole sample determines the feasible support,
/// rather than only the quartiles that initialized the former grid fit.
pub(crate) fn genextreme_mle(data: &[f64]) -> Result<crate::GenExtreme, FitError> {
    validate_shape_sample(data, 3, "GenExtreme")?;
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if minimum == 0.0 && maximum == 0.0 {
        return Err(FitError::NonConvergent(
            "GenExtreme shape is unidentifiable from all-zero observations".into(),
        ));
    }
    if maximum > 0.0 && maximum < 1.0 {
        // At xi=-1/max(x)<-1 the endpoint density diverges. A simplex
        // can approach that singularity and shrink without finding a
        // finite MLE; do not report an arbitrary nearby finite shape.
        return Err(FitError::NonConvergent(
            "GenExtreme likelihood is unbounded at a singular sample endpoint".into(),
        ));
    }
    let lower = if maximum > 0.0 {
        -maximum.recip()
    } else {
        f64::NEG_INFINITY
    };
    let upper = if minimum < 0.0 {
        -minimum.recip()
    } else {
        f64::INFINITY
    };

    // Normalize each half of the shape interval separately. This keeps
    // an absolute optimizer tolerance meaningful when, for example, one
    // extreme observation restricts positive shapes to a tiny interval.
    // Infinite sides remain unbounded: there is no artificial shape cap.
    let negative_scale = if lower.is_finite() {
        lower.abs().min(1.0)
    } else {
        1.0
    };
    let positive_scale = if upper.is_finite() {
        upper.min(1.0)
    } else {
        1.0
    };
    let lower_coordinate = lower / negative_scale;
    let upper_coordinate = upper / positive_scale;
    let mut starts = vec![-8.0_f64, -2.0, -0.5, 0.0, 0.5, 2.0, 8.0];
    for start in &mut starts {
        if *start <= lower_coordinate {
            *start = 0.75 * lower_coordinate;
        } else if *start >= upper_coordinate {
            *start = 0.75 * upper_coordinate;
        }
    }
    starts.sort_unstable_by(f64::total_cmp);
    starts.dedup();

    let mut best: Option<(f64, crate::GenExtreme)> = None;
    for initial in starts {
        let fitted = fit_mle(
            data,
            &[MleParameter::Bounded {
                initial,
                lower: lower_coordinate,
                upper: upper_coordinate,
            }],
            |parameters| {
                let coordinate = parameters[0];
                Some(crate::GenExtreme {
                    c: coordinate
                        * if coordinate < 0.0 {
                            negative_scale
                        } else {
                            positive_scale
                        },
                })
            },
            MleOptions {
                parameter_tolerance: 1.0e-10,
                likelihood_tolerance: 1.0e-12,
                ..MleOptions::default()
            },
        );
        if let Ok(fitted) = fitted
            && best
                .as_ref()
                .is_none_or(|(nll, _)| fitted.negative_log_likelihood < *nll)
        {
            best = Some((fitted.negative_log_likelihood, fitted.distribution));
        }
    }
    if maximum == 1.0 {
        // xi=-1 is the reversed exponential with positive density at its
        // upper endpoint. Unlike xi<-1, this boundary is attained.
        let boundary = crate::GenExtreme { c: -1.0 };
        let nll = -compensated_mean(data.iter().map(|&x| boundary.logpdf(x)), data.len())
            * data.len() as f64;
        if nll.is_finite() && best.as_ref().is_none_or(|(current, _)| nll <= *current) {
            best = Some((nll, boundary));
        }
    }
    best.map(|(_, distribution)| distribution).ok_or_else(|| {
        FitError::NonConvergent(
            "GenExtreme shape likelihood did not converge to finite densities for every observation"
                .into(),
        )
    })
}

/// Maximize the fixed-location, unit-scale Pearson III likelihood over both
/// skew signs and the normal limit. The extrema of the sample define the
/// admissible support interval; a singular endpoint supremum is reported.
pub(crate) fn pearson3_mle(data: &[f64]) -> Result<crate::Pearson3, FitError> {
    validate_shape_sample(data, 3, "Pearson3")?;
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if minimum == maximum {
        return Err(FitError::NonConvergent(
            "Pearson3 MLE requires a nonconstant sample".into(),
        ));
    }
    if (minimum > -1.0 && minimum < 0.0) || (maximum > 0.0 && maximum < 1.0) {
        return Err(FitError::NonConvergent(
            "Pearson3 likelihood is unbounded at a singular sample endpoint".into(),
        ));
    }
    let lower = if maximum > 0.0 {
        -2.0 / maximum
    } else {
        f64::NEG_INFINITY
    };
    let upper = if minimum < 0.0 {
        -2.0 / minimum
    } else {
        f64::INFINITY
    };
    let normal_nll = -compensated_mean(
        data.iter().map(|&x| pearson3_log_density(0.0, x)),
        data.len(),
    ) * data.len() as f64;
    let mut best = (
        if normal_nll.is_finite() {
            normal_nll
        } else {
            f64::INFINITY
        },
        crate::Pearson3 { skew: 0.0 },
    );
    let mut solved = false;
    let negative_start = if lower.is_finite() {
        0.75 * lower
    } else {
        -2.0
    };
    let positive_start = if upper.is_finite() { 0.75 * upper } else { 2.0 };
    for initial in [negative_start, 0.0, positive_start] {
        let fitted = fit_mle(
            data,
            &[MleParameter::Bounded {
                initial,
                lower,
                upper,
            }],
            |parameters| {
                Some(crate::Pearson3 {
                    skew: parameters[0],
                })
            },
            MleOptions::default(),
        );
        if let Ok(fitted) = fitted {
            solved = true;
            if fitted.negative_log_likelihood < best.0 {
                best = (fitted.negative_log_likelihood, fitted.distribution);
            }
        }
    }
    // Exactly exponential boundary shapes have finite density at their
    // support endpoint. They are genuine candidates, not singular fits.
    for skew in [lower, upper] {
        if skew.abs() == 2.0 {
            let nll = -compensated_mean(
                data.iter().map(|&x| pearson3_log_density(skew, x)),
                data.len(),
            ) * data.len() as f64;
            if nll.is_finite() && nll <= best.0 {
                best = (nll, crate::Pearson3 { skew });
                solved = true;
            }
        }
    }
    if solved && best.0.is_finite() {
        Ok(best.1)
    } else {
        Err(FitError::NonConvergent(
            "Pearson3 likelihood has no finite representable fit".into(),
        ))
    }
}

/// Kappa4 density in logarithmic coordinates. Both zero-shape limits are
/// continuous: computing `(1/k - 1)*ln(1-k*x)` or the power before its log
/// destroys the likelihood near zero shapes and in the long tails.
pub(crate) fn kappa4_log_density(h: f64, k: f64, x: f64) -> f64 {
    if !h.is_finite() || !k.is_finite() || x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let product = -k * x;
    if product < -1.0 {
        return f64::NEG_INFINITY;
    }
    if product == -1.0 {
        // At a finite endpoint use the one-sided density limit. A zero
        // exponent contributes one, including the uniform h=k=1 case.
        if k > 0.0 {
            return if k < 1.0 {
                f64::NEG_INFINITY
            } else if k == 1.0 {
                0.0
            } else {
                f64::INFINITY
            };
        }
        if h >= 0.0 {
            return f64::NEG_INFINITY;
        }
        return if h * k < 1.0 {
            f64::NEG_INFINITY
        } else if h * k == 1.0 {
            (1.0 / h - 1.0) * (-h).ln()
        } else {
            f64::INFINITY
        };
    }
    let log_base = if product.is_infinite() {
        k.abs().ln() + x.abs().ln()
    } else {
        product.ln_1p()
    };
    let log_power = if k == 0.0 || product == 0.0 {
        -x
    } else if product.abs() < 1.0e-5 {
        // This order retains the k=0 limit even for a subnormal k*x.
        -x * (log_base / product)
    } else {
        log_base / k
    };
    if log_power == f64::INFINITY {
        // exp(log_power) dominates when h>=0. For large negative h the
        // final logarithm can still be finite: combine k*h before division
        // so an overflowing log_power is never divided after the fact.
        return if h < -1.0 {
            log_base / (k * h) - log_base + (h.recip() - 1.0) * (-h).ln()
        } else {
            f64::NEG_INFINITY
        };
    }
    if h == 0.0 {
        return log_power - log_base - log_power.exp();
    }

    let log_abs_h = h.abs().ln();
    let log_product = log_abs_h + log_power;
    if h > 0.0 && log_product >= 0.0 {
        return if log_product > 0.0 || h < 1.0 {
            f64::NEG_INFINITY
        } else if h == 1.0 {
            log_power - log_base
        } else {
            f64::INFINITY
        };
    }
    if h > 0.0 {
        let q = log_product.exp();
        let log_inner = if log_product > -std::f64::consts::LN_2 {
            (-log_product.exp_m1()).ln()
        } else {
            (-q).ln_1p()
        };
        let log_cdf = if q < 0.01 {
            -log_power.exp() * if q == 0.0 { 1.0 } else { -log_inner / q }
        } else {
            log_inner / h
        };
        log_power - log_base + (1.0 - h) * log_cdf
    } else {
        let log_inner = if log_product > 0.0 {
            log_product + (-log_product).exp().ln_1p()
        } else {
            log_product.exp().ln_1p()
        };
        let q = log_product.exp();
        let log_cdf = if q < 0.01 {
            -log_power.exp() * if q == 0.0 { 1.0 } else { log_inner / q }
        } else {
            log_inner / h
        };
        // The two terms are individually O(|x|) in the left logistic
        // tail. Cancel their common logarithm symbolically, before adding.
        let power_minus_inner = if log_product > 0.0 {
            -log_abs_h - (-log_product).exp().ln_1p()
        } else {
            log_power - log_inner
        };
        power_minus_inner - log_base + log_cdf
    }
}

/// A finite local maximum of the Kappa4 shape likelihood (loc=0, scale=1).
/// The data extrema determine the admissible k interval; h's support
/// restriction remains coupled to k. Multiple feasible starts cover both
/// shape signs. As with SciPy's local fitter, this is not a global maximum
/// certificate: the unrestricted family admits singular endpoint suprema.
pub(crate) fn kappa4_mle(data: &[f64]) -> Result<crate::Kappa4, FitError> {
    validate_shape_sample(data, 3, "Kappa4")?;
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if minimum == maximum {
        return Err(FitError::NonConvergent(
            "Kappa4 shape fitting requires a nonconstant sample".into(),
        ));
    }
    let lower = if minimum < 0.0 {
        minimum.recip()
    } else {
        f64::NEG_INFINITY
    };
    let upper = if maximum > 0.0 {
        maximum.recip()
    } else {
        f64::INFINITY
    };
    let mean_nll = |h: f64, k: f64| {
        -compensated_mean(
            data.iter().map(|&x| kappa4_log_density(h, k, x)),
            data.len(),
        )
    };
    let mut best: Option<MleResult<crate::Kappa4>> = None;
    for k_start in [
        if lower.is_finite() {
            (-0.5_f64).max(0.5 * lower)
        } else {
            -0.5
        },
        0.0,
        if upper.is_finite() {
            0.5_f64.min(0.5 * upper)
        } else {
            0.5
        },
    ] {
        let max_h = if k_start == 0.0 {
            minimum.exp()
        } else {
            (-(-k_start * minimum).ln_1p() / k_start).exp()
        };
        for h_start in [-1.0, 0.0, 0.5 * max_h.min(1.0)] {
            let fitted = fit_mle(
                data,
                &[
                    MleParameter::Free(h_start),
                    MleParameter::Bounded {
                        initial: k_start,
                        lower,
                        upper,
                    },
                ],
                |p| Some(crate::Kappa4 { h: p[0], k: p[1] }),
                MleOptions::default(),
            );
            let Ok(fitted) = fitted else {
                continue;
            };
            let h = fitted.distribution.h;
            let k = fitted.distribution.k;
            let nll = fitted.negative_log_likelihood / data.len() as f64;
            // Simplex collapse at a moving singular support endpoint can
            // satisfy Nelder-Mead's size tolerances without a finite local
            // maximum. Require a resolved two-sided score in both shapes.
            let mut stationary = true;
            for coordinate in 0..2 {
                let value = if coordinate == 0 { h } else { k };
                let mut step = f64::EPSILON.cbrt() * value.abs().max(1.0);
                let mut resolved = false;
                for _ in 0..24 {
                    if value - step == value || value + step == value {
                        break;
                    }
                    let (below, above) = if coordinate == 0 {
                        (mean_nll(h - step, k), mean_nll(h + step, k))
                    } else {
                        (mean_nll(h, k - step), mean_nll(h, k + step))
                    };
                    if below.is_finite() && above.is_finite() {
                        let score = (above - below) / (2.0 * step);
                        resolved = score.abs() <= 1.0e-4 * (1.0 + nll.abs())
                            && below >= nll - 1.0e-8 * (1.0 + nll.abs())
                            && above >= nll - 1.0e-8 * (1.0 + nll.abs());
                        break;
                    }
                    step *= 0.5;
                }
                stationary &= resolved;
            }
            if stationary
                && best.as_ref().is_none_or(|current| {
                    fitted.negative_log_likelihood < current.negative_log_likelihood
                })
            {
                best = Some(fitted);
            }
        }
    }
    best.map(|fit| fit.distribution).ok_or_else(|| {
        FitError::NonConvergent(
            "Kappa4 likelihood did not reach a finite stationary maximum; a singular support endpoint may be preferred"
                .into(),
        )
    })
}

#[derive(Clone, Copy)]
struct StudentTObservation {
    square: f64,
    log_square: f64,
}

impl StudentTObservation {
    fn ratio(self, df: f64) -> (f64, f64, f64) {
        let ratio = self.square / df;
        if ratio.is_finite() {
            (ratio, ratio.ln_1p(), ratio / (1.0 + ratio))
        } else {
            let log_ratio = self.log_square - df.ln();
            let inverse = (-log_ratio).exp();
            (ratio, log_ratio + inverse.ln_1p(), 1.0 / (1.0 + inverse))
        }
    }
}

/// (log1p(q)-q/(1+q))/q² and (q-log1p(q))/q² for 0 <= q <= 1/8.
/// Direct subtraction erases the large-df likelihood score and can turn a
/// Gaussian-boundary supremum into a spurious finite stationary point.
fn student_t_log_remainders(q: f64) -> (f64, f64) {
    let mut score = 0.5;
    let mut likelihood = 0.5;
    let mut power = -q;
    for order in 3..=24 {
        let term = power / f64::from(order);
        score += f64::from(order - 1) * term;
        likelihood += term;
        power *= -q;
    }
    (score, likelihood)
}

/// Positive rescaling of the mean log-likelihood derivative: 2*df*l' below
/// df=1, and 2*df²*l' above it. Neither scaling can introduce a root.
fn student_t_shape_score(sample: &[StudentTObservation], df: f64) -> f64 {
    let normalization = if df < 1.0 {
        1.0 + df * (crate::digamma(0.5 * (df + 1.0)) - crate::digamma(1.0 + 0.5 * df))
    } else if df >= 64.0 {
        let squared = (1.0 / df).powi(2);
        0.5 + squared * (-0.25 + squared * (0.5 + squared * (-17.0 / 8.0 + 15.5 * squared)))
    } else {
        df * (df * (crate::digamma(0.5 * (df + 1.0)) - crate::digamma(0.5 * df)) - 1.0)
    };
    normalization
        + compensated_mean(
            sample.iter().map(|&observation| {
                let (q, logarithm, fraction) = observation.ratio(df);
                if df < 1.0 {
                    fraction - df * (logarithm - fraction)
                } else if q <= 0.125 {
                    let (remainder, _) = student_t_log_remainders(q);
                    observation.square * (1.0 / (1.0 + q) - observation.square * remainder)
                } else {
                    df * (fraction - df * (logarithm - fraction))
                }
            }),
            sample.len(),
        )
}

/// Certify the sign of the score for EVERY larger df, so neither a finite
/// maximum nor the Gaussian limit is replaced by an arbitrary search cap.
fn student_t_score_tail_resolved(sample: &[StudentTObservation], df: f64) -> bool {
    if df < 1.0 {
        return false;
    }
    // A(df) = ψ((df+1)/2)-ψ(df/2)-1/df
    //       = integral exp(-df*t)*tanh(t/2) dt.
    // Thus 1/2-1/(4*df²) <= df²*A(df) <= 1/2. Also, with r=q/(1+q),
    // r²/2 <= log1p(q)-r <= q²/2. Write u=df*r; u increases toward x²
    // as df grows, and u-u²/2 attains its maximum at u=1.
    let lower_terms = sample.iter().map(|&observation| {
        let (_, _, fraction) = observation.ratio(df);
        let u = df * fraction;
        u - 0.5 * observation.square * observation.square
    });
    let lower = 0.5 - 0.25 * (1.0 / df).powi(2) + compensated_mean(lower_terms, sample.len());
    let upper_terms = sample.iter().map(|&observation| {
        let (_, _, fraction) = observation.ratio(df);
        let u = df * fraction;
        if observation.square <= 1.0 {
            observation.square * (1.0 - 0.5 * observation.square)
        } else if u >= 1.0 {
            u * (1.0 - 0.5 * u)
        } else {
            0.5
        }
    });
    let upper = 0.5 + compensated_mean(upper_terms, sample.len());
    // Terms capable of cancelling either bound are at most order one;
    // reserve roundoff headroom before certifying a sign.
    let margin = 64.0 * f64::EPSILON;
    lower > margin || upper < -margin
}

/// Standardized Student's t MLE. A geometric profile brackets likelihood
/// maxima, bisection solves their score equations, and the normal limit is
/// compared explicitly. Location and scale are fixed by the concrete type.
pub(crate) fn student_t_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 1, "StudentT")?;
    let sample: Vec<_> = data
        .iter()
        .map(|&x| StudentTObservation {
            square: x * x,
            log_square: 2.0 * x.abs().ln(),
        })
        .collect();
    let finite_normal_likelihood = sample.iter().all(|value| value.square.is_finite());
    let advantage = |df: f64| {
        if finite_normal_likelihood {
            let adjustment = crate::student_t_log_normalization_adjustment(df);
            compensated_mean(
                sample.iter().zip(data).map(|(&observation, &x)| {
                    let (q, logarithm, _) = observation.ratio(df);
                    if q <= 0.125 {
                        let (_, remainder) = student_t_log_remainders(q);
                        adjustment + 0.5 * (observation.square * q * remainder - logarithm)
                    } else {
                        adjustment + 0.5 * observation.square - crate::student_t_log_kernel(df, x)
                    }
                }),
                sample.len(),
            )
        } else {
            // A finite t likelihood always beats the -infinite normal
            // likelihood, but candidate t maxima must still be compared.
            let distribution = crate::StudentT { df };
            compensated_mean(data.iter().map(|&x| distribution.logpdf(x)), data.len())
        }
    };

    let largest_log_square = sample
        .iter()
        .map(|value| value.log_square)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut df = 1.0_f64;
    loop {
        let log_ratio = largest_log_square - df.ln();
        let largest_logarithm = log_ratio.max(0.0) + (-log_ratio.abs()).exp().ln_1p();
        // For df <= 1, 2*df*l' >= 1-df*(2*ln(2)+max log1p(x²/df)).
        // The subtracted expression increases with df, so this also excludes
        // a hidden maximum below our first profile point.
        if df * (2.0 * std::f64::consts::LN_2 + largest_logarithm) < 0.5 {
            break;
        }
        df *= 0.5;
    }
    let mut score = student_t_shape_score(&sample, df);
    let mut best: Option<(f64, f64)> = None;
    let mut tail_resolved = false;
    for _ in 0..4096 {
        let next = (df * std::f64::consts::SQRT_2).min(f64::MAX);
        if next == df {
            break;
        }
        let next_score = student_t_shape_score(&sample, next);
        if score.is_nan() || next_score.is_nan() {
            return Err(FitError::NonConvergent(
                "StudentT likelihood score is not numerically defined".into(),
            ));
        }
        if score > 0.0 && next_score <= 0.0 {
            let (mut lower, mut upper) = (df, next);
            for _ in 0..80 {
                let middle = lower + 0.5 * (upper - lower);
                let middle_score = student_t_shape_score(&sample, middle);
                if middle_score.is_nan() {
                    return Err(FitError::NonConvergent(
                        "StudentT likelihood score is not numerically defined".into(),
                    ));
                }
                if middle_score > 0.0 {
                    lower = middle;
                } else {
                    upper = middle;
                }
                if upper / lower - 1.0 <= 1.0e-10 {
                    break;
                }
            }
            let root = lower + 0.5 * (upper - lower);
            let value = advantage(root);
            let distribution = crate::StudentT { df: root };
            if value.is_finite()
                && (!finite_normal_likelihood || value > 0.0)
                && data.iter().all(|&x| distribution.logpdf(x).is_finite())
                && best.as_ref().is_none_or(|&(_, previous)| value > previous)
            {
                best = Some((root, value));
            }
        }
        df = next;
        score = next_score;
        if student_t_score_tail_resolved(&sample, df) {
            tail_resolved = true;
            break;
        }
    }
    if !tail_resolved {
        return Err(FitError::NonConvergent(
            "StudentT likelihood could not be distinguished from its Gaussian boundary".into(),
        ));
    }
    best.map(|(df, _)| df).ok_or_else(|| {
        FitError::NonConvergent(
            "StudentT likelihood has no resolved finite maximum above its Gaussian limit".into(),
        )
    })
}

/// Fit the Tukey-Lambda shape with location zero and scale one. Quantiles only
/// initialize the likelihood search: neither existence of a variance nor a
/// moment-matching solution is required. Multiple starts cover both heavy tails
/// and concentrated positive-shape families.
pub(crate) fn tukey_lambda_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "TukeyLambda")?;
    let mut magnitudes: Vec<_> = data.iter().map(|x| x.abs()).collect();
    magnitudes.sort_unstable_by(f64::total_cmp);
    let largest = magnitudes[magnitudes.len() - 1];
    if largest == 0.0 {
        return Err(FitError::NonConvergent(
            "TukeyLambda likelihood is unbounded for an all-zero sample".into(),
        ));
    }
    let upper = largest.recip();

    // Q(3/4; lambda) decreases strictly with lambda. Its inverse supplies
    // a scale-appropriate starting shape even when empirical moments overflow.
    let typical = magnitudes[magnitudes.len() / 2];
    let target = if typical > 0.0 { typical } else { largest }.ln();
    let log_quartile =
        |lam: f64| crate::TukeyLambda { lam }.log_positive_quantile(-2.0 * std::f64::consts::LN_2);
    let mut lower_start = -1.0;
    let mut upper_start = 1.0;
    while log_quartile(lower_start) < target {
        lower_start *= 2.0;
    }
    while log_quartile(upper_start) > target {
        upper_start *= 2.0;
    }
    for _ in 0..80 {
        let middle = lower_start + 0.5 * (upper_start - lower_start);
        if log_quartile(middle) > target {
            lower_start = middle;
        } else {
            upper_start = middle;
        }
    }
    let initial = lower_start + 0.5 * (upper_start - lower_start);
    let mut starts = vec![
        initial,
        initial - 2.0,
        initial + 2.0,
        -2.0,
        -0.5,
        0.0,
        0.5,
        1.5,
        3.0,
    ];
    if upper < 64.0 {
        starts.extend([0.8 * upper, 0.99 * upper]);
    }
    for start in &mut starts {
        if *start >= upper {
            *start = 0.8 * upper;
        }
    }
    starts.sort_unstable_by(f64::total_cmp);
    starts.dedup();

    let mut best: Option<(f64, f64)> = None;
    for initial in starts {
        let result = fit_mle(
            data,
            &[MleParameter::Bounded {
                initial,
                lower: f64::NEG_INFINITY,
                upper,
            }],
            |parameters| Some(crate::TukeyLambda { lam: parameters[0] }),
            MleOptions::default(),
        );
        if let Ok(result) = result {
            let mean_nll = result.negative_log_likelihood / data.len() as f64;
            if best.is_none_or(|(_, previous)| mean_nll < previous) {
                best = Some((result.distribution.lam, mean_nll));
            }
        }
    }
    let (shape, mean_nll) = best.ok_or_else(|| {
        FitError::NonConvergent(
            "TukeyLambda shape likelihood did not converge to finite densities".into(),
        )
    })?;

    // A bounded-support optimum can be an unattained supremum: the endpoint
    // density is zero, even when its interior limit is positive. Optimizer
    // convergence just inside that boundary is not an attained finite MLE.
    // For upper < 1 the endpoint density tends to zero, so there is no finite
    // boundary likelihood to compare. At upper = 1 the logistic-power limit
    // is the uniform density 1/2; for upper > 1 the endpoint limit is one.
    if upper.is_finite() && upper >= 1.0 {
        let boundary = crate::TukeyLambda { lam: upper };
        let boundary_nll = -compensated_mean(
            data.iter().map(|&x| {
                if x.abs() == largest {
                    if upper == 1.0 {
                        -std::f64::consts::LN_2
                    } else {
                        0.0
                    }
                } else if x.abs() > 0.5 * largest {
                    // 1-lambda*abs(x) = (largest-abs(x))/largest at this
                    // boundary. Form the gap directly: 1/(1/largest) can
                    // round down onto a distinct, adjacent observation.
                    let gap = ((largest - x.abs()) / largest).ln();
                    let log_q = boundary.invert_log_tail(gap, true);
                    -boundary.log_quantile_derivative(log_q)
                } else {
                    boundary.logpdf(x)
                }
            }),
            data.len(),
        );
        let tolerance = 256.0 * f64::EPSILON * (1.0 + mean_nll.abs() + boundary_nll.abs());
        let near_boundary = upper - shape <= 1.0e-7 * upper.max(1.0);
        if boundary_nll.is_finite()
            && (boundary_nll < mean_nll - tolerance
                || (near_boundary && boundary_nll <= mean_nll + tolerance))
        {
            return Err(FitError::NonConvergent(
                "TukeyLambda likelihood has no resolved attained maximum above its support-boundary limit".into(),
            ));
        }
    }
    Ok(shape)
}

/// Fit Cauchy location and scale. Quartiles provide only the initial guess;
/// unlike the former estimator, the returned parameters maximize the actual
/// likelihood. Work in interquartile-range units so an optimizer's absolute
/// coordinate tolerance does not depend on the sample's physical units.
pub(crate) fn cauchy_mle(data: &[f64]) -> Result<crate::Cauchy, FitError> {
    validate_shape_sample(data, 2, "Cauchy")?;
    let mut sorted = data.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let mut maximum_count = 1;
    let mut count = 1;
    let mut unique = 1;
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            count += 1;
            maximum_count = maximum_count.max(count);
        } else {
            count = 1;
            unique += 1;
        }
    }
    if maximum_count > data.len() - maximum_count {
        // At a point repeated k times the likelihood grows as scale^(n-2k).
        // A majority repeated value therefore gives an unbounded likelihood,
        // not a valid MLE with an arbitrarily tiny positive scale.
        return Err(FitError::NonConvergent(
            "Cauchy likelihood is unbounded at a majority repeated observation".into(),
        ));
    }
    let origin = crate::quantile_sorted(&sorted, 0.5);
    let q25 = crate::quantile_sorted(&sorted, 0.25);
    let q75 = crate::quantile_sorted(&sorted, 0.75);
    let difference = q75 - q25;
    let spread = if difference.is_finite() {
        0.5 * difference
    } else {
        0.5 * q75 - 0.5 * q25
    };
    if !spread.is_finite() || spread <= 0.0 {
        return Err(FitError::NonConvergent(
            "Cauchy sample has no positive finite fitting scale".into(),
        ));
    }
    if maximum_count == data.len() - maximum_count {
        if unique == 2 {
            // Equal mass at two distinct points has a continuum of maxima.
            // The midpoint and half-distance select a deterministic member,
            // including the ordinary two-observation case.
            let lower = sorted[0];
            let upper = sorted[sorted.len() - 1];
            let difference = upper - lower;
            let scale = if difference.is_finite() {
                0.5 * difference
            } else {
                0.5 * upper - 0.5 * lower
            };
            if scale.is_finite() && scale > 0.0 {
                return Ok(crate::Cauchy { loc: origin, scale });
            }
        }
        // The joint score equation averages points on a unit circle to zero.
        // Half the mass at one point requires the other half at a single
        // opposite point. With more than two distinct values there is no
        // stationary point at positive scale: only a boundary supremum.
        return Err(FitError::NonConvergent(
            "Cauchy likelihood has no finite positive-scale maximum for this repeated sample"
                .into(),
        ));
    }
    let standardized: Vec<_> = data
        .iter()
        .map(|&x| {
            let difference = x - origin;
            if difference.is_finite() {
                difference / spread
            } else {
                x / spread - origin / spread
            }
        })
        .collect();
    if standardized.iter().any(|x| !x.is_finite()) {
        return Err(FitError::NonConvergent(
            "Cauchy sample range is not representable in fitting coordinates".into(),
        ));
    }
    let fitted = fit_mle(
        &standardized,
        &[MleParameter::Free(0.0), MleParameter::Positive(1.0)],
        |p| {
            Some(crate::Cauchy {
                loc: p[0],
                scale: p[1],
            })
        },
        MleOptions::default(),
    )?
    .distribution;
    let distribution = crate::Cauchy {
        loc: spread.mul_add(fitted.loc, origin),
        scale: spread * fitted.scale,
    };
    if !distribution.loc.is_finite()
        || !distribution.scale.is_finite()
        || distribution.scale <= 0.0
        || data.iter().any(|&x| !distribution.logpdf(x).is_finite())
    {
        return Err(FitError::NonConvergent(
            "Cauchy MLE is not representable with finite parameters and log densities".into(),
        ));
    }
    Ok(distribution)
}

/// Standardized ExponNorm shape fitting. A geometric profile supplies starts
/// for separated likelihood basins before the ordinary MLE driver refines
/// them. Like that driver, this numerical search does not certify global
/// optimality. The excluded k=0 normal boundary is compared explicitly.
pub(crate) fn exponnorm_mle(data: &[f64]) -> Result<crate::ExponNorm, FitError> {
    validate_shape_sample(data, 2, "ExponNorm")?;
    if data.iter().all(|&x| x <= 0.0) {
        // For x<=0 and y>0, phi(x-y)<phi(x). Every exponential mixture
        // therefore has lower density than the k=0 normal limit.
        return Err(FitError::NonConvergent(
            "ExponNorm likelihood is maximized only at the excluded normal boundary k=0".into(),
        ));
    }
    let normal_nll = compensated_mean(
        data.iter()
            .map(|&x| 0.5 * x * x + 0.5 * (2.0 * std::f64::consts::PI).ln()),
        data.len(),
    );
    // A huge positive observation can have a finite exponential-tail
    // likelihood even when its normal-boundary negative log density overflows.
    let normal_nll = if normal_nll.is_finite() {
        normal_nll
    } else {
        f64::INFINITY
    };
    // E[Y|X=x] for Y~Exp(mean=k) is the mean of N(x-1/k, 1)
    // truncated below zero. It is less than max(x,0)+sqrt(2/pi).
    // The shape score is (mean(E[Y|X])-k)/k², so no stationary
    // maximum lies above this data-derived upper search limit.
    let upper = compensated_mean(data.iter().map(|&x| x.max(0.0)), data.len())
        + (2.0 / std::f64::consts::PI).sqrt();
    if !upper.is_finite() || upper <= 0.0 {
        // Even prescaled summation can overflow at the last representable
        // value. In particular, infinity must never enter the halving loop.
        return Err(FitError::NonConvergent(
            "ExponNorm likelihood search scale is outside the finite numeric range".into(),
        ));
    }
    let largest = data.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
    let lower = f64::EPSILON.sqrt() / largest;
    let tolerance = if normal_nll.is_finite() {
        32.0 * f64::EPSILON * normal_nll.abs().max(1.0)
    } else {
        0.0
    };
    let mut profile = Vec::new();
    let mut shape = upper;
    loop {
        let distribution = crate::ExponNorm { k: shape };
        let nll = compensated_mean(data.iter().map(|&x| -distribution.logpdf(x)), data.len());
        profile.push((shape, nll));
        if shape <= lower {
            break;
        }
        shape *= 0.5;
    }
    profile.push((0.0, normal_nll));
    let mut starts = Vec::new();
    if profile[0].1 <= profile[1].1 && profile[0].1 < normal_nll - tolerance {
        starts.push(profile[0].0);
    }
    for points in profile.windows(3) {
        let (shape, nll) = points[1];
        if nll <= points[0].1 && nll <= points[2].1 && nll < normal_nll - tolerance {
            starts.push(shape);
        }
    }
    let mean = compensated_mean(data.iter().copied(), data.len());
    if mean > 0.0 && mean.is_finite() {
        starts.push(mean);
    }
    let mut best: Option<MleResult<crate::ExponNorm>> = None;
    let mut failure = FitError::NonConvergent(
        "ExponNorm likelihood has no distinguishable positive-shape maximum above the normal boundary"
            .into(),
    );
    for initial in starts {
        match fit_mle(
            data,
            &[MleParameter::Positive(initial)],
            |p| Some(crate::ExponNorm { k: p[0] }),
            MleOptions::default(),
        ) {
            Ok(candidate) => {
                if best.as_ref().is_none_or(|previous| {
                    candidate.negative_log_likelihood < previous.negative_log_likelihood
                }) {
                    best = Some(candidate);
                }
            }
            Err(error) => failure = error,
        }
    }
    let best = best.ok_or(failure)?;
    if best.negative_log_likelihood / data.len() as f64 >= normal_nll - tolerance {
        return Err(FitError::NonConvergent(
            "ExponNorm likelihood is maximized at, or indistinguishable from, the excluded normal boundary k=0"
                .into(),
        ));
    }
    Ok(best.distribution)
}

/// The Landau law has no moments; quantile matching supplies a scale-equivariant
/// start without letting a large right-tail observation dominate the search.
pub(crate) fn landau_mle(data: &[f64]) -> Result<crate::Landau, FitError> {
    validate_shape_sample(data, 2, "Landau")?;
    let quantiles = crate::quantile(data, &[0.0, 0.25, 0.5, 0.75, 1.0]);
    let minimum = quantiles[0];
    let minimum_count = data.iter().filter(|&&x| x == minimum).count();
    if minimum_count > data.len() - minimum_count {
        // At the minimum, each repeated density grows like 1/scale; at every
        // larger observation the Landau right tail decays like scale. More
        // than half the sample at the minimum therefore gives an unbounded
        // likelihood, not a valid small-scale MLE.
        return Err(FitError::NonConvergent(
            "Landau likelihood is unbounded as scale tends to zero".into(),
        ));
    }
    let standard_iqr = crate::landau::landau_ppf(0.75) - crate::landau::landau_ppf(0.25);
    let iqr = quantiles[3] - quantiles[1];
    let mut spread = if iqr.is_finite() {
        iqr / standard_iqr
    } else {
        quantiles[3] / standard_iqr - quantiles[1] / standard_iqr
    };
    if spread == 0.0 {
        // A nonconstant, heavily rounded sample can have zero IQR. Its range
        // still supplies a valid start unless the MLE scale is unrepresentable.
        spread = quantiles[4] / standard_iqr - minimum / standard_iqr;
    }
    if !spread.is_finite() || spread <= 0.0 {
        return Err(FitError::NonConvergent(
            "Landau sample has no positive finite fitting scale".into(),
        ));
    }
    let origin = quantiles[2];
    let standardized: Vec<_> = data
        .iter()
        .map(|&x| {
            let difference = x - origin;
            if difference.is_finite() {
                difference / spread
            } else {
                x / spread - origin / spread
            }
        })
        .collect();
    if standardized.iter().any(|x| !x.is_finite()) {
        return Err(FitError::NonConvergent(
            "Landau sample range is not representable in fitting coordinates".into(),
        ));
    }
    let fitted = fit_mle(
        &standardized,
        &[
            MleParameter::Free(-crate::landau::landau_ppf(0.5)),
            MleParameter::Positive(1.0),
        ],
        |p| {
            Some(crate::Landau {
                loc: p[0],
                scale: p[1],
            })
        },
        MleOptions::default(),
    )?
    .distribution;
    let distribution = crate::Landau {
        loc: spread.mul_add(fitted.loc, origin),
        scale: spread * fitted.scale,
    };
    if !distribution.loc.is_finite()
        || !distribution.scale.is_finite()
        || distribution.scale <= 0.0
        || data.iter().any(|&x| !distribution.logpdf(x).is_finite())
    {
        return Err(FitError::NonConvergent(
            "Landau MLE is not representable with finite parameters and log densities".into(),
        ));
    }
    Ok(distribution)
}

/// Estimate both support endpoints and the apex by local maximum likelihood.
/// Search in the sample's unit range so optimizer tolerances are independent of
/// units. Nonnegative margins keep every trial support around the sample. The
/// apex of a likelihood maximum lies between the smallest and largest sample.
pub(crate) fn triangular_mle(data: &[f64]) -> Result<crate::Triangular, FitError> {
    validate_shape_sample(data, 3, "Triangular")?;
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let width = maximum - minimum;
    if !width.is_finite() || width <= 0.0 {
        return Err(FitError::NonConvergent(
            "Triangular MLE requires a positive, finite sample range".into(),
        ));
    }
    let standardized: Vec<_> = data.iter().map(|&x| (x - minimum) / width).collect();
    let starts = crate::quantile(&standardized, &[0.25, 0.5, 0.75]);
    let mut best: Option<MleResult<crate::Triangular>> = None;
    let mut failure = FitError::NonConvergent("Triangular MLE did not converge".into());
    let bounded = |initial, upper| MleParameter::Bounded {
        initial,
        lower: 0.0,
        upper,
    };
    // Include the increasing/decreasing triangles explicitly. At these support
    // boundaries the optimum has both its apex and one endpoint on an extreme
    // observation, which a fully free simplex need not reach simultaneously.
    let parameter_sets = [
        [
            bounded(starts[0], 1.0),
            bounded(0.05, f64::INFINITY),
            bounded(0.05, f64::INFINITY),
        ],
        [
            bounded(starts[1], 1.0),
            bounded(0.05, f64::INFINITY),
            bounded(0.05, f64::INFINITY),
        ],
        [
            bounded(starts[2], 1.0),
            bounded(0.05, f64::INFINITY),
            bounded(0.05, f64::INFINITY),
        ],
        [
            MleParameter::Fixed(0.0),
            MleParameter::Fixed(0.0),
            MleParameter::Positive(0.1),
        ],
        [
            MleParameter::Fixed(1.0),
            MleParameter::Positive(0.1),
            MleParameter::Fixed(0.0),
        ],
    ];
    for parameters in parameter_sets {
        let result = fit_mle(
            &standardized,
            &parameters,
            |p| {
                Some(crate::Triangular {
                    left: -p[1],
                    mode: p[0],
                    right: 1.0 + p[2],
                })
            },
            MleOptions::default(),
        );
        match result {
            Ok(candidate) => {
                if best.as_ref().is_none_or(|previous| {
                    candidate.negative_log_likelihood < previous.negative_log_likelihood
                }) {
                    best = Some(candidate);
                }
            }
            Err(error) => failure = error,
        }
    }
    let fitted = best.ok_or(failure)?.distribution;
    // Preserve observed extrema exactly when a boundary fit pins the apex
    // and its support endpoint there. An affine round trip can lose one ULP.
    let transform = |x: f64| {
        if x == 0.0 {
            minimum
        } else if x == 1.0 {
            maximum
        } else {
            width.mul_add(x, minimum)
        }
    };
    let distribution = crate::Triangular {
        left: transform(fitted.left),
        mode: transform(fitted.mode),
        right: transform(fitted.right),
    };
    if !distribution.left.is_finite()
        || !distribution.right.is_finite()
        || !distribution.mode.is_finite()
        || distribution.left >= distribution.right
        || data.iter().any(|&x| !distribution.logpdf(x).is_finite())
    {
        return Err(FitError::NonConvergent(
            "Triangular MLE is not representable with finite parameters and log densities".into(),
        ));
    }
    Ok(distribution)
}

/// Work in the sample's unit range. Nonnegative margins keep every observation
/// inside the trial support while c <= d preserves the ordered plateau. Multiple
/// starts prevent a collapsed uniform/triangular simplex from hiding an interior
/// maximum; all candidates still use the same unpenalized likelihood driver.
pub(crate) fn trapezoid_mle(data: &[f64]) -> Result<crate::Trapezoid, FitError> {
    validate_shape_sample(data, 2, "Trapezoid")?;
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let width = maximum - minimum;
    if !width.is_finite() || width <= 0.0 {
        return Err(FitError::NonConvergent(
            "Trapezoid MLE requires a positive, finite sample range".into(),
        ));
    }
    let standardized: Vec<_> = data.iter().map(|&x| (x - minimum) / width).collect();
    let mut best: Option<MleResult<crate::Trapezoid>> = None;
    let mut failure = FitError::NonConvergent("Trapezoid MLE did not converge".into());
    for [c, d, left_margin, right_margin] in [
        [0.2, 0.8, 0.05, 0.05],
        [0.1, 0.3, 0.05, 0.05],
        [0.7, 0.9, 0.05, 0.05],
        [0.5, 0.5, 0.05, 0.05],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.4, 0.0, 0.05],
        [0.6, 1.0, 0.05, 0.0],
    ] {
        let bounded = |initial, upper| MleParameter::Bounded {
            initial,
            lower: 0.0,
            upper,
        };
        let result = fit_mle(
            &standardized,
            &[
                bounded(c, 1.0),
                bounded(d, 1.0),
                bounded(left_margin, f64::INFINITY),
                bounded(right_margin, f64::INFINITY),
            ],
            |p| {
                let scale = 1.0 + p[2] + p[3];
                (p[0] <= p[1] && scale.is_finite()).then_some(crate::Trapezoid {
                    c: p[0],
                    d: p[1],
                    loc: -p[2],
                    scale,
                })
            },
            MleOptions::default(),
        );
        match result {
            Ok(candidate) => {
                if best.as_ref().is_none_or(|previous| {
                    candidate.negative_log_likelihood < previous.negative_log_likelihood
                }) {
                    best = Some(candidate);
                }
            }
            Err(error) => failure = error,
        }
    }
    let fitted = best.ok_or(failure)?.distribution;
    let distribution = crate::Trapezoid {
        c: fitted.c,
        d: fitted.d,
        loc: width.mul_add(fitted.loc, minimum),
        scale: width * fitted.scale,
    };
    if !distribution.loc.is_finite()
        || !distribution.scale.is_finite()
        || distribution.scale <= 0.0
        || data.iter().any(|&x| !distribution.logpdf(x).is_finite())
    {
        return Err(FitError::NonConvergent(
            "Trapezoid MLE is not representable with finite parameters and log densities".into(),
        ));
    }
    Ok(distribution)
}

/// Normal location and scale, retaining the ordinary two-pass arithmetic when
/// its variance is representable. The fallback scales residuals before squaring:
/// variance can overflow or underflow even when its square root is finite.
///
/// `ddof = 0` gives the MLE scale; the normal goodness-of-fit estimator uses
/// `ddof = 1`. Residuals are centered at the final representable location,
/// matching the ordinary estimator even when a near-constant sample's exact
/// mean lies between two floating-point numbers.
pub(crate) fn normal_fit_moments(data: &[f64], ddof: usize) -> crate::Normal {
    let n = data.len() as f64;
    let mut loc = data.iter().sum::<f64>() / n;
    let variance = data.iter().map(|&x| (x - loc).powi(2)).sum::<f64>() / (n - ddof as f64);
    let ordinary = crate::Normal {
        loc,
        scale: variance.sqrt(),
    };
    if variance.is_normal() || data.len() <= ddof || data.iter().any(|x| !x.is_finite()) {
        return ordinary;
    }

    if !loc.is_finite() {
        let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
        let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if minimum == maximum {
            return crate::Normal {
                loc: minimum,
                scale: 0.0,
            };
        }
        if minimum < 0.0 && maximum > 0.0 {
            // Normalize by the sample count before summing to avoid the
            // overflowing partial sums. Neumaier compensation retains small
            // observations between large, cancelling positive/negative terms.
            fn add(sum: &mut f64, correction: &mut f64, value: f64) {
                let next = *sum + value;
                *correction += if sum.abs() >= value.abs() {
                    (*sum - next) + value
                } else {
                    (value - next) + *sum
                };
                *sum = next;
            }
            let (mut sum, mut correction) = (0.0, 0.0);
            let (mut tiny_sum, mut tiny_correction) = (0.0, 0.0);
            for &x in data {
                let term = x / n;
                if term.abs() < f64::MIN_POSITIVE {
                    // Dividing individual subnormals could erase all of them.
                    // Their unscaled sum is bounded by n*n*MIN_POSITIVE.
                    add(&mut tiny_sum, &mut tiny_correction, x);
                } else {
                    add(&mut sum, &mut correction, term);
                }
            }
            add(&mut sum, &mut correction, (tiny_sum + tiny_correction) / n);
            loc = sum + correction;
        }
        if !loc.is_finite() {
            let width = maximum - minimum;
            let center = if width.is_finite() {
                minimum + 0.5 * width
            } else {
                0.5 * minimum + 0.5 * maximum
            };
            let spread = (minimum - center).abs().max((maximum - center).abs());
            let mean_offset =
                compensated_mean(data.iter().map(|&x| (x - center) / spread), data.len());
            loc = spread.mul_add(mean_offset, center);
        }
        // The true mean is inside the sample range; clamp only endpoint
        // roundoff. The residual pass below uses this final location.
        loc = loc.clamp(minimum, maximum);
    }

    let mut spread = data
        .iter()
        .map(|&x| (x - loc).abs())
        .fold(0.0_f64, f64::max);
    if spread == 0.0 {
        // Retain SciPy's zero-scale convention for a constant sample.
        return crate::Normal { loc, scale: 0.0 };
    }
    let differences_overflow = spread.is_infinite();
    if differences_overflow {
        spread = data.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    }
    let normalized_variance = compensated_mean(
        data.iter().map(|&x| {
            let residual = if differences_overflow {
                x / spread - loc / spread
            } else {
                (x - loc) / spread
            };
            residual * residual
        }),
        data.len() - ddof,
    );
    crate::Normal {
        loc,
        scale: spread * normalized_variance.sqrt(),
    }
}

fn compensated_mean(values: impl Iterator<Item = f64>, count: usize) -> f64 {
    let mut mean = 0.0;
    let mut correction = 0.0;
    for value in values {
        if !value.is_finite() {
            return value;
        }
        let term = value / count as f64 - correction;
        let next = mean + term;
        correction = (next - mean) - term;
        mean = next;
    }
    mean
}

/// With location zero and scale one, the ExponPow log likelihood is strictly
/// concave in b > 0. Its score is
/// 1/b + mean(log(x) * (1 - x^b * expm1(x^b))). Scale the logarithms first so
/// adjacent-to-one observations and extreme positive samples use the same
/// bounded root problem. Only an all-ones sample has an unbounded likelihood.
pub(crate) fn exponpow_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "ExponPow")?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(FitError::UnsupportedData(
            "ExponPow MLE requires strictly positive observations".into(),
        ));
    }
    let mut logarithms: Vec<_> = data.iter().map(|x| x.ln()).collect();
    let scale = logarithms.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Err(FitError::NonConvergent(
            "ExponPow likelihood is unbounded when every observation is one".into(),
        ));
    }
    for value in &mut logarithms {
        *value /= scale;
    }
    let score = |scaled_shape: f64| {
        1.0 + compensated_mean(
            logarithms.iter().map(|&log_x| {
                let t = scaled_shape * log_x;
                let power = t.exp();
                t * (1.0 - power * power.exp_m1())
            }),
            data.len(),
        )
    };
    let mut upper = 1.0;
    for _ in 0..128 {
        let value = score(upper);
        if value <= 0.0 {
            let root = if value == 0.0 {
                Some(upper)
            } else {
                polish_shape_maximum(0.0, upper, score)
            };
            let shape = root.unwrap_or(f64::NAN) / scale;
            if shape.is_finite() && shape > 0.0 {
                return Ok(shape);
            }
            break;
        }
        if value.is_nan() {
            break;
        }
        upper *= 2.0;
    }
    Err(FitError::NonConvergent(
        "ExponPow likelihood score has no resolved finite positive root".into(),
    ))
}

/// 1 - I1(kappa)/I0(kappa), without subtracting two numbers rounded to one
/// in the concentrated regime. The asymptotic coefficients follow from
/// A' = 1 - A^2 - A/kappa for A = I1/I0. At kappa >= 50 the omitted terms
/// are below f64 precision; below it the scaled Bessel functions are safe.
pub(crate) fn von_mises_ratio_complement(kappa: f64) -> f64 {
    if kappa < 50.0 {
        return 1.0 - fsci_special::i1e_scalar(kappa) / fsci_special::i0e_scalar(kappa);
    }
    const COEFFICIENTS: [f64; 16] = [
        0.5,
        0.125,
        0.125,
        25.0 / 128.0,
        13.0 / 32.0,
        1073.0 / 1024.0,
        103.0 / 32.0,
        375733.0 / 32768.0,
        23797.0 / 512.0,
        55384775.0 / 262144.0,
        2180461.0 / 2048.0,
        24713030909.0 / 4194304.0,
        72763141.0 / 2048.0,
        7780757249041.0 / 33554432.0,
        13342715521.0 / 8192.0,
        26308967412122125.0 / 2147483648.0,
    ];
    let inverse = kappa.recip();
    inverse
        * COEFFICIENTS
            .iter()
            .rev()
            .fold(0.0, |sum, &coefficient| coefficient + inverse * sum)
}

fn von_mises_concentration(resultant: f64, gap: f64) -> Result<f64, FitError> {
    if resultant <= 0.0 {
        // This attained boundary matters for the line distribution when the
        // best location allowed by the sample's support still has r <= 0.
        return Ok(0.0);
    }
    if !gap.is_finite() || gap <= 0.0 {
        return Err(FitError::NonConvergent(
            "VonMises likelihood has no finite concentration maximum".into(),
        ));
    }
    let score = |kappa: f64| {
        if resultant < 0.5 {
            resultant - fsci_special::i1e_scalar(kappa) / fsci_special::i0e_scalar(kappa)
        } else {
            von_mises_ratio_complement(kappa) - gap
        }
    };
    let mut upper = if resultant < 0.5 {
        2.0 * resultant / (1.0 - resultant)
    } else {
        0.5 / gap
    };
    if !upper.is_finite() {
        return Err(FitError::NonConvergent(
            "VonMises MLE concentration exceeds the finite numeric range".into(),
        ));
    }
    for _ in 0..128 {
        let value = score(upper);
        if value == 0.0 {
            return Ok(upper);
        }
        if value < 0.0 {
            return polish_shape_maximum(0.0, upper, score).ok_or_else(|| {
                FitError::NonConvergent("VonMises concentration score did not converge".into())
            });
        }
        if value.is_nan() || upper == f64::MAX {
            break;
        }
        upper = (2.0 * upper).min(f64::MAX);
    }
    Err(FitError::NonConvergent(
        "VonMises concentration score has no resolved finite root".into(),
    ))
}

/// Fit the mean direction and concentration. The circular family is periodic;
/// the line family must also fit every observation inside [loc-pi, loc+pi].
/// Maximizing its mean cosine on that feasible location interval requires the
/// circular mean or one of the two endpoints, followed by the same shape solve.
pub(crate) fn von_mises_mle(data: &[f64], on_line: bool) -> Result<crate::VonMises, FitError> {
    use std::f64::consts::{PI, TAU};

    let family = if on_line { "VonmisesLine" } else { "VonMises" };
    validate_shape_sample(data, 2, family)?;
    if data.iter().all(|&x| x == data[0]) {
        return Err(FitError::NonConvergent(format!(
            "{family} likelihood is unbounded for a constant sample"
        )));
    }
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let width = maximum - minimum;
    if on_line && (!width.is_finite() || width > TAU) {
        return Err(FitError::UnsupportedData(
            "VonmisesLine observations cannot span more than one period with scale fixed at one"
                .into(),
        ));
    }
    let origin = if on_line {
        minimum + 0.5 * width
    } else {
        data[0]
    };
    let (origin_sine, origin_cosine) = origin.sin_cos();
    let offsets: Vec<_> = data
        .iter()
        .map(|&x| {
            let difference = x - origin;
            if on_line || difference.abs() <= PI {
                // Subtraction preserves a tiny spread around a common large
                // offset; converting each observation to sin/cos first would
                // round many distinct nearby directions to the same vector.
                difference
            } else {
                // Separate argument reduction avoids overflow or lost phase
                // when subtracting widely separated finite angles.
                let (sine, cosine) = x.sin_cos();
                (sine * origin_cosine - cosine * origin_sine)
                    .atan2(cosine * origin_cosine + sine * origin_sine)
            }
        })
        .collect();
    let sine = compensated_mean(offsets.iter().map(|x| x.sin()), data.len());
    let cosine = compensated_mean(offsets.iter().map(|x| x.cos()), data.len());
    let mut shift = sine.atan2(cosine);
    let loc = if on_line {
        let mut lower_loc = maximum - PI;
        let mut upper_loc = minimum + PI;
        // Undoing the subtraction/addition can round an extreme observation
        // just outside the public support. Move each endpoint inward by one
        // representable location before maximizing on the feasible interval.
        if lower_loc + PI < maximum {
            lower_loc = lower_loc.next_up();
        }
        if upper_loc - PI > minimum {
            upper_loc = upper_loc.next_down();
        }
        if lower_loc > upper_loc {
            return Err(FitError::UnsupportedData(
                "VonmisesLine has no representable location containing every observation".into(),
            ));
        }
        let lower = lower_loc - origin;
        let upper = upper_loc - origin;
        if shift < lower || shift > upper {
            let resultant = |direction: f64| sine * direction.sin() + cosine * direction.cos();
            shift = if resultant(lower) >= resultant(upper) {
                lower
            } else {
                upper
            };
        }
        let loc = (origin + shift).clamp(lower_loc, upper_loc);
        shift = loc - origin;
        loc
    } else {
        let direction = origin + shift;
        if (-PI..=PI).contains(&direction) {
            shift = direction - origin;
            direction
        } else {
            let (shift_sine, shift_cosine) = shift.sin_cos();
            (origin_sine * shift_cosine + origin_cosine * shift_sine)
                .atan2(origin_cosine * shift_cosine - origin_sine * shift_sine)
        }
    };
    let resultant = sine * shift.sin() + cosine * shift.cos();
    // Computing 1-hypot(mean(sin), mean(cos)) erases a concentration above
    // about 1e16. Evaluate the half-angle identity at the returned location:
    // rounding a wrapped circular mean can matter for a very narrow sample.
    // Sharing the density's kernel keeps the fitted concentration consistent
    // with the representable model, including that final location rounding.
    let gap = compensated_mean(
        data.iter().map(|&x| {
            let half_sine = crate::von_mises_half_angle_sine(loc, x);
            (2.0 * half_sine) * half_sine
        }),
        data.len(),
    );
    let kappa = von_mises_concentration(resultant, gap)?;
    Ok(crate::VonMises { kappa, loc })
}

/// Global concentration MLE for a wrapped Cauchy with location and scale fixed.
///
/// With t=(1-c)/(1+c), u=ln(t), and a=ln|tan(x/2)|, the log-density score
/// with respect to u is tanh(a-u). Its derivative is -sech(a-u)^2, so the
/// likelihood is concave on u<=0. A bracketed score root is therefore the
/// global maximum, including the allowed uniform boundary c=0.
pub(crate) fn wrapcauchy_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    use std::f64::consts::{LN_2, PI, TAU};

    validate_shape_sample(data, 2, "WrapCauchy")?;
    if data.iter().any(|&x| !(0.0..=TAU).contains(&x)) {
        return Err(FitError::UnsupportedData(
            "WrapCauchy observations must lie in [0, 2*pi]".into(),
        ));
    }
    let log_tangents: Vec<_> = data
        .iter()
        .map(|&x| {
            let angle = if x > PI { TAU - x } else { x };
            if angle == 0.0 {
                f64::NEG_INFINITY
            } else if angle == PI {
                f64::INFINITY
            } else if angle < 1.0e-8 {
                // Halving a subnormal angle can underflow. The relative
                // correction to tan(angle/2) is below machine precision here.
                angle.ln() - LN_2
            } else {
                let (sine, cosine) = (0.5 * angle).sin_cos();
                sine.ln() - cosine.ln()
            }
        })
        .collect();
    let at_origin = log_tangents
        .iter()
        .filter(|&&a| a == f64::NEG_INFINITY)
        .count();
    if at_origin >= data.len() - at_origin {
        if at_origin == data.len() - at_origin && log_tangents.iter().all(|a| a.is_infinite()) {
            // Equal counts at zero and pi make the likelihood constant.
            return Ok(0.0);
        }
        // Handle this structurally: tanh can round to one for observations
        // near pi, hiding a strictly increasing likelihood behind a zero score.
        return Err(FitError::NonConvergent(
            "WrapCauchy likelihood has no maximum with concentration below one".into(),
        ));
    }

    let score = |u: f64| {
        compensated_mean(log_tangents.iter().map(|&a| (a - u).tanh()), data.len())
    };
    if score(0.0) >= 0.0 {
        return Ok(0.0);
    }

    let largest_shape = 1.0_f64.next_down();
    let mut lower = ((1.0 - largest_shape) / (1.0 + largest_shape)).ln();
    let mut upper = 0.0;
    if score(lower) < 0.0 {
        return Err(FitError::NonConvergent(
            "WrapCauchy MLE concentration is too close to one to represent".into(),
        ));
    }
    for _ in 0..128 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        let value = score(middle);
        if value == 0.0 {
            lower = middle;
            upper = middle;
            break;
        }
        if value > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    // c=-tanh(u/2) avoids subtracting nearly equal numbers near c=0.
    let concentration = (-0.5 * (lower + 0.5 * (upper - lower))).tanh();
    if !(0.0..1.0).contains(&concentration) {
        return Err(FitError::NonConvergent(
            "WrapCauchy MLE concentration is outside the representable domain".into(),
        ));
    }
    Ok(concentration)
}

/// Shape MLE for a standardized skew normal. The score
/// sum(x * phi(a*x) / Phi(a*x)) decreases strictly when both signs occur.
/// Solve in a*max|x| coordinates and compare signed score sums in log space,
/// preserving observations whose magnitudes differ by hundreds of decades.
pub(crate) fn skew_normal_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "SkewNorm")?;
    let positive = data.iter().any(|&x| x > 0.0);
    let negative = data.iter().any(|&x| x < 0.0);
    if !positive && !negative {
        return Err(FitError::NonConvergent(
            "SkewNorm shape is unidentifiable from zero observations".into(),
        ));
    }
    if !positive || !negative {
        return Err(FitError::NonConvergent(
            "SkewNorm likelihood has only an infinite-shape maximum for one-sided observations"
                .into(),
        ));
    }
    let scale = data.iter().fold(0.0_f64, |maximum, x| maximum.max(x.abs()));
    let observations: Vec<_> = data
        .iter()
        .filter(|&&x| x != 0.0)
        .map(|&x| (x / scale, x.abs().ln(), x > 0.0))
        .collect();
    let log_mills_zero = 0.5 * (2.0 / std::f64::consts::PI).ln();
    let log_sqrt_two_pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let log_add = |left: f64, right: f64| {
        if left == f64::NEG_INFINITY {
            return right;
        }
        let larger = left.max(right);
        if larger == f64::INFINITY {
            return larger;
        }
        larger + (left.min(right) - larger).exp().ln_1p()
    };
    let score = |shape: f64| {
        let mut positive = f64::NEG_INFINITY;
        let mut negative = f64::NEG_INFINITY;
        for &(x, log_abs, is_positive) in &observations {
            let z = shape * x;
            let log_mills = if z < 0.0 {
                // phi(z)/Phi(z) = sqrt(2/pi)/erfcx(-z/sqrt(2)).
                // Subtracting log Phi(z) from -z²/2 loses this ratio
                // in the far negative tail.
                log_mills_zero
                    - fsci_special::convenience::erfcx_scalar(-z * std::f64::consts::FRAC_1_SQRT_2)
                        .ln()
            } else {
                -0.5 * z * z - log_sqrt_two_pi - fsci_special::log_ndtr_scalar(z)
            };
            let term = log_abs + log_mills;
            if is_positive {
                positive = log_add(positive, term);
            } else {
                negative = log_add(negative, term);
            }
        }
        positive - negative
    };
    let mut lower = -1.0_f64;
    let mut upper = 1.0_f64;
    for _ in 0..128 {
        if score(lower) >= 0.0 {
            break;
        }
        lower *= 2.0;
    }
    for _ in 0..128 {
        if score(upper) <= 0.0 {
            break;
        }
        upper *= 2.0;
    }
    if !(score(lower) >= 0.0 && score(upper) <= 0.0) {
        return Err(FitError::NonConvergent(
            "SkewNorm likelihood score could not be bracketed".into(),
        ));
    }
    for _ in 0..128 {
        let middle = lower + 0.5 * (upper - lower);
        let value = score(middle);
        if value.is_nan() {
            return Err(FitError::NonConvergent(
                "SkewNorm likelihood score could not be evaluated".into(),
            ));
        }
        if value == 0.0 || middle == lower || middle == upper {
            let shape = middle / scale;
            let distribution = crate::SkewNorm { a: shape };
            if shape.is_finite() && data.iter().all(|&x| distribution.logpdf(x).is_finite()) {
                return Ok(shape);
            }
            return Err(FitError::NonConvergent(
                "SkewNorm MLE has no finite representable shape and likelihood".into(),
            ));
        }
        if value > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Err(FitError::NonConvergent(
        "SkewNorm likelihood score did not converge".into(),
    ))
}

/// Erlang's rate is k/mean(x) at every fixed integer k. Its profiled
/// log likelihood is strictly concave in the continuous shape, so the
/// integer maximum is at one of the two neighbors of the Gamma MLE.
pub(crate) fn erlang_mle(data: &[f64]) -> Result<crate::Erlang, FitError> {
    validate_shape_sample(data, 2, "Erlang")?;
    if data.iter().any(|&x| x < 0.0) {
        return Err(FitError::UnsupportedData(
            "Erlang support is [0, infinity)".into(),
        ));
    }
    let maximum = data.iter().copied().fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return Err(FitError::NonConvergent(
            "Erlang likelihood is unbounded for an all-zero sample".into(),
        ));
    }
    let mean = maximum * compensated_mean(data.iter().map(|&x| x / maximum), data.len());
    // A zero has zero density for every integer k>1. At k=1 the
    // exponential likelihood has the ordinary finite rate estimate.
    let k = if data.contains(&0.0) {
        1
    } else {
        let log_mean = mean.ln();
        let gap = compensated_mean(
            data.iter().map(|&x| {
                let relative = (x - mean) / mean;
                if relative.abs() <= 0.5 {
                    -fsci_special::log1pmx_scalar(relative)
                } else {
                    let ratio = x / mean;
                    let log_ratio = if ratio > 0.0 {
                        ratio.ln()
                    } else {
                        x.ln() - log_mean
                    };
                    ratio - 1.0 - log_ratio
                }
            }),
            data.len(),
        );
        let continuous = gamma_shape_from_log_gap(gap, "Erlang")?;
        if continuous <= 1.0 {
            1
        } else {
            let lower = continuous.floor();
            if lower >= usize::MAX as f64 || lower + 1.0 == lower {
                return Err(FitError::NonConvergent(
                    "Erlang MLE shape has no distinct representable integer neighbors".into(),
                ));
            }
            // l(k+1)-l(k), per observation, is
            // (k+1)*log1p(1/k)-1-gap. log1pmx avoids cancellation
            // when a concentrated sample gives a large shape.
            let inverse = 1.0 / lower;
            let gain = lower * fsci_special::log1pmx_scalar(inverse) + inverse.ln_1p() - gap;
            lower as usize + usize::from(gain > 0.0)
        }
    };
    let rate = k as f64 / mean;
    if !rate.is_finite() || rate <= 0.0 {
        return Err(FitError::NonConvergent(
            "Erlang MLE rate exceeds the finite positive parameter range".into(),
        ));
    }
    Ok(crate::Erlang { k, rate })
}

/// Log density of the positive Poisson/Gamma mixture. The internal df=0
/// case is its continuous limiting density, used only to detect an unattained
/// fitting boundary; it does not make zero degrees of freedom a valid model.
pub(crate) fn noncentral_chi_squared_log_density(df: f64, nc: f64, x: f64) -> f64 {
    use std::f64::consts::LN_2;

    if x.is_nan() || !df.is_finite() || df < 0.0 || !nc.is_finite() || nc < 0.0 {
        return f64::NAN;
    }
    if x < 0.0 || x == f64::INFINITY {
        return f64::NEG_INFINITY;
    }
    if nc == 0.0 {
        return if df > 0.0 {
            crate::ChiSquared::new(df).logpdf(x)
        } else {
            f64::NEG_INFINITY
        };
    }
    if x == 0.0 {
        return if df == 2.0 {
            -LN_2 - 0.5 * nc
        } else if df < 2.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }

    let a = 0.5 * df;
    let offset = a - 1.0;
    let log_x_half = x.ln() - LN_2;
    let log_nc_half = nc.ln() - LN_2;
    let log_product = log_x_half + log_nc_half;
    let root_x = x.sqrt();
    let root_nc = nc.sqrt();
    let z = root_x * root_nc;
    // The scaled Bessel kernel is accurate in its Hankel regime. Combining
    // its exponential with the density avoids both exp(z) overflow and
    // catastrophic cancellation in -(x+nc)/2 + sqrt(x*nc).
    if z > 100.0 && z.is_finite() && z > offset * offset {
        let scaled_bessel = fsci_special::ive_scalar(offset, z);
        if scaled_bessel > 0.0 && scaled_bessel.is_finite() {
            let difference = (x - nc) / (root_x + root_nc);
            return -0.5 * difference * difference
                + 0.5 * offset * (x.ln() - nc.ln())
                + scaled_bessel.ln()
                - LN_2;
        }
    }

    // t_k = Pois(k; nc/2) * Gamma(x; a+k, scale=2).
    // t_k/t_(k-1) = (nc*x/4)/(k*(a+k-1)), so this locates a
    // mode of the *density* mixture rather than the Poisson weights alone.
    let hypotenuse = offset.hypot(z);
    let root = if offset >= 0.0 {
        0.5 * z * (z / (hypotenuse + offset))
    } else {
        0.5 * (hypotenuse - offset)
    };
    if !root.is_finite() || root >= 4_503_599_627_370_496.0 {
        return f64::NAN;
    }
    let minimum = if a == 0.0 { 1.0 } else { 0.0 };
    let mut mode = root.floor().max(minimum);
    // Rounding a-1 to -1 can lose a tiny shape at the zero/one boundary.
    // Verify adjacent ratios in logs before choosing the anchor.
    for _ in 0..4 {
        if mode > minimum && mode.ln() + (a + (mode - 1.0)).ln() > log_product {
            mode -= 1.0;
        } else if log_product > (mode + 1.0).ln() + (a + mode).ln() {
            mode += 1.0;
        } else {
            break;
        }
    }
    let shape = a + mode;
    let anchor = mode * log_nc_half - 0.5 * nc - crate::ln_gamma(mode + 1.0)
        + (shape - 1.0) * log_x_half
        - 0.5 * x
        - crate::ln_gamma(shape)
        - LN_2;
    if !anchor.is_finite() {
        return anchor;
    }

    let product = (0.5 * x) * (0.5 * nc);
    let mut sum = 1.0;
    let mut correction = 0.0;
    // Both tails have decreasing ratios away from the mode. The stopping
    // bound controls the *remaining* tail, including ratios close to one.
    // Failure to sum a wide mixture is explicit, never a partial likelihood.
    for upward in [false, true] {
        let mut k = mode;
        let mut term = 1.0;
        let mut complete = false;
        for _ in 0..20_000 {
            if !upward && k == minimum {
                complete = true;
                break;
            }
            let factor = if upward {
                (k + 1.0) * (a + k)
            } else {
                k * (a + (k - 1.0))
            };
            let ratio =
                if product > 0.0 && product.is_finite() && factor > 0.0 && factor.is_finite() {
                    if upward {
                        product / factor
                    } else {
                        factor / product
                    }
                } else if upward {
                    (log_product - (k + 1.0).ln() - (a + k).ln()).exp()
                } else {
                    (k.ln() + (a + (k - 1.0)).ln() - log_product).exp()
                };
            term *= ratio;
            if !term.is_finite() {
                return f64::NAN;
            }
            let corrected = term - correction;
            let next = sum + corrected;
            correction = (next - sum) - corrected;
            sum = next;
            k += if upward { 1.0 } else { -1.0 };
            if term == 0.0 || (ratio < 1.0 && term <= f64::EPSILON * sum * (1.0 - ratio)) {
                complete = true;
                break;
            }
        }
        if !complete {
            return f64::NAN;
        }
    }
    anchor + sum.ln()
}

/// Joint fixed-location/scale likelihood fit, including the attainable nc=0
/// boundary and checking the excluded df=0 limiting likelihood. Multiple starts
/// reduce local-optimizer sensitivity; no global optimum certificate is implied.
pub(crate) fn noncentral_chi_squared_mle(
    data: &[f64],
) -> Result<crate::NoncentralChiSquared, FitError> {
    validate_shape_sample(data, 2, "NoncentralChiSquared")?;
    if data.iter().any(|&x| x < 0.0) {
        return Err(FitError::UnsupportedData(
            "NoncentralChiSquared support is [0, infinity)".into(),
        ));
    }
    if data.contains(&0.0) {
        return Err(FitError::NonConvergent(
            "NoncentralChiSquared likelihood is singular at a zero observation for df < 2".into(),
        ));
    }
    let maximum = data.iter().copied().fold(0.0_f64, f64::max);
    let normalized_mean = compensated_mean(data.iter().map(|&x| x / maximum), data.len());
    let mean = maximum * normalized_mean;
    let central_df = chi_shape_mle(data, 1.0, 2, "NoncentralChiSquared")?;
    let scale = mean.max(1.0);
    let make = |p: &[f64]| {
        let nc = scale * p[1];
        (p[0] > 0.0 && p[0].is_finite() && nc >= 0.0 && nc.is_finite())
            .then_some(crate::NoncentralChiSquared { df: p[0], nc })
    };
    let options = MleOptions {
        max_iterations: 1_200,
        max_evaluations: 3_000,
        ..MleOptions::default()
    };
    let mut best = fit_mle(
        data,
        &[MleParameter::Fixed(central_df), MleParameter::Fixed(0.0)],
        make,
        options,
    )?;
    let variance = maximum
        * (maximum
            * compensated_mean(
                data.iter()
                    .map(|&x| (x / maximum - normalized_mean).powi(2)),
                data.len(),
            ));
    let moment_nc = 0.5 * variance - mean;
    let moment_df = 2.0 * mean - 0.5 * variance;
    let mut starts = vec![
        (central_df, 0.0),
        (0.5 * mean, 0.5 * mean),
        (0.1 * mean, 0.9 * mean),
    ];
    if moment_df > 0.0 && moment_df.is_finite() && moment_nc >= 0.0 && moment_nc.is_finite() {
        starts.push((moment_df, moment_nc));
    }
    for (df, nc) in starts {
        if df <= 0.0 || !df.is_finite() {
            continue;
        }
        if let Ok(candidate) = fit_mle(
            data,
            &[
                MleParameter::Positive(df),
                MleParameter::Bounded {
                    initial: nc / scale,
                    lower: 0.0,
                    upper: f64::INFINITY,
                },
            ],
            make,
            options,
        ) {
            let tolerance =
                32.0 * f64::EPSILON * (data.len() as f64 + best.negative_log_likelihood.abs());
            if candidate.negative_log_likelihood < best.negative_log_likelihood - tolerance {
                best = candidate;
            }
        }
    }

    // df=0 has an atom at zero plus a continuous positive density. Since all
    // observations are strictly positive, only that continuous part belongs in
    // this limiting comparison. Never return this excluded model as a fit.
    let boundary = fit_mle(
        data,
        &[MleParameter::Positive(mean.max(2.0) / scale)],
        |p| {
            let nc = scale * p[0];
            (nc > 0.0 && nc.is_finite()).then_some(crate::NoncentralChiSquared { df: 0.0, nc })
        },
        options,
    )?;
    let tolerance = 32.0 * f64::EPSILON * (data.len() as f64 + best.negative_log_likelihood.abs());
    if boundary.negative_log_likelihood <= best.negative_log_likelihood + tolerance {
        return Err(FitError::NonConvergent(
            "NoncentralChiSquared likelihood has no resolved finite maximum above the excluded df=0 boundary"
                .into(),
        ));
    }
    if best.distribution.nc == 0.0 && mean > central_df * (1.0 + 1e-9) {
        return Err(FitError::NonConvergent(
            "NoncentralChiSquared optimization failed to improve the positive noncentrality score"
                .into(),
        ));
    }
    Ok(best.distribution)
}

/// With location zero and scale one, the asymmetric Laplace likelihood is
/// strictly concave in log(kappa). Its score is
/// -tanh(log(kappa)) - kappa*mean(x+) + mean((-x)+)/kappa.
pub(crate) fn laplace_asymmetric_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 1, "LaplaceAsymmetric")?;
    let scale = data.iter().fold(0.0_f64, |maximum, x| maximum.max(x.abs()));
    if scale == 0.0 {
        return Ok(1.0);
    }
    // Scale before summing so repeated large finite observations do not
    // overflow their mean. The two signs supply separate sufficient
    // statistics; using their difference alone gives only a moment estimate.
    let positive = scale * compensated_mean(data.iter().map(|&x| x.max(0.0) / scale), data.len());
    let negative =
        scale * compensated_mean(data.iter().map(|&x| (-x).max(0.0) / scale), data.len());
    if positive == negative {
        return Ok(1.0);
    }
    // 1/(positive+1) <= kappa <= negative+1 brackets the unique root,
    // including samples whose observations all have the same sign. Log
    // coordinates avoid an arbitrary shape cutoff or a polynomial solve.
    let mut lower = -(positive + 1.0).ln();
    let mut upper = (negative + 1.0).ln();
    for _ in 0..128 {
        let middle = lower + 0.5 * (upper - lower);
        let kappa = middle.exp();
        let score = -middle.tanh() - kappa * positive + negative / kappa;
        if score == 0.0 || middle == lower || middle == upper {
            return Ok(kappa);
        }
        if score > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Err(FitError::NonConvergent(
        "LaplaceAsymmetric likelihood score did not converge".into(),
    ))
}

/// The absolute value of a standardized double-Gamma observation follows
/// Gamma(a, 1), so the shape score is psi(a) = mean(log(abs(x))).
pub(crate) fn double_gamma_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "DoubleGamma")?;
    if data.contains(&0.0) {
        return Err(FitError::NonConvergent(
            "DoubleGamma likelihood is unbounded at a zero observation".into(),
        ));
    }
    let target = compensated_mean(data.iter().map(|x| x.abs().ln()), data.len());
    shape_from_digamma(target, "DoubleGamma")
}

/// For standardized folded normals, log likelihood is concave in c^2:
/// the boundary maximum is c=0 when mean(x^2)<=1; otherwise the unique
/// positive root of mean(x*tanh(c*x))-c lies below mean(x).
pub(crate) fn folded_normal_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 1, "FoldedNormal")?;
    if data.iter().any(|&x| x < 0.0) {
        return Err(FitError::UnsupportedData(
            "FoldedNormal support is [0, infinity)".into(),
        ));
    }
    // Preserve the small gap for observations close to one. Infinite
    // squares correctly put the likelihood in the interior-maximum case.
    let gap = compensated_mean(data.iter().map(|&x| (x - 1.0) * (x + 1.0)), data.len());
    if gap <= 0.0 {
        return Ok(0.0);
    }
    let scale = data.iter().copied().fold(0.0_f64, f64::max);
    let mean = scale * compensated_mean(data.iter().map(|&x| x / scale), data.len());
    if !mean.is_finite() || mean <= 0.0 {
        return Err(FitError::NonConvergent(
            "FoldedNormal likelihood requires a positive finite sample mean".into(),
        ));
    }
    let score = |c: f64| {
        if gap < 0.5 {
            // Divide the score by c and subtract from the boundary score.
            // 1-tanh(z)/z has a stable even series near zero; computing it
            // by subtraction would erase a maximum just above c=0.
            gap - compensated_mean(
                data.iter().map(|&x| {
                    let z = c * x;
                    let complement = if z < 1.0e-2 {
                        let square = z * z;
                        square
                            * (1.0 / 3.0
                                + square
                                    * (-2.0 / 15.0
                                        + square
                                            * (17.0 / 315.0
                                                + square
                                                    * (-62.0 / 2835.0
                                                        + square * (1382.0 / 155925.0)))))
                    } else {
                        1.0 - z.tanh() / z
                    };
                    x * x * complement
                }),
                data.len(),
            )
        } else {
            // Normalizing by the sample mean keeps the score finite even
            // when x^2 or c*x overflows. tanh(infinity)=1 is the limit.
            compensated_mean(
                data.iter().map(|&x| (x / mean) * (c * x).tanh()),
                data.len(),
            ) - c / mean
        }
    };
    // In well-separated folded components, tanh rounds to one and the MLE
    // is the sample mean. Return that exact value; a relative shape
    // tolerance alone could lose many unit-scale standard deviations.
    if data.iter().all(|&x| x == 0.0 || (mean * x).tanh() == 1.0) || score(mean) == 0.0 {
        return Ok(mean);
    }
    let mut lower = 0.0;
    let mut upper = mean;
    for _ in 0..128 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            return Ok(middle);
        }
        let value = score(middle);
        if value.is_nan() {
            return Err(FitError::NonConvergent(
                "FoldedNormal likelihood score could not be evaluated".into(),
            ));
        }
        if value > 0.0 {
            lower = middle;
        } else if value < 0.0 {
            upper = middle;
        } else {
            return Ok(middle);
        }
        if upper - lower <= 8.0 * f64::EPSILON * middle {
            return Ok(lower + 0.5 * (upper - lower));
        }
    }
    Err(FitError::NonConvergent(
        "FoldedNormal likelihood score did not converge".into(),
    ))
}

/// Standardized Rice MLE. The likelihood is concave in b^2: its boundary
/// maximum is b=0 when mean(x^2)<=2; otherwise its unique positive score root
/// lies below mean(x), because I1(z)/I0(z)<1.
pub(crate) fn rice_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "Rice")?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(FitError::UnsupportedData(
            "Rice MLE with fixed location zero requires strictly positive observations".into(),
        ));
    }
    if compensated_mean(data.iter().map(|x| x * x), data.len()) <= 2.0 {
        return Ok(0.0);
    }
    let score = |b: f64| {
        compensated_mean(
            data.iter().map(|&x| {
                let z = b * x;
                if z < 1.0e-3 {
                    // I1(z)/(z*I0(z)); dividing the score by b avoids the
                    // spurious zero root and cancellation near the boundary.
                    let square = z * z;
                    x * x
                        * (0.5
                            + square
                                * (-1.0 / 16.0 + square * (1.0 / 96.0 - square * (11.0 / 6144.0))))
                } else if z.is_infinite() {
                    // For an overflowing finite product, the Bessel ratio
                    // differs from one by much less than one f64 ulp.
                    x / b
                } else {
                    (x / b) * (fsci_special::i1e_scalar(z) / fsci_special::i0e_scalar(z))
                }
            }),
            data.len(),
        ) - 1.0
    };
    let mut lower = 0.0;
    let mut upper = compensated_mean(data.iter().copied(), data.len());
    if score(upper) == 0.0 {
        return Ok(upper);
    }
    for _ in 0..128 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            return Ok(middle);
        }
        let value = score(middle);
        if value.is_nan() {
            return Err(FitError::NonConvergent(
                "Rice likelihood score could not be evaluated".into(),
            ));
        }
        if value > 0.0 {
            lower = middle;
        } else if value < 0.0 {
            upper = middle;
        } else {
            return Ok(middle);
        }
        if upper - lower <= 8.0 * f64::EPSILON * middle {
            return Ok(lower + 0.5 * (upper - lower));
        }
    }
    Err(FitError::NonConvergent(
        "Rice likelihood score did not converge".into(),
    ))
}

/// 1 - K0(z)/K1(z), retaining the small positive difference when the two
/// exponentially scaled Bessel functions round to the same value.
fn k01_ratio_complement(z: f64) -> f64 {
    if z >= 1.0e4 {
        let inverse = z.recip();
        inverse
            * (0.5
                + inverse
                    * (-0.375 + inverse * (0.375 + inverse * (-0.492_187_5 + inverse * 0.843_75))))
    } else {
        1.0 - fsci_special::bessel::k0e_scalar(z) / fsci_special::bessel::k1e_scalar(z)
    }
}

/// Profile out NIG skew exactly: b=a*mean(x)/hypot(1,mean(x)). The remaining
/// shape score is q-mean(r*K0(a*r)/K1(a*r)), q=hypot(1,mean(x)), r=hypot(1,x).
/// K0/K1 increases monotonically, so a bracketed scalar solve finds the unique
/// finite maximum without returning a moment estimate as an MLE.
pub(crate) fn norminvgauss_shapes_mle(data: &[f64]) -> Result<(f64, f64), FitError> {
    validate_shape_sample(data, 2, "NormInvGauss")?;
    if data.iter().all(|&x| x == data[0]) {
        return Err(FitError::NonConvergent(
            "NormInvGauss MLE is unbounded for a constant sample".into(),
        ));
    }
    let mean = compensated_mean(data.iter().copied(), data.len());
    let q = mean.hypot(1.0);
    let skew = mean / q;
    if !mean.is_finite() || skew.abs() >= 1.0 {
        return Err(FitError::NonConvergent(
            "NormInvGauss MLE skew is outside the representable parameter domain".into(),
        ));
    }
    let radii: Vec<_> = data.iter().map(|x| x.hypot(1.0)).collect();
    // Rationalize r - (1/q + skew*x) before averaging. Its expectation is
    // the Jensen gap mean(r)-q, which direct subtraction loses completely
    // for concentrated samples. Using x-mean also makes constant data exact.
    let gap = compensated_mean(
        data.iter().zip(&radii).map(|(&x, &radius)| {
            let projection = skew.mul_add(x, q.recip());
            if projection <= 0.0 {
                radius - projection
            } else {
                let difference = x - mean;
                let orthogonal = if difference.is_finite() {
                    difference / q
                } else {
                    x / q - skew
                };
                (orthogonal / radius) * orthogonal / (1.0 + projection / radius)
            }
        }),
        data.len(),
    );
    if !gap.is_finite() || gap <= 0.0 {
        return Err(FitError::NonConvergent(
            "NormInvGauss likelihood gap is outside the finite parameter range".into(),
        ));
    }
    let score = |a: f64| {
        if gap < 0.5 * q {
            // The complement form preserves a score of order 1/a even when
            // q and mean(r*K0/K1) agree to every available significant bit.
            compensated_mean(
                radii.iter().map(|&radius| {
                    let z = a * radius;
                    if z.is_infinite() {
                        0.5 / a
                    } else {
                        radius * k01_ratio_complement(z)
                    }
                }),
                data.len(),
            ) - gap
        } else {
            q - compensated_mean(
                radii.iter().map(|&radius| {
                    let z = a * radius;
                    if z < 1.0e-10 {
                        // K1(z) can overflow near zero although its ratio,
                        // multiplied by radius, is finite and informative.
                        (radius * z) * (-z.ln() + std::f64::consts::LN_2 - crate::EULER_MASCHERONI)
                    } else if z.is_infinite() {
                        radius
                    } else {
                        radius
                            * (fsci_special::bessel::k0e_scalar(z)
                                / fsci_special::bessel::k1e_scalar(z))
                    }
                }),
                data.len(),
            )
        }
    };
    // 0 < 1-K0(z)/K1(z) < 1/(2z) gives an upper shape bracket.
    let upper = 0.5 / gap;
    let smallest = f64::from_bits(1);
    if !upper.is_finite() || upper <= 0.0 || score(smallest) <= 0.0 {
        return Err(FitError::NonConvergent(
            "NormInvGauss MLE shape is outside the finite parameter range".into(),
        ));
    }
    let mut log_lower = smallest.ln();
    let mut log_upper = upper.ln();
    for _ in 0..128 {
        let log_middle = log_lower + 0.5 * (log_upper - log_lower);
        let a = log_middle.exp();
        let value = score(a);
        if value.is_nan() {
            return Err(FitError::NonConvergent(
                "NormInvGauss likelihood score could not be evaluated".into(),
            ));
        }
        if value > 0.0 {
            log_lower = log_middle;
        } else if value < 0.0 {
            log_upper = log_middle;
        }
        if value == 0.0 || log_upper - log_lower <= 8.0 * f64::EPSILON * (1.0 + log_middle.abs()) {
            let b = a * skew;
            if a.is_finite() && a > 0.0 && b.is_finite() && b.abs() < a {
                return Ok((a, b));
            }
            break;
        }
    }
    Err(FitError::NonConvergent(
        "NormInvGauss likelihood score did not converge to representable shapes".into(),
    ))
}

/// log(a) - psi(a), preserving the small positive gap at large shape.
fn log_minus_digamma(a: f64) -> f64 {
    if a < 16.0 {
        a.ln() - crate::digamma(a)
    } else {
        // Bernoulli expansion from the Gamma MLE: subtracting the two
        // logarithmic terms directly loses the score for concentrated data.
        let inverse = a.recip();
        let square = inverse * inverse;
        0.5 * inverse
            + square
                * (1.0 / 12.0
                    + square
                        * (-1.0 / 120.0
                            + square
                                * (1.0 / 252.0
                                    + square
                                        * (-1.0 / 240.0
                                            + square
                                                * (1.0 / 132.0 - square * (691.0 / 32760.0))))))
    }
}

/// Fixed-location, unit-scale shape MLE shared by generalized normals and
/// their upper halves. Folding changes the log likelihood by n*log(2), so
/// both families must estimate exactly the same shape from absolute values.
pub(crate) fn gennorm_shape_mle(data: &[f64], half: bool) -> Result<f64, FitError> {
    let family = if half { "HalfGenNorm" } else { "GenNorm" };
    validate_shape_sample(data, 2, family)?;
    if half && data.iter().any(|&x| x < 0.0) {
        return Err(FitError::UnsupportedData(
            "HalfGenNorm MLE requires nonnegative observations".into(),
        ));
    }

    let logs: Vec<f64> = data.iter().map(|x| x.abs().ln()).collect();
    let mut starts = vec![0.25, 1.0, 2.0, 8.0];
    let largest_log = logs.iter().copied().fold(0.0_f64, f64::max);
    if largest_log > 0.0 {
        starts.push(largest_log.recip());
    }
    let closest_log = logs
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value < 0.0)
        .map(|value| -value)
        .fold(f64::INFINITY, f64::min);
    if closest_log.is_finite() {
        starts.push(closest_log.recip());
    }

    let mut best: Option<(f64, f64)> = None;
    for initial in starts {
        // Positive parameters have no artificial shape ceiling. Sample-based
        // starts reach very heavy tails and observations close to |x|=1.
        // Like fit_mle itself, this search does not certify a global maximum.
        let fitted = fit_mle(
            data,
            &[MleParameter::Positive(initial)],
            |p| Some(crate::GenNorm { beta: p[0] }),
            MleOptions::default(),
        );
        let center = fitted.map_or(initial, |result| result.distribution.beta);

        // A flat floating-point likelihood can satisfy the simplex stopping
        // rule before the shape score vanishes. Bracket and polish the actual
        // score instead of reporting that plateau as a successful estimate.
        let mut lower = center;
        let mut upper = center;
        let mut lower_score = gennorm_shape_score(&logs, lower);
        let mut upper_score = lower_score;
        for _ in 0..128 {
            if lower_score <= 0.0 && upper_score >= 0.0 {
                break;
            }
            if lower_score > 0.0 {
                lower *= 0.5;
                lower_score = gennorm_shape_score(&logs, lower);
            }
            if upper_score < 0.0 {
                upper *= 2.0;
                upper_score = gennorm_shape_score(&logs, upper);
            }
            if lower <= 0.0 || !upper.is_finite() {
                break;
            }
        }
        if lower <= 0.0
            || !upper.is_finite()
            || lower_score.is_nan()
            || upper_score.is_nan()
            || lower_score > 0.0
            || upper_score < 0.0
        {
            continue;
        }
        for _ in 0..100 {
            let middle = lower + 0.5 * (upper - lower);
            if middle == lower || middle == upper {
                break;
            }
            if gennorm_shape_score(&logs, middle) < 0.0 {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        let beta = lower + 0.5 * (upper - lower);
        let score = gennorm_shape_score(&logs, beta);
        let score_scale = 1.0 + fsci_special::digamma_scalar(1.0 + beta.recip()).abs();
        if !score.is_finite() || score.abs() > 1.0e-8 * score_scale {
            continue;
        }
        // Gamma's recurrence cancels log(beta) analytically. Omitting the
        // shape-independent log(2) also preserves sub-ULP differences between
        // large finite shapes and the uniform limit.
        let nll = gennorm_shape_log_normalizer(beta)
            + compensated_mean(logs.iter().map(|&value| (beta * value).exp()), data.len());
        if nll.is_finite() && best.is_none_or(|(_, previous)| nll < previous) {
            best = Some((beta, nll));
        }
    }
    best.map(|(beta, _)| beta).ok_or_else(|| {
        FitError::NonConvergent(format!(
            "{family} shape likelihood did not converge to a finite stationary maximum"
        ))
    })
}

/// beta^2 times the derivative of the mean negative log likelihood.
/// Zero observations contribute zero, including when beta*log(0) is infinite.
fn gennorm_shape_score(logs: &[f64], beta: f64) -> f64 {
    let statistic = compensated_mean(
        logs.iter().map(|&value| {
            if value == f64::NEG_INFINITY || value == 0.0 {
                return 0.0;
            }
            let power = beta * value;
            if power == f64::NEG_INFINITY {
                0.0
            } else {
                beta * (power * power.exp())
            }
        }),
        logs.len(),
    );
    statistic - fsci_special::digamma_scalar(1.0 + beta.recip())
}

/// log Gamma(1+1/beta), retaining its small negative value when adding
/// 1/beta to one rounds away. The series has error O((1/beta)^7).
fn gennorm_shape_log_normalizer(beta: f64) -> f64 {
    let inverse = beta.recip();
    if inverse >= 1.0e-3 {
        return crate::ln_gamma(1.0 + inverse);
    }
    inverse
        * (-0.577_215_664_901_532_9
            + inverse
                * (0.822_467_033_424_113_2
                    + inverse
                        * (-0.400_685_634_386_531_43
                            + inverse
                                * (0.270_580_808_427_784_54
                                    + inverse
                                        * (-0.207_385_551_028_673_98
                                            + inverse * 0.169_557_176_997_408_2)))))
}

/// Shared shape score for Gamma and standardized Nakagami likelihoods.
/// The strict bounds 1/(2a) < log(a)-psi(a) < 1/a bracket the unique root
/// without an arbitrary upper shape limit or an unconstrained Newton step.
pub(crate) fn gamma_shape_from_log_gap(target: f64, family: &str) -> Result<f64, FitError> {
    if !target.is_finite() || target <= 0.0 {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE requires a finite positive likelihood gap"
        )));
    }
    let mut lower = 0.5 / target;
    let mut upper = 1.0 / target;
    if !upper.is_finite() || upper <= 0.0 {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE shape exceeds the finite parameter range"
        )));
    }
    for _ in 0..100 {
        let shape = lower + 0.5 * (upper - lower);
        if log_minus_digamma(shape) > target {
            lower = shape;
        } else {
            upper = shape;
        }
        if upper - lower <= 4.0 * f64::EPSILON * shape {
            break;
        }
    }
    Ok(lower + 0.5 * (upper - lower))
}

/// x^2 - 1 - 2*log(x), nonnegative for positive x. Centering at one avoids
/// cancellation of all significant bits for tightly concentrated samples.
pub(crate) fn nakagami_shape_statistic(x: f64) -> f64 {
    let offset = x - 1.0;
    if offset.abs() <= 0.5 {
        offset * offset - 2.0 * fsci_special::log1pmx_scalar(offset)
    } else {
        x * x - 1.0 - 2.0 * x.ln()
    }
}

pub(crate) fn nakagami_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "Nakagami")?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(FitError::UnsupportedData(
            "Nakagami MLE with fixed location zero requires strictly positive observations".into(),
        ));
    }
    // Location and scale are fixed at zero and one in the concrete type.
    // The log-likelihood score is log(nu)-psi(nu)-mean(x^2-1-2*log(x)).
    // Constant samples away from one have a finite maximum; only all-ones
    // data have an unbounded concentration parameter.
    let mut target = 0.0;
    let mut correction = 0.0;
    let n = data.len() as f64;
    for &x in data {
        let term = nakagami_shape_statistic(x) / n - correction;
        let next = target + term;
        correction = (next - target) - term;
        target = next;
    }
    gamma_shape_from_log_gap(target, "Nakagami")
}

/// With location zero and scale one, the chi/chi-squared likelihood has a
/// unique maximum at psi(df / 2) = mean(log(X^power)) - log(2). Computing its
/// sufficient statistic in log space also avoids squaring large chi samples.
pub(crate) fn chi_shape_mle(
    data: &[f64],
    power: f64,
    minimum_sample: usize,
    family: &str,
) -> Result<f64, FitError> {
    validate_shape_sample(data, minimum_sample, family)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(FitError::UnsupportedData(format!(
            "{family} MLE with fixed location zero requires strictly positive observations"
        )));
    }
    let mut mean_log = 0.0;
    let mut correction = 0.0;
    let n = data.len() as f64;
    for &x in data {
        let term = x.ln() / n - correction;
        let next = mean_log + term;
        correction = (next - mean_log) - term;
        mean_log = next;
    }
    let target = power * mean_log - std::f64::consts::LN_2;
    // psi is strictly increasing on the positive axis. Start above the
    // asymptotic inverse and retain a bracket instead of trusting an
    // unconstrained Newton step near df=0.
    let mut upper = (target.exp() + 1.0).max(1.0);
    if !upper.is_finite() {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE degrees of freedom exceed the finite parameter range"
        )));
    }
    while fsci_special::digamma_scalar(upper) < target {
        upper *= 2.0;
        if !upper.is_finite() {
            return Err(FitError::NonConvergent(format!(
                "{family} MLE degrees of freedom exceed the finite parameter range"
            )));
        }
    }
    let mut lower = 0.0;
    for _ in 0..100 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        if fsci_special::digamma_scalar(middle) < target {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let df = lower + upper;
    if df.is_finite() && df > 0.0 {
        Ok(df)
    } else {
        Err(FitError::NonConvergent(format!(
            "{family} MLE degrees of freedom exceed the finite parameter range"
        )))
    }
}

/// Inverse-gamma shape MLE at location zero and scale one. Its sufficient
/// statistic is -mean(log(x)); unlike a moment estimate, the score remains
/// defined for shapes below one and for samples whose arithmetic sum overflows.
pub(crate) fn inverse_gamma_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "InverseGamma")?;
    let mut target = 0.0;
    let mut correction = 0.0;
    let n = data.len() as f64;
    for &x in data {
        if x <= 0.0 {
            return Err(FitError::UnsupportedData(
                "InverseGamma MLE with fixed location zero requires positive observations".into(),
            ));
        }
        let term = -x.ln() / n - correction;
        let next = target + term;
        correction = (next - target) - term;
        target = next;
    }

    shape_from_digamma(target, "InverseGamma")
}

/// Solve a positive shape score `psi(a) = target`. Several fixed-scale
/// gamma-family likelihoods share this strictly monotone equation.
pub(crate) fn shape_from_digamma(target: f64, family: &str) -> Result<f64, FitError> {
    if !target.is_finite() {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE requires a finite digamma score target"
        )));
    }
    // psi(a) increases strictly from -infinity to infinity. The asymptotic
    // inverse gives a starting upper bound; expand it if rounding requires it.
    // For very negative targets, psi(a) = -1/a - EulerGamma + O(a).
    // Starting at one and doing a fixed number of bisections cannot resolve
    // the small, representable shapes that such targets require.
    let mut upper = if target < -2.22 {
        -1.0 / (target + 0.577_215_664_901_532_9)
    } else {
        target.exp() + 1.0
    };
    if !upper.is_finite() {
        return Err(FitError::NonConvergent(format!(
            "{family} MLE shape exceeds the finite parameter range"
        )));
    }
    while fsci_special::digamma_scalar(upper) < target {
        let next = (2.0 * upper).min(f64::MAX);
        if next == upper {
            return Err(FitError::NonConvergent(format!(
                "{family} MLE shape exceeds the finite parameter range"
            )));
        }
        upper = next;
    }
    let mut lower = 0.0;
    for _ in 0..100 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        if fsci_special::digamma_scalar(middle) < target {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    Ok(lower + 0.5 * (upper - lower))
}

/// Standardized log-gamma MLE: the complete score equation is
/// psi(c) = mean(x). Constant samples still have a finite shape maximum.
pub(crate) fn loggamma_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 1, "LogGamma")?;
    let target = compensated_mean(data.iter().copied(), data.len());
    shape_from_digamma(target, "LogGamma")
}

/// Evaluate the log-gamma density around its mode without subtracting
/// c*log(c)-sized terms. The nonnegative exponential remainder also keeps
/// both infinite tails at log density -infinity rather than infinity-infinity.
/// Accuracy near the peak is still limited by rounding log(c) when the
/// distribution's width 1/sqrt(c) approaches that rounding error.
pub(crate) fn loggamma_log_density(c: f64, x: f64) -> f64 {
    if !c.is_finite() || c <= 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if !x.is_finite() {
        return f64::NEG_INFINITY;
    }
    if c < 16.0 {
        let exponential = x.exp();
        return if exponential.is_infinite() {
            f64::NEG_INFINITY
        } else {
            c * x - exponential - crate::ln_gamma(c)
        };
    }
    let log_shape = c.ln();
    let offset = x - log_shape;
    let remainder = if offset.abs() < 0.125 {
        // expm1(offset)-offset loses its quadratic leading term near zero.
        let mut term = 0.5 * offset * offset;
        let mut sum = term;
        for denominator in 3..=18 {
            term *= offset / f64::from(denominator);
            sum += term;
        }
        sum
    } else {
        offset.exp_m1() - offset
    };
    0.5 * (log_shape - std::f64::consts::TAU.ln()) - log_gamma_stirling_error(c) - c * remainder
}

/// Both standardized log-logistic and inverse-Weibull likelihoods are strictly
/// concave in the positive shape. Writing t=log(x)/max|log(x)| and q=c*max|log(x)|
/// gives the monotone score q*mean(t*response(q*t)) = 1. The normalization avoids
/// arbitrary shape cutoffs and preserves the root for observations close to one.
fn unit_scale_log_shape_mle(
    data: &[f64],
    family: &str,
    response: fn(f64) -> f64,
) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, family)?;
    if data.iter().any(|&x| x <= 0.0) {
        return Err(FitError::UnsupportedData(format!(
            "{family} MLE with fixed location zero requires positive observations"
        )));
    }
    let mut logs: Vec<f64> = data.iter().map(|x| x.ln()).collect();
    let scale = logs.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()));
    if scale == 0.0 {
        return Err(FitError::NonConvergent(format!(
            "{family} likelihood is unbounded for observations all equal to one"
        )));
    }
    for value in &mut logs {
        *value /= scale;
    }
    let n = data.len() as f64;
    let score = |q: f64| {
        let mut sum = 0.0;
        let mut correction = 0.0;
        for &t in &logs {
            // Every term is nonnegative for both response functions. An
            // overflowing exponential is therefore a valid upper-bracket
            // signal, never a cancellation or a spurious missing root.
            let contribution = t * response(q * t) / n;
            if contribution.is_infinite() {
                return f64::INFINITY;
            }
            let term = contribution - correction;
            let next = sum + term;
            if next.is_infinite() {
                return f64::INFINITY;
            }
            correction = (next - sum) - term;
            sum = next;
        }
        q * sum
    };
    let mut lower = 0.0;
    let mut upper = 1.0;
    while score(upper) < 1.0 {
        lower = upper;
        upper *= 2.0;
        if !upper.is_finite() {
            return Err(FitError::NonConvergent(format!(
                "{family} MLE shape exceeds the finite parameter range"
            )));
        }
    }
    for _ in 0..100 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        if score(middle) < 1.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let shape = (lower + 0.5 * (upper - lower)) / scale;
    if shape.is_finite() && shape > 0.0 {
        Ok(shape)
    } else {
        Err(FitError::NonConvergent(format!(
            "{family} MLE shape exceeds the finite parameter range"
        )))
    }
}

pub(crate) fn fisk_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    unit_scale_log_shape_mle(data, "Fisk", |z| (0.5 * z).tanh())
}

pub(crate) fn invweibull_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    unit_scale_log_shape_mle(data, "InvWeibull", |z| -(-z).exp_m1())
}

/// Polish a positive-to-negative likelihood-score crossing. A local optimizer
/// supplies the candidate; requiring the crossing rejects boundary plateaus
/// that merely satisfy its simplex-size stopping criterion.
fn polish_shape_maximum(mut lower: f64, mut upper: f64, score: impl Fn(f64) -> f64) -> Option<f64> {
    if !(score(lower) > 0.0 && score(upper) < 0.0) {
        return None;
    }
    for _ in 0..100 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        let derivative = score(middle);
        if derivative.is_nan() {
            return None;
        }
        if derivative > 0.0 {
            lower = middle;
        } else if derivative < 0.0 {
            upper = middle;
        } else {
            return Some(middle);
        }
    }
    Some(lower + 0.5 * (upper - lower))
}

/// Positive-shape Bradford MLE on fixed support [0, 1].
///
/// The likelihood need not be unimodal: even a sample mean above one half can
/// have an interior maximum better than the c=0 uniform limit. Compare several
/// starts, polish the score crossings, and retain the best finite likelihood.
/// Like the generic local MLE driver, this does not certify a global maximum.
pub(crate) fn bradford_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "Bradford")?;
    if data.iter().any(|&x| !(0.0..=1.0).contains(&x)) {
        return Err(FitError::UnsupportedData(
            "Bradford MLE requires observations in its fixed support [0, 1]".into(),
        ));
    }
    if data.contains(&0.0) {
        return Err(FitError::NonConvergent(
            "Bradford likelihood is unbounded with an exact zero observation".into(),
        ));
    }

    let score = |c: f64| {
        if c < 1.0e-4 {
            // d log(f)/dc, without subtracting two terms of order 1/c.
            compensated_mean(
                data.iter().map(|&x| {
                    0.5 - x
                        + c * (x * x - 5.0 / 12.0
                            + c * (3.0 / 8.0 - x * x * x + c * (x.powi(4) - 251.0 / 720.0)))
                }),
                data.len(),
            )
        } else {
            // c times the same score; only its sign and zero are used.
            compensated_mean(data.iter().map(|&x| 1.0 / (1.0 + c * x)), data.len())
                - (c / (1.0 + c)) / c.ln_1p()
        }
    };
    let minimum = data.iter().copied().fold(f64::INFINITY, f64::min);
    let large_start = minimum.recip().clamp(1.0, f64::MAX / 4.0);
    let mut best: Option<(f64, f64)> = None;
    for start in [1.0e-3, 0.1, 1.0, 10.0, 100.0, large_start] {
        let Ok(fitted) = fit_mle(
            data,
            &[MleParameter::Positive(start)],
            |p| Some(crate::Bradford { c: p[0] }),
            MleOptions::default(),
        ) else {
            continue;
        };
        let c = fitted.distribution.c;
        let mut lower = 0.999 * c;
        let mut upper = (1.001 * c).min(f64::MAX);
        for _ in 0..64 {
            if score(lower) > 0.0 && score(upper) < 0.0 {
                break;
            }
            lower *= 0.5;
            upper = (2.0 * upper).min(f64::MAX);
        }
        let Some(c) = polish_shape_maximum(lower, upper, score) else {
            continue;
        };
        if !c.is_finite() || c <= 0.0 {
            continue;
        }
        let distribution = crate::Bradford { c };
        let nll = -compensated_mean(data.iter().map(|&x| distribution.logpdf(x)), data.len());
        // The excluded c=0 limit has exactly zero negative log likelihood.
        if nll.is_finite() && nll < 0.0 && best.is_none_or(|(_, old)| nll < old) {
            best = Some((c, nll));
        }
    }
    best.map(|(c, _)| c).ok_or_else(|| {
        FitError::NonConvergent(
            "Bradford MLE found no finite interior maximum above the uniform limit".into(),
        )
    })
}

/// Shape-only generalized half-logistic MLE, with fixed location zero and
/// scale one. Several local starts and score polishing are compared without
/// claiming a certified global optimum. The constraint c<=1/max(data) is part of
/// the likelihood,
/// not an arbitrary search cap. A moving endpoint below one gives an unbounded
/// likelihood; max(data)=1 also admits the attained finite-density c=1 endpoint.
pub(crate) fn genhalflogistic_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "GenHalfLogistic")?;
    if data.iter().any(|&x| x < 0.0) {
        return Err(FitError::UnsupportedData(
            "GenHalfLogistic MLE requires nonnegative observations".into(),
        ));
    }
    let maximum = data.iter().copied().fold(0.0, f64::max);
    if maximum == 0.0 {
        return Err(FitError::NonConvergent(
            "GenHalfLogistic shape is unidentifiable from all-zero observations".into(),
        ));
    }
    if maximum < 1.0 {
        return Err(FitError::NonConvergent(
            "GenHalfLogistic likelihood is unbounded as its upper support endpoint approaches the sample maximum".into(),
        ));
    }
    let upper = maximum.recip();
    let score = |c: f64| {
        compensated_mean(
            data.iter().map(|&x| {
                if x == 0.0 {
                    return 0.0;
                }
                let y = c * x;
                if y >= 1.0 {
                    return if c < 1.0 {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
                let (logarithm, coefficient) = if y < 1.0e-4 {
                    (
                        -x * (1.0 + y * (0.5 + y * (1.0 / 3.0 + y * (0.25 + y / 5.0)))),
                        -(0.5 + y * (2.0 / 3.0 + y * (0.75 + y * (0.8 + y * (5.0 / 6.0))))),
                    )
                } else {
                    let log_base = (-y).ln_1p();
                    (log_base / c, (-y / (1.0 - y) - log_base) / (y * y))
                };
                // Divide the score by max(data) before accumulation. Its
                // sign is unchanged, without squaring a huge observation.
                (x / maximum) * (1.0 / (1.0 - y) + coefficient * x * (-0.5 * logarithm).tanh())
            }),
            data.len(),
        )
    };
    let limiting_nll = -compensated_mean(
        data.iter()
            .map(|&x| std::f64::consts::LN_2 - x - 2.0 * (-x).exp().ln_1p()),
        data.len(),
    );
    let likelihood = |c: f64| {
        let distribution = crate::GenHalfLogistic { c };
        -compensated_mean(data.iter().map(|&x| distribution.logpdf(x)), data.len())
    };
    let mut best = if maximum == 1.0 {
        let nll = likelihood(1.0);
        (nll.is_finite() && nll < limiting_nll).then_some((1.0, nll))
    } else {
        None
    };
    for fraction in [0.05, 0.25, 0.5, 0.8, 0.95] {
        let Ok(fitted) = fit_mle(
            data,
            &[MleParameter::Bounded {
                initial: fraction * upper,
                lower: 0.0,
                upper,
            }],
            |p| (p[0] > 0.0).then_some(crate::GenHalfLogistic { c: p[0] }),
            MleOptions {
                parameter_tolerance: 1.0e-11 * upper,
                likelihood_tolerance: 1.0e-12,
                ..MleOptions::default()
            },
        ) else {
            continue;
        };
        let c = fitted.distribution.c;
        let mut lower = 0.999 * c;
        let mut higher = c + (upper - c) * 0.001;
        for _ in 0..64 {
            if score(lower) > 0.0 && score(higher) < 0.0 {
                break;
            }
            lower *= 0.5;
            higher += 0.5 * (upper - higher);
        }
        let Some(c) = polish_shape_maximum(lower, higher, score) else {
            continue;
        };
        if !c.is_finite() || c <= 0.0 {
            continue;
        }
        let nll = likelihood(c);
        if nll.is_finite() && nll < limiting_nll && best.is_none_or(|(_, old)| nll < old) {
            best = Some((c, nll));
        }
    }
    best.map(|(c, _)| c).ok_or_else(|| {
        FitError::NonConvergent(
            "GenHalfLogistic MLE found no positive-shape maximum above the half-logistic limit"
                .into(),
        )
    })
}

/// psi(a + 1/2) - psi(a), evaluated without subtracting nearly equal
/// digammas for concentrated symmetric beta distributions. Shift to a >= 16
/// by recurrence, then use the Bernoulli expansion through a^-12.
fn half_digamma_difference(mut a: f64) -> f64 {
    let mut correction = 0.0;
    while a < 16.0 {
        correction += (0.5 / a) / (a + 0.5);
        a += 1.0;
    }
    let inverse = a.recip();
    let square = inverse * inverse;
    correction
        + 0.5 * inverse
        + square
            * (0.125
                + square
                    * (-1.0 / 64.0
                        + square
                            * (1.0 / 128.0
                                + square
                                    * (-17.0 / 2048.0
                                        + square * (31.0 / 2048.0 - square * 691.0 / 16384.0)))))
}

pub(crate) fn log_one_minus_square(x: f64) -> f64 {
    if x.abs() < 0.5 {
        // Separate logarithms cancel their leading ±x terms near zero.
        (-x * x).ln_1p()
    } else {
        // Here 1-x*x would instead lose relative accuracy near |x|=1.
        (-x.abs()).ln_1p() + x.abs().ln_1p()
    }
}

/// Shape-only R-distribution MLE. The score is strictly decreasing, and
/// 1/(2a) < psi(a+1/2)-psi(a) < 1/a supplies a finite root bracket.
pub(crate) fn rdist_shape_mle(data: &[f64]) -> Result<f64, FitError> {
    validate_shape_sample(data, 2, "RDist")?;
    if data.iter().any(|&x| x.abs() >= 1.0) {
        return Err(FitError::UnsupportedData(
            "RDist MLE requires observations strictly inside (-1, 1)".into(),
        ));
    }
    let mut target = 0.0;
    let mut correction = 0.0;
    let n = data.len() as f64;
    for &x in data {
        let term = -log_one_minus_square(x) / n - correction;
        let next = target + term;
        correction = (next - target) - term;
        target = next;
    }
    let mut upper = target.recip();
    if !upper.is_finite() || target <= 0.0 {
        return Err(FitError::NonConvergent(
            "RDist likelihood has no finite representable shape maximum".into(),
        ));
    }
    let mut lower = 0.5 * upper;
    for _ in 0..100 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        if half_digamma_difference(middle) > target {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let shape = lower + upper;
    if shape.is_finite() && shape > 0.0 {
        Ok(shape)
    } else {
        Err(FitError::NonConvergent(
            "RDist MLE shape exceeds the finite parameter range".into(),
        ))
    }
}

/// Profile maximum likelihood for real-valued negative-binomial shape.
/// At fixed shape r, p = r/(r+mean). The finite profile maximum exists
/// exactly when the population-denominator sample variance exceeds the mean,
/// apart from the all-zero sample (p = 1 is then an attained maximum).
pub(crate) fn negative_binomial_mle(data: &[u64]) -> Result<crate::NegBinomial, StatsError> {
    if active_stats_mode() == RuntimeMode::Hardened && data.len() > hardened_max_sample_len() {
        return Err(StatsError::ResourceExhausted {
            detail: "Hardened mode fit sample length exceeds HARDENED_MAX_SAMPLE_LEN",
        });
    }
    if data.is_empty() {
        return Err(StatsError::DataTooSmall {
            required: 1,
            got: 0,
        });
    }
    let total: u128 = data.iter().map(|&x| u128::from(x)).sum();
    if total == 0 {
        return Ok(crate::NegBinomial::new(1.0, 1.0));
    }
    let count = data.len() as u128;
    let center = (total / count) as u64;
    let remainder = total % count;
    let fraction = remainder as f64 / count as f64;
    let mean = total as f64 / count as f64;
    let centered = |k: u64| (i128::from(k) - i128::from(center)) as f64 - fraction;
    // A positive excess variance can be smaller than one ULP of the
    // mean. Compare integer sums and subtract before rounding to f64.
    let squares = data.iter().try_fold(0u128, |sum, &k| {
        let d = u128::from(k.abs_diff(center));
        sum.checked_add(d * d)
    });
    let excess = if let Some(squares) = squares {
        let threshold = total + remainder * remainder / count;
        if squares <= threshold {
            return Err(StatsError::Arithmetic {
                detail: "negative-binomial likelihood is maximized only in the Poisson limit"
                    .into(),
            });
        }
        let residual = remainder * remainder % count;
        ((squares - threshold - 1) as f64 + (count - residual) as f64 / count as f64) / count as f64
    } else {
        // The centered sum already exceeds u128::MAX, far above the
        // threshold attainable by a Rust slice of u64 observations.
        compensated_mean(data.iter().map(|&k| centered(k).powi(2)), data.len()) - mean
    };
    let largest = data.iter().copied().max().unwrap_or(0) as f64;
    let score = |r: f64| {
        if r < 32.0 {
            let psi_r = fsci_special::digamma_scalar(r);
            return compensated_mean(
                data.iter().map(|&k| {
                    if k == 0 {
                        0.0
                    } else {
                        fsci_special::digamma_scalar(r + k as f64) - psi_r
                    }
                }),
                data.len(),
            ) - (mean / r).ln_1p();
        }
        if r > 1e6 * largest {
            // At an almost-Poisson optimum even the centered score loses
            // the tiny difference of variance and mean. Scale by (r+mean)²
            // and remove that known constant before summing. Here |δ|<1e-6,
            // so the omitted log-series terms are <1e-18 of the cubic term.
            let remainder = compensated_mean(
                data.iter().map(|&k| {
                    let d = centered(k);
                    let delta = d / (r + mean);
                    let k = k as f64;
                    let scaled_log = d * d * delta * (1.0 / 3.0 + delta * (-0.25 + delta / 5.0));
                    let half = 0.5 * (k / (r + k)) * (mean * (1.0 + mean / r) - d);
                    let inv_r = r.recip();
                    let inv_end = (r + k).recip();
                    let scaled_diff = k * (1.0 + mean / r) * ((r + mean) / (r + k));
                    let correction = scaled_diff
                        * (inv_r + inv_end)
                        * (1.0 / 12.0 - (inv_r * inv_r + inv_end * inv_end) / 120.0);
                    scaled_log + half + correction
                }),
                data.len(),
            );
            return remainder - 0.5 * excess;
        }
        // Subtract the zero-mean linear term (k-mean)/(r+mean) before
        // summation, since the raw score cancels to first order in 1/r.
        let inv_r = r.recip();
        compensated_mean(
            data.iter().map(|&k| {
                let delta = centered(k) / (r + mean);
                let k = k as f64;
                let residual = if delta < -0.5 {
                    ((r + k) / (r + mean)).ln() - delta
                } else {
                    fsci_special::log1pmx_scalar(delta)
                };
                // Bernoulli expansion of ψ(r+k)-ψ(r)-log1p(k/r).
                let inv_end = (r + k).recip();
                let inv_diff = k / (r + k) * inv_r;
                let correction = inv_diff * (0.5 + (inv_r + inv_end) / 12.0)
                    - (inv_r.powi(4) - inv_end.powi(4)) / 120.0
                    + (inv_r.powi(6) - inv_end.powi(6)) / 252.0
                    - (inv_r.powi(8) - inv_end.powi(8)) / 240.0
                    + (inv_r.powi(10) - inv_end.powi(10)) / 132.0;
                residual + correction
            }),
            data.len(),
        )
    };
    let mut lower = 0.0;
    let mut upper = 1.0;
    while score(upper) > 0.0 {
        lower = upper;
        upper *= 2.0;
        if lower > mean && 1.0 - mean / (lower + mean) == 1.0 {
            return Err(StatsError::Arithmetic {
                detail: "negative-binomial fitted probability rounds to one".into(),
            });
        }
    }
    for _ in 0..128 {
        let middle = lower + 0.5 * (upper - lower);
        if middle == lower || middle == upper {
            break;
        }
        if score(middle) > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    crate::NegBinomial::from_shape_mean(lower + 0.5 * (upper - lower), mean)
}

/// One parameter of a likelihood model, in the order expected by its factory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MleParameter {
    /// An unconstrained finite parameter, starting at this value.
    Free(f64),
    /// A strictly positive parameter, optimized in logarithmic coordinates.
    Positive(f64),
    /// A parameter strictly greater than `lower`, optimized as `ln(x - lower)`.
    Above { initial: f64, lower: f64 },
    /// A parameter in a closed interval. Infinite endpoints are allowed.
    Bounded {
        initial: f64,
        lower: f64,
        upper: f64,
    },
    /// A parameter held at exactly this finite value, without optimization.
    Fixed(f64),
}

impl MleParameter {
    fn initial(self) -> f64 {
        match self {
            Self::Free(x) | Self::Positive(x) | Self::Fixed(x) => x,
            Self::Above { initial, .. } | Self::Bounded { initial, .. } => initial,
        }
    }

    fn validate(self) -> bool {
        if !self.initial().is_finite() {
            return false;
        }
        match self {
            Self::Free(_) | Self::Fixed(_) => true,
            Self::Positive(x) => x > 0.0,
            Self::Above { initial, lower } => {
                lower.is_finite() && initial > lower && (initial - lower).is_finite()
            }
            Self::Bounded {
                initial,
                lower,
                upper,
            } => lower < upper && initial >= lower && initial <= upper,
        }
    }

    fn encode(self) -> f64 {
        match self {
            Self::Positive(x) => x.ln(),
            Self::Above { initial, lower } => (initial - lower).ln(),
            _ => self.initial(),
        }
    }

    fn decode(self, value: f64) -> Option<f64> {
        let decoded = match self {
            Self::Positive(_) => value.exp(),
            Self::Above { lower, .. } => lower + value.exp(),
            Self::Fixed(x) => x,
            _ => value,
        };
        let valid = decoded.is_finite()
            && match self {
                Self::Positive(_) => decoded > 0.0,
                Self::Above { lower, .. } => decoded > lower,
                Self::Bounded { lower, upper, .. } => decoded >= lower && decoded <= upper,
                _ => true,
            };
        valid.then_some(decoded)
    }
}

/// Budgets and stopping tolerances for the continuous MLE drivers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MleOptions {
    pub max_iterations: usize,
    pub max_evaluations: usize,
    /// Absolute simplex tolerance in optimizer coordinates. Positive parameters
    /// use log coordinates, so this is approximately a relative tolerance there.
    pub parameter_tolerance: f64,
    /// Absolute simplex tolerance on the *mean* negative log likelihood.
    pub likelihood_tolerance: f64,
}

impl Default for MleOptions {
    fn default() -> Self {
        Self {
            max_iterations: 2_000,
            max_evaluations: 8_000,
            parameter_tolerance: 1.0e-8,
            likelihood_tolerance: 1.0e-10,
        }
    }
}

/// A converged maximum-likelihood fit and its unpenalized likelihood.
///
/// Like SciPy's local fitting optimizer, this does not certify a global maximum.
/// `parameters` includes fixed values in the supplied order. The location/scale
/// helpers append location and scale after the base family's shapes.
#[derive(Debug)]
pub struct MleResult<D> {
    pub distribution: D,
    pub parameters: Vec<f64>,
    pub negative_log_likelihood: f64,
    pub iterations: usize,
    pub evaluations: usize,
}

/// Fit a continuous likelihood model without panicking on invalid data or a
/// failed optimization.
///
/// `make_distribution` receives parameters in the supplied order and must return
/// `None` for combinations outside the model's domain. It must not call a
/// panicking constructor on invalid combinations. This allows coupled domains
/// as well as the scalar bounds in [`MleParameter`]. A large finite penalty guides
/// the search past trial distributions with observations outside their support;
/// a successful result must have a finite, unpenalized log density at *every*
/// observation. Budget exhaustion returns [`FitError::NonConvergent`].
///
/// Location and scale are never introduced or fitted implicitly. For example,
/// `GammaDist` below has location zero and fits its shape while fixing scale:
///
/// ```
/// use fsci_stats::{GammaDist, MleOptions, MleParameter, fit_mle};
/// let data = [0.2, 0.4, 1.1, 1.8, 3.0, 4.2];
/// let result = fit_mle(
///     &data,
///     &[MleParameter::Positive(1.0), MleParameter::Fixed(2.0)],
///     |p| Some(GammaDist { a: p[0], scale: p[1] }),
///     MleOptions::default(),
/// ).unwrap();
/// assert_eq!(result.distribution.scale, 2.0);
/// ```
pub fn fit_mle<D, F>(
    data: &[f64],
    parameters: &[MleParameter],
    make_distribution: F,
    options: MleOptions,
) -> Result<MleResult<D>, FitError>
where
    D: ContinuousDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    fit_mle_sample(
        MleSample::Exact(data),
        parameters,
        make_distribution,
        options,
    )
}

/// Fit a discrete likelihood model with bounded real and integer parameters.
///
/// This supplies the bounded maximum-likelihood workflow of `scipy.stats.fit`
/// for any [`DiscreteDistribution`], including families whose trait-level
/// `try_fit` is unavailable. Observations remain signed integers throughout.
/// `bounds` gives a finite closed interval for each parameter in the order
/// expected by `make_distribution`; equal bounds fix that parameter exactly.
/// Mark integer shape parameters in [`DifferentialEvolutionOptions::integrality`].
/// An empty mask means all parameters are real. The optimizer applies the
/// integer restrictions before calling the factory, including at initialization.
///
/// The factory defines the model's parameterization and must return `None` for
/// invalid parameter combinations instead of calling a panicking constructor.
/// No location or scale parameter is introduced implicitly. A model factory
/// that includes a discrete location must mark it as integral too. Parameter
/// domains cannot be inferred from a generic distribution type: callers supply
/// their intersection with the requested search bounds.
///
/// Differential evolution searches globally within those bounds, with the
/// seed, population, generation budget and objective-spread tolerance given by
/// `options`. It is stochastic and does not certify the global optimum. This
/// driver does not perform a continuous polishing step that could violate the
/// integer constraints. Exhausting the generation budget returns
/// [`FitError::NonConvergent`], even when an approximate candidate is available.
///
/// A finite support penalty guides trial distributions past out-of-support
/// observations. A successful result must have finite, nonpositive `logpmf`
/// at every observation; a penalized candidate is never reported as a fit.
/// Repeated observations are counted once and evaluated with their exact
/// multiplicities, without expanding or mutating the input. The returned
/// likelihood is the total unpenalized negative log likelihood, suitable for
/// model comparison. Hardened mode enforces the usual fit sample-size cap
/// before allocating the frequency table or invoking user code.
///
/// ```
/// use fsci_stats::mle::DifferentialEvolutionOptions;
/// use fsci_stats::{Binomial, fit_mle_discrete};
///
/// let fitted = fit_mle_discrete(
///     &[1, 3, 4, 2, 0, 5, 2, 3],
///     &[(10.0, 10.0), (0.0, 1.0)],
///     |p| Some(Binomial::new(p[0] as u64, p[1])),
///     DifferentialEvolutionOptions {
///         integrality: vec![true, false],
///         seed: Some(42),
///         tol: 1e-12,
///         ..Default::default()
///     },
/// ).unwrap();
/// assert_eq!(fitted.distribution.n, 10);
/// assert!((fitted.distribution.p - 0.25).abs() < 1e-5);
/// ```
pub fn fit_mle_discrete<D, F>(
    data: &[i64],
    bounds: &[(f64, f64)],
    make_distribution: F,
    options: DifferentialEvolutionOptions,
) -> Result<MleResult<D>, FitError>
where
    D: DiscreteDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    if active_stats_mode() == RuntimeMode::Hardened && data.len() > hardened_max_sample_len() {
        return Err(FitError::ResourceExhausted {
            detail: "Hardened mode fit sample length exceeds HARDENED_MAX_SAMPLE_LEN",
        });
    }
    if data.is_empty() {
        return Err(FitError::InsufficientData {
            required: 1,
            actual: 0,
        });
    }
    let mut frequencies = std::collections::BTreeMap::<i64, usize>::new();
    for &observation in data {
        *frequencies.entry(observation).or_default() += 1;
    }
    let penalty = 100.0 * f64::MAX.ln();
    let n = data.len() as f64;
    let objective = |parameters: &[f64]| {
        let Some(distribution) = make_distribution(parameters) else {
            return f64::MAX / 16.0;
        };
        let mut mean_nll = 0.0;
        let mut correction = 0.0;
        for (&observation, &count) in &frequencies {
            let log_mass = distribution.logpmf(observation);
            let contribution = if log_mass.is_finite() && log_mass <= 0.0 {
                -log_mass
            } else {
                penalty
            };
            let term = (count as f64 / n) * contribution - correction;
            let next = mean_nll + term;
            correction = (next - mean_nll) - term;
            mean_nll = next;
        }
        if mean_nll.is_finite() {
            mean_nll
        } else {
            f64::MAX / 16.0
        }
    };
    let result = differential_evolution(objective, bounds, options).map_err(|error| {
        FitError::UnsupportedData(format!(
            "invalid discrete MLE search specification: {error}"
        ))
    })?;
    if !result.success {
        return Err(FitError::NonConvergent(format!(
            "{} ({} generations, {} evaluations)",
            result.message, result.nit, result.nfev
        )));
    }
    let distribution = make_distribution(&result.x).ok_or_else(|| {
        FitError::NonConvergent("discrete MLE parameters are outside the model's domain".into())
    })?;
    let mut nll = 0.0;
    let mut correction = 0.0;
    for (&observation, &count) in &frequencies {
        let log_mass = distribution.logpmf(observation);
        if !log_mass.is_finite() || log_mass > 0.0 {
            return Err(FitError::NonConvergent(format!(
                "discrete MLE has invalid or zero probability at observation {observation}"
            )));
        }
        let term = -(count as f64) * log_mass - correction;
        let next = nll + term;
        correction = (next - nll) - term;
        nll = next;
    }
    if !nll.is_finite() {
        return Err(FitError::NonConvergent(
            "discrete MLE negative log likelihood is not finite".into(),
        ));
    }
    Ok(MleResult {
        distribution,
        parameters: result.x,
        negative_log_likelihood: nll,
        iterations: result.nit,
        evaluations: result.nfev,
    })
}

/// Fit a continuous distribution to exact, left-, right-, or interval-censored
/// observations using maximum likelihood.
///
/// The likelihood contributes `logpdf(x)` for exact observations, `logcdf(x)`
/// for left censoring, `logsf(x)` for right censoring, and
/// `log(cdf(upper) - cdf(lower))` for interval censoring. Interval differences
/// use logarithms of the smaller tail to avoid cancellation and underflow.
/// When the tail logarithms themselves lose the interval's separation, a
/// bounded, error-checked quadrature of the scaled density can recover its
/// probability without exponentiating the small final result.
///
/// All explicit exact/left/right observations must be finite. An interval may
/// have a lower bound of negative infinity or an upper bound of positive
/// infinity, but at least one endpoint must be finite. Equal finite endpoints
/// denote an exact observation, matching SciPy's `CensoredData` convention.
/// The input is validated without modifying its vectors.
///
/// Parameters, fixed values, parameter bounds, budgets, and runtime modes have
/// the same meanings as in [`fit_mle`]. A successful fit has a finite,
/// unpenalized likelihood for every observation. Data whose censored events all
/// have probability one at the fitted parameters are rejected as uninformative
/// when no exact observations are present. As with any local MLE optimizer,
/// convergence does not prove identifiability or a global maximum.
///
/// ```
/// use fsci_stats::{CensoredData, GammaDist, MleOptions, MleParameter};
/// use fsci_stats::mle::fit_mle_censored;
///
/// let data = CensoredData::right_censored(
///     &[1.0, 2.0, 3.0, 4.0],
///     &[false, false, true, true],
/// ).unwrap();
/// // Gamma(shape=1) is exponential. Its censored scale MLE is total
/// // exposure / observed event count, here 10 / 2 = 5.
/// let result = fit_mle_censored(
///     &data,
///     &[MleParameter::Fixed(1.0), MleParameter::Positive(1.0)],
///     |p| Some(GammaDist { a: p[0], scale: p[1] }),
///     MleOptions::default(),
/// ).unwrap();
/// assert!((result.distribution.scale - 5.0).abs() < 1.0e-5);
/// ```
pub fn fit_mle_censored<D, F>(
    data: &CensoredData,
    parameters: &[MleParameter],
    make_distribution: F,
    options: MleOptions,
) -> Result<MleResult<D>, FitError>
where
    D: ContinuousDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    fit_mle_sample(
        MleSample::Censored(data),
        parameters,
        make_distribution,
        options,
    )
}

/// Fit a continuous family's shapes, location, and scale to exact observations.
///
/// `make_standard` receives only `shape_parameters`, in their supplied order,
/// and must return `None` outside the shape domain. It should construct the
/// family's standard form with any intrinsic location and scale held fixed
/// (usually zero and one). Fitting an intrinsic location/scale as a shape as
/// well as the outer location/scale generally makes the model unidentifiable.
/// The returned distribution is `location + scale * make_standard(shapes)`.
///
/// Every shape, location, and scale can be fixed with [`MleParameter::Fixed`]
/// or constrained by the other [`MleParameter`] variants. Use
/// [`MleParameter::Positive`] for a free scale; every trial scale is also
/// required to be positive and finite by [`LocationScale`]. Result parameters
/// are ordered `[shapes..., location, scale]`, including fixed values exactly.
/// Budgets, likelihood validation, runtime limits, and local convergence have
/// the same meanings as in [`fit_mle`].
///
/// ```
/// use fsci_stats::{ContinuousDistribution, GammaDist, MleOptions, MleParameter};
/// use fsci_stats::fit_mle_location_scale;
///
/// let result = fit_mle_location_scale(
///     &[3.2, 3.8, 4.5, 5.0, 6.1, 8.0],
///     &[MleParameter::Fixed(2.0)],
///     MleParameter::Fixed(3.0),
///     MleParameter::Positive(1.0),
///     |shapes| Some(GammaDist { a: shapes[0], scale: 1.0 }),
///     MleOptions::default(),
/// ).unwrap();
/// assert_eq!(result.distribution.loc(), 3.0);
/// assert_eq!(result.distribution.base().a, 2.0);
/// assert!(result.distribution.cdf(5.0) > 0.0);
/// ```
pub fn fit_mle_location_scale<D, F>(
    data: &[f64],
    shape_parameters: &[MleParameter],
    location: MleParameter,
    scale: MleParameter,
    make_standard: F,
    options: MleOptions,
) -> Result<MleResult<LocationScale<D>>, FitError>
where
    D: ContinuousDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    fit_mle_location_scale_sample(
        MleSample::Exact(data),
        shape_parameters,
        location,
        scale,
        make_standard,
        options,
    )
}

/// Fit shapes, location, and scale to exact and censored observations.
///
/// The parameterization and result ordering match [`fit_mle_location_scale`].
/// Exact observations contribute the affine density, including its `1/scale`
/// Jacobian. Censored observations contribute probabilities, so they receive
/// no density Jacobian. Logarithmic tails are evaluated in standardized
/// coordinates; finite intervals use the stable differences described in
/// [`fit_mle_censored`]. The input observations are never transformed in place.
pub fn fit_mle_location_scale_censored<D, F>(
    data: &CensoredData,
    shape_parameters: &[MleParameter],
    location: MleParameter,
    scale: MleParameter,
    make_standard: F,
    options: MleOptions,
) -> Result<MleResult<LocationScale<D>>, FitError>
where
    D: ContinuousDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    fit_mle_location_scale_sample(
        MleSample::Censored(data),
        shape_parameters,
        location,
        scale,
        make_standard,
        options,
    )
}

fn fit_mle_location_scale_sample<D, F>(
    data: MleSample<'_>,
    shape_parameters: &[MleParameter],
    location: MleParameter,
    scale: MleParameter,
    make_standard: F,
    options: MleOptions,
) -> Result<MleResult<LocationScale<D>>, FitError>
where
    D: ContinuousDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    // Check before constructing the parameter vector or calling user code,
    // matching the generic MLE driver's fail-closed sample bound.
    if active_stats_mode() == RuntimeMode::Hardened && data.len() > hardened_max_sample_len() {
        return Err(FitError::ResourceExhausted {
            detail: "Hardened mode fit sample length exceeds HARDENED_MAX_SAMPLE_LEN",
        });
    }
    let n_shapes = shape_parameters.len();
    let mut parameters = shape_parameters.to_vec();
    parameters.extend([location, scale]);
    fit_mle_sample(
        data,
        &parameters,
        |values| {
            let base = make_standard(&values[..n_shapes])?;
            LocationScale::new(base, values[n_shapes], values[n_shapes + 1]).ok()
        },
        options,
    )
}

fn fit_mle_sample<D, F>(
    data: MleSample<'_>,
    parameters: &[MleParameter],
    make_distribution: F,
    options: MleOptions,
) -> Result<MleResult<D>, FitError>
where
    D: ContinuousDistribution,
    F: Fn(&[f64]) -> Option<D>,
{
    if active_stats_mode() == RuntimeMode::Hardened && data.len() > hardened_max_sample_len() {
        return Err(FitError::ResourceExhausted {
            detail: "Hardened mode fit sample length exceeds HARDENED_MAX_SAMPLE_LEN",
        });
    }
    data.validate()?;
    if options.max_iterations == 0
        || options.max_evaluations == 0
        || !options.parameter_tolerance.is_finite()
        || options.parameter_tolerance <= 0.0
        || !options.likelihood_tolerance.is_finite()
        || options.likelihood_tolerance <= 0.0
    {
        return Err(FitError::UnsupportedData(
            "MLE budgets and tolerances must be positive and finite".into(),
        ));
    }
    for (index, &parameter) in parameters.iter().enumerate() {
        if !parameter.validate() {
            return Err(FitError::UnsupportedData(format!(
                "invalid MLE parameter specification at index {index}"
            )));
        }
    }
    let initial: Vec<_> = parameters.iter().map(|p| p.initial()).collect();
    if make_distribution(&initial).is_none() {
        return Err(FitError::UnsupportedData(
            "initial or fixed MLE parameters are outside the model's domain".into(),
        ));
    }
    let free: Vec<_> = parameters
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (!matches!(p, MleParameter::Fixed(_))).then_some(i))
        .collect();
    let reconstruct = |point: &[f64]| -> Option<Vec<f64>> {
        let mut values = initial.clone();
        for (&index, &value) in free.iter().zip(point) {
            values[index] = parameters[index].decode(value)?;
        }
        Some(values)
    };
    let finish = |values: Vec<f64>, iterations, evaluations| {
        let distribution = make_distribution(&values).ok_or_else(|| {
            FitError::NonConvergent("MLE produced parameters outside the model's domain".into())
        })?;
        let mut nll = 0.0;
        let mut correction = 0.0;
        let mut all_zero = true;
        for log_density in data.log_terms(&distribution) {
            if !log_density.is_finite() {
                return Err(FitError::NonConvergent(
                    "MLE has non-finite log density at an observation".into(),
                ));
            }
            all_zero &= log_density == 0.0;
            // Compensated summation keeps the reported LL useful for AIC and for
            // comparisons between models with close likelihoods.
            let term = -log_density - correction;
            let next = nll + term;
            correction = (next - nll) - term;
            nll = next;
        }
        if !nll.is_finite() {
            return Err(FitError::NonConvergent(
                "MLE negative log likelihood is not finite".into(),
            ));
        }
        if !data.has_exact() && all_zero {
            return Err(FitError::NonConvergent(
                "censored observations have probability one and provide no fitting information"
                    .into(),
            ));
        }
        Ok(MleResult {
            distribution,
            parameters: values,
            negative_log_likelihood: nll,
            iterations,
            evaluations,
        })
    };
    if free.is_empty() {
        return finish(initial, 0, 1);
    }

    let start: Vec<_> = free.iter().map(|&i| parameters[i].encode()).collect();
    let bounds: Vec<_> = free
        .iter()
        .map(|&i| match parameters[i] {
            MleParameter::Bounded { lower, upper, .. } => (
                lower.is_finite().then_some(lower),
                upper.is_finite().then_some(upper),
            ),
            _ => (None, None),
        })
        .collect();
    // A nonzero step in log space is needed at shape=1 (encoded as zero).
    // Reflect an initial vertex at a bound instead of producing a flat simplex.
    let mut simplex = vec![start.clone(); free.len() + 1];
    for (i, &(lower, upper)) in bounds.iter().enumerate() {
        let mut step = 0.05 * start[i].abs().max(1.0);
        if let (Some(lo), Some(hi)) = (lower, upper) {
            step = step.min(0.05 * (hi - lo));
        }
        let mut value = start[i] + step;
        if !value.is_finite() || upper.is_some_and(|hi| value > hi) {
            value = start[i] - step;
        }
        if let Some(lo) = lower {
            value = value.max(lo);
        }
        if let Some(hi) = upper {
            value = value.min(hi);
        }
        if !value.is_finite() || value == start[i] {
            return Err(FitError::UnsupportedData(format!(
                "MLE parameter {} has no representable initial simplex step",
                free[i]
            )));
        }
        simplex[i + 1][i] = value;
    }

    // SciPy's finite support penalty: 100 * ln(max_float) per bad observation.
    // A final penalized value is never accepted by `finish`.
    let penalty = 100.0 * f64::MAX.ln();
    let objective = |point: &[f64]| {
        let Some(values) = reconstruct(point) else {
            return f64::MAX / 16.0;
        };
        let Some(distribution) = make_distribution(&values) else {
            return f64::MAX / 16.0;
        };
        let mut mean_nll = 0.0;
        let n = data.len() as f64;
        for log_density in data.log_terms(&distribution) {
            mean_nll += if log_density.is_finite() {
                -log_density / n
            } else {
                penalty / n
            };
        }
        if mean_nll.is_finite() {
            mean_nll
        } else {
            f64::MAX / 16.0
        }
    };
    let result = minimize(
        objective,
        &start,
        MinimizeOptions {
            method: Some(OptimizeMethod::NelderMead),
            maxiter: Some(options.max_iterations),
            maxfev: Some(options.max_evaluations),
            bounds: Some(&bounds),
            gradient_available: false,
            mode: active_stats_mode(),
            method_options: MinimizeMethodOptions {
                xatol: Some(options.parameter_tolerance),
                fatol: Some(options.likelihood_tolerance),
                initial_simplex: Some(&simplex),
                ..MinimizeMethodOptions::default()
            },
            ..MinimizeOptions::default()
        },
    )
    .map_err(|error| FitError::NonConvergent(error.to_string()))?;
    if !result.success {
        return Err(FitError::NonConvergent(format!(
            "{} ({} iterations, {} evaluations)",
            result.message, result.nit, result.nfev
        )));
    }
    let values = reconstruct(&result.x).ok_or_else(|| {
        FitError::NonConvergent("MLE parameters are not finite or are outside their domains".into())
    })?;
    finish(values, result.nit, result.nfev)
}

#[cfg(test)]
mod tukey_lambda_tests {
    use super::{MleOptions, MleParameter, fit_mle};
    use crate::{ContinuousDistribution, FitError, TukeyLambda};

    #[test]
    fn tukey_lambda_log_tails_survive_probability_underflow() {
        let logistic = TukeyLambda::new(0.0);
        for x in [40.0_f64, 1000.0, 1.0e300] {
            let expected = -x - 2.0 * (-x).exp().ln_1p();
            assert_eq!(logistic.logpdf(x), expected);
            assert_eq!(logistic.logpdf(-x), expected);
            assert!(logistic.logsf(x).is_finite());
            assert_eq!(logistic.logcdf(-x), logistic.logsf(x));
        }
        let heavy = TukeyLambda::new(-0.5);
        let x = 1.0e300_f64;
        let expected_tail = 2.0 * (2.0_f64.ln() - x.ln());
        assert_eq!(heavy.sf(x), 0.0);
        assert!((heavy.logsf(x) - expected_tail).abs() < 1.0e-10);
        assert!((heavy.logpdf(x) - 1.5 * expected_tail).abs() < 1.0e-10);
        assert_eq!(heavy.logpdf(-x), heavy.logpdf(x));

        // lambda=1/2 and x=next_down(2): the support gap is exactly 2^-53.
        // The corresponding tail is 2^-106 up to negligible higher terms.
        let bounded = TukeyLambda::new(0.5);
        let x = 2.0_f64.next_down();
        let log_tail = -106.0 * std::f64::consts::LN_2;
        assert!((bounded.logsf(x) - log_tail).abs() < 1.0e-12);
        assert!((bounded.logpdf(x) - 0.5 * log_tail).abs() < 1.0e-12);
        assert!(bounded.sf(x) > 0.0);

        // Independent 90-digit inverse-quantile evaluations. SciPy's CDF
        // inversion loses several digits in the first two heavy-tail cases.
        for (shape, x, log_density, log_tail) in [
            (
                -10.0,
                -9.999_999_999_999_953e58,
                -151.970_616_137_607,
                -13.815_510_557_964_274,
            ),
            (
                -2.0,
                -499_999_999_999.499_5,
                -41.446_531_673_892_82,
                -13.815_510_557_964_274,
            ),
            (
                -1.0e-12,
                2.0,
                -2.253_856_022_086_117,
                -2.126_928_011_040_987,
            ),
            (
                1.0e-12,
                2.0,
                -2.253_856_022_085_773,
                -2.126_928_011_044_957_8,
            ),
            (1.5, 0.66, -0.073_668_637_583_210_35, -5.060_849_900_249_812),
            (
                20.0,
                0.0001,
                5.903_877_687_197_584,
                -1.320_174_985_005_262_4,
            ),
            (
                60.0,
                1.0e-12,
                23.144_398_611_144_673,
                -1.125_520_077_311_353_4,
            ),
        ] {
            let distribution = TukeyLambda::new(shape);
            assert!((distribution.logpdf(x) - log_density).abs() < 1.0e-12);
            assert!((distribution.logsf(x.abs()) - log_tail).abs() < 1.0e-12);
        }
    }

    #[test]
    fn tukey_lambda_quantiles_cover_logistic_limit_and_finite_support() {
        for shape in [-2.0, -0.5, -1.0e-12, 0.0, 1.0e-12, 0.5, 1.5, 3.0, 20.0] {
            let distribution = TukeyLambda::new(shape);
            for q in [1.0e-6, 0.01, 0.1, 0.25, 0.49] {
                let x = distribution.ppf(q);
                let recovered = distribution.cdf(x);
                assert!(
                    (recovered - q).abs() <= 1.0e-11 * q + 4.0 * f64::EPSILON,
                    "lambda={shape}, q={q}: {recovered}"
                );
                assert_eq!(distribution.isf(q), -x);
                assert_eq!(distribution.logpdf(x), distribution.logpdf(-x));
            }
        }
        for shape in [-1.0e-12, 1.0e-12] {
            let distribution = TukeyLambda::new(shape);
            for q in [1.0e-100_f64, 0.1, 0.49] {
                let expected = q.ln() - (-q).ln_1p();
                assert!((distribution.ppf(q) - expected).abs() <= 1.0e-9 * expected.abs());
            }
        }
        for shape in [0.5, 1.0, 1.5, 2.0, 20.0] {
            let distribution = TukeyLambda::new(shape);
            let bound = 1.0 / shape;
            assert_eq!(distribution.ppf(0.0), -bound);
            assert_eq!(distribution.ppf(1.0), bound);
            assert_eq!(distribution.cdf(-bound), 0.0);
            assert_eq!(distribution.cdf(bound), 1.0);
            assert_eq!(distribution.logpdf(bound), f64::NEG_INFINITY);
            assert_eq!(distribution.logpdf(-bound), f64::NEG_INFINITY);
        }
        assert!(TukeyLambda::new(f64::NAN).cdf(0.0).is_nan());
        assert!(TukeyLambda::new(f64::INFINITY).logpdf(0.0).is_nan());
        assert!(TukeyLambda::new(0.0).ppf(f64::NAN).is_nan());
    }

    #[test]
    fn tukey_lambda_fit_uses_likelihood_for_heavy_tails_and_constant_samples() {
        let data = [-10.0, -3.0, -0.5, 0.0, 1.0, 2.0, 4.0, 8.0, 32.0, 100.0];
        let fitted = TukeyLambda::try_fit(&data).expect("heavy-tail shape MLE");
        assert!(fitted.lam > -1.5 && fitted.lam < -1.0);
        // The pinned SciPy API reports symmetry center/skew as zero even
        // when these heavy-tail moments do not exist mathematically.
        assert_eq!(fitted.mean(), 0.0);
        assert_eq!(fitted.skewness(), 0.0);
        let likelihood = |distribution: &TukeyLambda, values: &[f64]| {
            values.iter().map(|&x| distribution.logpdf(x)).sum::<f64>()
        };
        let optimum = likelihood(&fitted, &data);
        for shape in [-2.0, -1.0, -0.49, 0.0, fitted.lam - 0.01, fitted.lam + 0.01] {
            assert!(optimum > likelihood(&TukeyLambda::new(shape), &data));
        }

        // Location and scale stay fixed. Zero sample variance therefore does
        // not imply a degenerate fitting problem when the observation is nonzero.
        let constant = [2.0, 2.0, 2.0];
        let fitted = TukeyLambda::try_fit(&constant).expect("nonzero constant MLE");
        assert!(fitted.lam > 0.1 && fitted.lam < 0.12);
        assert!(likelihood(&fitted, &constant) > likelihood(&TukeyLambda::new(0.0), &constant));

        let extreme = [-1.0e200, 1.0, 1.0e200];
        let fitted = TukeyLambda::try_fit(&extreme).expect("overflowing sample moments");
        assert!(fitted.lam < -1.0);
        assert!(likelihood(&fitted, &extreme).is_finite());
    }

    #[test]
    fn tukey_lambda_fit_resolves_large_positive_shapes_and_fixed_shape_models() {
        // Independent inverse-transform construction at lambda=20. The fit
        // uses the likelihood, with its shape unrestricted by a variance range.
        let shape = 20.0_f64;
        let data: Vec<_> = (0..40)
            .map(|i| {
                let q = (i as f64 + 0.5) / 40.0;
                (q.powf(shape) - (1.0 - q).powf(shape)) / shape
            })
            .collect();
        let fitted = TukeyLambda::try_fit(&data).expect("concentrated shape MLE");
        assert!(fitted.lam > 20.0 && fitted.lam < 20.5);
        let likelihood = |shape: f64| {
            data.iter()
                .map(|&x| TukeyLambda::new(shape).logpdf(x))
                .sum::<f64>()
        };
        assert!(likelihood(fitted.lam) > likelihood(20.0));
        assert!(likelihood(fitted.lam) > likelihood(fitted.lam - 0.01));
        assert!(likelihood(fitted.lam) > likelihood(fitted.lam + 0.01));

        let fixed = fit_mle(
            &data,
            &[MleParameter::Fixed(20.0)],
            |p| Some(TukeyLambda::new(p[0])),
            MleOptions::default(),
        )
        .expect("explicit fixed-shape likelihood");
        assert_eq!(fixed.parameters, [20.0]);
        assert_eq!(fixed.iterations, 0);
        assert!(fixed.negative_log_likelihood.is_finite());
    }

    #[test]
    fn tukey_lambda_fit_rejects_unattained_and_unbounded_likelihoods() {
        for data in [
            &[0.0, 0.0][..],
            &[-1.0, 1.0],
            &[-0.9, 0.9],
            &[-0.5, 0.5],
            &[-0.1, 0.0, 0.1],
        ] {
            assert!(
                matches!(TukeyLambda::try_fit(data), Err(FitError::NonConvergent(_))),
                "an optimizer stop must not certify a boundary maximum: {data:?}"
            );
        }
        // A bounded family can also have a true interior optimum.
        let fitted = TukeyLambda::try_fit(&[-0.1, 0.1]).expect("interior bounded optimum");
        assert!(fitted.lam > 3.7 && fitted.lam < 3.8);
        assert!(fitted.logpdf(0.1) > 0.0);

        let maximum = 0.45_f64;
        let adjacent = maximum.next_down();
        assert_eq!(1.0 / (1.0 / maximum), adjacent);
        assert!(matches!(
            TukeyLambda::try_fit(&[maximum, adjacent, 0.0]),
            Err(FitError::NonConvergent(_))
        ));

        assert!(matches!(
            TukeyLambda::try_fit(&[]),
            Err(FitError::InsufficientData { .. })
        ));
        assert!(matches!(
            TukeyLambda::try_fit(&[0.0, f64::NAN]),
            Err(FitError::UnsupportedData(_))
        ));
        assert!(matches!(
            TukeyLambda::try_fit(&[f64::NEG_INFINITY, 1.0]),
            Err(FitError::UnsupportedData(_))
        ));
    }
}

#[cfg(test)]
mod kappa4_tests {
    use crate::{ContinuousDistribution, Kappa4};

    #[test]
    fn kappa4_density_preserves_zero_shapes_and_logistic_tails() {
        // Direct 100-digit evaluations of the density formula, including
        // nonzero shapes whose reciprocal-power evaluation loses digits.
        for (h, k, x, expected) in [
            (-0.7, 0.2, -0.9, -1.659_805_789_458_733),
            (0.4, -0.3, 0.7, -1.183_196_383_374_905_6),
            (1.0e-12, 1.0e-12, 2.0, -2.135_335_283_236_216),
            (-1.0e-12, -1.0e-12, -2.0, -5.389_056_098_921_518),
        ] {
            let actual = Kappa4::new(h, k).logpdf(x);
            assert!(
                (actual - expected).abs() < 1.0e-14,
                "{actual} vs {expected}"
            );
        }
        for shape in [-1.0e-20, -1.0e-12, 0.0, 1.0e-12, 1.0e-20] {
            for x in [-4.0_f64, -1.0, 0.0, 2.0, 20.0] {
                let expected = -x - (-x).exp();
                for (h, k) in [(shape, 0.0), (0.0, shape), (shape, shape)] {
                    let density = Kappa4::new(h, k).logpdf(x);
                    assert!(
                        (density - expected).abs() <= 1.0e-8 * (1.0 + expected.abs()),
                        "h={h}, k={k}, x={x}: {density} versus Gumbel {expected}"
                    );
                }
            }
        }
        for x in [-1.0e300_f64, -1000.0, -40.0, 0.0, 40.0, 1000.0, 1.0e300] {
            let expected = -x.abs() - 2.0 * (-x.abs()).exp().ln_1p();
            assert_eq!(Kappa4::new(-1.0, 0.0).logpdf(x), expected);
        }
        assert!(Kappa4::new(f64::NAN, 0.0).logpdf(0.0).is_nan());
        assert!(Kappa4::new(0.0, f64::INFINITY).logpdf(0.0).is_nan());
        assert!(Kappa4::new(0.0, 0.0).logpdf(f64::NAN).is_nan());
        for x in [f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(Kappa4::new(-1.0, 0.0).logpdf(x), f64::NEG_INFINITY);
        }
        let x = -9.999_999_999_999_998e307;
        assert_eq!(Kappa4::new(0.0, -1.0e-308).logpdf(x), f64::NEG_INFINITY);
        let rescued = Kappa4::new(-100.0, -1.0e-308).logpdf(x);
        let expected = -3.563_818_828_100_899e307;
        assert!(rescued.is_finite() && (rescued / expected - 1.0).abs() < 1.0e-14);
    }

    #[test]
    fn kappa4_density_includes_finite_and_singular_support_endpoints() {
        let uniform = Kappa4::new(1.0, 1.0);
        for x in [0.0, 0.25, 0.75, 1.0] {
            assert_eq!(uniform.logpdf(x), 0.0);
            assert_eq!(uniform.pdf(x), 1.0);
        }
        for x in [-0.1, 1.1] {
            assert_eq!(uniform.logpdf(x), f64::NEG_INFINITY);
            assert_eq!(uniform.pdf(x), 0.0);
        }
        // At x=1/k with h<0,k<0 the density exponent is 1/(h*k)-1.
        assert_eq!(Kappa4::new(-1.0, -0.5).pdf(-2.0), 0.0);
        let finite = Kappa4::new(-2.0, -0.5).logpdf(-2.0);
        assert!((finite + 1.5 * 2.0_f64.ln()).abs() < 1.0e-15);
        assert_eq!(Kappa4::new(-3.0, -0.5).pdf(-2.0), f64::INFINITY);
        assert_eq!(Kappa4::new(0.0, 0.5).pdf(2.0), 0.0);
        assert_eq!(Kappa4::new(0.0, 1.0).pdf(1.0), 1.0);
        assert_eq!(Kappa4::new(0.0, 2.0).pdf(0.5), f64::INFINITY);
        assert_eq!(Kappa4::new(1.0, 0.0).pdf(0.0), 1.0);
    }
}

#[cfg(test)]
mod noncentral_t_pearson3_tests {
    use super::{noncentral_t_log_density, pearson3_log_density};
    use crate::{ContinuousDistribution, FitError, NoncentralT, Pearson3, StudentT};

    #[test]
    fn noncentral_t_density_matches_scipy_across_heavy_tails_and_normal_limit() {
        // scipy.stats.nct.logpdf, SciPy 1.17.1; fixed location and unit scale.
        for (df, nc, x, expected) in [
            (0.2, 1.3, -100.0, -9.874_971_608_632_3),
            (0.2, 1.3, 0.2, -2.037_458_193_088_332),
            (0.8, 1.3, 10_000.0, -16.860_784_226_058_602),
            (1.5, -0.9, -5.0, -3.629_651_116_391_840_6),
            (7.0, 2.0, 1.0, -1.423_811_295_467_756_4),
            (7.0, 2.0, 10.0, -7.548_720_762_013_509),
            (50.0, 3.0, -2.0, -13.026_231_569_693_28),
            (100_000.0, 2.0, 3.0, -1.418_948_533_182_094),
        ] {
            let actual = noncentral_t_log_density(df, nc, x);
            assert!(
                (actual - expected).abs() < 2.0e-10,
                "nct(df={df}, nc={nc}).logpdf({x})={actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn noncentral_t_density_preserves_symmetry_and_representable_extreme_logs() {
        for df in [0.2, 0.8, 7.0, 100_000.0] {
            for x in [-1.0e200, -2.0, 0.0, 1.0, 1.0e200] {
                let central = StudentT::new(df).logpdf(x);
                assert_eq!(noncentral_t_log_density(df, 0.0, x), central);
                assert_eq!(
                    noncentral_t_log_density(df, 1.3, x),
                    noncentral_t_log_density(df, -1.3, -x)
                );
            }
            assert_eq!(
                noncentral_t_log_density(df, 1.3, 0.0),
                StudentT::new(df).logpdf(0.0) - 0.5 * 1.3 * 1.3
            );
        }
        let distribution = NoncentralT::new(0.8, 1.3);
        assert!(distribution.logpdf(1.0e200).is_finite());
        assert_eq!(distribution.pdf(1.0e200), 0.0);
        assert_eq!(distribution.logpdf(f64::INFINITY), f64::NEG_INFINITY);
        assert!(distribution.logpdf(f64::NAN).is_nan());
    }

    #[test]
    fn noncentral_t_density_avoids_large_peak_cancellation() {
        // At nc=x=sqrt(df), the limiting variance is 1+nc^2/(2*df)=1.5.
        // These finite-df corrections are far below floating-point precision.
        let expected = -0.5 * (3.0 * std::f64::consts::PI).ln();
        for (df, nc) in [(1.0e20, 1.0e10), (1.0e24, 1.0e12)] {
            let actual = noncentral_t_log_density(df, nc, nc);
            assert!(
                (actual - expected).abs() < 2.0e-12,
                "df={df}, nc={nc}: {actual}"
            );
        }
        // A large noncentrality also requires a rigorous tail bound that
        // remains meaningful when the unscaled slope is extremely small.
        let nc = 1.0e100_f64;
        let expected = -nc.ln() + 0.5 * (2.0 / std::f64::consts::PI).ln() - 0.5;
        let actual = noncentral_t_log_density(1.0, nc, nc);
        assert!((actual - expected).abs() < 2.0e-12, "large nc: {actual}");
    }

    #[test]
    fn pearson3_density_matches_scipy_and_resolves_small_skew() {
        // scipy.stats.pearson3.logpdf, SciPy 1.17.1.
        for (skew, x, expected) in [
            (0.02, -0.4, -0.995_152_820_537_194_7),
            (0.02, 0.0, -0.918_946_866_523_336_7),
            (0.02, 5.0, -13.066_095_336_393_781),
            (0.5, -0.4, -0.904_553_923_991_678),
            (0.5, 1.0, -1.576_992_919_411_14),
            (1.0, 0.0, -0.939_729_205_308_438_2),
            (1.0, 5.0, -7.181_440_299_822_334),
            (-1.5, -0.4, -1.294_628_416_635_984_3),
            (-1.5, 1.0, -0.710_251_792_092_836_6),
        ] {
            let actual = pearson3_log_density(skew, x);
            assert!(
                (actual - expected).abs() < 2.0e-10,
                "pearson3(skew={skew}).logpdf({x})={actual}, expected {expected}"
            );
        }
        // At zero, logpdf=-log(2*pi)/2-R(4/skew^2). The leading
        // Stirling remainder is skew^2/48; higher terms are below one ulp.
        let skew = 1.0e-4;
        let expected = -0.5 * std::f64::consts::TAU.ln() - skew * skew / 48.0;
        assert!((pearson3_log_density(skew, 0.0) - expected).abs() < 3.0e-16);
        assert!(Pearson3::new(0.02).pdf(0.0).is_finite());
    }

    #[test]
    fn pearson3_density_respects_oriented_support_and_boundary_shapes() {
        for skew in [0.5, 1.0, 2.0, 3.0] {
            let endpoint = -2.0 / skew;
            for x in [endpoint - 1.0, endpoint, 0.0, 10.0] {
                assert_eq!(
                    pearson3_log_density(skew, x),
                    pearson3_log_density(-skew, -x)
                );
            }
            assert_eq!(
                pearson3_log_density(skew, endpoint - 1.0),
                f64::NEG_INFINITY
            );
        }
        assert_eq!(pearson3_log_density(2.0, -1.0), 0.0);
        assert_eq!(pearson3_log_density(-2.0, 1.0), 0.0);
        assert_eq!(pearson3_log_density(3.0, -2.0 / 3.0), f64::INFINITY);
        assert_eq!(pearson3_log_density(1.0, -2.0), f64::NEG_INFINITY);
    }

    #[test]
    fn pearson3_density_resolves_adjacent_support_distances() {
        let endpoint = -100.0_f64;
        let first = f64::from_bits(endpoint.to_bits() - 1);
        let second = f64::from_bits(endpoint.to_bits() - 2);
        let first_log = pearson3_log_density(0.02, first);
        let second_log = pearson3_log_density(0.02, second);
        assert!(first_log.is_finite() && second_log.is_finite());
        // The transformed gamma coordinates differ by exactly a factor
        // of two. Their density ratio removes the gamma normalization.
        let expected = 9_999.0 * std::f64::consts::LN_2 - 100.0 * (second - first);
        assert!((second_log - first_log - expected).abs() < 1.0e-9);
        assert_eq!(first_log, pearson3_log_density(-0.02, -first));
        assert_eq!(second_log, pearson3_log_density(-0.02, -second));
    }

    #[test]
    fn noncentral_t_fit_supports_two_observation_likelihoods() {
        let sample = [-10.0, 10.0];
        let fitted = NoncentralT::try_fit(&sample).expect("two distinct observations admit an MLE");
        assert!(fitted.df > 0.0 && fitted.df < 2.0);
        let likelihood = |df, nc| {
            let candidate = NoncentralT::new(df, nc);
            sample.iter().map(|&x| candidate.logpdf(x)).sum::<f64>()
        };
        let best = likelihood(fitted.df, fitted.nc);
        assert!(best > likelihood(fitted.df * 0.95, fitted.nc));
        assert!(best > likelihood(fitted.df * 1.05, fitted.nc));
        assert!(best > likelihood(fitted.df, fitted.nc - 0.05));
        assert!(best > likelihood(fitted.df, fitted.nc + 0.05));
        assert!(matches!(
            NoncentralT::try_fit(&[1.0]),
            Err(FitError::InsufficientData { .. })
        ));
    }

    #[test]
    fn new_shape_fits_reject_invalid_or_unbounded_likelihoods() {
        fn check_invalid_sample<T>(fit: impl Fn(&[f64]) -> Result<T, FitError>) {
            assert!(matches!(fit(&[]), Err(FitError::InsufficientData { .. })));
            assert!(matches!(
                fit(&[0.0, f64::NAN, 1.0]),
                Err(FitError::UnsupportedData(_))
            ));
            assert!(matches!(
                fit(&[2.0, 2.0, 2.0]),
                Err(FitError::NonConvergent(_))
            ));
        }
        check_invalid_sample(NoncentralT::try_fit);
        check_invalid_sample(Pearson3::try_fit);
        for sample in [[-0.5, 0.0, 2.0], [-2.0, 0.0, 0.5]] {
            assert!(matches!(
                Pearson3::try_fit(&sample),
                Err(FitError::NonConvergent(_))
            ));
        }
    }
}

#[cfg(test)]
mod normal_fit_tests {
    use super::normal_fit_moments;
    use crate::{ContinuousDistribution, FitError, Normal};

    #[test]
    fn normal_fit_preserves_finite_scales_when_variance_cannot_be_represented() {
        for scale in [1.0e200, 1.0e-200, 1.0e-310, f64::from_bits(1)] {
            let data = [-scale, scale];
            let fitted = Normal::try_fit(&data).unwrap();
            assert_eq!(fitted.loc, 0.0);
            assert_eq!(fitted.scale, scale);
            assert_eq!(fitted.std(), scale);
            assert!((fitted.entropy() - Normal::standard().entropy() - scale.ln()).abs() < 2.0e-13);
        }
        let fitted = Normal::try_fit(&[1.0e308, 1.0e308]).unwrap();
        assert_eq!(fitted.loc, 1.0e308);
        assert_eq!(fitted.scale, 0.0);
        let fitted = Normal::try_fit(&[-f64::MAX, f64::MAX]).unwrap();
        assert_eq!(fitted.loc, 0.0);
        assert_eq!(fitted.scale, f64::MAX);
    }

    #[test]
    fn normal_fit_mean_keeps_small_observations_between_cancelling_large_values() {
        let data = [1.0e308, 1.0e308, 1.0, -1.0e308, -1.0e308];
        let fitted = Normal::try_fit(&data).unwrap();
        assert_eq!(fitted.loc, 0.2);
        assert!(fitted.scale.is_finite());

        let tiny = f64::from_bits(1);
        let data = [
            1.0e308, 1.0e308, -1.0e308, -1.0e308, tiny, tiny, tiny, tiny, tiny,
        ];
        let fitted = Normal::try_fit(&data).unwrap();
        assert_eq!(fitted.loc, tiny);
        assert!(fitted.scale.is_finite());
    }

    #[test]
    fn normal_fit_retains_ordinary_arithmetic_and_rounded_location_centering() {
        let ordinary = [-2.5_f64, -0.3, 0.2, 1.7, 2.9, 3.2, 5.4];
        let origin = 2.0_f64.powi(40);
        let near_constant = [origin, origin, origin.next_up()];
        for data in [&ordinary[..], &near_constant[..]] {
            for ddof in [0, 1] {
                let loc = data.iter().sum::<f64>() / data.len() as f64;
                let scale = (data.iter().map(|x| (x - loc).powi(2)).sum::<f64>()
                    / (data.len() - ddof) as f64)
                    .sqrt();
                let fitted = normal_fit_moments(data, ddof);
                assert_eq!(fitted.loc.to_bits(), loc.to_bits());
                assert_eq!(fitted.scale.to_bits(), scale.to_bits());
            }
        }

        // The exact mean is origin + step/3, which rounds to origin. Match
        // SciPy's variance about that returned location, not the unrounded
        // mean: one residual is step, so sigma = step/sqrt(n - ddof).
        let origin = 2.0_f64.powi(1023);
        let step = origin.next_up() - origin;
        let data = [origin, origin, origin.next_up()];
        for ddof in [0, 1] {
            let fitted = normal_fit_moments(&data, ddof);
            assert_eq!(fitted.loc, origin);
            let expected = step / ((data.len() - ddof) as f64).sqrt();
            assert!((fitted.scale / expected - 1.0).abs() < 4.0e-16);
        }
    }

    #[test]
    fn normal_fit_rejects_unrepresentable_scales_without_changing_invalid_data_errors() {
        assert!(matches!(
            Normal::try_fit(&[]),
            Err(FitError::InsufficientData { .. })
        ));
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                Normal::try_fit(&[0.0, invalid]),
                Err(FitError::UnsupportedData(_))
            ));
        }
        let minimum = f64::from_bits(1);
        assert_eq!(Normal::try_fit(&[minimum, 0.0]).unwrap().scale, minimum);
        let too_small = [minimum, 0.0, 0.0, 0.0, 0.0];
        assert!(matches!(
            Normal::try_fit(&too_small),
            Err(FitError::NonConvergent(_))
        ));
        assert!(matches!(
            Normal::try_fit_for_goodness_of_fit(&[-f64::MAX, f64::MAX]),
            Err(FitError::NonConvergent(_))
        ));
        let constant = Normal::try_fit(&[42.0]).unwrap();
        assert_eq!(constant.loc, 42.0);
        assert_eq!(constant.scale, 0.0);
    }

    #[test]
    fn normal_fitted_likelihood_and_tails_survive_overflowed_differences() {
        let fitted = Normal::try_fit(&[-f64::MAX, f64::MAX, f64::MAX]).unwrap();
        let standard = Normal::standard();
        let z = -std::f64::consts::SQRT_2;
        assert!((-f64::MAX - fitted.loc).is_infinite());
        assert!((fitted.logpdf(-f64::MAX) + fitted.scale.ln() - standard.logpdf(z)).abs() < 2e-13);
        assert!((fitted.cdf(-f64::MAX) - standard.cdf(z)).abs() < 2e-15);
        assert!((fitted.sf(-f64::MAX) - standard.sf(z)).abs() < 2e-15);
        assert!((fitted.logcdf(-f64::MAX) - standard.logcdf(z)).abs() < 2e-14);
        assert!((fitted.logsf(-f64::MAX) - standard.logsf(z)).abs() < 2e-14);
        assert!(fitted.pdf(-f64::MAX) > 0.0);
        assert!((fitted.pdf(-f64::MAX) * fitted.scale - standard.pdf(z)).abs() < 2e-14);

        let tiny = Normal {
            loc: 0.0,
            scale: f64::from_bits(1),
        };
        let expected = (standard.logpdf(37.0) - tiny.scale.ln()).exp();
        assert!((tiny.pdf(37.0 * tiny.scale) / expected - 1.0).abs() < 2e-13);
    }
}

#[cfg(test)]
mod interval_likelihood_tests {
    use super::*;
    use crate::{GammaDist, Normal, with_stats_runtime_mode};

    #[test]
    fn normal_intervals_keep_mass_when_both_tail_logs_round_equal() {
        let normal = Normal {
            loc: 0.0,
            scale: 1.0,
        };
        for width in [1.0e-20, 1.0e-300, 1.0e-310] {
            assert_eq!(normal.logcdf(0.0), normal.logcdf(width));
            assert_eq!(normal.logsf(0.0), normal.logsf(width));
            let actual = interval_log_probability(&normal, 0.0, width);
            // The density differs from phi(0) by O(width^2), below any f64
            // correction in these intervals. The probability itself can
            // underflow, but its logarithm is still representable.
            let expected = width.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
            assert!(actual.is_finite(), "width={width:e}");
            assert!(
                (actual - expected).abs() < 2.0e-12,
                "{actual} vs {expected}"
            );
        }
    }

    #[test]
    fn narrow_normal_intervals_fit_in_both_tails_and_at_extreme_scale() {
        for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
            for (lower, upper, scale) in [
                (-40.0_f64, -40.0 + 1.0e-12, 1.0),
                (-8.0, -8.0 + 1.0e-13, 1.0),
                (8.0, 8.0 + 1.0e-13, 1.0),
                (40.0, 40.0 + 1.0e-12, 1.0),
                (0.0, 1.0, 1.0e300),
            ] {
                let normal = Normal { loc: 0.0, scale };
                let width = upper - lower;
                // Midpoint integration error is O((width/scale)^2),
                // negligible here even for the far-tail observations.
                let expected = -(width.ln() + normal.logpdf(width.mul_add(0.5, lower)));
                let data = CensoredData::interval_censored(&[lower], &[upper]).unwrap();
                let fitted = with_stats_runtime_mode(mode, || {
                    fit_mle_censored(
                        &data,
                        &[MleParameter::Fixed(0.0), MleParameter::Fixed(scale)],
                        |p| {
                            Some(Normal {
                                loc: p[0],
                                scale: p[1],
                            })
                        },
                        MleOptions::default(),
                    )
                })
                .unwrap();
                assert!(
                    (fitted.negative_log_likelihood - expected).abs() < 2.0e-10,
                    "[{lower}, {upper}], scale={scale}: {} vs {expected}",
                    fitted.negative_log_likelihood
                );
            }
        }
    }

    #[test]
    fn narrow_interval_fit_recovers_normal_location_and_scale() {
        let lower = [-2.0, -1.0, 0.5, 1.0, 3.0];
        let upper = lower.map(|x| x + 1.0e-10);
        let data = CensoredData::interval_censored(&lower, &upper).unwrap();
        let fitted = fit_mle_censored(
            &data,
            &[MleParameter::Free(0.0), MleParameter::Positive(1.0)],
            |p| {
                Some(Normal {
                    loc: p[0],
                    scale: p[1],
                })
            },
            MleOptions::default(),
        )
        .unwrap();
        let expected_loc = 0.3 + 0.5e-10;
        let expected_scale = (lower.iter().map(|x| (x - 0.3).powi(2)).sum::<f64>() / 5.0).sqrt();
        assert!((fitted.distribution.loc - expected_loc).abs() < 2.0e-7);
        assert!((fitted.distribution.scale - expected_scale).abs() < 2.0e-7);
        assert!(fitted.iterations > 0);
        let reference = Normal {
            loc: expected_loc,
            scale: expected_scale,
        };
        let expected_nll = -lower
            .iter()
            .zip(&upper)
            .map(|(&lo, &hi)| {
                let width = hi - lo;
                reference.logpdf(width.mul_add(0.5, lo)) + width.ln()
            })
            .sum::<f64>();
        assert!((fitted.negative_log_likelihood - expected_nll).abs() < 1.0e-9);
    }

    #[test]
    fn exponential_intervals_preserve_support_and_analytic_probability() {
        let exponential = GammaDist { a: 1.0, scale: 2.0 };
        for (lower, upper) in [(8.0_f64, 8.0 + 1.0e-13), (2000.0, 2000.0 + 1.0e-11)] {
            let expected = -lower / 2.0 + (-(-(upper - lower) / 2.0).exp_m1()).ln();
            let actual = interval_log_probability(&exponential, lower, upper);
            assert!(
                (actual - expected).abs() < 2.0e-10,
                "{actual} vs {expected}"
            );
        }
        for lower in [-1.0e-20, -f64::from_bits(1)] {
            assert_eq!(
                interval_log_probability(&exponential, lower, 0.0),
                f64::NEG_INFINITY
            );
        }
        let at_boundary = interval_log_probability(&exponential, 0.0, 1.0e-300);
        assert!((at_boundary - (0.5e-300_f64).ln()).abs() < 2.0e-12);
    }

    struct InvalidModel {
        log_density: f64,
        decreasing_cdf: bool,
    }

    impl ContinuousDistribution for InvalidModel {
        fn pdf(&self, _: f64) -> f64 {
            self.log_density.exp()
        }
        fn logpdf(&self, x: f64) -> f64 {
            if self.log_density == f64::INFINITY && x <= 0.75 {
                // The midpoint is valid, but quadrature must reject a model
                // that fails at other interior evaluation points.
                0.0
            } else {
                self.log_density
            }
        }
        fn cdf(&self, x: f64) -> f64 {
            self.logcdf(x).exp()
        }
        fn logcdf(&self, x: f64) -> f64 {
            if self.decreasing_cdf {
                -2.0 - x
            } else {
                -std::f64::consts::LN_2
            }
        }
        fn logsf(&self, _: f64) -> f64 {
            -std::f64::consts::LN_2
        }
        fn ppf(&self, q: f64) -> f64 {
            q
        }
        fn mean(&self) -> f64 {
            0.5
        }
        fn var(&self) -> f64 {
            1.0 / 12.0
        }
    }

    #[test]
    fn density_fallback_does_not_repair_invalid_models() {
        let decreasing = InvalidModel {
            log_density: 0.0,
            decreasing_cdf: true,
        };
        assert!(interval_log_probability(&decreasing, 0.0, 1.0).is_nan());
        for log_density in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1000.0] {
            let invalid = InvalidModel {
                log_density,
                decreasing_cdf: false,
            };
            assert!(density_interval_log_probability(&invalid, 0.0, 1.0).is_none());
            assert_eq!(
                interval_log_probability(&invalid, 0.0, 1.0),
                f64::NEG_INFINITY
            );
        }
    }
}

#[cfg(test)]
mod location_scale_fit_tests {
    use super::*;
    use crate::{Landau, Trapezoid, Triangular};
    use std::f64::consts::LN_2;

    #[test]
    fn triangular_mle_fits_boundary_and_interior_likelihoods() {
        let sample = [0.0, 0.0, 1.0];
        let fitted = Triangular::try_fit(&sample).unwrap();
        // The decreasing triangle has left=mode=0. Its endpoint score
        // 1/(right-1) - 4/right vanishes at right=4/3.
        assert_eq!(fitted.left, 0.0);
        assert_eq!(fitted.mode, 0.0);
        assert!((fitted.right - 4.0 / 3.0).abs() < 1.0e-7);
        assert!(
            (sample.iter().map(|&x| fitted.logpdf(x)).sum::<f64>() - (27.0_f64 / 32.0).ln()).abs()
                < 1.0e-12
        );
        assert_eq!(Triangular::fit(&sample), fitted);

        let data = [0.0, 0.4, 0.5, 0.5, 0.5, 0.6, 1.0];
        let fit = Triangular::try_fit(&data).unwrap();
        // At the symmetric maximum, mode=0.5 and the distance A from mode
        // to either endpoint solves 3.5*A^2 - 2.7*A + 0.275 = 0.
        let extent = (2.7 + 3.44_f64.sqrt()) / 7.0;
        assert!((fit.mode - 0.5).abs() < 1.0e-7);
        assert!((fit.left - (0.5 - extent)).abs() < 1.0e-7);
        assert!((fit.right - (0.5 + extent)).abs() < 1.0e-7);
        assert!(data.iter().all(|&x| fit.logpdf(x).is_finite()));
    }

    #[test]
    fn triangular_mle_preserves_observed_endpoint_after_affine_rounding() {
        // This is the range from the seeded increasing-triangle oracle case.
        // Reconstructing maximum as minimum + (maximum - minimum) rounds down
        // by one ULP, excluding the observation from an increasing triangle.
        let minimum = -2.960_537_850_911_542_f64;
        let maximum = 3.998_636_101_402_573_8_f64;
        assert!(minimum + (maximum - minimum) < maximum);
        let data = [minimum, maximum, maximum];
        let fitted = Triangular::try_fit(&data).unwrap();
        assert_eq!(fitted.right, maximum);
        assert_eq!(fitted.mode, maximum);
        assert!(data.iter().all(|&x| fitted.logpdf(x).is_finite()));
    }

    #[test]
    fn triangular_mle_is_affine_equivariant_at_extreme_scales() {
        let data = [0.0, 0.4, 0.5, 0.5, 0.5, 0.6, 1.0];
        let reference = Triangular::try_fit(&data).unwrap();
        for scale in [1.0e-200_f64, 1.0e200] {
            let offset = 8.0 * scale;
            let transformed: Vec<_> = data.iter().map(|&x| scale.mul_add(x, offset)).collect();
            let fitted = Triangular::try_fit(&transformed).unwrap();
            for (got, expected) in [
                (fitted.left, reference.left),
                (fitted.mode, reference.mode),
                (fitted.right, reference.right),
            ] {
                assert!(((got - offset) / scale - expected).abs() < 1.0e-5);
            }
            assert!(transformed.iter().all(|&x| fitted.logpdf(x).is_finite()));
        }
    }

    #[test]
    fn triangular_log_density_preserves_small_and_large_scales() {
        for scale in [1.0e-200, 1.0e200] {
            let distribution = Triangular::new(0.0, scale, 2.0 * scale);
            assert!((distribution.logpdf(0.5 * scale) + scale.ln() + LN_2).abs() < 1.0e-12);
            assert!((distribution.pdf(0.5 * scale) * scale - 0.5).abs() < 1.0e-14);
            assert!((distribution.logpdf(scale) + scale.ln()).abs() < 1.0e-12);
            assert_eq!(distribution.logpdf(0.0), f64::NEG_INFINITY);
            assert_eq!(distribution.logpdf(2.0 * scale), f64::NEG_INFINITY);
        }
        assert_eq!(Triangular::new(0.0, 0.0, 1.0).logpdf(0.0), LN_2);
        assert_eq!(Triangular::new(0.0, 1.0, 1.0).logpdf(1.0), LN_2);
        assert!(Triangular::new(0.0, 0.5, 1.0).logpdf(f64::NAN).is_nan());
    }

    #[test]
    fn triangular_mle_validates_samples_and_hardened_budget() {
        use crate::{with_hardened_stats_caps, with_stats_runtime_mode};

        assert!(matches!(
            Triangular::try_fit(&[]),
            Err(FitError::InsufficientData { .. })
        ));
        assert!(matches!(
            Triangular::try_fit(&[1.0; 3]),
            Err(FitError::NonConvergent(_))
        ));
        assert!(matches!(
            Triangular::try_fit(&[0.0, 1.0, f64::NAN]),
            Err(FitError::UnsupportedData(_))
        ));
        with_stats_runtime_mode(RuntimeMode::Hardened, || {
            with_hardened_stats_caps(2, 2, || {
                assert!(matches!(
                    Triangular::try_fit(&[0.0, 1.0, 2.0]),
                    Err(FitError::ResourceExhausted { .. })
                ));
            });
        });
    }

    #[test]
    fn landau_mle_rejects_undefined_and_unbounded_samples() {
        assert!(matches!(
            Landau::try_fit(&[]),
            Err(FitError::InsufficientData { .. })
        ));
        assert!(matches!(
            Landau::try_fit(&[0.0, f64::NAN]),
            Err(FitError::UnsupportedData(_))
        ));
        for sample in [&[2.0, 2.0][..], &[0.0, 0.0, 1.0][..]] {
            assert!(matches!(
                Landau::try_fit(sample),
                Err(FitError::NonConvergent(_))
            ));
        }
    }

    #[test]
    fn trapezoid_mle_includes_uniform_support_boundary() {
        let fitted = Trapezoid::try_fit(&[0.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(fitted.c, 0.0);
        assert_eq!(fitted.d, 1.0);
        assert_eq!(fitted.loc, 0.0);
        assert_eq!(fitted.scale, 1.0);
        assert_eq!(fitted.logpdf(0.0), 0.0);
        assert_eq!(fitted.logpdf(1.0), 0.0);
    }

    #[test]
    fn trapezoid_log_likelihood_survives_density_overflow_and_underflow() {
        let tiny = Trapezoid::new(0.25, 0.75, 0.0, 1.0e-310);
        assert!(tiny.pdf(0.5e-310).is_infinite());
        let expected = (4.0_f64 / 3.0).ln() - tiny.scale.ln();
        assert!((tiny.logpdf(0.5e-310) - expected).abs() < 1.0e-12);

        let huge = Trapezoid::new(0.5, 0.5, 0.0, 1.0e308);
        assert_eq!(huge.pdf(1.0e-100), 0.0);
        let expected = 4.0_f64.ln() + 1.0e-100_f64.ln() - 2.0 * huge.scale.ln();
        assert!((huge.logpdf(1.0e-100) - expected).abs() < 1.0e-12);
        let uniform = Trapezoid::new(0.0, 1.0, 0.0, 1.0e308);
        assert_eq!(uniform.logpdf(-1.0e-100), f64::NEG_INFINITY);
        assert!(uniform.logpdf(f64::NAN).is_nan());
    }
}

#[cfg(test)]
mod shape_likelihood_regressions {
    use super::*;
    use crate::{ExponPow, VonMises};

    #[test]
    fn von_mises_ratio_complement_resolves_concentrated_limits() {
        // 70-digit modified-Bessel references. Directly subtracting I1/I0
        // from one loses significant digits and eventually returns zero.
        for (kappa, expected) in [
            (50.0, 0.010_051_032_621_502_247),
            (100.0, 0.005_012_626_994_831_235),
            (1_000.0, 0.000_500_125_125_195_719_8),
            (1.0e16, 5.0e-17),
        ] {
            let actual = von_mises_ratio_complement(kappa);
            assert!((actual / expected - 1.0).abs() <= 3.0 * f64::EPSILON);
        }
    }

    #[test]
    fn likelihood_fits_reject_unattained_maxima() {
        assert!(matches!(
            ExponPow::try_fit(&[1.0, 1.0]),
            Err(FitError::NonConvergent(_))
        ));
        assert!(matches!(
            VonMises::try_fit(&[0.5, 0.5]),
            Err(FitError::NonConvergent(_))
        ));
        // A constant ExponPow sample away from one does have a finite MLE.
        let fitted = ExponPow::try_fit(&[2.0, 2.0]).unwrap();
        assert!((fitted.b - 0.464_629_057_768_808_2).abs() < 1.0e-14);
    }
}
