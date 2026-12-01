#![forbid(unsafe_code)]

//! Dense and sparse trust-region least-squares algorithms behind `least_squares`.
//!
//! The Trust Region Reflective algorithm (`method = Trf`) follows
//! SciPy's `scipy/optimize/_lsq/trf.py` with the helpers of `_lsq/common.py` and the robust
//! losses of `_lsq/least_squares.py` (Branch, Coleman & Li, SIAM J. Sci. Comput. 21(1), 1999),
//! with two subproblem solvers: Moré's algorithm on one SVD per outer iteration
//! (`Exact`), or an iterative LSMR direction and two-dimensional trust-region
//! minimization (`Lsmr`). The latter avoids a full Jacobian factorization.
//!
//! Bounds are handled by the Coleman–Li scaling `v`, a step that is reflected off the first
//! bound it hits, and a choice among the scaled trust-region step, its reflection and the
//! scaled gradient, as in SciPy. Without bounds the plain trust-region step is taken.
//! `method = Dogbox` uses Powell's dogleg path inside rectangular trust regions, intersected
//! with the original bounds, with active variables excluded from the Gauss–Newton solve.

use crate::curvefit::{LeastSquaresCallback, LeastSquaresIteration, LeastSquaresLoss};
use crate::lsq_matrix::LeastSquaresMatrix;
use crate::trf_lsmr::{self, TrustRegionSolver};
use crate::types::OptError;
use fsci_runtime::RuntimeMode;

const EPS: f64 = f64::EPSILON;

/// SciPy's `loss` names; `f_scale` is applied by [`Loss::rho`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossKind {
    Linear,
    SoftL1,
    Huber,
    Cauchy,
    Arctan,
}

pub(crate) struct Loss {
    pub kind: LossKind,
    pub f_scale: f64,
}

impl Loss {
    /// `construct_loss_function(...)(f)`: `rho[k][i]` for k = 0, 1, 2 (value, first and second
    /// derivative in z = (f/f_scale)²), scaled back by `f_scale`.
    /// `(ρ(z), ρ'(z), ρ''(z))` of the unscaled loss (SciPy's `huber`, `soft_l1`, ...).
    fn raw(&self, z: f64) -> (f64, f64, f64) {
        match self.kind {
            LossKind::Linear => (z, 1.0, 0.0),
            LossKind::Huber => {
                if z <= 1.0 {
                    (z, 1.0, 0.0)
                } else {
                    (2.0 * z.sqrt() - 1.0, z.powf(-0.5), -0.5 * z.powf(-1.5))
                }
            }
            LossKind::SoftL1 => {
                let t = 1.0 + z;
                let root = t.sqrt();
                // Rationalize sqrt(1 + z) - 1 around zero. Distinct residuals
                // can round to the same nonzero cost even before subtraction
                // loses the entire result.
                let value = if z <= 1.0 {
                    z * (2.0 / (root + 1.0))
                } else {
                    2.0 * (root - 1.0)
                };
                (value, t.powf(-0.5), -0.5 * t.powf(-1.5))
            }
            LossKind::Cauchy => {
                let t = 1.0 + z;
                (z.ln_1p(), 1.0 / t, -1.0 / (t * t))
            }
            LossKind::Arctan => {
                let t = 1.0 + z * z;
                (z.atan(), 1.0 / t, -2.0 * z / (t * t))
            }
        }
    }

    fn rho(&self, f: &[f64]) -> [Vec<f64>; 3] {
        let m = f.len();
        let fs2 = self.f_scale * self.f_scale;
        let mut rho = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
        for (i, &fi) in f.iter().enumerate() {
            let (r0, r1, r2) = self.raw((fi / self.f_scale).powi(2));
            rho[0][i] = r0 * fs2;
            rho[1][i] = r1;
            rho[2][i] = r2 / fs2;
        }
        rho
    }

    /// `loss_function(f, cost_only=True)`: ½·f_scale²·Σρ(z), in SciPy's order.
    fn cost(&self, f: &[f64]) -> f64 {
        let raw: f64 = f
            .iter()
            .map(|fi| self.raw((fi / self.f_scale).powi(2)).0)
            .sum();
        self.checked_cost(f, 0.5 * (self.f_scale * self.f_scale) * raw)
    }

    /// Preserve the ordinary-range arithmetic, including the different sum order
    /// used on the first iteration. Recompute in physical units when an
    /// intermediate loses the residual's scale.
    fn checked_cost(&self, f: &[f64], ordinary: f64) -> f64 {
        let fs2 = self.f_scale * self.f_scale;
        let use_ordinary = ordinary.is_finite()
            && fs2.is_normal()
            && f.iter().all(|&value| {
                let z = (value / self.f_scale).powi(2);
                z.is_finite() && (value == 0.0 || z.is_normal())
            });
        if use_ordinary {
            ordinary
        } else {
            f.iter().map(|&value| self.stable_cost(value)).sum()
        }
    }

    /// Half the scaled loss of one residual. Ratios are at most one, and the
    /// half is applied before multiplication so a representable cost does not
    /// require a representable residual square or f_scale square.
    fn stable_cost(&self, value: f64) -> f64 {
        let magnitude = value.abs();
        let scale = self.f_scale;
        if magnitude <= scale {
            let ratio = magnitude / scale;
            let z = ratio * ratio;
            let factor = match self.kind {
                LossKind::Linear | LossKind::Huber => 0.5,
                LossKind::SoftL1 => 1.0 / (1.0 + (1.0 + z).sqrt()),
                LossKind::Cauchy if z != 0.0 => 0.5 * (z.ln_1p() / z),
                LossKind::Arctan if z != 0.0 => 0.5 * (z.atan() / z),
                LossKind::Cauchy | LossKind::Arctan => 0.5,
            };
            return (factor * magnitude) * magnitude;
        }
        let ratio = scale / magnitude;
        let z = ratio * ratio;
        match self.kind {
            LossKind::Linear => (0.5 * magnitude) * magnitude,
            LossKind::Huber => scale * (magnitude - 0.5 * scale),
            LossKind::SoftL1 => (magnitude * ((1.0 + z).sqrt() - ratio)) * scale,
            LossKind::Cauchy => {
                let log_ratio = if ratio.is_normal() {
                    -ratio.ln()
                } else {
                    // A subnormal quotient loses significant digits before the
                    // logarithm even when it has not rounded all the way to zero.
                    magnitude.ln() - scale.ln()
                };
                scale * (scale * (log_ratio + 0.5 * z.ln_1p()))
            }
            LossKind::Arctan => scale * (scale * (0.5 * (std::f64::consts::FRAC_PI_2 - z.atan()))),
        }
    }

    /// The norm whose square is twice the cost, without squaring physical
    /// residual or loss-scale units. Covariance needs this quantity even when
    /// the stored cost underflows. This only evaluates built-in losses, so it
    /// never calls a user loss callback after the solver has stopped.
    pub(super) fn residual_norm(&self, f: &[f64]) -> f64 {
        f.iter().fold(0.0_f64, |norm, &value| {
            let magnitude = value.abs();
            let scale = self.f_scale;
            let root_loss = if self.kind == LossKind::Linear {
                magnitude
            } else if magnitude <= scale {
                let z = (magnitude / scale).powi(2);
                let factor = match self.kind {
                    LossKind::Linear | LossKind::Huber => 1.0,
                    LossKind::SoftL1 => 2.0 / (1.0 + (1.0 + z).sqrt()),
                    LossKind::Cauchy if z != 0.0 => z.ln_1p() / z,
                    LossKind::Arctan if z != 0.0 => z.atan() / z,
                    LossKind::Cauchy | LossKind::Arctan => 1.0,
                };
                magnitude * factor.sqrt()
            } else {
                let ratio = scale / magnitude;
                let z = ratio * ratio;
                match self.kind {
                    LossKind::Linear => magnitude,
                    LossKind::Huber => scale.sqrt() * magnitude.sqrt() * (2.0 - ratio).sqrt(),
                    LossKind::SoftL1 => {
                        scale.sqrt() * magnitude.sqrt() * (2.0 * ((1.0 + z).sqrt() - ratio)).sqrt()
                    }
                    LossKind::Cauchy => {
                        let log_ratio = if ratio.is_normal() {
                            -ratio.ln()
                        } else {
                            magnitude.ln() - scale.ln()
                        };
                        scale * (2.0 * log_ratio + z.ln_1p()).sqrt()
                    }
                    LossKind::Arctan => scale * (std::f64::consts::FRAC_PI_2 - z.atan()).sqrt(),
                }
            };
            norm.hypot(root_loss)
        })
    }

    /// Effective residual and Jacobian row factor. Computing the loss score
    /// directly avoids losing rho' to underflow before multiplication by f;
    /// dimensionless curvature avoids rho'' / f_scale² and its 0*infinity cases.
    fn linearized(&self, value: f64, first: f64, second: f64) -> (f64, f64) {
        let mut curvature = first + 2.0 * second * value * value;
        if curvature < EPS {
            curvature = EPS;
        }
        let row_scale = curvature.sqrt();
        let residual = value * (first / row_scale);
        let exact_zero_second = self.kind == LossKind::Linear
            || (self.kind == LossKind::Huber && value.abs() <= self.f_scale)
            || (self.kind == LossKind::Arctan && value == 0.0);
        if (self.f_scale * self.f_scale).is_normal()
            && first.is_normal()
            && (second.is_normal() || (second == 0.0 && exact_zero_second))
            && row_scale.is_finite()
            && residual.is_finite()
        {
            return (row_scale, residual);
        }

        let magnitude = value.abs();
        let scale = self.f_scale;
        let (score, curvature) = if magnitude <= scale {
            let ratio = magnitude / scale;
            let z = ratio * ratio;
            match self.kind {
                LossKind::Linear | LossKind::Huber => (value, 1.0),
                LossKind::SoftL1 => {
                    let root = (1.0 + z).sqrt();
                    (value / root, 1.0 / (root * root * root))
                }
                LossKind::Cauchy => (value / (1.0 + z), (1.0 - z) / (1.0 + z).powi(2)),
                LossKind::Arctan => {
                    let zz = z * z;
                    (value / (1.0 + zz), (1.0 - 3.0 * zz) / (1.0 + zz).powi(2))
                }
            }
        } else {
            let ratio = scale / magnitude;
            let z = ratio * ratio;
            let (score, curvature) = match self.kind {
                LossKind::Linear => (magnitude, 1.0),
                LossKind::Huber => (scale, 0.0),
                LossKind::SoftL1 => {
                    let root = (1.0 + z).sqrt();
                    (scale / root, (ratio / root).powi(3))
                }
                LossKind::Cauchy => (scale * (ratio / (1.0 + z)), 0.0),
                LossKind::Arctan => (((scale * ratio) * ratio) * ratio / (1.0 + z * z), 0.0),
            };
            (score.copysign(value), curvature)
        };
        let row_scale = curvature.max(EPS).sqrt();
        (row_scale, score / row_scale)
    }
}

/// Keep the built-in arithmetic (including its scale-aware fallbacks) separate
/// from arbitrary user losses, whose values and derivatives must be validated.
pub(crate) enum LossFunction {
    Builtin(Loss),
    Custom {
        callback: LeastSquaresLoss,
        f_scale: f64,
    },
}

impl LossFunction {
    fn rho(&self, f: &[f64]) -> Result<[Vec<f64>; 3], OptError> {
        let (callback, f_scale) = match self {
            Self::Builtin(loss) => return Ok(loss.rho(f)),
            Self::Custom { callback, f_scale } => (callback, f_scale),
        };
        let z: Vec<f64> = f.iter().map(|value| (value / f_scale).powi(2)).collect();
        if z.iter()
            .zip(f)
            .any(|(&z, &value)| !z.is_finite() || (z == 0.0 && value != 0.0))
        {
            // Unlike the named losses, an arbitrary callback has no known
            // asymptotic form. Do not silently pass a rounded zero or infinity
            // that changes the objective into a different fitting problem.
            return Err(OptError::NonFiniteInput {
                detail: String::from(
                    "custom loss requires representable squared residuals divided by f_scale squared",
                ),
            });
        }
        let mut rho = callback.evaluate(&z)?;
        let fs2 = f_scale * f_scale;
        for i in 0..f.len() {
            let value = rho[0][i] * fs2;
            rho[0][i] = if fs2.is_normal() && value.is_finite() {
                value
            } else {
                (rho[0][i] * f_scale) * f_scale
            };
        }
        // Keep custom second derivatives in z coordinates. Dividing rho''
        // by f_scale² and multiplying it by f² later can erase a finite
        // curvature; rho'' * z evaluates the same quantity without that loss.
        if rho.iter().flatten().any(|value| !value.is_finite()) {
            return Err(OptError::NonFiniteInput {
                detail: String::from(
                    "f_scale produced nonfinite custom loss values or derivatives",
                ),
            });
        }
        Ok(rho)
    }

    fn initial_cost(&self, f: &[f64], rho: &[Vec<f64>; 3]) -> f64 {
        match self {
            Self::Builtin(loss) => loss.checked_cost(f, 0.5 * rho[0].iter().sum::<f64>()),
            Self::Custom { .. } => Self::custom_cost(&rho[0]),
        }
    }

    fn custom_cost(values: &[f64]) -> f64 {
        let ordinary = 0.5 * values.iter().sum::<f64>();
        if ordinary.is_finite() {
            ordinary
        } else {
            // A finite cost need not have a representable unhalved sum.
            values.iter().map(|value| 0.5 * value).sum()
        }
    }

    fn cost(&self, f: &[f64]) -> Result<f64, OptError> {
        match self {
            Self::Builtin(loss) => Ok(loss.cost(f)),
            Self::Custom { .. } => Ok(Self::custom_cost(&self.rho(f)?[0])),
        }
    }

    fn linearized(&self, value: f64, first: f64, second: f64) -> Result<(f64, f64), OptError> {
        match self {
            Self::Builtin(loss) => Ok(loss.linearized(value, first, second)),
            Self::Custom { f_scale, .. } => {
                // Match SciPy's robust Gauss-Newton model: cap nonpositive
                // curvature at epsilon, while retaining the exact loss score.
                let z = (value / f_scale).powi(2);
                let mut curvature = first + 2.0 * (second * z);
                if !curvature.is_finite() {
                    // The doubled term can overflow before cancellation with
                    // rho'. Fuse only this fallback to retain ordinary rounding.
                    curvature = 2.0_f64.mul_add(second * z, first);
                }
                let row_scale = curvature.max(EPS).sqrt();
                let mut residual = value * (first / row_scale);
                if !residual.is_finite() || (residual == 0.0 && value != 0.0 && first != 0.0) {
                    residual = (value * first) / row_scale;
                }
                if !curvature.is_finite() || !row_scale.is_finite() || !residual.is_finite() {
                    return Err(OptError::NonFiniteInput {
                        detail: String::from("custom loss produced a nonfinite local model"),
                    });
                }
                Ok((row_scale, residual))
            }
        }
    }
}

/// `x_scale`: fixed positive scales, or SciPy's `'jac'` (inverse column norms of J, never
/// decreasing across iterations).
#[derive(Debug, Clone, PartialEq)]
pub enum XScale {
    /// Positive finite characteristic scales, one per parameter.
    Fixed(Vec<f64>),
    /// Adapt scales using inverse column norms of the Jacobian.
    Jac,
}

/// What the trust-region solvers return (SciPy's `OptimizeResult` fields).
pub(crate) struct TrfOutcome {
    pub x: Vec<f64>,
    pub cost: f64,
    pub fun: Vec<f64>,
    pub jac: LeastSquaresMatrix,
    pub grad: Vec<f64>,
    pub optimality: f64,
    pub active_mask: Vec<i8>,
    pub nfev: usize,
    pub njev: usize,
    pub nit: usize,
    /// -2 callback stop, 0 max_nfev, 1 gtol, 2 ftol, 3 xtol, 4 ftol and xtol.
    pub status: i32,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    let squared = dot(a, a);
    if squared.is_normal() {
        squared.sqrt()
    } else {
        a.iter().fold(0.0_f64, |value, &entry| value.hypot(entry))
    }
}

/// Half the sum of residual squares. Preserve the ordinary sum order, but do
/// not lose a representable objective to an intermediate overflow or underflow.
pub(super) fn linear_cost(residuals: &[f64]) -> f64 {
    let ordinary = 0.5 * dot(residuals, residuals);
    if ordinary.is_normal() || residuals.iter().all(|value| *value == 0.0) {
        ordinary
    } else {
        // Individual squares can round to zero even when their half-sum is
        // representable. The norm retains those contributions before the final
        // multiplication rounds the objective to its result precision.
        let norm = residuals
            .iter()
            .fold(0.0_f64, |norm, &value| norm.hypot(value));
        (0.5 * norm) * norm
    }
}

/// numpy's `norm(a, ord=inf)`: one NaN entry makes it NaN. `f64::max` would drop the NaN, and
/// `g_norm < gtol` would then report convergence on a NaN gradient (frankenscipy-qdb8s).
fn norm_inf(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, v| {
        if m.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            m.max(v.abs())
        }
    })
}

/// The matrix the dense subproblem factors held a NaN or an infinity. SciPy's `trf` passes it to
/// `scipy.linalg.svd`, whose `check_finite` raises `ValueError: array must not contain infs or
/// NaNs` at exactly this point, after the gtol and max_nfev exits have been tested.
pub(crate) struct NonFiniteJacobian;

fn all_finite(m: &[Vec<f64>]) -> bool {
    m.iter().flatten().all(|v| v.is_finite())
}

fn dense_exact_jacobian(j: &LeastSquaresMatrix) -> Result<&[Vec<f64>], fsci_sparse::SparseError> {
    j.as_dense()
        .ok_or_else(|| fsci_sparse::SparseError::Unsupported {
            feature: String::from("the exact trust-region solver requires a dense Jacobian"),
        })
}

/// `Jᵀ·f`.
fn compute_grad(j: &LeastSquaresMatrix, f: &[f64]) -> fsci_sparse::SparseResult<Vec<f64>> {
    j.transpose_product(f).map_err(|error| match error {
        fsci_sparse::SparseError::NonFiniteInput { .. } if !j.all_finite() => {
            // Preserve the SciPy-compatible error for an invalid numerical
            // Jacobian; finite entries with overflowing products retain the
            // more specific arithmetic error from the shared matrix wrapper.
            fsci_sparse::SparseError::NonFiniteInput {
                message: String::from("array must not contain infs or NaNs"),
            }
        }
        error => error,
    })
}

/// `compute_jac_scale`: `(scale, scale_inv)` with `scale_inv` the column norms of J.
fn compute_jac_scale(
    j: &LeastSquaresMatrix,
    scale_inv_old: Option<&[f64]>,
) -> fsci_sparse::SparseResult<(Vec<f64>, Vec<f64>)> {
    let mut scale_inv = j.column_norms()?;
    match scale_inv_old {
        None => {
            for s in &mut scale_inv {
                if *s == 0.0 {
                    *s = 1.0;
                }
            }
        }
        Some(old) => {
            for (s, &o) in scale_inv.iter_mut().zip(old) {
                *s = s.max(o);
            }
        }
    }
    let scale: Vec<f64> = scale_inv.iter().map(|s| 1.0 / s).collect();
    if scale
        .iter()
        .zip(&scale_inv)
        .any(|(&s, &inverse)| !s.is_finite() || s <= 0.0 || !inverse.is_finite() || inverse <= 0.0)
    {
        return Err(fsci_sparse::SparseError::NonFiniteInput {
            message: String::from("least-squares Jacobian scaling is not representable"),
        });
    }
    Ok((scale, scale_inv))
}

/// `scale_for_robust_loss_function`: rows of J and entries of f scaled in place.
fn scale_for_robust_loss(
    j: &mut LeastSquaresMatrix,
    f: &mut [f64],
    rho: &[Vec<f64>; 3],
    loss: &LossFunction,
) -> Result<(), OptError> {
    let mut row_scale = Vec::with_capacity(f.len());
    for (i, fi) in f.iter_mut().enumerate() {
        let (js, residual) = loss.linearized(*fi, rho[1][i], rho[2][i])?;
        *fi = residual;
        row_scale.push(js);
    }
    j.scale_rows(&row_scale);
    if matches!(loss, LossFunction::Custom { .. }) && !j.all_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("custom loss produced a nonfinite scaled Jacobian"),
        });
    }
    Ok(())
}

/// Thin SVD `J = U·diag(s)·Vᵀ` (singular values descending) by one-sided Jacobi. Returns
/// `(U` as k columns of length m, `s`, `V` as k columns of length n`)`, k = min(m, n).
#[allow(clippy::type_complexity)]
pub(super) fn svd_thin(j: &[Vec<f64>], n: usize) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let m = j.len();
    let transposed = m < n;
    // Keep the data in its original units: dividing the whole matrix by its largest
    // element could erase a small, orthogonal column. The Jacobi angle below instead
    // uses normalized columns and pairwise norms, never their unscaled squares.
    // Columns of the matrix whose columns are orthogonalized: J (m ≥ n) or Jᵀ (m < n).
    let (rows, cols) = if transposed { (n, m) } else { (m, n) };
    let mut a: Vec<Vec<f64>> = (0..cols)
        .map(|c| {
            (0..rows)
                .map(|r| if transposed { j[c][r] } else { j[r][c] })
                .collect()
        })
        .collect();
    let mut v: Vec<Vec<f64>> = (0..cols)
        .map(|c| (0..cols).map(|r| if r == c { 1.0 } else { 0.0 }).collect())
        .collect();
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let norm_p = a[p].iter().fold(0.0_f64, |s, &x| s.hypot(x));
                let norm_q = a[q].iter().fold(0.0_f64, |s, &x| s.hypot(x));
                if norm_p == 0.0 || norm_q == 0.0 {
                    continue;
                }
                let correlation: f64 = a[p]
                    .iter()
                    .zip(&a[q])
                    .map(|(&x, &y)| (x / norm_p) * (y / norm_q))
                    .sum();
                if correlation.abs() <= EPS {
                    continue;
                }
                // Compute the Jacobi angle without forming a huge zeta or zeta².
                // Pairwise scaling also preserves rotations involving a very small
                // column beside a large one, whose squared norm could underflow.
                let pair_scale = norm_p.max(norm_q);
                let ap = norm_p / pair_scale;
                let aq = norm_q / pair_scale;
                let gamma = correlation * ap * aq;
                let half_gap = 0.5 * (aq * aq - ap * ap);
                let t = if half_gap == 0.0 {
                    1.0
                } else {
                    gamma / (half_gap + half_gap.hypot(gamma).copysign(half_gap))
                };
                if t == 0.0 {
                    continue;
                }
                rotated = true;
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for k in 0..rows {
                    let (ap, aq) = (a[p][k], a[q][k]);
                    a[p][k] = c * ap - s * aq;
                    a[q][k] = s * ap + c * aq;
                }
                for k in 0..cols {
                    let (vp, vq) = (v[p][k], v[q][k]);
                    v[p][k] = c * vp - s * vq;
                    v[q][k] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut order: Vec<usize> = (0..cols).collect();
    let sv: Vec<f64> = a
        .iter()
        .map(|col| col.iter().fold(0.0_f64, |s, &x| s.hypot(x)))
        .collect();
    order.sort_by(|&x, &y| sv[y].total_cmp(&sv[x]));
    let k = m.min(n);
    let mut left = Vec::with_capacity(k);
    let mut s = Vec::with_capacity(k);
    let mut right = Vec::with_capacity(k);
    for &idx in order.iter().take(k) {
        let sigma = sv[idx];
        let unit: Vec<f64> = if sigma > 0.0 {
            a[idx].iter().map(|x| x / sigma).collect()
        } else {
            vec![0.0; rows]
        };
        s.push(sigma);
        if transposed {
            // Jᵀ = Ũ·S·Ṽᵀ ⇒ J = Ṽ·S·Ũᵀ.
            left.push(v[idx].clone());
            right.push(unit);
        } else {
            left.push(unit);
            right.push(v[idx].clone());
        }
    }
    (left, s, right)
}

/// `intersect_trust_region`: the two t with ‖x + t·s‖ = Δ, ascending.
fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> (f64, f64) {
    let a = dot(s, s);
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    if t1 < t2 { (t1, t2) } else { (t2, t1) }
}

/// `solve_lsq_trust_region` (Moré's method on the SVD): returns `(p, alpha)`.
#[allow(clippy::too_many_arguments)]
fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    v: &[Vec<f64>],
    delta: f64,
    initial_alpha: f64,
) -> (Vec<f64>, f64) {
    const RTOL: f64 = 0.01;
    const MAX_ITER: usize = 10;
    let suf: Vec<f64> = s.iter().zip(uf).map(|(a, b)| a * b).collect();
    let v_dot = |w: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (col, &wk) in v.iter().zip(w) {
            for (o, &c) in out.iter_mut().zip(col) {
                *o += c * wk;
            }
        }
        out
    };
    let phi_and_newton_ratio = |alpha: f64| -> (f64, f64) {
        let denom: Vec<f64> = s.iter().map(|si| si * si + alpha).collect();
        let coefficients: Vec<f64> = suf.iter().zip(&denom).map(|(a, b)| a / b).collect();
        let p_norm = norm(&coefficients);
        let phi = p_norm - delta;
        let mut ordinary_powers = true;
        let derivative_sum = suf
            .iter()
            .zip(&denom)
            .map(|(a, d)| {
                let square = a * a;
                let cube = d * d * d;
                ordinary_powers &= (square.is_normal() || *a == 0.0) && cube.is_normal();
                square / cube
            })
            .sum::<f64>();
        let phi_prime = -derivative_sum / p_norm;
        let ratio = if ordinary_powers && phi_prime.is_normal() {
            phi / phi_prime
        } else {
            // With w_i = s_i*Uf_i/(s_i² + alpha),
            // phi' = -||w|| * sum((w_i/||w||)²/(s_i² + alpha)).
            // The norm below keeps those squares scaled; divide twice instead
            // of squaring it. This retains the Newton correction even when
            // the original fourth/sixth powers, or phi' itself, cannot fit.
            let derivative_norm = norm(
                &coefficients
                    .iter()
                    .zip(&denom)
                    .map(|(value, denominator)| (value / p_norm) / denominator.sqrt())
                    .collect::<Vec<_>>(),
            );
            -((phi / p_norm) / derivative_norm) / derivative_norm
        };
        (phi, ratio)
    };
    let bracket_alpha = |lower: f64, upper: f64| {
        let product = lower * upper;
        let geometric_mean = if product.is_normal() || lower == 0.0 {
            product.sqrt()
        } else {
            // Both endpoints can be finite while their product overflows or
            // underflows. Their geometric mean remains inside the bracket.
            lower.sqrt() * upper.sqrt()
        };
        (0.001 * upper).max(geometric_mean)
    };

    let full_rank = if m >= n {
        let threshold = EPS * m as f64 * s[0];
        s[s.len() - 1] > threshold
    } else {
        false
    };
    if full_rank {
        let p: Vec<f64> = v_dot(&uf.iter().zip(s).map(|(u, si)| u / si).collect::<Vec<_>>())
            .into_iter()
            .map(|x| -x)
            .collect();
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        -phi_and_newton_ratio(0.0).1
    } else {
        0.0
    };
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        bracket_alpha(alpha_lower, alpha_upper)
    } else {
        initial_alpha
    };
    for _ in 0..MAX_ITER {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = bracket_alpha(alpha_lower, alpha_upper);
        }
        let (phi, ratio) = phi_and_newton_ratio(alpha);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < RTOL * delta {
            break;
        }
    }
    let w: Vec<f64> = suf
        .iter()
        .zip(s)
        .map(|(a, si)| a / (si * si + alpha))
        .collect();
    let mut p: Vec<f64> = v_dot(&w).into_iter().map(|x| -x).collect();
    let scale = delta / norm(&p);
    for x in &mut p {
        *x *= scale;
    }
    (p, alpha)
}

/// `update_tr_radius`: `(Δ_new, ratio)`.
fn update_tr_radius(
    delta: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == actual_reduction && actual_reduction == 0.0 {
        1.0
    } else {
        0.0
    };
    let delta = if ratio < 0.25 {
        0.25 * step_norm
    } else if ratio > 0.75 && bound_hit {
        delta * 2.0
    } else {
        delta
    };
    (delta, ratio)
}

/// A descent ray with finite, dimensionless components. Positive rescaling
/// preserves the ray and its constrained quadratic minimizer, but avoids
/// forming J*g and ||g||²: those can overflow even when J, g, the objective
/// and every candidate step are finite. Use the largest component rather
/// than ||g|| so normalization itself does not require a representable norm.
pub(crate) fn normalized_descent(g: &[f64]) -> fsci_sparse::SparseResult<Vec<f64>> {
    if g.iter().any(|value| !value.is_finite()) {
        return Err(fsci_sparse::SparseError::NonFiniteInput {
            message: String::from("least-squares descent gradient contains NaN or infinity"),
        });
    }
    let magnitude = g
        .iter()
        .fold(0.0_f64, |maximum, value| maximum.max(value.abs()));
    if magnitude == 0.0 {
        return Ok(g.iter().map(|value| -value).collect());
    }
    Ok(g.iter().map(|value| -value / magnitude).collect())
}

/// `build_quadratic_1d`: coefficients of q(t) = a·t² + b·t (+ c with `s0`).
pub(crate) fn build_quadratic_1d(
    j: &LeastSquaresMatrix,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
    s0: Option<&[f64]>,
) -> fsci_sparse::SparseResult<(f64, f64, f64)> {
    let v = j.product(s)?;
    let mut a = dot(&v, &v);
    if let Some(d) = diag {
        a += s
            .iter()
            .zip(d)
            .zip(s)
            .map(|((x, y), z)| x * y * z)
            .sum::<f64>();
    }
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0) = s0 {
        let u = j.product(s0)?;
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        if let Some(d) = diag {
            b += s0
                .iter()
                .zip(d)
                .zip(s)
                .map(|((x, y), z)| x * y * z)
                .sum::<f64>();
            c += 0.5
                * s0.iter()
                    .zip(d)
                    .zip(s0)
                    .map(|((x, y), z)| x * y * z)
                    .sum::<f64>();
        }
    }
    Ok((a, b, c))
}

/// `minimize_quadratic_1d` on `[lb, ub]`: `(t, q(t))`.
pub(crate) fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = vec![lb, ub];
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            t.push(extremum);
        }
    }
    let mut best = (t[0], t[0] * (a * t[0] + b) + c);
    for &ti in &t[1..] {
        let y = ti * (a * ti + b) + c;
        if y < best.1 {
            best = (ti, y);
        }
    }
    best
}

/// `evaluate_quadratic`: ½·‖J·s‖² + ½·sᵀ·diag·s + gᵀ·s.
pub(crate) fn evaluate_quadratic(
    j: &LeastSquaresMatrix,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
) -> fsci_sparse::SparseResult<f64> {
    let js = j.product(s)?;
    let mut q = dot(&js, &js);
    if let Some(d) = diag {
        q += s
            .iter()
            .zip(d)
            .zip(s)
            .map(|((x, y), z)| x * y * z)
            .sum::<f64>();
    }
    Ok(0.5 * q + dot(s, g))
}

pub(crate) fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter()
        .zip(lb.iter().zip(ub))
        .all(|(&xi, (&l, &u))| xi >= l && xi <= u)
}

/// `step_size_to_bound`: `(min_step, hits)` with hits ∈ {−1, 0, 1} per coordinate.
pub(crate) fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i8>) {
    let steps: Vec<f64> = x
        .iter()
        .zip(s)
        .zip(lb.iter().zip(ub))
        .map(|((&xi, &si), (&l, &u))| {
            if si == 0.0 {
                f64::INFINITY
            } else {
                ((l - xi) / si).max((u - xi) / si)
            }
        })
        .collect();
    let min_step = steps.iter().copied().fold(f64::INFINITY, f64::min);
    let hits = steps
        .iter()
        .zip(s)
        .map(|(&st, &si)| {
            if st == min_step {
                if si > 0.0 {
                    1
                } else if si < 0.0 {
                    -1
                } else {
                    0
                }
            } else {
                0
            }
        })
        .collect();
    (min_step, hits)
}

/// `find_active_constraints`: −1 at an active lower bound, 1 at an active upper bound.
pub(crate) fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i8> {
    x.iter()
        .zip(lb.iter().zip(ub))
        .map(|(&xi, (&l, &u))| {
            if rtol == 0.0 {
                return if xi >= u {
                    1
                } else if xi <= l {
                    -1
                } else {
                    0
                };
            }
            let lower_dist = xi - l;
            let upper_dist = u - xi;
            let lower_threshold = rtol * l.abs().max(1.0);
            let upper_threshold = rtol * u.abs().max(1.0);
            let mut active = 0;
            if l.is_finite() && lower_dist <= upper_dist.min(lower_threshold) {
                active = -1;
            }
            if u.is_finite() && upper_dist <= lower_dist.min(upper_threshold) {
                active = 1;
            }
            active
        })
        .collect()
}

/// `make_strictly_feasible`.
pub(crate) fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let active = find_active_constraints(x, lb, ub, rstep);
    x.iter()
        .zip(&active)
        .zip(lb.iter().zip(ub))
        .map(|((&xi, &a), (&l, &u))| {
            let mut v = xi;
            if a == -1 {
                v = if rstep == 0.0 {
                    next_toward(l, u)
                } else {
                    l + rstep * l.abs().max(1.0)
                };
            } else if a == 1 {
                v = if rstep == 0.0 {
                    next_toward(u, l)
                } else {
                    u - rstep * u.abs().max(1.0)
                };
            }
            if v.is_finite() && v >= l && v <= u {
                v
            } else if l.is_finite() && u.is_finite() {
                l.midpoint(u)
            } else {
                // A relative nudge can overflow near MAX on a one-sided box.
                // Use the next finite point, or keep the sole feasible float.
                let neighbor = if a == -1 { l.next_up() } else { u.next_down() };
                if neighbor.is_finite() { neighbor } else { xi }
            }
        })
        .collect()
}

/// `np.nextafter(from, to)` for finite `from`.
fn next_toward(from: f64, to: f64) -> f64 {
    if from == to || from.is_nan() || to.is_nan() {
        return from;
    }
    if from == 0.0 {
        return f64::from_bits(1).copysign(to);
    }
    let bits = from.to_bits();
    let up = (to > from) == (from > 0.0);
    f64::from_bits(if up { bits + 1 } else { bits - 1 })
}

/// `CL_scaling_vector`: Coleman–Li `(v, dv)`.
pub(crate) fn cl_scaling_vector(
    x: &[f64],
    g: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut v = vec![1.0; n];
    let mut dv = vec![0.0; n];
    for i in 0..n {
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
    (v, dv)
}

/// `check_termination`.
fn check_termination(
    df: f64,
    f: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<i32> {
    let ftol_satisfied = df < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        (false, false) => None,
    }
}

/// `select_step`: the best of the trust-region step (clipped at the bound and reflected) and
/// the scaled-gradient step. Returns `(step, step_h, predicted_reduction)`.
#[allow(clippy::too_many_arguments)]
fn select_step(
    x: &[f64],
    j_h: &LeastSquaresMatrix,
    diag_h: &[f64],
    g_h: &[f64],
    mut p: Vec<f64>,
    mut p_h: Vec<f64>,
    d: &[f64],
    delta: f64,
    lb: &[f64],
    ub: &[f64],
    theta: f64,
) -> fsci_sparse::SparseResult<(Vec<f64>, Vec<f64>, f64)> {
    let x_plus_p: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    if in_bounds(&x_plus_p, lb, ub) {
        let p_value = evaluate_quadratic(j_h, g_h, &p_h, Some(diag_h))?;
        return Ok((p, p_h, -p_value));
    }
    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for (r, &h) in r_h.iter_mut().zip(&hits) {
        if h != 0 {
            *r = -*r;
        }
    }
    let mut r: Vec<f64> = d.iter().zip(&r_h).map(|(a, b)| a * b).collect();
    for v in &mut p {
        *v *= p_stride;
    }
    for v in &mut p_h {
        *v *= p_stride;
    }
    let x_on_bound: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta);
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);
    let r_stride = to_bound.min(to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let l = (1.0 - theta) * p_stride / r_stride;
        let u = if r_stride == to_bound {
            theta * to_bound
        } else {
            to_tr
        };
        (l, u)
    } else {
        (0.0, -1.0)
    };
    let r_value = if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(j_h, g_h, &r_h, Some(diag_h), Some(&p_h))?;
        let (stride, value) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        for (rh, &ph) in r_h.iter_mut().zip(&p_h) {
            *rh = *rh * stride + ph;
        }
        r = r_h.iter().zip(d).map(|(a, b)| a * b).collect();
        value
    } else {
        f64::INFINITY
    };
    for v in &mut p {
        *v *= theta;
    }
    for v in &mut p_h {
        *v *= theta;
    }
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, Some(diag_h))?;
    let mut ag_h = normalized_descent(g_h)?;
    let mut ag: Vec<f64> = d.iter().zip(&ag_h).map(|(a, b)| a * b).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr {
        theta * to_bound
    } else {
        to_tr
    };
    let (a, b, _) = build_quadratic_1d(j_h, g_h, &ag_h, Some(diag_h), None)?;
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    for v in &mut ag_h {
        *v *= ag_stride;
    }
    for v in &mut ag {
        *v *= ag_stride;
    }
    if p_value < r_value && p_value < ag_value {
        Ok((p, p_h, -p_value))
    } else if r_value < p_value && r_value < ag_value {
        Ok((r, r_h, -r_value))
    } else {
        Ok((ag, ag_h, -ag_value))
    }
}

/// Residuals at `x`.
pub(crate) type ResidualFn<'a, E> = &'a mut dyn FnMut(&[f64]) -> Result<Vec<f64>, E>;
/// Jacobian at `x` (rows = residuals), given the residuals `f` just evaluated there.
pub(crate) type JacobianFn<'a, E> =
    &'a mut dyn FnMut(&[f64], &[f64]) -> Result<LeastSquaresMatrix, E>;

/// `trf`: `fun(x)` evaluates the residuals, `jac(x, f)` the Jacobian (rows = residuals) at the
/// point where `f` was just evaluated. `x0` must already be strictly feasible (SciPy's caller
/// applies `make_strictly_feasible`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn trf<E>(
    fun: ResidualFn<'_, E>,
    jac: JacobianFn<'_, E>,
    x0: &[f64],
    f0: Vec<f64>,
    j0: LeastSquaresMatrix,
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x_scale: &XScale,
    loss: Option<&LossFunction>,
    solver: TrustRegionSolver,
    mode: RuntimeMode,
    callback: Option<&LeastSquaresCallback>,
) -> Result<TrfOutcome, E>
where
    E: From<NonFiniteJacobian> + From<fsci_sparse::SparseError> + From<OptError>,
{
    let bounded =
        lb.iter().any(|v| *v != f64::NEG_INFINITY) || ub.iter().any(|v| *v != f64::INFINITY);
    let n = x0.len();
    let m = f0.len();
    let mut x = x0.to_vec();
    let mut f = f0;
    let mut f_true = f.clone();
    let mut nfev = 1;
    let mut j = j0;
    let mut njev = 1;
    let mut cost = match loss {
        Some(l) => {
            let rho = l.rho(&f)?;
            let c = l.initial_cost(&f, &rho);
            scale_for_robust_loss(&mut j, &mut f, &rho, l)?;
            c
        }
        None => linear_cost(&f),
    };
    if !cost.is_finite() {
        return Err(fsci_sparse::SparseError::NonFiniteInput {
            message: String::from("least-squares objective is not finite at the initial point"),
        }
        .into());
    }
    let mut g = compute_grad(&j, &f)?;
    // A zero-row Jacobian still has n parameter columns. Keep the vector shapes
    // explicit so an empty residual system also works under bounds and Jac scaling.
    g.resize(n, 0.0);
    let jac_scale = matches!(x_scale, XScale::Jac);
    let (mut scale, mut scale_inv) = match x_scale {
        XScale::Jac => compute_jac_scale(&j, None)?,
        XScale::Fixed(s) => (s.clone(), s.iter().map(|v| 1.0 / v).collect()),
    };
    scale.resize(n, 1.0);
    scale_inv.resize(n, 1.0);
    let mut delta = if bounded {
        let (mut v, dv) = cl_scaling_vector(&x, &g, lb, ub);
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        norm(
            &x0.iter()
                .zip(&scale_inv)
                .zip(&v)
                .map(|((a, b), c)| a * b / c.sqrt())
                .collect::<Vec<_>>(),
        )
    } else {
        norm(
            &x0.iter()
                .zip(&scale_inv)
                .map(|(a, b)| a * b)
                .collect::<Vec<_>>(),
        )
    };
    if delta == 0.0 {
        delta = 1.0;
    }
    let max_nfev = max_nfev.unwrap_or(n * 100);
    let mut alpha = 0.0;
    let mut termination_status: Option<i32> = None;
    let mut g_norm;
    let mut nit = 0;

    loop {
        let (mut v, dv) = if bounded {
            cl_scaling_vector(&x, &g, lb, ub)
        } else {
            (vec![1.0; n], vec![0.0; n])
        };
        g_norm = norm_inf(&g.iter().zip(&v).map(|(a, b)| a * b).collect::<Vec<_>>());
        if termination_status != Some(-2) && g_norm < gtol {
            termination_status = Some(1);
        }
        if termination_status.is_some() || nfev == max_nfev {
            break;
        }

        // Scaled variables: d = v^½·scale (bounds) or d = scale.
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        let d: Vec<f64> = if bounded {
            v.iter().zip(&scale).map(|(a, b)| a.sqrt() * b).collect()
        } else {
            scale.clone()
        };
        let diag_h: Vec<f64> = if bounded {
            g.iter()
                .zip(&dv)
                .zip(&scale)
                .map(|((a, b), c)| a * b * c)
                .collect()
        } else {
            vec![0.0; n]
        };
        let g_h: Vec<f64> = d.iter().zip(&g).map(|(a, b)| a * b).collect();
        let j_h = j.scaled_columns(&d);
        let lsmr_model = if let TrustRegionSolver::Lsmr(options) = solver {
            if !j_h.all_finite() || diag_h.iter().any(|value| !value.is_finite()) {
                return Err(NonFiniteJacobian.into());
            }
            Some(trf_lsmr::subspace(
                &j_h, &f, &g_h, &diag_h, delta, bounded, options, mode,
            )?)
        } else {
            None
        };
        let (s, vv, uf) = if lsmr_model.is_some() {
            (Vec::new(), Vec::new(), Vec::new())
        } else if bounded {
            let mut aug = dense_exact_jacobian(&j_h)?.to_vec();
            for (i, dh) in diag_h.iter().enumerate() {
                let mut row = vec![0.0; n];
                row[i] = dh.sqrt();
                aug.push(row);
            }
            if !all_finite(&aug) {
                return Err(NonFiniteJacobian.into());
            }
            let (u, s, vv) = svd_thin(&aug, n);
            let mut f_aug = f.clone();
            f_aug.extend(std::iter::repeat_n(0.0, n));
            let uf: Vec<f64> = u.iter().map(|col| dot(col, &f_aug)).collect();
            (s, vv, uf)
        } else {
            if !j_h.all_finite() {
                return Err(NonFiniteJacobian.into());
            }
            let (u, s, vv) = svd_thin(dense_exact_jacobian(&j_h)?, n);
            let uf: Vec<f64> = u.iter().map(|col| dot(col, &f)).collect();
            (s, vv, uf)
        };
        let theta = if bounded {
            0.995_f64.max(1.0 - g_norm)
        } else {
            0.0
        };

        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new = f.clone();
        let mut cost_new = cost;
        while actual_reduction <= 0.0 && nfev < max_nfev {
            let p_h = if let Some(model) = &lsmr_model {
                model.step(delta)
            } else {
                let (step, new_alpha) = solve_lsq_trust_region(n, m, &uf, &s, &vv, delta, alpha);
                alpha = new_alpha;
                step
            };
            let (step, step_h, predicted_reduction) = if bounded {
                let p: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
                select_step(&x, &j_h, &diag_h, &g_h, p, p_h, &d, delta, lb, ub, theta)?
            } else {
                let predicted = -evaluate_quadratic(&j_h, &g_h, &p_h, None)?;
                let step: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
                (step, p_h, predicted)
            };
            x_new = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            if bounded {
                x_new = make_strictly_feasible(&x_new, lb, ub, 0.0);
            }
            f_new = fun(&x_new)?;
            nfev += 1;
            let step_h_norm = norm(&step_h);
            if f_new.iter().any(|v| !v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = match loss {
                Some(l) => l.cost(&f_new)?,
                None => linear_cost(&f_new),
            };
            if !cost_new.is_finite() {
                delta = 0.25 * step_h_norm;
                continue;
            }
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            let step_norm = norm(&step);
            termination_status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm(&x),
                ratio,
                ftol,
                xtol,
            );
            if termination_status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0.0 {
            x = x_new;
            f = f_new;
            f_true = f.clone();
            cost = cost_new;
            j = jac(&x, &f)?;
            njev += 1;
            if let Some(l) = loss {
                let rho = l.rho(&f)?;
                scale_for_robust_loss(&mut j, &mut f, &rho, l)?;
            }
            g = compute_grad(&j, &f)?;
            if jac_scale {
                let (sc, sci) = compute_jac_scale(&j, Some(&scale_inv))?;
                scale = sc;
                scale_inv = sci;
            }
        }
        nit += 1;
        if let Some(callback) = callback
            && callback
                .call(LeastSquaresIteration {
                    x: &x,
                    fun: &f_true,
                    cost,
                    nit,
                    nfev,
                    njev,
                })
                .is_break()
        {
            // Re-enter only the termination check, which refreshes optimality
            // for the returned iterate without evaluating the model again.
            termination_status = Some(-2);
        }
    }

    let active_mask = if bounded {
        find_active_constraints(&x, lb, ub, xtol)
    } else {
        vec![0; n]
    };
    Ok(TrfOutcome {
        x,
        cost,
        fun: f_true,
        jac: j,
        grad: g,
        optimality: g_norm,
        active_mask,
        nfev,
        njev,
        nit,
        status: termination_status.unwrap_or(0),
    })
}

/// Powell's dogleg step in the intersection of a rectangular trust region and the bounds.
/// The returned signs refer to the original bounds; `trust_hit` concerns the trust region.
#[allow(clippy::too_many_arguments)]
fn rectangular_dogleg(
    x: &[f64],
    newton: &[f64],
    g: &[f64],
    j: &LeastSquaresMatrix,
    quadratic: &mut Option<(f64, f64)>,
    radius: &[f64],
    lb: &[f64],
    ub: &[f64],
) -> fsci_sparse::SparseResult<(Vec<f64>, Vec<i8>, bool)> {
    let n = x.len();
    let lower: Vec<f64> = (0..n).map(|i| (lb[i] - x[i]).max(-radius[i])).collect();
    let upper: Vec<f64> = (0..n).map(|i| (ub[i] - x[i]).min(radius[i])).collect();
    if in_bounds(newton, &lower, &upper) {
        return Ok((newton.to_vec(), vec![0; n], false));
    }

    let anti_gradient = normalized_descent(g)?;
    // A finite Newton step needs no Cauchy model. Its unused J*(-g)
    // product can overflow for a large, but perfectly usable, Jacobian.
    // Cache the model only when needed, including across rejected trials.
    let (a, b) = match *quadratic {
        Some(coefficients) => coefficients,
        None => {
            let (a, b, _) = build_quadratic_1d(j, g, &anti_gradient, None, None)?;
            *quadratic = Some((a, b));
            (a, b)
        }
    };
    let (to_bounds, _) = step_size_to_bound(&vec![0.0; n], &anti_gradient, &lower, &upper);
    let (cauchy_length, _) = minimize_quadratic_1d(a, b, 0.0, to_bounds, 0.0);
    let cauchy: Vec<f64> = anti_gradient.iter().map(|v| cauchy_length * v).collect();
    let difference: Vec<f64> = newton.iter().zip(&cauchy).map(|(a, b)| a - b).collect();
    let (length, hits) = step_size_to_bound(&cauchy, &difference, &lower, &upper);
    let mut bound_hits = vec![0; n];
    let mut trust_hit = false;
    for i in 0..n {
        if hits[i] < 0 {
            if lower[i] == lb[i] - x[i] {
                bound_hits[i] = -1;
            }
            trust_hit |= lower[i] == -radius[i];
        } else if hits[i] > 0 {
            if upper[i] == ub[i] - x[i] {
                bound_hits[i] = 1;
            }
            trust_hit |= upper[i] == radius[i];
        }
    }
    let step = cauchy
        .iter()
        .zip(&difference)
        .map(|(a, b)| a + length * b)
        .collect();
    Ok((step, bound_hits, trust_hit))
}

/// Voglis–Lagaris rectangular trust-region dogleg, as in SciPy's `_lsq/dogbox.py`.
/// The dense Gauss–Newton solve uses the same thin SVD as TRF, including minimum-norm
/// steps for underdetermined or rank-deficient Jacobians. Bounds are reached exactly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dogbox<E>(
    fun: ResidualFn<'_, E>,
    jac: JacobianFn<'_, E>,
    x0: &[f64],
    f0: Vec<f64>,
    j0: LeastSquaresMatrix,
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x_scale: &XScale,
    loss: Option<&LossFunction>,
    solver: TrustRegionSolver,
    mode: RuntimeMode,
    callback: Option<&LeastSquaresCallback>,
) -> Result<TrfOutcome, E>
where
    E: From<NonFiniteJacobian> + From<fsci_sparse::SparseError> + From<OptError>,
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut f = f0;
    let mut f_true = f.clone();
    let mut j = j0;
    let mut nfev = 1;
    let mut njev = 1;
    let mut cost = match loss {
        Some(l) => {
            let rho = l.rho(&f)?;
            let cost = l.initial_cost(&f, &rho);
            scale_for_robust_loss(&mut j, &mut f, &rho, l)?;
            cost
        }
        None => linear_cost(&f),
    };
    if !cost.is_finite() {
        return Err(fsci_sparse::SparseError::NonFiniteInput {
            message: String::from("least-squares objective is not finite at the initial point"),
        }
        .into());
    }
    let mut g = compute_grad(&j, &f)?;
    g.resize(n, 0.0);
    let jac_scale = matches!(x_scale, XScale::Jac);
    let (mut scale, mut scale_inv) = match x_scale {
        XScale::Jac => compute_jac_scale(&j, None)?,
        XScale::Fixed(s) => (s.clone(), s.iter().map(|v| 1.0 / v).collect()),
    };
    scale.resize(n, 1.0);
    scale_inv.resize(n, 1.0);
    let mut delta = norm_inf(
        &x.iter()
            .zip(&scale_inv)
            .map(|(x, s)| x * s)
            .collect::<Vec<_>>(),
    );
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut on_bound: Vec<i8> = (0..n)
        .map(|i| {
            if x[i] == ub[i] {
                1
            } else if x[i] == lb[i] {
                -1
            } else {
                0
            }
        })
        .collect();
    let max_nfev = max_nfev.unwrap_or(n * 100);
    let mut status = None;
    let mut optimality;
    let mut nit = 0;

    loop {
        let free: Vec<usize> = (0..n)
            .filter(|&i| !(f64::from(on_bound[i]) * g[i] < 0.0))
            .collect();
        let g_free: Vec<f64> = free.iter().map(|&i| g[i]).collect();
        optimality = norm_inf(&g_free);
        if status != Some(-2) && optimality < gtol {
            status = Some(1);
        }
        if status.is_some() || nfev >= max_nfev {
            break;
        }

        let j_free = j.select_columns(&free);
        if !j_free.all_finite() {
            return Err(NonFiniteJacobian.into());
        }
        let newton = match solver {
            TrustRegionSolver::Exact | TrustRegionSolver::Auto => {
                let (u, singular, v) = svd_thin(dense_exact_jacobian(&j_free)?, free.len());
                let cutoff = EPS * singular.first().copied().unwrap_or(0.0);
                let mut step = vec![0.0; free.len()];
                for k in 0..singular.len() {
                    if singular[k] > cutoff {
                        let coefficient = -dot(&u[k], &f) / singular[k];
                        for (value, &vk) in step.iter_mut().zip(&v[k]) {
                            *value += coefficient * vk;
                        }
                    }
                }
                step
            }
            TrustRegionSolver::Lsmr(mut options) => {
                let scales: Vec<f64> = free.iter().map(|&i| scale[i]).collect();
                // SciPy's operator keeps all columns and masks the active ones.
                // Retain its default budget even though we store only free columns.
                options.max_iter = options.max_iter.or(Some(j.shape().rows.min(n)));
                trf_lsmr::dogbox_step(&j_free, &f, &scales, options, mode)?
            }
        };
        let mut cauchy_model = None;
        let x_free: Vec<f64> = free.iter().map(|&i| x[i]).collect();
        let lb_free: Vec<f64> = free.iter().map(|&i| lb[i]).collect();
        let ub_free: Vec<f64> = free.iter().map(|&i| ub[i]).collect();
        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new = f_true.clone();
        let mut cost_new = cost;
        let mut hits = vec![0; free.len()];

        while actual_reduction <= 0.0 && nfev < max_nfev {
            let radius: Vec<f64> = free.iter().map(|&i| delta * scale[i]).collect();
            let (step_free, bound_hits, trust_hit) = rectangular_dogleg(
                &x_free,
                &newton,
                &g_free,
                &j_free,
                &mut cauchy_model,
                &radius,
                &lb_free,
                &ub_free,
            )?;
            hits = bound_hits;
            let predicted_reduction = -evaluate_quadratic(&j_free, &g_free, &step_free, None)?;
            let mut step = vec![0.0; n];
            for (&i, &s) in free.iter().zip(&step_free) {
                step[i] = s;
            }
            // A bound displacement can lose the low bits of the endpoint:
            // x + (ub - x) may be strictly inside the box. Evaluate the exact
            // point that will be accepted, so residuals, cost and Jacobian agree.
            x_new.clone_from(&x);
            for (&i, &hit) in free.iter().zip(&hits) {
                x_new[i] = match hit {
                    -1 => lb[i],
                    1 => ub[i],
                    _ => (x[i] + step[i]).clamp(lb[i], ub[i]),
                };
            }
            f_new = fun(&x_new)?;
            nfev += 1;
            let step_h_norm = norm_inf(
                &step
                    .iter()
                    .zip(&scale_inv)
                    .map(|(s, d)| s * d)
                    .collect::<Vec<_>>(),
            );
            if f_new.iter().any(|v| !v.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = match loss {
                Some(l) => l.cost(&f_new)?,
                None => linear_cost(&f_new),
            };
            if !cost_new.is_finite() {
                delta = 0.25 * step_h_norm;
                continue;
            }
            actual_reduction = cost - cost_new;
            let (new_delta, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                trust_hit,
            );
            delta = new_delta;
            status = check_termination(
                actual_reduction,
                cost,
                norm(&step),
                norm(&x),
                ratio,
                ftol,
                xtol,
            );
            if status.is_some() {
                break;
            }
        }

        if actual_reduction > 0.0 {
            for (&i, &hit) in free.iter().zip(&hits) {
                on_bound[i] = hit;
            }
            x = x_new;
            f = f_new;
            f_true = f.clone();
            cost = cost_new;
            j = jac(&x, &f)?;
            njev += 1;
            if let Some(l) = loss {
                scale_for_robust_loss(&mut j, &mut f, &l.rho(&f_true)?, l)?;
            }
            g = compute_grad(&j, &f)?;
            if jac_scale {
                (scale, scale_inv) = compute_jac_scale(&j, Some(&scale_inv))?;
            }
        }
        nit += 1;
        if let Some(callback) = callback
            && callback
                .call(LeastSquaresIteration {
                    x: &x,
                    fun: &f_true,
                    cost,
                    nit,
                    nfev,
                    njev,
                })
                .is_break()
        {
            status = Some(-2);
        }
    }

    Ok(TrfOutcome {
        x,
        cost,
        fun: f_true,
        jac: j,
        grad: g,
        optimality,
        active_mask: on_bound,
        nfev,
        njev,
        nit,
        status: status.unwrap_or(0),
    })
}

#[cfg(test)]
mod tests {
    use super::{Loss, LossFunction, LossKind, XScale, dogbox, svd_thin, trf};
    use crate::{
        LeastSquaresJacobian, LeastSquaresMatrix, LeastSquaresMethod, LeastSquaresOptions,
        OptError, TrustRegionLsmrOptions, TrustRegionSolver, least_squares,
    };
    use fsci_runtime::RuntimeMode;
    use fsci_sparse::{CsrMatrix, DenseLinearOperator, Shape2D};

    #[test]
    fn dogbox_evaluates_the_exact_bound_before_accepting_it() {
        for sign in [-1.0, 1.0] {
            let (lower, upper) = if sign > 0.0 {
                (f64::NEG_INFINITY, 1.0)
            } else {
                (-1.0, f64::INFINITY)
            };
            let residuals = |x: &[f64]| vec![x[0] - 3.0 * sign];
            let fit = crate::least_squares_bounded(
                residuals,
                &[-1e16 * sign],
                &[lower],
                &[upper],
                LeastSquaresOptions {
                    method: Some(LeastSquaresMethod::Dogbox),
                    jac: Some(LeastSquaresJacobian::new(|_| vec![vec![1.0]])),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(fit.success);
            assert_eq!(fit.x, [sign]);
            assert_eq!(fit.active_mask, [sign as i8]);
            assert_eq!(fit.fun, residuals(&fit.x));
            assert_eq!(fit.cost, 2.0);
            assert_eq!(fit.grad, [-2.0 * sign]);
        }
    }

    #[test]
    fn trust_region_norms_preserve_representable_extreme_values() {
        for magnitude in [1e-200, 1e-160, 1.0, 1e160, 1e200] {
            let actual = super::norm(&[3.0 * magnitude, 4.0 * magnitude]);
            assert!(
                (actual / (5.0 * magnitude) - 1.0).abs() < 4.0 * f64::EPSILON,
                "magnitude={magnitude}: {actual}"
            );
        }
        let ordinary = [0.1, 0.2, 0.3];
        assert_eq!(
            super::norm(&ordinary).to_bits(),
            super::dot(&ordinary, &ordinary).sqrt().to_bits()
        );
        assert_eq!(super::norm(&[0.0, -0.0]), 0.0);
    }

    #[test]
    fn exact_trust_region_step_is_invariant_to_residual_units() {
        // The unconstrained step [3, -2] is outside the unit trust region.
        // Scaling both J and f changes the objective's units, not its minimizer.
        let vectors = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        // Independent diagonal secular equation:
        // (3/(1+alpha))² + (0.125/(0.0625+alpha))² = 1.
        let expected = [0.998_171_528_915_490_2, -0.060_445_006_927_891_54];
        for magnitude in [1e-150, 1e-100, 1e-60, 1.0, 1e60, 1e100, 1e150] {
            let (step, alpha) = super::solve_lsq_trust_region(
                2,
                2,
                &[-3.0 * magnitude, 0.5 * magnitude],
                &[magnitude, 0.25 * magnitude],
                &vectors,
                1.0,
                0.0,
            );
            assert!(
                alpha.is_finite() && alpha > 0.0,
                "units={magnitude}: {alpha}"
            );
            assert!((super::norm(&step) - 1.0).abs() < 2e-14);
            for (&actual, &expected) in step.iter().zip(&expected) {
                assert!(
                    actual.is_finite() && (actual - expected).abs() < 5e-9,
                    "units={magnitude}: step={step:?}"
                );
            }
            // KKT stationarity independently rejects the old finite but wrong
            // direction at 1e-60, not just its NaNs at more extreme units.
            let normalized_alpha = alpha / magnitude / magnitude;
            let stationarity = [
                (1.0 + normalized_alpha) * step[0] - 3.0,
                (0.0625 + normalized_alpha) * step[1] + 0.125,
            ];
            assert!(
                super::norm(&stationarity) < 1e-7,
                "units={magnitude}: stationarity={stationarity:?}"
            );
        }
    }

    #[test]
    fn exact_trf_fits_do_not_stall_when_residual_units_change() {
        for magnitude in [1e-150, 1e-100, 1e-60, 1.0, 1e60, 1e100, 1e150] {
            let result = least_squares(
                |x| {
                    assert!(x.iter().all(|value| value.is_finite()));
                    vec![magnitude * (x[0] - 3.0), 0.25 * magnitude * (x[1] + 2.0)]
                },
                &[0.0, 0.0],
                LeastSquaresOptions {
                    method: Some(LeastSquaresMethod::Trf),
                    tr_solver: TrustRegionSolver::Exact,
                    jac: Some(LeastSquaresJacobian::new(move |_| {
                        vec![vec![magnitude, 0.0], vec![0.0, 0.25 * magnitude]]
                    })),
                    // Absolute gradient units vary with magnitude squared.
                    gtol: 0.0,
                    ftol: 1e-12,
                    xtol: 1e-12,
                    max_nfev: Some(20),
                    ..LeastSquaresOptions::default()
                },
            )
            .unwrap_or_else(|error| panic!("units={magnitude}: {error}"));
            assert!(result.success, "units={magnitude}: {result:?}");
            assert!((result.x[0] - 3.0).abs() < 2e-12, "{result:?}");
            assert!((result.x[1] + 2.0).abs() < 2e-12, "{result:?}");
            assert!(result.cost.is_finite());
        }
    }

    #[test]
    fn jacobian_scaling_solves_extreme_units_for_dense_and_sparse_jacobians() {
        for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
            for sparse in [false, true] {
                for solver in [
                    TrustRegionSolver::Auto,
                    TrustRegionSolver::Lsmr(TrustRegionLsmrOptions::default()),
                ] {
                    for magnitude in [1e-200, 1e-160, 1.0, 1e160, 1e200] {
                        let jac = if sparse {
                            LeastSquaresJacobian::new_sparse(move |_| {
                                CsrMatrix::from_components(
                                    Shape2D::new(1, 1),
                                    vec![magnitude],
                                    vec![0],
                                    vec![0, 1],
                                    true,
                                )
                                .unwrap()
                            })
                        } else {
                            LeastSquaresJacobian::new(move |_| vec![vec![magnitude]])
                        };
                        let result = least_squares(
                            |x| vec![magnitude * x[0] - 1.0],
                            &[0.0],
                            LeastSquaresOptions {
                                method: Some(method),
                                jac: Some(jac),
                                tr_solver: solver,
                                x_scale: Some(XScale::Jac),
                                // The absolute gradient is small for small units,
                                // even at x0. Test progress, not that stopping rule.
                                gtol: 0.0,
                                ftol: 1e-12,
                                xtol: 1e-12,
                                max_nfev: Some(8),
                                ..LeastSquaresOptions::default()
                            },
                        )
                        .unwrap_or_else(|error| {
                            panic!("{method:?}/{sparse}/{solver:?}/{magnitude}: {error}")
                        });
                        assert!(
                            result.success
                                && result.x[0].is_finite()
                                && (magnitude * result.x[0] - 1.0).abs() < 2e-14
                                && result.cost.is_finite()
                                && result.cost < 1e-28,
                            "{method:?}/{sparse}/{solver:?}/{magnitude}: {result:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn jacobian_scaling_rejects_unrepresentable_reciprocals_but_keeps_zero_columns() {
        for magnitude in [0.0, 1e-320] {
            let dense = LeastSquaresMatrix::Dense(vec![vec![magnitude]]);
            let sparse = LeastSquaresMatrix::Sparse(
                CsrMatrix::from_components(
                    Shape2D::new(1, 1),
                    vec![magnitude],
                    vec![0],
                    vec![0, 1],
                    true,
                )
                .unwrap(),
            );
            for matrix in [dense, sparse] {
                let result = super::compute_jac_scale(&matrix, None);
                if magnitude == 0.0 {
                    assert_eq!(result.unwrap(), (vec![1.0], vec![1.0]));
                } else {
                    assert!(matches!(
                        result,
                        Err(fsci_sparse::SparseError::NonFiniteInput { .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn trust_region_rejects_overflowing_dense_and_sparse_gradient_products() {
        for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
            for sparse in [false, true] {
                let jac = if sparse {
                    LeastSquaresJacobian::new_sparse(|_| {
                        CsrMatrix::from_components(
                            Shape2D::new(2, 1),
                            vec![1e308; 2],
                            vec![0, 0],
                            vec![0, 1, 2],
                            true,
                        )
                        .unwrap()
                    })
                } else {
                    LeastSquaresJacobian::new(|_| vec![vec![1e308]; 2])
                };
                // Finite residuals and entries still produce infinity-infinity
                // in the unscaled transpose product. Do not return diagnostics
                // containing NaN or accept a rounded zero step as convergence.
                let error = least_squares(
                    |x| vec![1e308 * x[0] + 2.0, 1e308 * x[0] - 3.0],
                    &[0.0],
                    LeastSquaresOptions {
                        method: Some(method),
                        jac: Some(jac),
                        ..LeastSquaresOptions::default()
                    },
                )
                .expect_err("nonfinite gradient arithmetic must be reported");
                assert!(matches!(error, OptError::NonFiniteInput { .. }));
            }
        }
    }

    #[test]
    fn robust_loss_preserves_cost_and_score_across_extreme_scales() {
        let mut cases = Vec::new();
        for kind in [
            LossKind::SoftL1,
            LossKind::Huber,
            LossKind::Cauchy,
            LossKind::Arctan,
        ] {
            // Every loss is quadratic here, but f_scale² overflows. The
            // original code produced 0*infinity and NaN even for f = 1.
            cases.push((kind, 1e200, 1.0, 0.5, 1.0));
            // At zero the derivative is one, even when f_scale² underflows.
            cases.push((kind, 1e-200, 0.0, 0.0, 0.0));
            // A nonzero but subnormal (f/f_scale)² has already lost digits;
            // multiplying it by a large f_scale² must not magnify that error.
            cases.push((kind, 1e100, 2e-62, 2e-124, 2e-62));
        }
        cases.extend([
            (LossKind::SoftL1, 1e-200, 1e200, 1.0, 1e-200),
            (LossKind::Huber, 1e-200, 1e200, 1.0, 1e-200),
            // The scaled second derivative can underflow to zero even with
            // normal f_scale² and a finite cost. It must still cancel rho'.
            (LossKind::SoftL1, 1e150, 1e158, 9.999_999_9e307, 1e150),
            (LossKind::Huber, 1e150, 1e158, 9.999_999_95e307, 1e150),
            (
                LossKind::Cauchy,
                1e100,
                1e300,
                1e200 * (200.0 * std::f64::consts::LN_10),
                1e-100,
            ),
            (
                LossKind::Arctan,
                1e100,
                1e200,
                1e200 * std::f64::consts::FRAC_PI_4,
                1e-200,
            ),
            (
                LossKind::Cauchy,
                0.9e-150,
                0.7e170,
                5.966_264_914_171_492e-298,
                0.0,
            ),
        ]);
        for (kind, scale, magnitude, expected_cost, expected_score) in cases {
            for sign in [-1.0, 1.0] {
                let value = sign * magnitude;
                let loss = Loss {
                    kind,
                    f_scale: scale,
                };
                let rho = loss.rho(&[value]);
                let initial = loss.checked_cost(&[value], 0.5 * rho[0][0]);
                let trial = loss.cost(&[value]);
                for cost in [initial, trial] {
                    assert!(cost.is_finite(), "{kind:?}, scale={scale}, f={value}");
                    assert!(
                        (cost - expected_cost).abs() <= 2e-14 * expected_cost,
                        "{kind:?}, scale={scale}, f={value}: {cost} vs {expected_cost}"
                    );
                }
                let (row, residual) = loss.linearized(value, rho[1][0], rho[2][0]);
                assert!(row.is_finite() && residual.is_finite());
                let score = row * residual;
                assert!(
                    (score - sign * expected_score).abs() <= 2e-14 * expected_score,
                    "{kind:?}, scale={scale}, f={value}: score={score} vs {expected_score}"
                );
                if magnitude <= scale {
                    assert_eq!(row, 1.0);
                } else {
                    assert_eq!(row, f64::EPSILON.sqrt());
                }
            }
        }
    }

    #[test]
    fn soft_l1_accepts_descent_between_tiny_nonzero_costs() {
        // For r = x ± a the strictly convex objective is symmetric about 0.
        // At x = 2e-9 the old subtraction rounded both residual contributions
        // to EPS. It gave the same cost at zero and rejected the minimizing step.
        let a = 2.3e-8;
        let start = 2.0e-9;
        let residuals = |x: &[f64]| vec![x[0] - a, x[0] + a];
        let loss = Loss {
            kind: LossKind::SoftL1,
            f_scale: 1.0,
        };
        let minimum = a * a; // Higher order correction is below one ulp.
        let start_cost = loss.cost(&residuals(&[start]));
        let min_cost = loss.cost(&residuals(&[0.0]));
        assert!((min_cost - minimum).abs() <= 2.0 * f64::EPSILON * minimum);
        assert!(start_cost > min_cost);
        for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
            let result = least_squares(
                residuals,
                &[start],
                LeastSquaresOptions {
                    method: Some(method),
                    loss: LossKind::SoftL1,
                    jac: Some(LeastSquaresJacobian::new(|_| vec![vec![1.0], vec![1.0]])),
                    gtol: 1e-14,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(result.success && result.x[0].abs() < 1e-14, "{result:?}");
            assert!((result.cost - minimum).abs() < 1e-12 * minimum);
        }
    }

    #[test]
    fn robust_loss_preserves_ordinary_scipy_arithmetic() {
        let residuals = [0.0, -0.3, 1.4, 12.3];
        for kind in [
            LossKind::SoftL1,
            LossKind::Huber,
            LossKind::Cauchy,
            LossKind::Arctan,
        ] {
            let loss = Loss { kind, f_scale: 0.7 };
            let rho = loss.rho(&residuals);
            let initial = 0.5 * rho[0].iter().sum::<f64>();
            assert_eq!(
                loss.checked_cost(&residuals, initial).to_bits(),
                initial.to_bits()
            );
            let raw_sum: f64 = residuals
                .iter()
                .map(|f| loss.raw((f / loss.f_scale).powi(2)).0)
                .sum();
            let trial = 0.5 * (loss.f_scale * loss.f_scale) * raw_sum;
            assert_eq!(loss.cost(&residuals).to_bits(), trial.to_bits());
            for (i, &f) in residuals.iter().enumerate() {
                let row = (rho[1][i] + 2.0 * rho[2][i] * f * f)
                    .max(f64::EPSILON)
                    .sqrt();
                let residual = f * (rho[1][i] / row);
                let (actual_row, actual_residual) = loss.linearized(f, rho[1][i], rho[2][i]);
                assert_eq!(actual_row.to_bits(), row.to_bits());
                assert_eq!(actual_residual.to_bits(), residual.to_bits());
            }
        }
    }

    #[test]
    fn robust_fits_resolve_small_residuals_and_large_loss_scales() {
        for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
            for storage in ["dense", "sparse", "operator"] {
                for (loss, scale, target) in [
                    (LossKind::SoftL1, 1.0, 1e-9),
                    (LossKind::SoftL1, 1e200, 1.0),
                    (LossKind::Huber, 1e200, 1.0),
                    (LossKind::Cauchy, 1e200, 1.0),
                    (LossKind::Arctan, 1e200, 1.0),
                ] {
                    let jac = match storage {
                        "sparse" => LeastSquaresJacobian::new_sparse(|_| {
                            CsrMatrix::from_components(
                                Shape2D::new(1, 1),
                                vec![1.0],
                                vec![0],
                                vec![0, 1],
                                true,
                            )
                            .unwrap()
                        }),
                        "operator" => LeastSquaresJacobian::new_operator(|_| {
                            DenseLinearOperator::from_rows(&[vec![1.0]]).unwrap()
                        }),
                        _ => LeastSquaresJacobian::new(|_| vec![vec![1.0]]),
                    };
                    let result = least_squares(
                        |x| vec![x[0] - target],
                        &[0.0],
                        LeastSquaresOptions {
                            method: Some(method),
                            jac: Some(jac),
                            loss,
                            f_scale: scale,
                            gtol: 1e-14,
                            ftol: 1e-14,
                            xtol: 1e-14,
                            ..LeastSquaresOptions::default()
                        },
                    )
                    .unwrap();
                    assert!(result.success, "{method:?}/{storage}/{loss:?}: {result:?}");
                    assert!(
                        (result.x[0] - target).abs() < 1e-14 * target,
                        "{method:?}/{storage}/{loss:?}: {result:?}"
                    );
                    assert!(result.cost.is_finite() && result.cost < 1e-40);
                    assert!(result.optimality < 1e-14);
                    assert!(result.jac.all_finite());
                }
            }
        }
    }

    #[test]
    fn built_in_loss_residual_norm_retains_extreme_units() {
        for kind in [
            LossKind::Linear,
            LossKind::Huber,
            LossKind::SoftL1,
            LossKind::Cauchy,
            LossKind::Arctan,
        ] {
            // Closed-form losses at residuals 0.5 and -2 with unit f_scale.
            let expected = match kind {
                LossKind::Linear => 4.25_f64.sqrt(),
                LossKind::Huber => 3.25_f64.sqrt(),
                LossKind::SoftL1 => (2.0 * (1.25_f64.sqrt() + 5.0_f64.sqrt() - 2.0)).sqrt(),
                LossKind::Cauchy => 6.25_f64.ln().sqrt(),
                LossKind::Arctan => std::f64::consts::FRAC_PI_2.sqrt(),
            };
            for magnitude in [1.0, 1e-200, 1e200] {
                let loss = Loss {
                    kind,
                    f_scale: magnitude,
                };
                let norm = loss.residual_norm(&[0.5 * magnitude, -2.0 * magnitude]);
                assert!(norm.is_finite() && norm > 0.0);
                assert!(
                    (norm / magnitude / expected - 1.0).abs() < 1e-14,
                    "{kind:?}, magnitude={magnitude}, norm={norm}"
                );
            }
            // The residual/f_scale ratio itself overflows here, while the
            // transformed norm stays representable for every built-in loss.
            let loss = Loss {
                kind,
                f_scale: 1e-200,
            };
            let expected = match kind {
                LossKind::Linear => 1e200,
                LossKind::Huber | LossKind::SoftL1 => 2.0_f64.sqrt(),
                LossKind::Cauchy => 1e-200 * (800.0 * 10.0_f64.ln()).sqrt(),
                LossKind::Arctan => 1e-200 * std::f64::consts::FRAC_PI_2.sqrt(),
            };
            assert!((loss.residual_norm(&[1e200]) / expected - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn least_squares_cost_keeps_representable_large_and_subnormal_values() {
        // These are stationary residual systems with known nonzero objectives.
        // Their unhalved squares overflow, or each square underflows to zero.
        let cases = [
            (vec![1.5e154], 1.125e308),
            (vec![1e154, -1e154], 1e308),
            (vec![1e-162; 10], f64::from_bits(1)),
        ];
        for method in [
            LeastSquaresMethod::Lm,
            LeastSquaresMethod::Trf,
            LeastSquaresMethod::Dogbox,
        ] {
            for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
                for (values, expected) in &cases {
                    let rows = values.len();
                    let result = least_squares(
                        |_| values.clone(),
                        &[0.0],
                        LeastSquaresOptions {
                            method: Some(method),
                            mode,
                            jac: Some(LeastSquaresJacobian::new(move |_| vec![vec![0.0]; rows])),
                            ..LeastSquaresOptions::default()
                        },
                    )
                    .expect("a representable objective must retain its finite scale");
                    assert!(result.success, "{method:?}/{mode:?}: {result:?}");
                    assert!(result.cost.is_finite(), "{method:?}: {result:?}");
                    if expected.is_subnormal() {
                        assert_eq!(result.cost.to_bits(), expected.to_bits());
                    } else {
                        assert!(
                            (result.cost / expected - 1.0).abs() < 2e-15,
                            "{method:?}/{mode:?}: {result:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn least_squares_rejects_unrepresentable_objective_before_success() {
        for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
            let representable = least_squares(
                |_| vec![1e154, 1e154],
                &[0.0],
                LeastSquaresOptions {
                    method: Some(method),
                    jac: Some(LeastSquaresJacobian::new(|_| vec![vec![0.0], vec![0.0]])),
                    ..LeastSquaresOptions::default()
                },
            )
            .expect("half the squared norm can be finite when the sum of squares overflows");
            assert!(representable.success);
            assert!((representable.cost / 1e308 - 1.0).abs() < 1e-14);
            for loss in [
                LossKind::Linear,
                LossKind::SoftL1,
                LossKind::Huber,
                LossKind::Cauchy,
                LossKind::Arctan,
            ] {
                let error = least_squares(
                    |_| vec![1e308],
                    &[0.0],
                    LeastSquaresOptions {
                        method: Some(method),
                        jac: Some(LeastSquaresJacobian::new(|_| vec![vec![0.0]])),
                        loss,
                        f_scale: 1e308,
                        ..LeastSquaresOptions::default()
                    },
                )
                .expect_err("a zero gradient cannot certify an infinite objective");
                assert!(matches!(error, OptError::NonFiniteInput { .. }));
            }
        }
    }

    #[test]
    fn sparse_lsmr_preserves_bounds_robust_loss_and_parameter_scaling() {
        let residual = |x: &[f64]| {
            vec![
                x[0] - 2.0,
                2.0 * x[0] - 4.1,
                x[1] + 1.0,
                3.0 * x[1] + 2.9,
                x[2] - 0.5,
                2.0 * x[2] - 1.1,
                x[2] - 8.0,
                0.0,
            ]
        };
        let sparse = CsrMatrix::from_components(
            Shape2D::new(8, 3),
            vec![1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0],
            vec![0, 0, 1, 1, 2, 2, 2],
            vec![0, 1, 2, 3, 4, 5, 6, 7, 7],
            true,
        )
        .unwrap();
        let sparse = LeastSquaresMatrix::Sparse(sparse);
        let dense = LeastSquaresMatrix::Dense(sparse.to_dense().unwrap());
        let initial = [0.0, 0.0, 1.0];
        let lower = [-10.0, -0.8, 0.0];
        let upper = [1.5, 10.0, 10.0];
        let loss = LossFunction::Builtin(Loss {
            kind: LossKind::SoftL1,
            f_scale: 0.2,
        });
        for rectangular in [false, true] {
            for scale in [XScale::Jac, XScale::Fixed(vec![0.3, 2.0, 4.0])] {
                let solve = if rectangular {
                    dogbox::<OptError>
                } else {
                    trf::<OptError>
                };
                let run = |matrix: &LeastSquaresMatrix| {
                    solve(
                        &mut |x| Ok(residual(x)),
                        &mut |_, _| Ok(matrix.clone()),
                        &initial,
                        residual(&initial),
                        matrix.clone(),
                        &lower,
                        &upper,
                        1.0e-12,
                        1.0e-12,
                        1.0e-10,
                        Some(400),
                        &scale,
                        Some(&loss),
                        TrustRegionSolver::Lsmr(TrustRegionLsmrOptions::default()),
                        RuntimeMode::Strict,
                        None,
                    )
                    .unwrap()
                };
                let reference = run(&dense);
                let compressed = run(&sparse);
                assert!(
                    compressed.status > 0,
                    "rectangular={rectangular}, scale={scale:?}"
                );
                assert!((compressed.x[0] - 1.5).abs() < 1.0e-10);
                assert!((compressed.x[1] + 0.8).abs() < 1.0e-10);
                assert!(compressed.x[2] > 0.5 && compressed.x[2] < 0.7);
                for (a, b) in compressed.x.iter().zip(&reference.x) {
                    assert!((a - b).abs() < 1.0e-8);
                }
                assert!((compressed.cost - reference.cost).abs() < 1.0e-10);
                assert_eq!(compressed.active_mask, reference.active_mask);
                assert_eq!(compressed.jac.as_sparse().unwrap().nnz(), 7);
            }
        }
    }

    #[test]
    fn sparse_lsmr_solves_a_large_diagonal_system_without_dense_storage() {
        // A dense copy would contain 100 million entries. Every intermediate
        // Jacobian on this route must instead retain the 10,000-entry diagonal.
        let n = 10_000;
        let matrix = LeastSquaresMatrix::Sparse(
            CsrMatrix::from_components(
                Shape2D::new(n, n),
                vec![1.0; n],
                (0..n).collect(),
                (0..=n).collect(),
                true,
            )
            .unwrap(),
        );
        let initial = vec![0.0; n];
        let out = trf::<OptError>(
            &mut |x| Ok(x.iter().map(|value| value - 1.0).collect()),
            &mut |_, _| Ok(matrix.clone()),
            &initial,
            vec![-1.0; n],
            matrix.clone(),
            &vec![f64::NEG_INFINITY; n],
            &vec![f64::INFINITY; n],
            1.0e-12,
            1.0e-12,
            1.0e-10,
            Some(100),
            &XScale::Jac,
            None,
            TrustRegionSolver::Lsmr(TrustRegionLsmrOptions::default()),
            RuntimeMode::Strict,
            None,
        )
        .unwrap();
        assert!(out.status > 0);
        assert!(out.x.iter().all(|value| (value - 1.0).abs() < 1.0e-10));
        assert!(out.cost < 1.0e-18);
        assert_eq!(out.jac.as_sparse().unwrap().nnz(), n);
    }

    #[test]
    fn thin_svd_preserves_extreme_units_and_rectangular_reconstruction() {
        for scale in [1e-200, 1.0, 1e200] {
            for wide in [false, true] {
                let normalized = if wide {
                    vec![vec![1.0, 0.0, 1.0], vec![1.0, 1.0, 0.0]]
                } else {
                    vec![vec![1.0, 1.0], vec![0.0, 1.0], vec![1.0, 0.0]]
                };
                let j: Vec<Vec<f64>> = normalized
                    .iter()
                    .map(|row| row.iter().map(|x| x * scale).collect())
                    .collect();
                let (u, singular, v) = svd_thin(&j, j[0].len());
                assert!((singular[0] / scale - 3.0_f64.sqrt()).abs() < 1e-14);
                assert!((singular[1] / scale - 1.0).abs() < 1e-14);
                for (row, values) in normalized.iter().enumerate() {
                    for (col, expected) in values.iter().enumerate() {
                        let reconstructed: f64 = (0..singular.len())
                            .map(|k| u[k][row] * (singular[k] / scale) * v[k][col])
                            .sum();
                        assert!(
                            (reconstructed - expected).abs() < 1e-14,
                            "scale={scale}, wide={wide}, ({row}, {col}): {reconstructed}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn thin_svd_retains_small_orthogonal_columns_at_mixed_scales() {
        let matrix = vec![vec![1e200, 0.0], vec![0.0, 1e-200], vec![0.0, 0.0]];
        let (u, singular, v) = svd_thin(&matrix, 2);
        assert_eq!(singular, vec![1e200, 1e-200]);
        assert_eq!(u, vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]]);
        assert_eq!(v, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
    }
}
