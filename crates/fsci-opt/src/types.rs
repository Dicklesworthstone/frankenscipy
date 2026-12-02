#![forbid(unsafe_code)]

use fsci_runtime::RuntimeMode;
use serde::{Deserialize, Serialize};

pub type MinimizeCallback = fn(&[f64]) -> bool;
pub type GradientFunc = fn(&[f64]) -> Vec<f64>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizeMethod {
    Bfgs,
    ConjugateGradient,
    Powell,
    NelderMead,
    LBfgsB,
    NewtonCg,
    TrustExact,
    /// SciPy `trust-ncg`: Newton conjugate-gradient trust region (Steihaug–Toint).
    TrustNcg,
    /// SciPy `trust-krylov`: nearly exact trust-region algorithm using Lanczos / GLTR
    /// matrix-vector products with the Hessian.
    TrustKrylov,
    /// SciPy `dogleg`: Powell's dogleg trust region; needs a positive-definite Hessian.
    Dogleg,
    Tnc,
    Slsqp,
    TrustConstr,
    /// SciPy `COBYLA`: Powell's derivative-free linear-approximation method (PRIMA), honouring
    /// bounds and equality/inequality constraints.
    Cobyla,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RootMethod {
    Brentq,
    Brenth,
    Bisect,
    Ridder,
    Toms748,
    Newton,
    Secant,
    Halley,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConvergenceStatus {
    Success,
    MaxIterations,
    MaxEvaluations,
    PrecisionLoss,
    NanEncountered,
    OutOfBounds,
    CallbackStop,
    NotImplemented,
    InvalidInput,
    /// Stopped at a point that violates the constraints beyond tolerance (SciPy:
    /// "Did not converge to a solution satisfying the constraints").
    Infeasible,
    /// A factorization the method depends on failed (SciPy trust-region status 3: "A linalg
    /// error occurred, such as a non-psd Hessian").
    LinAlgError,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizeTraceEntry {
    pub ts_unix_ms: u64,
    pub event: String,
    pub method: OptimizeMethod,
    pub iter_num: usize,
    pub f_val: Option<f64>,
    pub grad_norm: Option<f64>,
    pub step_size: Option<f64>,
    pub mode: RuntimeMode,
    pub reason: Option<String>,
    pub final_x: Option<Vec<f64>>,
    pub final_f: Option<f64>,
    pub total_nfev: usize,
    pub fixture_id: Option<String>,
    pub seed: Option<u64>,
}

/// SciPy's `OptimizeResult.hess_inv`: a dense matrix (BFGS), or L-BFGS-B's lazy
/// `LbfgsInvHessProduct`, which applies the limited-memory approximation without forming an
/// `n × n` matrix (frankenscipy-6ycp2).
#[derive(Debug, Clone, PartialEq)]
pub enum HessInv {
    Dense(Vec<Vec<f64>>),
    Lbfgs(crate::lbfgs_inv_hess::LbfgsInvHessProduct),
}

impl HessInv {
    /// `hess_inv @ x` (`hess_inv.matvec(x)` for L-BFGS-B's operator).
    ///
    /// # Errors
    ///
    /// Returns [`OptError::InvalidArgument`] when `x` has the wrong length.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>, OptError> {
        match self {
            Self::Dense(rows) => {
                if rows.iter().any(|row| row.len() != x.len()) {
                    return Err(OptError::InvalidArgument {
                        detail: format!(
                            "hess_inv.matvec: x has length {}, expected {}",
                            x.len(),
                            rows.len()
                        ),
                    });
                }
                Ok(rows
                    .iter()
                    .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                    .collect())
            }
            Self::Lbfgs(operator) => operator.matvec(x),
        }
    }

    /// The matrix itself (`hess_inv.todense()` for L-BFGS-B's operator).
    #[must_use]
    pub fn todense(&self) -> Vec<Vec<f64>> {
        match self {
            Self::Dense(rows) => rows.clone(),
            Self::Lbfgs(operator) => operator.todense(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeResult {
    pub x: Vec<f64>,
    pub fun: Option<f64>,
    pub success: bool,
    pub status: ConvergenceStatus,
    pub message: String,
    pub nfev: usize,
    pub njev: usize,
    pub nhev: usize,
    pub nit: usize,
    pub jac: Option<Vec<f64>>,
    pub hess_inv: Option<HessInv>,
    pub maxcv: Option<f64>,
}

impl OptimizeResult {
    #[must_use]
    pub fn not_implemented(seed: &[f64], message: impl Into<String>) -> Self {
        Self {
            x: seed.to_vec(),
            fun: None,
            success: false,
            status: ConvergenceStatus::NotImplemented,
            message: message.into(),
            nfev: 0,
            njev: 0,
            nhev: 0,
            nit: 0,
            jac: None,
            hess_inv: None,
            maxcv: None,
        }
    }
}

pub type HesspFunc = fn(&[f64], &[f64]) -> Vec<f64>;
/// SciPy `hess=`: the dense Hessian at `x`, as `n` rows of length `n`.
pub type HessFunc = fn(&[f64]) -> Vec<Vec<f64>>;

/// A borrowed gradient that can capture model data.
pub type MinimizeGradient<'a> = &'a (dyn Fn(&[f64]) -> Vec<f64> + Sync);
/// A borrowed dense Hessian that can capture model data.
pub type MinimizeHessian<'a> = &'a (dyn Fn(&[f64]) -> Vec<Vec<f64>> + Sync);
/// A borrowed Hessian-vector product that can capture model data.
pub type MinimizeHessianProduct<'a> = &'a (dyn Fn(&[f64], &[f64]) -> Vec<f64> + Sync);
/// A borrowed iteration callback: Continue keeps iterating, Break requests a stop.
pub type MinimizeIterationCallback<'a> = &'a (dyn Fn(&[f64]) -> std::ops::ControlFlow<()> + Sync);

#[derive(Clone, Copy)]
pub(crate) enum ResolvedMinimizeCallback<'a> {
    Legacy(MinimizeCallback),
    Captured(MinimizeIterationCallback<'a>),
}

impl ResolvedMinimizeCallback<'_> {
    pub(crate) fn should_stop(self, x: &[f64], legacy_stop_value: bool) -> bool {
        match self {
            Self::Legacy(function) => function(x) == legacy_stop_value,
            Self::Captured(function) => function(x).is_break(),
        }
    }
}

/// Analytic derivatives and iteration monitoring for models with captured data.
///
/// Set [`MinimizeOptions::callbacks`] to borrow closures for the duration of a
/// solve. The objective and its derivatives can share measurements, weights or
/// a discretized model without global state or a `'static` allocation. Each
/// supplied closure takes precedence over the corresponding legacy function
/// pointer in [`MinimizeOptions`]; an absent closure keeps that pointer's behavior.
/// Derivative shapes, evaluation counts and termination semantics are unchanged.
///
/// Iteration callbacks return [`std::ops::ControlFlow::Continue`] to continue
/// or [`std::ops::ControlFlow::Break`] to stop with
/// [`ConvergenceStatus::CallbackStop`], consistently across all methods. The
/// existing function-pointer callbacks retain their method-specific boolean
/// conventions. Both forms run at the same iteration points. Batched minimization
/// shares these borrows across workers, so callbacks must be `Sync`; use a
/// mutex or atomics when collecting observations or requesting cancellation.
///
/// ```
/// use fsci_opt::{MinimizeCallbacks, MinimizeOptions, OptimizeMethod, minimize};
/// let target = [2.0, -3.0];
/// let weights = [1.0, 4.0];
/// let objective = |x: &[f64]| x.iter().zip(target).zip(weights)
///     .map(|((&x, target), weight)| weight * (x - target).powi(2)).sum();
/// let gradient = |x: &[f64]| x.iter().zip(target).zip(weights)
///     .map(|((&x, target), weight)| 2.0 * weight * (x - target)).collect();
/// let result = minimize(objective, &[0.0, 0.0], MinimizeOptions {
///     method: Some(OptimizeMethod::Bfgs),
///     callbacks: MinimizeCallbacks { gradient: Some(&gradient), ..Default::default() },
///     ..Default::default()
/// }).unwrap();
/// assert!(result.success);
/// assert!((result.x[0] - target[0]).abs() < 1e-5);
/// ```
#[derive(Clone, Copy, Default)]
pub struct MinimizeCallbacks<'a> {
    pub gradient: Option<MinimizeGradient<'a>>,
    pub hess: Option<MinimizeHessian<'a>>,
    pub hessp: Option<MinimizeHessianProduct<'a>>,
    pub callback: Option<MinimizeIterationCallback<'a>>,
}

impl std::fmt::Debug for MinimizeCallbacks<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MinimizeCallbacks")
            .field("gradient", &self.gradient.is_some())
            .field("hess", &self.hess.is_some())
            .field("hessp", &self.hessp.is_some())
            .field("callback", &self.callback.is_some())
            .finish()
    }
}

/// Bound constraint: (lower, upper) for one optimization variable.
///
/// `None` means unbounded in that direction.
pub type Bound = (Option<f64>, Option<f64>);

/// Validate interval metadata without evaluating a constraint callback. Infinite
/// endpoints remain supported; NaN must never silently remove a constraint.
pub(crate) fn validate_interval_bounds(lb: &[f64], ub: &[f64]) -> Result<(), OptError> {
    if lb.len() != ub.len() {
        return Err(OptError::InvalidBounds {
            detail: format!(
                "lb and ub must have same length (got {} and {})",
                lb.len(),
                ub.len()
            ),
        });
    }
    for (i, (&lo, &hi)) in lb.iter().zip(ub).enumerate() {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(OptError::InvalidBounds {
                detail: format!("invalid interval {i}: lower={lo}, upper={hi}"),
            });
        }
    }
    Ok(())
}

/// SciPy's `minimize(..., options={...})`: the per-method solver options, with SciPy's names
/// and defaults (frankenscipy-6ycp2). `None` is the method's default; each method reads the
/// fields it accepts. As in SciPy, an option given here wins over `tol`, which only fills the
/// options left unset. A field set for a method that does not accept it is SciPy's unknown
/// solver option: Strict records a warning in the optimize trace and proceeds (SciPy warns and
/// proceeds), Hardened refuses.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MinimizeMethodOptions<'a> {
    /// BFGS, CG, L-BFGS-B, trust-exact / trust-ncg / dogleg, trust-constr: the gradient-norm
    /// tolerance (SciPy default 1e-5; 1e-8 for the trust-region methods and trust-constr,
    /// which also requires the constraint violation below it).
    pub gtol: Option<f64>,
    /// BFGS, CG: the order of the gradient norm tested against `gtol` (default ∞).
    pub norm: Option<f64>,
    /// BFGS, CG: the Wolfe line search's sufficient-decrease constant (default 1e-4).
    pub c1: Option<f64>,
    /// BFGS, CG: the Wolfe line search's curvature constant (default 0.9 for BFGS, 0.4 for CG).
    pub c2: Option<f64>,
    /// BFGS: relative tolerance on the step in x (default 0).
    pub xrtol: Option<f64>,
    /// L-BFGS-B: the number of stored corrections (default 10).
    pub maxcor: Option<usize>,
    /// L-BFGS-B: the most line-search steps per iteration (default 20).
    pub maxls: Option<usize>,
    /// L-BFGS-B, Powell: the relative function-reduction tolerance (L-BFGS-B default
    /// 2.22e-9, Powell 1e-4).
    pub ftol: Option<f64>,
    /// Powell: the relative x tolerance of the line searches (default 1e-4). trust-constr: the
    /// trust radius below which it stops (default 1e-8).
    pub xtol: Option<f64>,
    /// Nelder-Mead: the absolute x and f tolerances of the simplex (default 1e-4 each).
    pub xatol: Option<f64>,
    pub fatol: Option<f64>,
    /// Nelder-Mead: dimension-dependent reflection / expansion / contraction / shrink
    /// coefficients (Gao & Han 2012; default false).
    pub adaptive: Option<bool>,
    /// Nelder-Mead: the n + 1 starting vertices, replacing the one built around x0.
    pub initial_simplex: Option<&'a [Vec<f64>]>,
    /// Powell: the initial direction set, one direction per row (default the identity).
    pub direc: Option<&'a [Vec<f64>]>,
    /// trust-constr: with inequalities, the barrier parameter must fall below this for the
    /// `xtol` stop (default 1e-8).
    pub barrier_tol: Option<f64>,
    /// trust-constr: the initial trust radius (default 1).
    pub initial_tr_radius: Option<f64>,
    /// trust-constr: the initial penalty weighting the constraints in the merit function
    /// (default 1).
    pub initial_constr_penalty: Option<f64>,
    /// trust-constr: the initial barrier parameter (default 0.1).
    pub initial_barrier_parameter: Option<f64>,
    /// trust-constr: the initial tolerance of the barrier subproblems (default 0.1).
    pub initial_barrier_tolerance: Option<f64>,
    /// trust-constr: how the constraint Jacobian is factorised (default: QR for dense
    /// Jacobians, the augmented system for sparse ones).
    pub factorization_method: Option<crate::trust_constr::FactorizationMethod>,
    /// trust-constr: the relative step of the `'2-point'` gradient (default √ε).
    pub finite_diff_rel_step: Option<f64>,
    /// trust-constr: treat every constraint Jacobian as sparse (`true`) or dense (`false`);
    /// `None` keeps each one's format (the bounds' Jacobian is sparse when nothing else
    /// decides).
    pub sparse_jacobian: Option<bool>,
    /// COBYLA: the initial trust-region radius, a reasonable first change to the variables
    /// (default 1.0).
    pub rhobeg: Option<f64>,
    /// COBYLA: the absolute tolerance on the constraint violation for `success`
    /// (default √ε ≈ 1.49e-8).
    pub catol: Option<f64>,
    /// COBYLA: stop once a feasible point with `f <= f_target` is found (default −∞).
    pub f_target: Option<f64>,
    /// trust-krylov: whether to solve subproblems with inexact Lanczos tolerances
    /// (default `true`; `false` uses tight tolerances `1e-8` / `1e-6`).
    pub inexact: Option<bool>,
}

#[derive(Debug, Clone, Copy)]
pub struct MinimizeOptions<'a> {
    pub method: Option<OptimizeMethod>,
    pub tol: Option<f64>,
    pub maxiter: Option<usize>,
    pub maxfev: Option<usize>,
    /// SciPy `eps`, the finite-difference step when `gradient` is absent. `None` is the
    /// method's SciPy default: √ε for BFGS, CG, Newton-CG and SLSQP, 1e-8 for the others.
    pub gradient_eps: Option<f64>,
    pub callback: Option<MinimizeCallback>,
    pub gradient: Option<GradientFunc>,
    /// SciPy `hess=`: used by trust-exact, dogleg, trust-ncg, Newton-CG and trust-constr.
    pub hess: Option<HessFunc>,
    /// SciPy `hessp=`: used by trust-ncg, Newton-CG and trust-constr.
    pub hessp: Option<HesspFunc>,
    /// Borrow capturing derivatives or an iteration callback. A supplied closure
    /// takes precedence over the corresponding function-pointer field above.
    pub callbacks: MinimizeCallbacks<'a>,
    pub bounds: Option<&'a [Bound]>,
    /// SciPy `constraints=`: equality and inequality constraints. With `method: None` their
    /// presence routes to SLSQP, as `scipy.optimize.minimize` does; a method that cannot
    /// honour them refuses them.
    pub constraints: &'a [Constraint<'a>],
    pub gradient_available: bool,
    pub fixture_id: Option<&'static str>,
    pub seed: Option<u64>,
    pub mode: RuntimeMode,
    /// SciPy `options={...}`, the per-method solver options.
    pub method_options: MinimizeMethodOptions<'a>,
}

impl MinimizeOptions<'_> {
    pub(crate) fn gradient_fn(&self) -> Option<MinimizeGradient<'_>> {
        self.callbacks.gradient.or_else(|| {
            self.gradient
                .as_ref()
                .map(|function| function as MinimizeGradient<'_>)
        })
    }

    pub(crate) fn hessian_fn(&self) -> Option<MinimizeHessian<'_>> {
        self.callbacks.hess.or_else(|| {
            self.hess
                .as_ref()
                .map(|function| function as MinimizeHessian<'_>)
        })
    }

    pub(crate) fn hessian_product_fn(&self) -> Option<MinimizeHessianProduct<'_>> {
        self.callbacks.hessp.or_else(|| {
            self.hessp
                .as_ref()
                .map(|function| function as MinimizeHessianProduct<'_>)
        })
    }

    pub(crate) fn iteration_callback(&self) -> Option<ResolvedMinimizeCallback<'_>> {
        self.callbacks
            .callback
            .map(ResolvedMinimizeCallback::Captured)
            .or_else(|| self.callback.map(ResolvedMinimizeCallback::Legacy))
    }
}

impl Default for MinimizeOptions<'_> {
    fn default() -> Self {
        Self {
            method: None,
            tol: None,
            maxiter: None,
            maxfev: None,
            gradient_eps: None,
            callback: None,
            gradient: None,
            hess: None,
            hessp: None,
            callbacks: MinimizeCallbacks::default(),
            bounds: None,
            constraints: &[],
            gradient_available: true,
            fixture_id: None,
            seed: None,
            mode: RuntimeMode::Strict,
            method_options: MinimizeMethodOptions::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootOptions {
    pub method: Option<RootMethod>,
    pub xtol: f64,
    pub rtol: f64,
    pub maxiter: usize,
    pub fixture_id: Option<&'static str>,
    pub seed: Option<u64>,
    pub mode: RuntimeMode,
}

impl Default for RootOptions {
    fn default() -> Self {
        Self {
            method: None,
            xtol: 2.0e-12,
            rtol: 8.881_784_197_001_252e-16,
            maxiter: 100,
            fixture_id: None,
            seed: None,
            mode: RuntimeMode::Strict,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OptError {
    InvalidArgument {
        detail: String,
    },
    InvalidBounds {
        detail: String,
    },
    SignChangeRequired {
        detail: String,
    },
    NonFiniteInput {
        detail: String,
    },
    EvaluationBudgetExceeded {
        detail: String,
    },
    NotImplemented {
        detail: String,
    },
    /// The solver stopped without meeting its convergence criterion, where SciPy raises rather
    /// than return a result (e.g. `curve_fit`'s "Optimal parameters not found").
    NotConverged {
        detail: String,
    },
    /// `scipy.optimize.NoConvergence`: a nonlinear solver (`broyden1`, `broyden2`,
    /// `anderson`, `newton_krylov`, `diagbroyden`, `linearmixing`, `excitingmixing`) ran out
    /// of iterations before its tolerance was met. SciPy raises it from those functions;
    /// `root(method=...)` reports the same failure as a result with `success=False` instead.
    /// Unlike SciPy's exception it does not carry the last iterate.
    NoConvergence {
        detail: String,
    },
}

impl std::fmt::Display for OptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument { detail } => write!(f, "{detail}"),
            Self::InvalidBounds { detail } => write!(f, "{detail}"),
            Self::SignChangeRequired { detail } => write!(f, "{detail}"),
            Self::NonFiniteInput { detail } => write!(f, "{detail}"),
            Self::EvaluationBudgetExceeded { detail } => write!(f, "{detail}"),
            Self::NotImplemented { detail } => write!(f, "{detail}"),
            Self::NotConverged { detail } => write!(f, "{detail}"),
            Self::NoConvergence { detail } => write!(f, "{detail}"),
        }
    }
}

impl std::error::Error for OptError {}

impl OptError {
    /// The audit reason code of this error; audited APIs prefix it with their operation, as
    /// in `minimize::non_finite_input` (frankenscipy-3cu8u.2).
    pub(crate) const fn reason_code(&self) -> &'static str {
        match self {
            Self::InvalidArgument { .. } => "invalid_argument",
            Self::InvalidBounds { .. } => "invalid_bounds",
            Self::SignChangeRequired { .. } => "sign_change_required",
            Self::NonFiniteInput { .. } => "non_finite_input",
            Self::EvaluationBudgetExceeded { .. } => "evaluation_budget_exceeded",
            Self::NotImplemented { .. } => "not_implemented",
            Self::NotConverged { .. } => "not_converged",
            Self::NoConvergence { .. } => "no_convergence",
        }
    }
}

// ══════════════════════════════════════════════════════════════════════
// Constraint Types
// ══════════════════════════════════════════════════════════════════════

/// Box constraints on optimization variables.
///
/// Matches `scipy.optimize.Bounds(lb, ub)`.
///
/// Each element constrains one variable: `lb[i] <= x[i] <= ub[i]`.
/// Use `f64::NEG_INFINITY` / `f64::INFINITY` for unbounded.
#[derive(Debug, Clone, PartialEq)]
pub struct Bounds {
    /// Lower bounds per variable. Length must match x0.
    pub lb: Vec<f64>,
    /// Upper bounds per variable. Length must match x0.
    pub ub: Vec<f64>,
}

impl Bounds {
    /// Create bounds from lower and upper bound vectors.
    /// Validates that `lb[i] <= ub[i]` for all i.
    pub fn new(lb: Vec<f64>, ub: Vec<f64>) -> Result<Self, OptError> {
        validate_interval_bounds(&lb, &ub)?;
        Ok(Self { lb, ub })
    }

    /// Create unbounded constraints for n variables.
    #[must_use]
    pub fn unbounded(n: usize) -> Self {
        Self {
            lb: vec![f64::NEG_INFINITY; n],
            ub: vec![f64::INFINITY; n],
        }
    }

    /// Number of constrained variables.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lb.len()
    }

    /// Whether there are no constraints.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lb.is_empty()
    }

    /// Check if a point is feasible (within all bounds).
    /// Returns false if x has different length than bounds.
    #[must_use]
    pub fn is_feasible(&self, x: &[f64]) -> bool {
        if x.len() != self.lb.len() || validate_interval_bounds(&self.lb, &self.ub).is_err() {
            return false;
        }
        x.iter()
            .zip(self.lb.iter().zip(self.ub.iter()))
            .all(|(&xi, (&lo, &hi))| xi >= lo && xi <= hi)
    }

    /// Project a point onto the feasible set (clip to bounds).
    /// Rejects malformed interval metadata or a mismatched point dimension.
    pub fn project(&self, x: &[f64]) -> Result<Vec<f64>, OptError> {
        validate_interval_bounds(&self.lb, &self.ub)?;
        if x.len() != self.lb.len() {
            return Err(OptError::InvalidArgument {
                detail: format!(
                    "project: x length {} != bounds length {}",
                    x.len(),
                    self.lb.len()
                ),
            });
        }
        Ok(x.iter()
            .zip(self.lb.iter().zip(self.ub.iter()))
            .map(|(&xi, (&lo, &hi))| xi.clamp(lo, hi))
            .collect())
    }

    /// Convert to the legacy `Bound` tuple format used by lbfgsb.
    /// Revalidates the public metadata so no interval can be silently omitted.
    pub fn to_bound_tuples(&self) -> Result<Vec<Bound>, OptError> {
        validate_interval_bounds(&self.lb, &self.ub)?;
        Ok(self
            .lb
            .iter()
            .zip(self.ub.iter())
            .map(|(&lo, &hi)| {
                let lb = if lo == f64::NEG_INFINITY {
                    None
                } else {
                    Some(lo)
                };
                let ub = if hi == f64::INFINITY { None } else { Some(hi) };
                (lb, ub)
            })
            .collect())
    }
}

/// Linear constraint: lb <= A @ x <= ub.
///
/// Matches `scipy.optimize.LinearConstraint(A, lb, ub)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearConstraint {
    /// Constraint matrix A (m rows × n cols, row-major).
    /// m = number of constraints, n = number of variables.
    pub a: Vec<Vec<f64>>,
    /// Lower bounds on A @ x. Length = m.
    pub lb: Vec<f64>,
    /// Upper bounds on A @ x. Length = m.
    pub ub: Vec<f64>,
}

impl LinearConstraint {
    /// Create a linear constraint. Validates dimensions.
    pub fn new(a: Vec<Vec<f64>>, lb: Vec<f64>, ub: Vec<f64>) -> Result<Self, OptError> {
        let constraint = Self { a, lb, ub };
        constraint.validate()?;
        Ok(constraint)
    }

    pub(crate) fn validate(&self) -> Result<(), OptError> {
        let m = self.a.len();
        if m == 0 {
            return Err(OptError::InvalidArgument {
                detail: "constraint matrix A must have at least one row".to_string(),
            });
        }
        if self.lb.len() != m || self.ub.len() != m {
            return Err(OptError::InvalidArgument {
                detail: format!(
                    "lb/ub length ({}/{}) must match number of constraint rows ({m})",
                    self.lb.len(),
                    self.ub.len()
                ),
            });
        }
        let n = self.n_vars();
        for (i, row) in self.a.iter().enumerate() {
            if row.len() != n {
                return Err(OptError::InvalidArgument {
                    detail: format!(
                        "constraint matrix row {i} has {} columns, expected {n}",
                        row.len()
                    ),
                });
            }
        }
        validate_interval_bounds(&self.lb, &self.ub)
    }

    /// Number of variables (columns of A).
    #[must_use]
    pub fn n_vars(&self) -> usize {
        self.a.first().map_or(0, Vec::len)
    }

    /// Evaluate A @ x, rejecting malformed metadata or a wrong input dimension.
    pub fn evaluate(&self, x: &[f64]) -> Result<Vec<f64>, OptError> {
        self.validate()?;
        let n = self.n_vars();
        if x.len() != n {
            return Err(OptError::InvalidArgument {
                detail: format!("x length {} != A column count {n}", x.len()),
            });
        }
        Ok(self
            .a
            .iter()
            .map(|row| row.iter().zip(x.iter()).map(|(&ai, &xi)| ai * xi).sum())
            .collect())
    }

    /// Check if x satisfies all constraints.
    /// Returns false if x has wrong dimension.
    #[must_use]
    pub fn is_feasible(&self, x: &[f64]) -> bool {
        let Ok(ax) = self.evaluate(x) else {
            return false;
        };
        ax.iter()
            .zip(self.lb.iter().zip(self.ub.iter()))
            .all(|(&v, (&lo, &hi))| v >= lo - 1e-10 && v <= hi + 1e-10)
    }
}

/// Nonlinear constraint: lb <= fun(x) <= ub.
///
/// Matches `scipy.optimize.NonlinearConstraint(fun, lb, ub)`.
#[derive(Clone)]
pub struct NonlinearConstraint {
    /// Constraint function. Returns vector of constraint values.
    pub fun: fn(&[f64]) -> Vec<f64>,
    /// Lower bounds on fun(x).
    pub lb: Vec<f64>,
    /// Upper bounds on fun(x).
    pub ub: Vec<f64>,
}

impl NonlinearConstraint {
    /// Create a nonlinear constraint.
    pub fn new(fun: fn(&[f64]) -> Vec<f64>, lb: Vec<f64>, ub: Vec<f64>) -> Result<Self, OptError> {
        validate_interval_bounds(&lb, &ub)?;
        Ok(Self { fun, lb, ub })
    }

    /// Evaluate every declared component exactly once. A callback must return
    /// one value for each bound, including components with two infinite bounds.
    pub fn evaluate(&self, x: &[f64]) -> Result<Vec<f64>, OptError> {
        validate_interval_bounds(&self.lb, &self.ub)?;
        let values = (self.fun)(x);
        if values.len() != self.lb.len() {
            return Err(OptError::InvalidArgument {
                detail: format!(
                    "constraint returned {} values, expected {} bounds",
                    values.len(),
                    self.lb.len()
                ),
            });
        }
        Ok(values)
    }

    /// Evaluate fun(x) and check feasibility.
    #[must_use]
    pub fn is_feasible(&self, x: &[f64]) -> bool {
        let Ok(values) = self.evaluate(x) else {
            return false;
        };
        values
            .iter()
            .zip(self.lb.iter().zip(self.ub.iter()))
            .all(|(&v, (&lo, &hi))| v >= lo - 1e-10 && v <= hi + 1e-10)
    }
}

impl std::fmt::Debug for NonlinearConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonlinearConstraint")
            .field("lb", &self.lb)
            .field("ub", &self.ub)
            .field("fun", &"<function>")
            .finish()
    }
}

/// The `type` key of a SciPy constraint dict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintType {
    /// `fun(x) == 0` componentwise.
    Eq,
    /// `fun(x) >= 0` componentwise.
    Ineq,
}

/// Vector-valued constraint function. Errors terminate the optimizer unchanged,
/// including errors during finite differences or new-style object conversion.
pub type ConstraintFn<'a> = Box<dyn Fn(&[f64]) -> Result<Vec<f64>, OptError> + Send + Sync + 'a>;
/// Constraint Jacobian: one row per constraint component, one column per variable.
pub type ConstraintJacFn<'a> = Box<dyn Fn(&[f64]) -> Vec<Vec<f64>> + Send + Sync + 'a>;

/// A SciPy constraint dict `{'type': 'eq' | 'ineq', 'fun': fun, 'jac': jac}`, as `minimize`
/// takes through [`MinimizeOptions::constraints`]. Without `jac`, SLSQP differentiates `fun`
/// by forward differences with the step `gradient_eps`, as SciPy does with `eps`.
///
/// `LinearConstraint` and `NonlinearConstraint` convert with [`Constraint::from_linear`] and
/// [`Constraint::from_nonlinear`], exactly as SciPy's `new_constraint_to_old` does for SLSQP.
/// The converted constraints remember the object they came from ([`Constraint::origin`]):
/// COBYLA, like SciPy's, takes the original `LinearConstraint` / `NonlinearConstraint`.
pub struct Constraint<'a> {
    pub kind: ConstraintType,
    pub fun: ConstraintFn<'a>,
    pub jac: Option<ConstraintJacFn<'a>>,
    /// The new-style constraint this one was converted from, if any (`None` for a dict).
    pub origin: Option<ConstraintOrigin<'a>>,
}

/// A SciPy new-style constraint object.
#[derive(Debug, Clone, Copy)]
pub enum NewConstraint<'a> {
    Linear(&'a LinearConstraint),
    Nonlinear(&'a NonlinearConstraint),
}

/// Which `LinearConstraint` / `NonlinearConstraint` a converted [`Constraint`] came from, and
/// which piece of the conversion it is: `new_constraint_to_old` splits one object into an
/// equality constraint and an inequality constraint, numbered 0 and 1 in the order produced.
#[derive(Debug, Clone, Copy)]
pub struct ConstraintOrigin<'a> {
    pub object: NewConstraint<'a>,
    pub piece: usize,
}

impl<'a> Constraint<'a> {
    /// `fun(x) == 0`.
    pub fn eq(fun: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'a) -> Self {
        Self::try_eq(move |x| Ok(fun(x)))
    }

    /// A fallible equality constraint, with callback errors propagated by the solver.
    pub fn try_eq(fun: impl Fn(&[f64]) -> Result<Vec<f64>, OptError> + Send + Sync + 'a) -> Self {
        Self {
            kind: ConstraintType::Eq,
            fun: Box::new(fun),
            jac: None,
            origin: None,
        }
    }

    /// `fun(x) >= 0`.
    pub fn ineq(fun: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'a) -> Self {
        Self::try_ineq(move |x| Ok(fun(x)))
    }

    /// A fallible inequality constraint, with callback errors propagated by the solver.
    pub fn try_ineq(fun: impl Fn(&[f64]) -> Result<Vec<f64>, OptError> + Send + Sync + 'a) -> Self {
        Self {
            kind: ConstraintType::Ineq,
            fun: Box::new(fun),
            jac: None,
            origin: None,
        }
    }

    /// Attach the Jacobian of `fun` (one row per component).
    #[must_use]
    pub fn with_jac(mut self, jac: impl Fn(&[f64]) -> Vec<Vec<f64>> + Send + Sync + 'a) -> Self {
        self.jac = Some(Box::new(jac));
        self
    }

    /// Let a global solver distinguish a callback failure from a recoverable
    /// numerical failure of its local solver, without repeating a model call.
    pub(crate) fn track_errors<'b>(
        &'b self,
        error: &'b std::sync::OnceLock<OptError>,
    ) -> Constraint<'b> {
        Constraint {
            kind: self.kind,
            fun: Box::new(move |point| {
                (self.fun)(point).inspect_err(|failure| {
                    let _ = error.set(failure.clone());
                })
            }),
            jac: self.jac.as_ref().map(|jac| {
                let forwarded: ConstraintJacFn<'_> = Box::new(move |point| jac(point));
                forwarded
            }),
            origin: self.origin,
        }
    }

    /// SciPy `new_constraint_to_old` for `LinearConstraint(A, lb, ub)`: the rows with
    /// `lb == ub` become one equality constraint `A_eq·x − lb_eq`, the finite sides of the rest
    /// one inequality constraint `[A_lo·x − lb_lo, ub_hi − A_hi·x]`, both with the exact
    /// Jacobian.
    /// Malformed matrix or bound metadata is rejected before conversion.
    pub fn from_linear(con: &'a LinearConstraint) -> Result<Vec<Self>, OptError> {
        con.validate()?;
        let rows = move |x: &[f64]| con.evaluate(x);
        let jac = move |_: &[f64]| con.a.clone();
        Ok(split_constraint(
            &con.lb,
            &con.ub,
            rows,
            Some(jac),
            NewConstraint::Linear(con),
        ))
    }

    /// SciPy `new_constraint_to_old` for `NonlinearConstraint(fun, lb, ub)` (finite-difference
    /// Jacobian, as SciPy uses when `jac` is not callable).
    /// Bounds are checked without calling the model. Each later evaluation
    /// validates the original output before selecting equality or inequality rows.
    pub fn from_nonlinear(con: &'a NonlinearConstraint) -> Result<Vec<Self>, OptError> {
        validate_interval_bounds(&con.lb, &con.ub)?;
        let fun = move |x: &[f64]| con.evaluate(x);
        Ok(split_constraint(
            &con.lb,
            &con.ub,
            fun,
            None::<fn(&[f64]) -> Vec<Vec<f64>>>,
            NewConstraint::Nonlinear(con),
        ))
    }
}

/// Split `lb <= fun(x) <= ub` into SciPy's old-style equality and inequality constraints, each
/// remembering `object` as its origin.
fn split_constraint<'a, F, J>(
    lb: &[f64],
    ub: &[f64],
    fun: F,
    jac: Option<J>,
    object: NewConstraint<'a>,
) -> Vec<Constraint<'a>>
where
    F: Fn(&[f64]) -> Result<Vec<f64>, OptError> + Clone + Send + Sync + 'a,
    J: Fn(&[f64]) -> Vec<Vec<f64>> + Clone + Send + Sync + 'a,
{
    let is_eq: Vec<bool> = lb.iter().zip(ub).map(|(l, u)| l == u).collect();
    let below: Vec<usize> = (0..lb.len())
        .filter(|&i| !is_eq[i] && lb[i] != f64::NEG_INFINITY)
        .collect();
    let above: Vec<usize> = (0..ub.len())
        .filter(|&i| !is_eq[i] && ub[i] != f64::INFINITY)
        .collect();
    let eq_rows: Vec<usize> = (0..lb.len()).filter(|&i| is_eq[i]).collect();
    let mut out = Vec::new();
    if !eq_rows.is_empty() {
        let (rows, lo, f) = (eq_rows.clone(), lb.to_vec(), fun.clone());
        let mut c = Constraint {
            kind: ConstraintType::Eq,
            fun: Box::new(move |x: &[f64]| {
                let y = f(x)?;
                Ok(rows.iter().map(|&i| y[i] - lo[i]).collect())
            }),
            jac: None,
            origin: Some(ConstraintOrigin { object, piece: 0 }),
        };
        if let Some(j) = jac.clone() {
            let rows = eq_rows;
            c.jac = Some(Box::new(move |x: &[f64]| {
                let dy = j(x);
                rows.iter().map(|&i| dy[i].clone()).collect()
            }));
        }
        out.push(c);
    }
    if !below.is_empty() || !above.is_empty() {
        let (lo, hi) = (lb.to_vec(), ub.to_vec());
        let (b1, a1) = (below.clone(), above.clone());
        let piece = out.len();
        let mut c = Constraint {
            kind: ConstraintType::Ineq,
            fun: Box::new(move |x: &[f64]| {
                let y = fun(x)?;
                Ok(b1
                    .iter()
                    .map(|&i| y[i] - lo[i])
                    .chain(a1.iter().map(|&i| hi[i] - y[i]))
                    .collect())
            }),
            jac: None,
            origin: Some(ConstraintOrigin { object, piece }),
        };
        if let Some(j) = jac {
            c.jac = Some(Box::new(move |x: &[f64]| {
                let dy = j(x);
                below
                    .iter()
                    .map(|&i| dy[i].clone())
                    .chain(
                        above
                            .iter()
                            .map(|&i| dy[i].iter().map(|v| -v).collect::<Vec<f64>>()),
                    )
                    .collect()
            }));
        }
        out.push(c);
    }
    out
}

impl std::fmt::Debug for Constraint<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("kind", &self.kind)
            .field("fun", &"<function>")
            .field("jac", &self.jac.as_ref().map(|_| "<function>"))
            .field("origin", &self.origin)
            .finish()
    }
}
