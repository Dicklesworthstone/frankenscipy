#![forbid(unsafe_code)]

pub mod api;
pub mod bdf;
pub mod bvp;
mod collocation;
pub mod complex;
pub mod lebedev;
pub mod lsoda;
pub mod qmc;
pub mod quad;
mod quadpack;
pub mod radau;
pub mod rk;
pub mod solver;
pub mod step_size;
pub mod validation;

pub use api::{
    DenseJacobian, EventFn, EventSpec, JacobianCallback, LsodaSolver, LsodaSolverConfig,
    OdePortfolioResult, OdeSolution, OdeStiffnessProbe, SolveIvpOptions, SolveIvpResult,
    SolverKind, SparseJacobian, force_next_casp_first_attempt_failure, probe_ode_stiffness,
    solve_ivp, solve_ivp_many, solve_ivp_with_audit, solve_ivp_with_casp,
    solve_ivp_with_casp_portfolio, solve_ivp_with_casp_portfolio_and_audit, try_solve_ivp,
    try_solve_ivp_with_audit,
};
pub use bdf::{BdfSolver, BdfSolverConfig, SparseJacFn};
pub use bvp::{BvpBcJac, BvpError, BvpFunJac, BvpOptions, BvpResult, solve_bvp, solve_bvp_many};
pub use complex::{ComplexOdeResult, complex_ode, complex_ode_with_method};
pub use fsci_runtime::{StiffnessConditionState, StiffnessDetector};
pub use lebedev::{LebedevRule, lebedev_rule};
pub use lsoda::{JacFn, LsodaMethod};
pub use quad::{
    ComplexQuadInfo, ComplexQuadResult, CompositeQuadResult, CubatureOptions, CubatureRegion,
    CubatureResult, CubatureRule, CubatureScalarResult, CubatureStatus, DblquadOptions,
    DblquadResult, LogQuadResult, NquadRange, NsumResult, QmcQuadOptions, QmcQuadResult, QuadInfo,
    QuadOptions, QuadResult, QuadVecNorm, QuadVecOptions, QuadVecResult, QuadVecRule, QuadWeight,
    QuadWeightOptions, cubature, cubature_scalar, cumulative_simpson, cumulative_simpson_axis_2d,
    cumulative_trapezoid, cumulative_trapezoid_axis_2d, cumulative_trapezoid_initial,
    cumulative_trapezoid_uniform, dblquad, dblquad_many, dblquad_rect, fixed_quad,
    gauss_kronrod_quad, gauss_legendre, line_integral, monte_carlo_integrate, newton_cotes,
    newton_cotes_quad, nquad, nquad_many, nquad_with_ranges, nsum, qmc_quad, qmc_quad_with_options,
    quad, quad_complex, quad_complex_full_output, quad_explain, quad_full_inf, quad_full_output,
    quad_inf, quad_many, quad_neg_inf, quad_points, quad_vec, quad_vec_with_options, quad_weighted,
    quad_weighted_full_output, romb, romb_func, romberg, simpson, simpson_axis_2d,
    simpson_irregular, simpson_uniform, tanhsinh, tanhsinh_log, tplquad, tplquad_many,
    tplquad_rect, trapezoid, trapezoid_axis_2d, trapezoid_irregular, trapezoid_richardson,
    trapezoid_uniform,
};
pub use radau::{RadauSolver, RadauSolverConfig};
pub use rk::{
    ButcherTableau, DOP853_TABLEAU, RK23_TABLEAU, RK45_TABLEAU, RkSolver, RkSolverConfig,
};
pub use solver::{OdeSolver, OdeSolverState, StepFailure, StepOutcome};
pub use step_size::{InitialStepRequest, JacobianSparsity, StepRhsFn, select_initial_step};
pub use validation::{
    EPS, HARDENED_MAX_NFEV, HARDENED_MAX_STATE_DIM, HARDENED_MAX_STEPS, IntegrateValidationError,
    MIN_RTOL, SyncSharedAuditLedger, ToleranceValue, ToleranceWarning, ValidatedTolerance,
    check_hardened_integrate_cap, hardened_integrate_caps, sync_audit_ledger, validate_first_step,
    validate_first_step_with_audit, validate_max_step, validate_max_step_with_audit, validate_tol,
    validate_tol_with_audit, with_hardened_integrate_caps, with_hardened_step_cap,
};

/// SciPy-compatible alias for explicit Runge-Kutta 5(4) solver, matching `scipy.integrate.RK45`.
pub type RK45 = RkSolver;

/// SciPy-compatible alias for explicit Runge-Kutta 3(2) solver, matching `scipy.integrate.RK23`.
pub type RK23 = RkSolver;

/// SciPy-compatible alias for Dormand-Prince 8(5,3) solver, matching `scipy.integrate.DOP853`.
pub type DOP853 = RkSolver;

/// SciPy-compatible alias for Radau IIA implicit Runge-Kutta solver, matching `scipy.integrate.Radau`.
pub type Radau<'a> = RadauSolver<'a>;

/// SciPy-compatible alias for BDF multi-step solver, matching `scipy.integrate.BDF`.
pub type BDF<'a> = BdfSolver<'a>;

/// SciPy-compatible alias for continuous solution output, matching `scipy.integrate.DenseOutput`.
pub type DenseOutput = OdeSolution;

/// SciPy-compatible alias for the LSODA stepper, matching `scipy.integrate.LSODA`: ODEPACK's
/// LSODA as SciPy 1.17.1 runs it (see [`LsodaSolver`] and [`lsoda`]).
pub type LSODA<'a> = LsodaSolver<'a>;

/// Object-oriented ODE integrator interface, matching `scipy.integrate.ode`.
#[derive(Debug)]
pub struct Ode<F> {
    pub fun: F,
    pub t: f64,
    pub y: Vec<f64>,
    /// Outcome of the last `integrate` call; read through [`Ode::successful`].
    success: bool,
}

impl<F: FnMut(f64, &[f64]) -> Vec<f64>> Ode<F> {
    pub fn new(fun: F) -> Self {
        Self {
            fun,
            t: 0.0,
            y: Vec::new(),
            // status: no integrate call yet; SciPy's vode __init__ sets success = 1
            success: true,
        }
    }

    pub fn set_initial_value(&mut self, y: &[f64], t: f64) -> &mut Self {
        self.y = y.to_vec();
        self.t = t;
        // status: reset on set_initial_value, as SciPy's vode reset() sets success = 1
        self.success = true;
        self
    }

    /// Integrate to `t_target`. On failure the state is left at the last time the
    /// solver reached and [`Ode::successful`] returns false, as in SciPy.
    pub fn integrate(&mut self, t_target: f64) -> Result<&[f64], IntegrateValidationError> {
        let result = {
            let options = SolveIvpOptions {
                t_span: (self.t, t_target),
                y0: &self.y,
                ..SolveIvpOptions::default()
            };
            solve_ivp(&mut self.fun, &options)
        };
        let res = match result {
            Ok(res) => res,
            Err(err) => {
                self.success = false;
                return Err(err);
            }
        };
        // br-szq1n.7: this used to ignore `res.success` and always advance `t` to
        // `t_target`, while `successful()` returned a literal `true`.
        self.success = res.success;
        if let (Some(&t_reached), Some(last)) = (res.t.last(), res.y.last()) {
            self.y = last.clone();
            self.t = t_reached;
        }
        Ok(&self.y)
    }

    /// Whether the last `integrate` call reached its target time.
    pub fn successful(&self) -> bool {
        self.success
    }
}

/// SciPy-compatible alias for object-oriented ODE integrator, matching `scipy.integrate.ode`.
#[allow(non_camel_case_types)]
pub type ode<F> = Ode<F>;

// SciPy's `IntegrationWarning` is `WarningCategory::IntegrationWarning`, raised by `quad` (and
// the routines built on it) when QUADPACK stops short. SciPy's `ODEintWarning` has no
// counterpart: where SciPy warns and returns the rows it could not compute, `odeint` returns
// `IntegrateValidationError::IntegrationFailed`.
pub use fsci_runtime::{Warning, WarningCategory, catch_warnings};

/// `odeint`'s default `rtol` and `atol` (`_odepackmodule.c`: `tol = 1.49012e-8`).
const ODEINT_TOL: f64 = 1.49012e-8;
/// `odeint`'s default `mxstep`: steps allowed per output time.
const ODEINT_MXSTEP: usize = 500;

/// Error control, step limits, and Jacobian structure for [`odeint_with_options`].
#[derive(Debug, Clone)]
pub struct OdeintOptions<'a> {
    /// Scalar or per-component relative tolerance (SciPy's `rtol`).
    pub rtol: ToleranceValue,
    /// Scalar or per-component absolute tolerance (SciPy's `atol`).
    pub atol: ToleranceValue,
    /// Signed initial step; zero lets LSODA choose one (`h0`).
    pub h0: f64,
    /// Largest absolute step; zero means unbounded (`hmax`).
    pub hmax: f64,
    /// Critical times in integration order (SciPy's `tcrit`). LSODA may interpolate
    /// past an output time but never steps across the next barrier. A barrier
    /// between outputs is visited internally and adds no row to the result.
    /// A barrier beyond the last output can limit overshoot there as well.
    pub tcrit: &'a [f64],
    /// Internal steps allowed between consecutive output times. Zero selects
    /// ODEPACK's default of 500 (`mxstep`).
    pub mxstep: usize,
    /// Maximum Adams order (`mxordn`, default 12). Zero selects 12; values
    /// above 12 are capped. Lower orders can be useful for nonsmooth models.
    pub mxordn: usize,
    /// Maximum BDF order (`mxords`, default 5). Zero selects 5; values above
    /// 5 are capped. The ceiling also applies after a stiffness-driven switch.
    pub mxords: usize,
    /// Callable Jacobian in the time-first [`JacFn`] convention. Without one
    /// LSODA estimates derivatives by finite differences. Fixed matrices are
    /// supported by BDF and Radau; LSODA requires a callback.
    pub jac: Option<DenseJacobian<'a>>,
    /// Optional (lower, upper) bandwidths (SciPy's `ml`, `mu`). The stiff
    /// solver uses banded storage and factorization. A supplied Jacobian then
    /// has `lower + upper + 1` rows, with J[i,j] at `jac[upper + i - j][j]`.
    pub bandwidth: Option<(usize, usize)>,
}

impl Default for OdeintOptions<'_> {
    fn default() -> Self {
        Self {
            rtol: ToleranceValue::Scalar(ODEINT_TOL),
            atol: ToleranceValue::Scalar(ODEINT_TOL),
            h0: 0.0,
            hmax: 0.0,
            tcrit: &[],
            mxstep: 0,
            mxordn: 12,
            mxords: 5,
            jac: None,
            bandwidth: None,
        }
    }
}

/// LSODA diagnostics at each requested output after the initial row.
///
/// All vectors have `t.len().saturating_sub(1)` entries. Internal steps can
/// overshoot an output and supply several rows by interpolation, so counters
/// and step sizes can repeat. Leading repeated initial times have zero counts,
/// zero step size, `tcur = tsw = t[0]`, and no method used yet.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OdeintDiagnostics {
    /// Signed size of the last accepted internal step.
    pub hu: Vec<f64>,
    /// Internal time reached, not the requested interpolation time.
    pub tcur: Vec<f64>,
    /// Time of the last Adams/BDF switch, or the initial time if none.
    pub tsw: Vec<f64>,
    /// Cumulative number of accepted internal steps.
    pub nst: Vec<usize>,
    /// Cumulative RHS evaluations, including finite-difference Jacobians.
    pub nfe: Vec<usize>,
    /// Cumulative Jacobian evaluations (and LU factorizations).
    pub nje: Vec<usize>,
    /// Order of the last accepted internal step, or zero before integration.
    pub nqu: Vec<usize>,
    /// Method of the last accepted step; `None` before integration.
    pub mused: Vec<Option<LsodaMethod>>,
}

impl OdeintDiagnostics {
    fn record_initial(&mut self, t: f64) {
        self.hu.push(0.0);
        self.tcur.push(t);
        self.tsw.push(t);
        self.nst.push(0);
        self.nfe.push(0);
        self.nje.push(0);
        self.nqu.push(0);
        self.mused.push(None);
    }

    fn record(&mut self, core: &lsoda::Lsoda<'_>) {
        self.hu.push(core.hu());
        self.tcur.push(core.tcur());
        self.tsw.push(core.tsw());
        self.nst.push(core.nst());
        self.nfe.push(core.nfe());
        self.nje.push(core.nje());
        self.nqu.push(core.nqu());
        self.mused.push(core.method_used());
    }
}

/// Solution rows and the adaptive solver history from [`odeint_full_output`].
#[derive(Debug, Clone, PartialEq)]
pub struct OdeintFullOutput {
    /// One state vector for every requested time, including the initial state.
    pub y: Vec<Vec<f64>>,
    pub diagnostics: OdeintDiagnostics,
}

/// Legacy `odeint`-style interface.
///
/// `scipy.integrate.odeint(func, y0, t)` at its defaults: ODEPACK's LSODA (the port in
/// [`lsoda`], automatic Adams/BDF switching, finite-difference Jacobian) at
/// `rtol = atol = 1.49012e-8`, `mxstep = 500`, called once per output time with `itask = 1`,
/// so the solver steps past each `t[i]` and interpolates `y(t[i])` from its Nordsieck history,
/// exactly as SciPy's `_odepackmodule.c` drives it. The first row is `y0` (repeated for every
/// leading time equal to `t[0]`); `t` may increase or decrease, with repeats.
///
/// Where SciPy warns (`ODEintWarning`) and returns rows it could not compute, this returns
/// [`IntegrateValidationError::IntegrationFailed`] naming ODEPACK's reason.
///
/// # Errors
/// An empty or non-finite `y0`, a non-finite or non-monotonic `t`
/// ([`IntegrateValidationError::TEvalNotSorted`], SciPy's `ValueError`), a right-hand side of
/// the wrong length, and ODEPACK failures.
pub fn odeint<F>(
    func: &mut F,
    y0: &[f64],
    t: &[f64],
) -> Result<Vec<Vec<f64>>, IntegrateValidationError>
where
    F: FnMut(&[f64], f64) -> Vec<f64>,
{
    odeint_with_options(func, y0, t, &OdeintOptions::default())
}

/// Integrate at the requested output times with configurable ODEPACK controls.
///
/// LSODA advances with the same persistent Adams/BDF history and interpolates
/// each requested output as in [`odeint`]. For component `i` the local error
/// weight is `rtol[i] * abs(y[i]) + atol[i]`. Either tolerance can be scalar.
/// Pure absolute or relative error control is supported provided the weight
/// stays positive. Decreasing times and repeated outputs are supported.
///
/// # Errors
/// In addition to [`odeint`]'s errors, rejects invalid tolerances, step limits,
/// critical times, bandwidths, and malformed Jacobians.
pub fn odeint_with_options<F>(
    func: &mut F,
    y0: &[f64],
    t: &[f64],
    options: &OdeintOptions<'_>,
) -> Result<Vec<Vec<f64>>, IntegrateValidationError>
where
    F: FnMut(&[f64], f64) -> Vec<f64>,
{
    odeint_impl(func, y0, t, options, None)
}

/// Integrate with LSODA's per-output diagnostic history.
///
/// This exposes the meaningful successful-run fields of SciPy's
/// `odeint(..., full_output=True)` dictionary: `hu`, `tcur`, `tsw`, `nst`,
/// `nfe`, `nje`, `nqu`, and `mused`. The numerical solve and callback sequence
/// are identical to [`odeint_with_options`]; collecting diagnostics makes no
/// additional model evaluations. The ordinary entry points allocate no history.
///
/// # Errors
/// The same errors as [`odeint_with_options`]. Failed integrations return an
/// error, rather than partial rows or uninitialized diagnostic entries.
pub fn odeint_full_output<F>(
    func: &mut F,
    y0: &[f64],
    t: &[f64],
    options: &OdeintOptions<'_>,
) -> Result<OdeintFullOutput, IntegrateValidationError>
where
    F: FnMut(&[f64], f64) -> Vec<f64>,
{
    let mut diagnostics = OdeintDiagnostics::default();
    let y = odeint_impl(func, y0, t, options, Some(&mut diagnostics))?;
    Ok(OdeintFullOutput { y, diagnostics })
}

fn odeint_impl<F>(
    func: &mut F,
    y0: &[f64],
    t: &[f64],
    options: &OdeintOptions<'_>,
    mut diagnostics: Option<&mut OdeintDiagnostics>,
) -> Result<Vec<Vec<f64>>, IntegrateValidationError>
where
    F: FnMut(&[f64], f64) -> Vec<f64>,
{
    if options.jac.as_ref().is_some_and(DenseJacobian::is_constant) {
        return Err(IntegrateValidationError::LsodaConstantJacobian);
    }
    if t.is_empty() {
        return Ok(vec![]);
    }
    if y0.is_empty() {
        return Err(IntegrateValidationError::EmptyY0);
    }
    if y0.iter().any(|value| !value.is_finite()) {
        return Err(IntegrateValidationError::NonFiniteY0);
    }
    if t.iter().any(|value| !value.is_finite()) {
        return Err(IntegrateValidationError::NonFiniteSpan);
    }
    let increasing = t.windows(2).all(|w| w[1] >= w[0]);
    let decreasing = t.windows(2).all(|w| w[1] <= w[0]);
    if !increasing && !decreasing {
        return Err(IntegrateValidationError::TEvalNotSorted);
    }

    let before = |left: f64, right: f64| {
        if increasing {
            left < right
        } else {
            left > right
        }
    };
    if options.tcrit.iter().any(|ti| !ti.is_finite())
        || options.tcrit.windows(2).any(|w| before(w[1], w[0]))
        || options.tcrit.first().is_some_and(|&ti| before(ti, t[0]))
    {
        return Err(IntegrateValidationError::IntegrationFailed {
            message:
                "odeint tcrit must be finite, start at or beyond t[0], and follow integration order"
                    .into(),
        });
    }

    // ODEPACK accepts pure absolute error control (rtol = 0). Do not apply
    // solve_ivp's relative-tolerance floor to this driver.
    let tolerance = |name: &str, value: &ToleranceValue| {
        let values = match value {
            ToleranceValue::Scalar(v) => std::slice::from_ref(v),
            ToleranceValue::Vector(values) => values.as_slice(),
        };
        if values.len() != 1 && values.len() != y0.len() {
            return Err(IntegrateValidationError::IntegrationFailed {
                message: format!("odeint {name} must have length 1 or {}", y0.len()),
            });
        }
        if values.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(IntegrateValidationError::IntegrationFailed {
                message: format!("odeint {name} must be finite and non-negative"),
            });
        }
        Ok(values.to_vec())
    };
    let rtol = tolerance("rtol", &options.rtol)?;
    let atol = tolerance("atol", &options.atol)?;
    if !options.h0.is_finite() {
        return Err(IntegrateValidationError::NonFiniteFirstStep);
    }
    if !options.hmax.is_finite() || options.hmax < 0.0 {
        return Err(IntegrateValidationError::IntegrationFailed {
            message: "odeint hmax must be finite and non-negative".to_owned(),
        });
    }
    if let Some((lower, upper)) = options.bandwidth
        && (lower >= y0.len() || upper >= y0.len())
    {
        return Err(IntegrateValidationError::InvalidJacobianBandwidth {
            lower,
            upper,
            dimension: y0.len(),
        });
    }

    // SciPy copies y0 into every row whose time equals t[0], then calls LSODA for the rest.
    let t0count = t.iter().take_while(|&&ti| ti == t[0]).count();
    let mut rows = vec![y0.to_vec(); t0count];
    if let Some(history) = diagnostics.as_deref_mut() {
        for _ in 1..t0count {
            history.record_initial(t[0]);
        }
    }
    if t0count == t.len() {
        return Ok(rows);
    }
    let max_steps = if options.mxstep == 0 {
        ODEINT_MXSTEP
    } else {
        options.mxstep
    };
    let mut core = lsoda::Lsoda::new(
        y0.len(),
        lsoda::LsodaSetup {
            rtol,
            atol,
            h0: options.h0,
            hmax: options.hmax,
            mxstep: max_steps,
            jac: options.jac.clone(),
            bandwidth: options.bandwidth,
        },
    );
    core.set_order_limits(options.mxordn, options.mxords);
    // odeint's func(y, t) as ODEPACK's f(t, y).
    let mut rhs = |ti: f64, yi: &[f64]| func(yi, ti);
    let mut y = y0.to_vec();
    let mut t_reached = t[0];
    let mut barriers = options.tcrit.iter().copied().peekable();
    while barriers.next_if_eq(&t_reached).is_some() {}
    for &tout in &t[t0count..] {
        let steps_at_previous_output = core.nst();
        while tout != t_reached {
            let next_barrier = barriers.peek().copied();
            let target = match next_barrier {
                Some(tcrit) if before(tcrit, tout) => tcrit,
                _ => tout,
            };
            let task = if next_barrier.is_some() {
                lsoda::Task::InterpolateToTcrit
            } else {
                lsoda::Task::Interpolate
            };
            // Interior barriers share the budget of this output interval.
            core.set_step_budget(max_steps.saturating_sub(core.nst() - steps_at_previous_output));
            if let Err(failure) = core.call(
                &mut rhs,
                &mut y,
                &mut t_reached,
                target,
                task,
                next_barrier.unwrap_or(target),
            ) {
                if let lsoda::LsodaFailure::Callback(StepFailure::InvalidJacobian(err)) = failure {
                    return Err(err);
                }
                return Err(IntegrateValidationError::IntegrationFailed {
                    message: format!(
                        "{} (reached {} of {} requested times; stopped at t = {t_reached})",
                        failure.message(),
                        rows.len(),
                        t.len()
                    ),
                });
            }
            while barriers.next_if_eq(&t_reached).is_some() {}
        }
        rows.push(y.clone());
        if let Some(history) = diagnostics.as_deref_mut() {
            history.record(&core);
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    // br-szq1n.7: y' = y^2, y(0) = 1 blows up at t = 1, so integrating to t = 2 must
    // fail. `successful()` used to be a literal `true`.
    #[test]
    fn ode_successful_reports_failure_on_finite_time_blowup() {
        let mut ok = Ode::new(|_t: f64, y: &[f64]| vec![-y[0]]);
        ok.set_initial_value(&[1.0], 0.0);
        ok.integrate(1.0).expect("decay integrates");
        assert!(ok.successful(), "exponential decay must succeed");
        assert!((ok.t - 1.0).abs() < 1e-12);

        let mut blowup = Ode::new(|_t: f64, y: &[f64]| vec![y[0] * y[0]]);
        blowup.set_initial_value(&[1.0], 0.0);
        let _ = blowup.integrate(2.0);
        assert!(
            !blowup.successful(),
            "y' = y^2 from y(0)=1 cannot reach t = 2"
        );
        assert!(
            blowup.t < 1.0 + 1e-6,
            "state must stay at the time reached, got t = {}",
            blowup.t
        );
    }

    #[test]
    fn odeint_visits_interior_barriers_in_both_directions() {
        for sign in [1.0, -1.0] {
            let times = [0.0, 0.125 * sign, 0.125 * sign, 0.375 * sign, sign];
            let tcrit = [0.0, 0.25 * sign, 0.25 * sign, sign];
            let options = OdeintOptions {
                h0: 0.8 * sign,
                tcrit: &tcrit,
                ..Default::default()
            };
            let mut calls = Vec::new();
            let rows = odeint_with_options(
                &mut |_, ti| {
                    calls.push(sign * ti);
                    vec![1.0]
                },
                &[0.0],
                &times,
                &options,
            )
            .unwrap();
            assert_eq!(rows.len(), times.len());
            for (row, ti) in rows.iter().zip(times) {
                assert!((row[0] - ti).abs() < 2e-13);
            }
            let first_crossing = calls.iter().position(|&ti| ti > 0.25).unwrap();
            assert!(
                calls[..first_crossing]
                    .iter()
                    .any(|&ti| (ti - 0.25).abs() < 2e-14)
            );
            assert!(calls.iter().all(|&ti| ti <= 1.0));
            assert!(calls.iter().any(|&ti| (ti - 1.0).abs() < 2e-14));
        }
    }

    #[test]
    fn odeint_caps_overshoot_when_rhs_is_defined_only_through_a_critical_time() {
        // The requested rows stop before the domain boundary. Even the first
        // trial step must respect the boundary while interpolating these rows.
        let tcrit = [1.0];
        let mut rhs = |_: &[f64], ti: f64| vec![if ti <= 1.0 { 1.0 } else { f64::NAN }];
        let times = [0.0, 0.3, 0.9];
        let mut options = OdeintOptions {
            h0: 2.0,
            ..Default::default()
        };
        assert!(odeint_with_options(&mut rhs, &[0.0], &times, &options).is_err());
        options.tcrit = &tcrit;
        let rows = odeint_with_options(&mut rhs, &[0.0], &times, &options).unwrap();
        for (row, ti) in rows.iter().zip(times) {
            assert!((row[0] - ti).abs() < 2e-14);
        }
    }

    #[test]
    fn odeint_never_rounds_the_first_trial_past_a_barrier_across_zero() {
        for sign in [1.0, -1.0] {
            let start = -sign;
            let end = 0.1 * sign;
            let tcrit = [end];
            let options = OdeintOptions {
                h0: 2.0 * sign,
                tcrit: &tcrit,
                ..Default::default()
            };
            let rows = odeint_with_options(
                &mut |_, ti| {
                    assert!(ti * sign <= 0.1, "RHS sampled outside its domain at {ti}");
                    vec![1.0]
                },
                &[0.0],
                &[start, end],
                &options,
            )
            .unwrap();
            assert!((rows[1][0] - 1.1 * sign).abs() < 2e-14);
        }
    }

    #[test]
    fn odeint_interpolates_a_stiff_solution_between_critical_times() {
        let times = [0.0, 0.001, 0.04, 0.32, 0.8, 1.0];
        let options = OdeintOptions {
            tcrit: &[0.025, 0.25, 1.0],
            ..Default::default()
        };
        let rows = odeint_with_options(
            &mut |y, ti| {
                assert!(ti <= 1.0);
                vec![-1000.0 * (y[0] - ti.cos()) - ti.sin()]
            },
            &[0.0],
            &times,
            &options,
        )
        .unwrap();
        for (row, ti) in rows.iter().zip(times) {
            let exact = ti.cos() - (-1000.0 * ti).exp();
            assert!(
                (row[0] - exact).abs() < 3e-7,
                "t={ti}, got {}, expected {exact}",
                row[0]
            );
        }
    }

    #[test]
    fn odeint_handles_short_time_units_without_extrapolating() {
        let unit = 1e-170;
        for sign in [1.0, -1.0] {
            let times = [0.0, sign * 0.2 * unit, sign * 0.7 * unit, sign * unit];
            let barriers = [sign * 0.375 * unit, sign * unit];
            for tcrit in [&[][..], &barriers[..]] {
                for h0 in [0.0, sign * unit / 128.0] {
                    let options = OdeintOptions {
                        tcrit,
                        h0,
                        ..Default::default()
                    };
                    let mut samples = Vec::new();
                    let rows = odeint_with_options(
                        &mut |y, ti| {
                            samples.push(sign * ti / unit);
                            vec![0.25 * y[0] * y[0] / unit]
                        },
                        &[1.0],
                        &times,
                        &options,
                    )
                    .unwrap();
                    for (row, ti) in rows.iter().zip(times) {
                        let exact = 1.0 / (1.0 - 0.25 * ti / unit);
                        assert!(
                            (row[0] - exact).abs() < 5e-7,
                            "got {}, expected {exact}",
                            row[0]
                        );
                    }
                    if !tcrit.is_empty() {
                        assert!(samples.iter().any(|&u| (u - 0.375).abs() < 2e-13));
                        assert!(samples.iter().all(|&u| u <= 1.0));
                    }
                }
            }
            let wrong_direction = OdeintOptions {
                h0: -sign * unit,
                ..Default::default()
            };
            let err = odeint_with_options(
                &mut |_, _| panic!("initial step has the wrong sign"),
                &[1.0],
                &times,
                &wrong_direction,
            )
            .unwrap_err();
            assert!(
                matches!(err, IntegrateValidationError::IntegrationFailed { message }
                if message.contains("h0 points away"))
            );
        }
    }

    #[test]
    fn odeint_keeps_one_step_budget_between_requested_times() {
        let options = OdeintOptions {
            tcrit: &[0.25, 0.5, 1.0],
            h0: 0.25,
            mxstep: 1,
            ..Default::default()
        };
        let mut rhs = |_: &[f64], _: f64| vec![1.0];
        let err = odeint_with_options(&mut rhs, &[0.0], &[0.0, 1.0], &options).unwrap_err();
        assert!(
            matches!(err, IntegrateValidationError::IntegrationFailed { message }
            if message.contains("Excess work"))
        );
        let rows = odeint_with_options(&mut rhs, &[0.0], &[0.0, 0.25, 0.5], &options).unwrap();
        assert!((rows[2][0] - 0.5).abs() < 2e-14);
    }

    #[test]
    fn odeint_rejects_invalid_critical_times_before_evaluating_rhs() {
        for (times, tcrit) in [
            ([0.0, 1.0], [0.75, 0.25]),
            ([0.0, -1.0], [-0.75, -0.25]),
            ([0.0, 1.0], [-0.25, 0.5]),
            ([0.0, -1.0], [0.25, -0.5]),
            ([0.0, 1.0], [0.5, f64::NAN]),
        ] {
            let options = OdeintOptions {
                tcrit: &tcrit,
                ..Default::default()
            };
            let err = odeint_with_options(
                &mut |_, _| panic!("invalid critical times must be rejected before stepping"),
                &[1.0],
                &times,
                &options,
            )
            .unwrap_err();
            assert!(
                matches!(err, IntegrateValidationError::IntegrationFailed { message }
                if message.contains("tcrit"))
            );
        }
    }

    #[test]
    fn odeint_errors_instead_of_truncating_on_failure() {
        let err = odeint(
            &mut |y: &[f64], _t| vec![y[0] * y[0]],
            &[1.0],
            &[0.0, 0.5, 2.0],
        )
        .expect_err("odeint cannot reach t = 2 past the blow-up at t = 1");
        assert!(
            matches!(err, IntegrateValidationError::IntegrationFailed { .. }),
            "unexpected error {err:?}"
        );
        // Positive arm: every requested time is returned for a solvable problem.
        let ok = odeint(&mut |y: &[f64], _t| vec![-y[0]], &[1.0], &[0.0, 0.5, 2.0]).expect("decay");
        assert_eq!(ok.len(), 3);
        assert!(
            (ok[2][0] - (-2.0_f64).exp()).abs() < 1e-6,
            "y(2) = {}",
            ok[2][0]
        );
    }

    #[test]
    fn odeint_rejects_fixed_jacobians_before_any_rhs_evaluation() {
        let options = OdeintOptions {
            jac: Some(DenseJacobian::constant(vec![vec![-1.0]])),
            ..Default::default()
        };
        for times in [&[][..], &[0.0][..], &[0.0, 1.0][..]] {
            let error = odeint_with_options(
                &mut |_, _| panic!("fixed LSODA Jacobian must be rejected before stepping"),
                &[1.0],
                times,
                &options,
            )
            .unwrap_err();
            assert_eq!(error, IntegrateValidationError::LsodaConstantJacobian);
        }
    }

    #[test]
    fn odeint_single_point_rejects_empty_initial_state() {
        let err = odeint(&mut |_y, _t| Vec::new(), &[], &[0.0])
            .expect_err("single-point odeint should validate empty y0");
        assert_eq!(err, IntegrateValidationError::EmptyY0);
    }

    #[test]
    fn odeint_single_point_rejects_non_finite_initial_state() {
        let err = odeint(&mut |_y, _t| vec![0.0], &[f64::NAN], &[0.0])
            .expect_err("single-point odeint should validate y0");
        assert_eq!(err, IntegrateValidationError::NonFiniteY0);
    }

    fn assert_rows_bits(label: &str, rows: &[Vec<f64>], want: &[f64]) {
        assert_eq!(rows.len(), want.len(), "{label}: rows");
        for (i, (row, w)) in rows.iter().zip(want).enumerate() {
            assert_eq!(
                row[0].to_bits(),
                w.to_bits(),
                "{label} row {i}: fsci {:?}, SciPy {w:?}",
                row[0]
            );
        }
    }

    /// `scipy.integrate.odeint` 1.17.1 at its defaults (rtol = atol = 1.49012e-8, LSODA with
    /// itask = 1 per output time, finite-difference Jacobian): every row is ODEPACK's
    /// interpolation (DINTDY) at that time, printed by SciPy and asserted bit for bit (n = 1,
    /// so no LAPACK arithmetic is involved).
    #[test]
    fn odeint_rows_are_scipys_lsoda_interpolants() {
        let t = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0];
        let rows = odeint(&mut |y: &[f64], t: f64| vec![-y[0] * t.cos()], &[1.0], &t)
            .expect("nonstiff odeint");
        assert_rows_bits(
            "cos decay",
            &rows,
            &[
                1.0,
                0.6191388879730072,
                0.43107590913850996,
                0.4028070605001435,
                2.608887530046163,
                1.7229206092686842,
            ],
        );
        let rows = odeint(
            &mut |y: &[f64], t: f64| vec![-1000.0 * (y[0] - t.cos())],
            &[0.0],
            &t,
        )
        .expect("stiff odeint");
        assert_rows_bits(
            "stiff cos",
            &rows,
            &[
                0.0,
                0.8780611083804218,
                0.541143235584491,
                -0.41523712836919385,
                0.2827029769136198,
                -0.8396147102545395,
            ],
        );
    }

    /// Repeated output times are allowed (SciPy copies y0 for every leading t0 and
    /// interpolates again for a repeated later time), and so is a decreasing grid.
    #[test]
    fn odeint_repeated_and_decreasing_times_match_scipy() {
        let rows = odeint(
            &mut |y: &[f64], t: f64| vec![-1000.0 * (y[0] - t.cos())],
            &[0.0],
            &[0.0, 0.0, 1.0, 1.0, 3.0],
        )
        .expect("repeated times");
        assert_rows_bits(
            "repeated",
            &rows,
            &[
                0.0,
                0.0,
                0.5411432355845051,
                0.5411432355845051,
                -0.9898503878100214,
            ],
        );
        let rows = odeint(
            &mut |y: &[f64], t: f64| vec![-y[0] * t.cos()],
            &[1.0],
            &[3.0, 2.0, 0.0],
        )
        .expect("decreasing times");
        assert_rows_bits(
            "decreasing",
            &rows,
            &[1.0, 0.4638577416108029, 1.1515629173033617],
        );
    }

    #[test]
    fn odeint_single_point_rejects_non_finite_time() {
        let err = odeint(&mut |_y, _t| vec![0.0], &[1.0], &[f64::NAN])
            .expect_err("single-point odeint should validate t");
        assert_eq!(err, IntegrateValidationError::NonFiniteSpan);
    }

    #[test]
    fn hardened_integrate_resource_cap_boundary_and_audit() {
        use fsci_runtime::{AuditAction, OdeSolverPortfolio, RuntimeMode};

        assert_eq!(HARDENED_MAX_STATE_DIM, 100_000);
        assert_eq!(HARDENED_MAX_STEPS, 100_000);
        assert_eq!(HARDENED_MAX_NFEV, 1_000_000);

        // 1. State dimension cap at HARDENED_MAX_STATE_DIM + 1 fails closed before solver/probe allocation
        let big_y0 = vec![1.0_f64; HARDENED_MAX_STATE_DIM + 1];
        let ledger = sync_audit_ledger();
        let err = solve_ivp_with_audit(
            &mut |_t, _y| panic!("RHS must not be evaluated when state dimension exceeds cap"),
            &SolveIvpOptions {
                t_span: (0.0, 1.0),
                y0: &big_y0,
                mode: RuntimeMode::Hardened,
                ..SolveIvpOptions::default()
            },
            &ledger,
        )
        .expect_err("HARDENED_MAX_STATE_DIM + 1 must fail closed");
        assert!(matches!(
            err,
            IntegrateValidationError::ResourceExhausted { .. }
        ));
        let guard = ledger.lock().expect("lock");
        assert_eq!(guard.len(), 1);
        assert_eq!(
            guard.entries()[0].action,
            AuditAction::FailClosed {
                reason: "resource_exhausted".to_string()
            }
        );
        drop(guard);

        // CASP portfolio also refuses before probe_ode_stiffness allocates n*n Jacobian
        let ledger_casp = sync_audit_ledger();
        let mut portfolio = OdeSolverPortfolio::new(RuntimeMode::Hardened, 8);
        let casp_err = solve_ivp_with_casp_portfolio_and_audit(
            &mut |_t, _y| panic!("probe must not run when state dimension exceeds cap"),
            &SolveIvpOptions {
                t_span: (0.0, 1.0),
                y0: &big_y0,
                mode: RuntimeMode::Hardened,
                ..SolveIvpOptions::default()
            },
            &mut portfolio,
            0.0,
            false,
            &ledger_casp,
        )
        .expect_err("CASP portfolio must fail closed before probe allocation");
        assert!(matches!(
            casp_err,
            IntegrateValidationError::ResourceExhausted { .. }
        ));
        let guard_casp = ledger_casp.lock().expect("lock");
        assert_eq!(guard_casp.len(), 1);
        assert_eq!(
            guard_casp.entries()[0].action,
            AuditAction::FailClosed {
                reason: "resource_exhausted".to_string()
            }
        );
        drop(guard_casp);

        // 2. Boundary check on state dimension (cap = 2 vs 3) across RK, BDF, Radau, LSODA
        let y3 = [1.0, 2.0, 3.0];
        with_hardened_integrate_caps(3, Some(100), 1000, || {
            let ok = solve_ivp(
                &mut |_t, y| y.iter().map(|v| -v).collect(),
                &SolveIvpOptions {
                    t_span: (0.0, 0.1),
                    y0: &y3,
                    mode: RuntimeMode::Hardened,
                    ..SolveIvpOptions::default()
                },
            );
            assert!(ok.is_ok(), "state_dim == cap must succeed");
        });
        with_hardened_integrate_caps(2, Some(100), 1000, || {
            for method in [
                SolverKind::Rk45,
                SolverKind::Rk23,
                SolverKind::Dop853,
                SolverKind::Bdf,
                SolverKind::Radau,
                SolverKind::Lsoda,
            ] {
                let err = solve_ivp(
                    &mut |_t, y| y.iter().map(|v| -v).collect(),
                    &SolveIvpOptions {
                        t_span: (0.0, 0.1),
                        y0: &y3,
                        method,
                        mode: RuntimeMode::Hardened,
                        ..SolveIvpOptions::default()
                    },
                )
                .expect_err("state_dim > cap must fail closed");
                assert!(
                    matches!(err, IntegrateValidationError::ResourceExhausted { .. }),
                    "method {method:?}"
                );
            }
        });

        // 3. Step cap boundary and max_step = inf without a step cap
        with_hardened_step_cap(None, || {
            let ledger = sync_audit_ledger();
            let err = solve_ivp_with_audit(
                &mut |_t, y| vec![-y[0]],
                &SolveIvpOptions {
                    t_span: (0.0, 1.0),
                    y0: &[1.0],
                    max_step: f64::INFINITY,
                    mode: RuntimeMode::Hardened,
                    ..SolveIvpOptions::default()
                },
                &ledger,
            )
            .expect_err("max_step=inf without a step cap must be refused in Hardened mode");
            assert!(matches!(
                err,
                IntegrateValidationError::ResourceExhausted { .. }
            ));
            let guard = ledger.lock().expect("lock");
            assert_eq!(
                guard.entries()[0].action,
                AuditAction::FailClosed {
                    reason: "resource_exhausted".to_string()
                }
            );
        });

        // Step cap exceeded during stepping (max_steps = 2 with small max_step = 0.1 on [0, 1])
        with_hardened_integrate_caps(10, Some(2), 10_000, || {
            let ledger = sync_audit_ledger();
            let err = solve_ivp_with_audit(
                &mut |_t, y| vec![-y[0]],
                &SolveIvpOptions {
                    t_span: (0.0, 1.0),
                    y0: &[1.0],
                    max_step: 0.1,
                    mode: RuntimeMode::Hardened,
                    ..SolveIvpOptions::default()
                },
                &ledger,
            )
            .expect_err("exceeding Hardened step cap must fail closed");
            assert!(matches!(
                err,
                IntegrateValidationError::ResourceExhausted { .. }
            ));
            let guard = ledger.lock().expect("lock");
            assert_eq!(
                guard.entries().last().unwrap().action,
                AuditAction::FailClosed {
                    reason: "resource_exhausted".to_string()
                }
            );
        });
    }

    #[test]
    fn strict_integrate_500_calls_bit_identical() {
        use fsci_runtime::RuntimeMode;

        for call_idx in 0..500usize {
            let y0 = [
                1.0 + (call_idx as f64) * 0.01,
                -0.5 + (call_idx as f64) * 0.005,
            ];
            let opts = SolveIvpOptions {
                t_span: (0.0, 1.0),
                y0: &y0,
                method: match call_idx % 4 {
                    0 => SolverKind::Rk45,
                    1 => SolverKind::Dop853,
                    2 => SolverKind::Bdf,
                    _ => SolverKind::Radau,
                },
                rtol: 1e-6,
                atol: ToleranceValue::Scalar(1e-8),
                mode: RuntimeMode::Strict,
                ..SolveIvpOptions::default()
            };
            let r1 = solve_ivp(&mut |_t, y| vec![-y[0] + 0.1 * y[1], -2.0 * y[1]], &opts).unwrap();
            let r2 = with_hardened_integrate_caps(1, Some(1), 1, || {
                solve_ivp(&mut |_t, y| vec![-y[0] + 0.1 * y[1], -2.0 * y[1]], &opts).unwrap()
            });
            assert_eq!(r1.nfev, r2.nfev);
            for (t1, t2) in r1.t.iter().zip(r2.t.iter()) {
                assert_eq!(
                    t1.to_bits(),
                    t2.to_bits(),
                    "t strict bit-identity at call {call_idx}"
                );
            }
            for (row1, row2) in r1.y.iter().zip(r2.y.iter()) {
                for (a, b) in row1.iter().zip(row2.iter()) {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "y strict bit-identity at call {call_idx}"
                    );
                }
            }
        }
    }
}
