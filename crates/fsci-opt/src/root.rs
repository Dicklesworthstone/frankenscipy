#![forbid(unsafe_code)]

use crate::types::{ConvergenceStatus, OptError, RootMethod, RootOptions};

#[derive(Debug, Clone, PartialEq)]
pub struct RootResult {
    pub root: f64,
    pub converged: bool,
    pub flag: String,
    pub status: ConvergenceStatus,
    pub iterations: usize,
    pub function_calls: usize,
    pub method: RootMethod,
    pub message: String,
}

/// SciPy-compatible public spelling for scalar root-finding results.
///
/// FrankenSciPy historically exposed the singular [`RootResult`]. SciPy calls
/// the same result record `RootResults`; keeping this alias makes both spellings
/// name the result returned by every scalar root finder.
pub type RootResults = RootResult;

impl RootResult {
    #[must_use]
    pub fn terminal(
        method: RootMethod,
        root: f64,
        converged: bool,
        status: ConvergenceStatus,
        iterations: usize,
        function_calls: usize,
        message: impl Into<String>,
    ) -> Self {
        Self {
            root,
            converged,
            flag: scipy_root_flag(status).to_string(),
            status,
            iterations,
            function_calls,
            method,
            message: message.into(),
        }
    }
}

const fn scipy_root_flag(status: ConvergenceStatus) -> &'static str {
    match status {
        ConvergenceStatus::Success => "converged",
        ConvergenceStatus::MaxIterations
        | ConvergenceStatus::MaxEvaluations
        | ConvergenceStatus::PrecisionLoss
        | ConvergenceStatus::CallbackStop
        | ConvergenceStatus::Infeasible
        | ConvergenceStatus::LinAlgError => "convergence error",
        ConvergenceStatus::NanEncountered
        | ConvergenceStatus::OutOfBounds
        | ConvergenceStatus::NotImplemented
        | ConvergenceStatus::InvalidInput => "value error",
    }
}

pub fn root_scalar<F>(
    f: F,
    bracket: Option<(f64, f64)>,
    x0: Option<f64>,
    x1: Option<f64>,
    options: RootOptions,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    validate_root_options(options)?;

    let method = if let Some(method) = options.method {
        method
    } else if bracket.is_some() {
        RootMethod::Brentq
    } else if x0.is_some() {
        RootMethod::Secant
    } else {
        return Err(OptError::InvalidArgument {
            detail: String::from("unable to select a root solver: provide bracket or x0"),
        });
    };

    match method {
        RootMethod::Brentq => {
            let interval = require_bracket(bracket)?;
            brentq(&f, interval, options)
        }
        RootMethod::Brenth => {
            let interval = require_bracket(bracket)?;
            brenth(&f, interval, options)
        }
        RootMethod::Bisect => {
            let interval = require_bracket(bracket)?;
            bisect(&f, interval, options)
        }
        RootMethod::Ridder => {
            let interval = require_bracket(bracket)?;
            ridder(&f, interval, options)
        }
        RootMethod::Toms748 => {
            let interval = require_bracket(bracket)?;
            toms748(&f, interval, options)
        }
        RootMethod::Secant => {
            let start = x0.ok_or_else(|| OptError::InvalidArgument {
                detail: "secant method requires x0".to_string(),
            })?;
            secant(&f, start, x1, options)
        }
        RootMethod::Newton | RootMethod::Halley => Err(OptError::InvalidArgument {
            detail: format!("{method:?} requires fprime; use newton_scalar() or halley() directly"),
        }),
    }
}

pub fn brentq<F>(f: F, bracket: (f64, f64), options: RootOptions) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    brent_solve(f, bracket, options, RootMethod::Brentq)
}

/// Brent's safeguarded iteration with inverse-quadratic or hyperbolic
/// interpolation. The current point and opposite endpoint bracket the root;
/// the previous point provides the third interpolation value. Interpolation
/// must shorten both the preceding step and the bracket, or we bisect.
fn brent_solve<F>(
    f: F,
    bracket: (f64, f64),
    options: RootOptions,
    method: RootMethod,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    validate_bracket_finite(bracket)?;
    let mut eval = RootEvaluator::new(&f, options);
    let state = prepare_bracket(&mut eval, bracket, method)?;
    let name = if method == RootMethod::Brenth {
        "brenth"
    } else {
        "brentq"
    };
    if state.fa == 0.0 {
        return Ok(RootResult::terminal(
            method,
            state.a,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            format!("{name} accepted bracket start as root"),
        ));
    }
    if state.fb == 0.0 {
        return Ok(RootResult::terminal(
            method,
            state.b,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            format!("{name} accepted bracket end as root"),
        ));
    }

    let (mut previous, mut f_previous) = (state.a, state.fa);
    let (mut current, mut f_current) = (state.b, state.fb);
    let (mut opposite, mut f_opposite) = (previous, f_previous);
    let mut step = current - previous;
    let mut previous_step = step;

    for iter in 1..=options.maxiter {
        if f_previous != 0.0 && f_current != 0.0 && !same_sign(f_previous, f_current) {
            opposite = previous;
            f_opposite = f_previous;
            step = current - previous;
            previous_step = step;
        }
        if f_opposite.abs() < f_current.abs() {
            // The old current point becomes BOTH previous and opposite;
            // a three-way rotation would lose the previous evaluation.
            previous = current;
            f_previous = f_current;
            std::mem::swap(&mut current, &mut opposite);
            std::mem::swap(&mut f_current, &mut f_opposite);
        }

        let half_tolerance = 0.5 * (options.xtol + options.rtol * current.abs());
        let distance = opposite - current;
        let bisect_step = if distance.is_finite() {
            0.5 * distance
        } else {
            // Opposite-sign finite endpoints can have an overflowing width.
            0.5 * opposite - 0.5 * current
        };
        if f_current == 0.0 || bisect_step.abs() < half_tolerance {
            return Ok(RootResult::terminal(
                method,
                current,
                true,
                ConvergenceStatus::Success,
                iter,
                eval.function_calls,
                format!("{name} converged"),
            ));
        }

        let candidate =
            if previous_step.abs() > half_tolerance && f_current.abs() < f_previous.abs() {
                if previous == opposite {
                    // With two distinct points, take a secant step.
                    -f_current * (current - previous) / (f_current - f_previous)
                } else {
                    let previous_slope = (f_previous - f_current) / (previous - current);
                    let opposite_slope = (f_opposite - f_current) / (opposite - current);
                    if method == RootMethod::Brenth {
                        // Zero of the hyperbola through the three (x, f) pairs.
                        -f_current * (f_opposite - f_previous)
                            / (f_opposite * previous_slope - f_previous * opposite_slope)
                    } else {
                        // Evaluate the quadratic interpolating x(f) at f=0.
                        -f_current * (f_opposite * opposite_slope - f_previous * previous_slope)
                            / (opposite_slope * previous_slope * (f_opposite - f_previous))
                    }
                }
            } else {
                f64::NAN
            };
        // Compare lengths: using a signed bracket displacement here rejects
        // valid interpolation whenever the opposite endpoint is to the left.
        // Singular or nonfinite interpolants naturally fall back to bisection.
        if 2.0 * candidate.abs()
            < previous_step
                .abs()
                .min(3.0 * bisect_step.abs() - half_tolerance)
        {
            previous_step = step;
            step = candidate;
        } else {
            step = bisect_step;
            previous_step = bisect_step;
        }

        previous = current;
        f_previous = f_current;
        current += if step.abs() > half_tolerance {
            step
        } else {
            half_tolerance.copysign(bisect_step)
        };
        f_current = eval.evaluate(current)?;
    }

    Ok(RootResult::terminal(
        method,
        current,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        eval.function_calls,
        format!("{name} failed to converge within maxiter"),
    ))
}

/// Batched 1-D root finding: solve `f(x, params) = 0` for MANY parameter sets over a shared
/// `bracket`, one [`RootResult`] per set. This is the vmap-over-solver primitive for scalar
/// roots — a 1-D root SWEEP (implied volatility per option, percentile/quantile inversion per
/// channel, threshold calibration per series) loops `brentq` in Python, N solves SERIALLY. fsci
/// `brentq_many` (param-sweep `F: Fn(f64 x, &[f64] params)->f64`) fans the N independent Brent
/// solves across cores and inlines the function. Result `i` is byte-identical to
/// `brentq(|x| f(x, &param_rows[i]), bracket, options)`. Like `root_many`, the per-solve win is
/// parallelism-dominated (Brent is cheap), so expect a modest but real speedup over looped scipy.
pub fn brentq_many<F>(
    f: F,
    bracket: (f64, f64),
    param_rows: &[Vec<f64>],
    options: RootOptions,
) -> Vec<Result<RootResult, OptError>>
where
    F: Fn(f64, &[f64]) -> f64 + Sync,
{
    let nrows = param_rows.len();
    if nrows == 0 {
        return Vec::new();
    }
    let f_ref = &f;
    let solve_one = move |params: &[f64]| brentq(|x| f_ref(x, params), bracket, options);

    let cores = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(1);
    let nthreads = cores.min(nrows);
    if nthreads <= 1 || nrows < 4 {
        return param_rows.iter().map(|p| solve_one(p)).collect();
    }

    let chunk = nrows.div_ceil(nthreads);
    let solve_one = &solve_one;
    let chunk_results: Vec<Vec<Result<RootResult, OptError>>> = std::thread::scope(|scope| {
        (0..nthreads)
            .filter_map(|t| {
                let lo = t * chunk;
                if lo >= nrows {
                    return None;
                }
                let hi = (lo + chunk).min(nrows);
                Some(scope.spawn(move || {
                    (lo..hi)
                        .map(|i| solve_one(&param_rows[i]))
                        .collect::<Vec<_>>()
                }))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("brentq_many worker panicked"))
            .collect()
    });

    let mut out = Vec::with_capacity(nrows);
    for cr in chunk_results {
        out.extend(cr);
    }
    out
}

/// Vectorised Newton's-method root find over `n` independent parameter rows —
/// the vmap-over-solver sibling of [`brentq_many`] for [`newton`] with an
/// analytic derivative. `func(x, params)` and `fprime(x, params)` are inlined
/// Rust closures (no per-iteration Python callback, unlike a looped
/// `scipy.optimize.newton`), and the independent solves fan across threads.
/// Entry `k` equals `newton(|x| func(x, &param_rows[k]), x0, Some(fprime …), …)`.
pub fn newton_many<F, G>(
    func: F,
    fprime: G,
    x0: f64,
    param_rows: &[Vec<f64>],
    tol: f64,
    rtol: f64,
    maxiter: usize,
) -> Vec<Result<RootResult, OptError>>
where
    F: Fn(f64, &[f64]) -> f64 + Sync,
    G: Fn(f64, &[f64]) -> f64 + Sync,
{
    let nrows = param_rows.len();
    if nrows == 0 {
        return Vec::new();
    }
    let f_ref = &func;
    let fp_ref = &fprime;
    let solve_one = move |params: &[f64]| -> Result<RootResult, OptError> {
        let fp = |x: f64| fp_ref(x, params);
        newton(
            |x| f_ref(x, params),
            x0,
            Some(&fp),
            None,
            None,
            tol,
            rtol,
            maxiter,
        )
    };

    // A scalar Newton solve with inlined Rust closures is very cheap (~0.1µs for a
    // simple `func`), so the WIN here is eliminating SciPy's per-solve Python
    // overhead (~69µs/solve) — a serial Rust loop already beats the scipy loop
    // ~700x. Threading such tiny work over-subscribes (64 threads' spawn dwarfs the
    // solves), so cap workers by WORK: each thread takes >=2048 solves, keeping
    // typical batches serial and only very large batches (or an expensive `func`)
    // fanning out. Order-preserving ⇒ bit-identical to the serial map.
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(1);
    let nthreads = cores.min(nrows / 2048).max(1);
    if nthreads <= 1 {
        return param_rows.iter().map(|p| solve_one(p)).collect();
    }

    let chunk = nrows.div_ceil(nthreads);
    let solve_one = &solve_one;
    let chunk_results: Vec<Vec<Result<RootResult, OptError>>> = std::thread::scope(|scope| {
        (0..nthreads)
            .filter_map(|t| {
                let lo = t * chunk;
                if lo >= nrows {
                    return None;
                }
                let hi = (lo + chunk).min(nrows);
                Some(scope.spawn(move || {
                    (lo..hi)
                        .map(|i| solve_one(&param_rows[i]))
                        .collect::<Vec<_>>()
                }))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("newton_many worker panicked"))
            .collect()
    });

    let mut out = Vec::with_capacity(nrows);
    for cr in chunk_results {
        out.extend(cr);
    }
    out
}

/// Vectorised derivative-free [`secant`] root find over `n` parameter rows — the
/// sibling of [`newton_many`] for `scipy.optimize.newton` WITHOUT `fprime` (secant
/// method). `func(x, params)` is an inlined Rust closure (no per-iteration Python
/// callback). Work-capped like [`newton_many`] (cheap scalar solve ⇒ the win is
/// Python-overhead elimination, so typical batches stay serial). Entry `k` equals
/// `secant(|x| func(x, &param_rows[k]), x0, x1, options)`.
pub fn secant_many<F>(
    func: F,
    x0: f64,
    x1: Option<f64>,
    param_rows: &[Vec<f64>],
    options: RootOptions,
) -> Vec<Result<RootResult, OptError>>
where
    F: Fn(f64, &[f64]) -> f64 + Sync,
{
    let nrows = param_rows.len();
    if nrows == 0 {
        return Vec::new();
    }
    let f_ref = &func;
    let solve_one = move |params: &[f64]| secant(|x| f_ref(x, params), x0, x1, options);

    let cores = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(1);
    let nthreads = cores.min(nrows / 2048).max(1);
    if nthreads <= 1 {
        return param_rows.iter().map(|p| solve_one(p)).collect();
    }
    let chunk = nrows.div_ceil(nthreads);
    let solve_one = &solve_one;
    let chunk_results: Vec<Vec<Result<RootResult, OptError>>> = std::thread::scope(|scope| {
        (0..nthreads)
            .filter_map(|t| {
                let lo = t * chunk;
                if lo >= nrows {
                    return None;
                }
                let hi = (lo + chunk).min(nrows);
                Some(scope.spawn(move || {
                    (lo..hi)
                        .map(|i| solve_one(&param_rows[i]))
                        .collect::<Vec<_>>()
                }))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("secant_many worker panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(nrows);
    for cr in chunk_results {
        out.extend(cr);
    }
    out
}

/// Brent's bracketed root finder with hyperbolic extrapolation.
///
/// Implements Bus and Dekker's Algorithm M, as used by SciPy's `brenth`.
/// It shares the safeguarded secant/bisection iteration with [`brentq`], but
/// uses a hyperbola through three function values instead of an inverse
/// quadratic. The choice affects evaluations and exhausted-budget results.
pub fn brenth<F>(f: F, bracket: (f64, f64), options: RootOptions) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    brent_solve(f, bracket, options, RootMethod::Brenth)
}

pub fn bisect<F>(f: F, bracket: (f64, f64), options: RootOptions) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    validate_bracket_finite(bracket)?;
    let mut eval = RootEvaluator::new(&f, options);
    let mut state = prepare_bracket(&mut eval, bracket, RootMethod::Bisect)?;
    if state.fa == 0.0 {
        return Ok(RootResult::terminal(
            RootMethod::Bisect,
            state.a,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            "bisection accepted bracket start as root",
        ));
    }
    if state.fb == 0.0 {
        return Ok(RootResult::terminal(
            RootMethod::Bisect,
            state.b,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            "bisection accepted bracket end as root",
        ));
    }

    for iter in 1..=options.maxiter {
        let mid = finite_midpoint(state.a, state.b);
        let f_mid = eval.evaluate(mid)?;
        let interval_tol = options.xtol + options.rtol * mid.abs();
        if f_mid == 0.0 || (state.b - state.a).abs() <= interval_tol {
            return Ok(RootResult::terminal(
                RootMethod::Bisect,
                mid,
                true,
                ConvergenceStatus::Success,
                iter,
                eval.function_calls,
                "bisection converged",
            ));
        }
        if same_sign(state.fa, f_mid) {
            state.a = mid;
            state.fa = f_mid;
        } else {
            state.b = mid;
            state.fb = f_mid;
        }
    }

    let root = finite_midpoint(state.a, state.b);
    Ok(RootResult::terminal(
        RootMethod::Bisect,
        root,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        eval.function_calls,
        "bisection failed to converge within maxiter",
    ))
}

pub fn ridder<F>(f: F, bracket: (f64, f64), options: RootOptions) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    validate_bracket_finite(bracket)?;
    let mut eval = RootEvaluator::new(&f, options);
    let mut state = prepare_bracket(&mut eval, bracket, RootMethod::Ridder)?;
    if state.fa == 0.0 {
        return Ok(RootResult::terminal(
            RootMethod::Ridder,
            state.a,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            "ridder accepted bracket start as root",
        ));
    }
    if state.fb == 0.0 {
        return Ok(RootResult::terminal(
            RootMethod::Ridder,
            state.b,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            "ridder accepted bracket end as root",
        ));
    }

    for iter in 1..=options.maxiter {
        let mid = finite_midpoint(state.a, state.b);
        let f_mid = eval.evaluate(mid)?;
        if f_mid == 0.0 {
            return Ok(RootResult::terminal(
                RootMethod::Ridder,
                mid,
                true,
                ConvergenceStatus::Success,
                iter,
                eval.function_calls,
                "ridder converged (f(mid) == 0)",
            ));
        }
        // Scale the three function values before forming the discriminant.
        // Squaring raw residuals underflows below ~1e-162 and overflows above
        // ~1e154, despite finite, sign-changing endpoints. The quotient in
        // Ridder's correction is invariant under a common positive scale.
        let magnitude = state.fa.abs().max(state.fb.abs()).max(f_mid.abs());
        let scaled_mid = f_mid / magnitude;
        let scaled_a = state.fa / magnitude;
        let scaled_b = state.fb / magnitude;
        let discriminant = scaled_mid * scaled_mid - scaled_a * scaled_b;
        let correction = if discriminant > 0.0 {
            scaled_mid / discriminant.sqrt()
        } else {
            // Extreme ratios may underflow even after scaling. Bisection
            // remains valid; do not report precision loss on a valid bracket.
            0.0
        };
        let sign = if state.fa < state.fb { -1.0 } else { 1.0 };
        let candidate = mid + (mid - state.a) * sign * correction;
        let x_new = if candidate > state.a && candidate < state.b {
            candidate
        } else {
            mid
        };
        // A correction can round back to mid. Reuse that evaluation rather
        // than unnecessarily calling the user function at the same point.
        let f_new = if x_new == mid {
            f_mid
        } else {
            eval.evaluate(x_new)?
        };

        let interval_tol = options.xtol + options.rtol * x_new.abs();
        if f_new == 0.0 || (state.b - state.a).abs() <= interval_tol {
            return Ok(RootResult::terminal(
                RootMethod::Ridder,
                x_new,
                true,
                ConvergenceStatus::Success,
                iter,
                eval.function_calls,
                "ridder converged",
            ));
        }

        if !same_sign(f_mid, f_new) {
            state.a = mid;
            state.fa = f_mid;
            state.b = x_new;
            state.fb = f_new;
        } else if !same_sign(state.fa, f_new) {
            state.b = x_new;
            state.fb = f_new;
        } else {
            state.a = x_new;
            state.fa = f_new;
        }
    }

    let root = finite_midpoint(state.a, state.b);
    Ok(RootResult::terminal(
        RootMethod::Ridder,
        root,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        eval.function_calls,
        "ridder failed to converge within maxiter",
    ))
}

/// Bracket-reduction factor `mu` of Alefeld-Potra-Shi Algorithm 748.
///
/// An iteration that fails to shrink the bracket to at most `MU` of its
/// starting width appends a bisection step. That guard is what gives 748 its
/// worst-case bisection guarantee on top of the superlinear interpolation.
const TOMS748_MU: f64 = 0.5;

/// Number of interpolation steps taken per iteration (`k` in the paper).
///
/// `scipy.optimize.toms748` defaults to `k = 1`, which is Algorithm 4.2 of the
/// paper (one inverse-cubic / Newton-quadratic step, then the double-length
/// secant step, then the `mu` guard).
const TOMS748_K: usize = 1;

/// Replace the bracket endpoint that the sign change excludes.
///
/// Returns the endpoint that was discarded together with its function value —
/// the paper's `(d, f(d))`, the third point that feeds the next interpolation.
/// `fc` must be non-zero and `fab[0]` must be non-zero, which the caller
/// guarantees by returning early on an exact root.
fn toms748_update_bracket(ab: &mut [f64; 2], fab: &mut [f64; 2], c: f64, fc: f64) -> (f64, f64) {
    let idx = usize::from(fab[0].signum() != fc.signum());
    let discarded = (ab[idx], fab[idx]);
    ab[idx] = c;
    fab[idx] = fc;
    discarded
}

/// Zero of the inverse cubic interpolating polynomial through four points.
///
/// Interpolates `x` as a function of `f` through the four pairs and evaluates
/// that polynomial at `f = 0`, by Neville's algorithm — the construction of
/// Alefeld-Potra-Shi §3 and of `scipy.optimize._zeros_py._inverse_poly_zero`.
/// The four `values` must be distinct; the caller checks that with
/// [`toms748_values_separated`].
fn toms748_inverse_poly_zero(points: [f64; 4], values: [f64; 4]) -> f64 {
    const N: usize = 4;
    let mut q = [[0.0_f64; N]; N];
    let mut d = [[0.0_f64; N]; N];
    for i in 0..N {
        q[i][0] = points[i];
        d[i][0] = points[i];
    }

    for k in 1..N {
        for i in k..N {
            let alpha = d[i][k - 1] - q[i - 1][k - 1];
            let diff = values[i - k] - values[i];
            // The evaluation point is f = 0, so the usual `(x_j - x)` factors
            // are just the interpolation abscissae themselves.
            q[i][k] = values[i] / diff * alpha;
            d[i][k] = values[i - k] / diff * alpha;
        }
    }

    (q[N - 1][1] + q[N - 1][2] + q[N - 1][3]) + q[N - 1][0]
}

/// Exponent `e` of `x = m * 2^e` with `0.5 <= |m| < 1`, i.e. C's `frexp`.
///
/// Used only for the "the two endpoint f-values differ by more than `2^50`"
/// test in the double-length secant step.
fn frexp_exponent(x: f64) -> i32 {
    if x == 0.0 || !x.is_finite() {
        return 0;
    }
    let magnitude = x.abs();
    let raw = ((magnitude.to_bits() >> 52) & 0x7ff) as i32;
    if raw == 0 {
        // Subnormal: scale into the normal range by 2^54 and correct.
        let scaled = magnitude * f64::from_bits(0x4350_0000_0000_0000);
        (((scaled.to_bits() >> 52) & 0x7ff) as i32) - 1022 - 54
    } else {
        raw - 1022
    }
}

/// `k` Newton-Raphson steps on the quadratic through `(a, fa)`, `(b, fb)` and
/// `(d, fd)`, used when the four function values are too close for the inverse
/// cubic step to be trustworthy.
fn toms748_newton_quadratic(ab: [f64; 2], fab: [f64; 2], d: f64, fd: f64, k: usize) -> f64 {
    let [a, b] = ab;
    let [fa, fb] = fab;
    let mid = finite_midpoint(a, b);

    // Forward divided differences of [a, b, d]: coeff_b = f[a,b], coeff_a = f[a,b,d].
    let coeff_b = (fb - fa) / (b - a);
    let coeff_a = ((fd - fb) / (d - b) - coeff_b) / (d - a);

    // P(x)  = (A (x - b) + B)(x - a) + fa      (Horner form)
    // P'(x) = B + A (2x - a - b)
    let p = |x: f64| (coeff_a * (x - b) + coeff_b) * (x - a) + fa;
    let dp = |x: f64| coeff_a.mul_add(2.0f64.mul_add(x, -a - b), coeff_b);

    if coeff_a == 0.0 {
        let r = a - fa / coeff_b;
        return if r > a && r < b { r } else { mid };
    }

    // Start from the endpoint where P is convex towards the root, which is the
    // condition under which the Newton iteration on P is monotone.
    let mut r = if coeff_a.signum() == fa.signum() {
        a
    } else {
        b
    };
    for _ in 0..k {
        let slope = dp(r);
        if slope == 0.0 {
            break;
        }
        let next = r - p(r) / slope;
        if !(next > a && next < b) {
            break;
        }
        r = next;
    }
    if r > a && r < b { r } else { mid }
}

/// True when the four function values are all non-zero, finite, and pairwise
/// separated by more than `32 * f64::EPSILON`.
///
/// The inverse cubic step divides by differences of these values, so it is only
/// taken when they are genuinely distinct; otherwise Algorithm 748 falls back
/// to the Newton-quadratic step.
fn toms748_values_separated(values: [f64; 4]) -> bool {
    let atol = 32.0 * f64::EPSILON;
    for (i, &vi) in values.iter().enumerate() {
        if vi == 0.0 || !vi.is_finite() {
            return false;
        }
        for &vj in &values[i + 1..] {
            if (vi - vj).abs() <= atol {
                return false;
            }
        }
    }
    true
}

/// TOMS Algorithm 748 of Alefeld, Potra and Shi (1995), as dispatched by
/// [`RootMethod::Toms748`].
///
/// Each iteration takes `k = 1` inverse-cubic interpolation step (falling back
/// to a Newton step on the quadratic through the three most recent points when
/// the function values are too close together), then a double-length secant
/// step, then — only if the bracket did not shrink by the factor
/// `mu = 1/2` — a bisection step. That is the construction that buys the
/// paper's asymptotic order of `4.56` per function evaluation triple while
/// keeping bisection's worst case.
///
/// Matches `scipy.optimize.toms748` in method and in the points it visits; the
/// returned record follows FrankenSciPy's [`RootResult`] convention (the
/// bracket endpoint with the smaller `|f|`, and a tolerance of
/// `xtol + rtol * |b|`).
pub fn toms748<F>(f: F, bracket: (f64, f64), options: RootOptions) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    validate_bracket_finite(bracket)?;
    let (mut a, mut b) = bracket;
    let mut eval = RootEvaluator::new(&f, options);
    let mut fa = eval.evaluate(a)?;
    let mut fb = eval.evaluate(b)?;

    // SciPy: `np.sign(fa) * np.sign(fb) > 0`. The product of the VALUES underflows: with
    // f = 1e-170*(1+x^2) on (-1, 1), fa*fb == 0.0 and a bracket with no sign change was accepted
    // and "converged" (frankenscipy-szq1n.7). Exact zeros are handled just below.
    if fa != 0.0 && fb != 0.0 && same_sign(fa, fb) {
        return Err(OptError::SignChangeRequired {
            detail: format!("f(a)={fa} and f(b)={fb} must have opposite signs"),
        });
    }

    if fa == 0.0 {
        return Ok(RootResult::terminal(
            RootMethod::Toms748,
            a,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            "exact root at a",
        ));
    }
    if fb == 0.0 {
        return Ok(RootResult::terminal(
            RootMethod::Toms748,
            b,
            true,
            ConvergenceStatus::Success,
            0,
            eval.function_calls,
            "exact root at b",
        ));
    }

    // The interpolation steps reason about `a < b`; a caller-supplied bracket
    // in the other order is the same bracket.
    if a > b {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }

    let mut ab = [a, b];
    let mut fab = [fa, fb];

    let converged = |ab: &[f64; 2], fab: &[f64; 2], iterations, calls| {
        let root = if fab[0].abs() < fab[1].abs() {
            ab[0]
        } else {
            ab[1]
        };
        RootResult::terminal(
            RootMethod::Toms748,
            root,
            true,
            ConvergenceStatus::Success,
            iterations,
            calls,
            "converged",
        )
    };
    let exact = |root, iterations, calls| {
        RootResult::terminal(
            RootMethod::Toms748,
            root,
            true,
            ConvergenceStatus::Success,
            iterations,
            calls,
            "exact root found",
        )
    };

    // First step: only two points are known, so it is a plain secant step,
    // written in whichever of its equivalent forms divides by the larger
    // magnitude.
    let mut c = if fab[1].abs() > fab[0].abs() {
        let ratio = fab[0] / fab[1];
        (-ratio * ab[1] + ab[0]) / (1.0 - ratio)
    } else {
        let ratio = fab[1] / fab[0];
        (-ratio * ab[0] + ab[1]) / (1.0 - ratio)
    };
    if !(c > ab[0] && c < ab[1]) {
        c = finite_midpoint(ab[0], ab[1]);
    }
    let fc = eval.evaluate(c)?;
    if fc == 0.0 {
        return Ok(exact(c, 1, eval.function_calls));
    }
    let (mut d, mut fd) = toms748_update_bracket(&mut ab, &mut fab, c, fc);
    // `e` is the point discarded one step earlier; it only exists from the
    // second iteration on, which is why the first iteration cannot interpolate
    // a cubic.
    let mut e: Option<(f64, f64)> = None;

    for iter in 1..options.maxiter {
        if (ab[1] - ab[0]).abs() < options.xtol + options.rtol * ab[1].abs() {
            return Ok(converged(&ab, &fab, iter, eval.function_calls));
        }

        let start_width = ab[1] - ab[0];

        for nsteps in 2..TOMS748_K + 2 {
            let c = e
                .filter(|&(_, fe)| toms748_values_separated([fab[0], fab[1], fd, fe]))
                .map(|(e_point, fe)| {
                    toms748_inverse_poly_zero([ab[0], ab[1], d, e_point], [fab[0], fab[1], fd, fe])
                })
                .filter(|&c0| c0 > ab[0] && c0 < ab[1])
                .unwrap_or_else(|| toms748_newton_quadratic(ab, fab, d, fd, nsteps));

            let fc = eval.evaluate(c)?;
            if fc == 0.0 {
                return Ok(exact(c, iter, eval.function_calls));
            }
            e = Some((d, fd));
            (d, fd) = toms748_update_bracket(&mut ab, &mut fab, c, fc);
        }

        // Double-length secant step from the endpoint with the smaller |f|.
        let uix = usize::from(fab[0].abs() >= fab[1].abs());
        let (u, fu) = (ab[uix], fab[uix]);
        let slope = (fab[1] - fab[0]) / (ab[1] - ab[0]);
        let mut c = u - 2.0 * fu / slope;
        if !c.is_finite() || (c - u).abs() > 0.5 * (ab[1] - ab[0]) {
            c = finite_midpoint(ab[0], ab[1]);
        } else if (c - u).abs() <= f64::EPSILON * u.abs() {
            // The step did not move: either the endpoint f-values differ in
            // magnitude by so much that the secant is pinned to `u`, or the
            // root is essentially at `u`. Nudge deliberately rather than
            // stalling into pure bisection for the rest of the solve.
            let exponents = [frexp_exponent(fab[0]), frexp_exponent(fab[1])];
            c = if exponents[uix] < exponents[1 - uix] - 50 {
                (31.0 * ab[uix] + ab[1 - uix]) / 32.0
            } else {
                let sign = if uix == 0 { 1.0 } else { -1.0 };
                u + sign * (c.abs() * options.rtol + options.xtol)
            };
            if !(c > ab[0] && c < ab[1]) {
                c = finite_midpoint(ab[0], ab[1]);
            }
        }
        let fc = eval.evaluate(c)?;
        if fc == 0.0 {
            return Ok(exact(c, iter, eval.function_calls));
        }
        e = Some((d, fd));
        (d, fd) = toms748_update_bracket(&mut ab, &mut fab, c, fc);

        // The mu guard: if the two interpolation steps together did not halve
        // the bracket, spend one bisection so the worst case stays bisection's.
        if ab[1] - ab[0] > TOMS748_MU * start_width {
            e = Some((d, fd));
            let z = finite_midpoint(ab[0], ab[1]);
            let fz = eval.evaluate(z)?;
            if fz == 0.0 {
                return Ok(exact(z, iter, eval.function_calls));
            }
            (d, fd) = toms748_update_bracket(&mut ab, &mut fab, z, fz);
        }
    }

    let root = finite_midpoint(ab[0], ab[1]);
    Ok(RootResult::terminal(
        RootMethod::Toms748,
        root,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        eval.function_calls,
        "toms748 failed to converge within maxiter",
    ))
}

/// Newton's method for scalar root finding (requires derivative).
///
/// Matches `scipy.optimize.newton` with fprime provided.
pub fn newton_scalar<F, G>(
    f: F,
    fprime: G,
    x0: f64,
    options: RootOptions,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    if !x0.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("newton_scalar: x0 must be finite"),
        });
    }
    let mut x = x0;
    let mut nfev = 0usize;

    for iter in 0..options.maxiter {
        nfev += 1;
        let fx = f(x);
        // Only an EXACT zero short-circuits, as in SciPy's newton (`if fval == 0`). `|f| < xtol`
        // compared a function value with an x-tolerance: f = 1e-13*(x-3) "converged" at x0 = 0
        // (frankenscipy-szq1n.7). Everything else is decided by the step test below.
        if fx == 0.0 {
            return Ok(RootResult::terminal(
                RootMethod::Newton,
                x,
                true,
                ConvergenceStatus::Success,
                iter,
                nfev,
                "converged",
            ));
        }

        let dfx = fprime(x);
        if dfx == 0.0 {
            return Ok(RootResult::terminal(
                RootMethod::Newton,
                x,
                false,
                ConvergenceStatus::PrecisionLoss,
                iter,
                nfev,
                "zero derivative encountered",
            ));
        }

        let x_new = x - fx / dfx;
        if (x_new - x).abs() < options.xtol + options.rtol * x.abs() {
            return Ok(RootResult::terminal(
                RootMethod::Newton,
                x_new,
                true,
                ConvergenceStatus::Success,
                iter + 1,
                nfev,
                "converged",
            ));
        }
        x = x_new;
    }

    Ok(RootResult::terminal(
        RootMethod::Newton,
        x,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        nfev,
        "newton failed to converge",
    ))
}

/// Secant method for scalar root finding (derivative-free).
///
/// Matches `scipy.optimize.newton` without fprime.
pub fn secant<F>(
    f: F,
    x0: f64,
    x1: Option<f64>,
    options: RootOptions,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    secant_solve(&f, x0, x1, options)
}

/// The secant intercept formed from a ratio whose magnitude is at most one.
/// Multiplying an unscaled residual by the distance between iterates can lose
/// a finite step to overflow or underflow. Keep SciPy's ordinary arithmetic;
/// recover a weighted coordinate from a subnormal residual ratio, and divide
/// the point weights first if their numerator overflows.
fn secant_intercept(p0: f64, p1: f64, q0: f64, q1: f64) -> f64 {
    let (anchor, other, smaller, larger) = if q1.abs() > q0.abs() {
        (p0, p1, q0, q1)
    } else {
        (p1, p0, q1, q0)
    };
    let ratio = smaller / larger;
    let denominator = 1.0 - ratio;
    let numerator = if smaller != 0.0 && !ratio.is_normal() {
        // The ratio can round to zero even when its product with a large
        // coordinate is representable. Form that product before dividing
        // whenever it retains full precision; otherwise divide the coordinate
        // first. The latter also handles a product that overflows or underflows.
        let product = smaller * other;
        let weighted = if product.is_normal() {
            product / larger
        } else {
            smaller * (other / larger)
        };
        -weighted + anchor
    } else {
        -ratio * other + anchor
    };
    let point = numerator / denominator;
    if point.is_finite() {
        point
    } else {
        anchor / denominator - (ratio / denominator) * other
    }
}

/// Shared derivative-free driver for secant, root_scalar, batched secant, and
/// newton without a derivative. The iteration and evaluation counts follow
/// SciPy's scalar newton implementation, including its signed default seed.
fn secant_solve<F>(
    f: &F,
    x0: f64,
    x1: Option<f64>,
    options: RootOptions,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    if !x0.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("secant: x0 must be finite"),
        });
    }
    let mut p0 = x0;
    let mut p1 = match x1 {
        Some(value) => {
            if value == x0 {
                return Err(OptError::InvalidArgument {
                    detail: String::from("x1 and x0 must be different"),
                });
            }
            value
        }
        None => {
            let epsilon = 1e-4;
            let shifted = x0 * (1.0 + epsilon);
            shifted + if shifted >= 0.0 { epsilon } else { -epsilon }
        }
    };
    if !p1.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("secant: x1 must be finite"),
        });
    }
    let mut eval = RootEvaluator::new(f, options);
    let mut q0 = eval.evaluate(p0)?;
    let mut q1 = eval.evaluate(p1)?;
    if q1.abs() < q0.abs() {
        std::mem::swap(&mut p0, &mut p1);
        std::mem::swap(&mut q0, &mut q1);
    }

    let mut point = p1;
    for iteration in 0..options.maxiter {
        if q1 == q0 {
            return Ok(RootResult::terminal(
                RootMethod::Secant,
                finite_midpoint(p0, p1),
                false,
                ConvergenceStatus::PrecisionLoss,
                iteration + 1,
                eval.function_calls,
                "Tolerance reached.",
            ));
        }

        point = secant_intercept(p0, p1, q0, q1);
        if !point.is_finite() {
            return Ok(RootResult::terminal(
                RootMethod::Secant,
                p1,
                false,
                ConvergenceStatus::NanEncountered,
                iteration + 1,
                eval.function_calls,
                "secant produced a non-finite iterate",
            ));
        }

        let difference = (point - p1).abs();
        let tolerance = options.xtol + options.rtol * p1.abs();
        let close = if difference.is_finite() && tolerance.is_finite() {
            difference <= tolerance
        } else {
            // Neither an overflowing distance nor an overflowing tolerance
            // should turn inf <= inf into an unsupported convergence claim.
            let magnitude = point.abs().max(p1.abs());
            (point / magnitude - p1 / magnitude).abs()
                <= options.xtol / magnitude + options.rtol * (p1.abs() / magnitude)
        };
        if close {
            return Ok(RootResult::terminal(
                RootMethod::Secant,
                point,
                true,
                ConvergenceStatus::Success,
                iteration + 1,
                eval.function_calls,
                "converged",
            ));
        }
        p0 = p1;
        q0 = q1;
        p1 = point;
        q1 = eval.evaluate(p1)?;
    }

    Ok(RootResult::terminal(
        RootMethod::Secant,
        point,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        eval.function_calls,
        "Failed to converge",
    ))
}

/// Halley's method (requires f, f', f'').
///
/// Cubic convergence rate. Matches `scipy.optimize.newton` with fprime2.
pub fn halley<F, G, H>(
    f: F,
    fprime: G,
    fprime2: H,
    x0: f64,
    options: RootOptions,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> f64,
    H: Fn(f64) -> f64,
{
    validate_root_options(options)?;
    if !x0.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("halley: x0 must be finite"),
        });
    }
    let mut x = x0;
    let mut nfev = 0usize;

    for iter in 0..options.maxiter {
        nfev += 1;
        let fx = f(x);
        // Exact zero only; see newton_scalar (frankenscipy-szq1n.7).
        if fx == 0.0 {
            return Ok(RootResult::terminal(
                RootMethod::Halley,
                x,
                true,
                ConvergenceStatus::Success,
                iter,
                nfev,
                "converged",
            ));
        }

        let dfx = fprime(x);
        let d2fx = fprime2(x);

        if dfx == 0.0 {
            return Ok(RootResult::terminal(
                RootMethod::Halley,
                x,
                false,
                ConvergenceStatus::PrecisionLoss,
                iter,
                nfev,
                "zero derivative encountered",
            ));
        }

        // SciPy's Halley update: the Newton step corrected by adj = step*f''/(2 f'), applied
        // only while |adj| < 1 (otherwise a plain Newton step). The closed form
        // 2 f f' / (2 f'^2 - f f'') it replaces overflowed to a ZERO step once f'^2 did, and a
        // zero step then passed the convergence test (frankenscipy-szq1n.7).
        let mut step = fx / dfx;
        let adj = step * d2fx / dfx / 2.0;
        if adj.abs() < 1.0 {
            step /= 1.0 - adj;
        }
        let x_new = x - step;
        if !x_new.is_finite() {
            return Ok(RootResult::terminal(
                RootMethod::Halley,
                x,
                false,
                ConvergenceStatus::NanEncountered,
                iter,
                nfev,
                "halley produced a non-finite iterate",
            ));
        }
        if (x_new - x).abs() < options.xtol + options.rtol * x.abs() {
            return Ok(RootResult::terminal(
                RootMethod::Halley,
                x_new,
                true,
                ConvergenceStatus::Success,
                iter + 1,
                nfev,
                "converged",
            ));
        }
        x = x_new;
    }

    Ok(RootResult::terminal(
        RootMethod::Halley,
        x,
        false,
        ConvergenceStatus::MaxIterations,
        options.maxiter,
        nfev,
        "halley failed to converge",
    ))
}

/// Unified scalar root finder, matching `scipy.optimize.newton(func, x0, ...)`.
///
/// Dispatches exactly as scipy does: with `fprime` it runs Newton-Raphson (and
/// Halley's method when `fprime2` is also given), otherwise the secant method
/// (starting from `x1` if provided, else `x0·(1+1e-4)` nudged away from zero).
/// Convergence uses scipy's `np.isclose(p, p_prev, rtol, atol=tol)` test, i.e.
/// `|p − p_prev| ≤ tol + rtol·|p_prev|`. Defaults: `tol = 1.48e-8`,
/// `rtol = 0.0`, `maxiter = 50`.
#[expect(clippy::too_many_arguments)]
pub fn newton<F>(
    func: F,
    x0: f64,
    fprime: Option<&dyn Fn(f64) -> f64>,
    fprime2: Option<&dyn Fn(f64) -> f64>,
    x1: Option<f64>,
    tol: f64,
    rtol: f64,
    maxiter: usize,
) -> Result<RootResult, OptError>
where
    F: Fn(f64) -> f64,
{
    if !tol.is_finite() || tol <= 0.0 {
        return Err(OptError::InvalidArgument {
            detail: String::from("tol must be finite and > 0"),
        });
    }
    if !rtol.is_finite() || rtol < 0.0 {
        return Err(OptError::InvalidArgument {
            detail: String::from("rtol must be finite and >= 0"),
        });
    }
    if maxiter < 1 {
        return Err(OptError::InvalidArgument {
            detail: String::from("maxiter must be greater than 0"),
        });
    }
    if !x0.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("newton: x0 must be finite"),
        });
    }
    let close = |p: f64, prev: f64| (p - prev).abs() <= tol + rtol * prev.abs();
    let mut funcalls = 0usize;

    if let Some(fp) = fprime {
        // Newton-Raphson (and Halley when fprime2 is supplied).
        let mut p0 = x0;
        let mut method = RootMethod::Newton;
        for itr in 0..maxiter {
            let fval = func(p0);
            funcalls += 1;
            if fval == 0.0 {
                return Ok(RootResult::terminal(
                    method,
                    p0,
                    true,
                    ConvergenceStatus::Success,
                    itr,
                    funcalls,
                    "converged",
                ));
            }
            let fder = fp(p0);
            funcalls += 1;
            if fder == 0.0 {
                return Ok(RootResult::terminal(
                    method,
                    p0,
                    false,
                    ConvergenceStatus::PrecisionLoss,
                    itr + 1,
                    funcalls,
                    "Derivative was zero.",
                ));
            }
            let mut newton_step = fval / fder;
            if let Some(fp2) = fprime2 {
                let fder2 = fp2(p0);
                funcalls += 1;
                method = RootMethod::Halley;
                let adj = newton_step * fder2 / fder / 2.0;
                if adj.abs() < 1.0 {
                    newton_step /= 1.0 - adj;
                }
            }
            let p = p0 - newton_step;
            if close(p, p0) {
                return Ok(RootResult::terminal(
                    method,
                    p,
                    true,
                    ConvergenceStatus::Success,
                    itr + 1,
                    funcalls,
                    "converged",
                ));
            }
            p0 = p;
        }
        return Ok(RootResult::terminal(
            method,
            p0,
            false,
            ConvergenceStatus::MaxIterations,
            maxiter,
            funcalls,
            "Failed to converge",
        ));
    }

    secant_solve(
        &func,
        x0,
        x1,
        RootOptions {
            xtol: tol,
            rtol,
            maxiter,
            ..RootOptions::default()
        },
    )
}

fn require_bracket(bracket: Option<(f64, f64)>) -> Result<(f64, f64), OptError> {
    bracket.ok_or_else(|| OptError::InvalidArgument {
        detail: String::from("bracket is required for bracketing root methods"),
    })
}

fn validate_root_options(options: RootOptions) -> Result<(), OptError> {
    if options.xtol <= 0.0 || !options.xtol.is_finite() {
        return Err(OptError::InvalidArgument {
            detail: String::from("xtol must be finite and > 0"),
        });
    }
    if options.rtol < 0.0 || !options.rtol.is_finite() {
        return Err(OptError::InvalidArgument {
            detail: String::from("rtol must be finite and >= 0"),
        });
    }
    if options.maxiter == 0 {
        return Err(OptError::InvalidArgument {
            detail: String::from("maxiter must be >= 1"),
        });
    }
    Ok(())
}

fn validate_bracket_finite(bracket: (f64, f64)) -> Result<(), OptError> {
    if !bracket.0.is_finite() || !bracket.1.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("bracket endpoints must be finite"),
        });
    }
    if bracket.0 >= bracket.1 {
        return Err(OptError::InvalidBounds {
            detail: String::from("bracket must satisfy a < b"),
        });
    }
    Ok(())
}

fn validate_multivariate_root_params(x0: &[f64], tol: f64, maxiter: usize) -> Result<(), OptError> {
    if x0.is_empty() {
        return Err(OptError::InvalidArgument {
            detail: "x0 must not be empty".to_string(),
        });
    }
    if x0.iter().any(|value| !value.is_finite()) {
        return Err(OptError::NonFiniteInput {
            detail: "x0 must contain only finite values".to_string(),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(OptError::InvalidArgument {
            detail: "tol must be finite and > 0".to_string(),
        });
    }
    if maxiter == 0 {
        return Err(OptError::InvalidArgument {
            detail: "maxiter must be >= 1".to_string(),
        });
    }
    Ok(())
}

fn evaluate_multivariate_root<F>(
    func: &F,
    x: &[f64],
    expected_len: usize,
    method: &str,
) -> Result<Vec<f64>, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let values = func(x);
    if values.len() != expected_len {
        return Err(OptError::InvalidArgument {
            detail: format!(
                "{method}: function output length must match x0 length (got {}, expected {expected_len})",
                values.len()
            ),
        });
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(OptError::NonFiniteInput {
            detail: format!("{method}: function output must contain only finite values"),
        });
    }
    Ok(values)
}

fn same_sign(lhs: f64, rhs: f64) -> bool {
    lhs.is_sign_positive() == rhs.is_sign_positive()
}

/// Compute the midpoint of any two finite f64 endpoints without overflowing
/// their sum. On ordinary brackets retain the original expression (and its
/// rounding), preserving existing solver traces and evaluation counts.
fn finite_midpoint(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        0.5 * sum
    } else {
        0.5 * a + 0.5 * b
    }
}

#[derive(Debug, Clone, Copy)]
struct BracketState {
    a: f64,
    b: f64,
    fa: f64,
    fb: f64,
}

struct RootEvaluator<'a, F>
where
    F: Fn(f64) -> f64,
{
    f: &'a F,
    options: RootOptions,
    function_calls: usize,
}

impl<'a, F> RootEvaluator<'a, F>
where
    F: Fn(f64) -> f64,
{
    fn new(f: &'a F, options: RootOptions) -> Self {
        Self {
            f,
            options,
            function_calls: 0,
        }
    }

    fn evaluate(&mut self, x: f64) -> Result<f64, OptError> {
        if !x.is_finite() {
            return Err(OptError::NonFiniteInput {
                detail: String::from("root solver evaluated a non-finite point"),
            });
        }
        let value = (self.f)(x);
        self.function_calls += 1;
        if !value.is_finite() {
            return match self.options.mode {
                fsci_runtime::RuntimeMode::Strict => Err(OptError::InvalidArgument {
                    detail: String::from("root function returned non-finite value"),
                }),
                fsci_runtime::RuntimeMode::Hardened => Err(OptError::NonFiniteInput {
                    detail: String::from("hardened mode rejects non-finite function values"),
                }),
            };
        }
        Ok(value)
    }
}

fn prepare_bracket<F>(
    eval: &mut RootEvaluator<'_, F>,
    bracket: (f64, f64),
    _method: RootMethod,
) -> Result<BracketState, OptError>
where
    F: Fn(f64) -> f64,
{
    let fa = eval.evaluate(bracket.0)?;
    let fb = eval.evaluate(bracket.1)?;
    if same_sign(fa, fb) && fa != 0.0 && fb != 0.0 {
        return Err(OptError::SignChangeRequired {
            detail: String::from("bracketing methods require f(a) and f(b) to have opposite signs"),
        });
    }

    Ok(BracketState {
        a: bracket.0,
        b: bracket.1,
        fa,
        fb,
    })
}

// ══════════════════════════════════════════════════════════════════════
// Multivariate Root Finding: root, fsolve
// ══════════════════════════════════════════════════════════════════════

/// Result of multivariate root finding.
#[derive(Debug, Clone)]
pub struct MultivariateRootResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Residuals F(x) at the solution.
    pub fun: Vec<f64>,
    /// Whether the solver converged.
    pub converged: bool,
    /// Human-readable message.
    pub message: String,
    /// Number of iterations.
    pub iterations: usize,
    /// Number of function evaluations.
    pub function_calls: usize,
}

/// Find roots of a system of nonlinear equations F(x) = 0.
///
/// The nonlinear-system interface corresponding to `scipy.optimize.fsolve`.
///
/// Uses finite-difference Newton steps, Broyden Jacobian updates and a
/// residual-decreasing line search. Like SciPy's `xtol`, convergence measures
/// relative parameter accuracy, not the absolute size of the residuals.
/// A nonzero residual is accepted only when a fresh Jacobian gives a small
/// correction and a small componentwise backward error; a damped correction
/// additionally requires residuals at roundoff. A failed line search retains
/// the last accepted iterate and reports non-convergence. See MINPACK's
/// [relative parameter accuracy contract](https://www.netlib.org/minpack/hybrd.f).
///
/// # Arguments
/// * `func` — Vector function F: R^n → R^n.
/// * `x0` — Initial guess.
pub fn fsolve<F>(func: F, x0: &[f64]) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    fsolve_with_options(func, x0, 1e-10, 200)
}

fn fsolve_with_options<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    validate_multivariate_root_params(x0, tol, maxiter)?;
    let n = x0.len();

    let eps = f64::EPSILON.sqrt();

    let mut x: Vec<f64> = x0.to_vec();
    let mut nfev = 0usize;
    let mut jac = vec![vec![0.0; n]; n];

    // F(x) is carried across iterations (refreshed only when we take a step), so it
    // is never re-evaluated at the top of the loop.
    let mut fx = evaluate_multivariate_root(&func, &x, n, "fsolve")?;
    nfev += 1;

    // Broyden ("good") quasi-Newton. scipy/MINPACK's hybr does not rebuild the
    // finite-difference Jacobian every step — it computes it once and refreshes it
    // with an O(n^2) rank-1 update per accepted step, recomputing the full FD
    // Jacobian only when an update goes stale. fsci previously recomputed the full
    // FD Jacobian (n residual evaluations) every iteration; for expensive residuals
    // that dominates the cost. Here `jac_valid` is cleared whenever a step fails to
    // reduce ‖F‖, forcing a fresh FD Jacobian and keeping the method as robust as
    // plain Newton (restart-on-failure), while accepted steps cost only one residual
    // evaluation plus the O(n^2) update.
    let mut jac_valid = false;

    for iteration in 0..=maxiter {
        // A change of residual units must not make the starting point a root.
        // In particular, ||1e-12 * (x - 10)|| < 1e-10 at x = 0 is not the
        // relative-parameter convergence test specified by MINPACK's XTOL.
        if fx.iter().all(|&value| value == 0.0) {
            return Ok(MultivariateRootResult {
                x,
                fun: fx,
                // status: every evaluated residual is exactly zero.
                converged: true,
                message: "fsolve: all residuals are zero".to_string(),
                iterations: iteration,
                function_calls: nfev,
            });
        }

        if iteration == maxiter {
            break;
        }

        // (Re)build the finite-difference Jacobian only when we lack a usable one.
        let fresh_jacobian = !jac_valid;
        if !jac_valid {
            for j in 0..n {
                let original = x[j];
                // MINPACK's relative difference step. A unit-sized floor
                // changes the model completely for small physical coordinates
                // (for example F(x) = (x / 1e-100)^2 - 2).
                let step = if original == 0.0 {
                    eps
                } else {
                    eps * original.abs()
                };
                let forward = original + step;
                x[j] = if forward == original {
                    original.next_up()
                } else if forward.is_finite() {
                    forward
                } else {
                    original - step
                };
                let h = x[j] - original;
                let fx_plus = evaluate_multivariate_root(&func, &x, n, "fsolve")?;
                x[j] = original; // restore
                nfev += 1;
                for i in 0..n {
                    jac[i][j] = fsolve_difference_quotient(fx_plus[i], fx[i], h);
                }
            }
            if jac.iter().flatten().any(|value| !value.is_finite()) {
                return Err(OptError::NonFiniteInput {
                    detail: String::from("fsolve: finite-difference Jacobian is not finite"),
                });
            }
        }

        // Solve J * dx = -F(x) using Gaussian elimination with partial pivoting.
        let mut neg_fx = fx.clone();
        for val in &mut neg_fx {
            *val = -*val;
        }
        let mut singular = false;
        let dx = match solve_dense(&jac, &neg_fx) {
            Some(d) => d,
            None => {
                singular = true;
                // Rank-deficient/singular Jacobian (e.g. a start where two columns
                // coincide). Fall back to a Levenberg-Marquardt damped Gauss-Newton
                // step (JᵀJ + λI) dx = -Jᵀ F: well-posed for λ>0 and a descent
                // direction for ½‖F‖², so the line search below still makes progress.
                // scipy's hybr (MINPACK dogleg) is likewise robust to rank deficiency.
                match fsolve_damped_step(&jac, &fx) {
                    Some(d) => d,
                    None => {
                        return Ok(MultivariateRootResult {
                            x,
                            fun: fx,
                            converged: false,
                            message: "fsolve: singular Jacobian".to_string(),
                            iterations: iteration,
                            function_calls: nfev,
                        });
                    }
                }
            }
        };

        // A shortened line-search step is not an accuracy estimate: an
        // arbitrarily bad direction can be made arbitrarily small. Test the
        // full correction, and never certify a stale Broyden model or a
        // damped stationary point solely because its step is small. A damped
        // correction requires every residual to be at roundoff relative to
        // its equation, not merely below the caller's requested tolerance.
        if fsolve_small_correction(&jac, &x, &dx, tol) {
            if !fresh_jacobian {
                jac_valid = false;
                continue;
            }
            let residual_tol = if singular {
                tol.min(8.0 * f64::EPSILON)
            } else {
                tol
            };
            if fsolve_small_backward_error(&jac, &x, &fx, residual_tol) {
                return Ok(MultivariateRootResult {
                    x,
                    fun: fx,
                    // status: fresh correction and per-equation backward error meet tol; damped residuals are at roundoff.
                    converged: true,
                    message: String::from(
                        "fsolve: relative correction and scaled residuals are below tolerance",
                    ),
                    iterations: iteration,
                    function_calls: nfev,
                });
            }
        }

        // Line search: try full step, then halve until ‖F‖ improves. Keep the
        // residual at the accepted point so the Broyden update needs no extra eval.
        let mut accepted = fsolve_backtrack(&func, &x, &dx, &fx, &mut nfev)?;
        if accepted.is_none() && !singular && fresh_jacobian {
            // solve_dense keeps any nonzero pivot, so a Jacobian that is singular
            // up to roundoff (two coinciding finite-difference columns leave a
            // one-ulp pivot) yields an enormous "Newton" step that no line-search
            // trial accepts. Taking its smallest trial anyway threw the iterate
            // out by ~1e11 and left only a linearly convergent crawl back along
            // the null direction. Try the damped step first, exactly as for an
            // exactly singular Jacobian. Only a freshly differenced Jacobian
            // qualifies: a failed step from a stale Broyden update first rebuilds
            // the Jacobian to recover a reliable model at the accepted point.
            if let Some(damped) = fsolve_damped_step(&jac, &fx) {
                // A nearly singular Newton solve can amplify rounding even
                // after a root has been reached to working precision. Only
                // the joint step-and-roundoff-residual test can accept the
                // damped fallback without a decreasing trial.
                if fsolve_small_correction(&jac, &x, &damped, tol)
                    && fsolve_small_backward_error(&jac, &x, &fx, tol.min(8.0 * f64::EPSILON))
                {
                    return Ok(MultivariateRootResult {
                        x,
                        fun: fx,
                        // status: fresh damped correction meets tol and every residual is at roundoff.
                        converged: true,
                        message: String::from(
                            "fsolve: relative correction is below tolerance and scaled residuals are at roundoff",
                        ),
                        iterations: iteration,
                        function_calls: nfev,
                    });
                }
                let retry = fsolve_backtrack(&func, &x, &damped, &fx, &mut nfev)?;
                if retry.is_some() {
                    accepted = retry;
                    singular = true;
                }
            }
        }

        if let Some((new_x, new_fx)) = accepted {
            if singular {
                // The step came from the LM-damped fallback, not the true Jacobian —
                // a Broyden update off it is meaningless. Rebuild a fresh FD Jacobian
                // next iteration (as plain Newton did) until the Jacobian is
                // well-conditioned, then let Broyden take over.
                jac_valid = false;
            } else {
                // Broyden "good" update in units of the largest step entry.
                // Forming sᵀs directly overflows/underflows for ordinary
                // relative steps in large/small coordinate units.
                let s: Vec<f64> = new_x.iter().zip(&x).map(|(a, b)| a - b).collect();
                let step_scale = s
                    .iter()
                    .fold(0.0_f64, |scale, value| scale.max(value.abs()));
                if step_scale.is_finite() && step_scale > 0.0 {
                    let unit: Vec<f64> = s.iter().map(|value| value / step_scale).collect();
                    let utu: f64 = unit.iter().map(|value| value * value).sum();
                    for i in 0..n {
                        let ju: f64 = jac[i].iter().zip(&unit).map(|(j, u)| j * u).sum();
                        let difference = fsolve_difference_quotient(new_fx[i], fx[i], step_scale);
                        let coeff = (difference - ju) / utu;
                        if coeff != 0.0 {
                            for k in 0..n {
                                jac[i][k] += coeff * unit[k];
                            }
                        }
                    }
                    jac_valid = jac.iter().flatten().all(|value| value.is_finite());
                } else {
                    // A degenerate or unrepresentable update requires a fresh Jacobian.
                    jac_valid = false;
                }
            }
            x = new_x;
            fx = new_fx;
        } else {
            // Refresh a stale model at the same point. If even a fresh model
            // and its damped fallback cannot reduce the residual, retaining
            // that point is more useful than taking an unaccepted step.
            if !fresh_jacobian {
                jac_valid = false;
                continue;
            }
            return Ok(MultivariateRootResult {
                x,
                fun: fx,
                converged: false,
                message: String::from(
                    "fsolve: iteration is not making good progress; no decreasing representable step from a fresh Jacobian",
                ),
                iterations: iteration + 1,
                function_calls: nfev,
            });
        }
    }

    Ok(MultivariateRootResult {
        x,
        fun: fx,
        converged: false,
        message: format!("fsolve failed to converge within {maxiter} iterations"),
        iterations: maxiter,
        function_calls: nfev,
    })
}

/// An accepted `fsolve` trial point and its residual.
type FsolveTrial = (Vec<f64>, Vec<f64>);

fn fsolve_difference_quotient(after: f64, before: f64, step: f64) -> f64 {
    let difference = after - before;
    if difference.is_finite() {
        difference / step
    } else {
        (0.5 * after - 0.5 * before) / (0.5 * step)
    }
}

/// Compare a nonnegative number with a product without forming an overflowing
/// or underflowing intermediate. All factors are finite and nonnegative.
fn fsolve_le_product(value: f64, factors: &[f64]) -> bool {
    if value == 0.0 {
        return true;
    }
    if factors.contains(&0.0) {
        return false;
    }
    let decompose = |value: f64| {
        let (value, adjustment) = if value < f64::MIN_POSITIVE {
            (value * 18_014_398_509_481_984.0, -54)
        } else {
            (value, 0)
        };
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1022 + adjustment;
        let mantissa = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1022_u64 << 52));
        (mantissa, exponent)
    };
    let (mut mantissa, mut exponent) = (0.5, 1);
    for &factor in factors {
        let (m, e) = decompose(factor);
        mantissa *= m;
        exponent += e;
        if mantissa < 0.5 {
            mantissa *= 2.0;
            exponent -= 1;
        }
    }
    let (value_mantissa, value_exponent) = decompose(value);
    value_exponent < exponent || (value_exponent == exponent && value_mantissa <= mantissa)
}

/// MINPACK's parameter metric uses Jacobian-column norms. Dividing both
/// operands by the same Jacobian and coordinate scales preserves the ratio
/// without multiplying two possibly extreme physical quantities.
fn fsolve_small_correction(jac: &[Vec<f64>], x: &[f64], step: &[f64], tol: f64) -> bool {
    let jac_scale = jac
        .iter()
        .flatten()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    let coordinate_scale = x
        .iter()
        .chain(step)
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if jac_scale == 0.0 || coordinate_scale == 0.0 {
        return false;
    }
    let mut x_norm = 0.0_f64;
    let mut step_norm = 0.0_f64;
    for j in 0..x.len() {
        let column_norm = jac
            .iter()
            .fold(0.0_f64, |norm, row| norm.hypot(row[j] / jac_scale));
        x_norm = x_norm.hypot(column_norm * (x[j] / coordinate_scale));
        step_norm = step_norm.hypot(column_norm * (step[j] / coordinate_scale));
    }
    x_norm > 0.0 && fsolve_le_product(step_norm, &[tol, x_norm])
}

/// Bound each residual relative to |J| |x|. This is invariant to the units
/// of individual equations and rejects a zero damped step at a non-root.
fn fsolve_small_backward_error(jac: &[Vec<f64>], x: &[f64], residual: &[f64], tol: f64) -> bool {
    let x_scale = x
        .iter()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if x_scale == 0.0 {
        return false;
    }
    jac.iter().zip(residual).all(|(row, &value)| {
        if value == 0.0 {
            return true;
        }
        let row_scale = row
            .iter()
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        if row_scale == 0.0 {
            return false;
        }
        let action: f64 = row
            .iter()
            .zip(x)
            .map(|(j, x)| (j.abs() / row_scale) * (x.abs() / x_scale))
            .sum();
        fsolve_le_product(value.abs(), &[tol, row_scale, x_scale, action])
    })
}

/// Levenberg-Marquardt damped Gauss-Newton step for `fsolve`:
/// solve (JᵀJ + λI) dx = -Jᵀ F with λ = 1e-3·trace(JᵀJ)/n.
/// Normalize the model first so changing residual units neither destroys the
/// normal products nor changes the damping relative to the Jacobian.
fn fsolve_damped_step(jac: &[Vec<f64>], fx: &[f64]) -> Option<Vec<f64>> {
    let n = fx.len();
    let scale = jac
        .iter()
        .flatten()
        .fold(0.0_f64, |scale, value| scale.max(value.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let scaled: Vec<Vec<f64>> = jac
        .iter()
        .map(|row| row.iter().map(|value| value / scale).collect())
        .collect();
    let residual: Vec<f64> = fx.iter().map(|value| value / scale).collect();
    if residual.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut jtj = vec![vec![0.0; n]; n];
    let mut jtf = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            jtj[i][j] = (0..n).map(|k| scaled[k][i] * scaled[k][j]).sum();
        }
        jtf[i] = (0..n).map(|k| scaled[k][i] * residual[k]).sum();
    }
    let trace: f64 = (0..n).map(|i| jtj[i][i]).sum();
    let lambda = 1.0e-3 * trace / n as f64;
    for (i, row) in jtj.iter_mut().enumerate() {
        row[i] += lambda;
    }
    let rhs: Vec<f64> = jtf.iter().map(|v| -v).collect();
    solve_dense(&jtj, &rhs)
}

/// Backtracking line search for `fsolve`: try `x + α·dx` for α = 1, 1/2, …, 2⁻⁹,
/// skipping non-finite trials, and accept the first whose residual norm is below
/// that of `fx`. Normalize both vectors together so comparing large or tiny
/// residual norms cannot manufacture a tie through overflow or underflow.
fn fsolve_backtrack<F>(
    func: &F,
    x: &[f64],
    dx: &[f64],
    fx: &[f64],
    nfev: &mut usize,
) -> Result<Option<FsolveTrial>, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let n = x.len();
    let mut alpha = 1.0;
    for _ in 0..10 {
        let trial: Vec<f64> = x.iter().zip(dx).map(|(&xi, &di)| xi + alpha * di).collect();
        if trial.iter().any(|value| !value.is_finite()) {
            alpha *= 0.5;
            continue;
        }
        if trial == x {
            break;
        }
        let ftrial = evaluate_multivariate_root(func, &trial, n, "fsolve")?;
        *nfev += 1;
        let scale = fx
            .iter()
            .chain(&ftrial)
            .fold(0.0_f64, |scale, value| scale.max(value.abs()));
        let old_norm = fx
            .iter()
            .fold(0.0_f64, |norm, value| norm.hypot(value / scale));
        let new_norm = ftrial
            .iter()
            .fold(0.0_f64, |norm, value| norm.hypot(value / scale));
        if new_norm < old_norm {
            return Ok(Some((trial, ftrial)));
        }
        alpha *= 0.5;
    }
    Ok(None)
}

/// Solve a dense linear system Ax = b using Gaussian elimination with partial pivoting.
/// Returns None if the matrix is singular.
fn solve_dense(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = a.len();
    // Equilibrate each equation before comparing pivots. Changing the units
    // of a row must not turn an otherwise well-conditioned solve singular.
    let mut aug = Vec::with_capacity(n);
    for (row, &rhs) in a.iter().zip(b) {
        let row_scale = row.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
        if row_scale == 0.0 || !rhs.is_finite() || row.iter().any(|value| !value.is_finite()) {
            return None;
        }
        // When rhs/row_scale would overflow, normalizing by rhs instead
        // can still leave usable coefficients (for example a two-term sum).
        // Powers of two preserve the represented coefficients, including
        // small differences between nearly dependent rows.
        let power_of_two = |value: f64| 2.0_f64.powi((frexp_exponent(value) - 1).max(-1022));
        let mut scale = power_of_two(row_scale);
        if !(rhs / scale).is_finite() {
            scale = power_of_two(rhs);
        }
        let mut scaled: Vec<f64> = row.iter().map(|value| value / scale).collect();
        scaled.push(rhs / scale);
        aug.push(scaled);
    }

    for col in 0..n {
        // Partial pivoting.
        let max_row = (col..n)
            .max_by(|&i, &j| aug[i][col].abs().total_cmp(&aug[j][col].abs()))
            .unwrap_or(col);
        aug.swap(col, max_row);

        // Even a near-roundoff pivot can resolve an exact Newton step.
        // The caller checks the candidate against the actual residual and
        // falls back to a damped step when no trial along it reduces it.
        if aug[col][col] == 0.0 || !aug[col][col].is_finite() {
            return None;
        }

        let pivot = aug[col][col];
        for row in (col + 1)..n {
            let (aug_col, aug_row) = {
                let (left, right) = aug.split_at_mut(row);
                (&left[col], &mut right[0])
            };
            let factor = aug_row[col] / pivot;
            for (aug_row_j, &aug_col_j) in
                aug_row.iter_mut().zip(aug_col.iter()).take(n + 1).skip(col)
            {
                *aug_row_j -= factor * aug_col_j;
            }
        }
    }

    // Back substitution.
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = aug[i][n];
        for j in (i + 1)..n {
            sum -= aug[i][j] * x[j];
        }
        x[i] = sum / aug[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }

    Some(x)
}

/// Method for multivariate root finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultivariateRootMethod {
    /// Hybrid Newton/Broyden solve with finite-difference Jacobians and line search.
    #[default]
    Hybr,
    /// Broyden's first method (quasi-Newton with approximate Jacobian updates).
    Broyden1,
    /// Broyden's second ("bad") method with approximate inverse Jacobian.
    Broyden2,
    /// Anderson acceleration (DIIS mixing).
    Anderson,
    /// Levenberg-Marquardt algorithm (damped least squares).
    Lm,
    /// Jacobian-free Newton-Krylov method (Newton + finite-difference GMRES).
    NewtonKrylov,
    /// Derivative-free spectral residual method (DF-SANE).
    DfSane,
}

/// Options for multivariate root finding.
#[derive(Debug, Clone)]
pub struct MultivariateRootOptions {
    pub method: MultivariateRootMethod,
    /// `Hybr`: relative parameter accuracy, checked with a fresh Newton
    /// correction and componentwise scaled residuals. `Lm`: relative cost,
    /// parameter and orthogonality tolerances. Other methods retain their
    /// residual-tolerance conventions.
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for MultivariateRootOptions {
    fn default() -> Self {
        Self {
            method: MultivariateRootMethod::Hybr,
            tol: 1e-10,
            max_iter: 200,
        }
    }
}

/// Solve a system of nonlinear equations F(x) = 0.
///
/// Matches `scipy.optimize.root(fun, x0, method)`.
///
/// Supports:
/// - method="hybr" (Newton/Broyden with relative-parameter convergence)
/// - method="broyden1" (Broyden's first quasi-Newton method)
/// - method="broyden2" (Broyden's second "bad" method)
/// - method="anderson" (Anderson acceleration/DIIS mixing)
/// - method="lm" (Levenberg-Marquardt damped least squares)
pub fn root<F>(
    func: F,
    x0: &[f64],
    options: MultivariateRootOptions,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    match options.method {
        MultivariateRootMethod::Hybr => {
            fsolve_with_options(func, x0, options.tol, options.max_iter)
        }
        MultivariateRootMethod::Broyden1 => {
            broyden1_iterate(func, x0, options.tol, options.max_iter)
        }
        MultivariateRootMethod::Broyden2 => {
            broyden2_iterate(func, x0, options.tol, options.max_iter)
        }
        MultivariateRootMethod::Anderson => {
            anderson_iterate(func, x0, options.tol, options.max_iter, 5, 1.0)
        }
        MultivariateRootMethod::Lm => lm_root(func, x0, options.tol, options.max_iter),
        MultivariateRootMethod::NewtonKrylov => {
            newton_krylov_iterate(func, x0, options.tol, options.max_iter)
        }
        MultivariateRootMethod::DfSane => df_sane(func, x0, options.tol, options.max_iter),
    }
}

/// Batched nonlinear-system solving: solve `func(x, params) = 0` for MANY parameter sets
/// (`param_rows`), one [`MultivariateRootResult`] per set, all from the shared start `x0`.
/// This is the vmap-over-solver primitive SciPy lacks — a parameter sweep / equilibrium scan
/// loops `root` in Python, calling the Python residual (and Jacobian) per iteration, N solves
/// SERIALLY; here the N independent solves are fanned across cores and the residual is an
/// inlined Rust closure (callback lever × N-way parallel). Result `i` is byte-identical to
/// `root(|x| func(x, &param_rows[i]), x0, options)`.
///
/// Common for steady-state / equilibrium analysis across a parameter grid.
pub fn root_many<F>(
    func: F,
    x0: &[f64],
    param_rows: &[Vec<f64>],
    options: MultivariateRootOptions,
) -> Vec<Result<MultivariateRootResult, OptError>>
where
    F: Fn(&[f64], &[f64]) -> Vec<f64> + Sync,
{
    let nrows = param_rows.len();
    if nrows == 0 {
        return Vec::new();
    }
    let func_ref = &func;
    let opts_ref = &options;
    let solve_one = move |params: &[f64]| {
        let residual = |x: &[f64]| func_ref(x, params);
        root(residual, x0, opts_ref.clone())
    };

    // Each solve is an independent nonlinear-system solve → fan whole parameter sets across
    // cores, capped by the row count; a tiny sweep stays serial.
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(1);
    let nthreads = cores.min(nrows);
    if nthreads <= 1 || nrows < 4 {
        return param_rows.iter().map(|p| solve_one(p)).collect();
    }

    let chunk = nrows.div_ceil(nthreads);
    let solve_one = &solve_one;
    let chunk_results: Vec<Vec<Result<MultivariateRootResult, OptError>>> =
        std::thread::scope(|scope| {
            (0..nthreads)
                .filter_map(|t| {
                    let lo = t * chunk;
                    if lo >= nrows {
                        return None;
                    }
                    let hi = (lo + chunk).min(nrows);
                    Some(scope.spawn(move || {
                        (lo..hi)
                            .map(|i| solve_one(&param_rows[i]))
                            .collect::<Vec<_>>()
                    }))
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("root_many worker panicked"))
                .collect()
        });

    let mut out = Vec::with_capacity(nrows);
    for cr in chunk_results {
        out.extend(cr);
    }
    out
}

/// Broyden's first method for solving F(x) = 0.
///
/// Quasi-Newton method that maintains an approximate Jacobian B and updates it
/// using the rank-1 formula: B_{k+1} = B_k + (Δf - B_k Δx) Δx^T / ||Δx||²
///
/// More efficient than Newton when the Jacobian is expensive to compute.
///
/// As `scipy.optimize.broyden1` raises `NoConvergence`, this fails with
/// [`OptError::NoConvergence`] when `maxiter` iterations pass without meeting `tol`;
/// [`root`] reports that case as an unconverged result instead.
pub fn broyden1<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    raise_no_convergence(broyden1_iterate(func, x0, tol, maxiter))
}

/// SciPy's nonlinear solvers raise `NoConvergence` when called directly, while `root` returns
/// the unconverged result; the `*_iterate` cores return the result and the public entry
/// points turn an unconverged one into the error.
fn raise_no_convergence(
    result: Result<MultivariateRootResult, OptError>,
) -> Result<MultivariateRootResult, OptError> {
    let result = result?;
    if result.converged {
        Ok(result)
    } else {
        Err(OptError::NoConvergence {
            detail: result.message,
        })
    }
}

fn broyden1_iterate<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    validate_multivariate_root_params(x0, tol, maxiter)?;
    let n = x0.len();

    let mut x = x0.to_vec();
    let mut fx = evaluate_multivariate_root(&func, &x, n, "broyden1")?;
    let mut nfev = 1usize;

    // Initialize approximate Jacobian as identity
    let mut b_inv: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            row
        })
        .collect();

    for iteration in 0..maxiter {
        let norm_fx: f64 = fx.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm_fx < tol {
            return Ok(MultivariateRootResult {
                x,
                fun: fx,
                // status: ‖F(x)‖₂ < tol
                converged: true,
                message: "broyden1 converged".to_string(),
                iterations: iteration,
                function_calls: nfev,
            });
        }

        // Compute step: dx = -B^{-1} F(x)
        let dx: Vec<f64> = (0..n)
            .map(|i| {
                -b_inv[i]
                    .iter()
                    .zip(fx.iter())
                    .map(|(b, f)| b * f)
                    .sum::<f64>()
            })
            .collect();

        // Update x
        let x_new: Vec<f64> = x.iter().zip(dx.iter()).map(|(xi, di)| xi + di).collect();
        let fx_new = evaluate_multivariate_root(&func, &x_new, n, "broyden1")?;
        nfev += 1;

        // Broyden update: B^{-1}_{k+1} = B^{-1}_k + (Δx - B^{-1}_k Δf) Δx^T B^{-1}_k / (Δx^T B^{-1}_k Δf)
        let df: Vec<f64> = fx_new
            .iter()
            .zip(fx.iter())
            .map(|(fn_, fo)| fn_ - fo)
            .collect();

        // b_inv_df = B^{-1} * Δf
        let b_inv_df: Vec<f64> = (0..n)
            .map(|i| {
                b_inv[i]
                    .iter()
                    .zip(df.iter())
                    .map(|(b, d)| b * d)
                    .sum::<f64>()
            })
            .collect();

        // numerator = Δx - B^{-1} Δf
        let numer: Vec<f64> = dx
            .iter()
            .zip(b_inv_df.iter())
            .map(|(d, bd)| d - bd)
            .collect();

        // dx^T B^{-1} = row vector
        let dx_b_inv: Vec<f64> = (0..n)
            .map(|j| {
                dx.iter()
                    .zip(b_inv.iter())
                    .map(|(d, row)| d * row[j])
                    .sum::<f64>()
            })
            .collect();

        // denominator = Δx^T B^{-1} Δf
        let denom: f64 = dx.iter().zip(b_inv_df.iter()).map(|(d, bd)| d * bd).sum();

        if denom.abs() > 1e-30 {
            for i in 0..n {
                for j in 0..n {
                    b_inv[i][j] += numer[i] * dx_b_inv[j] / denom;
                }
            }
        }

        x = x_new;
        fx = fx_new;
    }

    Ok(MultivariateRootResult {
        x,
        fun: fx,
        converged: false,
        message: format!("broyden1 failed to converge within {maxiter} iterations"),
        iterations: maxiter,
        function_calls: nfev,
    })
}

/// Broyden's second ("bad") method for root finding.
///
/// Matches `scipy.optimize.broyden2`.
///
/// Quasi-Newton method that maintains an approximate inverse Jacobian H and
/// updates it using:
///   H_{k+1} = H_k + (Δx - H_k Δf) Δf^T / ||Δf||²
///
/// This is the "bad" Broyden method (as opposed to broyden1 which is "good").
/// It tends to be slightly less robust but can work well on some problems.
///
/// Fails with [`OptError::NoConvergence`] where SciPy raises `NoConvergence`; see
/// [`broyden1`].
pub fn broyden2<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    raise_no_convergence(broyden2_iterate(func, x0, tol, maxiter))
}

fn broyden2_iterate<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    validate_multivariate_root_params(x0, tol, maxiter)?;
    let n = x0.len();

    let mut x = x0.to_vec();
    let mut fx = evaluate_multivariate_root(&func, &x, n, "broyden2")?;
    let mut nfev = 1usize;

    // Initialize approximate inverse Jacobian as identity
    let mut h: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            row
        })
        .collect();

    for iteration in 0..maxiter {
        let norm_fx: f64 = fx.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm_fx < tol {
            return Ok(MultivariateRootResult {
                x,
                fun: fx,
                // status: ‖F(x)‖₂ < tol
                converged: true,
                message: "broyden2 converged".to_string(),
                iterations: iteration,
                function_calls: nfev,
            });
        }

        // Compute step: dx = -H * F(x)
        let dx: Vec<f64> = (0..n)
            .map(|i| {
                -h[i]
                    .iter()
                    .zip(fx.iter())
                    .map(|(hi, fi)| hi * fi)
                    .sum::<f64>()
            })
            .collect();

        // Update x
        let x_new: Vec<f64> = x.iter().zip(dx.iter()).map(|(xi, di)| xi + di).collect();
        let fx_new = evaluate_multivariate_root(&func, &x_new, n, "broyden2")?;
        nfev += 1;

        // Broyden's "bad" update: H_{k+1} = H_k + (Δx - H_k Δf) Δf^T / ||Δf||²
        let df: Vec<f64> = fx_new
            .iter()
            .zip(fx.iter())
            .map(|(fn_, fo)| fn_ - fo)
            .collect();

        // ||Δf||²
        let df_norm_sq: f64 = df.iter().map(|d| d * d).sum();

        if df_norm_sq > 1e-30 {
            // H_k Δf
            let h_df: Vec<f64> = (0..n)
                .map(|i| {
                    h[i].iter()
                        .zip(df.iter())
                        .map(|(hi, dfi)| hi * dfi)
                        .sum::<f64>()
                })
                .collect();

            // numerator = Δx - H_k Δf
            let numer: Vec<f64> = dx
                .iter()
                .zip(h_df.iter())
                .map(|(dxi, hdf)| dxi - hdf)
                .collect();

            // Update H: H_{k+1}[i][j] = H_k[i][j] + numer[i] * df[j] / ||Δf||²
            for i in 0..n {
                for j in 0..n {
                    h[i][j] += numer[i] * df[j] / df_norm_sq;
                }
            }
        }

        x = x_new;
        fx = fx_new;
    }

    Ok(MultivariateRootResult {
        x,
        fun: fx,
        converged: false,
        message: format!("broyden2 failed to converge within {maxiter} iterations"),
        iterations: maxiter,
        function_calls: nfev,
    })
}

/// Anderson acceleration for root finding.
///
/// Matches `scipy.optimize.anderson`.
///
/// Anderson acceleration (also known as Anderson mixing or DIIS) accelerates
/// the convergence of fixed-point iterations by using a history of previous
/// iterates to compute an optimal linear combination.
///
/// For solving f(x) = 0, it reformulates as a fixed-point problem x = x + f(x)
/// and applies mixing to accelerate convergence.
///
/// # Arguments
/// * `func` - Function f(x) whose root is sought
/// * `x0` - Initial guess
/// * `tol` - Convergence tolerance on ||f(x)||
/// * `maxiter` - Maximum iterations
/// * `m` - Number of previous iterates to store (mixing memory)
/// * `beta` - Mixing parameter (step size, typically 1.0)
///
/// Fails with [`OptError::NoConvergence`] where SciPy raises `NoConvergence`; see
/// [`broyden1`].
pub fn anderson<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
    m: usize,
    beta: f64,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    raise_no_convergence(anderson_iterate(func, x0, tol, maxiter, m, beta))
}

fn anderson_iterate<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
    m: usize,
    beta: f64,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    validate_multivariate_root_params(x0, tol, maxiter)?;
    let n = x0.len();
    if m == 0 {
        return Err(OptError::InvalidArgument {
            detail: "anderson memory m must be greater than zero".to_string(),
        });
    }
    if !beta.is_finite() {
        return Err(OptError::InvalidArgument {
            detail: "anderson beta must be finite".to_string(),
        });
    }

    let mut x = x0.to_vec();
    let mut fx = evaluate_multivariate_root(&func, &x, n, "anderson")?;
    let mut nfev = 1usize;

    // History storage: stores (x_k, f_k) pairs
    let mut x_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut f_hist: Vec<Vec<f64>> = Vec::with_capacity(m);

    for iteration in 0..maxiter {
        let norm_fx: f64 = fx.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm_fx < tol {
            return Ok(MultivariateRootResult {
                x,
                fun: fx,
                // status: ‖f(x)‖₂ < tol
                converged: true,
                message: "anderson converged".to_string(),
                iterations: iteration,
                function_calls: nfev,
            });
        }

        // Store current iterate in history
        if x_hist.len() >= m {
            x_hist.remove(0);
            f_hist.remove(0);
        }
        x_hist.push(x.clone());
        f_hist.push(fx.clone());

        // Compute the Anderson mixing step (displacement from the current x).
        let mk = x_hist.len();
        let step: Vec<f64> = if mk == 1 {
            // Simple fixed-point step: x + beta * f(x).
            (0..n).map(|i| beta * fx[i]).collect()
        } else {
            // Build the residual difference matrix ΔF_j = f_{j+1} - f_j.
            let num_cols = mk - 1;
            let mut delta_f: Vec<Vec<f64>> = Vec::with_capacity(num_cols);
            for j in 0..num_cols {
                let df: Vec<f64> = f_hist[j + 1]
                    .iter()
                    .zip(f_hist[j].iter())
                    .map(|(a, b)| a - b)
                    .collect();
                delta_f.push(df);
            }

            // Normal equations (ΔFᵀΔF) γ = ΔFᵀ f_k with Tikhonov (w0) regularization,
            // so an ill-conditioned ΔFᵀΔF cannot produce huge, divergent γ.
            let mut ata = vec![vec![0.0; num_cols]; num_cols];
            let mut atb = vec![0.0; num_cols];
            for i in 0..num_cols {
                for j in 0..num_cols {
                    ata[i][j] = delta_f[i]
                        .iter()
                        .zip(delta_f[j].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                }
                atb[i] = delta_f[i].iter().zip(fx.iter()).map(|(a, b)| a * b).sum();
            }
            const W0: f64 = 0.01;
            let max_diag = (0..num_cols).map(|i| ata[i][i]).fold(0.0_f64, f64::max);
            let reg = W0 * W0 * max_diag.max(1.0e-30);
            for (i, row) in ata.iter_mut().enumerate() {
                row[i] += reg;
            }
            let gamma = solve_small_system(&ata, &atb);

            // step = beta*f_k - Σ_j γ_j (Δx_j + beta·Δf_j).
            let mut step = vec![0.0; n];
            for (i, s) in step.iter_mut().enumerate() {
                *s = beta * fx[i];
            }
            for j in 0..num_cols {
                for (i, s) in step.iter_mut().enumerate() {
                    let dx_ji = x_hist[j + 1][i] - x_hist[j][i];
                    let df_ji = delta_f[j][i];
                    *s -= gamma[j] * (dx_ji + beta * df_ji);
                }
            }
            step
        };

        // Apply the (w0-regularized) Anderson step. A backtracking line search is
        // deliberately NOT used here: Anderson must take its steps to accumulate the
        // residual history that the least-squares mixing relies on to correct the
        // search direction, so the w0 regularization (not a line search) is what
        // tames the previously-divergent, ill-conditioned coefficients.
        for (xi, si) in x.iter_mut().zip(step.iter()) {
            *xi += si;
        }
        fx = evaluate_multivariate_root(&func, &x, n, "anderson")?;
        nfev += 1;
    }

    Ok(MultivariateRootResult {
        x,
        fun: fx,
        converged: false,
        message: format!("anderson failed to converge within {maxiter} iterations"),
        iterations: maxiter,
        function_calls: nfev,
    })
}

// Scaled L2 norm: finite tiny/large residuals must not become zero/infinity
// merely because their squares underflow/overflow.
fn euclidean_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |norm, &value| norm.hypot(value))
}

fn nk_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn nk_check_vector(values: &[f64], expected: usize, context: &str) -> Result<(), OptError> {
    if values.len() != expected {
        return Err(OptError::InvalidArgument {
            detail: format!(
                "newton_krylov: {context} length is {}, expected {expected}",
                values.len()
            ),
        });
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(OptError::NonFiniteInput {
            detail: format!("newton_krylov: {context} contains a non-finite value"),
        });
    }
    Ok(())
}

// Restarted GMRES. At most restart+1 Arnoldi vectors and a
// (restart+1) x restart Hessenberg matrix are live, independent of n.
// max_iter counts Arnoldi steps across all restarts; each cycle additionally
// evaluates A*x to check the true residual of the accumulated solution.
fn nk_gmres<MV>(
    matvec: &mut MV,
    b: &[f64],
    tol: f64,
    restart: usize,
    max_iter: usize,
) -> Result<Vec<f64>, OptError>
where
    MV: FnMut(&[f64]) -> Result<Vec<f64>, OptError>,
{
    if restart == 0 || max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(OptError::InvalidArgument {
            detail: String::from("newton_krylov: inner limits and tolerance must be positive"),
        });
    }
    let n = b.len();
    let bnorm = euclidean_norm(b);
    if !bnorm.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("newton_krylov: inner right-hand-side norm is not finite"),
        });
    }
    let mut x = vec![0.0; n];
    if bnorm == 0.0 {
        return Ok(x);
    }
    let width = restart.min(n).min(max_iter);
    let mut residual = b.to_vec();
    let mut iterations = 0usize;

    while iterations < max_iter {
        let beta = euclidean_norm(&residual);
        if beta / bnorm <= tol {
            break;
        }
        let m = width.min(max_iter - iterations);
        let mut q: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        let mut h = vec![vec![0.0_f64; m]; m + 1];
        let mut cs = vec![0.0_f64; m];
        let mut sn = vec![0.0_f64; m];
        let mut g = vec![0.0_f64; m + 1];
        g[0] = beta;
        q.push(residual.iter().map(|v| v / beta).collect());

        let mut k_used = 0;
        let mut cycle_breakdown = false;
        for k in 0..m {
            let mut w = matvec(&q[k])?;
            nk_check_vector(&w, n, "Jacobian-vector product")?;
            let column_norm = euclidean_norm(&w);
            if !column_norm.is_finite() {
                return Err(OptError::NonFiniteInput {
                    detail: String::from("newton_krylov: Arnoldi column norm is not finite"),
                });
            }
            // Two-pass modified Gram-Schmidt prevents loss of orthogonality
            // from masquerading as convergence near a dependent Krylov vector.
            for _ in 0..2 {
                for i in 0..=k {
                    let projection = nk_dot(&w, &q[i]);
                    h[i][k] += projection;
                    for j in 0..n {
                        w[j] -= projection * q[i][j];
                    }
                }
            }
            h[k + 1][k] = euclidean_norm(&w);
            // Arnoldi breakdown depends on the operator column, not ||b||:
            // rescaling the residual must not change the retained subspace.
            let breakdown = h[k + 1][k] <= f64::EPSILON * column_norm;
            cycle_breakdown = breakdown;
            if !breakdown {
                let norm = h[k + 1][k];
                q.push(w.iter().map(|v| v / norm).collect());
            }
            for i in 0..k {
                let temp = cs[i] * h[i][k] + sn[i] * h[i + 1][k];
                h[i + 1][k] = -sn[i] * h[i][k] + cs[i] * h[i + 1][k];
                h[i][k] = temp;
            }
            let diagonal = h[k][k].hypot(h[k + 1][k]);
            iterations += 1;
            k_used = k + 1;
            if diagonal == 0.0 {
                break;
            }
            if !diagonal.is_finite() {
                return Err(OptError::NonFiniteInput {
                    detail: String::from("newton_krylov: projected system is not finite"),
                });
            }
            cs[k] = h[k][k] / diagonal;
            sn[k] = h[k + 1][k] / diagonal;
            h[k][k] = diagonal;
            h[k + 1][k] = 0.0;
            g[k + 1] = -sn[k] * g[k];
            g[k] *= cs[k];
            if g[k + 1].abs() / bnorm <= tol || breakdown {
                break;
            }
        }

        let mut y = vec![0.0_f64; k_used];
        for i in (0..k_used).rev() {
            let mut value = g[i];
            for j in (i + 1)..k_used {
                value -= h[i][j] * y[j];
            }
            y[i] = if h[i][i] != 0.0 { value / h[i][i] } else { 0.0 };
        }
        for i in 0..k_used {
            for j in 0..n {
                x[j] += y[i] * q[i][j];
            }
        }
        nk_check_vector(&x, n, "inner solution")?;
        let ax = matvec(&x)?;
        nk_check_vector(&ax, n, "restarted Jacobian-vector product")?;
        residual = b.iter().zip(ax).map(|(b, ax)| b - ax).collect();
        nk_check_vector(&residual, n, "inner residual")?;
        if !euclidean_norm(&residual).is_finite() {
            return Err(OptError::NonFiniteInput {
                detail: String::from("newton_krylov: inner residual norm is not finite"),
            });
        }
        // The Krylov space cannot grow after breakdown. Return the available
        // step even if finite-difference noise prevents the inner tolerance;
        // only the outer nonlinear residual can certify convergence.
        if cycle_breakdown {
            break;
        }
    }
    Ok(x)
}

/// Controls for a Jacobian-free nonlinear solve with restarted GMRES.
///
/// The outer stopping condition is the L2 residual norm, as in this crate's
/// existing [`newton_krylov`] API. This method uses restarted GMRES, not SciPy's
/// default LGMRES augmentation; no Jacobian or n-by-n Krylov workspace is formed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonKrylovOptions {
    /// Stop when the L2 norm of the nonlinear residual is below this value.
    pub f_tol: f64,
    /// Maximum nonlinear iterations.
    pub max_iter: usize,
    /// Maximum Arnoldi basis size per restart (default 20).
    pub inner_restart: usize,
    /// Maximum Arnoldi steps per Newton solve, across all restarts (default 100).
    /// A cycle also performs one product to check its true residual.
    pub inner_maxiter: usize,
}

impl Default for NewtonKrylovOptions {
    fn default() -> Self {
        Self {
            f_tol: 1e-10,
            max_iter: 200,
            inner_restart: 20,
            inner_maxiter: 100,
        }
    }
}

/// Solve F(x) = 0 with a Jacobian-free Newton method and restarted GMRES.
///
/// Jacobian-vector products use finite differences and the Newton step is
/// globalized by an Armijo line search. The inner basis is bounded at 20 vectors
/// by default, so workspace grows linearly with the number of unknowns.
/// Use [`newton_krylov_with_options`] to set the restart and inner iteration limits.
///
/// Terminates when the L2 residual norm is below `f_tol`. Returns
/// [`OptError::NoConvergence`] on exhaustion; [`root`] with
/// [`MultivariateRootMethod::NewtonKrylov`] instead returns a nonconverged result.
pub fn newton_krylov<F>(
    func: F,
    x0: &[f64],
    f_tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    newton_krylov_with_options(
        func,
        x0,
        NewtonKrylovOptions {
            f_tol,
            max_iter: maxiter,
            ..NewtonKrylovOptions::default()
        },
    )
}

/// Configurable Jacobian-free Newton solve with bounded-memory restarted GMRES.
///
/// The Jacobian-free workspace is `O(n*m + m*m)`, where m is the smaller of the
/// problem dimension, `inner_restart` and `inner_maxiter`. Every residual callback
/// must return exactly one finite value per unknown, including during numerical
/// differentiation and line search; callback failures return a typed error.
pub fn newton_krylov_with_options<F>(
    func: F,
    x0: &[f64],
    options: NewtonKrylovOptions,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    raise_no_convergence(newton_krylov_iterate_with_options(func, x0, options))
}

fn newton_krylov_iterate<F>(
    func: F,
    x0: &[f64],
    f_tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    newton_krylov_iterate_with_options(
        func,
        x0,
        NewtonKrylovOptions {
            f_tol,
            max_iter: maxiter,
            ..NewtonKrylovOptions::default()
        },
    )
}

fn newton_krylov_iterate_with_options<F>(
    func: F,
    x0: &[f64],
    options: NewtonKrylovOptions,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    let NewtonKrylovOptions {
        f_tol,
        max_iter,
        inner_restart,
        inner_maxiter,
    } = options;
    validate_multivariate_root_params(x0, f_tol, max_iter)?;
    if inner_restart == 0 || inner_maxiter == 0 {
        return Err(OptError::InvalidArgument {
            detail: String::from("newton_krylov: inner iteration limits must be positive"),
        });
    }
    let n = x0.len();
    let evaluate = |point: &[f64]| {
        nk_check_vector(point, n, "evaluation point")?;
        evaluate_multivariate_root(&func, point, n, "newton_krylov")
    };
    let mut x = x0.to_vec();
    let mut fx = evaluate(&x)?;
    let mut nfev = 1usize;

    for iteration in 0..max_iter {
        let norm_fx = euclidean_norm(&fx);
        if norm_fx < f_tol {
            return Ok(MultivariateRootResult {
                x,
                fun: fx,
                // status: the L2 nonlinear residual is below f_tol.
                converged: true,
                message: "newton_krylov converged".to_string(),
                iterations: iteration,
                function_calls: nfev,
            });
        }
        if !norm_fx.is_finite() {
            return Err(OptError::NonFiniteInput {
                detail: String::from("newton_krylov: residual norm is not finite"),
            });
        }

        let eta = (0.1 * norm_fx).clamp(1e-10, 0.1);
        let rhs: Vec<f64> = fx.iter().map(|v| -v).collect();
        let normx = euclidean_norm(&x);
        if !normx.is_finite() {
            return Err(OptError::NonFiniteInput {
                detail: String::from("newton_krylov: parameter norm is not finite"),
            });
        }
        let step = f64::EPSILON.sqrt() * (1.0 + normx);
        let mut matvec = |v: &[f64]| -> Result<Vec<f64>, OptError> {
            let normv = euclidean_norm(v);
            if normv == 0.0 {
                return Ok(vec![0.0; n]);
            }
            if !normv.is_finite() {
                return Err(OptError::NonFiniteInput {
                    detail: String::from("newton_krylov: direction norm is not finite"),
                });
            }
            // Normalize before applying the step: step/normv can overflow
            // for a tiny vector even when its perturbation is representable.
            let xp: Vec<f64> = x
                .iter()
                .zip(v)
                .map(|(xi, vi)| xi + step * (vi / normv))
                .collect();
            let fxp = evaluate(&xp)?;
            nfev += 1;
            let product: Vec<f64> = fxp
                .iter()
                .zip(&fx)
                .map(|(a, b)| ((a - b) / step) * normv)
                .collect();
            nk_check_vector(&product, n, "finite-difference Jacobian product")?;
            Ok(product)
        };
        let dx = nk_gmres(&mut matvec, &rhs, eta, inner_restart, inner_maxiter)?;

        let mut lam = 1.0_f64;
        let (x_next, fx_next) = loop {
            let x_new: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + lam * di).collect();
            let fx_new = evaluate(&x_new)?;
            nfev += 1;
            let norm_new = euclidean_norm(&fx_new);
            if !norm_new.is_finite() {
                return Err(OptError::NonFiniteInput {
                    detail: String::from("newton_krylov: trial residual norm is not finite"),
                });
            }
            if norm_new < (1.0 - 1e-4 * lam) * norm_fx || lam < 1e-10 {
                break (x_new, fx_new);
            }
            lam *= 0.5;
        };
        x = x_next;
        fx = fx_next;
    }

    let converged = euclidean_norm(&fx) < f_tol;
    Ok(MultivariateRootResult {
        x,
        fun: fx,
        converged,
        message: if converged {
            "newton_krylov converged".to_string()
        } else {
            "newton_krylov reached maxiter without converging".to_string()
        },
        iterations: max_iter,
        function_calls: nfev,
    })
}

fn df_sane_line_search_budget(maxiter: usize, n: usize) -> usize {
    let per_iteration = n.saturating_mul(2).saturating_add(4);
    maxiter.saturating_mul(per_iteration).saturating_add(1000)
}

/// Normalize a difference without losing a finite pair to subtraction overflow.
fn df_sane_scaled_difference(
    difference: &[f64],
    next: &[f64],
    previous: &[f64],
) -> (f64, Vec<f64>) {
    let scale = difference
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale == 0.0 {
        return (0.0, vec![0.0; difference.len()]);
    }
    if scale.is_finite() {
        return (
            scale,
            difference.iter().map(|value| value / scale).collect(),
        );
    }
    let scale = next
        .iter()
        .chain(previous)
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    (
        scale,
        next.iter()
            .zip(previous)
            .map(|(next, previous)| next / scale - previous / scale)
            .collect(),
    )
}

/// The spectral quotient is invariant to a common coordinate/residual scale.
/// Keep ordinary arithmetic, but do not form zero/zero or infinity/infinity
/// from perfectly finite steps and residual differences.
fn df_sane_spectral_parameter(
    previous_x: &[f64],
    next_x: &[f64],
    previous_f: &[f64],
    next_f: &[f64],
) -> f64 {
    let step: Vec<f64> = next_x.iter().zip(previous_x).map(|(a, b)| a - b).collect();
    let difference: Vec<f64> = next_f.iter().zip(previous_f).map(|(a, b)| a - b).collect();
    let ss = nk_dot(&step, &step);
    let sy = nk_dot(&step, &difference);
    if ss.is_normal() && sy.is_normal() {
        return ss / sy;
    }

    let (step_scale, step) = df_sane_scaled_difference(&step, next_x, previous_x);
    let (difference_scale, difference) = df_sane_scaled_difference(&difference, next_f, previous_f);
    if step_scale == 0.0 || difference_scale == 0.0 {
        return 1.0;
    }
    let ss = nk_dot(&step, &step);
    let sy = nk_dot(&step, &difference);
    if sy == 0.0 {
        return 1.0;
    }
    let quotient = (step_scale / difference_scale) * (ss / sy);
    if quotient.is_finite() && quotient != 0.0 {
        return quotient;
    }
    // Individual factors can overflow or underflow although their product
    // is finite. The iteration clamps the final quotient's magnitude.
    (step_scale.ln() - difference_scale.ln() + ss.ln() - sy.abs().ln())
        .exp()
        .copysign(sy)
}

fn df_sane_evaluate<F>(func: &F, x: &[f64], n: usize) -> Result<Vec<f64>, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    if x.iter().any(|value| !value.is_finite()) {
        return Err(OptError::NonFiniteInput {
            detail: String::from("df_sane: trial point must contain only finite values"),
        });
    }
    evaluate_multivariate_root(func, x, n, "df_sane")
}

/// Solve `F(x) = 0` with the derivative-free spectral residual method (DF-SANE),
/// matching `scipy.optimize.root(method='df-sane')`.
///
/// Uses spectral (Barzilai-Borwein) steps `d = -σ_k F(x_k)` with the Cruz-
/// Martinez-Raydan nonmonotone backtracking line search (window `M = 10`,
/// `η_k = ‖F₀‖²/(1+k)²`). Converges when `‖F(x_k)‖ < ftol·‖F(x₀)‖ + 1e-300`.
///
/// Every callback must preserve the initial vector length and return finite
/// values. Convergence uses a scaled norm, so squaring a tiny residual cannot
/// turn it into a root. Exhausting the line-search evaluation budget returns
/// the last accepted iterate with `converged = false`.
pub fn df_sane<F>(
    func: F,
    x0: &[f64],
    ftol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    validate_multivariate_root_params(x0, ftol, maxiter)?;
    let n = x0.len();
    const M: usize = 10;
    const SIGMA_EPS: f64 = 1e-10;
    const GAMMA: f64 = 1e-4;
    const TAU_MIN: f64 = 0.1;
    const TAU_MAX: f64 = 0.5;
    let fatol = 1e-300;

    let mut x_k = x0.to_vec();
    let mut f_k_res = df_sane_evaluate(&func, &x_k, n)?;
    let mut nfev = 1usize;
    let f0_norm = euclidean_norm(&f_k_res);
    if !f0_norm.is_finite() {
        return Err(OptError::NonFiniteInput {
            detail: String::from("df_sane: initial residual norm is not finite"),
        });
    }
    let initial_merit = nk_dot(&f_k_res, &f_k_res);
    // A common positive scale leaves the Cruz inequalities unchanged. Use
    // ordinary arithmetic when safe; otherwise normalize before squaring.
    // Leave headroom for the nonmonotone allowance f_bar + eta.
    let merit_scale =
        if f0_norm > 0.0 && (!initial_merit.is_normal() || initial_merit > f64::MAX / 16.0) {
            f0_norm
        } else {
            1.0
        };
    let merit = |fv: &[f64]| -> f64 { fv.iter().map(|value| (value / merit_scale).powi(2)).sum() };
    let mut f_k = merit(&f_k_res);
    let f_0 = f_k;
    let mut sigma_k = 1.0_f64;
    let mut prev_fs: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    prev_fs.push_back(f_k);
    let max_nfev = df_sane_line_search_budget(maxiter, n);

    for k in 0..maxiter {
        if euclidean_norm(&f_k_res) < ftol * f0_norm + fatol {
            return Ok(MultivariateRootResult {
                x: x_k,
                fun: f_k_res,
                // status: the unsquared residual norm satisfies the tolerance.
                converged: true,
                message: "df_sane converged".to_string(),
                iterations: k,
                function_calls: nfev,
            });
        }
        // Clamp the spectral parameter magnitude.
        if sigma_k.abs() > 1.0 / SIGMA_EPS {
            sigma_k = sigma_k.signum() / SIGMA_EPS;
        } else if sigma_k.abs() < SIGMA_EPS {
            sigma_k = SIGMA_EPS;
        }
        let d: Vec<f64> = f_k_res.iter().map(|v| -sigma_k * v).collect();
        let eta = f_0 / ((1 + k) as f64).powi(2);
        let f_bar = prev_fs.iter().cloned().fold(f64::MIN, f64::max);
        let fk_cur = f_k;

        // Validate both arms and bound every callback. A rejected trial must
        // never replace the accepted state merely because the budget ran out.
        let mut alpha_p = 1.0_f64;
        let mut alpha_m = 1.0_f64;
        let accepted = loop {
            if nfev >= max_nfev {
                break None;
            }
            let xp: Vec<f64> = x_k
                .iter()
                .zip(&d)
                .map(|(xi, di)| xi + alpha_p * di)
                .collect();
            let fp_res = df_sane_evaluate(&func, &xp, n)?;
            nfev += 1;
            let fp = merit(&fp_res);
            if fp <= f_bar + eta - GAMMA * alpha_p * alpha_p * fk_cur {
                break Some((xp, fp, fp_res));
            }
            let alpha_tp = alpha_p * alpha_p * fk_cur / (fp + (2.0 * alpha_p - 1.0) * fk_cur);

            if nfev >= max_nfev {
                break None;
            }
            let xm: Vec<f64> = x_k
                .iter()
                .zip(&d)
                .map(|(xi, di)| xi - alpha_m * di)
                .collect();
            let fm_res = df_sane_evaluate(&func, &xm, n)?;
            nfev += 1;
            let fm = merit(&fm_res);
            if fm <= f_bar + eta - GAMMA * alpha_m * alpha_m * fk_cur {
                break Some((xm, fm, fm_res));
            }
            let alpha_tm = alpha_m * alpha_m * fk_cur / (fm + (2.0 * alpha_m - 1.0) * fk_cur);

            alpha_p = alpha_tp.clamp(TAU_MIN * alpha_p, TAU_MAX * alpha_p);
            alpha_m = alpha_tm.clamp(TAU_MIN * alpha_m, TAU_MAX * alpha_m);
        };
        let Some((xp, fp, fp_res)) = accepted else {
            return Ok(MultivariateRootResult {
                x: x_k,
                fun: f_k_res,
                converged: false,
                message: String::from("df_sane exhausted its line-search evaluation budget"),
                iterations: k,
                function_calls: nfev,
            });
        };

        sigma_k = df_sane_spectral_parameter(&x_k, &xp, &f_k_res, &fp_res);
        x_k = xp;
        f_k_res = fp_res;
        f_k = fp;
        prev_fs.push_back(fp);
        if prev_fs.len() > M {
            prev_fs.pop_front();
        }
    }

    let converged = euclidean_norm(&f_k_res) < ftol * f0_norm + fatol;
    Ok(MultivariateRootResult {
        x: x_k,
        fun: f_k_res,
        converged,
        message: if converged {
            "df_sane converged".to_string()
        } else {
            "df_sane reached maxiter without converging".to_string()
        },
        iterations: maxiter,
        function_calls: nfev,
    })
}

/// Minimize the sum of squared residuals with Levenberg–Marquardt.
///
/// The residual vector must have at least as many entries as there are
/// parameters and keep its shape throughout the solve. A least-squares
/// optimum can have nonzero residuals. `tol` controls the relative cost,
/// parameter and orthogonality tests. `maxiter` bounds trial steps.
pub fn lm_root<F>(
    func: F,
    x0: &[f64],
    tol: f64,
    maxiter: usize,
) -> Result<MultivariateRootResult, OptError>
where
    F: Fn(&[f64]) -> Vec<f64>,
{
    use crate::curvefit::{LeastSquaresOptions, finite_diff_jacobian_into, lm_iterations};

    validate_multivariate_root_params(x0, tol, maxiter)?;
    // Include every model evaluation in the root result, including the
    // finite-difference probes excluded from least_squares' nfev.
    let calls = std::cell::Cell::new(0);
    let counted = |x: &[f64]| {
        calls.set(calls.get() + 1);
        func(x)
    };
    let initial = counted(x0);
    if initial.len() >= x0.len() && initial.iter().all(|&value| value == 0.0) {
        return Ok(MultivariateRootResult {
            x: x0.to_vec(),
            fun: initial,
            // status: all residuals vanish at the initial point.
            converged: true,
            message: String::from("All residuals are zero at the initial point."),
            iterations: 0,
            function_calls: calls.get(),
        });
    }
    let mut perturbed = Vec::new();
    let fit = lm_iterations(
        |x| {
            let values = counted(x);
            if values.iter().any(|value| !value.is_finite()) {
                return Err(OptError::NonFiniteInput {
                    detail: String::from(
                        "lm_root: function output must contain only finite values",
                    ),
                });
            }
            Ok(values)
        },
        |x, r, jac| finite_diff_jacobian_into(&counted, x, r, None, jac, &mut perturbed),
        x0,
        &LeastSquaresOptions {
            xtol: tol,
            ftol: tol,
            gtol: tol,
            // The initial evaluation precedes the first trial.
            max_nfev: Some(maxiter.saturating_add(1)),
            ..LeastSquaresOptions::default()
        },
        Some(initial),
    )?;
    Ok(MultivariateRootResult {
        x: fit.x,
        fun: fit.fun,
        converged: fit.success,
        message: fit.message,
        iterations: fit.nfev - 1,
        function_calls: calls.get(),
    })
}

/// Solve a small linear system Ax = b using Gaussian elimination with partial pivoting.
fn solve_small_system(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    if n == 0 {
        return vec![];
    }

    // Create augmented matrix
    let mut aug: Vec<Vec<f64>> = a.to_vec();
    let mut rhs = b.to_vec();

    // Forward elimination with partial pivoting
    for col in 0..n {
        // Find pivot
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for (row, row_values) in aug.iter().enumerate().take(n).skip(col + 1) {
            if row_values[col].abs() > max_val {
                max_val = row_values[col].abs();
                max_row = row;
            }
        }

        // Swap rows
        if max_row != col {
            aug.swap(col, max_row);
            rhs.swap(col, max_row);
        }

        // Check for singularity
        if aug[col][col].abs() < 1e-14 {
            // Return zero coefficients for singular matrix
            return vec![0.0; n];
        }

        // Eliminate
        let pivot = aug[col][col];
        let pivot_row = aug[col].clone();
        let rhs_col = rhs[col];
        for (row, row_values) in aug.iter_mut().enumerate().take(n).skip(col + 1) {
            let factor = row_values[col] / pivot;
            for (entry, pivot_entry) in row_values[col..n].iter_mut().zip(pivot_row[col..n].iter())
            {
                *entry -= factor * *pivot_entry;
            }
            rhs[row] -= factor * rhs_col;
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= aug[i][j] * x[j];
        }
        x[i] = sum / aug[i][i];
    }

    x
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, OnceLock};
    use std::time::{SystemTime, UNIX_EPOCH};

    use fsci_runtime::RuntimeMode;
    use proptest::prelude::*;
    use serde::Serialize;

    use super::{
        MultivariateRootMethod, MultivariateRootOptions, anderson, broyden1, broyden2, fsolve,
        lm_root, root, root_many, toms748_inverse_poly_zero,
    };
    use crate::{
        ConvergenceStatus, RootMethod, RootOptions, RootResults, bisect, brenth, brentq,
        brentq_many, df_sane, halley, newton, newton_krylov, newton_many, newton_scalar, ridder,
        root_scalar, secant, secant_many, toms748,
    };

    #[derive(Debug, Serialize)]
    struct TestLogEntry<'a> {
        test_id: &'a str,
        optimizer: &'a str,
        problem: &'a str,
        n_dim: usize,
        mode: &'a str,
        converged: bool,
        nfev: usize,
        final_f: Option<f64>,
        seed: u64,
        timestamp_ms: u64,
    }

    fn test_log_sink() -> &'static Mutex<Vec<String>> {
        static TEST_LOGS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
        TEST_LOGS.get_or_init(|| Mutex::new(Vec::new()))
    }

    fn now_unix_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64)
    }

    fn mode_name(mode: RuntimeMode) -> &'static str {
        match mode {
            RuntimeMode::Strict => "strict",
            RuntimeMode::Hardened => "hardened",
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_test_log(
        test_id: &str,
        optimizer: &str,
        problem: &str,
        mode: RuntimeMode,
        converged: bool,
        nfev: usize,
        final_f: Option<f64>,
        seed: u64,
    ) {
        let entry = TestLogEntry {
            test_id,
            optimizer,
            problem,
            n_dim: 1,
            mode: mode_name(mode),
            converged,
            nfev,
            final_f,
            seed,
            timestamp_ms: now_unix_ms(),
        };
        let payload = serde_json::to_string(&entry).expect("serialize test log");
        let parsed: serde_json::Value =
            serde_json::from_str(&payload).expect("re-parse serialized log payload");
        assert!(parsed.get("test_id").is_some());
        assert!(parsed.get("optimizer").is_some());
        assert!(parsed.get("timestamp_ms").is_some());
        test_log_sink()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(payload);
    }

    fn cubic(x: f64) -> f64 {
        x * x * x - 2.0
    }

    fn monotone_linear(x: f64) -> f64 {
        x - 3.0
    }

    fn discontinuous_step(x: f64) -> f64 {
        if x < 0.5 { -1.0 } else { 1.0 }
    }

    #[test]
    fn bisect_finds_root() {
        let options = RootOptions {
            method: Some(RootMethod::Bisect),
            xtol: 1.0e-10,
            rtol: 1.0e-10,
            maxiter: 200,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result: RootResults = bisect(cubic, (0.0, 2.0), options).expect("bisect executes");
        assert!(result.converged, "{}", result.message);
        assert_eq!(result.flag, "converged");
        assert_eq!(result.status, ConvergenceStatus::Success);
        assert!((result.root - 2f64.cbrt()).abs() < 1.0e-8);
        push_test_log(
            "bisect-monotone-root",
            "bisect",
            "cubic",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(cubic(result.root)),
            301,
        );
    }

    #[test]
    fn root_results_flags_match_scipy_status_strings() {
        let cases = [
            (ConvergenceStatus::Success, "converged", true),
            (ConvergenceStatus::MaxIterations, "convergence error", false),
            (
                ConvergenceStatus::MaxEvaluations,
                "convergence error",
                false,
            ),
            (ConvergenceStatus::PrecisionLoss, "convergence error", false),
            (ConvergenceStatus::CallbackStop, "convergence error", false),
            (ConvergenceStatus::NanEncountered, "value error", false),
            (ConvergenceStatus::OutOfBounds, "value error", false),
            (ConvergenceStatus::NotImplemented, "value error", false),
            (ConvergenceStatus::InvalidInput, "value error", false),
        ];

        for (status, expected_flag, expected_converged) in cases {
            let result = RootResults::terminal(
                RootMethod::Bisect,
                0.0,
                expected_converged,
                status,
                0,
                0,
                "test status",
            );
            assert_eq!(result.flag, expected_flag);
            assert_eq!(result.converged, expected_converged);
        }
    }

    #[test]
    fn df_sane_finds_roots() {
        // F(x) = [x0+x1-3, x0^2+x1^2-5]; root (2,1).
        let f1 = |x: &[f64]| vec![x[0] + x[1] - 3.0, x[0] * x[0] + x[1] * x[1] - 5.0];
        let r = df_sane(f1, &[2.0, 0.5], 1e-8, 1000).unwrap();
        assert!(r.converged, "{}", r.message);
        let fr: f64 = r.fun.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(fr < 1e-6, "||F|| = {fr}");

        // Powell singular-ish smooth system with root at origin-shifted point.
        let f2 = |x: &[f64]| vec![(x[0] - 1.0).powi(3) - x[1] + 1.0, x[1] - 2.0];
        let r2 = df_sane(f2, &[2.0, 3.0], 1e-8, 2000).unwrap();
        assert!(r2.converged, "{}", r2.message);
        // root: x1=2, (x0-1)^3 = x1-1 = 1 -> x0 = 2.
        assert!(
            (r2.x[0] - 2.0).abs() < 1e-4 && (r2.x[1] - 2.0).abs() < 1e-4,
            "x = {:?}",
            r2.x
        );
    }

    #[test]
    fn df_sane_preserves_roots_across_extreme_coordinate_scales() {
        for scale in [1e-200, 1.0, 1e200] {
            let result = df_sane(
                |x| vec![scale * ((x[0] / scale).powi(2) - 2.0)],
                &[scale],
                1e-10,
                100,
            )
            .expect("finite scaled residuals must not overflow or vanish when squared");
            assert!(result.converged, "{scale:e}: {result:?}");
            assert!(result.iterations > 0, "the initial residual is not a root");
            assert!((result.x[0] / scale - 2.0_f64.sqrt()).abs() < 1e-10);
            assert!(result.fun[0].abs() / scale < 1e-10);
            assert!(result.function_calls < 30);
        }
    }

    #[test]
    fn df_sane_validates_both_line_search_callback_branches() {
        for negative_branch in [false, true] {
            for malformed in [vec![], vec![1.0, 2.0]] {
                let calls = std::cell::Cell::new(0);
                let error = df_sane(
                    |x| {
                        calls.set(calls.get() + 1);
                        if calls.get() == 1 {
                            vec![1.0]
                        } else if negative_branch && x[0] < 0.0 {
                            vec![4.0]
                        } else {
                            malformed.clone()
                        }
                    },
                    &[0.0],
                    1e-8,
                    10,
                )
                .expect_err("a changed residual shape must not become a root");
                assert!(matches!(error, crate::OptError::InvalidArgument { .. }));
                assert_eq!(calls.get(), if negative_branch { 3 } else { 2 });
            }
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let calls = std::cell::Cell::new(0);
                let error = df_sane(
                    |x| {
                        calls.set(calls.get() + 1);
                        if calls.get() == 1 {
                            vec![1.0]
                        } else if negative_branch && x[0] < 0.0 {
                            vec![4.0]
                        } else {
                            vec![bad]
                        }
                    },
                    &[0.0],
                    1e-8,
                    10,
                )
                .expect_err("a nonfinite trial must return an error before backtracking");
                assert!(matches!(error, crate::OptError::NonFiniteInput { .. }));
                assert_eq!(calls.get(), if negative_branch { 3 } else { 2 });
            }
        }
    }

    #[test]
    fn df_sane_never_passes_an_overflowing_trial_point_to_the_callback() {
        let calls = std::cell::Cell::new(0);
        let error = df_sane(
            |x| {
                calls.set(calls.get() + 1);
                assert!(x.iter().all(|value| value.is_finite()));
                vec![-f64::MAX]
            },
            &[f64::MAX],
            1e-8,
            10,
        )
        .expect_err("an unrepresentable trial point is a structured error");
        assert!(matches!(error, crate::OptError::NonFiniteInput { .. }));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn df_sane_exhausted_line_search_preserves_the_last_accepted_iterate() {
        let calls = std::cell::Cell::new(0);
        let result = df_sane(
            |_| {
                calls.set(calls.get() + 1);
                vec![if calls.get() == 1 { 1.0 } else { 4.0 }]
            },
            &[0.0],
            1e-8,
            1,
        )
        .expect("bounded line-search failure returns the last accepted state");
        assert!(!result.converged);
        assert_eq!(result.x, vec![0.0]);
        assert_eq!(result.fun, vec![1.0]);
        assert_eq!(result.iterations, 0);
        assert_eq!(
            result.function_calls,
            super::df_sane_line_search_budget(1, 1)
        );
        assert_eq!(calls.get(), result.function_calls);
        assert!(result.message.contains("line-search evaluation budget"));
    }

    #[test]
    fn df_sane_spectral_quotient_survives_overflowing_intermediate_ratios() {
        for sign in [-1.0, 1.0] {
            let sigma = super::df_sane_spectral_parameter(
                &[0.0, 0.0],
                &[1e-310, 0.0],
                &[0.0, 0.0],
                &[sign * 1e-310, 1.0],
            );
            // ss and sy both underflow, while the separately normalized
            // factors are 1e-310 and +/-1e310. The true quotient is +/-1.
            assert!((sigma - sign).abs() < 1e-12, "sigma={sigma}");
        }
    }

    #[test]
    fn df_sane_line_search_budget_saturates_on_large_dimensions() {
        assert_eq!(super::df_sane_line_search_budget(10, 3), 1100);
        assert_eq!(super::df_sane_line_search_budget(usize::MAX, 1), usize::MAX);
        assert_eq!(super::df_sane_line_search_budget(1, usize::MAX), usize::MAX);
    }

    #[test]
    fn newton_krylov_finds_roots() {
        // F(x) = [x0+x1-3, x0^2+x1^2-5]; scipy newton_krylov from [2,0.5] -> (2,1).
        let f1 = |x: &[f64]| vec![x[0] + x[1] - 3.0, x[0] * x[0] + x[1] * x[1] - 5.0];
        let r = newton_krylov(f1, &[2.0, 0.5], 1e-10, 100).unwrap();
        assert!(r.converged, "{}", r.message);
        assert!(
            (r.x[0] - 2.0).abs() < 1e-7 && (r.x[1] - 1.0).abs() < 1e-7,
            "x = {:?}",
            r.x
        );

        // Classic 3-equation system; scipy root (0.5, 0, -0.52359878).
        let f2 = |x: &[f64]| {
            vec![
                3.0 * x[0] - (x[1] * x[2]).cos() - 0.5,
                x[0] * x[0] - 81.0 * (x[1] + 0.1).powi(2) + x[2].sin() + 1.06,
                (-x[0] * x[1]).exp() + 20.0 * x[2] + (10.0 * std::f64::consts::PI - 3.0) / 3.0,
            ]
        };
        let r2 = newton_krylov(f2, &[0.1, 0.1, -0.1], 1e-10, 200).unwrap();
        assert!(r2.converged, "{}", r2.message);
        assert!(
            (r2.x[0] - 0.5).abs() < 1e-6
                && r2.x[1].abs() < 1e-6
                && (r2.x[2] + std::f64::consts::FRAC_PI_6).abs() < 1e-6,
            "x2 = {:?}",
            r2.x
        );
    }

    #[test]
    fn nk_gmres_restarts_nonsymmetric_system() {
        let apply = |x: &[f64]| -> Vec<f64> {
            (0..x.len())
                .map(|i| 4.0 * x[i] - x[(i + 1) % x.len()] + 0.25 * x[(i + x.len() - 1) % x.len()])
                .collect()
        };
        let expected: Vec<f64> = (0..37).map(|i| [0.5, -1.0, 2.0, 0.75][i % 4]).collect();
        let rhs = apply(&expected);
        let calls = std::cell::Cell::new(0usize);
        let mut matvec = |x: &[f64]| {
            calls.set(calls.get() + 1);
            Ok(apply(x))
        };
        let result = super::nk_gmres(&mut matvec, &rhs, 1e-11, 3, 90).unwrap();
        let residual: Vec<f64> = apply(&result)
            .iter()
            .zip(&rhs)
            .map(|(a, b)| a - b)
            .collect();
        assert!(super::euclidean_norm(&residual) / super::euclidean_norm(&rhs) <= 1e-11);
        assert!(calls.get() > 4, "fixture must require at least one restart");
        assert!(
            calls.get() <= 120,
            "90 Arnoldi steps plus at most 30 residual checks"
        );
        for (actual, expected) in result.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn nk_gmres_honors_inner_iteration_budget() {
        let calls = std::cell::Cell::new(0usize);
        let mut matvec = |x: &[f64]| {
            calls.set(calls.get() + 1);
            Ok(vec![x[0], 10.0 * x[1], 100.0 * x[2]])
        };
        let rhs = [1.0, 1.0, 1.0];
        let result = super::nk_gmres(&mut matvec, &rhs, 1e-12, 2, 1).unwrap();
        assert_eq!(
            calls.get(),
            2,
            "one Arnoldi step and one true-residual check"
        );
        let residual = [
            result[0] - 1.0,
            10.0 * result[1] - 1.0,
            100.0 * result[2] - 1.0,
        ];
        assert!(
            super::euclidean_norm(&residual) > 0.1,
            "one step cannot solve this system"
        );
    }

    #[test]
    fn nk_gmres_is_invariant_to_rhs_scale() {
        for scale in [1e-200, 1.0, 1e200] {
            let mut matvec = |x: &[f64]| Ok(vec![x[0], 2.0 * x[1], 3.0 * x[2]]);
            let result = super::nk_gmres(&mut matvec, &[scale, scale, scale], 1e-12, 3, 9).unwrap();
            for (actual, expected) in result.iter().zip([1.0, 0.5, 1.0 / 3.0]) {
                assert!((actual / scale - expected).abs() < 1e-12, "scale={scale:e}");
            }
        }
    }

    #[test]
    fn newton_krylov_large_diagonal_system() {
        // The old full-dimensional Hessenberg allocation alone needed over
        // 3 GB here, even though this operator has only three eigenvalues.
        let n = 20_000;
        let residual = |x: &[f64]| {
            x.iter()
                .enumerate()
                .map(|(i, &value)| [1.0, 2.0, 3.0][i % 3] * (value - [0.5, 1.5, -2.0, 0.75][i % 4]))
                .collect::<Vec<_>>()
        };
        let result = newton_krylov(residual, &vec![0.0; n], 1e-8, 20).unwrap();
        assert!(result.converged);
        assert_eq!(result.fun, residual(&result.x));
        assert!(super::euclidean_norm(&result.fun) < 1e-8);
        assert!(
            result.function_calls < 250,
            "three-eigenvalue system should converge promptly"
        );
        for (i, &value) in result.x.iter().enumerate() {
            assert!((value - [0.5, 1.5, -2.0, 0.75][i % 4]).abs() < 1e-8);
        }
    }

    #[test]
    fn newton_krylov_configurable_restarts_and_root_interfaces() {
        let residual = |x: &[f64]| vec![x[0] - 1.0, 2.0 * (x[1] + 0.5), 3.0 * (x[2] - 2.0)];
        let result = super::newton_krylov_with_options(
            residual,
            &[0.0; 3],
            super::NewtonKrylovOptions {
                inner_restart: 1,
                inner_maxiter: 30,
                ..super::NewtonKrylovOptions::default()
            },
        )
        .unwrap();
        assert!(result.converged);
        assert_eq!(result.fun, residual(&result.x));
        assert!(super::euclidean_norm(&result.fun) < 1e-10);

        let options = MultivariateRootOptions {
            method: MultivariateRootMethod::NewtonKrylov,
            ..MultivariateRootOptions::default()
        };
        let single = root(residual, &[0.0; 3], options.clone()).unwrap();
        let batch = root_many(
            |x, shift: &[f64]| vec![x[0] - shift[0], 2.0 * (x[1] + 0.5), 3.0 * (x[2] - 2.0)],
            &[0.0; 3],
            &[vec![1.0], vec![-2.0]],
            options.clone(),
        );
        assert!(single.converged && super::euclidean_norm(&single.fun) < options.tol);
        for (result, expected) in batch.into_iter().zip([1.0, -2.0]) {
            let result = result.unwrap();
            assert!(result.converged && super::euclidean_norm(&result.fun) < options.tol);
            assert!((result.x[0] - expected).abs() < 1e-9);
        }

        let exhausted = root(
            |_| vec![1.0],
            &[0.0],
            MultivariateRootOptions {
                max_iter: 1,
                ..options
            },
        )
        .unwrap();
        assert!(!exhausted.converged);
        assert_eq!(exhausted.fun, vec![1.0]);
        let error = super::newton_krylov_with_options(
            |_| vec![1.0],
            &[0.0],
            super::NewtonKrylovOptions {
                max_iter: 1,
                inner_maxiter: 1,
                ..super::NewtonKrylovOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(error, crate::OptError::NoConvergence { .. }));
    }

    #[test]
    fn newton_krylov_rejects_invalid_inner_limits() {
        for (inner_restart, inner_maxiter) in [(0, 10), (10, 0)] {
            let error = super::newton_krylov_with_options(
                |_| panic!("invalid options must fail before evaluating the model"),
                &[0.0],
                super::NewtonKrylovOptions {
                    inner_restart,
                    inner_maxiter,
                    ..super::NewtonKrylovOptions::default()
                },
            )
            .unwrap_err();
            assert!(matches!(error, crate::OptError::InvalidArgument { .. }));
        }
    }

    #[test]
    fn newton_krylov_rejects_shape_changes_in_products_and_trials() {
        // Zero catches a differencing sample; 0.25 permits all samples near
        // x0 but rejects the full trial. Check both shorter and longer output.
        for limit in [0.0, 0.25] {
            for invalid in [vec![], vec![0.0, 0.0]] {
                let residual = |x: &[f64]| {
                    if x[0] > limit {
                        invalid.clone()
                    } else {
                        vec![x[0] - 1.0]
                    }
                };
                let error = newton_krylov(residual, &[0.0], 1e-10, 10).unwrap_err();
                assert!(matches!(error, crate::OptError::InvalidArgument { .. }));
                let error = root(
                    residual,
                    &[0.0],
                    MultivariateRootOptions {
                        method: MultivariateRootMethod::NewtonKrylov,
                        ..MultivariateRootOptions::default()
                    },
                )
                .unwrap_err();
                assert!(matches!(error, crate::OptError::InvalidArgument { .. }));
            }
        }
    }

    #[test]
    fn newton_krylov_rejects_nonfinite_products_and_trials() {
        for limit in [0.0, 0.25] {
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let residual = |x: &[f64]| {
                    assert!(x.iter().all(|value| value.is_finite()));
                    vec![if x[0] > limit { invalid } else { x[0] - 1.0 }]
                };
                let error = newton_krylov(residual, &[0.0], 1e-10, 10).unwrap_err();
                assert!(matches!(error, crate::OptError::NonFiniteInput { .. }));
            }
        }
    }

    #[test]
    fn newton_krylov_small_residual_does_not_underflow() {
        let result = newton_krylov(|x| vec![1e-200 * (x[0] - 1.0)], &[0.0], 1e-210, 20).unwrap();
        assert!(result.converged);
        assert!((result.x[0] - 1.0).abs() < 1e-10);
        assert!(result.fun[0].abs() < 1e-210);
    }

    #[test]
    fn newton_unified_matches_scipy() {
        // f(x) = x^3 - 2x - 5, root ~2.0945514815423265.
        let f = |x: f64| x * x * x - 2.0 * x - 5.0;
        let fp = |x: f64| 3.0 * x * x - 2.0;
        let fp2 = |x: f64| 6.0 * x;
        let root = 2.0945514815423265_f64;

        // Newton-Raphson: scipy 4 iters, 8 funcalls.
        let r = newton(f, 2.0, Some(&fp), None, None, 1.48e-8, 0.0, 50).unwrap();
        assert!(r.converged && r.method == RootMethod::Newton);
        assert!((r.root - root).abs() < 1e-12);
        assert_eq!((r.iterations, r.function_calls), (4, 8));

        // Halley: scipy 3 iters, 9 funcalls.
        let r = newton(f, 2.0, Some(&fp), Some(&fp2), None, 1.48e-8, 0.0, 50).unwrap();
        assert!(r.converged && r.method == RootMethod::Halley);
        assert!((r.root - root).abs() < 1e-12);
        assert_eq!((r.iterations, r.function_calls), (3, 9));

        // Secant: scipy 5 iters, 6 funcalls.
        let r = newton(f, 2.0, None, None, None, 1.48e-8, 0.0, 50).unwrap();
        assert!(r.converged && r.method == RootMethod::Secant);
        assert!((r.root - root).abs() < 1e-12);
        assert_eq!((r.iterations, r.function_calls), (5, 6));

        // Secant on cos(x) - x: scipy root 0.7390851332151601, 5 iters, 6 funcalls.
        let g = |x: f64| x.cos() - x;
        let r = newton(g, 0.5, None, None, None, 1.48e-8, 0.0, 50).unwrap();
        assert!((r.root - 0.7390851332151601).abs() < 1e-12);
        assert_eq!((r.iterations, r.function_calls), (5, 6));
    }

    #[test]
    fn newton_rejects_invalid_tolerances() {
        let f = |x: f64| x * x - 2.0;
        let fp = |x: f64| 2.0 * x;

        let cases = [
            (f64::NAN, 0.0),
            (f64::INFINITY, 0.0),
            (1.0e-8, -1.0e-3),
            (1.0e-8, f64::NAN),
            (1.0e-8, f64::INFINITY),
        ];

        for (tol, rtol) in cases {
            let err = newton(f, 1.0, Some(&fp), None, None, tol, rtol, 20)
                .expect_err("invalid scalar Newton tolerance should fail");
            assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
        }
    }

    #[test]
    fn newton_ignores_second_derivative_without_first_derivative_like_scipy() {
        use std::cell::Cell;

        // scipy.optimize.newton(lambda x: x**2 - 2, 1.0, fprime2=lambda x: 2.0)
        // ignores fprime2 and follows its secant path to sqrt(2).
        let f = |x: f64| x * x - 2.0;
        let fprime2_calls = Cell::new(0usize);
        let fp2 = |_x: f64| {
            fprime2_calls.set(fprime2_calls.get() + 1);
            2.0
        };

        let result = newton(f, 1.0, None, Some(&fp2), None, 1.0e-8, 0.0, 20)
            .expect("fprime2 without fprime must use the secant path");
        assert!(result.converged);
        assert_eq!(result.method, RootMethod::Secant);
        assert!((result.root - std::f64::consts::SQRT_2).abs() < 1.0e-12);
        assert_eq!(fprime2_calls.get(), 0, "secant must not call fprime2");
    }

    #[test]
    fn newton_rejects_nonfinite_secant_seed() {
        let f = |x: f64| x * x - 2.0;

        for x1 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = newton(f, 1.0, None, None, Some(x1), 1.0e-8, 0.0, 20)
                .expect_err("non-finite secant seed should fail");
            assert!(matches!(err, crate::OptError::NonFiniteInput { .. }));
        }
    }

    #[test]
    fn brentq_finds_root() {
        let options = RootOptions {
            method: Some(RootMethod::Brentq),
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 100,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = brentq(cubic, (0.0, 2.0), options).expect("brentq executes");
        assert!(result.converged, "{}", result.message);
        assert!((result.root - 2f64.cbrt()).abs() < 1.0e-10);
        push_test_log(
            "brentq-polynomial-root",
            "brentq",
            "cubic",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(cubic(result.root)),
            302,
        );
    }

    #[test]
    fn bracketing_root_finders_match_scipy() {
        // All bracketing methods must converge to the root of cos(x)-x on [0,1]
        // — the Dottie number 0.7390851332151607, to which scipy.optimize's
        // brentq/ridder/toms748/bisect all converge.
        let f = |x: f64| x.cos() - x;
        let true_root = 0.739_085_133_215_160_6_f64;
        let opts = || RootOptions {
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 100,
            ..RootOptions::default()
        };
        let runs = [
            ("brentq", brentq(f, (0.0, 1.0), opts())),
            ("ridder", ridder(f, (0.0, 1.0), opts())),
            ("toms748", toms748(f, (0.0, 1.0), opts())),
            ("bisect", bisect(f, (0.0, 1.0), opts())),
        ];
        for (name, r) in runs {
            let res = r.unwrap_or_else(|e| panic!("{name} errored: {e:?}"));
            assert!(res.converged, "{name} did not converge: {}", res.message);
            assert!(
                (res.root - true_root).abs() < 1e-10,
                "{name}: {} != {true_root}",
                res.root
            );
        }
    }

    // The sibling test above pins all four methods to one smooth root and
    // asserts only the ROOT value. Every assertion in it also passes for an
    // implementation that aliases all four names to plain bisection, because on
    // cos(x)-x every bracketing method lands on the same number. This test adds
    // the two things that actually separate the methods.
    //
    // (1) A SECOND scipy-verified root on a different function: x^3 - 2x - 5 on
    //     [2,3] (the classic Wallis cubic). True root 2.094_551_481_542_326_5,
    //     independently confirmed with mpmath at 40 decimal places;
    //     scipy.optimize brentq/ridder/toms748/bisect all converge there at
    //     xtol=1e-12.
    //
    // (2) ITERATION COUNTS, which is the part a bisect-alias cannot fake.
    //     Bisection's rate is fixed by arithmetic: halving a unit-width bracket
    //     down to xtol=1e-12 takes about log2(1e12) ~= 40 steps, and scipy's
    //     bisect reports exactly 40 iterations on both functions here. The
    //     interpolating methods need far fewer (scipy: brentq 7, ridder 6,
    //     toms748 5 on the cubic). The assertion is deliberately loose -- it
    //     asserts only the separation from bisection, not scipy's exact counts,
    //     so it tracks the halving rate rather than a tuned constant.
    //
    // Writing this test immediately found that fsci's toms748 ties bisection
    // exactly; see the measured table below the loop.
    #[test]
    fn bracketing_root_finders_are_method_distinct_on_scipy_verified_cubic() {
        // x^3 - 2x - 5, sign change on [2,3].
        let f = |x: f64| x * x * x - 2.0 * x - 5.0;
        let true_root = 2.094_551_481_542_326_5_f64;
        let opts = || RootOptions {
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 100,
            ..RootOptions::default()
        };

        let bisect_res = bisect(f, (2.0, 3.0), opts()).expect("bisect on the cubic");
        assert!(
            bisect_res.converged,
            "bisect did not converge: {}",
            bisect_res.message
        );
        assert!(
            (bisect_res.root - true_root).abs() < 1e-10,
            "bisect root {} != {true_root}",
            bisect_res.root
        );
        // Bisection cannot beat its own halving rate. If this comes in low, the
        // "bisect" entry point is not actually bisecting.
        assert!(
            bisect_res.iterations >= 30,
            "bisect converged in {} iterations, which is faster than halving a \
             unit bracket to xtol=1e-12 allows; is bisect aliased to another method?",
            bisect_res.iterations
        );

        for (name, res, must_beat_bisection) in [
            ("brentq", brentq(f, (2.0, 3.0), opts()), true),
            ("ridder", ridder(f, (2.0, 3.0), opts()), true),
            ("toms748", toms748(f, (2.0, 3.0), opts()), true),
        ] {
            let res = res.unwrap_or_else(|e| panic!("{name} errored on the cubic: {e:?}"));
            assert!(
                res.converged,
                "{name} did not converge on the cubic: {}",
                res.message
            );
            assert!(
                (res.root - true_root).abs() < 1e-10,
                "{name} root {} != {true_root}",
                res.root
            );
            if must_beat_bisection {
                // The method must actually interpolate: materially fewer steps
                // than bisection needs for the same bracket and tolerance. This
                // is what an implementation aliased to bisection fails.
                assert!(
                    res.iterations < bisect_res.iterations,
                    "{name} used {} iterations vs bisect's {}; an interpolating \
                     bracketing method must beat bisection here",
                    res.iterations,
                    bisect_res.iterations
                );
            }
        }

        // MEASURED on this bracket and tolerance (scipy 1.17.1 counts from the
        // same problem, for reference):
        //
        //                 2026-08-08 BEFORE      2026-08-08 AFTER       scipy
        //     brentq      23 iters / 24 calls    unchanged               7 /  8
        //     ridder       9 iters / 20 calls    unchanged               6 / 14
        //     toms748     40 iters / 41 calls     4 iters /  9 calls     4 /  9
        //     bisect      40 iters / 41 calls    unchanged              40 / 42
        //
        // The toms748 row used to TIE bisection exactly, because that entry
        // point was Illinois-modified Regula Falsi whose mid-50% acceptance
        // guard rejected the false-position point on every step of this cubic.
        // frankenscipy-7elm7 replaced it with the real Alefeld-Potra-Shi
        // Algorithm 748, and the `must_beat_bisection` flag above is now true
        // for it — that flip is the named closing probe of that bead, so do not
        // turn it back off. fsci now visits the same points as scipy's
        // TOMS748Solver (verified bracket-by-bracket against a live trace of
        // scipy.optimize._zeros_py) and spends the same 9 function calls.
        //
        // The historical brentq interpolation rejection is covered separately
        // by brent_methods_keep_interpolation_with_a_short_iteration_budget,
        // which requires the SciPy count of 7 iterations and 8 calls.
    }

    #[test]
    fn brentq_accepts_root_at_bracket_endpoint() {
        let options = RootOptions {
            method: Some(RootMethod::Brentq),
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 100,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result =
            brentq(|x| x - 1.0, (1.0, 2.0), options).expect("brentq should accept endpoint root");
        assert!(result.converged);
        assert!((result.root - 1.0).abs() <= f64::EPSILON);
        push_test_log(
            "brentq-endpoint-root",
            "brentq",
            "linear",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(result.root - 1.0),
            303,
        );
    }

    #[test]
    fn brentq_rejects_missing_sign_change() {
        let options = RootOptions {
            method: Some(RootMethod::Brentq),
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let err = brentq(cubic, (2.0, 3.0), options).expect_err("must fail without sign change");
        assert!(matches!(err, crate::OptError::SignChangeRequired { .. }));
        push_test_log(
            "brentq-sign-change-error",
            "brentq",
            "cubic",
            RuntimeMode::Strict,
            false,
            0,
            None,
            304,
        );
    }

    #[test]
    fn brenth_matches_brentq_on_same_problem() {
        let options = RootOptions {
            method: Some(RootMethod::Brenth),
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 150,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let brentq_result = brentq(cubic, (0.0, 2.0), options).expect("brentq executes");
        let brenth_result = brenth(cubic, (0.0, 2.0), options).expect("brenth executes");
        assert!((brenth_result.root - brentq_result.root).abs() < 1.0e-10);
        push_test_log(
            "brenth-matches-brentq",
            "brenth",
            "cubic",
            RuntimeMode::Strict,
            brenth_result.converged,
            brenth_result.function_calls,
            Some(cubic(brenth_result.root)),
            305,
        );
    }

    #[test]
    fn brent_methods_keep_interpolation_with_a_short_iteration_budget() {
        // The signed-step guard used to reject interpolation whenever the
        // opposite endpoint lay to the left. Both methods then exhausted ten
        // iterations on this smooth cubic instead of finishing in seven.
        for method in [RootMethod::Brentq, RootMethod::Brenth] {
            for sign in [-1.0, 1.0] {
                let result = root_scalar(
                    |x| sign * (x * x * x - 2.0 * x - 5.0),
                    Some((2.0, 3.0)),
                    None,
                    None,
                    RootOptions {
                        method: Some(method),
                        xtol: 1e-12,
                        rtol: 1e-12,
                        maxiter: 10,
                        ..RootOptions::default()
                    },
                )
                .unwrap();
                assert!(result.converged, "{method:?}: {result:?}");
                assert!((result.root - 2.094_551_481_542_326_5).abs() < 1e-11);
                assert_eq!(result.iterations, 7, "{method:?}: {result:?}");
                assert_eq!(result.function_calls, 8, "{method:?}: {result:?}");
            }
        }
    }

    #[test]
    fn brenth_interpolates_a_hyperbola_instead_of_aliasing_brentq() {
        let trace = std::cell::RefCell::new(Vec::new());
        let result = brenth(
            |x| {
                trace.borrow_mut().push(x);
                (x - 1.0) / (x + 2.0)
            },
            (0.0, 2.0),
            RootOptions {
                xtol: 1e-12,
                rtol: 1e-12,
                maxiter: 4,
                ..RootOptions::default()
            },
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        assert!((result.root - 1.0).abs() < 2e-12, "{result:?}");
        let trace = trace.borrow();
        assert!((trace[2] - 4.0 / 3.0).abs() < 1e-15, "{trace:?}");
        assert!((trace[3] - 1.0).abs() < 1e-15, "{trace:?}");
    }

    #[test]
    fn root_scalar_uses_default_method_for_bracket() {
        let options = RootOptions {
            method: None,
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 120,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = root_scalar(cubic, Some((0.0, 2.0)), None, None, options)
            .expect("root_scalar executes");
        assert!(result.converged);
        assert_eq!(result.method, RootMethod::Brentq);
        push_test_log(
            "root-scalar-default-method",
            "root_scalar",
            "cubic",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(cubic(result.root)),
            306,
        );
    }

    #[test]
    fn sign_change_validation_is_enforced() {
        let options = RootOptions {
            method: Some(RootMethod::Bisect),
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let err = bisect(cubic, (2.0, 3.0), options).expect_err("must fail without sign change");
        assert!(matches!(err, crate::OptError::SignChangeRequired { .. }));
        push_test_log(
            "bisect-sign-change-error",
            "bisect",
            "cubic",
            RuntimeMode::Strict,
            false,
            0,
            None,
            307,
        );
    }

    #[test]
    fn bisect_respects_tolerance_convergence() {
        let options = RootOptions {
            method: Some(RootMethod::Bisect),
            xtol: 1.0e-6,
            rtol: 1.0e-6,
            maxiter: 80,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = bisect(monotone_linear, (0.0, 5.0), options).expect("bisect executes");
        assert!(result.converged);
        assert!((result.root - 3.0).abs() < 5.0e-6);
        push_test_log(
            "bisect-tolerance-convergence",
            "bisect",
            "linear",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(monotone_linear(result.root)),
            308,
        );
    }

    #[test]
    fn brentq_handles_discontinuous_function_with_defined_output() {
        let options = RootOptions {
            method: Some(RootMethod::Brentq),
            xtol: 1.0e-8,
            rtol: 1.0e-8,
            maxiter: 120,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = brentq(discontinuous_step, (0.0, 1.0), options).expect("brentq executes");
        assert!(result.root.is_finite());
        assert!((0.0..=1.0).contains(&result.root));
        push_test_log(
            "brentq-discontinuous-defined",
            "brentq",
            "step-discontinuity",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(discontinuous_step(result.root)),
            309,
        );
    }

    #[test]
    fn bracketing_methods_agree_on_root_within_tolerance() {
        let options = RootOptions {
            xtol: 1.0e-10,
            rtol: 1.0e-10,
            maxiter: 200,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let bis = bisect(
            cubic,
            (0.0, 2.0),
            RootOptions {
                method: Some(RootMethod::Bisect),
                ..options
            },
        )
        .expect("bisect executes");
        let brq = brentq(
            cubic,
            (0.0, 2.0),
            RootOptions {
                method: Some(RootMethod::Brentq),
                ..options
            },
        )
        .expect("brentq executes");
        let rid = ridder(
            cubic,
            (0.0, 2.0),
            RootOptions {
                method: Some(RootMethod::Ridder),
                ..options
            },
        )
        .expect("ridder executes");
        assert!((bis.root - brq.root).abs() < 1.0e-7);
        assert!((rid.root - brq.root).abs() < 1.0e-7);
        push_test_log(
            "root-method-agreement",
            "all",
            "cubic",
            RuntimeMode::Strict,
            true,
            bis.function_calls + brq.function_calls + rid.function_calls,
            Some(cubic(brq.root)),
            310,
        );
    }

    #[test]
    fn tight_bracket_converges_quickly() {
        let root = 2f64.cbrt();
        let options = RootOptions {
            method: Some(RootMethod::Brentq),
            xtol: 1.0e-14,
            rtol: 1.0e-14,
            maxiter: 100,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result =
            brentq(cubic, (root - 1.0e-4, root + 1.0e-4), options).expect("brentq executes");
        assert!(result.converged);
        assert!(result.iterations <= 10);
        push_test_log(
            "tight-bracket-fast",
            "brentq",
            "cubic",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(cubic(result.root)),
            311,
        );
    }

    #[test]
    fn wide_bracket_still_converges() {
        let options = RootOptions {
            method: Some(RootMethod::Brentq),
            xtol: 1.0e-10,
            rtol: 1.0e-10,
            maxiter: 250,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = brentq(cubic, (-1000.0, 1000.0), options).expect("brentq executes");
        assert!(result.converged);
        assert!((result.root - 2f64.cbrt()).abs() < 1.0e-7);
        push_test_log(
            "wide-bracket-converges",
            "brentq",
            "cubic",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(cubic(result.root)),
            312,
        );
    }

    #[test]
    fn ridder_finds_root_for_cubic() {
        let options = RootOptions {
            method: Some(RootMethod::Ridder),
            xtol: 1.0e-10,
            rtol: 1.0e-10,
            maxiter: 120,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = ridder(cubic, (0.0, 2.0), options).expect("ridder executes");
        assert!(result.converged);
        assert!((result.root - 2f64.cbrt()).abs() < 1.0e-7);
        push_test_log(
            "ridder-cubic-root",
            "ridder",
            "cubic",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(cubic(result.root)),
            313,
        );
    }

    #[test]
    fn root_scalar_with_x0_uses_secant() {
        let options = RootOptions {
            method: None,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result =
            root_scalar(cubic, None, Some(0.5), Some(2.0), options).expect("secant via x0");
        assert!(result.converged, "secant failed: {}", result.message);
        assert!(
            (cubic(result.root)).abs() < 1e-8,
            "residual too large: {}",
            cubic(result.root)
        );
        push_test_log(
            "root-scalar-missing-bracket",
            "root_scalar",
            "cubic",
            RuntimeMode::Strict,
            false,
            0,
            None,
            314,
        );
    }

    #[test]
    fn root_scalar_without_inputs_reports_selection_error() {
        let options = RootOptions {
            method: None,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let err =
            root_scalar(cubic, None, None, None, options).expect_err("must reject missing inputs");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
        push_test_log(
            "root-scalar-selection-error",
            "root_scalar",
            "cubic",
            RuntimeMode::Strict,
            false,
            0,
            None,
            315,
        );
    }

    #[test]
    fn hardened_mode_rejects_non_finite_function_values() {
        let options = RootOptions {
            method: Some(RootMethod::Bisect),
            mode: RuntimeMode::Hardened,
            ..RootOptions::default()
        };
        let err = bisect(
            |x| if x > 0.8 { f64::NAN } else { x - 0.2 },
            (0.1, 0.9),
            options,
        )
        .expect_err("hardened mode should reject non-finite values");
        assert!(matches!(err, crate::OptError::NonFiniteInput { .. }));
        push_test_log(
            "root-hardened-non-finite",
            "bisect",
            "nan-branch",
            RuntimeMode::Hardened,
            false,
            0,
            None,
            316,
        );
    }

    #[test]
    fn strict_mode_non_finite_function_values_map_to_invalid_argument() {
        let options = RootOptions {
            method: Some(RootMethod::Bisect),
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let err = bisect(
            |x| if x > 0.8 { f64::NAN } else { x - 0.2 },
            (0.1, 0.9),
            options,
        )
        .expect_err("strict mode should map non-finite values to invalid argument");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
        push_test_log(
            "root-strict-non-finite",
            "bisect",
            "nan-branch",
            RuntimeMode::Strict,
            false,
            0,
            None,
            317,
        );
    }

    #[test]
    fn bisect_reports_max_iterations_when_budget_is_too_low() {
        let options = RootOptions {
            method: Some(RootMethod::Bisect),
            xtol: 1.0e-18,
            rtol: 1.0e-18,
            maxiter: 1,
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let result = bisect(|x| x - 0.3, (0.0, 1.0), options).expect("bisect executes");
        assert!(!result.converged);
        assert_eq!(result.flag, "convergence error");
        assert_eq!(result.status, ConvergenceStatus::MaxIterations);
        push_test_log(
            "bisect-maxiter-budget",
            "bisect",
            "linear",
            RuntimeMode::Strict,
            result.converged,
            result.function_calls,
            Some(result.root - 0.3),
            318,
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 500,
            failure_persistence: None,
            .. ProptestConfig::default()
        })]

        #[test]
        fn property_brentq_returns_small_residual_for_valid_bracket(
            target in -50.0f64..50.0f64,
        ) {
            let f = |x: f64| x - target;
            let options = RootOptions {
                method: Some(RootMethod::Brentq),
                xtol: 1.0e-10,
                rtol: 1.0e-10,
                maxiter: 80,
                mode: RuntimeMode::Strict,
                ..RootOptions::default()
            };
            let bracket = (target - 1.0, target + 1.0);
            let result = brentq(f, bracket, options).expect("brentq executes");
            prop_assert!(result.converged);
            prop_assert!(f(result.root).abs() <= 2.0 * options.xtol);
            push_test_log(
                "property-brentq-small-residual",
                "brentq",
                "linear-shift",
                RuntimeMode::Strict,
                result.converged,
                result.function_calls,
                Some(f(result.root)),
                401,
            );
        }
    }

    // ── Multivariate root tests ────────────────────────────────────

    #[test]
    fn fsolve_2x2_circle_intersection() {
        // x^2 + y^2 = 1, x - y = 0 → (1/√2, 1/√2)
        let f = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1] - 1.0, x[0] - x[1]];
        let result = fsolve(f, &[0.5, 0.5]).expect("fsolve should converge");
        assert!(result.converged, "fsolve failed: {}", result.message);
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (result.x[0] - s2).abs() < 0.01,
            "x = {}, expected {}",
            result.x[0],
            s2
        );
        assert!(
            (result.x[1] - s2).abs() < 0.01,
            "y = {}, expected {}",
            result.x[1],
            s2
        );
    }

    #[test]
    fn fsolve_linear_system() {
        // 2x + y = 5, x - y = 1 → x=2, y=1
        let f = |x: &[f64]| vec![2.0 * x[0] + x[1] - 5.0, x[0] - x[1] - 1.0];
        let result = fsolve(f, &[0.0, 0.0]).expect("fsolve should converge");
        assert!(result.converged, "fsolve failed: {}", result.message);
        assert!(
            (result.x[0] - 2.0).abs() < 0.01,
            "x = {}, expected 2.0",
            result.x[0]
        );
        assert!(
            (result.x[1] - 1.0).abs() < 0.01,
            "y = {}, expected 1.0",
            result.x[1]
        );
    }

    #[test]
    fn fsolve_small_residual_units_do_not_certify_the_initial_guess() {
        // Negative witness: the old absolute-residual stop accepts this
        // starting point despite a ten-unit parameter error.
        assert!(1e-12_f64 * 10.0 < MultivariateRootOptions::default().tol);
        for scale in [2.0_f64.powi(-1000), 1e-12, 1.0, 2.0_f64.powi(900)] {
            let calls = std::cell::Cell::new(0);
            let result = fsolve(
                |x| {
                    calls.set(calls.get() + 1);
                    vec![scale * (x[0] - 10.0)]
                },
                &[0.0],
            )
            .expect("uniform residual units do not change the root");
            assert!(result.converged, "scale={scale:e}: {result:?}");
            assert_eq!(result.x, [10.0]);
            assert_eq!(result.fun, [0.0]);
            assert!(result.function_calls > 1);
            assert_eq!(result.function_calls, calls.get());
        }
    }

    #[test]
    fn fsolve_nonlinear_roots_preserve_residual_and_coordinate_units() {
        for unit in [1e-100, 1.0, 1e100] {
            for scale in [1e-200, 1.0, 1e200] {
                let result = root(
                    |x| vec![scale * ((x[0] / unit).powi(2) - 2.0)],
                    &[unit],
                    MultivariateRootOptions::default(),
                )
                .expect("finite scaled nonlinear system");
                assert!(
                    result.converged,
                    "unit={unit:e}, scale={scale:e}: {result:?}"
                );
                assert!((result.x[0] / unit - 2.0_f64.sqrt()).abs() < 2e-10);
                assert!(result.fun[0].abs() / scale < 1e-9);
                assert!(result.iterations > 0 && result.function_calls > 1);
            }
        }
    }

    #[test]
    fn fsolve_no_root_remains_a_failure_under_residual_rescaling() {
        for scale in [1e-200, 1e-12, 1.0, 1e200] {
            for constant in [false, true] {
                let result = fsolve(
                    |x| vec![scale * if constant { 1.0 } else { 1.0 + x[0] * x[0] }],
                    &[1.0],
                )
                .expect("stationarity without a root is a non-converged result");
                assert!(
                    !result.converged,
                    "scale={scale:e}, constant={constant}: {result:?}"
                );
                assert!(result.x[0].is_finite());
                assert!(result.fun[0] / scale >= 1.0);
                if !constant {
                    assert!(result.x[0].abs() < 1e-6, "{result:?}");
                }
            }
        }
    }

    #[test]
    fn fsolve_failed_line_search_retains_the_accepted_point() {
        let calls = std::cell::Cell::new(0);
        let result = fsolve(
            |x| {
                calls.set(calls.get() + 1);
                vec![if x[0] == 0.0 { 1.0 } else { 2.0 }]
            },
            &[0.0],
        )
        .expect("a discontinuous model has no residual-decreasing step");
        assert!(!result.converged);
        assert_eq!(result.x, [0.0]);
        assert_eq!(result.fun, [1.0]);
        assert_eq!(result.function_calls, calls.get());
        assert!(result.message.contains("not making good progress"));
    }

    #[test]
    fn fsolve_singular_roots_preserve_residual_units() {
        for scale in [1e-150, 1.0, 1e150] {
            let result = fsolve(
                |x| {
                    vec![
                        scale * (x[0] + x[1] + x[2] - 3.0),
                        scale * (x[0] * x[0] + x[1] * x[1] - x[2] - 1.0),
                        scale * (x[0] * x[1] * x[2] - 1.0),
                    ]
                },
                &[1.5, 1.5, 0.5],
            )
            .expect("singular-start system with a root");
            assert!(result.converged, "scale={scale:e}: {result:?}");
            assert!(result.x.iter().all(|value| (value - 1.0).abs() < 1e-6));
            assert!(result.fun.iter().all(|value| value.abs() / scale < 1e-12));
        }
    }

    #[test]
    fn fsolve_3x3_system() {
        // x + y + z = 6, x - y + 2z = 5, 2x + y - z = 1 → x=1, y=2, z=3
        let f = |x: &[f64]| {
            vec![
                x[0] + x[1] + x[2] - 6.0,
                x[0] - x[1] + 2.0 * x[2] - 5.0,
                2.0 * x[0] + x[1] - x[2] - 1.0,
            ]
        };
        let result = fsolve(f, &[0.0, 0.0, 0.0]).expect("fsolve should converge");
        assert!(result.converged, "fsolve failed: {}", result.message);
        assert!((result.x[0] - 1.0).abs() < 0.1, "x = {}", result.x[0]);
        assert!((result.x[1] - 2.0).abs() < 0.1, "y = {}", result.x[1]);
        assert!((result.x[2] - 3.0).abs() < 0.1, "z = {}", result.x[2]);
    }

    #[test]
    fn fsolve_respects_residual_units_and_the_final_trial() {
        for scale in [2.0_f64.powi(-650), 1.0, 2.0_f64.powi(650)] {
            let result = root(
                |x| vec![scale * (x[0] + x[1] - 3.0), scale * (x[0] - x[1] - 1.0)],
                &[0.0, 0.0],
                MultivariateRootOptions {
                    tol: scale * 1e-10,
                    max_iter: 1,
                    ..MultivariateRootOptions::default()
                },
            )
            .expect("full-rank two-equation system");
            assert!(result.converged, "{result:?}");
            assert_eq!(result.x, [2.0, 1.0]);
            assert_eq!(result.fun, [0.0, 0.0]);
            assert_eq!((result.iterations, result.function_calls), (1, 4));
        }
    }

    #[test]
    fn fsolve_equilibrates_independently_scaled_rows() {
        let tiny = 2.0_f64.powi(-650);
        let huge = 2.0_f64.powi(650);
        let result = fsolve(
            |x| vec![tiny * (x[0] + x[1] - 3.0), huge * (x[0] - x[1] - 1.0)],
            &[0.0, 0.0],
        )
        .expect("independently scaled equations");
        assert!(result.converged, "{result:?}");
        assert_eq!(result.x, [2.0, 1.0]);
        assert_eq!(result.fun, [0.0, 0.0]);
    }

    #[test]
    fn fsolve_never_accepts_an_infinite_coordinate_as_a_root() {
        // The full Newton trial for a/x doubles x and overflows. Evaluating
        // the callback at infinity would return zero and manufacture a root.
        let result = root(
            |x| {
                assert!(x[0].is_finite());
                vec![1e308 / x[0]]
            },
            &[0.75 * f64::MAX],
            MultivariateRootOptions {
                tol: 1e-12,
                max_iter: 8,
                ..MultivariateRootOptions::default()
            },
        )
        .expect("line search retains a finite iterate");
        assert!(!result.converged, "{result:?}");
        assert!(result.x[0].is_finite() && result.fun[0] > 0.5);
    }

    #[test]
    fn fsolve_retains_a_resolvable_near_singular_jacobian() {
        let m = 2.0_f64.powi(50);
        let result = root(
            |x| vec![m * x[0] + m * x[1], m * x[0] + (m + 0.25) * x[1] + 0.25],
            &[0.0, 0.0],
            MultivariateRootOptions {
                max_iter: 1,
                ..MultivariateRootOptions::default()
            },
        )
        .expect("small nonzero pivot resolves the root");
        assert!(result.converged, "{result:?}");
        assert_eq!(result.x, [1.0, -1.0]);
        assert_eq!(result.fun, [0.0, 0.0]);
    }

    #[test]
    fn fsolve_broyden_cuts_function_calls() {
        // A larger nonlinear system: F_i(x) = x_i^2 - (i+1), root x_i = sqrt(i+1).
        // Broyden reuses the Jacobian via rank-1 updates instead of rebuilding the
        // full finite-difference Jacobian (n residual evals) every iteration, so the
        // total residual evaluations stay well under `iterations * n` (which a
        // full-FD-every-iteration solver would exceed).
        let n = 12usize;
        let f = |x: &[f64]| {
            (0..x.len())
                .map(|i| x[i] * x[i] - (i as f64 + 1.0))
                .collect()
        };
        let result = fsolve(f, &vec![0.5; n]).expect("fsolve should converge");
        assert!(result.converged, "fsolve failed: {}", result.message);
        for i in 0..n {
            let want = ((i + 1) as f64).sqrt();
            assert!(
                (result.x[i] - want).abs() < 1e-4,
                "x[{i}]={}, want {want}",
                result.x[i]
            );
        }
        // Full-FD-every-iteration would need >= iterations*n Jacobian evals alone;
        // Broyden's bound is one FD Jacobian plus O(1) evals per iteration.
        assert!(
            result.function_calls <= 2 * n + 4 * result.iterations.max(1),
            "function_calls={} too high for {} iterations (n={n})",
            result.function_calls,
            result.iterations
        );
    }

    #[test]
    fn fsolve_near_solution_fast() {
        let f = |x: &[f64]| vec![x[0] * x[0] - 4.0, x[1] * x[1] - 9.0];
        let result = fsolve(f, &[1.9, 2.9]).expect("fsolve should converge");
        assert!(result.converged);
        assert!(
            result.iterations < 20,
            "too many iterations: {}",
            result.iterations
        );
    }

    #[test]
    fn fsolve_residual_is_small() {
        let f = |x: &[f64]| vec![x[0].sin() + x[1] - 1.0, x[0] + x[1].cos() - 1.0];
        let result = fsolve(f, &[0.5, 0.5]).expect("fsolve should converge");
        if result.converged {
            let residual = f(&result.x);
            let max_residual = residual
                .iter()
                .map(|r| r.abs())
                .fold(0.0_f64, |a: f64, b: f64| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.max(b)
                    }
                });
            assert!(max_residual < 1e-6, "residual too large: {max_residual}");
        }
    }

    #[test]
    fn fsolve_rejects_nonfinite_x0() {
        let f = |x: &[f64]| vec![x[0]];
        let err = fsolve(f, &[f64::NAN]).expect_err("non-finite x0 must fail closed");
        assert!(matches!(err, crate::OptError::NonFiniteInput { .. }));
    }

    #[test]
    fn multivariate_roots_reject_wrong_residual_length() {
        let wrong_len = |_x: &[f64]| vec![1.0];

        let err = fsolve(wrong_len, &[0.0, 0.0]).expect_err("fsolve shape mismatch");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));

        let err = broyden1(wrong_len, &[0.0, 0.0], 1e-10, 10).expect_err("broyden1 shape mismatch");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));

        let err = broyden2(wrong_len, &[0.0, 0.0], 1e-10, 10).expect_err("broyden2 shape mismatch");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));

        let err = anderson(wrong_len, &[0.0, 0.0], 1e-10, 10, 2, 1.0)
            .expect_err("anderson shape mismatch");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));

        let err = lm_root(wrong_len, &[0.0, 0.0], 1e-10, 10).expect_err("lm shape mismatch");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }

    // ── root dispatcher tests ──────────────────────────────────────

    #[test]
    fn root_hybr_matches_fsolve() {
        let f = |x: &[f64]| vec![2.0 * x[0] + x[1] - 5.0, x[0] - x[1] - 1.0];
        let direct = fsolve(f, &[0.0, 0.0]).expect("fsolve");
        let dispatched = root(f, &[0.0, 0.0], MultivariateRootOptions::default()).expect("root");
        assert!(dispatched.converged);
        assert!((direct.x[0] - dispatched.x[0]).abs() < 1e-10);
        assert!((direct.x[1] - dispatched.x[1]).abs() < 1e-10);
    }

    #[test]
    fn root_hybr_handles_singular_start_jacobian() {
        // x0+x1+x2=3, x0²+x1²-x2=1, x0·x1·x2=1; root at [1,1,1]. At the start
        // [1.5,1.5,0.5] the Jacobian has two identical columns (exactly singular).
        // Plain Newton gave up here ("singular Jacobian"); the LM-damped fallback
        // escapes, matching scipy's hybr.
        let f = |x: &[f64]| {
            vec![
                x[0] + x[1] + x[2] - 3.0,
                x[0] * x[0] + x[1] * x[1] - x[2] - 1.0,
                x[0] * x[1] * x[2] - 1.0,
            ]
        };
        let r = root(f, &[1.5, 1.5, 0.5], MultivariateRootOptions::default()).expect("root");
        assert!(
            r.converged,
            "hybr should converge from a singular start: {}",
            r.message
        );
        for (i, &v) in r.x.iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-6, "x[{i}]={v}, expected 1");
        }
    }

    #[test]
    fn brentq_many_byte_identical_to_per_param() {
        // 1-D root sweep: solve x^3 - p = 0 (cube root of p) over a shared bracket for many p.
        // The batched solve must equal looping brentq per parameter, bit-for-bit.
        let f = |x: f64, p: &[f64]| x * x * x - p[0];
        let bracket = (0.0, 10.0);
        let opts = RootOptions::default();
        let mut s = 9u64;
        let mut rng = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            1.0 + 900.0 * ((s >> 11) as f64 / (1u64 << 53) as f64)
        };
        let nrows = 16usize; // crosses the serial->parallel gate
        let params: Vec<Vec<f64>> = (0..nrows).map(|_| vec![rng()]).collect();

        let batched = brentq_many(f, bracket, &params, opts);
        assert_eq!(batched.len(), nrows);
        for (i, p) in params.iter().enumerate() {
            let single = brentq(|x| f(x, p), bracket, opts).expect("single");
            let many = batched[i].as_ref().expect("batched member");
            assert_eq!(
                many.root.to_bits(),
                single.root.to_bits(),
                "root mismatch param {i}"
            );
            assert_eq!(
                many.converged, single.converged,
                "converged mismatch param {i}"
            );
        }
        assert!(
            batched
                .iter()
                .filter(|r| r.as_ref().map(|x| x.converged).unwrap_or(false))
                .count()
                == nrows
        );
        assert!(brentq_many(f, bracket, &[], opts).is_empty());
    }

    #[test]
    fn newton_many_byte_identical_to_per_param() {
        // Newton sweep: solve x^3 - p = 0 with fprime = 3x^2 over many p. The batched
        // solve must equal looping newton per parameter, bit-for-bit. nrows crosses the
        // work-capped serial->parallel gate (>= 2*2048) so the parallel path is exercised.
        let f = |x: f64, p: &[f64]| x * x * x - p[0];
        let fp = |x: f64, _p: &[f64]| 3.0 * x * x;
        let mut s = 11u64;
        let mut rng = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            1.0 + 900.0 * ((s >> 11) as f64 / (1u64 << 53) as f64)
        };
        let nrows = 5000usize;
        let params: Vec<Vec<f64>> = (0..nrows).map(|_| vec![rng()]).collect();

        let batched = newton_many(f, fp, 1.5, &params, 1e-12, 0.0, 50);
        assert_eq!(batched.len(), nrows);
        for (i, p) in params.iter().enumerate() {
            let single = newton(
                |x| f(x, p),
                1.5,
                Some(&|x| fp(x, p)),
                None,
                None,
                1e-12,
                0.0,
                50,
            )
            .expect("single");
            let many = batched[i].as_ref().expect("batched member");
            assert_eq!(
                many.root.to_bits(),
                single.root.to_bits(),
                "root mismatch {i}"
            );
            // root should be the real cube root of p.
            assert!(
                (many.root - p[0].cbrt()).abs() < 1e-9,
                "root {} vs {}",
                many.root,
                p[0].cbrt()
            );
        }
        assert!(newton_many(f, fp, 1.5, &[], 1e-12, 0.0, 50).is_empty());
    }

    #[test]
    fn secant_many_byte_identical_to_per_param() {
        // Derivative-free secant sweep: x^3 - p = 0 over many p, nrows crossing the gate.
        let f = |x: f64, p: &[f64]| x * x * x - p[0];
        let opts = RootOptions::default();
        let mut s = 13u64;
        let mut rng = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            1.0 + 900.0 * ((s >> 11) as f64 / (1u64 << 53) as f64)
        };
        let nrows = 5000usize;
        let params: Vec<Vec<f64>> = (0..nrows).map(|_| vec![rng()]).collect();
        let batched = secant_many(f, 1.5, None, &params, opts);
        assert_eq!(batched.len(), nrows);
        for (i, p) in params.iter().enumerate() {
            let single = secant(|x| f(x, p), 1.5, None, opts).expect("single");
            let many = batched[i].as_ref().expect("batched member");
            assert_eq!(
                many.root.to_bits(),
                single.root.to_bits(),
                "root mismatch {i}"
            );
        }
        assert!(secant_many(f, 1.5, None, &[], opts).is_empty());
    }

    #[test]
    fn root_many_byte_identical_to_per_param() {
        // Parameter sweep over a well-conditioned 3-equation system (Jacobian at [1,1,1] is
        // the SPD [[2,1,1],[1,2,1],[1,1,2]]). The batched solve must equal looping root per
        // parameter, bit-for-bit, and these parameters converge to a genuine root.
        let sys = |x: &[f64], p: &[f64]| {
            vec![
                x[0] * x[0] + x[1] + x[2] - p[0],
                x[0] + x[1] * x[1] + x[2] - p[1],
                x[0] + x[1] + x[2] * x[2] - p[2],
            ]
        };
        let mut s = 5u64;
        let mut rng = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            2.5 + 2.0 * ((s >> 11) as f64 / (1u64 << 53) as f64)
        };
        let nrows = 12usize; // crosses the serial->parallel gate
        let params: Vec<Vec<f64>> = (0..nrows).map(|_| vec![rng(), rng(), rng()]).collect();
        let x0 = [1.0, 1.0, 1.0];
        let opts = MultivariateRootOptions::default();

        let batched = root_many(sys, &x0, &params, opts.clone());
        assert_eq!(batched.len(), nrows);
        for (i, p) in params.iter().enumerate() {
            let single = root(|x: &[f64]| sys(x, p), &x0, opts.clone()).expect("single");
            let many = batched[i].as_ref().expect("batched member");
            assert_eq!(many.x.len(), single.x.len());
            for (a, b) in many.x.iter().zip(single.x.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "x mismatch param {i}");
            }
            for (a, b) in many.fun.iter().zip(single.fun.iter()) {
                assert_eq!(a.to_bits(), b.to_bits(), "fun mismatch param {i}");
            }
        }
        // The sweep exercises genuine converging solves, not just identical failures.
        let n_conv = batched
            .iter()
            .filter(|r| r.as_ref().map(|x| x.converged).unwrap_or(false))
            .count();
        assert!(
            n_conv >= nrows / 2,
            "expected most to converge, got {n_conv}/{nrows}"
        );
        assert!(root_many(sys, &x0, &[], opts).is_empty());
    }

    #[test]
    fn root_hybr_rejects_invalid_options() {
        let f = |x: &[f64]| vec![x[0]];
        let options = MultivariateRootOptions {
            method: MultivariateRootMethod::Hybr,
            tol: 0.0,
            max_iter: 200,
        };
        let err = root(f, &[1.0], options).expect_err("invalid hybr tolerance");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }

    #[test]
    fn root_hybr_respects_iteration_budget() {
        let f = |x: &[f64]| vec![x[0] * x[0] - 2.0];
        let options = MultivariateRootOptions {
            method: MultivariateRootMethod::Hybr,
            tol: 1e-30,
            max_iter: 1,
        };
        let result = root(f, &[1.0], options).expect("hybr executes");
        assert!(!result.converged);
        assert_eq!(result.iterations, 1);
    }

    #[test]
    fn root_broyden1_linear_system() {
        let f = |x: &[f64]| vec![2.0 * x[0] + x[1] - 5.0, x[0] - x[1] - 1.0];
        let options = MultivariateRootOptions {
            method: MultivariateRootMethod::Broyden1,
            ..MultivariateRootOptions::default()
        };
        let result = root(f, &[0.0, 0.0], options).expect("root broyden1");
        assert!(result.converged, "broyden1 failed: {}", result.message);
        assert!(
            (result.x[0] - 2.0).abs() < 0.05,
            "x = {}, expected 2.0",
            result.x[0]
        );
        assert!(
            (result.x[1] - 1.0).abs() < 0.05,
            "y = {}, expected 1.0",
            result.x[1]
        );
    }

    #[test]
    fn broyden1_nonlinear_circle() {
        // x² + y² = 1, x - y = 0 → x=y=1/√2
        let f = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1] - 1.0, x[0] - x[1]];
        let result = broyden1(f, &[0.5, 0.5], 1e-10, 200).expect("broyden1");
        assert!(result.converged, "broyden1 failed: {}", result.message);
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (result.x[0] - s2).abs() < 0.01,
            "x = {}, expected {}",
            result.x[0],
            s2
        );
    }

    #[test]
    fn broyden1_3d_system() {
        let f = |x: &[f64]| {
            vec![
                x[0] + x[1] + x[2] - 6.0,
                x[0] - x[1] + 2.0 * x[2] - 5.0,
                2.0 * x[0] + x[1] - x[2] - 1.0,
            ]
        };
        let result = broyden1(f, &[0.0, 0.0, 0.0], 1e-10, 200).expect("broyden1 3d");
        assert!(result.converged, "broyden1 3d failed: {}", result.message);
        assert!((result.x[0] - 1.0).abs() < 0.1, "x = {}", result.x[0]);
        assert!((result.x[1] - 2.0).abs() < 0.1, "y = {}", result.x[1]);
        assert!((result.x[2] - 3.0).abs() < 0.1, "z = {}", result.x[2]);
    }

    #[test]
    fn broyden1_empty_x0_rejected() {
        let f = |_x: &[f64]| vec![];
        let err = broyden1(f, &[], 1e-10, 200).expect_err("empty");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }

    #[test]
    fn direct_nonlinear_solvers_raise_no_convergence_but_root_reports_it() {
        // x^2 + 1 has no real root. SciPy: broyden1(F, [1.0], iter=5) raises NoConvergence,
        // while root(F, [1.0], method='broyden1') returns success=False.
        let f = |x: &[f64]| vec![x[0] * x[0] + 1.0];
        let direct: [(&str, Result<super::MultivariateRootResult, crate::OptError>); 4] = [
            ("broyden1", broyden1(f, &[1.0], 1e-10, 5)),
            ("broyden2", broyden2(f, &[1.0], 1e-10, 5)),
            ("anderson", anderson(f, &[1.0], 1e-10, 5, 5, 1.0)),
            ("newton_krylov", newton_krylov(f, &[1.0], 1e-10, 5)),
        ];
        for (name, outcome) in direct {
            assert!(
                matches!(outcome, Err(crate::OptError::NoConvergence { .. })),
                "{name}: {outcome:?}"
            );
        }
        for method in [
            MultivariateRootMethod::Broyden1,
            MultivariateRootMethod::Broyden2,
            MultivariateRootMethod::Anderson,
            MultivariateRootMethod::NewtonKrylov,
        ] {
            let result = root(
                f,
                &[1.0],
                MultivariateRootOptions {
                    method,
                    tol: 1e-10,
                    max_iter: 5,
                },
            );
            assert!(
                matches!(&result, Ok(r) if !r.converged),
                "{method:?}: root must report an unconverged result, not fail: {result:?}"
            );
        }
        // A solvable system still returns Ok from the direct entry point.
        let g = |x: &[f64]| vec![x[0] - 2.0];
        assert!(broyden1(g, &[1.0], 1e-10, 50).expect("solvable").converged);
    }

    #[test]
    fn broyden2_nonlinear_circle() {
        // x² + y² = 1, x - y = 0 → x=y=1/√2
        let f = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1] - 1.0, x[0] - x[1]];
        let result = broyden2(f, &[0.5, 0.5], 1e-10, 200).expect("broyden2");
        assert!(result.converged, "broyden2 failed: {}", result.message);
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (result.x[0] - s2).abs() < 0.01,
            "x = {}, expected {}",
            result.x[0],
            s2
        );
    }

    #[test]
    fn broyden2_3d_system() {
        let f = |x: &[f64]| {
            vec![
                x[0] + x[1] + x[2] - 6.0,
                x[0] - x[1] + 2.0 * x[2] - 5.0,
                2.0 * x[0] + x[1] - x[2] - 1.0,
            ]
        };
        let result = broyden2(f, &[0.0, 0.0, 0.0], 1e-10, 200).expect("broyden2 3d");
        assert!(result.converged, "broyden2 3d failed: {}", result.message);
        assert!((result.x[0] - 1.0).abs() < 0.1, "x = {}", result.x[0]);
        assert!((result.x[1] - 2.0).abs() < 0.1, "y = {}", result.x[1]);
        assert!((result.x[2] - 3.0).abs() < 0.1, "z = {}", result.x[2]);
    }

    #[test]
    fn broyden2_empty_x0_rejected() {
        let f = |_x: &[f64]| vec![];
        let err = broyden2(f, &[], 1e-10, 200).expect_err("empty");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }

    #[test]
    fn anderson_linear_system() {
        // Simple linear system: x + y = 3, x - y = 1 → x=2, y=1
        let f = |x: &[f64]| vec![x[0] + x[1] - 3.0, x[0] - x[1] - 1.0];
        let result = anderson(f, &[0.0, 0.0], 1e-8, 100, 5, 0.5).expect("anderson");
        assert!(result.converged, "anderson failed: {}", result.message);
        assert!(
            (result.x[0] - 2.0).abs() < 0.1,
            "x = {}, expected 2.0",
            result.x[0]
        );
        assert!(
            (result.x[1] - 1.0).abs() < 0.1,
            "y = {}, expected 1.0",
            result.x[1]
        );
    }

    #[test]
    fn anderson_nonlinear() {
        // x² + y² = 1, x - y = 0 → x=y=±1/√2
        let f = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1] - 1.0, x[0] - x[1]];
        let result = anderson(f, &[0.5, 0.5], 1e-8, 200, 5, 0.3).expect("anderson nonlinear");
        assert!(result.converged, "anderson failed: {}", result.message);
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        // Either root is valid
        assert!(
            (result.x[0].abs() - s2).abs() < 0.05,
            "|x| = {}, expected {}",
            result.x[0].abs(),
            s2
        );
        // x should equal y (up to sign)
        assert!(
            (result.x[0] - result.x[1]).abs() < 0.01,
            "x={}, y={} should be equal",
            result.x[0],
            result.x[1]
        );
    }

    #[test]
    fn anderson_does_not_diverge_on_ill_conditioned_system() {
        // x²+y²=4, x·y=1 → root [1.93185, 0.51764]. Without Tikhonov (w0)
        // regularization of the least-squares mixing, the coefficients blew up and
        // the iteration diverged to ~[-2.7e5, -5.9e4]. The w0 term keeps it finite
        // and convergent.
        let f = |x: &[f64]| vec![x[0] * x[0] + x[1] * x[1] - 4.0, x[0] * x[1] - 1.0];
        let result = anderson(f, &[2.0, 0.5], 1e-6, 500, 5, 1.0).expect("anderson");
        assert!(
            result.converged,
            "anderson should converge: {}",
            result.message
        );
        assert!(
            (result.x[0] - 1.931_851_652_578).abs() < 1e-4
                && (result.x[1] - 0.517_638_090_205).abs() < 1e-4,
            "anderson x={:?}, expected ~[1.93185, 0.51764]",
            result.x
        );
    }

    #[test]
    fn anderson_empty_x0_rejected() {
        let f = |_x: &[f64]| vec![];
        let err = anderson(f, &[], 1e-10, 200, 5, 1.0).expect_err("empty");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }

    #[test]
    fn anderson_rejects_invalid_mixing_controls() {
        let f = |x: &[f64]| vec![x[0]];

        let err = anderson(f, &[1.0], 1e-10, 200, 0, 1.0).expect_err("zero memory");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));

        for beta in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = anderson(f, &[1.0], 1e-10, 200, 5, beta).expect_err("non-finite beta");
            assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
        }
    }

    #[test]
    fn toms748_finds_sqrt2() {
        let f = |x: f64| x * x - 2.0;
        let result = toms748(f, (0.0, 2.0), RootOptions::default()).expect("toms748");
        assert!(result.converged, "toms748 failed: {}", result.message);
        assert!(
            (result.root - std::f64::consts::SQRT_2).abs() < 1e-10,
            "root = {}, expected sqrt(2)",
            result.root
        );
    }

    /// The inverse cubic step is the heart of Algorithm 748 and it is easy to
    /// get subtly wrong (a plausible-looking hand-expanded `Q`/`D` recursion
    /// stands in for Neville's algorithm and still returns a point inside the
    /// bracket, so the solver keeps converging — just at bisection's rate).
    /// This pins one step against the value scipy's own
    /// `_zeros_py._inverse_poly_zero` produces for the same four points.
    #[test]
    fn toms748_inverse_poly_zero_matches_scipy_helper() {
        // Second iteration of scipy's TOMS748Solver on x^3-2x-5 over [2,3]:
        // bracket [a,b], third point d, fourth point e, all captured from a
        // live trace of scipy 1.17.1.
        let a = f64::from_bits(0x4000_b952_16a3_9476); // 2.090488602511466
        let b = f64::from_bits(0x4000_fa2b_b4ce_b074); // 2.122153675611168
        let d = f64::from_bits(0x4000_7878_7878_7878); // 2.0588235294117645
        let e = 3.0_f64;
        let f = |x: f64| x * x * x - 2.0 * x - 5.0;

        let got = toms748_inverse_poly_zero([a, b, d, e], [f(a), f(b), f(d), f(e)]);

        // scipy.optimize._zeros_py._inverse_poly_zero(a, b, d, e, ...)
        //   == 2.0945528181875686 == 0x1.0c1a4e86ee1c6p+1
        let expected = f64::from_bits(0x4000_c1a4_e86e_e1c6);
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "inverse cubic step gave {got:.17e}, scipy gives {expected:.17e}"
        );
    }

    /// Algorithm 748 is defined by the sequence of points it visits, so the
    /// strongest cheap check is that fsci spends exactly as many function
    /// evaluations as scipy's `TOMS748Solver` on the same bracket. A method
    /// that merely lands on the right root with different dynamics (the
    /// Illinois-Regula-Falsi this entry point used to be, or plain bisection)
    /// fails this immediately: on the Wallis cubic it took 41 calls where
    /// scipy takes 9.
    #[test]
    fn toms748_spends_the_same_function_calls_as_scipy_on_verified_brackets() {
        let opts = || RootOptions {
            xtol: 1.0e-12,
            rtol: 1.0e-12,
            maxiter: 100,
            ..RootOptions::default()
        };

        // scipy 1.17.1 / numpy 2.4.3, `toms748(f, a, b, xtol=1e-12,
        // rtol=1e-12, full_output=True)`, measured 2026-08-08:
        //     name        bracket      scipy root              calls
        //     x^3-2x-5    [2, 3]        2.0945514815438737       9
        //     sin(x)-x/2  [1, 3]        1.895494267033981       10
        //     exp(x)-3x   [0, 1]        0.6190612867359451      10
        //     x^9         [-1, 1.1]    -1.6153825995087418e-13 111
        //     atan(x)     [-1, 2]      -9.378289946661642e-22    9
        //
        // x^9 is in the list on purpose: it is the flat-root case where the
        // `mu` bracket-reduction guard fires on nearly every iteration, so it
        // exercises the bisection fallback rather than the interpolation path.
        #[allow(clippy::type_complexity)]
        let cases: [(&str, &dyn Fn(f64) -> f64, (f64, f64), f64, usize); 5] = [
            (
                "x^3-2x-5",
                &|x: f64| x * x * x - 2.0 * x - 5.0,
                (2.0, 3.0),
                2.094_551_481_543_873_7,
                9,
            ),
            (
                "sin(x)-x/2",
                &|x: f64| x.sin() - x / 2.0,
                (1.0, 3.0),
                1.895_494_267_033_981,
                10,
            ),
            (
                "exp(x)-3x",
                &|x: f64| x.exp() - 3.0 * x,
                (0.0, 1.0),
                0.619_061_286_735_945_1,
                10,
            ),
            (
                "x^9",
                &|x: f64| x.powi(9),
                (-1.0, 1.1),
                -1.615_382_599_508_741_8e-13,
                111,
            ),
            (
                "atan(x)",
                &|x: f64| x.atan(),
                (-1.0, 2.0),
                -9.378_289_946_661_642e-22,
                9,
            ),
        ];

        for (name, f, bracket, scipy_root, scipy_calls) in cases {
            let res = toms748(f, bracket, opts())
                .unwrap_or_else(|e| panic!("toms748 errored on {name}: {e:?}"));
            assert!(res.converged, "toms748 did not converge on {name}");
            // fsci reports the bracket endpoint with the smaller |f| while
            // scipy reports the final bracket's midpoint, so the two agree to
            // the requested tolerance rather than bit-for-bit; the final
            // bracket is `xtol + rtol*|root|` wide by construction.
            let tol = 1.0e-12 + 1.0e-12 * scipy_root.abs();
            assert!(
                (res.root - scipy_root).abs() <= tol,
                "{name}: root {} vs scipy {scipy_root} (tol {tol:e})",
                res.root
            );
            assert_eq!(
                res.function_calls, scipy_calls,
                "{name}: fsci used {} function calls, scipy's toms748 uses {scipy_calls}; \
                 a differing count means fsci is not visiting Algorithm 748's points",
                res.function_calls
            );
        }
    }

    #[test]
    fn toms748_rejects_non_finite_function_values() {
        let f = |x: f64| if x > 0.8 { f64::NAN } else { x - 0.2 };

        let hardened = RootOptions {
            mode: RuntimeMode::Hardened,
            ..RootOptions::default()
        };
        let err = toms748(f, (0.1, 0.9), hardened)
            .expect_err("hardened mode rejects non-finite callback values");
        assert!(matches!(err, crate::OptError::NonFiniteInput { .. }));

        let strict = RootOptions {
            mode: RuntimeMode::Strict,
            ..RootOptions::default()
        };
        let err = toms748(f, (0.1, 0.9), strict)
            .expect_err("strict mode maps non-finite callback values");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }

    #[test]
    fn newton_scalar_finds_sqrt2() {
        let f = |x: f64| x * x - 2.0;
        let df = |x: f64| 2.0 * x;
        let result = newton_scalar(f, df, 1.0, RootOptions::default()).expect("newton");
        assert!(result.converged, "newton failed: {}", result.message);
        assert!(
            (result.root - std::f64::consts::SQRT_2).abs() < 1e-10,
            "root = {}",
            result.root
        );
    }

    #[test]
    fn secant_finds_sqrt2() {
        let f = |x: f64| x * x - 2.0;
        let result = secant(f, 1.0, Some(2.0), RootOptions::default()).expect("secant");
        assert!(result.converged, "secant failed: {}", result.message);
        assert!(
            (result.root - std::f64::consts::SQRT_2).abs() < 1e-10,
            "root = {}",
            result.root
        );
    }

    #[test]
    fn secant_routes_share_stable_steps_across_residual_and_coordinate_units() {
        let options = RootOptions {
            xtol: f64::from_bits(1),
            rtol: 1e-12,
            maxiter: 20,
            ..RootOptions::default()
        };
        let parameters = vec![vec![1e-308], vec![1.0], vec![1e308]];
        for unit in [1e-100, 1.0, 1e200] {
            let batch = secant_many(
                |x, p| p[0] * (x / unit - 1.0),
                0.0,
                Some(2.0 * unit),
                &parameters,
                options,
            );
            for (index, parameter) in parameters.iter().enumerate() {
                let scale = parameter[0];
                let f = |x: f64| scale * (x / unit - 1.0);
                let direct = secant(f, 0.0, Some(2.0 * unit), options).unwrap();
                let routed = root_scalar(f, None, Some(0.0), Some(2.0 * unit), options).unwrap();
                let unified = newton(
                    f,
                    0.0,
                    None,
                    None,
                    Some(2.0 * unit),
                    options.xtol,
                    options.rtol,
                    options.maxiter,
                )
                .unwrap();
                assert!(direct.converged, "unit={unit}, scale={scale}: {direct:?}");
                assert!(
                    (direct.root / unit - 1.0).abs() < 2e-14,
                    "unit={unit}, scale={scale}: {direct:?}"
                );
                assert_eq!((direct.iterations, direct.function_calls), (2, 3));
                assert_eq!(direct, routed);
                assert_eq!(direct, unified);
                assert_eq!(&direct, batch[index].as_ref().unwrap());
            }
        }
    }

    #[test]
    fn secant_preserves_tiny_residual_corrections_across_seed_orders_and_routes() {
        let options = RootOptions {
            xtol: f64::from_bits(1),
            rtol: 0.0,
            maxiter: 20,
            ..RootOptions::default()
        };
        // These give a zero ratio, a rounded subnormal ratio, and a
        // subnormal ratio whose unscaled coordinate product overflows.
        for offset in [1e-300, 1e-10, 2.0] {
            for far in [1e300, 1e308, -1e300, -1e308] {
                for (x0, x1) in [(far, 0.0), (0.0, far)] {
                    let f = |x| x + offset;
                    let direct = secant(f, x0, Some(x1), options).unwrap();
                    let routed = root_scalar(f, None, Some(x0), Some(x1), options).unwrap();
                    let unified = newton(
                        f,
                        x0,
                        None,
                        None,
                        Some(x1),
                        options.xtol,
                        options.rtol,
                        options.maxiter,
                    )
                    .unwrap();
                    assert!(direct.converged, "{offset}/{x0}/{x1}: {direct:?}");
                    assert_eq!(direct.root, -offset, "{offset}/{x0}/{x1}: {direct:?}");
                    assert_eq!(f(direct.root), 0.0);
                    assert_eq!(direct, routed);
                    assert_eq!(direct, unified);
                }
            }
        }
    }

    #[test]
    fn secant_subnormal_ratio_handles_underflowing_coordinate_products() {
        // smaller*other underflows, but (other/larger)*smaller is exactly
        // 2^20 times the smallest subnormal. Do not erase this correction.
        let other = 2.0_f64.powi(-20);
        let smaller = f64::from_bits(1);
        let larger = 2.0_f64.powi(-40);
        let expected = -f64::from_bits(1 << 20);
        assert_eq!(
            super::secant_intercept(0.0, other, smaller, larger),
            expected
        );
        assert_eq!(
            super::secant_intercept(other, 0.0, larger, smaller),
            expected
        );
    }

    #[test]
    fn secant_default_seed_moves_away_from_negative_initial_points() {
        let calls = std::cell::RefCell::new(Vec::new());
        let result = secant(
            |x| {
                calls.borrow_mut().push(x);
                x + 2.0
            },
            -1.0,
            None,
            RootOptions::default(),
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        assert_eq!(result.root, -2.0);
        assert_eq!((result.iterations, result.function_calls), (2, 3));
        let calls = calls.borrow();
        assert_eq!(calls[0], -1.0);
        assert!(calls[1] < calls[0], "the negative seed must be distinct");
        assert_eq!(calls.len(), result.function_calls);
    }

    #[test]
    fn secant_handles_wide_spans_and_finite_huge_intercepts() {
        let options = RootOptions {
            xtol: f64::from_bits(1),
            rtol: 1e-12,
            maxiter: 20,
            ..RootOptions::default()
        };
        for (a, b, target) in [
            (-1e308, 1e308, 0.25),
            (1.4e308, 1.7e308, 1.6),
            (-1.7e308, -1.4e308, -1.6),
        ] {
            let result = secant(|x| x / 1e308 - target, a, Some(b), options).unwrap();
            assert!(result.converged && result.root.is_finite(), "{result:?}");
            assert!((result.root / 1e308 - target).abs() < 2e-12, "{result:?}");
        }
        let flat = secant(|_| 1.0, 1.4e308, Some(1.7e308), options).unwrap();
        assert!(!flat.converged);
        assert_eq!(flat.status, ConvergenceStatus::PrecisionLoss);
        assert!(flat.root.is_finite() && flat.root >= 1.4e308 && flat.root <= 1.7e308);
        assert_eq!(flat.function_calls, 2);
    }

    #[test]
    fn secant_rejects_bad_seeds_and_nonfinite_samples_before_false_success() {
        use std::cell::Cell;

        let invalid_seeds = [(1.0, Some(1.0)), (1.0, Some(f64::NAN)), (f64::MAX, None)];
        for (x0, x1) in invalid_seeds {
            assert!(
                secant(
                    |_| panic!("invalid seeds must be rejected before the callback"),
                    x0,
                    x1,
                    RootOptions::default(),
                )
                .is_err()
            );
        }
        for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for at_start in [false, true] {
                    let calls = Cell::new(0);
                    let result = secant(
                        |x| {
                            calls.set(calls.get() + 1);
                            if at_start {
                                invalid
                            } else if x == 0.0 {
                                -1.0
                            } else if x == 1.0 {
                                1.0
                            } else {
                                invalid
                            }
                        },
                        0.0,
                        Some(1.0),
                        RootOptions {
                            mode,
                            ..RootOptions::default()
                        },
                    );
                    let error = result.expect_err("nonfinite samples cannot certify a root");
                    match mode {
                        RuntimeMode::Strict => {
                            assert!(matches!(error, crate::OptError::InvalidArgument { .. }));
                        }
                        RuntimeMode::Hardened => {
                            assert!(matches!(error, crate::OptError::NonFiniteInput { .. }));
                        }
                    }
                    assert_eq!(calls.get(), if at_start { 1 } else { 3 });
                }
            }
        }

        let calls = Cell::new(0);
        let result = secant(
            |x| {
                assert!(
                    x.is_finite(),
                    "never pass an invalid iterate to the callback"
                );
                calls.set(calls.get() + 1);
                if x == 1e308 { 1.0 } else { 1.0 - f64::EPSILON }
            },
            1e308,
            Some(1.5e308),
            RootOptions::default(),
        )
        .unwrap();
        assert!(!result.converged && result.root.is_finite());
        assert_eq!(result.status, ConvergenceStatus::NanEncountered);
        assert_eq!(result.function_calls, 2);
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn halley_finds_cbrt2() {
        let f = |x: f64| x * x * x - 2.0;
        let df = |x: f64| 3.0 * x * x;
        let d2f = |x: f64| 6.0 * x;
        let result = halley(f, df, d2f, 1.0, RootOptions::default()).expect("halley");
        assert!(result.converged, "halley failed: {}", result.message);
        assert!(
            (result.root - 2.0f64.cbrt()).abs() < 1e-10,
            "root = {}",
            result.root
        );
    }

    // frankenscipy-szq1n.7: `|f(x)| < xtol` compared a FUNCTION value with an x-tolerance, so a
    // small-scale function "converged" wherever it started. f = 1e-13*(x-3): |f(0)| = 3e-13 is
    // below the default xtol 2e-12, and all three kernels returned root 0.
    #[test]
    fn scalar_root_kernels_do_not_mistake_a_small_function_value_for_a_root() {
        let f = |x: f64| 1e-13 * (x - 3.0);
        let df = |_: f64| 1e-13;
        let d2f = |_: f64| 0.0;
        let opts = RootOptions::default();
        for (name, r) in [
            ("newton", newton_scalar(f, df, 0.0, opts).expect("newton")),
            ("secant", secant(f, 0.0, None, opts).expect("secant")),
            ("halley", halley(f, df, d2f, 0.0, opts).expect("halley")),
        ] {
            println!("{name}: root={} converged={}", r.root, r.converged);
            assert!(r.converged, "{name}: {}", r.message);
            assert!((r.root - 3.0).abs() < 1e-9, "{name} stopped at {}", r.root);
        }
        // Exact zero still short-circuits.
        let at_root = newton_scalar(f, df, 3.0, opts).expect("newton");
        assert_eq!(at_root.root, 3.0);
        assert_eq!(at_root.iterations, 0);
    }

    // frankenscipy-szq1n.7: Halley's closed form 2ff'/(2f'^2 - ff'') overflowed its denominator
    // to inf while the numerator stayed finite, giving a ZERO step that passed the step test:
    // f = 1e155*(x-5) from 5.00001 "converged" at 5.00001.
    #[test]
    fn halley_survives_an_overflowing_derivative_square() {
        let f = |x: f64| 1e155 * (x - 5.0);
        let df = |_: f64| 1e155;
        let d2f = |_: f64| 0.0;
        let r = halley(f, df, d2f, 5.00001, RootOptions::default()).expect("halley");
        println!("halley big f': root={} converged={}", r.root, r.converged);
        assert!(r.converged, "{}", r.message);
        assert!((r.root - 5.0).abs() < 1e-12, "stopped at {}", r.root);
    }

    // frankenscipy-szq1n.7: `fa*fb > 0` underflows to 0 for tiny values, so a bracket with NO
    // sign change was accepted. SciPy tests np.sign(fa)*np.sign(fb).
    #[test]
    fn toms748_rejects_a_same_sign_bracket_even_when_the_product_underflows() {
        let tiny_positive = |x: f64| 1e-170 * (1.0 + x * x);
        let err = toms748(tiny_positive, (-1.0, 1.0), RootOptions::default())
            .expect_err("no sign change");
        assert!(
            matches!(err, crate::OptError::SignChangeRequired { .. }),
            "{err:?}"
        );
        let small_crossing = |x: f64| 1e-100 * x;
        let r = toms748(small_crossing, (-1.0, 2.0), RootOptions::default()).expect("brackets 0");
        assert!(r.converged && r.root.abs() < 1e-9, "root={}", r.root);
    }

    #[test]
    fn root_scalar_secant_auto() {
        let f = |x: f64| x * x - 2.0;
        let result = root_scalar(f, None, Some(1.0), Some(2.0), RootOptions::default())
            .expect("root_scalar secant");
        assert!(result.converged, "failed: {}", result.message);
        assert!(
            (result.root - std::f64::consts::SQRT_2).abs() < 1e-10,
            "root = {}",
            result.root
        );
    }

    // --- Levenberg-Marquardt tests ---

    #[test]
    fn lm_root_linear_system() {
        // x + y = 3, x - y = 1 → x=2, y=1
        let f = |x: &[f64]| vec![x[0] + x[1] - 3.0, x[0] - x[1] - 1.0];
        let result = lm_root(f, &[0.0, 0.0], 1e-8, 200).expect("lm_root linear");
        assert!(result.converged, "lm_root failed: {}", result.message);
        assert!(
            (result.x[0] - 2.0).abs() < 1e-6,
            "x = {}, expected 2.0",
            result.x[0]
        );
        assert!(
            (result.x[1] - 1.0).abs() < 1e-6,
            "y = {}, expected 1.0",
            result.x[1]
        );
    }

    #[test]
    fn lm_root_rosenbrock_2d() {
        // Rosenbrock residuals: f1 = 1-x, f2 = 10(y-x²) → root at (1,1)
        let f = |x: &[f64]| vec![1.0 - x[0], 10.0 * (x[1] - x[0] * x[0])];
        let result = lm_root(f, &[0.0, 0.0], 1e-8, 500).expect("lm_root rosenbrock");
        assert!(result.converged, "lm_root failed: {}", result.message);
        assert!(
            (result.x[0] - 1.0).abs() < 1e-5,
            "x = {}, expected 1.0",
            result.x[0]
        );
        assert!(
            (result.x[1] - 1.0).abs() < 1e-5,
            "y = {}, expected 1.0",
            result.x[1]
        );
    }

    #[test]
    fn lm_root_via_root_interface() {
        // Test that lm is accessible via the root() dispatcher
        let f = |x: &[f64]| vec![x[0] * x[0] - 2.0];
        let opts = MultivariateRootOptions {
            method: MultivariateRootMethod::Lm,
            tol: 1e-10,
            max_iter: 100,
        };
        let result = root(f, &[1.0], opts).expect("root with lm");
        assert!(result.converged, "root lm failed: {}", result.message);
        assert!(
            (result.x[0].abs() - std::f64::consts::SQRT_2).abs() < 1e-6,
            "x = {}, expected ±sqrt(2)",
            result.x[0]
        );
    }

    #[test]
    fn lm_root_fits_rectangular_inconsistent_system_and_counts_serial_calls() {
        let calls = std::cell::Cell::new(0);
        let fit = root(
            |x| {
                calls.set(calls.get() + 1);
                vec![x[0] - 1.0, x[0] - 3.0, x[0] - 8.0]
            },
            &[0.0],
            MultivariateRootOptions {
                method: MultivariateRootMethod::Lm,
                ..MultivariateRootOptions::default()
            },
        )
        .expect("three observations of one parameter");
        assert!(fit.converged, "{fit:?}");
        assert!((fit.x[0] - 4.0).abs() < 1e-8);
        assert_eq!(
            fit.fun,
            vec![fit.x[0] - 1.0, fit.x[0] - 3.0, fit.x[0] - 8.0]
        );
        assert_eq!(fit.function_calls, calls.get());
    }

    #[test]
    fn lm_root_accepts_nonzero_stationary_residual_at_initial_point() {
        let fit = lm_root(|x| vec![x[0] - 1.0, x[0] + 1.0], &[0.0], 1e-10, 1)
            .expect("exactly orthogonal residual");
        assert!(fit.converged, "{fit:?}");
        assert_eq!(fit.x, vec![0.0]);
        assert_eq!(fit.iterations, 0);
        assert_eq!(fit.function_calls, 2);
    }

    #[test]
    fn lm_root_rejects_a_changing_rectangular_residual() {
        let result = lm_root(
            |x| {
                if x[0] == 0.0 {
                    vec![1.0, 2.0]
                } else {
                    vec![1.0]
                }
            },
            &[0.0],
            1e-10,
            10,
        );
        assert!(matches!(
            result,
            Err(crate::OptError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn lm_root_is_invariant_to_tiny_residual_units() {
        let fit = lm_root(|x| vec![1e-180 * (x[0] - 2.0)], &[0.0], 1e-10, 100)
            .expect("scaled linear fit");
        assert!(fit.converged, "{fit:?}");
        assert!((fit.x[0] - 2.0).abs() < 1e-8);
    }

    #[test]
    fn lm_root_accepts_exact_roots_at_both_budget_boundaries() {
        let initial = lm_root(
            |x| {
                assert_eq!(x[0], f64::MAX);
                vec![0.0, 0.0]
            },
            &[f64::MAX],
            1e-12,
            1,
        )
        .expect("no Jacobian is needed at a zero residual");
        assert!(initial.converged);
        assert_eq!(initial.function_calls, 1);
        assert_eq!(initial.iterations, 0);

        let final_trial = lm_root(|x| vec![x[0] - 1.0], &[0.0], 1e-12, 1)
            .expect("one Newton step solves the equation");
        assert!(final_trial.converged, "{final_trial:?}");
        assert_eq!(final_trial.fun, vec![0.0]);
        assert_eq!(final_trial.iterations, 1);
    }

    #[test]
    fn lm_root_empty_x0_rejected() {
        let f = |_x: &[f64]| vec![];
        let err = lm_root(f, &[], 1e-10, 200).expect_err("empty");
        assert!(matches!(err, crate::OptError::InvalidArgument { .. }));
    }
}
