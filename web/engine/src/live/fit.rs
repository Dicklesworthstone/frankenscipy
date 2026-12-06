//! Tile 3, optimization: `curve_fit` pulls a damped oscillation out of noisy samples.
//!
//! The page sends the samples (t, y) and a starting guess; fsci-opt's `curve_fit` fits the model
//! y = A·e^(−t/τ)·cos(ωt + φ) + c by Levenberg–Marquardt, SciPy's default method for a fit without
//! bounds, with the model's Jacobian and tolerances of 10⁻¹². tools/rec_live_fit.py makes the
//! same call of SciPy's `curve_fit` on the same samples. The reply is the fitted parameters, their
//! covariance, and the path the fit took: the parameters at each point the solver accepted.

use std::sync::{Arc, Mutex};

use fsci_opt::{
    CurveFitOptions, LeastSquaresJacobian, LeastSquaresMethod, LeastSquaresOptions, curve_fit,
};
use serde_json::{Value, json};

use super::timed;
use crate::num::{nums, rows, vec};

/// The model's parameters: A, τ, ω, φ, c.
const P: usize = 5;
/// ftol, xtol and gtol, in SciPy's call as here. SciPy's default (1.49012 × 10⁻⁸ for leastsq)
/// stops each library once the cost falls by less than that fraction, which on a noisy fit leaves
/// the two answers some 10⁻⁶ apart; at 10⁻¹² both run on until the cost can no longer tell nearby
/// points apart, and agree to about eight digits.
const TOL: f64 = 1.0e-12;

/// y = A·e^(−t/τ)·cos(ωt + φ) + c, as tools/rec_live_fit.py's `model` writes it for SciPy.
fn model(t: f64, p: &[f64]) -> f64 {
    p[0] * (-t / p[1]).exp() * (p[2] * t + p[3]).cos() + p[4]
}

/// The model's derivatives with respect to A, τ, ω, φ, c at each sample, the residuals'
/// Jacobian (rec_live_fit.py `jac`).
fn jacobian(t: &[f64], p: &[f64]) -> Vec<Vec<f64>> {
    t.iter()
        .map(|&x| {
            let e = (-x / p[1]).exp();
            let (s, c) = ((p[2] * x + p[3]).sin(), (p[2] * x + p[3]).cos());
            vec![
                e * c,
                p[0] * e * c * x / (p[1] * p[1]),
                -p[0] * e * s * x,
                -p[0] * e * s,
                1.0,
            ]
        })
        .collect()
}

/// `{t, y, p0}` → `{popt, pcov, path, nfev, njev, cost, fit_ms}`. `t` and `y` are the samples,
/// at most 512; `p0` is the starting guess for A, τ, ω, φ, c. `popt` and `pcov` travel exact,
/// for the comparison with SciPy's. `path` lists the parameters at each point the solver stood
/// on, from `p0` to `popt`. `fit_ms` is the time `curve_fit` took.
pub fn handle(req: &Value) -> Result<Value, String> {
    let t = vec(req, "t", 512)?;
    let y = vec(req, "y", 512)?;
    let p0 = vec(req, "p0", P)?;
    if t.len() != y.len() || t.len() <= P {
        return Err(format!(
            "t and y need the same number of samples, more than {P}; they have {} and {}",
            t.len(),
            y.len()
        ));
    }
    if p0.len() != P {
        return Err(format!(
            "p0 needs the {P} parameters A, τ, ω, φ, c; it has {}",
            p0.len()
        ));
    }
    if t.iter().chain(&y).chain(&p0).any(|v| !v.is_finite()) {
        return Err("t, y and p0 must be finite numbers".into());
    }

    // Levenberg–Marquardt evaluates the Jacobian where it starts and at each step it accepts, so
    // the points it is evaluated at are the fit's path.
    let seen: Arc<Mutex<Vec<[f64; P]>>> = Arc::default();
    let (log, samples) = (Arc::clone(&seen), t.clone());
    let jac = LeastSquaresJacobian::new(move |p: &[f64]| {
        if let (Ok(mut log), Ok(p)) = (log.lock(), <[f64; P]>::try_from(p)) {
            log.push(p);
        }
        jacobian(&samples, p)
    });
    let options = CurveFitOptions {
        p0: Some(p0.clone()),
        ls_options: LeastSquaresOptions {
            method: Some(LeastSquaresMethod::Lm),
            jac: Some(jac),
            ftol: TOL,
            xtol: TOL,
            gtol: TOL,
            ..LeastSquaresOptions::default()
        },
        ..CurveFitOptions::default()
    };
    let (result, fit_ms) = timed(|| curve_fit(model, &t, &y, options));
    let fit = result.map_err(|e| format!("curve_fit: {e}"))?;

    let mut path: Vec<[f64; P]> = Vec::new();
    let start = <[f64; P]>::try_from(p0.as_slice()).ok();
    let end = <[f64; P]>::try_from(fit.popt.as_slice()).ok();
    let visited = seen.lock().map(|log| log.clone()).unwrap_or_default();
    for p in start.into_iter().chain(visited).chain(end) {
        if path.last() != Some(&p) {
            path.push(p);
        }
    }

    let ls = &fit.ls_result;
    Ok(json!({
        "popt": nums(&fit.popt),
        "pcov": rows(&fit.pcov),
        "path": path.iter().map(|p| nums(p)).collect::<Vec<_>>(),
        "nfev": ls.nfev,
        "njev": ls.njev,
        "cost": ls.cost,
        "fit_ms": fit_ms,
    }))
}
