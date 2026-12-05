//! Ops for the site's "algorithms" chapter: the ports of LSODA, QUADPACK and SciPy's minimizers,
//! run with their diagnostics so the page can compare them with SciPy's step by step.

use std::cell::RefCell;
use std::ops::ControlFlow;
use std::sync::Mutex;

use fsci_integrate::{LsodaMethod, OdeintOptions, QuadOptions, odeint_full_output, quad_full_output};
use fsci_opt::{MinimizeCallbacks, MinimizeOptions, OptimizeMethod, minimize};
use serde_json::{Value, json};

use crate::num::{name, num, nums, rows, s, vec};

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        "lsoda" => lsoda(req),
        "minimize" => run_minimize(req),
        "quad" => quad(req),
        _ => Err(format!("unknown ports op {name:?}")),
    }
}

/// Robertson's chemical kinetics, the classic stiff test problem, in odeint's `f(y, t)` order.
fn robertson(y: &[f64], _t: f64) -> Vec<f64> {
    vec![
        -0.04 * y[0] + 1.0e4 * y[1] * y[2],
        0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
        3.0e7 * y[1] * y[1],
    ]
}

/// `{t}` → `scipy.integrate.odeint(robertson, [1, 0, 0], t, full_output=True)` at its defaults:
/// the rows of y and LSODA's per-output history (`mused` coded as SciPy codes it: 1 Adams, 2 BDF).
fn lsoda(req: &Value) -> Result<Value, String> {
    let t = vec(req, "t", 1024)?;
    if t.len() < 2 || t.iter().any(|v| !v.is_finite()) {
        return Err("t needs at least two finite times".into());
    }
    let mut calls = 0usize;
    let mut f = |y: &[f64], tt: f64| {
        calls += 1;
        robertson(y, tt)
    };
    let out = odeint_full_output(&mut f, &[1.0, 0.0, 0.0], &t, &OdeintOptions::default())
        .map_err(|e| format!("odeint: {e:?}"))?;
    let d = &out.diagnostics;
    let mused: Vec<u8> = d
        .mused
        .iter()
        .map(|m| match m {
            Some(LsodaMethod::Adams) => 1,
            Some(LsodaMethod::Bdf) => 2,
            None => 0,
        })
        .collect();
    Ok(json!({
        "y": rows(&out.y),
        "hu": nums(&d.hu),
        "tcur": nums(&d.tcur),
        "tsw": nums(&d.tsw),
        "nst": d.nst,
        "nfe": d.nfe,
        "nje": d.nje,
        "nqu": d.nqu,
        "mused": mused,
        "rhs_calls": calls,
    }))
}

fn method(id: &str) -> Result<OptimizeMethod, String> {
    Ok(match id {
        "nelder-mead" => OptimizeMethod::NelderMead,
        "powell" => OptimizeMethod::Powell,
        "cg" => OptimizeMethod::ConjugateGradient,
        "bfgs" => OptimizeMethod::Bfgs,
        "l-bfgs-b" => OptimizeMethod::LBfgsB,
        "tnc" => OptimizeMethod::Tnc,
        "slsqp" => OptimizeMethod::Slsqp,
        "cobyla" => OptimizeMethod::Cobyla,
        other => return Err(format!("unknown method {other:?}")),
    })
}

/// Rosenbrock's function of two variables, written out so that the recording's Python performs
/// the same operations in the same order. `fsci_opt::rosen` computes `(100·t)·t` where
/// `scipy.optimize.rosen` computes `100·t²`, and those round differently, so neither helper is
/// used: both optimizers minimize exactly this function.
fn rosenbrock(x: &[f64]) -> f64 {
    let t1 = x[1] - x[0] * x[0];
    let t2 = 1.0 - x[0];
    100.0 * (t1 * t1) + t2 * t2
}

/// The most evaluation points one reply carries; a run that makes more is thinned evenly.
const MAX_EVALS: usize = 4000;

/// `{method, x0}` → `scipy.optimize.minimize(rosen, x0, method=method, callback=...)`: the result,
/// the iterates the callback saw (x0 first), and the points the objective was evaluated at.
fn run_minimize(req: &Value) -> Result<Value, String> {
    let m = method(s(req, "method")?)?;
    let x0 = vec(req, "x0", 2)?;
    if x0.len() != 2 || x0.iter().any(|v| !v.is_finite() || v.abs() > 10.0) {
        return Err("x0 must be two finite numbers in [-10, 10]".into());
    }
    let evals = RefCell::new(Vec::<[f64; 2]>::new());
    let objective = |x: &[f64]| {
        evals.borrow_mut().push([x[0], x[1]]);
        rosenbrock(x)
    };
    let path = Mutex::new(vec![[x0[0], x0[1]]]);
    let callback = |x: &[f64]| {
        if let Ok(mut p) = path.lock() {
            p.push([x[0], x[1]]);
        }
        ControlFlow::Continue(())
    };
    let options = MinimizeOptions {
        method: Some(m),
        callbacks: MinimizeCallbacks { callback: Some(&callback), ..Default::default() },
        ..Default::default()
    };
    let r = minimize(objective, &x0, options).map_err(|e| format!("minimize: {e:?}"))?;
    let all = evals.into_inner();
    let stride = all.len().div_ceil(MAX_EVALS).max(1);
    let thinned: Vec<Value> = all.iter().step_by(stride).map(|p| json!([num(p[0]), num(p[1])])).collect();
    let path: Vec<Value> = path
        .into_inner()
        .map_err(|_| "the iterate log was poisoned".to_string())?
        .iter()
        .map(|p| json!([num(p[0]), num(p[1])]))
        .collect();
    Ok(json!({
        "x": nums(&r.x),
        "fun": r.fun.map(num),
        "success": r.success,
        "status": name(&r.status),
        "message": r.message,
        "nit": r.nit,
        "nfev": r.nfev,
        "njev": r.njev,
        "path": path,
        "evals": thinned,
        "evals_total": all.len(),
    }))
}

/// The integrands, written with arithmetic and sqrt only: both are correctly rounded in IEEE
/// 754, so Rust here and Python in the recording evaluate the same bits at the same points.
fn integrand(id: &str) -> Result<fn(f64) -> f64, String> {
    Ok(match id {
        // 1/√x on (0, 1]: an endpoint singularity, integral 2.
        "inv_sqrt" => |x| 1.0 / x.sqrt(),
        // A Lorentzian peak 100 wide... in height (10⁴ at x = 0.3), integral 100·(atan 70 + atan 30).
        "peak" => |x| {
            let d = x - 0.3;
            1.0 / (d * d + 1.0e-4)
        },
        // √|x − 1/3|: a kink with an infinite slope inside the interval.
        "kink" => |x| (x - 1.0 / 3.0).abs().sqrt(),
        other => return Err(format!("unknown integrand {other:?}")),
    })
}

/// `{integrand}` → `scipy.integrate.quad(f, 0, 1, full_output=1)` at its defaults: value, abserr
/// and the infodict (neval, last, and the subinterval lists).
fn quad(req: &Value) -> Result<Value, String> {
    let f = integrand(s(req, "integrand")?)?;
    let (r, info) = quad_full_output(f, 0.0, 1.0, &[], QuadOptions::default()).map_err(|e| format!("quad: {e:?}"))?;
    Ok(json!({
        "value": num(r.integral),
        "abserr": num(r.error),
        "neval": r.neval,
        "ier": info.ier,
        "message": info.message,
        "last": info.last,
        "alist": nums(&info.alist),
        "blist": nums(&info.blist),
        "rlist": nums(&info.rlist),
        "elist": nums(&info.elist),
        "iord": info.iord,
    }))
}
