//! Tile 4, ODEs: the Lorenz attractor, integrated by fsci-integrate's `solve_ivp` with DOP853, twice,
//! from two starts a billionth apart in x. Chaos: the gap between the runs grows about e-fold every
//! 1.1 time units until, near t = 20, the two are on different sides of the butterfly. Below
//! ρ ≈ 24.74 the motion settles on a fixed point instead, and the runs never part.
//!
//! The page draws both runs from samples at a fixed rate; the samples up to `keep` also travel
//! exact, to be compared with SciPy 1.17.1's `solve_ivp` on the same system, method, tolerances and
//! times (tools/rec_live_lorenz.py).

use fsci_integrate::{SolveIvpOptions, SolverKind, ToleranceValue, solve_ivp};
use serde_json::{Value, json};

use super::{b64_f32, timed};
use crate::num::{f, nums, u, vec};

const SIGMA: f64 = 10.0;
const BETA: f64 = 8.0 / 3.0;

/// One run's answer at the sample times, and what it cost.
struct Run {
    /// The state at each sample time, one row each.
    y: Vec<Vec<f64>>,
    /// Accepted steps: the intervals of the dense solution.
    steps: usize,
    nfev: usize,
}

fn run(rho: f64, y0: &[f64], t_end: f64, times: &[f64], rtol: f64, atol: f64) -> Result<Run, String> {
    let mut lorenz = |_t: f64, s: &[f64]| vec![SIGMA * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - BETA * s[2]];
    let options = SolveIvpOptions {
        t_span: (0.0, t_end),
        y0,
        method: SolverKind::Dop853,
        t_eval: Some(times),
        dense_output: true,
        rtol,
        atol: ToleranceValue::Scalar(atol),
        ..SolveIvpOptions::default()
    };
    let r = solve_ivp(&mut lorenz, &options).map_err(|e| format!("solve_ivp: {e:?}"))?;
    if !r.success {
        return Err(format!("solve_ivp did not reach t = {t_end}: {}", r.message));
    }
    if r.y.len() != times.len() {
        return Err(format!("solve_ivp returned {} states for {} sample times", r.y.len(), times.len()));
    }
    let steps = r.sol.as_ref().map_or(0, |s| s.knots.len().saturating_sub(1));
    Ok(Run { y: r.y, steps, nfev: r.nfev })
}

/// `{rho, y0, dx, t_end, rate, keep, every, rtol, atol}` → `{a, b, logd, part, states, steps, nfev,
/// solve_ms}`.
///
/// Run A starts at `y0`, run B at `y0` with `dx` added to x. Both are sampled at t = i / `rate`
/// for i = 0 … `t_end`·`rate`. `a` and `b` are the samples as base64 of f32, x y z for each time
/// in turn: they only feed the drawing. `logd` is log10 of the distance between the runs at each
/// sample, f32 too. `part` is when that distance first reaches 1, interpolated in log distance
/// between the samples around it, or null if it never does. `states` holds, exact, the samples at
/// every `every`-th time up to `keep`: x y z of A, then x y z of B, for each time in turn (none when
/// `keep` is negative). `steps` and `nfev` are each run's accepted steps and evaluations.
/// `solve_ms` is the time the two `solve_ivp` calls took, apart from the request and the reply.
pub fn handle(req: &Value) -> Result<Value, String> {
    let rho = f(req, "rho")?;
    if !(1.0..=40.0).contains(&rho) {
        return Err(format!("rho = {rho} is outside this page's range of 1 to 40"));
    }
    let y0 = vec(req, "y0", 3)?;
    if y0.len() != 3 || y0.iter().any(|v| !v.is_finite() || v.abs() > 100.0) {
        return Err("y0 must be three finite numbers no larger than 100".into());
    }
    let dx = f(req, "dx")?;
    if !(dx.is_finite() && dx.abs() <= 1.0) {
        return Err(format!("dx = {dx} must be finite and at most 1"));
    }
    let t_end = f(req, "t_end")?;
    if !(t_end > 0.0 && t_end <= 60.0) {
        return Err(format!("t_end = {t_end} is outside this page's range of 0 to 60"));
    }
    let rate = u(req, "rate", 100)?;
    let n = (t_end * rate as f64).round() as usize;
    if rate == 0 || n > 4000 || (n as f64 / rate as f64) != t_end {
        return Err(format!("t_end × rate must be a whole number of samples, at most 4000, not {}", t_end * rate as f64));
    }
    let keep = f(req, "keep")?;
    let every = u(req, "every", 100)?.max(1);
    let (rtol, atol) = (f(req, "rtol")?, f(req, "atol")?);
    if !(1e-13..=1e-3).contains(&rtol) || !(1e-15..=1e-3).contains(&atol) {
        return Err("rtol must lie in 1e-13 … 1e-3 and atol in 1e-15 … 1e-3".into());
    }

    // The sample times as SciPy's side computes them, np.arange(n + 1) / rate: each one exact.
    let times: Vec<f64> = (0..=n).map(|i| i as f64 / rate as f64).collect();
    let mut y0b = y0.clone();
    y0b[0] += dx;
    let (runs, ms) = timed(|| -> Result<(Run, Run), String> {
        Ok((run(rho, &y0, t_end, &times, rtol, atol)?, run(rho, &y0b, t_end, &times, rtol, atol)?))
    });
    let (a, b) = runs?;

    let dist: Vec<f64> = a
        .y
        .iter()
        .zip(&b.y)
        .map(|(p, q)| p.iter().zip(q).map(|(u, v)| (u - v) * (u - v)).sum::<f64>().sqrt())
        .collect();
    let part = dist.iter().position(|&d| d >= 1.0).map(|i| {
        if i == 0 {
            return times[0];
        }
        let (lo, hi) = (dist[i - 1].max(f64::MIN_POSITIVE).log10(), dist[i].log10());
        times[i - 1] + (times[i] - times[i - 1]) * (-lo) / (hi - lo)
    });

    let mut states = Vec::new();
    for (i, &t) in times.iter().enumerate().step_by(every) {
        if t > keep {
            break;
        }
        states.extend_from_slice(&a.y[i]);
        states.extend_from_slice(&b.y[i]);
    }
    let xyz = |run: &Run| b64_f32(run.y.iter().flat_map(|s| s.iter().map(|&v| v as f32)));

    Ok(json!({
        "a": xyz(&a),
        "b": xyz(&b),
        "logd": b64_f32(dist.iter().map(|&d| d.max(1e-30).log10() as f32)),
        "part": part,
        "states": nums(&states),
        "steps": [a.steps, b.steps],
        "nfev": [a.nfev, b.nfev],
        "solve_ms": ms,
    }))
}
