//! Tile 8, interpolation: three curves through the same points. The page sends the points' x and
//! y (the reader moves y); fsci-interpolate fits SciPy's three piecewise cubics through them,
//! CubicSpline with its default not-a-knot ends, PCHIP and Akima, and evaluates each at `m` evenly
//! spaced x across the points, where the page draws them and measures how far each swings past
//! the points. For the tile's default points the page compares the three curves with SciPy
//! 1.17.1's `CubicSpline`, `PchipInterpolator` and `Akima1DInterpolator` on the same x
//! (tools/rec_live_spline.py).

use std::hint::black_box;
use std::time::Instant;

use fsci_interpolate::{CubicSpline, InterpError, SplineBc, akima1d_interpolate, pchip_interpolate};
use serde_json::{Value, json};

use super::b64_f64;
use crate::num::{u, vec};

/// The most points the page may send, and the most x to evaluate at.
const MAX_POINTS: usize = 64;
const MAX_GRID: usize = 4000;
/// How long each curve's fit is repeated for its time, in milliseconds (`autorange`).
const BUDGET_MS: f64 = 0.4;

/// `{x, y, m}` → `{m, cubic, pchip, akima, cubic_ms, pchip_ms, akima_ms, fit_ms}`. Each curve is its
/// values at `m` evenly spaced x from x[0] to x[n−1], as base64 of f64, every bit (the page reads
/// them with lib.ts `doubles`). The x are NumPy's `linspace(x[0], x[n−1], m)`, made by its own
/// formula, `x[0] + i·step` with the last set to x[n−1], so SciPy's recording is on the same x.
/// Each `*_ms` is the time fsci-interpolate takes to fit that curve and evaluate it at the `m` x;
/// `fit_ms` is the three together (the reply's own `ms` is the whole request's, added by the page).
pub fn handle(req: &Value) -> Result<Value, String> {
    let x = vec(req, "x", MAX_POINTS)?;
    let y = vec(req, "y", MAX_POINTS)?;
    let m = u(req, "m", MAX_GRID)?;
    if x.len() < 4 || x.len() != y.len() {
        return Err(format!("the tile needs at least 4 points with an x and a y each, not {} x and {} y", x.len(), y.len()));
    }
    if m < 2 {
        return Err("m must be at least 2".into());
    }
    let (start, stop) = (x[0], x[x.len() - 1]);
    let step = (stop - start) / (m - 1) as f64;
    let mut grid: Vec<f64> = (0..m).map(|i| i as f64 * step + start).collect();
    grid[m - 1] = stop;

    let (cubic, cubic_ms) = autorange(|| CubicSpline::new(&x, &y, SplineBc::NotAKnot).map(|s| s.eval_many(&grid)));
    let cubic = cubic.map_err(|e| format!("CubicSpline: {e}"))?;
    let (pchip, pchip_ms) = autorange(|| pchip_interpolate(&x, &y, &grid));
    let pchip = pchip.map_err(|e| format!("PCHIP: {e}"))?;
    let (akima, akima_ms) = autorange(|| akima1d_interpolate(&x, &y, &grid));
    let akima = akima.map_err(|e| format!("Akima: {e}"))?;

    Ok(json!({
        "m": m,
        "cubic": b64_f64(cubic),
        "pchip": b64_f64(pchip),
        "akima": b64_f64(akima),
        "cubic_ms": cubic_ms,
        "pchip_ms": pchip_ms,
        "akima_ms": akima_ms,
        "fit_ms": cubic_ms + pchip_ms + akima_ms,
    }))
}

/// Runs `fit` once for its answer, then again and again until `BUDGET_MS` has passed, and returns
/// the answer with the mean time of the repeats, as Python's `timeit` autorange does. A browser
/// tab's clock ticks in steps of 0.1 ms or coarser, longer than one fit of these few points takes,
/// so a single run would read as 0 or one tick. The first run is left out of the time: in a browser
/// it also pays for compiling the crate's functions, which the engine does on their first call.
fn autorange(fit: impl Fn() -> Result<Vec<f64>, InterpError>) -> (Result<Vec<f64>, InterpError>, f64) {
    let answer = fit();
    if answer.is_err() {
        return (answer, 0.0);
    }
    let start = Instant::now();
    let mut runs = 0u32;
    while runs == 0 || (start.elapsed().as_secs_f64() * 1e3 < BUDGET_MS && runs < 4096) {
        black_box(fit().ok());
        runs += 1;
    }
    (answer, start.elapsed().as_secs_f64() * 1e3 / f64::from(runs))
}
