//! Tile 5, special functions: the complex Gamma function across the plane, domain-coloured.
//!
//! The page asks for one of three functions of z, fsci-special's `gamma`, `rgamma` (1/Γ) or
//! `loggamma`, over a grid of the complex plane, and draws each value's phase as a hue and its
//! modulus as bands of brightness. The crate computes every value; this module only lays out the
//! grid, times the call, and packs the answer for the drawing. It also answers single points
//! exactly: the probe under the pointer, and the sample of the grid the page compares with the
//! values SciPy 1.17.1 recorded (tools/rec_live_gamma.py).

use fsci_runtime::RuntimeMode;
use fsci_special::{Complex64, SpecialTensor, gamma, loggamma, rgamma};
use serde_json::{Map, Value, json};

use super::timed;
use crate::num::{f, nums, u, vec};

/// The largest grid the page may ask for, and the most single points in one request.
const MAX_W: usize = 400;
const MAX_H: usize = 300;
const MAX_AT: usize = 1024;

/// `{fn, w, h, x0, x1, y0, y1, at}` → `{grid, lo, hi, grid_ms, at}`.
///
/// `fn` names the function: "gamma" (the default), "rgamma" or "loggamma". With `w` given, the
/// function is evaluated at the centre of every cell of a `w` by `h` grid over x0 ≤ Re z ≤ x1 and
/// y0 ≤ Im z ≤ y1, row by row from the top (Im z = y1) down: z = (x0 + (i + ½)·dx) + (y1 − (j + ½)·dy)i.
/// The values only feed a drawing, so they travel packed: `grid` is base64 of two planes, first
/// ln|f(z)| for every point as a little-endian u16 on the scale lo…hi (0 also stands for a value
/// that is not finite), then arg f(z) for every point as one byte, 256 steps to the turn from
/// arg = 0. `grid_ms` is the time the crate's call took over the whole grid.
///
/// `at` is a flat list of points, [re, im, re, im, …]; the reply's `at` holds f at each, as
/// [re, im, …] exact JSON numbers, for the readout and for the comparison with SciPy.
pub fn handle(req: &Value) -> Result<Value, String> {
    let which = req.get("fn").and_then(Value::as_str).unwrap_or("gamma");
    let mut out = Map::new();

    if req.get("w").is_some() {
        let w = u(req, "w", MAX_W)?;
        let h = u(req, "h", MAX_H)?;
        let (x0, x1, y0, y1) = (f(req, "x0")?, f(req, "x1")?, f(req, "y0")?, f(req, "y1")?);
        if w == 0 || h == 0 || ![x0, x1, y0, y1].iter().all(|v| v.is_finite()) || x0 >= x1 || y0 >= y1 {
            return Err("the grid needs w and h of at least 1 and a window with x0 < x1 and y0 < y1".into());
        }
        let dx = (x1 - x0) / w as f64;
        let dy = (y1 - y0) / h as f64;
        let zs: Vec<Complex64> = (0..h)
            .flat_map(|j| (0..w).map(move |i| Complex64::new(x0 + (i as f64 + 0.5) * dx, y1 - (j as f64 + 0.5) * dy)))
            .collect();
        let (values, grid_ms) = timed(|| evaluate(which, zs));
        let values = values?;
        let (bytes, lo, hi) = pack(&values);
        out.insert("grid".into(), json!(b64(&bytes)));
        out.insert("lo".into(), json!(lo));
        out.insert("hi".into(), json!(hi));
        out.insert("w".into(), json!(w));
        out.insert("h".into(), json!(h));
        out.insert("grid_ms".into(), json!(grid_ms));
    }

    if req.get("at").is_some() {
        let at = vec(req, "at", 2 * MAX_AT)?;
        if at.len() % 2 != 0 {
            return Err("at must hold pairs of numbers, [re, im, re, im, …]".into());
        }
        let zs: Vec<Complex64> = at.chunks(2).map(|p| Complex64::new(p[0], p[1])).collect();
        let values = evaluate(which, zs)?;
        let flat: Vec<f64> = values.iter().flat_map(|v| [v.re, v.im]).collect();
        out.insert("at".into(), nums(&flat));
    }

    if out.is_empty() {
        return Err("ask for a grid (w, h, x0, x1, y0, y1) or points (at)".into());
    }
    out.insert("fn".into(), json!(which));
    Ok(Value::Object(out))
}

/// The function `which` at every point, through fsci-special's public array API.
fn evaluate(which: &str, zs: Vec<Complex64>) -> Result<Vec<Complex64>, String> {
    let z = SpecialTensor::ComplexVec(zs);
    let result = match which {
        "gamma" => gamma(&z, RuntimeMode::Strict),
        "rgamma" => rgamma(&z, RuntimeMode::Strict),
        "loggamma" => loggamma(&z, RuntimeMode::Strict),
        other => return Err(format!("fn {other:?} is not one of gamma, rgamma or loggamma")),
    };
    match result.map_err(|e| format!("{which}: {e:?}"))? {
        SpecialTensor::ComplexVec(values) => Ok(values),
        other => Err(format!("{which} answered a complex grid with {other:?}")),
    }
}

/// The drawing's two planes: ln|v| as u16 on the scale of its finite range, then arg v as a byte.
fn pack(values: &[Complex64]) -> (Vec<u8>, f64, f64) {
    let logs: Vec<f64> = values.iter().map(|v| v.abs().ln()).collect();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &l in logs.iter().filter(|l| l.is_finite()) {
        lo = lo.min(l);
        hi = hi.max(l);
    }
    // No finite value at all, or one value throughout: any scale will do.
    if lo >= hi {
        (lo, hi) = if lo.is_finite() { (lo, lo + 1.0) } else { (0.0, 1.0) };
    }
    let mut bytes = Vec::with_capacity(values.len() * 3);
    for &l in &logs {
        let q = if l.is_finite() { (1.0 + (l - lo) / (hi - lo) * 65534.0).round() as u16 } else { 0 };
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    let turn = std::f64::consts::TAU;
    for v in values {
        let a = v.arg();
        let q = if a.is_finite() { ((a / turn * 256.0).round() as i64).rem_euclid(256) as u8 } else { 0 };
        bytes.push(q);
    }
    (bytes, lo, hi)
}

/// Standard base64 with padding, for the packed planes: live/mod.rs encodes floats only
/// (`b64_f32`, `b64_f64`), and these are 16- and 8-bit integers.
fn b64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let at = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let n = (at(0) << 16) | (at(1) << 8) | at(2);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}
