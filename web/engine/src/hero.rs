//! The hero's ridges: one family of curves, each ridge one parameter value, every point computed
//! by the crate that owns the function. The x grid comes from the page, which took it from the
//! recorded SciPy run, so both sides evaluate exactly the same inputs.

use fsci_runtime::RuntimeMode;
use fsci_special::SpecialTensor;
use fsci_stats::ContinuousDistribution;
use serde_json::{Value, json};

use crate::num::{nums, rows, s, vec};

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        "ridges" => ridges(req),
        "flow" => flow(req),
        _ => Err(format!("unknown hero op {name:?}")),
    }
}

/// `{ridges, frames, xs}` → `{frames}`: `frames[f][k][j]` is J of order `k + f / frames` at `xs[j]`,
/// so ridge k drifts from order k toward order k + 1 as the frames advance, and frame `frames`
/// would equal frame 0 moved forward by one ridge. The page animates through them; at frame 0 the
/// orders are the integers SciPy's recording holds. Values are rounded to four decimals, which is
/// finer than a pixel on the page and keeps the reply small; the comparison never uses them.
fn flow(req: &Value) -> Result<Value, String> {
    let ridges = crate::num::u(req, "ridges", 32)?;
    let frames = crate::num::u(req, "frames", 32)?;
    let xs = vec(req, "xs", 400)?;
    if ridges == 0 || frames == 0 {
        return Err("ridges and frames must be positive".into());
    }
    let x = SpecialTensor::RealVec(xs);
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut frame = Vec::with_capacity(ridges);
        for k in 0..ridges {
            let v = k as f64 + f as f64 / frames as f64;
            let row = match fsci_special::jv(&SpecialTensor::RealScalar(v), &x, RuntimeMode::Strict) {
                Ok(SpecialTensor::RealVec(r)) => r,
                Ok(other) => return Err(format!("jv returned {other:?}")),
                Err(e) => return Err(format!("jv({v}): {e:?}")),
            };
            frame.push(Value::Array(
                row.iter()
                    .map(|&y| if y.is_finite() { json!((y * 1e4).round() / 1e4) } else { json!(0.0) })
                    .collect(),
            ));
        }
        out.push(Value::Array(frame));
    }
    Ok(json!({ "frames": out, "evals": ridges * frames * out.first().and_then(Value::as_array).and_then(|r| r.first()).and_then(Value::as_array).map_or(0, Vec::len) }))
}

/// `{family, params, xs}` → `{rows, xs, evals}`: `rows[i][j]` is the family's function at
/// `params[i]`, `xs[j]`. Butterworth responses come back on freqz's own grid, returned as `xs`.
fn ridges(req: &Value) -> Result<Value, String> {
    let family = s(req, "family")?;
    let params = vec(req, "params", 64)?;
    let xs = vec(req, "xs", 2048)?;
    let (out, grid): (Vec<Vec<f64>>, Vec<f64>) = match family {
        // scipy.special.jv(v, x)
        "jv" => {
            let x = SpecialTensor::RealVec(xs.clone());
            let out = params
                .iter()
                .map(|&v| match fsci_special::jv(&SpecialTensor::RealScalar(v), &x, RuntimeMode::Strict) {
                    Ok(SpecialTensor::RealVec(r)) => Ok(r),
                    Ok(other) => Err(format!("jv returned {other:?}")),
                    Err(e) => Err(format!("jv({v}): {e:?}")),
                })
                .collect::<Result<_, _>>()?;
            (out, xs)
        }
        // scipy.special.eval_legendre(n, x) with an integer n
        "legendre" => {
            let out = params
                .iter()
                .map(|&n| {
                    let n = n as u32;
                    xs.iter().map(|&x| fsci_special::eval_legendre(n, x)).collect()
                })
                .collect();
            (out, xs)
        }
        // scipy.stats.gamma.pdf(x, a)
        "gamma" => {
            let out = params
                .iter()
                .map(|&a| {
                    let d = fsci_stats::GammaDist::new(a, 1.0);
                    xs.iter().map(|&x| d.pdf(x)).collect()
                })
                .collect();
            (out, xs)
        }
        // z, p, k = scipy.signal.buttap(N); b, a = scipy.signal.zpk2tf(z, p, k)
        // w, h = scipy.signal.freqs(b, a, worN=xs); |h|
        "butter" => {
            let mut out = Vec::new();
            for &order in &params {
                let (zeros, poles, gain) =
                    fsci_signal::buttap(order as u32).map_err(|e| format!("buttap({order}): {e:?}"))?;
                let zpk = fsci_signal::ZpkCoeffs {
                    zeros_re: zeros.iter().map(|z| z.0).collect(),
                    zeros_im: zeros.iter().map(|z| z.1).collect(),
                    poles_re: poles.iter().map(|p| p.0).collect(),
                    poles_im: poles.iter().map(|p| p.1).collect(),
                    gain,
                };
                let ba = fsci_signal::zpk2tf(&zpk);
                let r = fsci_signal::freqs(&ba.b, &ba.a, &xs).map_err(|e| format!("freqs: {e:?}"))?;
                out.push(r.h_mag);
            }
            (out, xs)
        }
        other => return Err(format!("unknown family {other:?}")),
    };
    let evals: usize = out.iter().map(Vec::len).sum();
    Ok(json!({ "rows": rows(&out), "xs": nums(&grid), "evals": evals }))
}
