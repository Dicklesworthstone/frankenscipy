//! Ops for the site's "Checked against SciPy" chapter.
//!
//! - `proof.scaled_bessel`: the eight cases of `diff_special_scaled_bessel.rs`, evaluated the way
//!   that test's `eval_case` evaluates them, so the page can rerun the test's comparison.
//! - `proof.battery`: a battery of special functions and two distributions over grids the page
//!   took from the SciPy recording, timed one function at a time.

use std::time::Instant;

use fsci_runtime::RuntimeMode;
use fsci_special::SpecialTensor;
use fsci_special::types::Complex64;
use fsci_stats::ContinuousDistribution;
use serde_json::{Value, json};

use crate::num::{as_f64, num, nums, s, vec};

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        "scaled_bessel" => scaled_bessel(req),
        "battery" => battery(req),
        _ => Err(format!("unknown proof op {name:?}")),
    }
}

/// `{cases: [{function, order, z_re, z_im}]}` → `{values: [{re, im} | {error}]}`, as
/// `diff_special_scaled_bessel.rs::eval_case` computes them: a real argument when `z_im == 0`.
fn scaled_bessel(req: &Value) -> Result<Value, String> {
    let cases = req.get("cases").and_then(Value::as_array).ok_or("cases must be an array")?;
    if cases.len() > 64 {
        return Err("at most 64 cases".into());
    }
    let mut out = Vec::with_capacity(cases.len());
    for (i, case) in cases.iter().enumerate() {
        let function = s(case, "function")?;
        let field = |k: &str| case.get(k).and_then(as_f64).ok_or_else(|| format!("cases[{i}].{k} must be a number"));
        let order = SpecialTensor::RealScalar(field("order")?);
        let (re, im) = (field("z_re")?, field("z_im")?);
        let z = if im == 0.0 {
            SpecialTensor::RealScalar(re)
        } else {
            SpecialTensor::ComplexScalar(Complex64::new(re, im))
        };
        let result = match function {
            "jve" => fsci_special::jve(&order, &z, RuntimeMode::Strict),
            "yve" => fsci_special::yve(&order, &z, RuntimeMode::Strict),
            "hankel1e" => fsci_special::hankel1e(&order, &z, RuntimeMode::Strict),
            "hankel2e" => fsci_special::hankel2e(&order, &z, RuntimeMode::Strict),
            other => return Err(format!("cases[{i}]: unknown function {other:?}")),
        };
        out.push(match result {
            Ok(SpecialTensor::RealScalar(v)) => json!({ "re": num(v), "im": num(0.0) }),
            Ok(SpecialTensor::ComplexScalar(v)) => json!({ "re": num(v.re), "im": num(v.im) }),
            Ok(other) => json!({ "error": format!("unexpected output {other:?}") }),
            Err(e) => json!({ "error": e.to_string() }),
        });
    }
    Ok(json!({ "values": out }))
}

type Unary = fn(&SpecialTensor, RuntimeMode) -> fsci_special::SpecialResult;

/// The special functions the battery may name: SciPy's name → fsci's tensor function.
fn special(name: &str) -> Option<Unary> {
    Some(match name {
        "gamma" => fsci_special::gamma,
        "gammaln" => fsci_special::gammaln,
        "digamma" => fsci_special::digamma,
        "erf" => fsci_special::erf,
        "erfc" => fsci_special::erfc,
        "erfcx" => fsci_special::erfcx,
        "ndtri" => fsci_special::ndtri,
        "j0" => fsci_special::j0,
        "y0" => fsci_special::y0,
        "i0" => fsci_special::i0,
        "k0" => fsci_special::k0,
        "expit" => fsci_special::expit,
        "ellipk" => fsci_special::ellipk,
        "spence" => fsci_special::spence,
        _ => return None,
    })
}

/// One pass of a battery row over its grid.
fn evaluate(name: &str, xs: &[f64]) -> Result<Vec<f64>, String> {
    if let Some(f) = special(name) {
        return match f(&SpecialTensor::RealVec(xs.to_vec()), RuntimeMode::Strict) {
            Ok(SpecialTensor::RealVec(v)) => Ok(v),
            Ok(other) => Err(format!("{name} returned {other:?}")),
            Err(e) => Err(format!("{name}: {e}")),
        };
    }
    match name {
        // scipy.stats.t.cdf(x, 5)
        "t_cdf" => {
            let d = fsci_stats::StudentT::new(5.0);
            Ok(xs.iter().map(|&x| d.cdf(x)).collect())
        }
        // scipy.stats.beta.ppf(q, 2, 5)
        "beta_ppf" => {
            let d = fsci_stats::BetaDist::new(2.0, 5.0);
            Ok(xs.iter().map(|&q| d.ppf(q)).collect())
        }
        other => Err(format!("unknown battery function {other:?}")),
    }
}

/// A browser coarsens its clock (to 0.1 ms without cross-origin isolation), so each row is timed
/// over repeated passes until this much time has gone by; one pass rarely lasts that long.
const TIMED_US: f64 = 2000.0;
const MAX_PASSES: u32 = 400;

/// `{rows: [{fn, xs}]}` → `{rows: [{fn, values, us, passes}]}`. `values` are the first pass's;
/// `us` is the mean microseconds of one pass, measured inside the engine.
fn battery(req: &Value) -> Result<Value, String> {
    let rows = req.get("rows").and_then(Value::as_array).ok_or("rows must be an array")?;
    if rows.len() > 32 {
        return Err("at most 32 rows".into());
    }
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let name = s(row, "fn")?;
        let xs = vec(row, "xs", 4096)?;
        let start = Instant::now();
        let values = evaluate(name, &xs)?;
        let mut passes = 1u32;
        while start.elapsed().as_secs_f64() * 1e6 < TIMED_US && passes < MAX_PASSES {
            std::hint::black_box(evaluate(name, std::hint::black_box(&xs))?);
            passes += 1;
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(passes);
        out.push(json!({ "fn": name, "values": nums(&values), "us": num(us), "passes": passes }));
    }
    Ok(json!({ "rows": out }))
}
