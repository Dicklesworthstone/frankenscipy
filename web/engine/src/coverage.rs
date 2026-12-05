//! Ops for the site's "surface" chapter (feature `coverage`).
//!
//! `coverage.rosetta`: one of the everyday SciPy calls the Rosetta figure shows, run through the
//! FrankenSciPy call that replaces it. The page sends the inputs it took from the SciPy recording,
//! and the reply lists the outputs in the order the recording lists SciPy's, so the two compare
//! value by value.

use fsci_runtime::RuntimeMode;
use fsci_special::SpecialTensor;
use serde_json::{Value, json};

use crate::num::{f, matrix, nums, s, vec};

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        "rosetta" => rosetta(req),
        _ => Err(format!("unknown coverage op {name:?}")),
    }
}

fn output(name: &str, values: &[f64]) -> Value {
    json!({ "name": name, "values": nums(values) })
}
fn count(name: &str, value: usize) -> Value {
    json!({ "name": name, "values": [value], "count": true })
}

/// `{example, inputs}` → `{outputs: [{name, values, count?}]}`.
fn rosetta(req: &Value) -> Result<Value, String> {
    let example = s(req, "example")?;
    let inputs = req.get("inputs").ok_or("inputs are required")?;
    let outputs = match example {
        // scipy.linalg.solve(a, b)
        "solve" => {
            let a = matrix(inputs, "a", 16)?;
            let b = vec(inputs, "b", 16)?;
            let r = fsci_linalg::solve(&a, &b, fsci_linalg::SolveOptions::default()).map_err(|e| format!("solve: {e:?}"))?;
            vec![output("x", &r.x)]
        }
        // scipy.stats.ttest_ind(a, b, equal_var=False)
        "welch" => {
            let a = vec(inputs, "a", 256)?;
            let b = vec(inputs, "b", 256)?;
            if a.len() < 2 || b.len() < 2 {
                return Err("each sample needs at least two values".into());
            }
            let r = fsci_stats::ttest_ind_welch(&a, &b);
            vec![output("statistic", &[r.statistic]), output("pvalue", &[r.pvalue]), output("df", &[r.df])]
        }
        // scipy.optimize.minimize(rosen, x0, method="BFGS")
        "bfgs" => {
            let x0 = vec(inputs, "x0", 8)?;
            if x0.len() < 2 {
                return Err("x0 needs at least two values".into());
            }
            let r = fsci_opt::minimize(
                fsci_opt::rosen,
                &x0,
                fsci_opt::MinimizeOptions { method: Some(fsci_opt::OptimizeMethod::Bfgs), ..Default::default() },
            )
            .map_err(|e| format!("minimize: {e:?}"))?;
            vec![output("x", &r.x), output("fun", &[r.fun.unwrap_or(f64::NAN)]), count("nit", r.nit), count("nfev", r.nfev)]
        }
        // scipy.integrate.quad(lambda t: 1 / sqrt(t), a, b)
        "quad" => {
            let (a, b) = (f(inputs, "a")?, f(inputs, "b")?);
            let r = fsci_integrate::quad(|t: f64| 1.0 / t.sqrt(), a, b, fsci_integrate::QuadOptions::default())
                .map_err(|e| format!("quad: {e:?}"))?;
            vec![output("integral", &[r.integral]), output("abserr", &[r.error]), count("neval", r.neval)]
        }
        // scipy.fft.rfft(x)
        "rfft" => {
            let x = vec(inputs, "x", 4096)?;
            let spec = fsci_fft::rfft(&x, &fsci_fft::FftOptions::default()).map_err(|e| format!("rfft: {e:?}"))?;
            let re: Vec<f64> = spec.iter().map(|c| c.0).collect();
            let im: Vec<f64> = spec.iter().map(|c| c.1).collect();
            vec![output("re", &re), output("im", &im)]
        }
        // b, a = scipy.signal.butter(4, 0.2); scipy.signal.filtfilt(b, a, x)
        "filtfilt" => {
            let x = vec(inputs, "x", 4096)?;
            let ba = fsci_signal::butter(4, &[0.2], fsci_signal::FilterType::Lowpass).map_err(|e| format!("butter: {e:?}"))?;
            let y = fsci_signal::filtfilt(&ba.b, &ba.a, &x).map_err(|e| format!("filtfilt: {e:?}"))?;
            vec![output("b", &ba.b), output("a", &ba.a), output("y", &y)]
        }
        // scipy.interpolate.CubicSpline(x, y)(xq), not-a-knot ends as SciPy's default
        "spline" => {
            let x = vec(inputs, "x", 512)?;
            let y = vec(inputs, "y", 512)?;
            let xq = vec(inputs, "xq", 4096)?;
            let sp = fsci_interpolate::CubicSplineStandalone::new(&x, &y, fsci_interpolate::SplineBc::NotAKnot)
                .map_err(|e| format!("CubicSpline: {e:?}"))?;
            let out: Vec<f64> = xq.iter().map(|&t| sp.eval(t)).collect();
            vec![output("s(xq)", &out)]
        }
        // scipy.special.ellipk(m)
        "ellipk" => {
            let m = vec(inputs, "m", 4096)?;
            let k = match fsci_special::ellipk(&SpecialTensor::RealVec(m), RuntimeMode::Strict) {
                Ok(SpecialTensor::RealVec(v)) => v,
                Ok(other) => return Err(format!("ellipk returned {other:?}")),
                Err(e) => return Err(format!("ellipk: {e:?}")),
            };
            vec![output("K(m)", &k)]
        }
        other => return Err(format!("unknown example {other:?}")),
    };
    Ok(json!({ "outputs": outputs }))
}
