//! Ops for the "Safe to embed" chapter.
//!
//! - `safety.modes`: hostile inputs through `solve_with_audit` in Strict and in Hardened mode,
//!   each with the error it returned and the audit events it recorded.
//! - `safety.audit`: a short session of audited calls, its ledger as JSON lines, and the input
//!   fingerprint of the solve, so the page can show a one-bit edit changing it.
//! - `safety.bits`: a fixed battery whose results the page compares with the same engine compiled
//!   natively for the machine that built the site (tools/rec_safety.py records that run).

use fsci_fft::{FftOptions, rfft, rfft_with_audit};
use fsci_integrate::{SolveIvpOptions, SolverKind, solve_ivp};
use fsci_linalg::{LinalgError, SolveOptions, det_with_audit, solve_with_audit, solve_with_casp};
use fsci_runtime::{AuditAction, AuditLedger, RuntimeMode, SolverPortfolio, SyncSharedAuditLedger};
use fsci_special::{SpecialTensor, gamma_with_audit};
use fsci_stats::{BetaDist, ContinuousDistribution, Normal};
use serde_json::{Value, json};

use crate::num::{b_or, matrix, num, nums, vec};

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        "modes" => modes(req),
        "audit" => audit(req),
        "bits" => Ok(bits()),
        _ => Err(format!("unknown safety op {name:?}")),
    }
}

fn mode_name(mode: RuntimeMode) -> &'static str {
    match mode {
        RuntimeMode::Strict => "strict",
        RuntimeMode::Hardened => "hardened",
    }
}

/// The variant of an error, as its Debug form starts: `ConditionTooHigh`, `ExpectedSquareMatrix`.
fn variant(e: &LinalgError) -> String {
    let debug = format!("{e:?}");
    debug.split([' ', '{', '(']).next().unwrap_or("").to_string()
}

fn events(ledger: &SyncSharedAuditLedger) -> Vec<Value> {
    let guard = match ledger.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .entries()
        .iter()
        .map(|e| serde_json::to_value(e).unwrap_or(Value::Null))
        .collect()
}

fn reasons(ledger: &SyncSharedAuditLedger) -> Vec<String> {
    let guard = match ledger.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .entries()
        .iter()
        .filter_map(|e| match &e.action {
            AuditAction::FailClosed { reason } => Some(reason.clone()),
            _ => None,
        })
        .collect()
}

fn hilbert(n: usize) -> Vec<Vec<f64>> {
    (0..n).map(|i| (0..n).map(|j| 1.0 / (i + j + 1) as f64).collect()).collect()
}

/// One audited solve in one mode: what came back and what the ledger recorded.
fn audited(a: &[Vec<f64>], b: &[f64], mode: RuntimeMode, check_finite: bool) -> Value {
    let ledger = AuditLedger::shared();
    let mut portfolio = SolverPortfolio::new(mode, 16);
    let options = SolveOptions { mode, check_finite, ..SolveOptions::default() };
    let result = solve_with_audit(a, b, options, &mut portfolio, &ledger);
    let kinds: Vec<Value> = events(&ledger)
        .iter()
        .map(|e| e.get("action").and_then(|a| a.get("kind")).cloned().unwrap_or(Value::Null))
        .collect();
    let base = json!({
        "mode": mode_name(mode),
        "events": kinds,
        "fail_closed": reasons(&ledger),
    });
    let Value::Object(mut out) = base else { return base };
    match result {
        Ok(r) => {
            out.insert("ok".into(), json!(true));
            out.insert("x".into(), nums(&r.x[..r.x.len().min(4)]));
            out.insert("n".into(), json!(r.x.len()));
            out.insert("finite".into(), json!(r.x.iter().all(|v| v.is_finite())));
            out.insert("backward_error".into(), r.backward_error.map_or(Value::Null, num));
            out.insert(
                "warning".into(),
                match r.warning {
                    Some(fsci_linalg::LinalgWarning::IllConditioned { reciprocal_condition }) => {
                        json!({ "kind": "IllConditioned", "rcond": num(reciprocal_condition) })
                    }
                    None => Value::Null,
                },
            );
            out.insert(
                "action".into(),
                r.certificate.as_ref().map_or(Value::Null, |c| json!(format!("{:?}", c.action))),
            );
            out.insert(
                "rcond".into(),
                r.certificate.as_ref().map_or(Value::Null, |c| num(c.rcond_estimate)),
            );
        }
        Err(e) => {
            out.insert("ok".into(), json!(false));
            out.insert("error".into(), json!(variant(&e)));
            out.insert("message".into(), json!(e.to_string()));
        }
    }
    Value::Object(out)
}

/// `{check_finite}` → `{cases: [{id, strict, hardened}]}`.
fn modes(req: &Value) -> Result<Value, String> {
    let check_finite = b_or(req, "check_finite", true);
    let mut nan = vec![vec![4.0, 1.0, 0.0], vec![1.0, 3.0, 1.0], vec![0.0, 1.0, 2.0]];
    nan[1][1] = f64::NAN;
    let rect: Vec<Vec<f64>> = (0..10).map(|i| (0..11).map(|j| if i == j { 2.0 } else { 0.1 }).collect()).collect();
    let h = hilbert(12);
    let hb: Vec<f64> = h.iter().map(|r| r.iter().sum()).collect();
    let square = vec![vec![2.0, 1.0, 0.0, 0.0], vec![1.0, 2.0, 1.0, 0.0], vec![0.0, 1.0, 2.0, 1.0], vec![0.0, 0.0, 1.0, 2.0]];
    let ragged = vec![vec![2.0, 1.0, 0.0], vec![1.0, 2.0], vec![0.0, 1.0, 2.0]];
    let cases: Vec<(&str, Vec<Vec<f64>>, Vec<f64>)> = vec![
        ("nan", nan, vec![1.0, 2.0, 3.0]),
        ("rect", rect, vec![1.0; 10]),
        ("hilbert", h, hb),
        ("rhs", square, vec![1.0, 2.0, 3.0]),
        ("ragged", ragged, vec![1.0, 1.0, 1.0]),
    ];
    let out: Vec<Value> = cases
        .iter()
        .map(|(id, a, b)| {
            json!({
                "id": id,
                "strict": audited(a, b, RuntimeMode::Strict, check_finite),
                "hardened": audited(a, b, RuntimeMode::Hardened, check_finite),
            })
        })
        .collect();
    Ok(json!({ "check_finite": check_finite, "cases": out, "hardened_max_dim": fsci_runtime::HARDENED_MAX_DIM }))
}

/// `{a, b}` → the ledger of a short session (a solve of `a`·x = `b`, the determinant of `a`, the
/// gamma function at a pole in Hardened mode, an FFT of a non-finite signal) and the solve's
/// input fingerprint.
fn audit(req: &Value) -> Result<Value, String> {
    let a = matrix(req, "a", 8)?;
    let b = vec(req, "b", 8)?;
    let ledger = AuditLedger::shared();
    // How many events each call added, so the page can label every line with its call.
    let mut per_call = Vec::new();
    let mut mark = |ledger: &SyncSharedAuditLedger| {
        let before: usize = per_call.iter().sum();
        let now = events(ledger).len();
        per_call.push(now - before);
    };
    let mut portfolio = SolverPortfolio::new(RuntimeMode::Strict, 16);
    let solved = solve_with_audit(&a, &b, SolveOptions::default(), &mut portfolio, &ledger);
    mark(&ledger);
    let fingerprint = {
        let all = events(&ledger);
        all.first()
            .and_then(|e| e.get("input_fingerprint"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let det = det_with_audit(&a, RuntimeMode::Strict, true, &ledger);
    mark(&ledger);
    let pole = gamma_with_audit(&SpecialTensor::RealScalar(-2.0), RuntimeMode::Hardened, &ledger);
    mark(&ledger);
    // SciPy's FFTs skip the finiteness scan by default, and so do fsci's; this call asks for it.
    let fft_options = FftOptions { check_finite: true, ..FftOptions::default() };
    let fft = rfft_with_audit(&[1.0, f64::INFINITY, 0.5, -1.0], &fft_options, &ledger);
    mark(&ledger);
    Ok(json!({
        "fingerprint": fingerprint,
        "x": solved.as_ref().map(|r| nums(&r.x)).unwrap_or(Value::Null),
        "solve_error": solved.as_ref().err().map(|e| e.to_string()),
        "det": det.as_ref().map(|d| num(*d)).unwrap_or(Value::Null),
        "gamma_error": pole.as_ref().err().map(|e| e.to_string()),
        "fft_error": fft.as_ref().err().map(|e| e.to_string()),
        "per_call": per_call,
        "events": events(&ledger),
    }))
}

/// One row of the cross-platform battery: a name, the crate, and its results as doubles (and,
/// for a solve, the portfolio's state digest).
fn row(id: &str, label: &str, krate: &str, values: &[f64], digest: Option<String>) -> Value {
    json!({ "id": id, "label": label, "crate": krate, "values": nums(values), "digest": digest })
}

fn tensor(r: fsci_special::SpecialResult) -> Vec<f64> {
    match r {
        Ok(SpecialTensor::RealVec(v)) => v,
        Ok(SpecialTensor::RealScalar(v)) => vec![v],
        _ => vec![f64::NAN],
    }
}

/// A fixed battery, the same on every run. Nothing here reads a clock or a random source.
fn bits() -> Value {
    let mut rows = Vec::new();
    let strict = RuntimeMode::Strict;

    // A general 6×6 system through CASP: the solution, the decision and the portfolio's digest.
    let a: Vec<Vec<f64>> = (0..6)
        .map(|i| (0..6).map(|j| if i == j { 4.0 + i as f64 } else { 1.0 / (1.0 + (i as f64 - 2.0 * j as f64).abs()) }).collect())
        .collect();
    let b: Vec<f64> = (0..6).map(|i| 1.0 + i as f64 * 0.5).collect();
    let mut portfolio = SolverPortfolio::new(strict, 16);
    match solve_with_casp(&a, &b, SolveOptions::default(), &mut portfolio) {
        Ok(r) => {
            let mut values = r.x.clone();
            let mut digest = None;
            if let Some(c) = &r.certificate {
                values.push(c.rcond_estimate);
                values.extend(&c.posterior);
                values.extend(&c.expected_losses);
                digest = Some(c.decision.state_digest.clone());
            }
            values.push(r.backward_error.unwrap_or(f64::NAN));
            rows.push(row("casp", "A 6×6 solve: x, rcond, posterior, expected losses, backward error", "fsci-linalg", &values, digest));
        }
        Err(e) => rows.push(row("casp", &format!("A 6×6 solve failed: {e}"), "fsci-linalg", &[], None)),
    }

    // An ill-conditioned symmetric solve: Hilbert 8×8 with b = H·1.
    let h = hilbert(8);
    let hb: Vec<f64> = h.iter().map(|r| r.iter().sum()).collect();
    let mut portfolio = SolverPortfolio::new(strict, 16);
    match solve_with_casp(&h, &hb, SolveOptions::default(), &mut portfolio) {
        Ok(r) => {
            let digest = r.certificate.as_ref().map(|c| c.decision.state_digest.clone());
            rows.push(row("hilbert", "Hilbert 8×8 solve: x", "fsci-linalg", &r.x, digest));
        }
        Err(e) => rows.push(row("hilbert", &format!("Hilbert solve failed: {e}"), "fsci-linalg", &[], None)),
    }

    let xs = vec![0.5, 1.5, 4.5, 10.25, -1.5, 30.5, 170.5, 0.001];
    rows.push(row("gamma", "gamma at 8 points", "fsci-special", &tensor(fsci_special::gamma(&SpecialTensor::RealVec(xs.clone()), strict)), None));
    rows.push(row("gammaln", "gammaln at 8 points", "fsci-special", &tensor(fsci_special::gammaln(&SpecialTensor::RealVec(xs.iter().map(|x| x.abs()).collect()), strict)), None));
    let zs = vec![0.1, 1.0, 2.5, 7.3, 12.0, 25.0, 40.0, 99.5];
    rows.push(row("jv", "jv(2.5, x) at 8 points", "fsci-special", &tensor(fsci_special::jv(&SpecialTensor::RealScalar(2.5), &SpecialTensor::RealVec(zs), strict)), None));
    let es = vec![-3.0, -1.0, -0.25, 0.0, 0.1, 0.5, 1.5, 4.0];
    rows.push(row("erf", "erf at 8 points", "fsci-special", &tensor(fsci_special::erf(&SpecialTensor::RealVec(es), strict)), None));

    let qs = [1e-10, 0.01, 0.2, 0.5, 0.8, 0.975, 0.999];
    let normal = Normal::standard();
    let beta = BetaDist::new(2.0, 5.0);
    let mut ppf: Vec<f64> = qs.iter().map(|&q| normal.ppf(q)).collect();
    ppf.extend(qs.iter().map(|&q| beta.ppf(q)));
    rows.push(row("ppf", "Normal and Beta(2, 5) quantiles", "fsci-stats", &ppf, None));

    // Robertson's stiff chemistry with LSODA: the final state and the work counts.
    let mut f = |_t: f64, y: &[f64]| -> Vec<f64> {
        vec![
            -0.04 * y[0] + 1.0e4 * y[1] * y[2],
            0.04 * y[0] - 1.0e4 * y[1] * y[2] - 3.0e7 * y[1] * y[1],
            3.0e7 * y[1] * y[1],
        ]
    };
    let y0 = [1.0, 0.0, 0.0];
    let options = SolveIvpOptions { t_span: (0.0, 4.0e10), y0: &y0, method: SolverKind::Lsoda, ..Default::default() };
    match solve_ivp(&mut f, &options) {
        Ok(sol) => {
            let mut values = sol.y.last().cloned().unwrap_or_default();
            values.push(sol.t.len() as f64);
            values.push(sol.nfev as f64);
            rows.push(row("lsoda", "LSODA on Robertson’s problem: final y, steps, evaluations", "fsci-integrate", &values, None));
        }
        Err(e) => rows.push(row("lsoda", &format!("LSODA failed: {e:?}"), "fsci-integrate", &[], None)),
    }

    // A 64-sample signal through the real FFT: every bin's real and imaginary parts.
    let signal: Vec<f64> = (0..64).map(|k| ((k * k) % 17) as f64 / 17.0 - 0.5 + if k % 5 == 0 { 0.75 } else { 0.0 }).collect();
    match rfft(&signal, &FftOptions::default()) {
        Ok(spec) => {
            let values: Vec<f64> = spec.iter().flat_map(|&(re, im)| [re, im]).collect();
            rows.push(row("rfft", "rfft of 64 samples: 33 complex bins", "fsci-fft", &values, None));
        }
        Err(e) => rows.push(row("rfft", &format!("rfft failed: {e:?}"), "fsci-fft", &[], None)),
    }

    json!({ "rows": rows })
}
