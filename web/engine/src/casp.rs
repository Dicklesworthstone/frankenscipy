//! Ops for the CASP chapter: a dense solve with its certificate and audit events, the decision
//! surface of a fresh portfolio, the portfolio learning from recorded outcomes, and replaying a
//! certificate against snapshots of the portfolio, honest and tampered.
//!
//! Every matrix is built here from a seed, so the page and anyone reading this file can rebuild
//! it; everything numerical is fsci-linalg and fsci-runtime.

use fsci_linalg::{LinalgError, SolveCertificate, SolveOptions, replay_decision, solve_with_audit};
use fsci_runtime::{
    AttemptOutcome, AuditLedger, RuntimeMode, SolverAction, SolverPortfolio, StructuralEvidence,
};
use serde_json::{Value, json};

use crate::num::{f_or, num, nums, rows, s, u};

pub fn handle(name: &str, req: &Value) -> Result<Value, String> {
    match name {
        "solve" => solve(req),
        "landscape" => landscape(req),
        "learn" => learn(req),
        "replay" => replay(req),
        _ => Err(format!("unknown casp op {name:?}")),
    }
}

/* ---------- Matrices ---------- */

/// A small, seeded generator (SplitMix64), so every matrix on the page can be rebuilt exactly.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform on [-1, 1).
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// An n×n orthogonal matrix: the Q of fsci-linalg's QR of a random matrix.
fn orthogonal(n: usize, rng: &mut Rng) -> Result<Vec<Vec<f64>>, String> {
    let g: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| rng.uniform()).collect()).collect();
    fsci_linalg::qr(&g, fsci_linalg::DecompOptions::default())
        .map(|r| r.q)
        .map_err(|e| format!("qr: {e:?}"))
}

/// The matrix a family names, and one sentence on what it is.
fn build(family: &str, n: usize, kappa: f64, seed: u64) -> Result<(Vec<Vec<f64>>, String), String> {
    let mut rng = Rng(seed);
    let mut a = vec![vec![0.0; n]; n];
    let note = match family {
        "random" => {
            for row in &mut a {
                for v in row.iter_mut() {
                    *v = rng.uniform();
                }
            }
            "Entries drawn uniformly from [−1, 1).".to_string()
        }
        "hilbert" => {
            for (i, row) in a.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = 1.0 / (i + j + 1) as f64;
                }
            }
            "H[i][j] = 1/(i + j + 1): symmetric, positive definite and famously ill-conditioned.".to_string()
        }
        "randsvd" => {
            // Higham's randsvd, mode 3: singular values geometric from 1 down to 1/κ.
            let u = orthogonal(n, &mut rng)?;
            let v = orthogonal(n, &mut rng)?;
            let sigma: Vec<f64> = (0..n)
                .map(|k| if n == 1 { 1.0 } else { kappa.powf(-(k as f64) / (n - 1) as f64) })
                .collect();
            for i in 0..n {
                for j in 0..n {
                    a[i][j] = (0..n).map(|k| u[i][k] * sigma[k] * v[j][k]).sum();
                }
            }
            format!("U·Σ·Vᵀ with random orthogonal U and V and singular values from 1 down to 1/κ, so κ₂ = {}.", fmt_e(kappa))
        }
        "wilkinson" => {
            // 1 on the diagonal, −1 below it, 1 down the last column: partial pivoting's worst case.
            for i in 0..n {
                for j in 0..n {
                    a[i][j] = if i == j || j == n - 1 {
                        1.0
                    } else if i > j {
                        -1.0
                    } else {
                        0.0
                    };
                }
            }
            format!(
                "Wilkinson’s matrix: LU with partial pivoting doubles the last column at every step, to 2{} by the end, while the matrix itself stays well conditioned.",
                superscript(n - 1)
            )
        }
        "triangular" => {
            for i in 0..n {
                for j in i..n {
                    a[i][j] = if i == j { 1.0 + 0.5 * rng.uniform() } else { rng.uniform() };
                }
            }
            "Upper triangular, random above the diagonal.".to_string()
        }
        "diagonal" => {
            for (i, row) in a.iter_mut().enumerate() {
                row[i] = if n == 1 { 1.0 } else { kappa.powf(-(i as f64) / (n - 1) as f64) };
            }
            format!("Diagonal entries from 1 down to 1/κ, so the exact reciprocal condition number is {}.", fmt_e(1.0 / kappa))
        }
        "singular" => {
            for row in &mut a {
                for v in row.iter_mut() {
                    *v = rng.uniform();
                }
            }
            // The last row repeats the one before it to about fifteen digits.
            for j in 0..n {
                a[n - 1][j] = a[n - 2][j] * (1.0 + 1e-15 * rng.uniform());
            }
            "Random, except that the last two rows agree to about fifteen digits.".to_string()
        }
        other => return Err(format!("unknown matrix family {other:?}")),
    };
    Ok((a, note))
}

fn superscript(n: usize) -> String {
    n.to_string().chars().map(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().nth(c as usize - '0' as usize).unwrap_or(c)).collect()
}

/// 1e10 as "10¹⁰", 3.16e11 as "3.16 × 10¹¹".
fn fmt_e(x: f64) -> String {
    let sup = |e: i32| -> String {
        let digits: String = e.unsigned_abs().to_string().chars().map(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().nth(c as usize - '0' as usize).unwrap_or(c)).collect();
        if e < 0 { format!("⁻{digits}") } else { digits }
    };
    let e = x.log10().floor() as i32;
    let m = x / 10f64.powi(e);
    if (m - 1.0).abs() < 1e-9 { format!("10{}", sup(e)) } else { format!("{m:.2} × 10{}", sup(e)) }
}

fn mode_of(req: &Value) -> RuntimeMode {
    match req.get("mode").and_then(Value::as_str) {
        Some("hardened") => RuntimeMode::Hardened,
        _ => RuntimeMode::Strict,
    }
}

fn structure_of(name: &str) -> Result<StructuralEvidence, String> {
    Ok(match name {
        "general" => StructuralEvidence::General,
        "symmetric" => StructuralEvidence::Symmetric,
        "triangular" => StructuralEvidence::Triangular,
        "diagonal" => StructuralEvidence::Diagonal,
        other => return Err(format!("unknown structure {other:?}")),
    })
}

/// The matrix a request names, with b = A·1 so the exact solution is all ones.
fn system(req: &Value) -> Result<(Vec<Vec<f64>>, Vec<f64>, String), String> {
    let family = s(req, "family")?;
    let n = u(req, "n", 64)?;
    if n < 2 {
        return Err("n must be at least 2".into());
    }
    let kappa = f_or(req, "kappa", 1e8);
    if !(kappa.is_finite() && (1.0..=1e18).contains(&kappa)) {
        return Err("kappa must lie between 1 and 1e18".into());
    }
    let seed = u(req, "seed", u32::MAX as usize)? as u64;
    let (a, note) = build(family, n, kappa, seed)?;
    let b = a.iter().map(|r| r.iter().sum()).collect();
    Ok((a, b, note))
}

/// The certificate's fields as the page reads them.
fn certificate(c: &SolveCertificate) -> Value {
    json!({
        "action": format!("{:?}", c.action),
        "rcond_estimate": num(c.rcond_estimate),
        "structural_evidence": format!("{:?}", c.structural_evidence),
        "posterior": nums(&c.posterior),
        "expected_losses": nums(&c.expected_losses),
        "chosen_expected_loss": num(c.chosen_expected_loss),
        "fallback_active": c.fallback_active,
        "decision": {
            "action": format!("{:?}", c.decision.action),
            "first_attempt": c.decision.first_attempt.map(|a| format!("{a:?}")),
            "scipy_route_first": c.decision.scipy_route_first,
            "state_digest": c.decision.state_digest,
        },
        "accuracy": c.accuracy.as_ref().map(|a| json!({
            "componentwise_backward_error": num(a.componentwise_backward_error),
            "normwise_backward_error": num(a.normwise_backward_error),
            "forward_error_bound": a.forward_error_bound.map(num),
            "forward_bound_method": format!("{:?}", a.forward_bound_method),
        })),
    })
}

fn outcome_of(v: &Value) -> Result<AttemptOutcome, String> {
    match v.as_str() {
        Some("ok") => Ok(AttemptOutcome::Ok),
        Some("inaccurate") => Ok(AttemptOutcome::Inaccurate),
        Some("failed") => Ok(AttemptOutcome::Failed),
        _ => Err("an outcome is \"ok\", \"inaccurate\" or \"failed\"".into()),
    }
}

/* ---------- casp.solve ---------- */

/// `{family, n, kappa?, seed, mode}` → the matrix, the answer, its errors, the certificate, the
/// attempts the solve made and the audit events it recorded.
fn solve(req: &Value) -> Result<Value, String> {
    let (a, b, note) = system(req)?;
    let n = a.len();
    let mode = mode_of(req);
    let mut portfolio = SolverPortfolio::new(mode, 64);
    let ledger = AuditLedger::shared();
    let options = SolveOptions { mode, ..SolveOptions::default() };
    let result = solve_with_audit(&a, &b, options, &mut portfolio, &ledger);
    let audit: Vec<Value> = ledger
        .lock()
        .map(|l| l.entries().iter().filter_map(|e| serde_json::to_value(e).ok()).collect())
        .unwrap_or_default();
    let mut out = json!({ "n": n, "a": rows(&a), "note": note, "audit": audit, "mode": format!("{mode:?}") });
    match result {
        Ok(r) => {
            let forward = r.x.iter().map(|x| (x - 1.0).abs()).fold(0.0_f64, |m, d| if d.is_nan() { f64::NAN } else { m.max(d) });
            out["x"] = nums(&r.x);
            out["forward_error"] = num(forward);
            out["backward_error"] = r.backward_error.map_or(Value::Null, num);
            out["warning"] = r.warning.map_or(Value::Null, |w| json!(format!("{w:?}")));
            if let Some(c) = &r.certificate {
                out["certificate"] = certificate(c);
                out["certificate_json"] = serde_json::to_value(c).unwrap_or(Value::Null);
                // The certificate exactly as serde_json writes it, for the anatomy figure to show.
                out["certificate_text"] = serde_json::to_string_pretty(c).map_or(Value::Null, Value::String);
                // A fresh portfolio's failure tallies at this rcond are exactly the attempts made.
                let tallies = portfolio.failure_counts(c.rcond_estimate);
                // When LU failed, show by how much: a separate LU solve of the same system,
                // measured with the portfolio's normwise backward error.
                if tallies[SolverAction::DirectLU.index()][0] > 0.0 {
                    out["lu_backward_error"] = lu_backward_error(&a, &b).map_or(Value::Null, num);
                }
                out["attempts"] = Value::Array(
                    SolverAction::ALL
                        .iter()
                        .zip(tallies.iter())
                        .filter(|(_, t)| t[1] > 0.0)
                        .map(|(action, t)| json!({ "action": format!("{action:?}"), "trials": t[1], "failures": t[0] }))
                        .collect(),
                );
            }
        }
        Err(err) => {
            out["error"] = json!(format!("{err:?}"));
            if let LinalgError::ConditionTooHigh { rcond, threshold } = err {
                out["rejected"] = json!({ "rcond": num(rcond), "threshold": num(threshold) });
            }
        }
    }
    Ok(out)
}

/// ‖A·x − b‖₂ / (‖A‖_F·‖x‖₂ + ‖b‖₂) for x from fsci-linalg's own LU with partial pivoting, the
/// normwise backward error the portfolio tests each attempt against.
fn lu_backward_error(a: &[Vec<f64>], b: &[f64]) -> Option<f64> {
    let lu = fsci_linalg::lu_factor(a, fsci_linalg::DecompOptions::default()).ok()?;
    let x = fsci_linalg::lu_solve(&lu, b).ok()?.x;
    let norm2 = |v: &[f64]| v.iter().map(|t| t * t).sum::<f64>().sqrt();
    let residual: Vec<f64> = a.iter().zip(b).map(|(row, bi)| row.iter().zip(&x).map(|(aij, xj)| aij * xj).sum::<f64>() - bi).collect();
    let frob = a.iter().flatten().map(|t| t * t).sum::<f64>().sqrt();
    let denom = frob * norm2(&x) + norm2(b);
    let r = norm2(&residual);
    Some(if !r.is_finite() || !denom.is_finite() { f64::INFINITY } else if denom > 0.0 { r / denom } else { 0.0 })
}

/* ---------- casp.landscape ---------- */

/// `{structure, points}` → a fresh portfolio's posterior, expected losses and choice at rcond
/// from 1e-1 down to 1e-17, evenly spaced in log10.
fn landscape(req: &Value) -> Result<Value, String> {
    let structure = structure_of(s(req, "structure")?)?;
    let points = u(req, "points", 2001)?.max(2);
    let portfolio = SolverPortfolio::new(RuntimeMode::Strict, 64);
    let mut logs = Vec::with_capacity(points);
    let mut posterior = Vec::with_capacity(points);
    let mut losses = Vec::with_capacity(points);
    let mut chosen = Vec::with_capacity(points);
    for k in 0..points {
        let lg = -1.0 - 16.0 * k as f64 / (points - 1) as f64;
        let (action, p, l, _) = portfolio.select_action(10f64.powf(lg), Some(structure));
        logs.push(lg);
        posterior.push(p.to_vec());
        losses.push(l.to_vec());
        chosen.push(json!(format!("{action:?}")));
    }
    Ok(json!({ "log10_rcond": nums(&logs), "posterior": rows(&posterior), "losses": rows(&losses), "chosen": chosen }))
}

/* ---------- casp.learn ---------- */

/// `{rcond, events: ["inaccurate" | "ok" ...]}` → the decision before any event and after each,
/// for LU outcomes recorded one at a time into a fresh general-structure portfolio.
fn learn(req: &Value) -> Result<Value, String> {
    let rcond = f_or(req, "rcond", 1e-3);
    if !(rcond.is_finite() && rcond > 0.0 && rcond <= 1.0) {
        return Err("rcond must lie in (0, 1]".into());
    }
    let events = req.get("events").and_then(Value::as_array).cloned().unwrap_or_default();
    if events.len() > 40 {
        return Err("at most 40 events".into());
    }
    let mut portfolio = SolverPortfolio::new(RuntimeMode::Strict, 64);
    let step = |p: &SolverPortfolio| {
        let (action, posterior, losses, _) = p.select_action(rcond, Some(StructuralEvidence::General));
        let t = p.failure_counts(rcond)[SolverAction::DirectLU.index()];
        json!({
            "chosen": format!("{action:?}"),
            "posterior": nums(&posterior),
            "losses": nums(&losses),
            "lu_failures": t[0],
            "lu_trials": t[1],
            "digest": p.state_digest(),
        })
    };
    let mut steps = vec![step(&portfolio)];
    for e in &events {
        portfolio.record_outcome(rcond, SolverAction::DirectLU, outcome_of(e)?);
        steps.push(step(&portfolio));
    }
    Ok(json!({ "rcond": num(rcond), "steps": steps }))
}

/* ---------- casp.replay ---------- */

/// `{family, n, kappa?, seed, mode, history?}` → one solve's certificate replayed against four
/// portfolios: the snapshot taken just before the solve, the same certificate with one bit of its
/// posterior flipped, the snapshot with one more recorded outcome, and the portfolio as the solve
/// left it.
fn replay(req: &Value) -> Result<Value, String> {
    let (a, b, _) = system(req)?;
    let mode = mode_of(req);
    let mut portfolio = SolverPortfolio::new(mode, 64);
    // Earlier outcomes the portfolio has seen, so the digest covers some history.
    let history = req.get("history").and_then(Value::as_array).cloned().unwrap_or_default();
    if history.len() > 20 {
        return Err("at most 20 history events".into());
    }
    for e in &history {
        portfolio.record_outcome(1e-3, SolverAction::DirectLU, outcome_of(e)?);
    }
    let snapshot = portfolio.clone();
    let options = SolveOptions { mode, ..SolveOptions::default() };
    let result = fsci_linalg::solve_with_casp(&a, &b, options, &mut portfolio).map_err(|e| format!("{e:?}"))?;
    let cert = result.certificate.ok_or("the solve returned no certificate")?;

    let report = |r: fsci_linalg::ReplayReport| json!({ "replayed": r.replayed, "reason": r.reason });
    let honest = replay_decision(&cert, &snapshot);

    // One bit of the largest posterior entry, flipped.
    let mut flipped = cert.clone();
    let k = (0..flipped.posterior.len())
        .max_by(|&i, &j| flipped.posterior[i].total_cmp(&flipped.posterior[j]))
        .unwrap_or(0);
    let before = flipped.posterior[k];
    flipped.posterior[k] = f64::from_bits(before.to_bits() ^ 1);
    let bit = replay_decision(&flipped, &snapshot);

    // The snapshot after one more recorded outcome.
    let mut nudged = snapshot.clone();
    nudged.record_outcome(1e-3, SolverAction::DirectLU, AttemptOutcome::Ok);
    let outcome = replay_decision(&cert, &nudged);

    // The portfolio after the solve, which recorded its own attempts.
    let after = replay_decision(&cert, &portfolio);

    Ok(json!({
        "certificate": certificate(&cert),
        "snapshot_digest": snapshot.state_digest(),
        "nudged_digest": nudged.state_digest(),
        "after_digest": portfolio.state_digest(),
        "flipped": { "index": k, "before": num(before), "after": num(flipped.posterior[k]),
                     "before_bits": format!("{:016x}", before.to_bits()), "after_bits": format!("{:016x}", flipped.posterior[k].to_bits()) },
        "reports": { "honest": report(honest), "bit": report(bit), "outcome": report(outcome), "after": report(after) },
    }))
}
