#![forbid(unsafe_code)]
//! Live SciPy differential coverage for `least_squares` with SciPy's default Trust Region
//! Reflective and rectangular Dogbox methods (frankenscipy-1ksfv.6): Rosenbrock with and without a bound, an
//! exponential fit with outliers under bounds and under each robust loss (soft_l1, huber,
//! cauchy, arctan), `x_scale='jac'` on a badly scaled problem, an underdetermined system, a
//! `max_nfev` stop, a box with both bounds active, and bound-aware three-point Jacobians.
//! Large finite Jacobians also check the fitted parameters in their physical units.
//!
//! Per case the status and `active_mask` must match SciPy's, `x` must agree to `X_REL_TOL`
//! (relative to max(|x|, 1e-6)) and the cost to `COST_REL_TOL`. The port follows SciPy's
//! `trf.py` statement by statement, so it also takes SciPy's number of function evaluations;
//! the log counts the cases that do.
//!
//! Every case must be compared: a SciPy failure or an fsci error is a FAILED case (olv0j.1).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_opt::{
    DiffStep, FiniteDiffMethod, LeastSquaresJacobian, LeastSquaresMethod, LeastSquaresOptions,
    LossKind, XScale, least_squares, least_squares_bounded,
};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-003";
const X_REL_TOL: f64 = 1.0e-6;
const COST_REL_TOL: f64 = 1.0e-8;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

#[derive(Debug, Clone, Serialize)]
struct Case {
    case_id: String,
    method: String,
    x0: Vec<f64>,
    lb: Option<Vec<f64>>,
    ub: Option<Vec<f64>>,
    loss: String,
    f_scale: f64,
    x_scale_jac: bool,
    x_scale_fixed: Option<Vec<f64>>,
    analytic_jac: bool,
    three_point: bool,
    diff_step: Option<f64>,
    max_nfev: Option<usize>,
}

fn case(id: &str, x0: &[f64]) -> Case {
    Case {
        case_id: id.to_string(),
        method: "trf".to_string(),
        x0: x0.to_vec(),
        lb: None,
        ub: None,
        loss: "linear".to_string(),
        f_scale: 1.0,
        x_scale_jac: false,
        x_scale_fixed: None,
        analytic_jac: false,
        three_point: false,
        diff_step: None,
        max_nfev: None,
    }
}

fn bounded(id: &str, x0: &[f64], lb: &[f64], ub: &[f64]) -> Case {
    Case {
        lb: Some(lb.to_vec()),
        ub: Some(ub.to_vec()),
        ..case(id, x0)
    }
}

fn with_loss(mut c: Case, loss: &str, f_scale: f64) -> Case {
    c.loss = loss.to_string();
    c.f_scale = f_scale;
    c
}

fn cases() -> Vec<Case> {
    let inf = f64::INFINITY;
    let mut xscale = case("xscale_jac", &[1.0, 1e-6]);
    xscale.x_scale_jac = true;
    let mut starved = case("max_nfev", &[-1.2, 1.0]);
    starved.max_nfev = Some(3);
    let mut cases = vec![
        case("rosen_unbounded", &[-1.2, 1.0]),
        bounded("rosen_bounded", &[2.0, 2.0], &[-inf, 1.5], &[inf, inf]),
        bounded("exp_bounds", &[1.0, 1.0], &[0.0, 0.5], &[10.0, 5.0]),
        with_loss(case("exp_soft_l1", &[1.0, 1.0]), "soft_l1", 0.1),
        with_loss(case("exp_huber", &[1.0, 1.0]), "huber", 1.0),
        with_loss(case("exp_cauchy", &[1.0, 1.0]), "cauchy", 0.5),
        with_loss(case("exp_arctan", &[1.0, 1.0]), "arctan", 0.5),
        with_loss(
            bounded("exp_soft_l1_bounds", &[1.0, 1.0], &[0.0, 0.5], &[10.0, 5.0]),
            "soft_l1",
            0.1,
        ),
        xscale,
        case("underdetermined", &[0.0, 0.0]),
        starved,
        bounded("box_both_active", &[1.0, 1.0], &[0.0, 0.0], &[2.0, 2.0]),
    ];
    let mut fixed = case("xscale_fixed", &[1.0, 1e-6]);
    fixed.x_scale_fixed = Some(vec![1.0, 1e-6]);
    cases.push(fixed.clone());
    fixed.case_id = "xscale_fixed_analytic".to_string();
    fixed.analytic_jac = true;
    cases.push(fixed);
    let mut analytic = case("rosen_analytic", &[-1.2, 1.0]);
    analytic.analytic_jac = true;
    cases.push(analytic);
    let mut analytic_bounds = with_loss(
        bounded(
            "exp_analytic_bounds",
            &[1.0, 1.0],
            &[0.0, 0.5],
            &[10.0, 5.0],
        ),
        "soft_l1",
        0.1,
    );
    analytic_bounds.analytic_jac = true;
    cases.push(analytic_bounds);
    let mut three_point = vec![
        case("rosen_three_point", &[-1.2, 1.0]),
        bounded(
            "rosen_three_point_bound_start",
            &[2.0, 1.5],
            &[-inf, 1.5],
            &[inf, inf],
        ),
        with_loss(case("exp_three_point_soft_l1", &[1.0, 1.0]), "soft_l1", 0.1),
        with_loss(
            bounded(
                "exp_three_point_active_bound",
                &[1.0, 0.5],
                &[0.0, 0.5],
                &[10.0, 5.0],
            ),
            "soft_l1",
            0.1,
        ),
    ];
    let mut scaled_three_point = case("xscale_three_point", &[1.0, 1e-6]);
    scaled_three_point.x_scale_fixed = Some(vec![1.0, 1e-6]);
    three_point.push(scaled_three_point);
    let mut custom_step = case("exp_three_point_custom_step", &[1.0, 1.0]);
    custom_step.diff_step = Some(1e-5);
    three_point.push(custom_step);
    for mut case in three_point {
        case.three_point = true;
        cases.push(case);
    }
    for id in ["large_jac_e80", "large_jac_e160"] {
        let mut large = case(id, &[0.0, 0.0]);
        large.analytic_jac = true;
        large.max_nfev = Some(10);
        cases.push(large);
    }
    cases
}

fn large_jacobian_scale(id: &str) -> Option<f64> {
    match id {
        "large_jac_e80" => Some(1e80),
        "large_jac_e160" => Some(1e160),
        _ => None,
    }
}

fn exp_data() -> (Vec<f64>, Vec<f64>) {
    let t: Vec<f64> = (0..40).map(|i| 4.0 * f64::from(i) / 39.0).collect();
    let mut y: Vec<f64> = t.iter().map(|ti| 2.0 * (-0.3 * ti).exp()).collect();
    y[5] += 3.0;
    y[20] -= 2.5;
    (t, y)
}

fn residuals(id: &str, x: &[f64], t: &[f64], y: &[f64]) -> Vec<f64> {
    if let Some(scale) = large_jacobian_scale(id) {
        vec![
            scale * (x[0] + x[1]) - 3.0,
            scale * x[1] - 2.0,
            scale * x[0] - 1.0,
        ]
    } else if id.starts_with("rosen") || id == "max_nfev" {
        vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]]
    } else if id.starts_with("exp") {
        t.iter()
            .zip(y)
            .map(|(ti, yi)| x[0] * (-x[1] * ti).exp() - yi)
            .collect()
    } else if id.starts_with("xscale") {
        vec![x[0] - 2.0, 1e6 * (x[1] - 3e-6), x[0] * x[1] - 6e-6]
    } else if id == "underdetermined" {
        vec![x[0] + 2.0 * x[1] - 3.0]
    } else {
        vec![x[0] - 3.0, x[1] + 1.0]
    }
}

fn jacobian(id: &str, x: &[f64], t: &[f64]) -> Vec<Vec<f64>> {
    if let Some(scale) = large_jacobian_scale(id) {
        vec![vec![scale, scale], vec![0.0, scale], vec![scale, 0.0]]
    } else if id.starts_with("rosen") {
        vec![vec![-20.0 * x[0], 10.0], vec![-1.0, 0.0]]
    } else if id.starts_with("exp") {
        t.iter()
            .map(|ti| {
                let e = (-x[1] * ti).exp();
                vec![e, -x[0] * ti * e]
            })
            .collect()
    } else {
        vec![vec![1.0, 0.0], vec![0.0, 1e6], vec![x[1], x[0]]]
    }
}

fn loss_kind(name: &str) -> LossKind {
    match name {
        "soft_l1" => LossKind::SoftL1,
        "huber" => LossKind::Huber,
        "cauchy" => LossKind::Cauchy,
        "arctan" => LossKind::Arctan,
        _ => LossKind::Linear,
    }
}

#[derive(Debug, Clone, Deserialize)]
struct OracleArm {
    case_id: String,
    x: Option<Vec<f64>>,
    cost: Option<f64>,
    status: Option<i32>,
    nfev: Option<usize>,
    active_mask: Option<Vec<i8>>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    x_rel_diff: f64,
    cost_rel_diff: f64,
    fsci_status: i32,
    scipy_status: i32,
    fsci_nfev: usize,
    scipy_nfev: usize,
    pass: bool,
    reason: String,
}

#[derive(Debug, Clone, Serialize)]
struct DiffLog {
    test_id: String,
    category: String,
    case_count: usize,
    compared: BTreeMap<String, ArmCounts>,
    same_nfev_count: usize,
    pass: bool,
    timestamp_ms: u128,
    cases: Vec<CaseDiff>,
}

fn output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/artifacts/{PACKET_ID}/diff"))
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn scipy_oracle_or_skip(query: &[Case]) -> Option<Vec<OracleArm>> {
    let script = r#"
import json, math, sys, warnings
import numpy as np
from scipy.optimize import least_squares

t = np.linspace(0, 4, 40)
y = 2 * np.exp(-0.3 * t)
y[5] += 3
y[20] -= 2.5
large_scales = {"large_jac_e80": 1e80, "large_jac_e160": 1e160}

def residuals(cid):
    if cid in large_scales:
        a = large_scales[cid] * np.array([[1, 1], [0, 1], [1, 0]])
        return lambda x: a @ x - np.array([3, 2, 1])
    if cid.startswith("rosen") or cid == "max_nfev":
        return lambda x: np.array([10 * (x[1] - x[0]**2), 1 - x[0]])
    if cid.startswith("exp"):
        return lambda p: p[0] * np.exp(-p[1] * t) - y
    if cid.startswith("xscale"):
        return lambda x: np.array([x[0] - 2, 1e6 * (x[1] - 3e-6), x[0] * x[1] - 6e-6])
    if cid == "underdetermined":
        return lambda x: np.array([x[0] + 2 * x[1] - 3])
    return lambda x: np.array([x[0] - 3, x[1] + 1])

def jacobian(cid):
    if cid in large_scales:
        a = large_scales[cid] * np.array([[1, 1], [0, 1], [1, 0]])
        return lambda x: a
    if cid.startswith("rosen"):
        return lambda x: np.array([[-20 * x[0], 10], [-1, 0]])
    if cid.startswith("exp"):
        return lambda x: np.column_stack((np.exp(-x[1] * t), -x[0] * t * np.exp(-x[1] * t)))
    return lambda x: np.array([[1, 0], [0, 1e6], [x[1], x[0]]])

out = []
for case in json.load(sys.stdin):
    arm = {"case_id": case["case_id"], "x": None, "cost": None, "status": None,
           "nfev": None, "active_mask": None}
    try:
        kw = dict(loss=case["loss"], f_scale=case["f_scale"], method=case["method"])
        if case["x_scale_jac"]:
            kw["x_scale"] = "jac"
        if case["x_scale_fixed"] is not None:
            kw["x_scale"] = np.array(case["x_scale_fixed"])
        if case["analytic_jac"]:
            kw["jac"] = jacobian(case["case_id"])
        elif case["three_point"]:
            kw["jac"] = "3-point"
        if case["diff_step"] is not None:
            kw["diff_step"] = case["diff_step"]
        if case["max_nfev"] is not None:
            kw["max_nfev"] = case["max_nfev"]
        if case["lb"] is not None:
            # JSON has no infinity: serde writes an infinite bound as null.
            lb = [-math.inf if v is None else v for v in case["lb"]]
            ub = [math.inf if v is None else v for v in case["ub"]]
            kw["bounds"] = (lb, ub)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = least_squares(residuals(case["case_id"]), np.array(case["x0"]), **kw)
        arm.update(x=r.x.tolist(), cost=float(r.cost), status=int(r.status), nfev=int(r.nfev),
                   active_mask=[int(v) for v in r.active_mask])
    except Exception:
        pass
    out.append(arm)
print(json.dumps(out))
"#;
    let query_json = serde_json::to_string(query).expect("serialize trf query");
    let mut child = match fsci_conformance::scipy_oracle_command()
        .arg("-c")
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "failed to spawn python3 for the trf oracle: {e}"
            );
            eprintln!("skipping trf oracle: python3 not available ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open trf oracle stdin");
        if let Err(err) = stdin.write_all(query_json.as_bytes()) {
            let output = child.wait_with_output().expect("wait for failed oracle");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "trf oracle stdin write failed: {err}; stderr: {stderr}"
            );
            eprintln!("skipping trf oracle: stdin write failed ({err})\n{stderr}");
            return None;
        }
    }
    let output = child.wait_with_output().expect("wait for trf oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "trf oracle failed: {stderr}"
        );
        eprintln!("skipping trf oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse trf oracle JSON"))
}

#[test]
fn diff_opt_least_squares_trf() {
    compare_method("trf");
}

#[test]
fn diff_opt_least_squares_dogbox() {
    compare_method("dogbox");
}

fn compare_method(method: &str) {
    let mut cases = cases();
    for case in &mut cases {
        case.method = method.to_string();
    }
    let Some(oracle) = scipy_oracle_or_skip(&cases) else {
        return;
    };
    let arms: HashMap<String, OracleArm> = oracle
        .into_iter()
        .map(|arm| (arm.case_id.clone(), arm))
        .collect();
    let (t, y) = exp_data();

    let mut diffs = Vec::new();
    let test_id = format!("diff_opt_least_squares_{method}");
    let family = format!("least_squares_{method}");
    let mut ledger = CompareLedger::new(&test_id, &[&family]);
    for case in &cases {
        let arm = &arms[&case.case_id];
        let analytic_jac = case.analytic_jac.then(|| {
            let id = case.case_id.clone();
            let t = t.clone();
            LeastSquaresJacobian::new(move |x| jacobian(&id, x, &t))
        });
        let options = LeastSquaresOptions {
            method: Some(if method == "dogbox" {
                LeastSquaresMethod::Dogbox
            } else {
                LeastSquaresMethod::Trf
            }),
            loss: loss_kind(&case.loss),
            f_scale: case.f_scale,
            x_scale: case
                .x_scale_fixed
                .clone()
                .map(XScale::Fixed)
                .or_else(|| case.x_scale_jac.then_some(XScale::Jac)),
            jac: analytic_jac,
            diff_method: if case.three_point {
                FiniteDiffMethod::ThreePoint
            } else {
                FiniteDiffMethod::TwoPoint
            },
            diff_step: case.diff_step.map(DiffStep::Scalar),
            max_nfev: case.max_nfev,
            ..LeastSquaresOptions::default()
        };
        let id = case.case_id.clone();
        let fun = |x: &[f64]| residuals(&id, x, &t, &y);
        let fsci = match (&case.lb, &case.ub) {
            (Some(lb), Some(ub)) => least_squares_bounded(fun, &case.x0, lb, ub, options),
            _ => least_squares(fun, &case.x0, options),
        };
        let mut diff = CaseDiff {
            case_id: case.case_id.clone(),
            x_rel_diff: f64::NAN,
            cost_rel_diff: f64::NAN,
            fsci_status: i32::MIN,
            scipy_status: arm.status.unwrap_or(i32::MIN),
            fsci_nfev: 0,
            scipy_nfev: arm.nfev.unwrap_or(0),
            pass: false,
            reason: String::new(),
        };
        let scipy = match (&arm.x, arm.cost, &arm.active_mask) {
            (Some(x), Some(cost), Some(mask)) => Some((x.as_slice(), cost, mask)),
            _ => None,
        };
        match (&fsci, scipy) {
            (Err(e), _) => diff.reason = format!("fsci error {e}"),
            (Ok(_), None) => diff.reason = "SciPy produced no result".to_string(),
            (Ok(_), Some(_)) => {}
        }
        // `None` is recorded by the ledger: SciPy gave no result, or fsci returned an error.
        if let Some(((x, cost, mask), r)) = ledger.both(&family, &case.case_id, scipy, fsci.ok()) {
            diff.fsci_status = r.status;
            diff.fsci_nfev = r.nfev;
            // The ledger rejects a length mismatch and a NaN coordinate (recording the case);
            // the zip below would truncate the one and the max fold swallow the other.
            let x_pair = ledger.slices(&family, &case.case_id, Some(x), Some(r.x.as_slice()));
            let parameter_units = large_jacobian_scale(&case.case_id).unwrap_or(1.0);
            diff.x_rel_diff = x_pair.map_or(f64::NAN, |(x, fsci_x)| {
                fsci_x
                    .iter()
                    .zip(x)
                    .map(|(a, b)| {
                        ((a - b) * parameter_units).abs() / (b * parameter_units).abs().max(1e-6)
                    })
                    .fold(0.0, f64::max)
            });
            diff.cost_rel_diff = (r.cost - cost).abs() / cost.abs().max(1e-12);
            let mut problems = Vec::new();
            if r.status != diff.scipy_status {
                problems.push(format!("status {} vs {}", r.status, diff.scipy_status));
            }
            if &r.active_mask != mask {
                problems.push(format!("active_mask {:?} vs {mask:?}", r.active_mask));
            }
            if diff.x_rel_diff.is_nan() || diff.x_rel_diff > X_REL_TOL {
                problems.push(format!("x rel diff {:e}", diff.x_rel_diff));
            }
            // A zero-cost solution compares on the absolute scale (cost ≤ 1e-12 both).
            if diff.cost_rel_diff.is_nan() || diff.cost_rel_diff > COST_REL_TOL {
                problems.push(format!("cost rel diff {:e}", diff.cost_rel_diff));
            }
            diff.pass = problems.is_empty();
            diff.reason = problems.join("; ");
            if x_pair.is_some() {
                ledger.compared(&family, &case.case_id, diff.pass);
            }
        }
        diffs.push(diff);
    }

    let all_pass = diffs.iter().all(|d| d.pass);
    let same_nfev_count = diffs
        .iter()
        .filter(|d| d.pass && d.fsci_nfev == d.scipy_nfev)
        .count();
    let log = DiffLog {
        test_id: test_id.clone(),
        category: format!("scipy.optimize.least_squares(method='{method}')"),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        same_nfev_count,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        cases: diffs.clone(),
    };
    fs::create_dir_all(output_dir()).expect("create trf diff dir");
    fs::write(
        output_dir().join(format!("{test_id}.json")),
        serde_json::to_string_pretty(&log).expect("serialize trf log"),
    )
    .expect("write trf log");
    for d in &diffs {
        println!(
            "{} status {}/{} nfev {}/{} x_rel={:e} cost_rel={:e} {}",
            d.case_id,
            d.fsci_status,
            d.scipy_status,
            d.fsci_nfev,
            d.scipy_nfev,
            d.x_rel_diff,
            d.cost_rel_diff,
            d.reason
        );
    }
    println!(
        "{} cases compared, {same_nfev_count} with SciPy's evaluation count",
        diffs.len()
    );
    assert_eq!(diffs.len(), cases.len(), "every case must be compared");
    assert!(all_pass, "least_squares({method}) vs scipy failed");
    ledger.finish(cases.len());
}

// NIST Statistical Reference Datasets, using the published second starting
// point and certified residual sum of squares. These benchmark data are fixed;
// the SciPy solution is computed in the same invocation as the Rust solution.
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/MGH09.dat
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Thurber.dat
#[derive(Clone, Serialize)]
struct NistCase {
    name: &'static str,
    t: Vec<f64>,
    y: Vec<f64>,
    x0: Vec<f64>,
    certified_rss: f64,
    method: &'static str,
    analytic_jac: bool,
}

fn nist_cases() -> Vec<NistCase> {
    let problems = [
        NistCase {
            name: "Misra1a",
            t: vec![
                77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1,
                689.1, 760.0,
            ],
            y: vec![
                10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40,
                75.47, 81.78,
            ],
            x0: vec![250.0, 0.0005],
            certified_rss: 0.124_551_388_94,
            method: "trf",
            analytic_jac: false,
        },
        NistCase {
            name: "MGH09",
            t: vec![
                4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625,
            ],
            y: vec![
                0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235,
                0.0246,
            ],
            x0: vec![0.25, 0.39, 0.415, 0.39],
            certified_rss: 0.000_307_505_603_85,
            method: "trf",
            analytic_jac: false,
        },
        NistCase {
            name: "Thurber",
            t: vec![
                -3.067, -2.981, -2.921, -2.912, -2.840, -2.797, -2.702, -2.699, -2.633, -2.481,
                -2.363, -2.322, -1.501, -1.460, -1.274, -1.212, -1.100, -1.046, -0.915, -0.714,
                -0.566, -0.545, -0.400, -0.309, -0.109, -0.103, 0.010, 0.119, 0.377, 0.790, 0.963,
                1.006, 1.115, 1.572, 1.841, 2.047, 2.200,
            ],
            y: vec![
                80.574, 84.248, 87.264, 87.195, 89.076, 89.608, 89.868, 90.101, 92.405, 95.854,
                100.696, 101.060, 401.672, 390.724, 567.534, 635.316, 733.054, 759.087, 894.206,
                990.785, 1090.109, 1080.914, 1122.643, 1178.351, 1260.531, 1273.514, 1288.339,
                1327.543, 1353.863, 1414.509, 1425.208, 1421.384, 1442.962, 1464.350, 1468.705,
                1447.894, 1457.628,
            ],
            x0: vec![1300.0, 1500.0, 500.0, 75.0, 1.0, 0.4, 0.05],
            certified_rss: 5642.708_239_7,
            method: "trf",
            analytic_jac: false,
        },
    ];
    let mut cases = Vec::new();
    for problem in problems {
        for method in ["trf", "dogbox", "lm"] {
            for analytic_jac in [false, true] {
                cases.push(NistCase {
                    method,
                    analytic_jac,
                    ..problem.clone()
                });
            }
        }
    }
    cases
}

fn nist_model(name: &str, p: &[f64], t: f64) -> f64 {
    match name {
        "Misra1a" => -p[0] * (-p[1] * t).exp_m1(),
        "MGH09" => p[0] * (t * t + p[1] * t) / (t * t + p[2] * t + p[3]),
        "Thurber" => {
            (p[0] + p[1] * t + p[2] * t * t + p[3] * t * t * t)
                / (1.0 + p[4] * t + p[5] * t * t + p[6] * t * t * t)
        }
        _ => unreachable!("unknown NIST problem"),
    }
}

fn nist_jacobian(name: &str, p: &[f64], t: &[f64]) -> Vec<Vec<f64>> {
    t.iter()
        .map(|&t| match name {
            "Misra1a" => vec![-(-p[1] * t).exp_m1(), p[0] * t * (-p[1] * t).exp()],
            "MGH09" => {
                let denominator = t * t + p[2] * t + p[3];
                let y = nist_model(name, p, t);
                vec![
                    (t * t + p[1] * t) / denominator,
                    p[0] * t / denominator,
                    -y * t / denominator,
                    -y / denominator,
                ]
            }
            "Thurber" => {
                let denominator = 1.0 + p[4] * t + p[5] * t * t + p[6] * t * t * t;
                let y = nist_model(name, p, t);
                vec![
                    1.0 / denominator,
                    t / denominator,
                    t * t / denominator,
                    t * t * t / denominator,
                    -y * t / denominator,
                    -y * t * t / denominator,
                    -y * t * t * t / denominator,
                ]
            }
            _ => unreachable!("unknown NIST problem"),
        })
        .collect()
}

#[test]
fn diff_opt_least_squares_nist() {
    #[derive(Deserialize)]
    struct Reference {
        x: Vec<f64>,
        cost: f64,
        status: i32,
        active_mask: Vec<i8>,
    }
    let script = r#"
import json, os, sys
import numpy as np
import scipy
from scipy.optimize import least_squares
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
print(f'NIST oracle: scipy={scipy.__version__} numpy={np.__version__}', file=sys.stderr)
out = []
for case in json.load(sys.stdin):
    t, y = np.array(case['t']), np.array(case['y'])
    name = case['name']
    if name == 'Misra1a':
        model = lambda p: -p[0]*np.expm1(-p[1]*t)
        jac = lambda p: np.column_stack((-np.expm1(-p[1]*t), p[0]*t*np.exp(-p[1]*t)))
    elif name == 'MGH09':
        model = lambda p: p[0]*(t*t+p[1]*t)/(t*t+p[2]*t+p[3])
        def jac(p):
            den = t*t+p[2]*t+p[3]
            value = model(p)
            return np.column_stack(((t*t+p[1]*t)/den, p[0]*t/den, -value*t/den, -value/den))
    else:
        model = lambda p: (p[0]+p[1]*t+p[2]*t*t+p[3]*t*t*t)/(1+p[4]*t+p[5]*t*t+p[6]*t*t*t)
        def jac(p):
            den = 1+p[4]*t+p[5]*t*t+p[6]*t*t*t
            value = model(p)
            return np.column_stack((1/den, t/den, t*t/den, t*t*t/den,
                                    -value*t/den, -value*t*t/den, -value*t*t*t/den))
    result = least_squares(lambda p: model(p)-y, case['x0'], method=case['method'],
                           jac=jac if case['analytic_jac'] else '3-point',
                           x_scale='jac', ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=3000)
    assert result.success, (name, case['method'], result.message)
    assert abs(2*result.cost-case['certified_rss']) <= 1e-8*case['certified_rss']
    out.append(dict(x=result.x.tolist(), cost=float(result.cost), status=int(result.status),
                    active_mask=result.active_mask.tolist()))
print(json.dumps(out, allow_nan=False))
"#;
    let cases = nist_cases();
    let mut child = match fsci_conformance::scipy_oracle_command()
        .arg("-c")
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "NIST oracle could not start: {error}"
            );
            eprintln!("SKIP NIST oracle: {error}");
            return;
        }
    };
    let input = serde_json::to_vec(&cases).expect("serialize NIST cases");
    child
        .stdin
        .take()
        .expect("NIST oracle stdin")
        .write_all(&input)
        .expect("write NIST oracle input");
    let output = child.wait_with_output().expect("wait for NIST oracle");
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        // An installed oracle that fails a fit must fail the test. Only a
        // missing optional SciPy installation permits skipping this suite.
        let missing = stderr.contains("ModuleNotFoundError");
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err() && missing,
            "NIST oracle failed: {stderr}"
        );
        eprintln!("SKIP NIST oracle: {stderr}");
        return;
    }
    eprint!("{stderr}");
    let reference: Vec<Reference> =
        serde_json::from_slice(&output.stdout).expect("parse NIST oracle results");
    assert_eq!(
        reference.len(),
        cases.len(),
        "every NIST case needs an oracle result"
    );
    let mut ledger = CompareLedger::new("least_squares_nist", &["fit"]);
    for (case, expected) in cases.iter().zip(reference) {
        let id = format!(
            "{}/{}/analytic={}",
            case.name, case.method, case.analytic_jac
        );
        let jac = case.analytic_jac.then(|| {
            let name = case.name;
            let t = case.t.clone();
            LeastSquaresJacobian::new(move |p| nist_jacobian(name, p, &t))
        });
        let actual = least_squares(
            |p| {
                case.t
                    .iter()
                    .zip(&case.y)
                    .map(|(&t, &y)| nist_model(case.name, p, t) - y)
                    .collect()
            },
            &case.x0,
            LeastSquaresOptions {
                method: Some(match case.method {
                    "trf" => LeastSquaresMethod::Trf,
                    "dogbox" => LeastSquaresMethod::Dogbox,
                    _ => LeastSquaresMethod::Lm,
                }),
                jac,
                diff_method: FiniteDiffMethod::ThreePoint,
                x_scale: Some(XScale::Jac),
                ftol: 1e-13,
                xtol: 1e-13,
                gtol: 1e-13,
                max_nfev: Some(3000),
                ..Default::default()
            },
        )
        .unwrap_or_else(|error| panic!("{id}: {error}"));
        let (oracle_x, actual_x) = ledger
            .slices(
                "fit",
                &id,
                Some(expected.x.as_slice()),
                Some(actual.x.as_slice()),
            )
            .expect("finite NIST parameter vectors with matching dimensions");
        let parameter_error = oracle_x
            .iter()
            .zip(actual_x)
            .map(|(oracle, actual)| (actual - oracle).abs() / oracle.abs().max(1e-6))
            .fold(0.0_f64, f64::max);
        let cost_error = (actual.cost - expected.cost).abs() / expected.cost;
        let certificate_error = (2.0 * actual.cost - case.certified_rss).abs() / case.certified_rss;
        let passed = actual.success
            && (1..=4).contains(&actual.status)
            && actual.active_mask == expected.active_mask
            && parameter_error <= X_REL_TOL
            && cost_error <= COST_REL_TOL
            && certificate_error <= COST_REL_TOL;
        println!(
            "{id}: status={}/{}, x_rel={parameter_error:e}, cost_rel={cost_error:e}, certified_rss_rel={certificate_error:e}",
            actual.status, expected.status
        );
        ledger.compared("fit", &id, passed);
    }
    assert_eq!(cases.len(), 18);
    ledger.finish(cases.len());
}
