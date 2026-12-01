#![forbid(unsafe_code)]
//! Live SciPy differential coverage for fsci_opt::curve_fit on
//! noise-free synthetic data, plus TRF/Dogbox rank-deficient and underdetermined
//! covariance with both curve-fit entry points and absolute/relative variance.
//! Three noise-free model families:
//!   - linear:        y = a*x + b
//!   - quadratic:     y = a*x^2 + b*x + c
//!   - exponential:   y = a * exp(-k*x)
//!
//! Resolves [frankenscipy-e11r9]. Noise-free, so both fsci's LM and
//! scipy's LM should converge to the true parameters; tolerance 1e-6 abs.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_opt::{
    CurveFitNanPolicy, CurveFitOptions, CurveFitSigma, LeastSquaresJacobian, LeastSquaresMethod,
    LeastSquaresOptions, LossKind, curve_fit, curve_fit_bounded, curve_fit_multivariate,
};
use fsci_sparse::{CsrMatrix, Shape2D};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-006";
const ABS_TOL: f64 = 1.0e-6;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";
const ARMS: [&str; 3] = ["linear", "quadratic", "exponential"];

#[derive(Debug, Clone, Serialize)]
struct PointCase {
    case_id: String,
    model: String,
    xdata: Vec<f64>,
    ydata: Vec<f64>,
    p0: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct OracleQuery {
    points: Vec<PointCase>,
}

#[derive(Debug, Clone, Deserialize)]
struct PointArm {
    case_id: String,
    popt: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
struct OracleResult {
    points: Vec<PointArm>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    model: String,
    abs_diff: f64,
    pass: bool,
}

#[derive(Debug, Clone, Serialize)]
struct DiffLog {
    test_id: String,
    category: String,
    case_count: usize,
    compared: BTreeMap<String, ArmCounts>,
    max_abs_diff: f64,
    pass: bool,
    timestamp_ms: u128,
    duration_ns: u128,
    cases: Vec<CaseDiff>,
}

fn output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/artifacts/{PACKET_ID}/diff"))
}

fn ensure_output_dir() {
    fs::create_dir_all(output_dir()).expect("create curve_fit diff output dir");
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn emit_log(log: &DiffLog) {
    ensure_output_dir();
    let path = output_dir().join(format!("{}.json", log.test_id));
    let json = serde_json::to_string_pretty(log).expect("serialize curve_fit diff log");
    fs::write(path, json).expect("write curve_fit diff log");
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    (0..n).map(|i| start + step * i as f64).collect()
}

fn generate_query() -> OracleQuery {
    let x_lin = linspace(0.0, 10.0, 20);
    let y_lin: Vec<f64> = x_lin.iter().map(|&x| 2.5 * x + 1.3).collect();

    let x_quad = linspace(-2.0, 2.0, 15);
    let y_quad: Vec<f64> = x_quad
        .iter()
        .map(|&x| 0.5 * x * x + 2.0 * x + 3.0)
        .collect();

    let x_exp = linspace(0.0, 5.0, 25);
    let y_exp: Vec<f64> = x_exp.iter().map(|&x| 3.0 * (-0.4 * x).exp()).collect();

    let points = vec![
        PointCase {
            case_id: "linear_a25_b13".into(),
            model: "linear".into(),
            xdata: x_lin,
            ydata: y_lin,
            p0: vec![1.0, 0.0],
        },
        PointCase {
            case_id: "quadratic_05_2_3".into(),
            model: "quadratic".into(),
            xdata: x_quad,
            ydata: y_quad,
            p0: vec![1.0, 1.0, 1.0],
        },
        PointCase {
            case_id: "exp_3_p04".into(),
            model: "exponential".into(),
            xdata: x_exp,
            ydata: y_exp,
            p0: vec![1.0, 0.1],
        },
    ];

    OracleQuery { points }
}

fn scipy_oracle_or_skip(query: &OracleQuery) -> Option<OracleResult> {
    let script = r#"
import json
import math
import sys
import numpy as np
from scipy.optimize import curve_fit

def linear(x, a, b): return a * x + b
def quadratic(x, a, b, c): return a * x * x + b * x + c
def exp_fn(x, a, k): return a * np.exp(-k * x)

models = {"linear": linear, "quadratic": quadratic, "exponential": exp_fn}

q = json.load(sys.stdin)
points = []
for case in q["points"]:
    cid = case["case_id"]; model = case["model"]
    x = np.array(case["xdata"], dtype=float)
    y = np.array(case["ydata"], dtype=float)
    p0 = list(case["p0"])
    try:
        popt, _ = curve_fit(models[model], x, y, p0=p0)
        flat = [float(v) for v in popt.tolist()]
        if all(math.isfinite(v) for v in flat):
            points.append({"case_id": cid, "popt": flat})
        else:
            points.append({"case_id": cid, "popt": None})
    except Exception:
        points.append({"case_id": cid, "popt": None})
print(json.dumps({"points": points}))
"#;
    run_scipy_or_skip(query, script)
}

fn run_scipy_or_skip<Q: Serialize, R: for<'de> Deserialize<'de>>(
    query: &Q,
    script: &str,
) -> Option<R> {
    let query_json = serde_json::to_string(query).expect("serialize curve_fit query");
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
                "failed to spawn python3 for curve_fit oracle: {e}"
            );
            eprintln!("skipping curve_fit oracle: python3 not available ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open curve_fit oracle stdin");
        if let Err(err) = stdin.write_all(query_json.as_bytes()) {
            let output = child.wait_with_output().expect("wait for failed oracle");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "curve_fit oracle stdin write failed: {err}; stderr: {stderr}"
            );
            eprintln!("skipping curve_fit oracle: stdin write failed ({err})\n{stderr}");
            return None;
        }
    }
    let output = child.wait_with_output().expect("wait for curve_fit oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "curve_fit oracle failed: {stderr}"
        );
        eprintln!("skipping curve_fit oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse curve_fit oracle JSON"))
}

#[test]
fn diff_opt_curve_fit() {
    let query = generate_query();
    let Some(oracle) = scipy_oracle_or_skip(&query) else {
        return;
    };
    assert_eq!(oracle.points.len(), query.points.len());

    let pmap: HashMap<String, PointArm> = oracle
        .points
        .into_iter()
        .map(|d| (d.case_id.clone(), d))
        .collect();

    let start = Instant::now();
    let mut diffs = Vec::new();
    let mut max_overall = 0.0_f64;
    let mut ledger = CompareLedger::new("diff_opt_curve_fit", &ARMS);

    for case in &query.points {
        let scipy_arm = pmap.get(&case.case_id).expect("validated oracle");
        let arm = case.model.as_str();
        let opts = CurveFitOptions {
            p0: Some(case.p0.clone()),
            ..Default::default()
        };
        let result = match arm {
            "linear" => curve_fit(
                |x: f64, p: &[f64]| p[0] * x + p[1],
                &case.xdata,
                &case.ydata,
                opts,
            ),
            "quadratic" => curve_fit(
                |x: f64, p: &[f64]| p[0] * x * x + p[1] * x + p[2],
                &case.xdata,
                &case.ydata,
                opts,
            ),
            "exponential" => curve_fit(
                |x: f64, p: &[f64]| p[0] * (-p[1] * x).exp(),
                &case.xdata,
                &case.ydata,
                opts,
            ),
            other => panic!("unknown model {other}"),
        };
        // curve_fit returns Err when the least-squares solve did not converge.
        let fsci_popt = result.ok().map(|res| res.popt);
        let Some((expected, popt)) = ledger.slices(
            arm,
            &case.case_id,
            scipy_arm.popt.as_deref(),
            fsci_popt.as_deref(),
        ) else {
            continue;
        };
        let abs_d = popt
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        max_overall = max_overall.max(abs_d);
        ledger.compared(arm, &case.case_id, abs_d <= ABS_TOL);
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            model: case.model.clone(),
            abs_diff: abs_d,
            pass: abs_d <= ABS_TOL,
        });
    }

    let all_pass = diffs.iter().all(|d| d.pass);

    let log = DiffLog {
        test_id: "diff_opt_curve_fit".into(),
        category: "scipy.optimize.curve_fit (noise-free)".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_overall,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs.clone(),
    };
    emit_log(&log);

    for d in &diffs {
        if !d.pass {
            eprintln!(
                "{} mismatch: {} abs_diff={}",
                d.model, d.case_id, d.abs_diff
            );
        }
    }

    assert!(
        all_pass,
        "curve_fit conformance failed: {} cases, max_diff={}",
        diffs.len(),
        max_overall
    );
    // One arm per model family; each must compare every case generated for it.
    let min_per_arm = ARMS
        .iter()
        .map(|arm| query.points.iter().filter(|c| c.model == *arm).count())
        .min()
        .expect("ARMS is non-empty");
    ledger.finish(min_per_arm);
}

#[derive(Debug, Serialize)]
struct CovarianceCase {
    case_id: String,
    method: String,
    bounded: bool,
    absolute_sigma: bool,
    xdata: Vec<f64>,
    ydata: Vec<f64>,
    p0: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct CovarianceOracle {
    case_id: String,
    popt: Option<Vec<f64>>,
    pcov: Option<Vec<Vec<f64>>>,
    infinite_covariance: bool,
    warning_count: usize,
    error: Option<String>,
}

#[test]
fn diff_opt_curve_fit_trust_region_covariance() {
    let mut cases = Vec::new();
    for method in ["trf", "dogbox"] {
        for bounded in [false, true] {
            for absolute_sigma in [false, true] {
                for underdetermined in [false, true] {
                    cases.push(CovarianceCase {
                        case_id: format!("{method}_bounded{bounded}_absolute{absolute_sigma}_under{underdetermined}"),
                        method: method.to_owned(),
                        bounded,
                        absolute_sigma,
                        xdata: if underdetermined { vec![0.0] } else { vec![0.0, 1.0, 2.0] },
                        ydata: if underdetermined { vec![1.0] } else { vec![1.0, 2.0, 3.0] },
                        p0: if underdetermined { vec![0.0, 0.0] } else { vec![1.0, 1.0] },
                    });
                }
            }
        }
    }
    let script = r#"
import json
import sys
import warnings
import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

out = []
for case in json.load(sys.stdin):
    x = np.asarray(case["xdata"], dtype=float)
    y = np.asarray(case["ydata"], dtype=float)
    def model(x, a, b):
        return np.full(np.asarray(x).shape, a + b)
    def jac(x, a, b):
        return np.ones((np.size(x), 2))
    options = dict(p0=case["p0"], method=case["method"], jac=jac,
                   absolute_sigma=case["absolute_sigma"])
    if case["bounded"]:
        options["bounds"] = ([-2.0, -2.0], [2.0, 2.0])
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            popt, pcov = curve_fit(model, x, y, **options)
        out.append(dict(case_id=case["case_id"], popt=popt.tolist(),
                        pcov=pcov.tolist() if np.isfinite(pcov).all() else None,
                        infinite_covariance=bool(np.isinf(pcov).all()),
                        warning_count=sum(issubclass(w.category, OptimizeWarning) for w in caught),
                        error=None))
    except Exception as error:
        out.append(dict(case_id=case["case_id"], popt=None, pcov=None,
                        infinite_covariance=False, warning_count=0, error=str(error)))
print(json.dumps(out))
"#;
    let Some(oracle): Option<Vec<CovarianceOracle>> = run_scipy_or_skip(&cases, script) else {
        return;
    };
    assert_eq!(oracle.len(), cases.len());
    let mut compared = 0;
    for (case, expected) in cases.iter().zip(&oracle) {
        assert_eq!(expected.case_id, case.case_id);
        assert!(
            expected.error.is_none(),
            "{}: {:?}",
            case.case_id,
            expected.error
        );
        let method = if case.method == "trf" {
            LeastSquaresMethod::Trf
        } else {
            LeastSquaresMethod::Dogbox
        };
        let observations = case.ydata.len();
        let options = CurveFitOptions {
            p0: Some(case.p0.clone()),
            absolute_sigma: case.absolute_sigma,
            ls_options: LeastSquaresOptions {
                method: Some(method),
                jac: Some(LeastSquaresJacobian::new(move |_| {
                    vec![vec![1.0, 1.0]; observations]
                })),
                ..LeastSquaresOptions::default()
            },
            ..CurveFitOptions::default()
        };
        let (fit, warnings) = fsci_runtime::catch_warnings(|| {
            if case.bounded {
                curve_fit_bounded(
                    |_x, p| p[0] + p[1],
                    &case.xdata,
                    &case.ydata,
                    &[-2.0, -2.0],
                    &[2.0, 2.0],
                    options,
                )
            } else {
                curve_fit(|_x, p| p[0] + p[1], &case.xdata, &case.ydata, options)
            }
        });
        let fit = fit.unwrap_or_else(|error| panic!("{}: {error}", case.case_id));
        let popt = expected.popt.as_ref().expect("SciPy fit succeeded");
        assert_eq!(fit.popt.len(), popt.len());
        for (&got, &want) in fit.popt.iter().zip(popt) {
            assert!(
                (got - want).abs() < ABS_TOL,
                "{}: {:?} vs {:?}",
                case.case_id,
                fit.popt,
                popt
            );
        }
        assert_eq!(fit.pcov.len(), popt.len());
        assert!(fit.pcov.iter().all(|row| row.len() == popt.len()));
        if expected.infinite_covariance {
            assert!(
                fit.pcov
                    .iter()
                    .flatten()
                    .all(|value| *value == f64::INFINITY),
                "{}: {:?}",
                case.case_id,
                fit.pcov
            );
        } else {
            let pcov = expected.pcov.as_ref().expect("SciPy covariance is finite");
            for (&got, &want) in fit.pcov.iter().flatten().zip(pcov.iter().flatten()) {
                assert!(
                    (got - want).abs() < 1e-12,
                    "{}: {:?} vs {:?}",
                    case.case_id,
                    fit.pcov,
                    pcov
                );
            }
        }
        assert_eq!(
            warnings.len(),
            expected.warning_count,
            "{}: {warnings:?}",
            case.case_id
        );
        compared += 1;
    }
    assert_eq!(
        compared, 16,
        "every method/entrypoint/variance/rank arm must run"
    );
}

#[derive(Serialize)]
struct MissingDataCase {
    case_id: String,
    method: &'static str,
    bounded: bool,
    analytic: bool,
    absolute_sigma: bool,
    correlated: bool,
}

#[derive(Deserialize)]
struct MissingDataOracle {
    case_id: String,
    popt: Option<Vec<f64>>,
    pcov: Option<Vec<Vec<f64>>>,
    cost: Option<f64>,
    error: Option<String>,
}

#[test]
fn diff_opt_curve_fit_missing_observations() {
    let mut cases = Vec::new();
    for method in ["lm", "trf", "dogbox"] {
        for bounded in [false, true] {
            if method == "lm" && bounded {
                continue;
            }
            for analytic in [false, true] {
                for absolute_sigma in [false, true] {
                    for correlated in [false, true] {
                        cases.push(MissingDataCase {
                            case_id: format!("{method}_bounded{bounded}_analytic{analytic}_absolute{absolute_sigma}_correlated{correlated}"),
                            method,
                            bounded,
                            analytic,
                            absolute_sigma,
                            correlated,
                        });
                    }
                }
            }
        }
    }
    let script = r#"
import json
import sys
import numpy as np
from scipy.optimize import curve_fit

out = []
for case in json.load(sys.stdin):
    x = np.array([0., np.nan, 2., 3., 4., 5.])
    y = np.array([1.1, 100., 4.7, np.nan, 9.2, 10.8])
    deviations = np.array([.2, .3, .5, .8, 1.3, 2.])
    if case["correlated"]:
        sigma = deviations[:, None] * deviations[None, :] * .4**np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
    else:
        sigma = deviations
    def model(x, a, b):
        return a*x+b
    def jac(x, a, b):
        return np.column_stack((x, np.ones_like(x)))
    options = dict(p0=[1., 1.], method=case["method"], nan_policy="omit",
                   sigma=sigma, absolute_sigma=case["absolute_sigma"],
                   ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if case["analytic"]:
        options["jac"] = jac
    if case["bounded"]:
        options["bounds"] = ([0., -5.], [1.5, 10.])
    try:
        popt, pcov = curve_fit(model, x, y, **options)
        keep = ~(np.isnan(x) | np.isnan(y))
        residual = model(x[keep], *popt) - y[keep]
        if case["correlated"]:
            residual = np.linalg.solve(np.linalg.cholesky(sigma[np.ix_(keep, keep)]), residual)
        else:
            residual = residual / sigma[keep]
        out.append(dict(case_id=case["case_id"], popt=popt.tolist(), pcov=pcov.tolist(),
                        cost=float(.5*np.dot(residual, residual)), error=None))
    except Exception as error:
        out.append(dict(case_id=case["case_id"], popt=None, pcov=None, cost=None, error=str(error)))
print(json.dumps(out, allow_nan=False))
"#;
    let Some(oracle): Option<Vec<MissingDataOracle>> = run_scipy_or_skip(&cases, script) else {
        return;
    };
    assert_eq!(oracle.len(), cases.len());
    let mut ledger = CompareLedger::new(
        "diff_opt_curve_fit_missing_observations",
        &["lm", "trf", "dogbox"],
    );
    let xdata = [0.0, f64::NAN, 2.0, 3.0, 4.0, 5.0];
    let ydata = [1.1, 100.0, 4.7, f64::NAN, 9.2, 10.8];
    let deviations = [0.2, 0.3, 0.5, 0.8, 1.3, 2.0];
    let mut compared = 0;
    for (case, expected) in cases.iter().zip(&oracle) {
        assert_eq!(case.case_id, expected.case_id);
        assert!(
            expected.error.is_none(),
            "{}: {:?}",
            case.case_id,
            expected.error
        );
        let method = match case.method {
            "lm" => LeastSquaresMethod::Lm,
            "trf" => LeastSquaresMethod::Trf,
            _ => LeastSquaresMethod::Dogbox,
        };
        let sigma = if case.correlated {
            CurveFitSigma::Covariance(
                (0_usize..6)
                    .map(|i| {
                        (0_usize..6)
                            .map(|j| {
                                deviations[i] * deviations[j] * 0.4_f64.powi(i.abs_diff(j) as i32)
                            })
                            .collect()
                    })
                    .collect(),
            )
        } else {
            CurveFitSigma::StandardDeviations(deviations.to_vec())
        };
        let options = CurveFitOptions {
            p0: Some(vec![1.0, 1.0]),
            sigma: Some(sigma),
            absolute_sigma: case.absolute_sigma,
            nan_policy: Some(CurveFitNanPolicy::Omit),
            ls_options: LeastSquaresOptions {
                method: Some(method),
                jac: case.analytic.then(|| {
                    LeastSquaresJacobian::new(move |_| {
                        xdata.iter().map(|&x| vec![x, 1.0]).collect()
                    })
                }),
                ftol: 1e-12,
                xtol: 1e-12,
                gtol: 1e-12,
                ..LeastSquaresOptions::default()
            },
            ..CurveFitOptions::default()
        };
        let fit = if case.bounded {
            curve_fit_bounded(
                |x, p| p[0] * x + p[1],
                &xdata,
                &ydata,
                &[0.0, -5.0],
                &[1.5, 10.0],
                options,
            )
        } else {
            curve_fit(|x, p| p[0] * x + p[1], &xdata, &ydata, options)
        }
        .unwrap_or_else(|error| panic!("{}: {error}", case.case_id));
        let want_parameters = expected.popt.as_deref().expect("oracle parameters");
        let want_covariance = expected.pcov.as_ref().expect("oracle covariance");
        assert_eq!(fit.popt.len(), want_parameters.len());
        assert_eq!(fit.pcov.len(), want_covariance.len());
        assert!(
            fit.pcov
                .iter()
                .zip(want_covariance)
                .all(|(row, expected)| row.len() == expected.len())
        );
        assert!(
            fit.popt
                .iter()
                .chain(fit.pcov.iter().flatten())
                .all(|value| value.is_finite())
        );
        assert!(
            want_parameters
                .iter()
                .chain(want_covariance.iter().flatten())
                .all(|value| value.is_finite())
        );
        assert_eq!(fit.ls_result.fun.len(), 4);
        let parameter_error = fit
            .popt
            .iter()
            .zip(want_parameters)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let covariance_error = fit
            .pcov
            .iter()
            .flatten()
            .zip(want_covariance.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let cost_error = (fit.ls_result.cost - expected.cost.expect("oracle cost")).abs();
        let pass = parameter_error < 1e-7 && covariance_error < 1e-7 && cost_error < 1e-9;
        ledger.compared(case.method, &case.case_id, pass);
        assert!(
            pass,
            "{}: parameter error {parameter_error:e}, covariance error {covariance_error:e}, cost error {cost_error:e}",
            case.case_id
        );
        if case.bounded {
            assert!((fit.popt[0] - 1.5).abs() < 1e-10);
            assert_eq!(fit.ls_result.active_mask[0], 1);
        }
        compared += 1;
    }
    assert_eq!(
        compared, 40,
        "every missing-data method/weight/Jacobian/covariance arm must compare"
    );
    ledger.finish(8);
}

#[test]
fn diff_opt_curve_fit_multivariate_dose_decay() {
    // The second predictor changes independently of time. The small deterministic
    // measurement errors make both the optimum and its covariance nontrivial.
    let x: Vec<[f64; 2]> = (0..24)
        .map(|i| [f64::from(i / 3) / 2.0, f64::from(i % 3) - 1.0])
        .collect();
    let model = |r: &[f64], p: &[f64]| p[0] * (-p[1] * r[0]).exp() + p[2] * r[1];
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, r)| model(r, &[1.3, 0.55, 0.4]) + 0.01 * ((i % 5) as f64 - 2.0))
        .collect();
    let sigma: Vec<f64> = (0..x.len()).map(|i| 0.4 + 0.1 * (i % 4) as f64).collect();

    let script = r#"
import json, sys
import numpy as np
from scipy.optimize import curve_fit
x, y, sigma = json.load(sys.stdin)
def model(r, a, k, b):
    return a * np.exp(-k * r[0]) + b * r[1]
p, cov = curve_fit(model, np.asarray(x).T, y, p0=[0.9, 0.3, 0.2],
                   sigma=sigma, absolute_sigma=True, bounds=([0, 0, -2], [3, 2, 2]))
print(json.dumps([p.tolist(), cov.tolist()]))
"#;
    let oracle: Option<(Vec<f64>, Vec<Vec<f64>>)> = run_scipy_or_skip(&(&x, &y, &sigma), script);
    let Some((p, cov)) = oracle else {
        return;
    };
    let fit = curve_fit_multivariate(
        model,
        &x,
        &y,
        Some((&[0.0, 0.0, -2.0], &[3.0, 2.0, 2.0])),
        CurveFitOptions {
            p0: Some(vec![0.9, 0.3, 0.2]),
            sigma: Some(CurveFitSigma::StandardDeviations(sigma)),
            absolute_sigma: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fit.popt.len(), p.len());
    assert_eq!(fit.pcov.len(), cov.len());
    for (actual, expected) in fit.popt.iter().zip(p) {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }
    for (actual_row, expected_row) in fit.pcov.iter().zip(cov) {
        assert_eq!(actual_row.len(), expected_row.len());
        for (actual, expected) in actual_row.iter().zip(expected_row) {
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
        }
    }
}

#[test]
fn diff_opt_curve_fit_sparse_covariance() {
    #[derive(Serialize)]
    struct Case {
        name: String,
        method: &'static str,
        loss: &'static str,
        rows: Vec<Vec<f64>>,
        y: Vec<f64>,
        sigma: Vec<f64>,
        absolute_sigma: bool,
    }
    #[derive(Deserialize)]
    struct Reference {
        name: String,
        popt: Vec<f64>,
        pcov: Vec<Vec<f64>>,
    }
    let mut cases = Vec::new();
    for method in ["trf", "dogbox"] {
        for loss in ["linear", "soft_l1"] {
            for absolute_sigma in [false, true] {
                cases.push(Case {
                    name: format!("weighted_rank_deficient_{method}_{loss}_{absolute_sigma}"),
                    method,
                    loss,
                    rows: (0..24)
                        .map(|i| vec![i as f64 / 6.0, 1.0, i as f64 / 6.0])
                        .collect(),
                    y: (0..24)
                        .map(|i| 1.7 * i as f64 / 6.0 - 0.3 + 0.04 * ((i % 5) as f64 - 2.0))
                        .collect(),
                    sigma: (0..24).map(|i| 0.5 + 0.1 * (i % 4) as f64).collect(),
                    absolute_sigma,
                });
            }
        }
        for scale in [1e-140, 1.0, 1e140] {
            cases.push(Case {
                name: format!("weak_direction_{method}_{scale}"),
                method,
                loss: "linear",
                rows: [1.0, 1.0 + 1e-8, 1.0 - 1e-8, 1.0]
                    .map(|x| vec![scale, scale * x])
                    .to_vec(),
                y: vec![0.0; 4],
                sigma: vec![1.0; 4],
                absolute_sigma: true,
            });
        }
        cases.push(Case {
            name: format!("underdetermined_{method}"),
            method,
            loss: "linear",
            rows: vec![vec![1.0, 1.0]],
            y: vec![0.0],
            sigma: vec![1.0],
            absolute_sigma: true,
        });
    }
    let script = r#"
import json, sys
import numpy as np
from scipy.optimize import curve_fit
out = []
for case in json.load(sys.stdin):
    a = np.asarray(case["rows"])
    def model(indices, *p):
        return a[np.asarray(indices, dtype=int)] @ p
    p, cov = curve_fit(model, np.arange(a.shape[0]), case["y"],
        p0=np.zeros(a.shape[1]), jac=lambda indices, *p: a,
        sigma=case["sigma"], absolute_sigma=case["absolute_sigma"],
        method=case["method"], loss=case["loss"], f_scale=0.2,
        gtol=1e-11, ftol=1e-11, xtol=1e-11)
    out.append(dict(name=case["name"], popt=p.tolist(), pcov=cov.tolist()))
print(json.dumps(out))
"#;
    let Some(reference): Option<Vec<Reference>> = run_scipy_or_skip(&cases, script) else {
        return;
    };
    assert_eq!(reference.len(), 16);
    let mut ledger = CompareLedger::new("diff_opt_curve_fit_sparse_covariance", &["trf", "dogbox"]);
    for (case, expected) in cases.iter().zip(reference) {
        assert_eq!(case.name, expected.name);
        let n = case.rows[0].len();
        let m = case.rows.len();
        let jacobian = CsrMatrix::from_components(
            Shape2D::new(m, n),
            case.rows.iter().flatten().copied().collect(),
            (0..m).flat_map(|_| 0..n).collect(),
            (0..=m).map(|i| i * n).collect(),
            true,
        )
        .unwrap();
        let x: Vec<f64> = (0..m).map(|i| i as f64).collect();
        let fit = curve_fit(
            |row, p| {
                case.rows[row as usize]
                    .iter()
                    .zip(p)
                    .map(|(a, p)| a * p)
                    .sum()
            },
            &x,
            &case.y,
            CurveFitOptions {
                p0: Some(vec![0.0; n]),
                sigma: Some(CurveFitSigma::StandardDeviations(case.sigma.clone())),
                absolute_sigma: case.absolute_sigma,
                ls_options: LeastSquaresOptions {
                    method: Some(if case.method == "trf" {
                        LeastSquaresMethod::Trf
                    } else {
                        LeastSquaresMethod::Dogbox
                    }),
                    loss: if case.loss == "linear" {
                        LossKind::Linear
                    } else {
                        LossKind::SoftL1
                    },
                    f_scale: 0.2,
                    gtol: 1e-11,
                    ftol: 1e-11,
                    xtol: 1e-11,
                    jac: Some(LeastSquaresJacobian::new_sparse(move |_| jacobian.clone())),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert!(fit.ls_result.jac.is_sparse());
        assert_eq!(fit.popt.len(), expected.popt.len());
        assert_eq!(fit.pcov.len(), expected.pcov.len());
        assert!(expected.pcov.iter().all(|row| row.len() == n));
        let scale = expected
            .pcov
            .iter()
            .flatten()
            .fold(0.0_f64, |a, b| a.max(b.abs()));
        assert!(scale.is_finite() && scale > 0.0);
        let mut max_error = 0.0_f64;
        for (row, expected_row) in fit.pcov.iter().zip(&expected.pcov) {
            assert_eq!(row.len(), expected_row.len());
            for (&actual, &expected) in row.iter().zip(expected_row) {
                assert!(actual.is_finite() && expected.is_finite());
                max_error = max_error.max((actual - expected).abs() / scale);
            }
        }
        for row in &case.rows {
            let actual: f64 = row.iter().zip(&fit.popt).map(|(a, p)| a * p).sum();
            let expected: f64 = row.iter().zip(&expected.popt).map(|(a, p)| a * p).sum();
            assert!(
                (actual - expected).abs() < 2e-6 * (1.0 + expected.abs()),
                "{}",
                case.name
            );
        }
        let pass = max_error < 2e-6;
        ledger.compared(case.method, &case.name, pass);
        assert!(
            pass,
            "{}: relative covariance error {max_error:e}",
            case.name
        );
    }
    ledger.finish(8);
}

#[test]
fn diff_opt_curve_fit_fallible_implicit_models() {
    use fsci_opt::{OptError, RootOptions, brentq, try_curve_fit, try_least_squares};

    #[derive(Serialize)]
    struct Case {
        method: &'static str,
        correlated: bool,
    }
    #[derive(Deserialize)]
    struct FitReference {
        method: String,
        correlated: bool,
        popt: Vec<f64>,
        pcov: Vec<Vec<f64>>,
        cost: f64,
    }
    #[derive(Deserialize)]
    struct FailureReference {
        method: String,
        initial: bool,
        sign_change_error: bool,
    }
    #[derive(Deserialize)]
    struct Reference {
        fits: Vec<FitReference>,
        failures: Vec<FailureReference>,
    }

    fn implicit_state(dose: f64, rate: f64) -> Result<f64, OptError> {
        let root = brentq(
            |state| state + rate * state * state - dose,
            (0.0, 4.0),
            RootOptions {
                xtol: 5e-15,
                rtol: 1e-14,
                ..Default::default()
            },
        )?;
        if !root.converged {
            return Err(OptError::NotConverged {
                detail: root.message,
            });
        }
        Ok(root.root)
    }

    let x: Vec<f64> = (0..30).map(|i| 0.1 + 0.13 * i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &dose)| {
            1.3 * implicit_state(dose, 2.5).unwrap() + 0.15 + 0.002 * (0.7 * i as f64).sin()
        })
        .collect();
    let sigma: Vec<f64> = (0..x.len()).map(|i| 0.5 + 0.05 * (i % 5) as f64).collect();
    let cases: Vec<Case> = ["lm", "trf", "dogbox"]
        .into_iter()
        .flat_map(|method| {
            [false, true]
                .into_iter()
                .map(move |correlated| Case { method, correlated })
        })
        .collect();
    let query = serde_json::json!({ "x": x, "y": y, "sigma": sigma, "cases": cases });
    let script = r#"
import json, sys
import numpy as np
from scipy.optimize import brentq, curve_fit, least_squares

q = json.load(sys.stdin)
x = np.asarray(q["x"]); y = np.asarray(q["y"]); sigma = np.asarray(q["sigma"])
def state(dose, rate):
    return brentq(lambda u: u + rate*u*u - dose, 0., 4., xtol=5e-15, rtol=1e-14)
def model(x, rate, amplitude, offset):
    return np.array([amplitude*state(dose, rate) + offset for dose in x])
def jac(x, rate, amplitude, offset):
    u = np.array([state(dose, rate) for dose in x])
    return np.column_stack((-amplitude*u*u/(1.+2.*rate*u), u, np.ones_like(u)))
fits = []
for case in q["cases"]:
    s = sigma if not case["correlated"] else (0.9*np.diag(sigma*sigma) + 0.1*np.outer(sigma, sigma))
    p, cov = curve_fit(model, x, y, p0=[2., 1.2, 0.1], sigma=s,
        absolute_sigma=True, method=case["method"], jac=jac,
        ftol=1e-11, xtol=1e-11, gtol=1e-11)
    r = model(x, *p) - y
    r = r/s if s.ndim == 1 else np.linalg.solve(np.linalg.cholesky(s), r)
    fits.append(dict(method=case["method"], correlated=case["correlated"],
        popt=p.tolist(), pcov=cov.tolist(), cost=float(0.5*r@r)))
failures = []
for method in ["lm", "trf", "dogbox"]:
    for initial in [False, True]:
        try:
            least_squares(lambda p: [brentq(lambda u: u*u-p[0], 0., 1.)-2.],
                [-0.25 if initial else 0.25], method=method,
                jac=lambda p: [[0.5/np.sqrt(p[0])]])
        except ValueError as e:
            failed = "different signs" in str(e)
        else:
            failed = False
        failures.append(dict(method=method, initial=initial, sign_change_error=failed))
print(json.dumps(dict(fits=fits, failures=failures)))
"#;
    let Some(reference): Option<Reference> = run_scipy_or_skip(&query, script) else {
        return;
    };
    assert_eq!(reference.fits.len(), 6);
    assert_eq!(reference.failures.len(), 6);
    let mut ledger = CompareLedger::new(
        "diff_opt_curve_fit_fallible_implicit_models",
        &["lm", "trf", "dogbox"],
    );
    let method = |name: &str| match name {
        "lm" => LeastSquaresMethod::Lm,
        "trf" => LeastSquaresMethod::Trf,
        "dogbox" => LeastSquaresMethod::Dogbox,
        _ => panic!("unknown method {name}"),
    };
    for (case, expected) in cases.iter().zip(reference.fits) {
        assert_eq!(case.method, expected.method);
        assert_eq!(case.correlated, expected.correlated);
        let sigma = if case.correlated {
            CurveFitSigma::Covariance(
                sigma
                    .iter()
                    .enumerate()
                    .map(|(i, &a)| {
                        sigma
                            .iter()
                            .enumerate()
                            .map(|(j, &b)| if i == j { a * a } else { 0.1 * a * b })
                            .collect()
                    })
                    .collect(),
            )
        } else {
            CurveFitSigma::StandardDeviations(sigma.clone())
        };
        let jac_x = x.clone();
        let actual = try_curve_fit(
            |dose, p| Ok(p[1] * implicit_state(dose, p[0])? + p[2]),
            &x,
            &y,
            CurveFitOptions {
                p0: Some(vec![2.0, 1.2, 0.1]),
                sigma: Some(sigma),
                absolute_sigma: true,
                ls_options: LeastSquaresOptions {
                    method: Some(method(case.method)),
                    jac: Some(LeastSquaresJacobian::try_new(move |p| {
                        jac_x
                            .iter()
                            .map(|&dose| {
                                let u = implicit_state(dose, p[0])?;
                                Ok(vec![-p[1] * u * u / (1.0 + 2.0 * p[0] * u), u, 1.0])
                            })
                            .collect()
                    })),
                    ftol: 1e-11,
                    xtol: 1e-11,
                    gtol: 1e-11,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(expected.popt.len(), 3);
        assert_eq!(expected.pcov.len(), 3);
        let covariance_scale = expected
            .pcov
            .iter()
            .flatten()
            .fold(0.0_f64, |a, b| a.max(b.abs()));
        assert!(covariance_scale.is_finite() && covariance_scale > 0.0);
        let parameter_error = actual
            .popt
            .iter()
            .zip(&expected.popt)
            .fold(0.0_f64, |error, (&a, &b)| error.max((a - b).abs()));
        let mut covariance_error = 0.0_f64;
        for (a, b) in actual.pcov.iter().zip(&expected.pcov) {
            assert_eq!(b.len(), 3);
            for (&a, &b) in a.iter().zip(b) {
                assert!(a.is_finite() && b.is_finite());
                covariance_error = covariance_error.max((a - b).abs() / covariance_scale);
            }
        }
        let pass = parameter_error < 1e-6
            && covariance_error < 5e-6
            && (actual.ls_result.cost - expected.cost).abs() < 1e-12;
        ledger.compared(
            case.method,
            &format!("implicit_correlated_{}", case.correlated),
            pass,
        );
        assert!(
            pass,
            "{} correlated={}: parameter={parameter_error:e}, covariance={covariance_error:e}, cost={} vs {}",
            case.method, case.correlated, actual.ls_result.cost, expected.cost
        );
    }
    for expected in reference.failures {
        let failure = try_least_squares(
            |p| {
                Ok(vec![
                    brentq(|u| u * u - p[0], (0.0, 1.0), RootOptions::default())?.root - 2.0,
                ])
            },
            &[if expected.initial { -0.25 } else { 0.25 }],
            LeastSquaresOptions {
                method: Some(method(&expected.method)),
                jac: Some(LeastSquaresJacobian::try_new(|p| {
                    Ok(vec![vec![0.5 / p[0].sqrt()]])
                })),
                ..Default::default()
            },
        )
        .unwrap_err();
        let pass =
            expected.sign_change_error && matches!(failure, OptError::SignChangeRequired { .. });
        ledger.compared(
            &expected.method,
            &format!("inner_failure_initial_{}", expected.initial),
            pass,
        );
        assert!(pass, "{}: {failure}", expected.method);
    }
    ledger.finish(4);
}
