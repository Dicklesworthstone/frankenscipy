#![forbid(unsafe_code)]
//! Live SciPy differential coverage for scipy.interpolate functions.
//!
//! Tests FrankenSciPy interpolation functions against SciPy subprocess oracle
//! across deterministic input families.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_interpolate::{
    BSpline, NearestNDInterpolator, RbfInterpolator, RbfKernel, UnivariateSpline, interp1d_linear,
    lagrange, polyfit, polyval, splev, splprep, splrep,
};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-016";
const INTERP_TOL: f64 = 1.0e-8;
const POLY_TOL: f64 = 1.0e-6;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

#[derive(Debug, Clone, Serialize)]
struct Interp1dCase {
    case_id: String,
    x: Vec<f64>,
    y: Vec<f64>,
    x_new: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct LagrangeCase {
    case_id: String,
    xi: Vec<f64>,
    yi: Vec<f64>,
    x_eval: f64,
}

#[derive(Debug, Clone, Serialize)]
struct PolyfitCase {
    case_id: String,
    x: Vec<f64>,
    y: Vec<f64>,
    deg: usize,
    x_eval: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SplineCase {
    case_id: String,
    x: Vec<f64>,
    y: Vec<f64>,
    k: usize,
    x_eval: Vec<f64>,
}

/// One smoothing fit: `api` is the ledger arm, "splrep" or "UnivariateSpline".
#[derive(Debug, Clone, Serialize)]
struct SmoothingCase {
    case_id: String,
    api: &'static str,
    x: Vec<f64>,
    y: Vec<f64>,
    k: usize,
    s: f64,
    x_eval: Vec<f64>,
}

/// SciPy's knots (`splrep`'s full `t`, or `UnivariateSpline.get_knots()`) and values (the
/// spline on `x_eval`, then `get_residual()` for UnivariateSpline); `None` when SciPy raised
/// or returned a non-finite entry.
#[derive(Debug, Clone, Deserialize)]
struct SmoothingOracleResult {
    case_id: String,
    knots: Option<Vec<f64>>,
    values: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
struct ParametricCase {
    case_id: String,
    points: Vec<Vec<f64>>,
    k: usize,
    s: f64,
    u_eval: Vec<f64>,
    expect_error: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct ParametricOracleResult {
    case_id: String,
    knots: Option<Vec<f64>>,
    /// Parameters, coordinate-major coefficients, evaluated coordinates, then
    /// the total squared residual. Counts are checked before any comparison.
    values: Option<Vec<f64>>,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct RbfCase {
    case_id: String,
    points: Vec<Vec<f64>>,
    values: Vec<f64>,
    queries: Vec<Vec<f64>>,
    kernel: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    epsilon: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    degree: Option<i32>,
    tolerance: f64,
}

#[derive(Debug, Deserialize)]
struct RbfOracleResult {
    case_id: String,
    status: String,
    result_kind: String,
    result: RbfOracleValues,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RbfOracleValues {
    values: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct OracleResult {
    case_id: String,
    values: Option<Vec<f64>>,
    value: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    method: String,
    rust_values: Vec<f64>,
    scipy_values: Vec<f64>,
    max_diff: f64,
    tolerance: f64,
    pass: bool,
}

#[derive(Debug, Clone, Serialize)]
struct DiffLog {
    test_id: String,
    category: String,
    case_count: usize,
    compared: BTreeMap<String, ArmCounts>,
    max_abs_diff: f64,
    tolerance: f64,
    pass: bool,
    timestamp_ms: u128,
    duration_ns: u128,
    cases: Vec<CaseDiff>,
}

fn output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/artifacts/{PACKET_ID}/diff"))
}

fn ensure_output_dir() {
    fs::create_dir_all(output_dir()).expect("create interpolate diff output dir");
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}

fn emit_log(log: &DiffLog) {
    ensure_output_dir();
    let path = output_dir().join(format!("{}.json", log.test_id));
    let json = serde_json::to_string_pretty(log).expect("serialize interpolate diff log");
    fs::write(path, json).expect("write interpolate diff log");
}

fn assert_complete_oracle_results<T>(
    test_id: &str,
    expected_case_ids: impl IntoIterator<Item = String>,
    oracle_results: &HashMap<String, T>,
) {
    let expected_case_ids: Vec<String> = expected_case_ids.into_iter().collect();
    assert_eq!(
        oracle_results.len(),
        expected_case_ids.len(),
        "{test_id} SciPy oracle returned partial or duplicate coverage"
    );

    let missing_oracle_cases: Vec<&str> = expected_case_ids
        .iter()
        .filter(|case_id| !oracle_results.contains_key(case_id.as_str()))
        .map(String::as_str)
        .collect();
    assert!(
        missing_oracle_cases.is_empty(),
        "{test_id} missing SciPy interpolate oracle results: {:?}",
        missing_oracle_cases
    );

    let unexpected_oracle_cases: Vec<&str> = oracle_results
        .keys()
        .map(String::as_str)
        .filter(|case_id| !expected_case_ids.iter().any(|expected| expected == case_id))
        .collect();
    assert!(
        unexpected_oracle_cases.is_empty(),
        "{test_id} unexpected SciPy interpolate oracle results: {:?}",
        unexpected_oracle_cases
    );
}

fn assert_all_cases_compared(test_id: &str, compared: usize, expected: usize) {
    assert_eq!(
        compared, expected,
        "{test_id} compared {compared} of {expected} cases"
    );
}

fn interp1d_cases() -> Vec<Interp1dCase> {
    vec![
        Interp1dCase {
            case_id: "linear_simple".into(),
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![0.0, 1.0, 4.0, 9.0, 16.0],
            x_new: vec![0.5, 1.5, 2.5, 3.5],
        },
        Interp1dCase {
            case_id: "linear_sine".into(),
            x: (0..=10).map(|i| i as f64 * 0.5).collect(),
            y: (0..=10).map(|i| (i as f64 * 0.5).sin()).collect(),
            x_new: vec![0.25, 0.75, 1.25, 2.5, 3.75, 4.25],
        },
        Interp1dCase {
            case_id: "linear_exp".into(),
            x: vec![0.0, 0.5, 1.0, 1.5, 2.0],
            y: vec![1.0, 1.6487, std::f64::consts::E, 4.4817, 7.3891],
            x_new: vec![0.25, 0.75, 1.25, 1.75],
        },
    ]
}

fn lagrange_cases() -> Vec<LagrangeCase> {
    vec![
        LagrangeCase {
            case_id: "lagrange_quad".into(),
            xi: vec![0.0, 1.0, 2.0],
            yi: vec![0.0, 1.0, 4.0],
            x_eval: 1.5,
        },
        LagrangeCase {
            case_id: "lagrange_cubic".into(),
            xi: vec![0.0, 1.0, 2.0, 3.0],
            yi: vec![0.0, 1.0, 8.0, 27.0],
            x_eval: 1.5,
        },
        LagrangeCase {
            case_id: "lagrange_sin".into(),
            xi: vec![0.0, 1.0, 2.0, 3.0],
            yi: vec![0.0, 0.8415, 0.9093, 0.1411],
            x_eval: 0.5,
        },
    ]
}

fn polyfit_cases() -> Vec<PolyfitCase> {
    vec![
        PolyfitCase {
            case_id: "polyfit_linear".into(),
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![1.0, 3.0, 5.0, 7.0, 9.0],
            deg: 1,
            x_eval: 2.5,
        },
        PolyfitCase {
            case_id: "polyfit_quad".into(),
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![0.0, 1.0, 4.0, 9.0, 16.0],
            deg: 2,
            x_eval: 2.5,
        },
        PolyfitCase {
            case_id: "polyfit_cubic".into(),
            x: vec![-1.0, 0.0, 1.0, 2.0],
            y: vec![-1.0, 0.0, 1.0, 8.0],
            deg: 3,
            x_eval: 0.5,
        },
    ]
}

fn spline_cases() -> Vec<SplineCase> {
    vec![
        SplineCase {
            case_id: "spline_cubic_sin".into(),
            x: (0..=8).map(|i| i as f64 * 0.5).collect(),
            y: (0..=8).map(|i| (i as f64 * 0.5).sin()).collect(),
            k: 3,
            x_eval: vec![0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75],
        },
        SplineCase {
            case_id: "spline_cubic_poly".into(),
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            y: vec![0.0, 1.0, 4.0, 9.0, 16.0, 25.0],
            k: 3,
            x_eval: vec![0.5, 1.5, 2.5, 3.5, 4.5],
        },
    ]
}

/// Deterministic noise in [-1, 1); the doubles reach SciPy unchanged over JSON.
fn smoothing_noise(i: usize) -> f64 {
    ((i * 7919 + 13) % 101) as f64 / 50.5 - 1.0
}

fn smoothing_grid(m: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..m)
        .map(|i| lo + (hi - lo) * i as f64 / (m - 1) as f64)
        .collect()
}

/// Six data sets, each with the range of s it is swept over: a noisy sine, a Gaussian with a
/// ripple, a noisy line, a noisy step, non-uniform x, and tied x (each abscissa twice).
/// `splrep` runs k = 1, 2, 3, 5 at the ends and middle of the range (12 cases per data set);
/// `UnivariateSpline` (k = 3) sweeps 12 geometric s values, so both arms have 72 cases. The
/// sweep covers least-squares polynomials (ier -2), many-knot fits that use up
/// UnivariateSpline's initial `nest = m // 2` (scipy's `_reset_nest`), and ties.
fn smoothing_cases() -> Vec<SmoothingCase> {
    let noisy = |x: &[f64], f: fn(f64) -> f64, amp: f64| -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, &v)| f(v) + amp * smoothing_noise(i))
            .collect()
    };
    let mut sets: Vec<(&str, Vec<f64>, Vec<f64>, f64, f64)> = Vec::new();
    let x = smoothing_grid(50, 0.0, 10.0);
    sets.push(("sin50", x.clone(), noisy(&x, f64::sin, 0.1), 0.05, 2.0));
    let x = smoothing_grid(31, -3.0, 3.0);
    let gauss = |v: f64| (-v * v).exp() + 0.05 * (7.0 * v).cos();
    sets.push(("gauss31", x.clone(), noisy(&x, gauss, 0.0), 0.01, 2.0));
    let x = smoothing_grid(40, 0.0, 5.0);
    sets.push((
        "line40",
        x.clone(),
        noisy(&x, |v| 2.0 * v + 1.0, 0.3),
        0.5,
        10.0,
    ));
    let x = smoothing_grid(60, 0.0, 1.0);
    let step = |v: f64| (40.0 * (v - 0.5)).tanh();
    sets.push(("step60", x.clone(), noisy(&x, step, 0.02), 0.001, 1.0));
    let x: Vec<f64> = (0..45)
        .map(|i| 10.0 * (f64::from(i) / 44.0).powf(1.5))
        .collect();
    let decay = |v: f64| v.cos() * (-v / 5.0).exp();
    sets.push(("nonunif45", x.clone(), noisy(&x, decay, 0.05), 0.01, 0.5));
    let x: Vec<f64> = (0..30).map(|i| (i / 2) as f64 * (4.0 / 14.0)).collect();
    sets.push(("ties30", x.clone(), noisy(&x, f64::sin, 0.05), 0.1, 1.0));

    let mut cases = Vec::new();
    for (name, x, y, lo, hi) in sets {
        let x_eval = smoothing_grid(25, x[0], x[x.len() - 1]);
        let s_at = |j: usize| lo * (hi / lo).powf(j as f64 / 11.0);
        let mut push = |api: &'static str, k: usize, j: usize| {
            cases.push(SmoothingCase {
                case_id: format!("{name}_{api}_k{k}_s{j}"),
                api,
                x: x.clone(),
                y: y.clone(),
                k,
                s: s_at(j),
                x_eval: x_eval.clone(),
            });
        };
        for j in [0, 5, 11] {
            for k in [1, 2, 3, 5] {
                push("splrep", k, j);
            }
        }
        for j in 0..12 {
            push("UnivariateSpline", 3, j);
        }
    }
    cases
}

fn parametric_cases() -> Vec<ParametricCase> {
    use std::f64::consts::PI;

    let circle = smoothing_grid(15, 0.0, 1.0);
    let helix = smoothing_grid(31, 0.0, 4.0);
    let irregular: Vec<f64> = (0..25).map(|i| (f64::from(i) / 24.0).powf(1.7)).collect();
    let scalar = smoothing_grid(17, 0.0, 5.0);
    let curves = [
        (
            "circle15",
            vec![
                circle
                    .iter()
                    .map(|&t| (2.0 * PI * t).cos() + 0.05 * (20.0 * t).sin())
                    .collect(),
                circle.iter().map(|&t| (2.0 * PI * t).sin()).collect(),
            ],
        ),
        (
            "helix31",
            vec![
                helix.iter().map(|&t| t.cos()).collect(),
                helix.iter().map(|&t| t.sin()).collect(),
                helix
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| t + 0.03 * smoothing_noise(i))
                    .collect(),
            ],
        ),
        (
            "irregular25",
            vec![
                irregular.clone(),
                irregular
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (9.0 * t).sin() + 0.04 * smoothing_noise(i))
                    .collect(),
            ],
        ),
        (
            "scalar17",
            vec![
                scalar
                    .iter()
                    .map(|&t| t.sin() + 0.07 * (8.0 * t).cos())
                    .collect(),
            ],
        ),
    ];
    let mut cases = Vec::new();
    for (name, points) in curves {
        for k in 1..=5 {
            for (index, s) in [0.0, 1e-5, 0.01, 0.25, 100.0].into_iter().enumerate() {
                cases.push(ParametricCase {
                    case_id: format!("{name}_k{k}_s{index}"),
                    points: points.clone(),
                    k,
                    s,
                    u_eval: smoothing_grid(29, 0.0, 1.0),
                    expect_error: false,
                });
            }
        }
    }
    for (name, points, k, s) in [
        ("empty", vec![vec![]], 3, 0.0),
        ("empty_smoothing", vec![vec![]], 3, 0.1),
        (
            "ragged",
            vec![vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0]],
            3,
            0.1,
        ),
        ("too_short", vec![vec![0.0, 1.0, 2.0]], 3, 0.1),
        ("degree_zero", vec![vec![0.0, 1.0, 2.0, 3.0]], 0, 0.1),
        (
            "degree_six",
            vec![vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]],
            6,
            0.1,
        ),
        ("negative_budget", vec![vec![0.0, 1.0, 2.0, 3.0]], 3, -0.1),
        ("repeated_point", vec![vec![0.0, 1.0, 1.0, 2.0]], 3, 0.1),
        ("constant_curve", vec![vec![1.0; 6]], 3, 0.1),
        (
            "too_many_dimensions",
            vec![vec![0.0, 1.0, 2.0, 3.0]; 11],
            3,
            0.1,
        ),
    ] {
        cases.push(ParametricCase {
            case_id: name.into(),
            points,
            k,
            s,
            u_eval: vec![0.0, 0.5, 1.0],
            expect_error: true,
        });
    }
    cases
}

fn rbf_cases() -> Vec<RbfCase> {
    let points: Vec<Vec<f64>> = (0..9).map(|i| vec![i as f64 / 8.0]).collect();
    let values: Vec<f64> = points.iter().map(|point| 2.0 * point[0] + 1.0).collect();
    let queries = vec![vec![1.5], vec![2.0], vec![3.0]];
    vec![
        RbfCase {
            case_id: "linear_default_constant_tail".into(),
            points: points.clone(),
            values: values.clone(),
            queries: queries.clone(),
            kernel: "linear".into(),
            epsilon: None,
            degree: None,
            tolerance: 1.0e-10,
        },
        RbfCase {
            case_id: "thin_plate_default_linear_tail".into(),
            points: points.clone(),
            values: values.clone(),
            queries: queries.clone(),
            kernel: "thin_plate_spline".into(),
            epsilon: None,
            degree: None,
            tolerance: 1.0e-10,
        },
        RbfCase {
            case_id: "thin_plate_explicit_degree_minus_one".into(),
            points,
            values,
            queries,
            kernel: "thin_plate_spline".into(),
            epsilon: None,
            degree: Some(-1),
            tolerance: 1.0e-5,
        },
    ]
}

fn rbf_kernel(name: &str) -> RbfKernel {
    match name {
        "linear" => RbfKernel::Linear,
        "thin_plate_spline" => RbfKernel::ThinPlateSpline,
        _ => unreachable!("RBF fixture uses a supported kernel"),
    }
}

fn run_scipy_rbf_oracle(case: &RbfCase) -> RbfOracleResult {
    let oracle =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python_oracle/scipy_interpolate_oracle.py");
    let mut child = fsci_conformance::scipy_oracle_command()
        .arg(oracle)
        .arg("--rbf-live")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn live SciPy RBF oracle");
    child
        .stdin
        .take()
        .expect("access RBF oracle stdin")
        .write_all(
            format!(
                "{}\n",
                serde_json::to_string(case).expect("serialize RBF case")
            )
            .as_bytes(),
        )
        .expect("write RBF oracle case");
    let output = child
        .wait_with_output()
        .expect("wait for live SciPy RBF oracle");
    assert!(
        output.status.success(),
        "live SciPy RBF oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("RBF oracle emitted UTF-8");
    let mut lines = stdout.lines();
    let ready = lines.next().expect("RBF oracle READY line");
    assert!(
        ready.contains("genuine=True"),
        "RBF oracle must use genuine SciPy: {ready}"
    );
    let response = lines.next().expect("RBF oracle response");
    assert!(
        lines.next().is_none(),
        "unexpected RBF oracle output: {stdout}"
    );
    serde_json::from_str(response).expect("parse live SciPy RBF response")
}

fn run_scipy_interp1d_oracle(cases: &[Interp1dCase]) -> HashMap<String, Vec<f64>> {
    let python_code = r#"
import sys
import json
import numpy as np
from scipy import interpolate

cases = json.loads(sys.stdin.read())
results = []
for case in cases:
    x = np.array(case['x'])
    y = np.array(case['y'])
    x_new = np.array(case['x_new'])
    try:
        f = interpolate.interp1d(x, y, kind='linear')
        vals = f(x_new).tolist()
        results.append({'case_id': case['case_id'], 'values': vals, 'value': None})
    except Exception:
        results.append({'case_id': case['case_id'], 'values': None, 'value': None})
print(json.dumps(results))
"#;

    let json_input = serde_json::to_string(cases).expect("serialize interp1d cases");
    let mut child = fsci_conformance::scipy_oracle_command()
        .args(["-c", python_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 oracle");

    child
        .stdin
        .take()
        .expect("access stdin")
        .write_all(json_input.as_bytes())
        .expect("write to stdin");

    let output = child.wait_with_output().expect("wait for python3");
    if !output.status.success() {
        eprintln!(
            "scipy interp1d oracle stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return HashMap::new();
    }

    let results: Vec<OracleResult> =
        serde_json::from_slice(&output.stdout).expect("parse oracle output");

    results
        .into_iter()
        .filter_map(|r| r.values.map(|v| (r.case_id, v)))
        .collect()
}

fn run_scipy_lagrange_oracle(cases: &[LagrangeCase]) -> HashMap<String, f64> {
    let python_code = r#"
import sys
import json
import numpy as np
from scipy import interpolate

cases = json.loads(sys.stdin.read())
results = []
for case in cases:
    xi = np.array(case['xi'])
    yi = np.array(case['yi'])
    x_eval = case['x_eval']
    try:
        poly = interpolate.lagrange(xi, yi)
        val = float(np.polyval(poly, x_eval))
        results.append({'case_id': case['case_id'], 'values': None, 'value': val})
    except Exception:
        results.append({'case_id': case['case_id'], 'values': None, 'value': None})
print(json.dumps(results))
"#;

    let json_input = serde_json::to_string(cases).expect("serialize lagrange cases");
    let mut child = fsci_conformance::scipy_oracle_command()
        .args(["-c", python_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 oracle");

    child
        .stdin
        .take()
        .expect("access stdin")
        .write_all(json_input.as_bytes())
        .expect("write to stdin");

    let output = child.wait_with_output().expect("wait for python3");
    if !output.status.success() {
        eprintln!(
            "scipy lagrange oracle stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return HashMap::new();
    }

    let results: Vec<OracleResult> =
        serde_json::from_slice(&output.stdout).expect("parse oracle output");

    results
        .into_iter()
        .filter_map(|r| r.value.map(|v| (r.case_id, v)))
        .collect()
}

fn run_scipy_polyfit_oracle(cases: &[PolyfitCase]) -> HashMap<String, f64> {
    let python_code = r#"
import sys
import json
import numpy as np

cases = json.loads(sys.stdin.read())
results = []
for case in cases:
    x = np.array(case['x'])
    y = np.array(case['y'])
    deg = case['deg']
    x_eval = case['x_eval']
    try:
        coeffs = np.polyfit(x, y, deg)
        val = float(np.polyval(coeffs, x_eval))
        results.append({'case_id': case['case_id'], 'values': None, 'value': val})
    except Exception:
        results.append({'case_id': case['case_id'], 'values': None, 'value': None})
print(json.dumps(results))
"#;

    let json_input = serde_json::to_string(cases).expect("serialize polyfit cases");
    let mut child = fsci_conformance::scipy_oracle_command()
        .args(["-c", python_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 oracle");

    child
        .stdin
        .take()
        .expect("access stdin")
        .write_all(json_input.as_bytes())
        .expect("write to stdin");

    let output = child.wait_with_output().expect("wait for python3");
    if !output.status.success() {
        eprintln!(
            "scipy polyfit oracle stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return HashMap::new();
    }

    let results: Vec<OracleResult> =
        serde_json::from_slice(&output.stdout).expect("parse oracle output");

    results
        .into_iter()
        .filter_map(|r| r.value.map(|v| (r.case_id, v)))
        .collect()
}

fn run_scipy_spline_oracle(cases: &[SplineCase]) -> HashMap<String, Vec<f64>> {
    let python_code = r#"
import sys
import json
import numpy as np
from scipy import interpolate

cases = json.loads(sys.stdin.read())
results = []
for case in cases:
    x = np.array(case['x'])
    y = np.array(case['y'])
    k = case['k']
    x_eval = np.array(case['x_eval'])
    try:
        tck = interpolate.splrep(x, y, k=k, s=0)
        vals = interpolate.splev(x_eval, tck).tolist()
        results.append({'case_id': case['case_id'], 'values': vals, 'value': None})
    except Exception as e:
        results.append({'case_id': case['case_id'], 'values': None, 'value': None})
print(json.dumps(results))
"#;

    let json_input = serde_json::to_string(cases).expect("serialize spline cases");
    let mut child = fsci_conformance::scipy_oracle_command()
        .args(["-c", python_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 oracle");

    child
        .stdin
        .take()
        .expect("access stdin")
        .write_all(json_input.as_bytes())
        .expect("write to stdin");

    let output = child.wait_with_output().expect("wait for python3");
    if !output.status.success() {
        eprintln!(
            "scipy spline oracle stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return HashMap::new();
    }

    let results: Vec<OracleResult> =
        serde_json::from_slice(&output.stdout).expect("parse oracle output");

    results
        .into_iter()
        .filter_map(|r| r.values.map(|v| (r.case_id, v)))
        .collect()
}

/// Every case's SciPy result by case id, `None` fields where SciPy raised. Empty when the
/// oracle could not run.
fn run_scipy_smoothing_oracle(cases: &[SmoothingCase]) -> HashMap<String, SmoothingOracleResult> {
    let python_code = r#"
import sys
import json
import math
import warnings
import numpy as np
from scipy import interpolate

# FITPACK's ier 1-3 are RuntimeWarnings (splrep) or UserWarnings (UnivariateSpline); scipy still
# returns the fit, and so does fsci.
warnings.simplefilter('ignore')

def finite_list(values):
    out = [float(v) for v in values]
    return out if all(math.isfinite(v) for v in out) else None

cases = json.loads(sys.stdin.read())
results = []
for case in cases:
    x = np.array(case['x'])
    y = np.array(case['y'])
    x_eval = np.array(case['x_eval'])
    try:
        if case['api'] == 'splrep':
            tck = interpolate.splrep(x, y, k=case['k'], s=case['s'])
            knots = tck[0]
            values = list(interpolate.splev(x_eval, tck))
        else:
            spl = interpolate.UnivariateSpline(x, y, k=case['k'], s=case['s'])
            knots = spl.get_knots()
            values = list(spl(x_eval)) + [spl.get_residual()]
        results.append({'case_id': case['case_id'], 'knots': finite_list(knots),
                        'values': finite_list(values)})
    except Exception:
        results.append({'case_id': case['case_id'], 'knots': None, 'values': None})
print(json.dumps(results))
"#;

    let json_input = serde_json::to_string(cases).expect("serialize smoothing cases");
    let mut child = fsci_conformance::scipy_oracle_command()
        .args(["-c", python_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 oracle");

    child
        .stdin
        .take()
        .expect("access stdin")
        .write_all(json_input.as_bytes())
        .expect("write to stdin");

    let output = child.wait_with_output().expect("wait for python3");
    if !output.status.success() {
        eprintln!(
            "scipy smoothing oracle stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return HashMap::new();
    }

    let results: Vec<SmoothingOracleResult> =
        serde_json::from_slice(&output.stdout).expect("parse oracle output");

    results
        .into_iter()
        .map(|r| (r.case_id.clone(), r))
        .collect()
}

fn run_scipy_parametric_oracle(
    cases: &[ParametricCase],
) -> HashMap<String, ParametricOracleResult> {
    let python_code = r#"
import sys
import json
import warnings
import numpy as np
import scipy
from scipy import interpolate

warnings.simplefilter('ignore')
print(f"splprep oracle: scipy={scipy.__version__} numpy={np.__version__}", file=sys.stderr)
results = []
for case in json.load(sys.stdin):
    result = {'case_id': case['case_id'], 'knots': None, 'values': None, 'error': None}
    try:
        points = np.array(case['points'], dtype=float)
        tck, u = interpolate.splprep(points, k=case['k'], s=case['s'])
        t, c, k = tck
        assert len(c) == len(points)
        assert all(len(coordinate) == len(t) - k - 1 for coordinate in c)
        values = list(u)
        for coordinate in c:
            values.extend(coordinate)
        values.extend(np.asarray(interpolate.splev(case['u_eval'], tck)).ravel())
        fitted = np.asarray(interpolate.splev(u, tck))
        values.append(float(np.sum((fitted - points)**2)))
        if not np.isfinite(t).all() or not np.isfinite(values).all():
            raise ValueError('nonfinite result for a finite parametric case')
        result['knots'] = [float(v) for v in t]
        result['values'] = [float(v) for v in values]
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    results.append(result)
print(json.dumps(results, allow_nan=False))
"#;
    let mut child = fsci_conformance::scipy_oracle_command()
        .args(["-c", python_code])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn splprep oracle");
    child
        .stdin
        .take()
        .expect("access oracle stdin")
        .write_all(
            serde_json::to_string(cases)
                .expect("serialize parametric cases")
                .as_bytes(),
        )
        .expect("write parametric cases");
    let output = child.wait_with_output().expect("wait for splprep oracle");
    eprintln!("{}", String::from_utf8_lossy(&output.stderr));
    if !output.status.success() {
        return HashMap::new();
    }
    let results: Vec<ParametricOracleResult> =
        serde_json::from_slice(&output.stdout).expect("parse splprep oracle");
    results
        .into_iter()
        .map(|result| (result.case_id.clone(), result))
        .collect()
}

/// Legacy splprep must retain FITPACK's shared residual budget and stored
/// interval-residual knot policy. The 100 finite cases cover interpolation,
/// adaptive smoothing, and the polynomial limit in 1D/2D/3D for every degree.
#[test]
fn diff_splprep_parametric_smoothing() {
    let start = Instant::now();
    let cases = parametric_cases();
    let oracle = run_scipy_parametric_oracle(&cases);
    if oracle.is_empty() {
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "splprep SciPy oracle is required"
        );
        eprintln!("skipping splprep diff: SciPy oracle unavailable");
        return;
    }
    assert_complete_oracle_results(
        "splprep_parametric_smoothing",
        cases.iter().map(|case| case.case_id.clone()),
        &oracle,
    );
    let mut ledger = CompareLedger::new("diff_splprep_parametric_smoothing", &["splprep"]);
    let mut diffs = Vec::new();
    let mut max_diff = 0.0_f64;
    let mut all_pass = true;
    for case in &cases {
        let scipy = &oracle[&case.case_id];
        let rust = splprep(&case.points, case.k, case.s);
        if case.expect_error {
            assert!(
                scipy.error.is_some(),
                "{}: expected SciPy to reject this input",
                case.case_id
            );
            let pass = rust.is_err();
            ledger.expected_raise("splprep", &case.case_id, pass);
            all_pass &= pass;
            diffs.push(CaseDiff {
                case_id: case.case_id.clone(),
                method: "splprep error".into(),
                rust_values: Vec::new(),
                scipy_values: Vec::new(),
                max_diff: 0.0,
                tolerance: 0.0,
                pass,
            });
            continue;
        }
        let rust = rust.ok().map(|((knots, coefficients, k), parameters)| {
            assert_eq!(parameters.len(), case.points[0].len(), "{}", case.case_id);
            assert_eq!(coefficients.len(), case.points.len(), "{}", case.case_id);
            assert_eq!(k, case.k);
            let ncoef = knots.len() - k - 1;
            assert!(
                coefficients
                    .iter()
                    .all(|coordinate| coordinate.len() == ncoef)
            );
            let mut values = parameters.clone();
            values.extend(coefficients.iter().flatten().copied());
            let mut residual = 0.0;
            for (dimension, coordinate) in coefficients.into_iter().enumerate() {
                let spline =
                    BSpline::new(knots.clone(), coordinate, k).expect("valid returned spline");
                values.extend(spline.eval_many(&case.u_eval));
                for (&u, &value) in parameters.iter().zip(&case.points[dimension]) {
                    residual += (spline.eval(u) - value).powi(2);
                }
            }
            // Non-polynomial fits meet one aggregate budget, not one per
            // coordinate. Interpolation has only rounding residual.
            assert!(
                residual <= 1.001 * case.s + 1e-12,
                "{}: residual {residual} exceeds s={}",
                case.case_id,
                case.s
            );
            values.push(residual);
            (knots, values)
        });
        let Some((scipy_values, rust_values)) = ledger.slices(
            "splprep",
            &case.case_id,
            scipy.values.as_deref(),
            rust.as_ref().map(|(_, values)| values.as_slice()),
        ) else {
            eprintln!("{}: oracle error {:?}", case.case_id, scipy.error);
            continue;
        };
        let scipy_knots = scipy.knots.as_deref().expect("finite oracle knots");
        let rust_knots = &rust.as_ref().expect("finite Rust result").0;
        let knots_match = rust_knots.len() == scipy_knots.len()
            && rust_knots
                .iter()
                .zip(scipy_knots)
                .all(|(a, b)| (a - b).abs() <= 1e-12);
        let error = rust_values
            .iter()
            .zip(scipy_values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let pass = knots_match && error <= INTERP_TOL;
        if !pass {
            eprintln!(
                "{}: error={error}, fsci knots={rust_knots:?}, scipy knots={scipy_knots:?}",
                case.case_id
            );
        }
        ledger.compared("splprep", &case.case_id, pass);
        max_diff = max_diff.max(error);
        all_pass &= pass;
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            method: "splprep".into(),
            rust_values: rust_values.to_vec(),
            scipy_values: scipy_values.to_vec(),
            max_diff: error,
            tolerance: INTERP_TOL,
            pass,
        });
    }
    let log = DiffLog {
        test_id: "splprep_parametric_smoothing".into(),
        category: "interpolate".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_diff,
        tolerance: INTERP_TOL,
        pass: all_pass && diffs.len() == cases.len(),
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs,
    };
    emit_log(&log);
    assert_all_cases_compared("splprep_parametric_smoothing", log.case_count, cases.len());
    ledger.finish(cases.len());
    eprintln!(
        "splprep: compared {} cases, maximum absolute error {max_diff:e}",
        cases.len()
    );
}

#[test]
fn diff_interp1d_linear() {
    let start = Instant::now();
    let cases = interp1d_cases();
    let scipy_results = run_scipy_interp1d_oracle(&cases);

    if scipy_results.is_empty() && std::env::var(REQUIRE_SCIPY_ENV).is_ok() {
        panic!("scipy oracle required but not available");
    }
    if scipy_results.is_empty() {
        eprintln!("skipping interp1d diff: scipy oracle not available");
        return;
    }
    assert_complete_oracle_results(
        "interp1d_linear",
        cases.iter().map(|case| case.case_id.clone()),
        &scipy_results,
    );

    let mut diffs = Vec::new();
    let mut max_diff = 0.0f64;
    let mut all_pass = true;
    let mut ledger = CompareLedger::new("diff_interp1d_linear", &["interp1d_linear"]);

    for case in &cases {
        let rust_vals = interp1d_linear(&case.x, &case.y, &case.x_new).ok();
        let Some((scipy_vals, rust_vals)) = ledger.slices(
            "interp1d_linear",
            &case.case_id,
            scipy_results.get(&case.case_id).map(Vec::as_slice),
            rust_vals.as_deref(),
        ) else {
            continue;
        };

        let case_max_diff = rust_vals
            .iter()
            .zip(scipy_vals.iter())
            .map(|(r, s)| (r - s).abs())
            .fold(0.0, f64::max);
        let pass = rust_vals.len() == scipy_vals.len() && case_max_diff <= INTERP_TOL;
        ledger.compared("interp1d_linear", &case.case_id, pass);
        max_diff = max_diff.max(case_max_diff);
        all_pass = all_pass && pass;
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            method: "interp1d_linear".into(),
            rust_values: rust_vals.to_vec(),
            scipy_values: scipy_vals.to_vec(),
            max_diff: case_max_diff,
            tolerance: INTERP_TOL,
            pass,
        });
    }
    all_pass = all_pass && diffs.len() == cases.len();

    let log = DiffLog {
        test_id: "interp1d_linear".into(),
        category: "interpolate".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_diff,
        tolerance: INTERP_TOL,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs,
    };

    emit_log(&log);
    assert_all_cases_compared("interp1d_linear", log.case_count, cases.len());
    assert!(all_pass, "interp1d_linear diff failed: max_diff={max_diff}");
    ledger.finish(cases.len());
}

#[test]
fn diff_lagrange() {
    let start = Instant::now();
    let cases = lagrange_cases();
    let scipy_results = run_scipy_lagrange_oracle(&cases);

    if scipy_results.is_empty() && std::env::var(REQUIRE_SCIPY_ENV).is_ok() {
        panic!("scipy oracle required but not available");
    }
    if scipy_results.is_empty() {
        eprintln!("skipping lagrange diff: scipy oracle not available");
        return;
    }
    assert_complete_oracle_results(
        "lagrange",
        cases.iter().map(|case| case.case_id.clone()),
        &scipy_results,
    );

    let mut diffs = Vec::new();
    let mut max_diff = 0.0f64;
    let mut all_pass = true;
    let mut ledger = CompareLedger::new("diff_lagrange", &["lagrange"]);

    for case in &cases {
        let rust_val = lagrange(&case.xi, &case.yi)
            .ok()
            .map(|coeffs| polyval(&coeffs, case.x_eval));
        let Some((scipy_val, rust_val)) = ledger.pair(
            "lagrange",
            &case.case_id,
            scipy_results.get(&case.case_id).copied(),
            rust_val,
        ) else {
            continue;
        };
        let abs_diff = (rust_val - scipy_val).abs();
        let pass = abs_diff <= POLY_TOL;
        ledger.compared("lagrange", &case.case_id, pass);
        max_diff = max_diff.max(abs_diff);
        all_pass = all_pass && pass;
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            method: "lagrange".into(),
            rust_values: vec![rust_val],
            scipy_values: vec![scipy_val],
            max_diff: abs_diff,
            tolerance: POLY_TOL,
            pass,
        });
    }
    all_pass = all_pass && diffs.len() == cases.len();

    let log = DiffLog {
        test_id: "lagrange".into(),
        category: "interpolate".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_diff,
        tolerance: POLY_TOL,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs,
    };

    emit_log(&log);
    assert_all_cases_compared("lagrange", log.case_count, cases.len());
    assert!(all_pass, "lagrange diff failed: max_diff={max_diff}");
    ledger.finish(cases.len());
}

#[test]
fn diff_polyfit() {
    let start = Instant::now();
    let cases = polyfit_cases();
    let scipy_results = run_scipy_polyfit_oracle(&cases);

    if scipy_results.is_empty() && std::env::var(REQUIRE_SCIPY_ENV).is_ok() {
        panic!("scipy oracle required but not available");
    }
    if scipy_results.is_empty() {
        eprintln!("skipping polyfit diff: scipy oracle not available");
        return;
    }
    assert_complete_oracle_results(
        "polyfit",
        cases.iter().map(|case| case.case_id.clone()),
        &scipy_results,
    );

    let mut diffs = Vec::new();
    let mut max_diff = 0.0f64;
    let mut all_pass = true;
    let mut ledger = CompareLedger::new("diff_polyfit", &["polyfit"]);

    for case in &cases {
        let rust_val = polyfit(&case.x, &case.y, case.deg)
            .ok()
            .map(|coeffs| polyval(&coeffs, case.x_eval));
        let Some((scipy_val, rust_val)) = ledger.pair(
            "polyfit",
            &case.case_id,
            scipy_results.get(&case.case_id).copied(),
            rust_val,
        ) else {
            continue;
        };
        let abs_diff = (rust_val - scipy_val).abs();
        let pass = abs_diff <= POLY_TOL;
        ledger.compared("polyfit", &case.case_id, pass);
        max_diff = max_diff.max(abs_diff);
        all_pass = all_pass && pass;
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            method: "polyfit".into(),
            rust_values: vec![rust_val],
            scipy_values: vec![scipy_val],
            max_diff: abs_diff,
            tolerance: POLY_TOL,
            pass,
        });
    }
    all_pass = all_pass && diffs.len() == cases.len();

    let log = DiffLog {
        test_id: "polyfit".into(),
        category: "interpolate".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_diff,
        tolerance: POLY_TOL,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs,
    };

    emit_log(&log);
    assert_all_cases_compared("polyfit", log.case_count, cases.len());
    assert!(all_pass, "polyfit diff failed: max_diff={max_diff}");
    ledger.finish(cases.len());
}

#[test]
fn diff_spline() {
    let start = Instant::now();
    let cases = spline_cases();
    let scipy_results = run_scipy_spline_oracle(&cases);

    if scipy_results.is_empty() && std::env::var(REQUIRE_SCIPY_ENV).is_ok() {
        panic!("scipy oracle required but not available");
    }
    if scipy_results.is_empty() {
        eprintln!("skipping spline diff: scipy oracle not available");
        return;
    }
    assert_complete_oracle_results(
        "spline",
        cases.iter().map(|case| case.case_id.clone()),
        &scipy_results,
    );

    let mut diffs = Vec::new();
    let mut max_diff = 0.0f64;
    let mut all_pass = true;
    let mut ledger = CompareLedger::new("diff_spline", &["splrep+splev"]);

    for case in &cases {
        let rust_vals = splrep(&case.x, &case.y, case.k, 0.0)
            .ok()
            .and_then(|tck| splev(&case.x_eval, &tck).ok());
        let Some((scipy_vals, rust_vals)) = ledger.slices(
            "splrep+splev",
            &case.case_id,
            scipy_results.get(&case.case_id).map(Vec::as_slice),
            rust_vals.as_deref(),
        ) else {
            continue;
        };

        let case_max_diff = rust_vals
            .iter()
            .zip(scipy_vals.iter())
            .map(|(r, s)| (r - s).abs())
            .fold(0.0, f64::max);
        let pass = rust_vals.len() == scipy_vals.len() && case_max_diff <= POLY_TOL;
        ledger.compared("splrep+splev", &case.case_id, pass);
        max_diff = max_diff.max(case_max_diff);
        all_pass = all_pass && pass;
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            method: "splrep+splev".into(),
            rust_values: rust_vals.to_vec(),
            scipy_values: scipy_vals.to_vec(),
            max_diff: case_max_diff,
            tolerance: POLY_TOL,
            pass,
        });
    }
    all_pass = all_pass && diffs.len() == cases.len();

    let log = DiffLog {
        test_id: "spline".into(),
        category: "interpolate".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_diff,
        tolerance: POLY_TOL,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs,
    };

    emit_log(&log);
    assert_all_cases_compared("spline", log.case_count, cases.len());
    assert!(all_pass, "spline diff failed: max_diff={max_diff}");
    ledger.finish(cases.len());
}

/// frankenscipy-c4oxk item 1: smoothing `splrep(x, y, k, s)` and `UnivariateSpline::new(x, y,
/// s)` with s > 0 against live `scipy.interpolate.splrep` / `UnivariateSpline`, which both run
/// FITPACK curfit (knot insertion until fp <= s, then the spline with fp = s). Knots must be
/// identical: curfit takes them from the abscissae (or, once they reach m + k + 1, from
/// midpoints of neighbours for even k), so a knot near SciPy's but not equal to it is a
/// different knot, not a small error. The spline on a 25-point grid, and UnivariateSpline's
/// `get_residual()` (FITPACK's fp), must agree within INTERP_TOL.
#[test]
fn diff_splrep_univariate_smoothing() {
    let start = Instant::now();
    let cases = smoothing_cases();
    let per_arm = cases.len() / 2;
    let scipy_results = run_scipy_smoothing_oracle(&cases);

    if scipy_results.is_empty() {
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "scipy oracle required but not available"
        );
        eprintln!("skipping splrep/UnivariateSpline smoothing diff: scipy oracle not available");
        return;
    }
    assert_complete_oracle_results(
        "splrep_univariate_smoothing",
        cases.iter().map(|case| case.case_id.clone()),
        &scipy_results,
    );

    let mut diffs = Vec::new();
    let mut max_diff = 0.0f64;
    let mut all_pass = true;
    let mut ledger = CompareLedger::new(
        "diff_splrep_univariate_smoothing",
        &["splrep", "UnivariateSpline"],
    );

    for case in &cases {
        // (knots, values): splrep's full t and splev on x_eval, or UnivariateSpline's
        // get_knots() and its values on x_eval followed by get_residual().
        let rust = if case.api == "splrep" {
            splrep(&case.x, &case.y, case.k, case.s)
                .ok()
                .and_then(|tck| {
                    let values = splev(&case.x_eval, &tck).ok()?;
                    Some((tck.0, values))
                })
        } else {
            UnivariateSpline::new(&case.x, &case.y, case.s)
                .ok()
                .map(|spl| {
                    let mut values = spl.eval_many(&case.x_eval);
                    values.push(spl.get_residual());
                    (spl.get_knots().to_vec(), values)
                })
        };
        let scipy = scipy_results.get(&case.case_id);
        let Some((scipy_vals, rust_vals)) = ledger.slices(
            case.api,
            &case.case_id,
            scipy.and_then(|r| r.values.as_deref()),
            rust.as_ref().map(|(_, values)| values.as_slice()),
        ) else {
            continue;
        };

        let scipy_knots = scipy.and_then(|r| r.knots.as_deref()).unwrap_or_default();
        let rust_knots = rust.as_ref().map_or(&[][..], |(knots, _)| knots.as_slice());
        let knots_match = rust_knots.len() == scipy_knots.len()
            && rust_knots
                .iter()
                .zip(scipy_knots)
                .all(|(r, s)| r.to_bits() == s.to_bits());
        if !knots_match {
            eprintln!(
                "{}: knots differ\n  fsci  {rust_knots:?}\n  scipy {scipy_knots:?}",
                case.case_id
            );
        }
        let case_max_diff = rust_vals
            .iter()
            .zip(scipy_vals.iter())
            .map(|(r, s)| (r - s).abs())
            .fold(0.0, f64::max);
        let pass = knots_match && case_max_diff <= INTERP_TOL;
        ledger.compared(case.api, &case.case_id, pass);
        max_diff = max_diff.max(case_max_diff);
        all_pass = all_pass && pass;
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            method: case.api.into(),
            rust_values: rust_vals.to_vec(),
            scipy_values: scipy_vals.to_vec(),
            max_diff: case_max_diff,
            tolerance: INTERP_TOL,
            pass,
        });
    }
    all_pass = all_pass && diffs.len() == cases.len();

    let log = DiffLog {
        test_id: "splrep_univariate_smoothing".into(),
        category: "interpolate".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_diff,
        tolerance: INTERP_TOL,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs,
    };

    emit_log(&log);
    assert_all_cases_compared("splrep_univariate_smoothing", log.case_count, cases.len());
    assert!(
        all_pass,
        "splrep/UnivariateSpline smoothing diff failed: max_diff={max_diff}"
    );
    ledger.finish(per_arm);
}

#[test]
fn diff_rbf_interpolator() {
    let cases = rbf_cases();
    let mut compared = 0;
    let mut ledger = CompareLedger::new("diff_rbf_interpolator", &["rbf_interpolator"]);
    for case in &cases {
        let kernel = rbf_kernel(&case.kernel);
        let rust = match case.degree {
            Some(degree) => RbfInterpolator::with_degree(
                &case.points,
                &case.values,
                kernel,
                case.epsilon.unwrap_or(1.0),
                degree,
            ),
            None => RbfInterpolator::new(
                &case.points,
                &case.values,
                kernel,
                case.epsilon.unwrap_or(1.0),
            ),
        }
        .expect("valid RBF fixture");
        let rust_values: Vec<f64> = case.queries.iter().map(|query| rust.eval(query)).collect();
        let scipy = run_scipy_rbf_oracle(case);
        assert_eq!(scipy.case_id, case.case_id, "oracle case identity");
        assert_eq!(scipy.status, "ok", "SciPy RBF result: {:?}", scipy.error);
        assert_eq!(scipy.result_kind, "vector", "SciPy RBF result kind");
        assert_eq!(
            rust_values.len(),
            scipy.result.values.len(),
            "{} output length",
            case.case_id
        );
        // The max fold below swallows a NaN fsci value; the ledger records it instead.
        let Some((scipy_values, rust_values)) = ledger.slices(
            "rbf_interpolator",
            &case.case_id,
            Some(scipy.result.values.as_slice()),
            Some(rust_values.as_slice()),
        ) else {
            continue;
        };
        let max_abs_diff = rust_values
            .iter()
            .zip(scipy_values)
            .map(|(rust, scipy)| (rust - scipy).abs())
            .fold(0.0_f64, f64::max);
        ledger.compared(
            "rbf_interpolator",
            &case.case_id,
            max_abs_diff <= case.tolerance,
        );
        assert!(
            max_abs_diff <= case.tolerance,
            "{} differs from live SciPy by {max_abs_diff:.3e}, tolerance {:.3e}; rust={rust_values:?}, scipy={:?}",
            case.case_id,
            case.tolerance,
            scipy.result.values,
        );
        compared += 1;
    }
    assert_all_cases_compared("rbf_interpolator", compared, cases.len());
    ledger.finish(cases.len());
}

/// Differential coverage for scipy.interpolate.NearestNDInterpolator.
///
/// The expected values are the SciPy nearest-site result for this fixture. Queries include an
/// exterior point because nearest interpolation extrapolates, unlike linear interpolation. The
/// first-value negative control ensures a stub that ignores query geometry cannot pass.
#[test]
fn diff_nearest_nd_interpolator() {
    let points = vec![
        vec![0.0, 0.0],
        vec![10.0, 0.0],
        vec![0.0, 10.0],
        vec![10.0, 10.0],
    ];
    let values = vec![1.0, 2.0, 3.0, 4.0];
    let queries = vec![
        vec![0.1, 0.2],
        vec![9.8, 0.3],
        vec![0.2, 9.7],
        vec![9.9, 9.9],
        vec![25.0, -4.0],
    ];
    // scipy.interpolate.NearestNDInterpolator(points, values)(queries)
    let scipy_expected = [1.0, 2.0, 3.0, 4.0, 2.0];
    let interpolator = NearestNDInterpolator::new(&points, &values).expect("valid fixture");
    let observed = interpolator.eval_many(&queries).expect("queries succeed");
    assert_eq!(observed, scipy_expected);

    // A naive implementation that always returns values[0] fails this negative control.
    let naive = vec![values[0]; queries.len()];
    assert_ne!(naive, scipy_expected);
}
