#![forbid(unsafe_code)]
//! Live SciPy differential coverage for the multivariate
//! normal `scipy.stats.multivariate_normal.pdf/logpdf`.
//!
//! Resolves [frankenscipy-j6gkc]. Cross-checks fsci's
//! `MultivariateNormal::pdf/logpdf` (Cholesky-based path) vs
//! scipy across 2D and 3D mean/cov fixtures.
//!
//! Also checks explicit diagonal covariance objects with singular support and
//! extreme positive variances. The absolute tolerance is 1e-12.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_stats::{Covariance, MultivariateNormal};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-007";
const ABS_TOL: f64 = 1.0e-12;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

#[derive(Debug, Clone, Serialize)]
struct PointCase {
    case_id: String,
    func: String,
    mean: Vec<f64>,
    cov: Vec<Vec<f64>>,
    diagonal: bool,
    x: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct OracleQuery {
    points: Vec<PointCase>,
}

#[derive(Debug, Clone, Deserialize)]
struct PointArm {
    case_id: String,
    value: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct OracleResult {
    points: Vec<PointArm>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    func: String,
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
    fs::create_dir_all(output_dir()).expect("create mvn diff output dir");
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn emit_log(log: &DiffLog) {
    ensure_output_dir();
    let path = output_dir().join(format!("{}.json", log.test_id));
    let json = serde_json::to_string_pretty(log).expect("serialize mvn diff log");
    fs::write(path, json).expect("write mvn diff log");
}

fn fsci_eval(case: &PointCase) -> Option<f64> {
    let dist = if case.diagonal {
        let diag: Vec<f64> = case.cov.iter().enumerate().map(|(i, row)| row[i]).collect();
        let cov = Covariance::from_diagonal(&diag).ok()?;
        MultivariateNormal::from_covariance(&case.mean, &cov)
    } else {
        MultivariateNormal::new(&case.mean, &case.cov)
    }
    .ok()?;
    let v = match case.func.as_str() {
        "pdf" => dist.pdf(&case.x).ok()?,
        "logpdf" => dist.logpdf(&case.x).ok()?,
        _ => return None,
    };
    if v.is_finite() { Some(v) } else { None }
}

fn generate_query() -> OracleQuery {
    // 4 fixtures: 2D identity, 2D rotated, 3D diagonal, 3D
    // correlated.
    let fixtures: Vec<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> = vec![
        // 2D identity, mean (0, 0)
        (
            vec![0.0, 0.0],
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![
                vec![0.0, 0.0],
                vec![1.0, 0.0],
                vec![0.5, 1.5],
                vec![-0.7, 0.3],
            ],
        ),
        // 2D rotated cov, mean (1, 2)
        (
            vec![1.0, 2.0],
            vec![vec![2.0, 0.5], vec![0.5, 1.5]],
            vec![
                vec![1.0, 2.0],
                vec![0.0, 1.0],
                vec![3.0, 4.0],
                vec![-1.0, 5.0],
            ],
        ),
        // 3D diagonal, mean (0, 0, 0)
        (
            vec![0.0, 0.0, 0.0],
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 2.0, 0.0],
                vec![0.0, 0.0, 0.5],
            ],
            vec![
                vec![0.0, 0.0, 0.0],
                vec![1.0, 1.0, 1.0],
                vec![-1.0, 0.5, 0.5],
                vec![2.0, -1.0, 0.0],
            ],
        ),
        // 3D correlated
        (
            vec![1.0, -1.0, 2.0],
            vec![
                vec![2.0, 0.3, 0.1],
                vec![0.3, 1.0, 0.2],
                vec![0.1, 0.2, 1.5],
            ],
            vec![
                vec![1.0, -1.0, 2.0],
                vec![0.0, 0.0, 0.0],
                vec![2.0, 0.0, 1.0],
                vec![-1.0, -2.0, 3.0],
            ],
        ),
    ];

    let mut points = Vec::new();
    for (i, (mean, cov, xs)) in fixtures.iter().enumerate() {
        for (j, x) in xs.iter().enumerate() {
            for func in ["pdf", "logpdf"] {
                points.push(PointCase {
                    case_id: format!("{func}_fix{i}_x{j}"),
                    func: func.to_string(),
                    mean: mean.clone(),
                    cov: cov.clone(),
                    diagonal: false,
                    x: x.clone(),
                });
            }
        }
    }
    for (name, variance, null_offset, func) in [
        ("singular_on", 4.0_f64, 0.0, "logpdf"),
        ("singular_off", 4.0, 0.25, "pdf"),
        ("tiny_on", 1e-240, 0.0, "logpdf"),
        ("huge_on", 1e240, 0.0, "logpdf"),
    ] {
        points.push(PointCase {
            case_id: name.to_string(),
            func: func.to_string(),
            mean: vec![0.0, -2.0],
            cov: vec![vec![variance, 0.0], vec![0.0, 0.0]],
            diagonal: true,
            x: vec![variance.sqrt(), -2.0 + null_offset],
        });
    }
    OracleQuery { points }
}

fn scipy_oracle_or_skip(query: &OracleQuery) -> Option<OracleResult> {
    let script = r#"
import json
import math
import sys
from scipy.stats import Covariance, multivariate_normal

def finite_or_none(v):
    try:
        v = float(v)
    except Exception:
        return None
    return v if math.isfinite(v) else None

q = json.load(sys.stdin)
points = []
for case in q["points"]:
    cid = case["case_id"]; func = case["func"]
    mean = case["mean"]; cov = case["cov"]; x = case["x"]
    try:
        if case["diagonal"]:
            cov = Covariance.from_diagonal([row[i] for i, row in enumerate(cov)])
        rv = multivariate_normal(mean=mean, cov=cov)
        if func == "pdf":   value = float(rv.pdf(x))
        elif func == "logpdf":value = float(rv.logpdf(x))
        else: value = None
        points.append({"case_id": cid, "value": finite_or_none(value)})
    except Exception:
        points.append({"case_id": cid, "value": None})
print(json.dumps({"points": points}))
"#;

    let query_json = serde_json::to_string(query).expect("serialize mvn query");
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
                "failed to spawn python3 for mvn oracle: {e}"
            );
            eprintln!("skipping mvn oracle: python3 not available ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open mvn oracle stdin");
        if let Err(err) = stdin.write_all(query_json.as_bytes()) {
            let output = child.wait_with_output().expect("wait for failed oracle");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "mvn oracle stdin write failed: {err}; stderr: {stderr}"
            );
            eprintln!("skipping mvn oracle: stdin write failed ({err})\n{stderr}");
            return None;
        }
    }
    let output = child.wait_with_output().expect("wait for mvn oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "mvn oracle failed: {stderr}"
        );
        eprintln!("skipping mvn oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse mvn oracle JSON"))
}

#[test]
fn diff_stats_mvn() {
    let query = generate_query();
    let Some(oracle) = scipy_oracle_or_skip(&query) else {
        return;
    };
    assert_eq!(oracle.points.len(), query.points.len());

    let pmap: HashMap<String, PointArm> = oracle
        .points
        .into_iter()
        .map(|r| (r.case_id.clone(), r))
        .collect();

    let start = Instant::now();
    let mut diffs = Vec::new();
    let mut max_overall = 0.0_f64;
    let mut ledger = CompareLedger::new("diff_stats_mvn", &["pdf", "logpdf"]);

    for case in &query.points {
        let oracle = pmap.get(&case.case_id).expect("validated oracle");
        // fsci_eval is None when fsci errs or returns a non-finite value; against a
        // SciPy value that is an fsci failure, not a skip.
        if case.diagonal {
            assert!(
                oracle.value.is_some(),
                "missing SciPy result for {}",
                case.case_id
            );
        }
        let Some((scipy_v, rust_v)) =
            ledger.pair(&case.func, &case.case_id, oracle.value, fsci_eval(case))
        else {
            continue;
        };
        let abs_diff = (rust_v - scipy_v).abs();
        max_overall = max_overall.max(abs_diff);
        ledger.compared(&case.func, &case.case_id, abs_diff <= ABS_TOL);
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            func: case.func.clone(),
            abs_diff,
            pass: abs_diff <= ABS_TOL,
        });
    }

    let all_pass = diffs.iter().all(|d| d.pass);

    let log = DiffLog {
        test_id: "diff_stats_mvn".into(),
        category: "scipy.stats.multivariate_normal.pdf/logpdf".into(),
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
            eprintln!("mvn {} mismatch: {} abs={}", d.func, d.case_id, d.abs_diff);
        }
    }

    assert!(
        all_pass,
        "mvn conformance failed: {} cases, max_abs={}",
        diffs.len(),
        max_overall
    );
    let per_func = |f: &str| query.points.iter().filter(|c| c.func == f).count();
    ledger.finish(per_func("pdf").min(per_func("logpdf")));
}
