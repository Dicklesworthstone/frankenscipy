#![forbid(unsafe_code)]
//! Live SciPy differential coverage for filter-order selection:
//!   - `scipy.signal.buttord`
//!   - `scipy.signal.cheb1ord`
//!   - `scipy.signal.cheb2ord`
//!   - `scipy.signal.ellipord`
//!
//! Resolves [frankenscipy-kjl32]. Each returns (N, Wn). N integer
//! (exact comparison); Wn at 1e-10 abs. fsci's filter-order routines match
//! scipy's DIGITAL default (`analog=False`, per frankenscipy-qjotp): wp/ws are
//! Nyquist-normalized in (0, 1), with frequency prewarping and highpass
//! support. Drop a case if scipy errors.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_signal::{
    IirFamily, buttord, buttord_band, cheb1ord, cheb1ord_band, cheb2ord, cheb2ord_band, ellipord,
    ellipord_band, freqz, iirdesign,
};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-006";
const WN_TOL: f64 = 1.0e-10;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

#[derive(Debug, Clone, Serialize)]
struct PointCase {
    case_id: String,
    op: String,
    wp: f64,
    ws: f64,
    gpass: f64,
    gstop: f64,
}

#[derive(Debug, Clone, Serialize)]
struct OracleQuery {
    points: Vec<PointCase>,
}

#[derive(Debug, Clone, Deserialize)]
struct PointArm {
    case_id: String,
    n: Option<u32>,
    wn: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct OracleResult {
    points: Vec<PointArm>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    op: String,
    n_match: bool,
    wn_diff: f64,
    pass: bool,
}

#[derive(Debug, Clone, Serialize)]
struct DiffLog {
    test_id: String,
    category: String,
    case_count: usize,
    compared: BTreeMap<String, ArmCounts>,
    pass: bool,
    timestamp_ms: u128,
    duration_ns: u128,
    cases: Vec<CaseDiff>,
}

fn output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/artifacts/{PACKET_ID}/diff"))
}

fn ensure_output_dir() {
    fs::create_dir_all(output_dir()).expect("create filter_ord diff output dir");
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn emit_log(log: &DiffLog) {
    ensure_output_dir();
    let path = output_dir().join(format!("{}.json", log.test_id));
    let json = serde_json::to_string_pretty(log).expect("serialize filter_ord diff log");
    fs::write(path, json).expect("write filter_ord diff log");
}

fn generate_query() -> OracleQuery {
    let configs: &[(f64, f64, f64, f64)] = &[
        (0.2, 0.3, 1.0, 40.0),
        (0.1, 0.2, 0.5, 30.0),
        (0.3, 0.5, 1.0, 30.0),
        (0.2, 0.4, 0.5, 50.0),
        (0.4, 0.6, 1.0, 40.0),
    ];
    let ops = ["buttord", "cheb1ord", "cheb2ord", "ellipord"];

    let mut points = Vec::new();
    for (i, (wp, ws, gpass, gstop)) in configs.iter().enumerate() {
        for op in ops {
            points.push(PointCase {
                case_id: format!("{op}_{i:02}_wp{wp}_ws{ws}_gp{gpass}_gs{gstop}"),
                op: op.into(),
                wp: *wp,
                ws: *ws,
                gpass: *gpass,
                gstop: *gstop,
            });
        }
    }
    OracleQuery { points }
}

fn scipy_oracle_or_skip(query: &OracleQuery) -> Option<OracleResult> {
    let script = r#"
import json
import math
import sys
from scipy import signal

q = json.load(sys.stdin)
points = []
for case in q["points"]:
    cid = case["case_id"]; op = case["op"]
    wp = float(case["wp"]); ws = float(case["ws"])
    gpass = float(case["gpass"]); gstop = float(case["gstop"])
    try:
        fn = getattr(signal, op)
        # fsci's filter_ord routines now match scipy's DIGITAL default
        # (frankenscipy-qjotp); wp/ws are Nyquist-normalized in (0, 1).
        n, wn = fn(wp, ws, gpass, gstop, analog=False)
        wn = float(wn) if wn is not None else None
        if wn is None or not math.isfinite(wn):
            points.append({"case_id": cid, "n": None, "wn": None})
        else:
            points.append({"case_id": cid, "n": int(n), "wn": wn})
    except Exception:
        points.append({"case_id": cid, "n": None, "wn": None})
print(json.dumps({"points": points}))
"#;
    let query_json = serde_json::to_string(query).expect("serialize filter_ord query");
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
                "failed to spawn python3 for filter_ord oracle: {e}"
            );
            eprintln!("skipping filter_ord oracle: python3 not available ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open filter_ord oracle stdin");
        if let Err(err) = stdin.write_all(query_json.as_bytes()) {
            let output = child.wait_with_output().expect("wait for failed oracle");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "filter_ord oracle stdin write failed: {err}; stderr: {stderr}"
            );
            eprintln!("skipping filter_ord oracle: stdin write failed ({err})\n{stderr}");
            return None;
        }
    }
    let output = child
        .wait_with_output()
        .expect("wait for filter_ord oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "filter_ord oracle failed: {stderr}"
        );
        eprintln!("skipping filter_ord oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse filter_ord oracle JSON"))
}

fn fsci_eval(case: &PointCase) -> Option<(u32, f64)> {
    match case.op.as_str() {
        "buttord" => buttord(case.wp, case.ws, case.gpass, case.gstop).ok(),
        "cheb1ord" => cheb1ord(case.wp, case.ws, case.gpass, case.gstop).ok(),
        "cheb2ord" => cheb2ord(case.wp, case.ws, case.gpass, case.gstop).ok(),
        "ellipord" => ellipord(case.wp, case.ws, case.gpass, case.gstop).ok(),
        _ => None,
    }
}

#[test]
fn diff_signal_filter_ord() {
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
    let mut ledger = CompareLedger::new(
        "diff_signal_filter_ord",
        &["buttord", "cheb1ord", "cheb2ord", "ellipord"],
    );

    for case in &query.points {
        let scipy_arm = pmap.get(&case.case_id).expect("validated oracle");
        let Some(((scipy_n, scipy_wn), (fsci_n, fsci_wn))) = ledger.both(
            case.op.as_str(),
            &case.case_id,
            scipy_arm.n.zip(scipy_arm.wn),
            fsci_eval(case),
        ) else {
            continue;
        };
        let n_match = fsci_n == scipy_n;
        // A NaN fsci Wn makes wn_diff NaN, which fails the `<=` below.
        let wn_diff = (fsci_wn - scipy_wn).abs();
        let pass = n_match && wn_diff <= WN_TOL;
        ledger.compared(case.op.as_str(), &case.case_id, pass);
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            op: case.op.clone(),
            n_match,
            wn_diff,
            pass,
        });
    }

    let all_pass = diffs.iter().all(|d| d.pass);

    let log = DiffLog {
        test_id: "diff_signal_filter_ord".into(),
        category: "scipy.signal.{butt,cheb1,cheb2,ellip}ord".into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs.clone(),
    };
    emit_log(&log);

    for d in &diffs {
        if !d.pass {
            eprintln!(
                "filter_ord {} mismatch: {} n_match={} wn_diff={}",
                d.op, d.case_id, d.n_match, d.wn_diff
            );
        }
    }

    assert!(
        all_pass,
        "scipy.signal filter-order conformance failed: {} cases",
        diffs.len()
    );
    // Every op runs over the same configs, so each arm is designed to compare this many.
    ledger.finish(query.points.iter().filter(|c| c.op == "buttord").count());
}

#[derive(Debug, Serialize)]
struct BandCase {
    case_id: String,
    family: &'static str,
    wp: [f64; 2],
    ws: [f64; 2],
    gpass: f64,
    gstop: f64,
    realize: bool,
}

#[derive(Debug, Deserialize)]
struct BandArm {
    case_id: String,
    n: u32,
    wn: [f64; 2],
    b: Vec<f64>,
    a: Vec<f64>,
    magnitude: Vec<f64>,
}

#[test]
fn diff_signal_iirdesign_bandpass_bandstop() {
    let families = [
        ("butter", IirFamily::Butterworth),
        ("cheby1", IirFamily::Chebyshev1),
        ("cheby2", IirFamily::Chebyshev2),
        ("ellip", IirFamily::Elliptic),
    ];
    let specs = [
        ([0.25, 0.45], [0.1, 0.7], 1.0, 30.0, true),
        ([0.1, 0.7], [0.25, 0.45], 1.0, 30.0, true),
        ([0.4, 0.6], [0.1, 0.9], 0.5, 40.0, true),
        ([0.1, 0.9], [0.4, 0.6], 0.5, 40.0, true),
        ([0.1, 0.25], [0.06, 0.32], 2.0, 20.0, true),
        ([0.06, 0.32], [0.1, 0.25], 2.0, 20.0, true),
        // These tight transitions need large Butterworth orders. Check the
        // order/critical-frequency contract without forming ill-conditioned
        // high-degree transfer-function polynomials.
        ([0.3, 0.55], [0.299, 0.551], 1.0, 40.0, false),
        ([0.299, 0.551], [0.3, 0.55], 1.0, 40.0, false),
    ];
    let mut cases = Vec::new();
    for (i, &(wp, ws, gpass, gstop, realize)) in specs.iter().enumerate() {
        for &(family, _) in &families {
            cases.push(BandCase {
                case_id: format!("{family}_band_{i}"),
                family,
                wp,
                ws,
                gpass,
                gstop,
                realize,
            });
        }
    }
    let script = r#"
import json, sys
import numpy as np
import scipy
from scipy import signal
selectors = {'butter': signal.buttord, 'cheby1': signal.cheb1ord,
             'cheby2': signal.cheb2ord, 'ellip': signal.ellipord}
out = []
for c in json.loads(sys.argv[1]):
    args = c['wp'], c['ws'], c['gpass'], c['gstop']
    n, wn = selectors[c['family']](*args)
    b, a, magnitude = [], [], []
    if c['realize']:
        b, a = signal.iirdesign(*args, ftype=c['family'])
        _, h = signal.freqz(b, a, worN=257)
        b, a, magnitude = b.tolist(), a.tolist(), np.abs(h).tolist()
    out.append(dict(case_id=c['case_id'], n=n, wn=wn.tolist(),
                    b=b, a=a, magnitude=magnitude))
print(json.dumps(out, allow_nan=False))
print('oracle scipy=' + scipy.__version__ + ' numpy=' + np.__version__, file=sys.stderr)
"#;
    let output = fsci_conformance::scipy_oracle_command()
        .args(["-c", script, &serde_json::to_string(&cases).unwrap()])
        .output();
    let output = match output {
        Ok(output) if output.status.success() => output,
        other => {
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "band-design oracle unavailable or failed: {other:?}"
            );
            eprintln!("skipping band-design live oracle: {other:?}");
            return;
        }
    };
    eprintln!("{}", String::from_utf8_lossy(&output.stderr));
    let oracle: Vec<BandArm> = serde_json::from_slice(&output.stdout).expect("band oracle JSON");
    assert_eq!(
        oracle.len(),
        cases.len(),
        "every declared band case must run"
    );
    let mut ledger = CompareLedger::new(
        "diff_signal_iirdesign_bandpass_bandstop",
        &["band_order", "band_coefficients", "band_response"],
    );
    let compare_slice = |a: &[f64], b: &[f64], atol: f64, rtol: f64| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                x.is_finite() && y.is_finite() && (x - y).abs() <= atol + rtol * y.abs()
            })
    };
    // Comparator controls reject both a shape mismatch and a numerically wrong
    // result; a vacuous zip or a non-finite value must not pass this suite.
    assert!(!compare_slice(&[1.0], &[1.0, 2.0], 1e-10, 1e-9));
    assert!(!compare_slice(&[1.001], &[1.0], 1e-10, 1e-9));
    assert!(!compare_slice(&[f64::NAN], &[1.0], 1e-10, 1e-9));

    for (case, reference) in cases.iter().zip(oracle) {
        assert_eq!(case.case_id, reference.case_id);
        let family = families
            .iter()
            .find(|(name, _)| *name == case.family)
            .unwrap()
            .1;
        let selector = match family {
            IirFamily::Butterworth => buttord_band,
            IirFamily::Chebyshev1 => cheb1ord_band,
            IirFamily::Chebyshev2 => cheb2ord_band,
            IirFamily::Elliptic => ellipord_band,
            IirFamily::Bessel => unreachable!(),
        };
        let result = selector(case.wp, case.ws, case.gpass, case.gstop);
        let Ok((order, wn)) = result else {
            ledger.rust_failed("band_order", &case.case_id, &format!("{result:?}"));
            continue;
        };
        let order_pass = order == reference.n && compare_slice(&wn, &reference.wn, WN_TOL, 0.0);
        ledger.compared("band_order", &case.case_id, order_pass);
        eprintln!(
            "{}: order={order}/{} wn={wn:?}/{:?} pass={order_pass}",
            case.case_id, reference.n, reference.wn
        );
        if !case.realize {
            continue;
        }
        let result = iirdesign(case.wp, case.ws, case.gpass, case.gstop, family);
        let Ok(ba) = result else {
            ledger.rust_failed("band_coefficients", &case.case_id, &format!("{result:?}"));
            continue;
        };
        let coefficients_pass = compare_slice(&ba.b, &reference.b, 1e-10, 1e-9)
            && compare_slice(&ba.a, &reference.a, 1e-10, 1e-9);
        ledger.compared("band_coefficients", &case.case_id, coefficients_pass);
        let response = freqz(&ba.b, &ba.a, Some(257)).expect("finite designed filter response");
        let response_pass = compare_slice(&response.h_mag, &reference.magnitude, 1e-8, 1e-8);
        ledger.compared("band_response", &case.case_id, response_pass);
        eprintln!(
            "{}: coefficients={coefficients_pass} response={response_pass}",
            case.case_id
        );
    }
    assert_eq!(ledger.counts()["band_order"].compared_cases, 32);
    assert_eq!(ledger.counts()["band_coefficients"].compared_cases, 24);
    assert_eq!(ledger.counts()["band_response"].compared_cases, 24);
    ledger.finish(24);
}
