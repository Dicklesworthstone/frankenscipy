#![forbid(unsafe_code)]
//! Live scipy parity for fsci_signal::{butter_with_output, butter_sos}.
//!
//! Resolves [frankenscipy-87jah]. Verifies:
//!   * butter_with_output(Ba) reproduces scipy.signal.butter(output='ba')
//!   * butter_with_output(Sos) returns SOS form whose product (via
//!     fsci's sos2tf) matches the equivalent (b, a) from scipy
//!   * SOS coefficients match scipy's nearest-pairing section order,
//!     including a relative-only check of the first section's gain
//!   * filtering a shared deterministic signal agrees with scipy's sosfilt
//!   * butter_sos is a Sos-only convenience wrapper that returns the
//!     same SOS as butter_with_output(Sos)

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_signal::{
    BaCoeffsOrSos, ButterOutput, FilterType, butter_sos, butter_with_output, sos2tf, sosfilt,
};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-007";
const ABS_TOL: f64 = 1.0e-9;
const SOS_REL_TOL: f64 = 2.0e-12;
const SOS_ABS_TOL: f64 = 2.0e-14;
const FILTER_ABS_TOL: f64 = 2.0e-11;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

#[derive(Debug, Clone, Serialize)]
struct CasePoint {
    case_id: String,
    order: usize,
    wn: Vec<f64>,
    btype: String,
}

#[derive(Debug, Clone, Serialize)]
struct OracleQuery {
    points: Vec<CasePoint>,
    input: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct OraclePoint {
    case_id: String,
    b: Option<Vec<f64>>,
    a: Option<Vec<f64>>,
    sos: Option<Vec<[f64; 6]>>,
    filtered: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Deserialize)]
struct OracleResult {
    points: Vec<OraclePoint>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    max_abs_diff_b: f64,
    max_abs_diff_a: f64,
    pass: bool,
    note: String,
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
    fs::create_dir_all(output_dir()).expect("create butter_sos diff dir");
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn emit_log(log: &DiffLog) {
    ensure_output_dir();
    let path = output_dir().join(format!("{}.json", log.test_id));
    let json = serde_json::to_string_pretty(log).expect("serialize log");
    fs::write(path, json).expect("write log");
}

fn ftype_from(s: &str) -> FilterType {
    match s {
        "lowpass" => FilterType::Lowpass,
        "highpass" => FilterType::Highpass,
        "bandpass" => FilterType::Bandpass,
        "bandstop" => FilterType::Bandstop,
        _ => panic!("unsupported btype {s}"),
    }
}

fn build_query() -> OracleQuery {
    let mut pts = Vec::new();
    for order in 1..=8 {
        for &wn in &[0.02_f64, 0.2, 0.5, 0.7, 0.98] {
            pts.push(CasePoint {
                case_id: format!("butter_low_order{order}_wn{wn}"),
                order,
                wn: vec![wn],
                btype: "lowpass".into(),
            });
            pts.push(CasePoint {
                case_id: format!("butter_high_order{order}_wn{wn}"),
                order,
                wn: vec![wn],
                btype: "highpass".into(),
            });
        }
        for wn in [[0.2, 0.4], [0.2, 0.21]] {
            for btype in ["bandpass", "bandstop"] {
                pts.push(CasePoint {
                    case_id: format!("butter_{btype}_order{order}_wn{}_{}", wn[0], wn[1]),
                    order,
                    wn: wn.to_vec(),
                    btype: btype.into(),
                });
            }
        }
    }
    for order in [12, 16] {
        for wn in [0.02, 0.98] {
            for btype in ["lowpass", "highpass"] {
                pts.push(CasePoint {
                    case_id: format!("butter_{btype}_order{order}_wn{wn}"),
                    order,
                    wn: vec![wn],
                    btype: btype.into(),
                });
            }
        }
    }
    // Pass the exact same samples to both implementations, so the comparison
    // measures the filters rather than differences between sin/cos libraries.
    let input = (0..257)
        .map(|i| {
            let t = f64::from(i);
            (0.09 * t).sin() + 0.35 * (0.83 * t).cos() + 0.2 * (2.97 * t).sin()
        })
        .collect();
    OracleQuery { points: pts, input }
}

fn scipy_oracle_or_skip(q: &OracleQuery) -> Option<OracleResult> {
    let script = r#"
import json, math, sys
import numpy as np
from scipy.signal import butter, sosfilt

q = json.load(sys.stdin)
x = np.asarray(q["input"], dtype=float)
out = []
for c in q["points"]:
    cid = c["case_id"]
    point = {"case_id": cid, "b": None, "a": None, "sos": None, "filtered": None}
    wn = c["wn"][0] if len(c["wn"]) == 1 else c["wn"]
    try:
        b, a = butter(int(c["order"]), wn, c["btype"], output='ba')
        if np.all(np.isfinite(b)) and np.all(np.isfinite(a)):
            point["b"] = b.tolist()
            point["a"] = a.tolist()
    except Exception:
        pass
    try:
        sos = butter(int(c["order"]), wn, c["btype"], output='sos')
        if np.all(np.isfinite(sos)):
            point["sos"] = sos.tolist()
        y = sosfilt(sos, x)
        if np.all(np.isfinite(y)):
            point["filtered"] = y.tolist()
    except Exception:
        pass
    out.append(point)

print(json.dumps({"points": out}))
"#;
    let query_json = serde_json::to_string(q).expect("serialize");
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
                "python3 spawn failed: {e}"
            );
            eprintln!("skipping butter_sos oracle: python3 unavailable ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open stdin");
        if let Err(err) = stdin.write_all(query_json.as_bytes()) {
            let output = child.wait_with_output().expect("wait");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                std::env::var(REQUIRE_SCIPY_ENV).is_err(),
                "stdin write failed: {err}; stderr: {stderr}"
            );
            eprintln!("skipping butter_sos oracle: stdin write failed");
            return None;
        }
    }
    let output = child.wait_with_output().expect("wait");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "oracle failed: {stderr}"
        );
        eprintln!("skipping butter_sos oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse JSON"))
}

fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn sos_coefficient_close(actual: f64, expected: f64, abs_tol: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && (actual - expected).abs() <= abs_tol + SOS_REL_TOL * expected.abs()
}

#[test]
fn sos_gain_comparison_rejects_erased_tiny_gain() {
    // At the edge cutoffs, the leading gain is much smaller than an absolute
    // tolerance. Its dedicated relative check must detect a filter erased to zero.
    let gain = 1.0e-24;
    assert!(sos_coefficient_close(gain, gain, 0.0));
    assert!(!sos_coefficient_close(0.0, gain, 0.0));
    assert!(!sos_coefficient_close(gain * 1.001, gain, 0.0));
    assert!(!sos_coefficient_close(f64::NAN, gain, 0.0));
    assert!(!sos_coefficient_close(f64::INFINITY, gain, 0.0));
}

#[test]
fn diff_signal_butter_sos_output() {
    let query = build_query();
    let Some(oracle) = scipy_oracle_or_skip(&query) else {
        return;
    };
    assert_eq!(oracle.points.len(), query.points.len());

    let start = Instant::now();
    let mut diffs: Vec<CaseDiff> = Vec::new();
    let mut ledger = CompareLedger::new(
        "diff_signal_butter_sos_output",
        &[
            "ba_b",
            "ba_a",
            "sos_via_sos2tf_b",
            "sos_via_sos2tf_a",
            "sos_coefficients",
            "sos_first_gain",
            "sos_filtered_output",
            "butter_sos_eq_with_output",
        ],
    );

    for (c, o) in query.points.iter().zip(oracle.points.iter()) {
        assert_eq!(c.case_id, o.case_id);
        // An fsci failure note goes into the diff log only where SciPy gave (b, a), as before;
        // the ledger records every failure either way.
        let scipy_ba = o.b.is_some() && o.a.is_some();

        let ftype = ftype_from(&c.btype);

        // === butter_with_output(Ba) ===
        let ba_case = format!("{}_ba", c.case_id);
        let ba: Result<_, String> =
            match butter_with_output(c.order, &c.wn, ftype, ButterOutput::Ba) {
                Ok(BaCoeffsOrSos::Ba(ba)) => Ok(ba),
                Ok(BaCoeffsOrSos::Sos(_)) => {
                    Err("butter_with_output(Ba) returned Sos variant".to_string())
                }
                Err(e) => Err(format!("error: {e:?}")),
            };
        let arms = [
            (
                "ba_b",
                o.b.as_deref(),
                ba.as_ref().ok().map(|r| r.b.as_slice()),
            ),
            (
                "ba_a",
                o.a.as_deref(),
                ba.as_ref().ok().map(|r| r.a.as_slice()),
            ),
        ];
        let mut ba_diffs = [f64::NAN; 2];
        for (slot, (arm, scipy, fsci)) in ba_diffs.iter_mut().zip(arms) {
            let Some((s, f)) = ledger.slices(arm, &ba_case, scipy, fsci) else {
                continue;
            };
            let d = max_abs(f, s);
            ledger.compared(arm, &ba_case, d <= ABS_TOL);
            *slot = d;
        }
        if let (Err(note), true) = (&ba, scipy_ba) {
            diffs.push(CaseDiff {
                case_id: ba_case.clone(),
                max_abs_diff_b: f64::INFINITY,
                max_abs_diff_a: f64::INFINITY,
                pass: false,
                note: note.clone(),
            });
        }
        if ba_diffs.iter().all(|d| !d.is_nan()) {
            let [mab, maa] = ba_diffs;
            diffs.push(CaseDiff {
                case_id: ba_case,
                max_abs_diff_b: mab,
                max_abs_diff_a: maa,
                pass: mab <= ABS_TOL && maa <= ABS_TOL,
                note: String::new(),
            });
        }

        // === butter_with_output(Sos) reproduces same (b, a) via sos2tf ===
        let sos_case = format!("{}_sos_via_sos2tf", c.case_id);
        let sos: Result<_, String> =
            match butter_with_output(c.order, &c.wn, ftype, ButterOutput::Sos) {
                Ok(BaCoeffsOrSos::Sos(s)) => Ok(s),
                Ok(BaCoeffsOrSos::Ba(_)) => {
                    Err("butter_with_output(Sos) returned Ba variant".to_string())
                }
                Err(e) => Err(format!("sos error: {e:?}")),
            };
        if let (Err(note), true) = (&sos, scipy_ba) {
            diffs.push(CaseDiff {
                case_id: sos_case.clone(),
                max_abs_diff_b: f64::INFINITY,
                max_abs_diff_a: f64::INFINITY,
                pass: false,
                note: note.clone(),
            });
        }

        // Compare the actual SOS representation: a polynomial round trip can
        // conceal a bad pole pairing and says little about filtering stability.
        let coefficient_case = format!("{}_sos_coefficients", c.case_id);
        let scipy_coefficients = o
            .sos
            .as_ref()
            .map(|rows| rows.iter().flatten().copied().collect::<Vec<_>>());
        let fsci_coefficients = sos
            .as_ref()
            .ok()
            .map(|rows| rows.iter().flatten().copied().collect::<Vec<_>>());
        if let Some((s, f)) = ledger.slices(
            "sos_coefficients",
            &coefficient_case,
            scipy_coefficients.as_deref(),
            fsci_coefficients.as_deref(),
        ) {
            let pass = f
                .iter()
                .zip(s)
                .all(|(&actual, &expected)| sos_coefficient_close(actual, expected, SOS_ABS_TOL));
            let (mab, maa) = s.chunks_exact(6).zip(f.chunks_exact(6)).fold(
                (0.0_f64, 0.0_f64),
                |(mb, ma), (expected, actual)| {
                    (
                        mb.max(max_abs(&actual[..3], &expected[..3])),
                        ma.max(max_abs(&actual[3..], &expected[3..])),
                    )
                },
            );
            ledger.compared("sos_coefficients", &coefficient_case, pass);
            diffs.push(CaseDiff {
                case_id: coefficient_case,
                max_abs_diff_b: mab,
                max_abs_diff_a: maa,
                pass,
                note: format!("direct SOS coefficients; {} sections", s.len() / 6),
            });
        }

        // A tiny leading gain must never pass solely because it is smaller
        // than SOS_ABS_TOL. All these reference designs have a nonzero gain.
        let gain_case = format!("{}_sos_first_gain", c.case_id);
        let scipy_gain = o.sos.as_ref().and_then(|rows| rows.first()).map(|r| r[0]);
        let fsci_gain = sos
            .as_ref()
            .ok()
            .and_then(|rows| rows.first())
            .map(|r| r[0]);
        if let Some((s, f)) = ledger.pair("sos_first_gain", &gain_case, scipy_gain, fsci_gain) {
            let pass = s != 0.0 && sos_coefficient_close(f, s, 0.0);
            ledger.compared("sos_first_gain", &gain_case, pass);
            diffs.push(CaseDiff {
                case_id: gain_case,
                max_abs_diff_b: (f - s).abs(),
                max_abs_diff_a: 0.0,
                pass,
                note: format!("relative-only gain comparison: fsci={f:e}, scipy={s:e}"),
            });
        }

        let filtered_case = format!("{}_sos_filtered_output", c.case_id);
        let filtered = sos
            .as_ref()
            .ok()
            .and_then(|sections| sosfilt(sections, &query.input).ok());
        if let Some((s, f)) = ledger.slices(
            "sos_filtered_output",
            &filtered_case,
            o.filtered.as_deref(),
            filtered.as_deref(),
        ) {
            let d = max_abs(f, s);
            let pass = d <= FILTER_ABS_TOL;
            ledger.compared("sos_filtered_output", &filtered_case, pass);
            diffs.push(CaseDiff {
                case_id: filtered_case,
                max_abs_diff_b: d,
                max_abs_diff_a: 0.0,
                pass,
                note: format!("sosfilt output over {} shared samples", query.input.len()),
            });
        }

        // Odd low/high-pass designs have an origin pole and zero inserted for
        // SOS pairing, so sos2tf includes a trailing zero absent from SciPy's
        // minimal BA representation. Band transforms double the degree and
        // therefore support this check for both odd and even prototype orders.
        if c.order.is_multiple_of(2) || c.wn.len() == 2 {
            let reconstructed = sos.as_ref().ok().map(|s| sos2tf(s));
            let arms = [
                (
                    "sos_via_sos2tf_b",
                    o.b.as_deref(),
                    reconstructed.as_ref().map(|r| r.b.as_slice()),
                ),
                (
                    "sos_via_sos2tf_a",
                    o.a.as_deref(),
                    reconstructed.as_ref().map(|r| r.a.as_slice()),
                ),
            ];
            let mut sos_diffs = [f64::NAN; 2];
            for (slot, (arm, scipy, fsci)) in sos_diffs.iter_mut().zip(arms) {
                let Some((s, f)) = ledger.slices(arm, &sos_case, scipy, fsci) else {
                    continue;
                };
                let d = max_abs(f, s);
                ledger.compared(arm, &sos_case, d <= ABS_TOL);
                *slot = d;
            }
            if sos_diffs.iter().all(|d| !d.is_nan()) {
                let [mab_s, maa_s] = sos_diffs;
                let len = |v: Option<&[f64]>| v.map_or(0, <[f64]>::len);
                diffs.push(CaseDiff {
                    case_id: sos_case,
                    max_abs_diff_b: mab_s,
                    max_abs_diff_a: maa_s,
                    pass: mab_s <= ABS_TOL && maa_s <= ABS_TOL,
                    note: format!(
                        "fsci b_len={} a_len={} scipy b_len={} a_len={}",
                        len(reconstructed.as_ref().map(|r| r.b.as_slice())),
                        len(reconstructed.as_ref().map(|r| r.a.as_slice())),
                        len(o.b.as_deref()),
                        len(o.a.as_deref())
                    ),
                });
            }
        }

        // === butter_sos == butter_with_output(Sos) (convenience wrapper) ===
        // The reference side is fsci's own butter_with_output(Sos), not SciPy: its failure is
        // recorded as a missing reference value, a butter_sos failure as an fsci failure.
        let eq_case = format!("{}_butter_sos_eq_with_output", c.case_id);
        let sos_direct = butter_sos(c.order, &c.wn, ftype).ok();
        let Some((sos, sos_direct)) = ledger.both(
            "butter_sos_eq_with_output",
            &eq_case,
            sos.as_ref().ok(),
            sos_direct.as_ref(),
        ) else {
            continue;
        };
        let sos_match = sos_direct.len() == sos.len()
            && sos_direct.iter().zip(sos.iter()).all(|(a, b)| {
                a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| (x - y).abs() <= ABS_TOL)
            });
        ledger.compared("butter_sos_eq_with_output", &eq_case, sos_match);
        diffs.push(CaseDiff {
            case_id: eq_case,
            max_abs_diff_b: 0.0,
            max_abs_diff_a: 0.0,
            pass: sos_match,
            note: format!("len match={}", sos_direct.len() == sos.len()),
        });
    }

    let all_pass = diffs.iter().all(|d| d.pass);
    let log = DiffLog {
        test_id: "diff_signal_butter_sos_output".into(),
        category: "fsci_signal::{butter_with_output, butter_sos} vs scipy.signal.butter".into(),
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
                "butter_sos mismatch: {} b_max={} a_max={} note={}",
                d.case_id, d.max_abs_diff_b, d.max_abs_diff_a, d.note
            );
        }
    }

    assert!(
        all_pass,
        "butter_sos/butter_with_output coverage failed: {} cases",
        diffs.len()
    );
    // Preserve the SOS-to-BA minimum and require exact coverage for every arm;
    // a missing oracle result or skipped comparison cannot reduce the corpus.
    let reconstructed_cases = query
        .points
        .iter()
        .filter(|c| c.order.is_multiple_of(2) || c.wn.len() == 2)
        .count();
    let counts = ledger.finish(reconstructed_cases);
    for (arm, count) in &counts {
        let expected = if arm.starts_with("sos_via_sos2tf_") {
            reconstructed_cases
        } else {
            query.points.len()
        };
        assert_eq!(count.compared_cases, expected, "{arm}: incomplete coverage");
    }
}
