#![forbid(unsafe_code)]
//! Live SciPy differential coverage for the multivariate normal
//! `scipy.stats.multivariate_normal` across raw matrices and every
//! `scipy.stats.Covariance` representation (`from_diagonal`, `from_cholesky`,
//! `from_eigendecomposition`, `from_precision`, `from_psd`).
//!
//! Cross-checks `pdf`, `logpdf`, `entropy`, `logpdf_many`, singular support
//! (`-inf` off support, finite density on support), and extreme scales
//! (`1e-240`, `1e240`, and wide-spread anisotropic spectra) against pinned SciPy.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_stats::{Covariance, MultivariateNormal};
use rand::{SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-007";
const ABS_TOL: f64 = 1.0e-12;
const REL_TOL: f64 = 1.0e-11;
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CovSpec {
    RawMatrix {
        cov: Vec<Vec<f64>>,
    },
    Diagonal {
        diag: Vec<f64>,
    },
    Cholesky {
        lower: Vec<Vec<f64>>,
    },
    Eigendecomposition {
        eigenvalues: Vec<f64>,
        eigenvectors: Vec<Vec<f64>>,
    },
    Precision {
        precision: Vec<Vec<f64>>,
        covariance: Option<Vec<Vec<f64>>>,
    },
    Psd {
        cov: Vec<Vec<f64>>,
        allow_singular: bool,
    },
}

#[derive(Debug, Clone, Serialize)]
struct PointCase {
    case_id: String,
    func: String,
    mean: Vec<f64>,
    cov_spec: CovSpec,
    x: Vec<f64>,
    expect_error: bool,
}

#[derive(Debug, Clone, Serialize)]
struct BatchCase {
    case_id: String,
    mean: Vec<f64>,
    cov_spec: CovSpec,
    xs: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize)]
struct OracleQuery {
    points: Vec<PointCase>,
    batches: Vec<BatchCase>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum OracleScalar {
    Finite { value: f64 },
    NegInf,
    PosInf,
    Nan,
    Err { message: String },
}

impl OracleScalar {
    fn to_option_f64(&self) -> Option<f64> {
        match self {
            Self::Finite { value } => Some(*value),
            Self::NegInf => Some(f64::NEG_INFINITY),
            Self::PosInf => Some(f64::INFINITY),
            Self::Nan => Some(f64::NAN),
            Self::Err { .. } => None,
        }
    }

    fn err_message(&self) -> Option<&str> {
        match self {
            Self::Err { message } => Some(message.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct PointArm {
    case_id: String,
    scalar: OracleScalar,
}

#[derive(Debug, Clone, Deserialize)]
struct BatchArm {
    case_id: String,
    values: Vec<OracleScalar>,
}

#[derive(Debug, Clone, Deserialize)]
struct OracleResult {
    scipy_version: String,
    numpy_version: String,
    points: Vec<PointArm>,
    batches: Vec<BatchArm>,
}

#[derive(Debug, Clone, Serialize)]
struct CaseDiff {
    case_id: String,
    func: String,
    abs_diff: f64,
    rel_diff: f64,
    pass: bool,
}

#[derive(Debug, Clone, Serialize)]
struct DiffLog {
    test_id: String,
    category: String,
    case_count: usize,
    compared: BTreeMap<String, ArmCounts>,
    max_abs_diff: f64,
    max_rel_diff: f64,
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

fn build_mvn(mean: &[f64], spec: &CovSpec) -> Result<MultivariateNormal, String> {
    match spec {
        CovSpec::RawMatrix { cov } => {
            MultivariateNormal::new(mean, cov).map_err(|e| format!("{e:?}"))
        }
        CovSpec::Diagonal { diag } => {
            let cov = Covariance::from_diagonal(diag)?;
            MultivariateNormal::from_covariance(mean, &cov).map_err(|e| format!("{e:?}"))
        }
        CovSpec::Cholesky { lower } => {
            let cov = Covariance::from_cholesky(lower)?;
            MultivariateNormal::from_covariance(mean, &cov).map_err(|e| format!("{e:?}"))
        }
        CovSpec::Eigendecomposition {
            eigenvalues,
            eigenvectors,
        } => {
            let cov = Covariance::from_eigendecomposition(eigenvalues, eigenvectors)?;
            MultivariateNormal::from_covariance(mean, &cov).map_err(|e| format!("{e:?}"))
        }
        CovSpec::Precision {
            precision,
            covariance,
        } => {
            let cov = Covariance::from_precision_with_covariance(precision, covariance.as_deref())?;
            MultivariateNormal::from_covariance(mean, &cov).map_err(|e| format!("{e:?}"))
        }
        CovSpec::Psd {
            cov: mat,
            allow_singular,
        } => {
            let cov = Covariance::from_psd(mat)?;
            if !allow_singular && cov.rank() < cov.dim() {
                return Err("singular PSD disallowed".to_string());
            }
            MultivariateNormal::from_covariance(mean, &cov).map_err(|e| format!("{e:?}"))
        }
    }
}

fn fsci_eval(case: &PointCase) -> Option<f64> {
    let dist = build_mvn(&case.mean, &case.cov_spec).ok()?;
    match case.func.as_str() {
        "pdf" => dist.pdf(&case.x).ok(),
        "logpdf" => dist.logpdf(&case.x).ok(),
        "entropy" => Some(dist.entropy()),
        _ => None,
    }
}

/// Scale-aware tolerance verdict: for extreme magnitudes (`|ref| > 1e6` or
/// `0 < |ref| < 1e-6`), require pure relative precision (`REL_TOL`) so tiny
/// densities like `1e-242` cannot hide behind `ABS_TOL`. For unit-scale
/// outputs and exact zero, enforce `ABS_TOL` (or `REL_TOL` on large logpdfs).
fn within_tolerance(rust_v: f64, scipy_v: f64) -> (f64, f64, bool) {
    let abs_diff = (rust_v - scipy_v).abs();
    let denom = scipy_v.abs();
    let rel_diff = if denom > 0.0 {
        abs_diff / denom
    } else {
        abs_diff
    };
    let pass = if denom == 0.0 {
        abs_diff <= ABS_TOL
    } else if !(1e-6..=1e6).contains(&denom) {
        rel_diff <= REL_TOL
    } else {
        abs_diff <= ABS_TOL || rel_diff <= REL_TOL
    };
    (abs_diff, rel_diff, pass)
}

fn basis_2d_45() -> Vec<Vec<f64>> {
    let q = 0.5_f64.sqrt();
    vec![vec![q, -q], vec![q, q]]
}

fn basis_3d_orthonormal() -> Vec<Vec<f64>> {
    let a = 1.0 / 3.0_f64.sqrt();
    let b = 1.0 / 2.0_f64.sqrt();
    let c = 1.0 / 6.0_f64.sqrt();
    vec![vec![a, b, c], vec![a, -b, c], vec![a, 0.0, -2.0 * c]]
}

fn push_point_funcs(
    points: &mut Vec<PointCase>,
    prefix: &str,
    mean: Vec<f64>,
    cov_spec: CovSpec,
    x: Vec<f64>,
    funcs: &[&str],
) {
    for &func in funcs {
        points.push(PointCase {
            case_id: format!("{prefix}_{func}"),
            func: func.to_string(),
            mean: mean.clone(),
            cov_spec: cov_spec.clone(),
            x: x.clone(),
            expect_error: false,
        });
    }
}

fn generate_query() -> OracleQuery {
    // 4 original raw-matrix fixtures: 2D identity, 2D rotated, 3D diagonal, 3D correlated.
    let fixtures: Vec<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> = vec![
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
                    cov_spec: CovSpec::RawMatrix { cov: cov.clone() },
                    x: x.clone(),
                    expect_error: false,
                });
            }
        }
    }

    // 1. Diagonal covariance: singular on/off, tiny 1e-240, huge 1e240, mixed extreme, rank-0.
    for (name, diag, mean, x, funcs) in [
        (
            "diag_singular_on",
            vec![4.0, 0.0],
            vec![0.0, -2.0],
            vec![2.0, -2.0],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_singular_off",
            vec![4.0, 0.0],
            vec![0.0, -2.0],
            vec![2.0, -1.75],
            &["logpdf", "pdf"][..],
        ),
        (
            "diag_tiny_singular_on",
            vec![1e-240, 0.0],
            vec![0.0, -2.0],
            vec![1e-120, -2.0],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_tiny_singular_off",
            vec![1e-240, 0.0],
            vec![0.0, -2.0],
            vec![1e-120, -1.5],
            &["logpdf", "pdf"][..],
        ),
        (
            "diag_huge_singular_on",
            vec![1e240, 0.0],
            vec![0.0, -2.0],
            vec![1e120, -2.0],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_huge_singular_off",
            vec![1e240, 0.0],
            vec![0.0, -2.0],
            vec![1e120, -1.5],
            &["logpdf", "pdf"][..],
        ),
        (
            "diag_tiny_full",
            vec![1e-240, 4e-240],
            vec![0.0, 0.0],
            vec![1e-120, -1e-120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_huge_full",
            vec![1e240, 4e240],
            vec![0.0, 0.0],
            vec![1e120, -1e120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_mixed_extreme",
            vec![1e-240, 1e240],
            vec![0.0, 0.0],
            vec![1e-120, -0.5e120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_rank0_on",
            vec![0.0, 0.0],
            vec![1.5, -2.5],
            vec![1.5, -2.5],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "diag_rank0_off",
            vec![0.0, 0.0],
            vec![1.5, -2.5],
            vec![1.5, -2.0],
            &["logpdf", "pdf"][..],
        ),
    ] {
        push_point_funcs(
            &mut points,
            name,
            mean,
            CovSpec::Diagonal { diag },
            x,
            funcs,
        );
    }

    // 2. Cholesky covariance: unit 2D/3D, tiny 1e-240 (L~1e-120), huge 1e240 (L~1e120),
    //    and extreme anisotropic L whose L*L^T rounds to singular.
    for (name, scale) in [
        ("chol_unit_2d", 1.0_f64),
        ("chol_tiny_1e_240", 1e-120),
        ("chol_huge_1e240", 1e120),
    ] {
        let lower = vec![vec![2.0 * scale, 0.0], vec![1.0 * scale, 1.5 * scale]];
        let x = vec![1.0 * scale, -0.5 * scale];
        push_point_funcs(
            &mut points,
            name,
            vec![0.0, 0.0],
            CovSpec::Cholesky { lower },
            x,
            &["logpdf", "pdf", "entropy"],
        );
    }
    push_point_funcs(
        &mut points,
        "chol_unit_3d",
        vec![0.5, -1.0, 2.0],
        CovSpec::Cholesky {
            lower: vec![
                vec![1.5, 0.0, 0.0],
                vec![-0.4, 1.2, 0.0],
                vec![0.2, 0.6, 0.9],
            ],
        },
        vec![1.1, -0.3, 1.4],
        &["logpdf", "pdf", "entropy"],
    );
    push_point_funcs(
        &mut points,
        "chol_aniso_extreme",
        vec![0.0, 0.0],
        CovSpec::Cholesky {
            lower: vec![vec![1e120, 0.0], vec![0.5e120, 1e-120]],
        },
        vec![0.0, 1e-120],
        &["logpdf", "pdf", "entropy"],
    );
    // Singular Cholesky factor must be rejected by fsci (and fails solve in SciPy).
    points.push(PointCase {
        case_id: "chol_singular_rejected".to_string(),
        func: "logpdf".to_string(),
        mean: vec![0.0, 0.0],
        cov_spec: CovSpec::Cholesky {
            lower: vec![vec![2.0, 0.0], vec![1.0, 0.0]],
        },
        x: vec![1.0, 0.5],
        expect_error: true,
    });

    // 3. Eigendecomposition covariance: unit 2D/3D, tiny 1e-240, huge 1e240,
    //    wide-spread anisotropic [1, 1e-20] and [1e240, 1e-240], and singular rotated.
    let v2 = basis_2d_45();
    let v3 = basis_3d_orthonormal();
    let q = 0.5_f64.sqrt();
    for (name, w, v, mean, x, funcs) in [
        (
            "eig_unit_2d",
            vec![4.0, 1.0],
            v2.clone(),
            vec![0.5, -1.0],
            vec![1.5, -0.5],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_unit_3d",
            vec![3.0, 1.0, 0.5],
            v3.clone(),
            vec![0.0, 1.0, -0.5],
            vec![0.7, 0.2, 0.4],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_tiny_1e_240",
            vec![4e-240, 1e-240],
            v2.clone(),
            vec![0.0, 0.0],
            vec![1e-120, 0.5e-120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_huge_1e240",
            vec![4e240, 1e240],
            v2.clone(),
            vec![0.0, 0.0],
            vec![1e120, 0.5e120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_wide_aniso",
            vec![1.0, 1e-20],
            v2.clone(),
            vec![0.0, 0.0],
            vec![q, q],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_extreme_aniso",
            vec![1e240, 1e-240],
            v2.clone(),
            vec![0.0, 0.0],
            vec![q * 1e120, q * 1e120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_singular_unit_on",
            vec![4.0, 0.0],
            v2.clone(),
            vec![1.0, -2.0],
            vec![1.0 + 2.0 * q, -2.0 + 2.0 * q],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_singular_unit_off",
            vec![4.0, 0.0],
            v2.clone(),
            vec![1.0, -2.0],
            vec![1.0 + 2.0 * q, -2.0 - 2.0 * q],
            &["logpdf", "pdf"][..],
        ),
        (
            "eig_singular_tiny_on",
            vec![4e-240, 0.0],
            v2.clone(),
            vec![0.0, 0.0],
            vec![2e-120 * q, 2e-120 * q],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_singular_tiny_off",
            vec![4e-240, 0.0],
            v2.clone(),
            vec![0.0, 0.0],
            vec![2e-120 * q, 0.0],
            &["logpdf", "pdf"][..],
        ),
        (
            "eig_singular_huge_on",
            vec![4e240, 0.0],
            v2.clone(),
            vec![0.0, 0.0],
            vec![2e120 * q, 2e120 * q],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_singular_huge_off",
            vec![4e240, 0.0],
            v2.clone(),
            vec![0.0, 0.0],
            vec![2e120 * q, 2e120 * q + 1e235],
            &["logpdf", "pdf"][..],
        ),
        (
            "eig_singular_3d_rank2_on",
            vec![3.0, 1.0, 0.0],
            v3.clone(),
            vec![0.0, 0.0, 0.0],
            vec![
                v3[0][0] + v3[0][1],
                v3[1][0] + v3[1][1],
                v3[2][0] + v3[2][1],
            ],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "eig_singular_3d_rank2_off",
            vec![3.0, 1.0, 0.0],
            v3.clone(),
            vec![0.0, 0.0, 0.0],
            vec![v3[0][2], v3[1][2], v3[2][2]],
            &["logpdf", "pdf"][..],
        ),
    ] {
        push_point_funcs(
            &mut points,
            name,
            mean,
            CovSpec::Eigendecomposition {
                eigenvalues: w,
                eigenvectors: v,
            },
            x,
            funcs,
        );
    }

    // 4. Precision covariance: unit 2D/3D, precomputed covariance, tiny cov (P~1e240),
    //    huge cov (P~1e-240), anisotropic mixed P, and singular precision rejection.
    for (name, p_scale) in [
        ("prec_unit_2d", 1.0_f64),
        ("prec_tiny_cov_1e_240", 1e240),
        ("prec_huge_cov_1e240", 1e-240),
    ] {
        let p = vec![
            vec![2.0 * p_scale, 0.5 * p_scale],
            vec![0.5 * p_scale, 1.5 * p_scale],
        ];
        let x_scale = p_scale.sqrt().recip();
        push_point_funcs(
            &mut points,
            name,
            vec![0.0, 0.0],
            CovSpec::Precision {
                precision: p,
                covariance: None,
            },
            vec![1.0 * x_scale, -0.5 * x_scale],
            &["logpdf", "pdf", "entropy"],
        );
    }
    push_point_funcs(
        &mut points,
        "prec_with_cov_2d",
        vec![0.5, -1.0],
        CovSpec::Precision {
            precision: vec![vec![2.0, 1.0], vec![1.0, 3.0]],
            covariance: Some(vec![vec![0.6, -0.2], vec![-0.2, 0.4]]),
        },
        vec![1.0, -0.5],
        &["logpdf", "pdf", "entropy"],
    );
    push_point_funcs(
        &mut points,
        "prec_unit_3d",
        vec![0.2, -0.3, 0.4],
        CovSpec::Precision {
            precision: vec![
                vec![2.5, 0.4, -0.2],
                vec![0.4, 1.8, 0.3],
                vec![-0.2, 0.3, 1.4],
            ],
            covariance: None,
        },
        vec![0.8, 0.1, -0.5],
        &["logpdf", "pdf", "entropy"],
    );
    push_point_funcs(
        &mut points,
        "prec_aniso_mixed",
        vec![0.0, 0.0],
        CovSpec::Precision {
            precision: vec![vec![2e240, 0.5], vec![0.5, 1.5e-240]],
            covariance: None,
        },
        vec![1e-120, -0.5e120],
        &["logpdf", "pdf", "entropy"],
    );
    points.push(PointCase {
        case_id: "prec_singular_rejected".to_string(),
        func: "logpdf".to_string(),
        mean: vec![0.0, 0.0],
        cov_spec: CovSpec::Precision {
            precision: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            covariance: None,
        },
        x: vec![0.0, 0.0],
        expect_error: true,
    });

    // 5. PSD covariance (plain allow_singular=True matrix in SciPy): unit, tiny, huge, singular.
    for (name, mat, mean, x, funcs) in [
        (
            "psd_singular_unit_on",
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            vec![1.0, -2.0],
            vec![2.0, -1.0],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "psd_singular_unit_off",
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            vec![1.0, -2.0],
            vec![2.0, -2.0],
            &["logpdf", "pdf"][..],
        ),
        (
            "psd_tiny_1e_240",
            vec![vec![2e-240, 0.5e-240], vec![0.5e-240, 1.5e-240]],
            vec![0.0, 0.0],
            vec![1e-120, 0.5e-120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "psd_huge_1e240",
            vec![vec![2e240, 0.5e240], vec![0.5e240, 1.5e240]],
            vec![0.0, 0.0],
            vec![1e120, 0.5e120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "psd_singular_tiny_on",
            vec![vec![1e-240, 1e-240], vec![1e-240, 1e-240]],
            vec![0.0, 0.0],
            vec![1e-120, 1e-120],
            &["logpdf", "pdf", "entropy"][..],
        ),
        (
            "psd_singular_tiny_off",
            vec![vec![1e-240, 1e-240], vec![1e-240, 1e-240]],
            vec![0.0, 0.0],
            vec![1e-120, -1e-120],
            &["logpdf", "pdf"][..],
        ),
        (
            "psd_singular_huge_on",
            vec![vec![1e240, 1e240], vec![1e240, 1e240]],
            vec![0.0, 0.0],
            vec![1e120, 1e120],
            &["logpdf", "pdf", "entropy"][..],
        ),
    ] {
        push_point_funcs(
            &mut points,
            name,
            mean,
            CovSpec::Psd {
                cov: mat,
                allow_singular: true,
            },
            x,
            funcs,
        );
    }

    // Batch `logpdf_many` cases across representations (including mixed on/off support).
    let batches = vec![
        BatchCase {
            case_id: "batch_diag_singular".to_string(),
            mean: vec![0.0, -2.0],
            cov_spec: CovSpec::Diagonal {
                diag: vec![4.0, 0.0],
            },
            xs: vec![vec![0.0, -2.0], vec![2.0, -2.0], vec![2.0, -1.5]],
        },
        BatchCase {
            case_id: "batch_chol_tiny".to_string(),
            mean: vec![0.0, 0.0],
            cov_spec: CovSpec::Cholesky {
                lower: vec![vec![2e-120, 0.0], vec![1e-120, 1.5e-120]],
            },
            xs: vec![
                vec![0.0, 0.0],
                vec![1e-120, -0.5e-120],
                vec![-2e-120, 1.5e-120],
            ],
        },
        BatchCase {
            case_id: "batch_eig_singular_rot".to_string(),
            mean: vec![1.0, -2.0],
            cov_spec: CovSpec::Eigendecomposition {
                eigenvalues: vec![4.0, 0.0],
                eigenvectors: v2,
            },
            xs: vec![
                vec![1.0, -2.0],
                vec![1.0 + 2.0 * q, -2.0 + 2.0 * q],
                vec![1.0 + 2.0 * q, -2.0 - 2.0 * q],
            ],
        },
        BatchCase {
            case_id: "batch_prec_huge_cov".to_string(),
            mean: vec![0.0, 0.0],
            cov_spec: CovSpec::Precision {
                precision: vec![vec![2e-240, 0.5e-240], vec![0.5e-240, 1.5e-240]],
                covariance: None,
            },
            xs: vec![
                vec![0.0, 0.0],
                vec![1e120, -0.5e120],
                vec![-0.5e120, 1.5e120],
            ],
        },
    ];

    OracleQuery { points, batches }
}

fn scipy_oracle_or_skip(query: &OracleQuery) -> Option<OracleResult> {
    let script = r#"
import json
import math
import sys
import warnings
import numpy as np
import scipy
from scipy.stats import Covariance, multivariate_normal

warnings.filterwarnings("ignore", category=RuntimeWarning)

def encode_scalar(v):
    v = float(v)
    if math.isnan(v):
        return {"kind": "nan"}
    if math.isinf(v):
        return {"kind": "pos_inf" if v > 0 else "neg_inf"}
    return {"kind": "finite", "value": v}

def build_rv(mean, spec):
    kind = spec["kind"]
    if kind == "raw_matrix":
        return multivariate_normal(mean=mean, cov=spec["cov"])
    if kind == "diagonal":
        cov = Covariance.from_diagonal(spec["diag"])
        return multivariate_normal(mean=mean, cov=cov)
    if kind == "cholesky":
        cov = Covariance.from_cholesky(spec["lower"])
        return multivariate_normal(mean=mean, cov=cov)
    if kind == "eigendecomposition":
        cov = Covariance.from_eigendecomposition((spec["eigenvalues"], spec["eigenvectors"]))
        return multivariate_normal(mean=mean, cov=cov)
    if kind == "precision":
        cov = Covariance.from_precision(spec["precision"], covariance=spec["covariance"])
        return multivariate_normal(mean=mean, cov=cov)
    if kind == "psd":
        return multivariate_normal(mean=mean, cov=spec["cov"], allow_singular=spec["allow_singular"])
    raise ValueError(f"unknown cov_spec kind: {kind}")

q = json.load(sys.stdin)
points = []
for case in q["points"]:
    cid = case["case_id"]
    func = case["func"]
    try:
        rv = build_rv(case["mean"], case["cov_spec"])
        if func == "pdf":
            val = rv.pdf(case["x"])
        elif func == "logpdf":
            val = rv.logpdf(case["x"])
        elif func == "entropy":
            val = rv.entropy()
        else:
            raise ValueError(f"unknown func: {func}")
        points.append({"case_id": cid, "scalar": encode_scalar(val)})
    except Exception as exc:
        points.append({"case_id": cid, "scalar": {"kind": "err", "message": f"{type(exc).__name__}: {exc}"}})

batches = []
for b in q["batches"]:
    rv = build_rv(b["mean"], b["cov_spec"])
    vals = np.atleast_1d(rv.logpdf(np.asarray(b["xs"], dtype=float)))
    batches.append({"case_id": b["case_id"], "values": [encode_scalar(v) for v in vals]})

print(json.dumps({
    "scipy_version": scipy.__version__,
    "numpy_version": np.__version__,
    "points": points,
    "batches": batches,
}))
"#;

    let query_json = serde_json::to_string(query).expect("serialize mvn query");
    let mut child = match fsci_conformance::scipy_oracle_command()
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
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
    eprintln!(
        "diff_stats_mvn oracle: SciPy {} / NumPy {}",
        oracle.scipy_version, oracle.numpy_version
    );
    assert_eq!(oracle.points.len(), query.points.len());
    assert_eq!(oracle.batches.len(), query.batches.len());

    let pmap: HashMap<String, PointArm> = oracle
        .points
        .into_iter()
        .map(|r| (r.case_id.clone(), r))
        .collect();

    let start = Instant::now();
    let mut diffs = Vec::new();
    let mut max_abs_overall = 0.0_f64;
    let mut max_rel_overall = 0.0_f64;
    let mut ledger = CompareLedger::new(
        "diff_stats_mvn",
        &["pdf", "logpdf", "entropy", "logpdf_many"],
    );

    for case in &query.points {
        let arm = pmap.get(&case.case_id).expect("validated oracle");
        if case.expect_error {
            assert!(
                arm.scalar.err_message().is_some(),
                "expected SciPy error for {}, got {:?}",
                case.case_id,
                arm.scalar
            );
            let fsci_refused = build_mvn(&case.mean, &case.cov_spec).is_err();
            ledger.expected_raise(&case.func, &case.case_id, fsci_refused);
            diffs.push(CaseDiff {
                case_id: case.case_id.clone(),
                func: case.func.clone(),
                abs_diff: 0.0,
                rel_diff: 0.0,
                pass: fsci_refused,
            });
            continue;
        }
        let scipy_opt = arm.scalar.to_option_f64();
        let fsci_opt = fsci_eval(case);
        assert!(
            scipy_opt.is_some(),
            "unexpected SciPy error for {}: {:?}",
            case.case_id,
            arm.scalar.err_message()
        );
        let Some((scipy_v, rust_v)) = ledger.pair(&case.func, &case.case_id, scipy_opt, fsci_opt)
        else {
            // Non-finite pair (e.g. -inf == -inf off support) was already checked by ledger.pair.
            if let (Some(s), Some(r)) = (scipy_opt, fsci_opt) {
                let matched = (s.is_infinite() && r == s) || (s.is_nan() && r.is_nan());
                diffs.push(CaseDiff {
                    case_id: case.case_id.clone(),
                    func: case.func.clone(),
                    abs_diff: 0.0,
                    rel_diff: 0.0,
                    pass: matched,
                });
            }
            continue;
        };
        let (abs_diff, rel_diff, pass) = within_tolerance(rust_v, scipy_v);
        max_abs_overall = max_abs_overall.max(abs_diff);
        max_rel_overall = max_rel_overall.max(rel_diff);
        ledger.compared(&case.func, &case.case_id, pass);
        diffs.push(CaseDiff {
            case_id: case.case_id.clone(),
            func: case.func.clone(),
            abs_diff,
            rel_diff,
            pass,
        });
    }

    // Batch `logpdf_many` parity against vectorized SciPy `rv.logpdf(X)`.
    let bmap: HashMap<String, BatchArm> = oracle
        .batches
        .into_iter()
        .map(|b| (b.case_id.clone(), b))
        .collect();
    for batch in &query.batches {
        let arm = bmap.get(&batch.case_id).expect("validated batch oracle");
        let dist = build_mvn(&batch.mean, &batch.cov_spec).expect("fsci batch mvn");
        let got = dist.logpdf_many(&batch.xs).expect("fsci logpdf_many");
        assert_eq!(got.len(), arm.values.len());
        for (idx, (scipy_scalar, &rust_v)) in arm.values.iter().zip(&got).enumerate() {
            let cid = format!("{}_row{idx}", batch.case_id);
            let scipy_opt = scipy_scalar.to_option_f64();
            let Some((scipy_v, rust_v)) = ledger.pair("logpdf_many", &cid, scipy_opt, Some(rust_v))
            else {
                if let Some(s) = scipy_opt {
                    let matched =
                        (s.is_infinite() && rust_v == s) || (s.is_nan() && rust_v.is_nan());
                    diffs.push(CaseDiff {
                        case_id: cid,
                        func: "logpdf_many".to_string(),
                        abs_diff: 0.0,
                        rel_diff: 0.0,
                        pass: matched,
                    });
                }
                continue;
            };
            let (abs_diff, rel_diff, pass) = within_tolerance(rust_v, scipy_v);
            max_abs_overall = max_abs_overall.max(abs_diff);
            max_rel_overall = max_rel_overall.max(rel_diff);
            ledger.compared("logpdf_many", &cid, pass);
            diffs.push(CaseDiff {
                case_id: cid,
                func: "logpdf_many".to_string(),
                abs_diff,
                rel_diff,
                pass,
            });
        }
    }

    // Singular rvs sampling invariant across diagonal, rotated eigendecomposition (tiny/unit/huge),
    // and PSD representations: every draw must stay inside the affine support.
    let v2 = basis_2d_45();
    let mut rng = StdRng::seed_from_u64(20261217);
    for (label, cov) in [
        ("diag_sing", Covariance::from_diagonal(&[4.0, 0.0]).unwrap()),
        (
            "eig_sing_unit",
            Covariance::from_eigendecomposition(&[4.0, 0.0], &v2).unwrap(),
        ),
        (
            "eig_sing_tiny",
            Covariance::from_eigendecomposition(&[4e-240, 0.0], &v2).unwrap(),
        ),
        (
            "eig_sing_huge",
            Covariance::from_eigendecomposition(&[4e240, 0.0], &v2).unwrap(),
        ),
        (
            "psd_sing_tiny",
            Covariance::from_psd(&[vec![1e-240, 1e-240], vec![1e-240, 1e-240]]).unwrap(),
        ),
    ] {
        let mean = [0.0, 0.0];
        let mvn = MultivariateNormal::from_covariance(&mean, &cov).expect("singular mvn");
        for sample in mvn.rvs(16, &mut rng) {
            assert!(
                cov.in_support(&sample).unwrap(),
                "{label}: sample {sample:?} left affine support"
            );
            assert!(
                mvn.logpdf(&sample).unwrap().is_finite(),
                "{label}: sample {sample:?} had non-finite logpdf"
            );
        }
    }

    let all_pass = diffs.iter().all(|d| d.pass);

    let log = DiffLog {
        test_id: "diff_stats_mvn".into(),
        category: "scipy.stats.multivariate_normal across all Covariance representations & scales"
            .into(),
        case_count: diffs.len(),
        compared: ledger.counts().clone(),
        max_abs_diff: max_abs_overall,
        max_rel_diff: max_rel_overall,
        pass: all_pass,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
        cases: diffs.clone(),
    };

    emit_log(&log);

    for d in &diffs {
        if !d.pass {
            eprintln!(
                "mvn {} mismatch: {} abs={:.3e} rel={:.3e}",
                d.func, d.case_id, d.abs_diff, d.rel_diff
            );
        }
    }

    assert!(
        all_pass,
        "mvn conformance failed: {} cases, max_abs={:.3e}, max_rel={:.3e}",
        diffs.len(),
        max_abs_overall,
        max_rel_overall
    );
    ledger.finish(12);
}
