#![forbid(unsafe_code)]
//! Live SciPy differential coverage for `scipy.stats.Covariance` (`whiten`,
//! `colorize`, `whiten_many`, `colorize_many`, `log_pdet`, `rank`, `covariance`,
//! `in_support`) across every representation (`from_diagonal`, `from_cholesky`,
//! `from_eigendecomposition`, `from_precision`, `from_psd`), extreme scales
//! (`1e-240`, `1e240`, anisotropic), singular/rank-deficient inputs, and 1D/2D
//! batches, plus live-SciPy checks for all `from_covariance` distribution callers.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fsci_conformance::{ArmCounts, CompareLedger};
use fsci_stats::{Covariance, InvWishart, MatrixNormal, MatrixT, MultivariateT, Wishart};
use serde::{Deserialize, Serialize};

const PACKET_ID: &str = "FSCI-P2C-007";
const REQUIRE_SCIPY_ENV: &str = "FSCI_REQUIRE_SCIPY_ORACLE";

/// Pure relative tolerance for nonzero whitened/colorized/covariance entries at
/// any scale (`1e-240` through `1e240`): no absolute floor masks tiny-scale errors.
const TRANSFORM_REL_TOL: f64 = 1.0e-12;
/// Wilkinson condition-scaled dot-product cancellation tolerance (`|x| · |M[:, j]|`):
/// bounds FMA/rounding noise on mathematically-zero orthogonal projections (e.g.,
/// OpenBLAS DGEMM on wide-spread eigendecompositions) while remaining exact `0.0`
/// when `|x| · |M[:, j]| == 0` (diagonal null directions and zero inputs).
const COND_CANCELLATION_TOL: f64 = 1.0e-13;
/// Tolerance for scalar `log_pdet` and `from_covariance` caller `logpdf`/`entropy`.
const SCALAR_ABS_TOL: f64 = 1.0e-11;
const SCALAR_REL_TOL: f64 = 1.0e-11;
/// Tolerance for caller distributions involving `multigammaln` / `digamma`.
const CALLER_REL_TOL: f64 = 1.0e-9;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CovSpec {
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
}

#[derive(Debug, Clone, Serialize)]
struct CovTransformCase {
    case_id: String,
    spec: CovSpec,
    x_1d: Vec<f64>,
    z_1d: Vec<f64>,
    x_2d: Vec<Vec<f64>>,
    z_2d: Vec<Vec<f64>>,
    support_points: Vec<Vec<f64>>,
    check_support: bool,
    exact_zero_null: bool,
}

#[derive(Debug, Clone, Serialize)]
struct PsdCase {
    case_id: String,
    matrix: Vec<Vec<f64>>,
    x_1d: Vec<f64>,
    x_2d: Vec<Vec<f64>>,
    support_points: Vec<Vec<f64>>,
    check_support: bool,
}

#[derive(Debug, Clone, Serialize)]
struct TransformOracleQuery {
    cases: Vec<CovTransformCase>,
    psd_cases: Vec<PsdCase>,
}

#[derive(Debug, Clone, Deserialize)]
struct CovTransformOracle {
    case_id: String,
    rank: usize,
    shape: [usize; 2],
    log_pdet: f64,
    covariance: Vec<Vec<f64>>,
    whiten_1d: Vec<f64>,
    colorize_1d: Vec<f64>,
    whiten_2d: Vec<Vec<f64>>,
    colorize_2d: Vec<Vec<f64>>,
    whiten_empty_shape: [usize; 2],
    colorize_empty_shape: [usize; 2],
    support: Option<Vec<bool>>,
}

#[derive(Debug, Clone, Deserialize)]
struct PsdOracle {
    case_id: String,
    rank: usize,
    log_pdet: f64,
    whiten_1d_norm_sq: f64,
    whiten_2d_norm_sq: Vec<f64>,
    support: Vec<bool>,
}

#[derive(Debug, Clone, Deserialize)]
struct TransformOracleResult {
    scipy_version: String,
    numpy_version: String,
    cases: Vec<CovTransformOracle>,
    psd_cases: Vec<PsdOracle>,
}

#[derive(Debug, Clone, Serialize)]
struct DiffLog {
    test_id: String,
    category: String,
    compared: BTreeMap<String, ArmCounts>,
    max_rel_diff: f64,
    pass: bool,
    timestamp_ms: u128,
    duration_ns: u128,
}

fn output_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/artifacts/{PACKET_ID}/diff"))
}

fn emit_log(log: &DiffLog) {
    let dir = output_dir();
    fs::create_dir_all(&dir).expect("create covariance diff output dir");
    let path = dir.join(format!("{}.json", log.test_id));
    let json = serde_json::to_string_pretty(log).expect("serialize covariance diff log");
    fs::write(path, json).expect("write covariance diff log");
}

fn timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

fn build_cov(spec: &CovSpec) -> Covariance {
    match spec {
        CovSpec::Diagonal { diag } => Covariance::from_diagonal(diag).expect("from_diagonal"),
        CovSpec::Cholesky { lower } => Covariance::from_cholesky(lower).expect("from_cholesky"),
        CovSpec::Eigendecomposition {
            eigenvalues,
            eigenvectors,
        } => Covariance::from_eigendecomposition(eigenvalues, eigenvectors)
            .expect("from_eigendecomposition"),
        CovSpec::Precision {
            precision,
            covariance,
        } => Covariance::from_precision_with_covariance(precision, covariance.as_deref())
            .expect("from_precision"),
    }
}

fn basis_2d_45() -> Vec<Vec<f64>> {
    let q = 0.5_f64.sqrt();
    vec![vec![q, -q], vec![q, q]]
}

fn basis_2d_angle(theta: f64) -> Vec<Vec<f64>> {
    vec![
        vec![theta.cos(), -theta.sin()],
        vec![theta.sin(), theta.cos()],
    ]
}

fn basis_3d_orthonormal() -> Vec<Vec<f64>> {
    let a = 1.0 / 3.0_f64.sqrt();
    let b = 1.0 / 2.0_f64.sqrt();
    let c = 1.0 / 6.0_f64.sqrt();
    vec![vec![a, b, c], vec![a, -b, c], vec![a, 0.0, -2.0 * c]]
}

/// Coordinate-wise `|x| · |op|` scale for Wilkinson dot-product rounding bounds.
fn whiten_cond_scales(spec: &CovSpec, x: &[f64]) -> Vec<f64> {
    match spec {
        CovSpec::Diagonal { diag } => x
            .iter()
            .zip(diag)
            .map(|(&xi, &d)| if d > 0.0 { xi.abs() / d.sqrt() } else { 0.0 })
            .collect(),
        CovSpec::Eigendecomposition {
            eigenvalues,
            eigenvectors,
        } => (0..eigenvalues.len())
            .map(|j| {
                let w = eigenvalues[j];
                if w <= 0.0 {
                    0.0
                } else {
                    let s = w.sqrt();
                    x.iter()
                        .enumerate()
                        .map(|(i, &xi)| (xi * eigenvectors[i][j]).abs() / s)
                        .sum()
                }
            })
            .collect(),
        CovSpec::Cholesky { .. } | CovSpec::Precision { .. } => vec![0.0; x.len()],
    }
}

fn colorize_cond_scales(spec: &CovSpec, z: &[f64]) -> Vec<f64> {
    match spec {
        CovSpec::Diagonal { diag } => z
            .iter()
            .zip(diag)
            .map(|(&zi, &d)| if d > 0.0 { zi.abs() * d.sqrt() } else { 0.0 })
            .collect(),
        CovSpec::Cholesky { lower } => (0..lower.len())
            .map(|i| (0..=i).map(|j| (lower[i][j] * z[j]).abs()).sum())
            .collect(),
        CovSpec::Eigendecomposition {
            eigenvalues,
            eigenvectors,
        } => (0..eigenvalues.len())
            .map(|i| {
                eigenvalues
                    .iter()
                    .enumerate()
                    .map(|(j, &w)| {
                        if w > 0.0 {
                            (z[j] * (eigenvectors[i][j] * w.sqrt())).abs()
                        } else {
                            0.0
                        }
                    })
                    .sum()
            })
            .collect(),
        CovSpec::Precision { .. } => vec![0.0; z.len()],
    }
}

/// Pure scale-relative vector comparison with optional Wilkinson dot-product
/// cancellation scales. Every nonzero expected entry outside cancellation noise
/// must agree within `TRANSFORM_REL_TOL * |expected|` (so tiny `1e-120` entries
/// cannot hide behind an absolute floor). Expected zeros with zero condition
/// scale require exact `0.0`.
fn check_vec_close(
    got: &[f64],
    expected: &[f64],
    cond_scales: Option<&[f64]>,
    exact_zero: bool,
    label: &str,
) -> Result<f64, String> {
    if got.len() != expected.len() {
        return Err(format!(
            "{label}: length mismatch got {} vs expected {}",
            got.len(),
            expected.len()
        ));
    }
    let row_scale = expected.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let mut max_rel = 0.0_f64;
    for (idx, (&g, &e)) in got.iter().zip(expected).enumerate() {
        if !g.is_finite() || !e.is_finite() {
            return Err(format!("{label}[{idx}]: non-finite got={g} expected={e}"));
        }
        let abs_diff = (g - e).abs();
        let cond_tol = if exact_zero {
            0.0
        } else if let Some(scales) = cond_scales {
            COND_CANCELLATION_TOL * scales[idx]
        } else {
            0.0
        };
        if e == 0.0 {
            let tol = if exact_zero || row_scale == 0.0 {
                cond_tol
            } else {
                cond_tol.max(COND_CANCELLATION_TOL * row_scale)
            };
            if abs_diff > tol {
                return Err(format!(
                    "{label}[{idx}]: expected 0.0, got {g:.17e} (tol={tol:.3e})"
                ));
            }
            if row_scale > 0.0 {
                max_rel = max_rel.max(abs_diff / row_scale);
            }
        } else {
            let tol = (TRANSFORM_REL_TOL * e.abs()).max(cond_tol);
            let rel = abs_diff / e.abs();
            if abs_diff > tol {
                return Err(format!(
                    "{label}[{idx}]: got={g:.17e} expected={e:.17e} abs={abs_diff:.3e} rel={rel:.3e} > tol={tol:.3e}"
                ));
            }
            if cond_tol <= TRANSFORM_REL_TOL * e.abs() {
                max_rel = max_rel.max(rel);
            }
        }
    }
    Ok(max_rel)
}

fn check_scalar_close(got: f64, expected: f64, rel_tol: f64, abs_tol: f64) -> (f64, bool) {
    if !got.is_finite() || !expected.is_finite() {
        return (f64::INFINITY, false);
    }
    let abs_diff = (got - expected).abs();
    let denom = expected.abs();
    let rel_diff = if denom > 0.0 {
        abs_diff / denom
    } else {
        abs_diff
    };
    let pass = if denom == 0.0 {
        abs_diff <= abs_tol
    } else if !(1e-6..=1e6).contains(&denom) {
        rel_diff <= rel_tol
    } else {
        abs_diff <= abs_tol || rel_diff <= rel_tol
    };
    (rel_diff, pass)
}

fn generate_transform_query() -> TransformOracleQuery {
    let v2 = basis_2d_45();
    let v2_ang = basis_2d_angle(0.6);
    let v3 = basis_3d_orthonormal();
    let q = 0.5_f64.sqrt();

    let mut cases = Vec::new();
    let mut add = |id: &str,
                   spec: CovSpec,
                   x_1d: Vec<f64>,
                   z_1d: Vec<f64>,
                   x_2d: Vec<Vec<f64>>,
                   z_2d: Vec<Vec<f64>>,
                   support_points: Vec<Vec<f64>>,
                   check_support: bool,
                   exact_zero_null: bool| {
        cases.push(CovTransformCase {
            case_id: id.to_string(),
            spec,
            x_1d,
            z_1d,
            x_2d,
            z_2d,
            support_points,
            check_support,
            exact_zero_null,
        });
    };

    // --- 1. Diagonal ---
    add(
        "diag_1d_unit",
        CovSpec::Diagonal { diag: vec![4.0] },
        vec![3.0],
        vec![-1.5],
        vec![vec![0.0], vec![2.0], vec![-5.0]],
        vec![vec![0.0], vec![1.0], vec![-2.5]],
        vec![vec![0.0], vec![2.0]],
        true,
        true,
    );
    add(
        "diag_1d_zero",
        CovSpec::Diagonal { diag: vec![0.0] },
        vec![3.0],
        vec![-1.5],
        vec![vec![0.0], vec![2.0]],
        vec![vec![0.0], vec![1.0]],
        vec![vec![0.0], vec![1.0]],
        true,
        true,
    );
    for (name, diag, scale) in [
        ("diag_2d_unit", vec![4.0, 9.0], 1.0_f64),
        ("diag_2d_tiny_1e_240", vec![4e-240, 9e-240], 1e-120),
        ("diag_2d_huge_1e240", vec![4e240, 9e240], 1e120),
    ] {
        add(
            name,
            CovSpec::Diagonal { diag },
            vec![2.0 * scale, -6.0 * scale],
            vec![1.25, -0.75],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale, 3.0 * scale],
                vec![-4.0 * scale, 9.0 * scale],
                vec![0.5 * scale, -1.5 * scale],
            ],
            vec![
                vec![0.0, 0.0],
                vec![1.0, -2.0],
                vec![-0.5, 0.25],
                vec![3.0, 1.5],
            ],
            vec![vec![0.0, 0.0], vec![scale, -scale]],
            true,
            true,
        );
    }
    add(
        "diag_2d_mixed_extreme",
        CovSpec::Diagonal {
            diag: vec![1e-240, 1e240],
        },
        vec![2e-120, -3e120],
        vec![1.5, -2.5],
        vec![vec![0.0, 0.0], vec![1e-120, 1e120], vec![-4e-120, 0.5e120]],
        vec![vec![0.0, 0.0], vec![1.0, -1.0], vec![-2.0, 0.25]],
        vec![vec![1e-120, 1e120]],
        true,
        true,
    );
    for (name, var, scale) in [
        ("diag_2d_singular_unit", 4.0_f64, 1.0_f64),
        ("diag_2d_singular_tiny", 4e-240, 1e-120),
        ("diag_2d_singular_huge", 4e240, 1e120),
    ] {
        add(
            name,
            CovSpec::Diagonal {
                diag: vec![var, 0.0],
            },
            vec![2.0 * scale, 7.0 * scale],
            vec![1.5, -3.0],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale, 0.0],
                vec![-4.0 * scale, 5.0 * scale],
            ],
            vec![vec![0.0, 0.0], vec![1.0, 2.0], vec![-0.5, -4.0]],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale, 0.0],
                vec![2.0 * scale, 1.0],
            ],
            true,
            true,
        );
    }
    add(
        "diag_2d_rank0",
        CovSpec::Diagonal {
            diag: vec![0.0, 0.0],
        },
        vec![1.0, -2.0],
        vec![3.0, -4.0],
        vec![vec![0.0, 0.0], vec![1.0, -2.0]],
        vec![vec![0.0, 0.0], vec![1.0, -2.0]],
        vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0]],
        true,
        true,
    );
    add(
        "diag_3d_rank2_singular",
        CovSpec::Diagonal {
            diag: vec![4.0, 0.0, 9.0],
        },
        vec![2.0, 5.0, -6.0],
        vec![1.0, 2.0, -0.5],
        vec![vec![2.0, 0.0, -3.0], vec![-4.0, 1.0, 6.0]],
        vec![vec![0.5, -3.0, 1.0], vec![-1.0, 4.0, 0.25]],
        vec![vec![2.0, 0.0, -3.0], vec![2.0, 0.1, -3.0]],
        true,
        true,
    );

    // --- 2. Cholesky ---
    add(
        "chol_1d_unit",
        CovSpec::Cholesky {
            lower: vec![vec![2.5]],
        },
        vec![5.0],
        vec![-2.0],
        vec![vec![0.0], vec![2.5], vec![-7.5]],
        vec![vec![0.0], vec![1.0], vec![-3.0]],
        vec![],
        false,
        true,
    );
    for (name, scale) in [
        ("chol_2d_unit", 1.0_f64),
        ("chol_2d_tiny_1e_240", 1e-120),
        ("chol_2d_huge_1e240", 1e120),
    ] {
        add(
            name,
            CovSpec::Cholesky {
                lower: vec![vec![2.0 * scale, 0.0], vec![1.0 * scale, 1.5 * scale]],
            },
            vec![1.0 * scale, -0.5 * scale],
            vec![1.25, -0.75],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale, 1.0 * scale],
                vec![-scale, 2.5 * scale],
                vec![0.5 * scale, -1.5 * scale],
            ],
            vec![
                vec![0.0, 0.0],
                vec![1.0, 0.0],
                vec![0.0, 1.0],
                vec![-1.5, 2.25],
            ],
            vec![],
            false,
            false,
        );
    }
    add(
        "chol_3d_unit",
        CovSpec::Cholesky {
            lower: vec![
                vec![1.5, 0.0, 0.0],
                vec![-0.4, 1.2, 0.0],
                vec![0.2, 0.6, 0.9],
            ],
        },
        vec![1.1, -0.3, 1.4],
        vec![0.5, -1.2, 0.8],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![1.5, -0.4, 0.2],
            vec![-0.7, 2.1, -1.3],
        ],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, -1.0, 0.5],
            vec![-0.25, 0.75, 1.5],
        ],
        vec![],
        false,
        false,
    );
    add(
        "chol_2d_aniso_extreme",
        CovSpec::Cholesky {
            lower: vec![vec![1e120, 0.0], vec![0.5e120, 1e-120]],
        },
        vec![0.0, 1e-120],
        vec![1.0, -2.0],
        vec![vec![0.0, 1e-120], vec![2e120, 1e120]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-0.5, 2.5]],
        vec![],
        false,
        false,
    );

    // --- 3. Eigendecomposition ---
    add(
        "eig_1d_unit",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![4.0],
            eigenvectors: vec![vec![1.0]],
        },
        vec![3.0],
        vec![-1.5],
        vec![vec![0.0], vec![2.0], vec![-6.0]],
        vec![vec![0.0], vec![1.0], vec![-2.0]],
        vec![vec![0.0], vec![2.0]],
        true,
        true,
    );
    add(
        "eig_1d_zero",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![0.0],
            eigenvectors: vec![vec![1.0]],
        },
        vec![3.0],
        vec![-1.5],
        vec![vec![0.0], vec![2.0]],
        vec![vec![0.0], vec![1.0]],
        vec![], // rank-0 zero-vector support quirk documented & checked explicitly below
        false,
        true,
    );
    for (name, w, v, scale) in [
        ("eig_2d_unit_rot45", vec![4.0, 1.0], v2.clone(), 1.0_f64),
        ("eig_2d_unit_ang06", vec![4.0, 1.0], v2_ang.clone(), 1.0_f64),
        (
            "eig_2d_tiny_1e_240",
            vec![4e-240, 1e-240],
            v2.clone(),
            1e-120,
        ),
        ("eig_2d_huge_1e240", vec![4e240, 1e240], v2.clone(), 1e120),
    ] {
        add(
            name,
            CovSpec::Eigendecomposition {
                eigenvalues: w,
                eigenvectors: v,
            },
            vec![1.0 * scale, 0.5 * scale],
            vec![1.25, -0.75],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale, -scale],
                vec![-0.5 * scale, 1.5 * scale],
            ],
            vec![vec![0.0, 0.0], vec![1.0, -0.5], vec![-2.0, 1.25]],
            vec![vec![0.0, 0.0], vec![scale, -scale]],
            true,
            false,
        );
    }
    add(
        "eig_3d_unit",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![3.0, 1.0, 0.5],
            eigenvectors: v3.clone(),
        },
        vec![0.7, -0.8, 0.4],
        vec![1.0, -0.5, 2.0],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, -0.5, 0.25],
            vec![-2.0, 1.5, -0.75],
        ],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![0.5, -1.0, 1.5],
            vec![-1.2, 0.3, -0.9],
        ],
        vec![vec![0.0, 0.0, 0.0]],
        true,
        false,
    );
    add(
        "eig_2d_wide_aniso",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![1.0, 1e-20],
            eigenvectors: v2.clone(),
        },
        vec![q, q],
        vec![1.0, -0.5],
        vec![vec![q, q], vec![-q * 1e-10, q * 1e-10], vec![1.0, -0.25]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-1.5, 2.5]],
        vec![vec![q, q]],
        true,
        false,
    );
    add(
        "eig_2d_extreme_aniso",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![1e240, 1e-240],
            eigenvectors: v2.clone(),
        },
        vec![q * 1e120, q * 1e120],
        vec![1.0, -0.5],
        vec![
            vec![q * 1e120, q * 1e120],
            vec![-q * 1e-120, q * 1e-120],
            vec![0.0, 0.0],
        ],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, -1.5]],
        vec![vec![q * 1e120, q * 1e120]],
        true,
        false,
    );
    add(
        "eig_2d_unsorted_singular",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![0.0, 4.0],
            eigenvectors: v2.clone(),
        },
        vec![-2.0 * q, 2.0 * q],
        vec![3.0, 1.5],
        vec![vec![-2.0 * q, 2.0 * q], vec![2.0 * q, 2.0 * q]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![2.0, -1.0]],
        vec![vec![-2.0 * q, 2.0 * q], vec![2.0 * q, 2.0 * q]],
        true,
        false,
    );
    for (name, var, scale, off_pt) in [
        (
            "eig_2d_singular_unit",
            4.0_f64,
            1.0_f64,
            vec![2.0 * q, -2.0 * q],
        ),
        (
            "eig_2d_singular_tiny",
            4e-240,
            1e-120,
            vec![2e-120 * q, 0.0],
        ),
        (
            "eig_2d_singular_huge",
            4e240,
            1e120,
            vec![2e120 * q, 2e120 * q + 1e235],
        ),
    ] {
        add(
            name,
            CovSpec::Eigendecomposition {
                eigenvalues: vec![var, 0.0],
                eigenvectors: v2.clone(),
            },
            vec![2.0 * scale * q, 2.0 * scale * q],
            vec![1.0, -0.5],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale * q, 2.0 * scale * q],
                vec![2.0 * scale * q, 0.0],
            ],
            vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![1.0, 5.0]],
            vec![
                vec![0.0, 0.0],
                vec![2.0 * scale * q, 2.0 * scale * q],
                off_pt,
            ],
            true,
            false,
        );
    }
    add(
        "eig_3d_rank2_singular",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![3.0, 1.0, 0.0],
            eigenvectors: v3.clone(),
        },
        vec![
            v3[0][0] + v3[0][1],
            v3[1][0] + v3[1][1],
            v3[2][0] + v3[2][1],
        ],
        vec![1.0, -2.0, 7.0],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![v3[0][0], v3[1][0], v3[2][0]],
            vec![v3[0][2], v3[1][2], v3[2][2]],
        ],
        vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 3.0],
            vec![0.0, 0.0, 5.0],
        ],
        vec![
            vec![
                v3[0][0] + v3[0][1],
                v3[1][0] + v3[1][1],
                v3[2][0] + v3[2][1],
            ],
            vec![v3[0][2], v3[1][2], v3[2][2]],
        ],
        true,
        false,
    );
    add(
        "eig_2d_rank0",
        CovSpec::Eigendecomposition {
            eigenvalues: vec![0.0, 0.0],
            eigenvectors: v2,
        },
        vec![1.0, -2.0],
        vec![3.0, -4.0],
        vec![vec![0.0, 0.0], vec![1.0, -2.0]],
        vec![vec![0.0, 0.0], vec![1.0, -2.0]],
        vec![], // rank-0 zero-vector support quirk checked explicitly below
        false,
        true,
    );

    // --- 4. Precision ---
    add(
        "prec_1d_unit",
        CovSpec::Precision {
            precision: vec![vec![0.25]],
            covariance: None,
        },
        vec![3.0],
        vec![-1.5],
        vec![vec![0.0], vec![2.0], vec![-4.0]],
        vec![vec![0.0], vec![1.0], vec![-2.5]],
        vec![],
        false,
        true,
    );
    for (name, p_scale) in [
        ("prec_2d_unit", 1.0_f64),
        ("prec_2d_tiny_cov_1e_240", 1e240),
        ("prec_2d_huge_cov_1e240", 1e-240),
    ] {
        let x_scale = p_scale.sqrt().recip();
        add(
            name,
            CovSpec::Precision {
                precision: vec![
                    vec![2.0 * p_scale, 0.5 * p_scale],
                    vec![0.5 * p_scale, 1.5 * p_scale],
                ],
                covariance: None,
            },
            vec![1.0 * x_scale, -0.5 * x_scale],
            vec![1.25, -0.75],
            vec![
                vec![0.0, 0.0],
                vec![1.0 * x_scale, -0.5 * x_scale],
                vec![-2.0 * x_scale, 1.5 * x_scale],
            ],
            vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![-0.5, 2.0]],
            vec![],
            false,
            false,
        );
    }
    add(
        "prec_2d_with_cov",
        CovSpec::Precision {
            precision: vec![vec![2.0, 1.0], vec![1.0, 3.0]],
            covariance: Some(vec![vec![0.6, -0.2], vec![-0.2, 0.4]]),
        },
        vec![1.5, -0.5],
        vec![0.75, -1.25],
        vec![vec![0.0, 0.0], vec![1.5, -0.5], vec![-1.0, 2.0]],
        vec![vec![0.0, 0.0], vec![1.0, -1.0], vec![0.5, 0.25]],
        vec![],
        false,
        false,
    );
    add(
        "prec_3d_unit",
        CovSpec::Precision {
            precision: vec![
                vec![2.5, 0.4, -0.2],
                vec![0.4, 1.8, 0.3],
                vec![-0.2, 0.3, 1.4],
            ],
            covariance: None,
        },
        vec![0.8, -0.3, 1.2],
        vec![-0.5, 1.1, 0.6],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![0.8, -0.3, 1.2],
            vec![-1.1, 0.7, -0.4],
        ],
        vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, -0.5, 0.25],
            vec![-0.5, 1.25, -0.75],
        ],
        vec![],
        false,
        false,
    );
    add(
        "prec_2d_aniso_hi_lo",
        CovSpec::Precision {
            precision: vec![vec![2e240, 0.5], vec![0.5, 1.5e-240]],
            covariance: None,
        },
        vec![1e-120, -0.5e120],
        vec![1.0, -0.5],
        vec![
            vec![1e-120, -0.5e120],
            vec![-2e-120, 1.5e120],
            vec![0.0, 0.0],
        ],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-0.5, 1.5]],
        vec![],
        false,
        false,
    );
    add(
        "prec_2d_aniso_lo_hi",
        CovSpec::Precision {
            precision: vec![vec![2e-240, 0.5], vec![0.5, 1.5e240]],
            covariance: None,
        },
        vec![1e120, -0.5e-120],
        vec![1.0, -0.5],
        vec![
            vec![1e120, -0.5e-120],
            vec![-2e120, 1.5e-120],
            vec![0.0, 0.0],
        ],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![-0.5, 1.5]],
        vec![],
        false,
        false,
    );

    // --- 5. PSD cases (compared against SciPy `_PSD` / `CovViaPSD`) ---
    let mut psd_3d_rank2 = vec![vec![0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            psd_3d_rank2[i][j] = 3.0 * v3[i][0] * v3[j][0] + 1.0 * v3[i][1] * v3[j][1];
        }
    }
    let psd_cases = vec![
        PsdCase {
            case_id: "psd_2d_unit".to_string(),
            matrix: vec![vec![2.0, 0.5], vec![0.5, 1.5]],
            x_1d: vec![1.0, -0.5],
            x_2d: vec![vec![0.0, 0.0], vec![1.0, -0.5], vec![-2.0, 1.5]],
            support_points: vec![vec![1.0, -0.5]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_3d_unit".to_string(),
            matrix: vec![
                vec![2.0, 0.3, 0.1],
                vec![0.3, 1.0, 0.2],
                vec![0.1, 0.2, 1.5],
            ],
            x_1d: vec![0.5, -1.0, 0.7],
            x_2d: vec![vec![0.5, -1.0, 0.7], vec![-0.3, 0.8, -0.2]],
            support_points: vec![vec![0.5, -1.0, 0.7]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_tiny_1e_240".to_string(),
            matrix: vec![vec![2e-240, 0.5e-240], vec![0.5e-240, 1.5e-240]],
            x_1d: vec![1e-120, -0.5e-120],
            x_2d: vec![vec![1e-120, -0.5e-120], vec![-2e-120, 1.5e-120]],
            support_points: vec![vec![1e-120, -0.5e-120]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_huge_1e240".to_string(),
            matrix: vec![vec![2e240, 0.5e240], vec![0.5e240, 1.5e240]],
            x_1d: vec![1e120, -0.5e120],
            x_2d: vec![vec![1e120, -0.5e120], vec![-2e120, 1.5e120]],
            support_points: vec![vec![1e120, -0.5e120]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_singular_unit".to_string(),
            matrix: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
            x_1d: vec![1.0, 1.0],
            x_2d: vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![2.0, 0.0]],
            support_points: vec![vec![0.0, 0.0], vec![1.0, 1.0], vec![1.0, -1.0]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_singular_tiny_1e_240".to_string(),
            matrix: vec![vec![1e-240, 1e-240], vec![1e-240, 1e-240]],
            x_1d: vec![1e-120, 1e-120],
            x_2d: vec![vec![1e-120, 1e-120], vec![2e-120, 0.0]],
            support_points: vec![vec![1e-120, 1e-120], vec![1e-120, -1e-120]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_singular_huge_1e240".to_string(),
            matrix: vec![vec![1e240, 1e240], vec![1e240, 1e240]],
            x_1d: vec![1e120, 1e120],
            x_2d: vec![vec![1e120, 1e120], vec![2e120, 0.0]],
            support_points: vec![vec![1e120, 1e120], vec![1e120, 1e120 + 1e235]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_3d_rank2_singular".to_string(),
            matrix: psd_3d_rank2,
            x_1d: vec![
                v3[0][0] + v3[0][1],
                v3[1][0] + v3[1][1],
                v3[2][0] + v3[2][1],
            ],
            x_2d: vec![
                vec![v3[0][0], v3[1][0], v3[2][0]],
                vec![v3[0][2], v3[1][2], v3[2][2]],
            ],
            support_points: vec![
                vec![
                    v3[0][0] + v3[0][1],
                    v3[1][0] + v3[1][1],
                    v3[2][0] + v3[2][1],
                ],
                vec![v3[0][2], v3[1][2], v3[2][2]],
            ],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_relative_cutoff".to_string(),
            matrix: vec![vec![1.0, 0.0], vec![0.0, 1e-12]],
            x_1d: vec![2.0, 0.0],
            x_2d: vec![vec![2.0, 0.0], vec![-1.0, 0.0]],
            support_points: vec![vec![2.0, 0.0], vec![2.0, 1.0]],
            check_support: true,
        },
        PsdCase {
            case_id: "psd_2d_rank0".to_string(),
            matrix: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            x_1d: vec![1.0, -2.0],
            x_2d: vec![vec![0.0, 0.0], vec![1.0, -2.0]],
            support_points: vec![],
            check_support: false,
        },
    ];

    TransformOracleQuery { cases, psd_cases }
}

fn run_transform_oracle(query: &TransformOracleQuery) -> Option<TransformOracleResult> {
    let script = r#"
import json
import sys
import warnings
import numpy as np
import scipy
from scipy.stats import Covariance
from scipy.stats import _covariance as _cov_mod
from scipy.stats import _multivariate as _mv_mod

warnings.filterwarnings("ignore", category=RuntimeWarning)

def build_cov(spec):
    kind = spec["kind"]
    if kind == "diagonal":
        return Covariance.from_diagonal(np.asarray(spec["diag"], dtype=float))
    if kind == "cholesky":
        return Covariance.from_cholesky(np.asarray(spec["lower"], dtype=float))
    if kind == "eigendecomposition":
        return Covariance.from_eigendecomposition((
            np.asarray(spec["eigenvalues"], dtype=float),
            np.asarray(spec["eigenvectors"], dtype=float),
        ))
    if kind == "precision":
        cov_arg = None if spec["covariance"] is None else np.asarray(spec["covariance"], dtype=float)
        return Covariance.from_precision(np.asarray(spec["precision"], dtype=float), covariance=cov_arg)
    raise ValueError(f"unknown spec kind: {kind}")

q = json.load(sys.stdin)
cases_out = []
for c in q["cases"]:
    cov = build_cov(c["spec"])
    d = cov.shape[-1]
    x1 = np.asarray(c["x_1d"], dtype=float)
    z1 = np.asarray(c["z_1d"], dtype=float)
    x2 = np.asarray(c["x_2d"], dtype=float)
    z2 = np.asarray(c["z_2d"], dtype=float)
    empty = np.empty((0, d), dtype=float)
    support = None
    if c["check_support"] and hasattr(cov, "_support_mask"):
        # Evaluate 1D per point: on 2D batches OpenBLAS Haswell DGEMM uses FMA
        # asymmetrically across equal-magnitude opposite-sign terms, leaking
        # ~0.5 ULP (~5e-137 at 1e-120) above SciPy's eigenvalue-scaled eps
        # (~8.9e-247) even for exact on-support points where 1D _support_mask is True.
        support = [bool(cov._support_mask(np.asarray(p, dtype=float))) for p in c["support_points"]]
    cases_out.append({
        "case_id": c["case_id"],
        "rank": int(cov.rank),
        "shape": [int(cov.shape[0]), int(cov.shape[1])],
        "log_pdet": float(cov.log_pdet),
        "covariance": np.asarray(cov.covariance, dtype=float).tolist(),
        "whiten_1d": np.asarray(cov.whiten(x1), dtype=float).tolist(),
        "colorize_1d": np.asarray(cov.colorize(z1), dtype=float).tolist(),
        "whiten_2d": np.asarray(cov.whiten(x2), dtype=float).tolist(),
        "colorize_2d": np.asarray(cov.colorize(z2), dtype=float).tolist(),
        "whiten_empty_shape": list(np.asarray(cov.whiten(empty), dtype=float).shape),
        "colorize_empty_shape": list(np.asarray(cov.colorize(empty), dtype=float).shape),
        "support": support,
    })

psd_out = []
for c in q["psd_cases"]:
    mat = np.asarray(c["matrix"], dtype=float)
    psd = _mv_mod._PSD(mat, allow_singular=True)
    cov = _cov_mod.CovViaPSD(psd)
    x1 = np.asarray(c["x_1d"], dtype=float)
    x2 = np.asarray(c["x_2d"], dtype=float)
    w1 = np.asarray(cov.whiten(x1), dtype=float)
    w2 = np.asarray(cov.whiten(x2), dtype=float)
    support = []
    if c["check_support"] and len(c["support_points"]) > 0:
        support = [bool(cov._support_mask(np.asarray(p, dtype=float))) for p in c["support_points"]]
    psd_out.append({
        "case_id": c["case_id"],
        "rank": int(cov.rank),
        "log_pdet": float(cov.log_pdet),
        "whiten_1d_norm_sq": float(np.sum(np.square(w1))),
        "whiten_2d_norm_sq": [float(v) for v in np.sum(np.square(w2), axis=-1)],
        "support": support,
    })

print(json.dumps({
    "scipy_version": scipy.__version__,
    "numpy_version": np.__version__,
    "cases": cases_out,
    "psd_cases": psd_out,
}))
"#;

    let query_json = serde_json::to_string(query).expect("serialize covariance query");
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
                "failed to spawn python3 for covariance oracle: {e}"
            );
            eprintln!("skipping covariance oracle: python3 not available ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open covariance oracle stdin");
        stdin
            .write_all(query_json.as_bytes())
            .expect("write covariance oracle query");
    }
    let output = child
        .wait_with_output()
        .expect("wait for covariance oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "covariance oracle failed: {stderr}"
        );
        eprintln!("skipping covariance oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse covariance oracle JSON"))
}

#[test]
fn diff_stats_covariance_whiten_colorize_and_metadata() {
    let query = generate_transform_query();
    let Some(oracle) = run_transform_oracle(&query) else {
        return;
    };
    eprintln!(
        "diff_stats_covariance oracle: SciPy {} / NumPy {}",
        oracle.scipy_version, oracle.numpy_version
    );
    assert_eq!(oracle.cases.len(), query.cases.len());
    assert_eq!(oracle.psd_cases.len(), query.psd_cases.len());

    let start = Instant::now();
    let mut max_rel = 0.0_f64;
    let mut ledger = CompareLedger::new(
        "diff_stats_covariance",
        &[
            "whiten_1d",
            "colorize_1d",
            "whiten_2d",
            "colorize_2d",
            "log_pdet",
            "rank",
            "covariance",
            "in_support",
            "psd_invariants",
        ],
    );

    let omap: HashMap<String, CovTransformOracle> = oracle
        .cases
        .into_iter()
        .map(|c| (c.case_id.clone(), c))
        .collect();

    for case in &query.cases {
        let exp = omap.get(&case.case_id).expect("oracle entry");
        let cov = build_cov(&case.spec);

        // Shape and rank
        assert_eq!(
            cov.shape(),
            (exp.shape[0], exp.shape[1]),
            "{}",
            case.case_id
        );
        let rank_ok = cov.rank() == exp.rank;
        ledger.compared("rank", &case.case_id, rank_ok);
        assert!(
            rank_ok,
            "{}: rank got={} scipy={}",
            case.case_id,
            cov.rank(),
            exp.rank
        );

        // log_pdet
        let (rel, ok) =
            check_scalar_close(cov.log_pdet(), exp.log_pdet, SCALAR_REL_TOL, SCALAR_ABS_TOL);
        max_rel = max_rel.max(rel);
        ledger.compared("log_pdet", &case.case_id, ok);
        assert!(
            ok,
            "{}: log_pdet got={:.17e} scipy={:.17e} rel={rel:.3e}",
            case.case_id,
            cov.log_pdet(),
            exp.log_pdet
        );

        // Explicit covariance matrix
        let mut cov_ok = true;
        for (i, (got_row, exp_row)) in cov.covariance().iter().zip(&exp.covariance).enumerate() {
            match check_vec_close(
                got_row,
                exp_row,
                None,
                case.exact_zero_null,
                &format!("{}.cov[{i}]", case.case_id),
            ) {
                Ok(r) => max_rel = max_rel.max(r),
                Err(msg) => {
                    cov_ok = false;
                    eprintln!("{msg}");
                }
            }
        }
        ledger.compared("covariance", &case.case_id, cov_ok);
        assert!(cov_ok, "{}: covariance matrix mismatch", case.case_id);

        // 1D whiten & colorize
        let w1 = cov.whiten(&case.x_1d).expect("fsci whiten 1d");
        let w1_cond = whiten_cond_scales(&case.spec, &case.x_1d);
        let w1_res = check_vec_close(
            &w1,
            &exp.whiten_1d,
            Some(&w1_cond),
            case.exact_zero_null,
            &format!("{}.whiten_1d", case.case_id),
        );
        if let Ok(r) = w1_res {
            max_rel = max_rel.max(r);
        }
        ledger.compared("whiten_1d", &case.case_id, w1_res.is_ok());
        assert!(w1_res.is_ok(), "{}", w1_res.unwrap_err());

        let c1 = cov.colorize(&case.z_1d).expect("fsci colorize 1d");
        let c1_cond = colorize_cond_scales(&case.spec, &case.z_1d);
        let c1_res = check_vec_close(
            &c1,
            &exp.colorize_1d,
            Some(&c1_cond),
            case.exact_zero_null,
            &format!("{}.colorize_1d", case.case_id),
        );
        if let Ok(r) = c1_res {
            max_rel = max_rel.max(r);
        }
        ledger.compared("colorize_1d", &case.case_id, c1_res.is_ok());
        assert!(c1_res.is_ok(), "{}", c1_res.unwrap_err());

        // 2D batch whiten_many & colorize_many (multi-row, single-row, and empty batch)
        assert_eq!(exp.whiten_empty_shape, [0, cov.dim()]);
        assert_eq!(exp.colorize_empty_shape, [0, cov.dim()]);
        assert!(cov.whiten_many(&[]).expect("empty whiten_many").is_empty());
        assert!(
            cov.colorize_many(&[])
                .expect("empty colorize_many")
                .is_empty()
        );
        assert_eq!(
            cov.whiten_many(&case.x_2d[..1]).expect("1-row whiten_many")[0],
            cov.whiten(&case.x_2d[0]).unwrap()
        );
        assert_eq!(
            cov.colorize_many(&case.z_2d[..1])
                .expect("1-row colorize_many")[0],
            cov.colorize(&case.z_2d[0]).unwrap()
        );

        let w2 = cov.whiten_many(&case.x_2d).expect("fsci whiten_many");
        assert_eq!(w2.len(), exp.whiten_2d.len());
        let mut w2_ok = true;
        for (r_idx, (got_row, exp_row)) in w2.iter().zip(&exp.whiten_2d).enumerate() {
            let w_cond = whiten_cond_scales(&case.spec, &case.x_2d[r_idx]);
            match check_vec_close(
                got_row,
                exp_row,
                Some(&w_cond),
                case.exact_zero_null,
                &format!("{}.whiten_2d[{r_idx}]", case.case_id),
            ) {
                Ok(r) => max_rel = max_rel.max(r),
                Err(msg) => {
                    w2_ok = false;
                    eprintln!("{msg}");
                }
            }
        }
        ledger.compared("whiten_2d", &case.case_id, w2_ok);
        assert!(w2_ok, "{}: whiten_2d mismatch", case.case_id);

        let c2 = cov.colorize_many(&case.z_2d).expect("fsci colorize_many");
        assert_eq!(c2.len(), exp.colorize_2d.len());
        let mut c2_ok = true;
        for (r_idx, (got_row, exp_row)) in c2.iter().zip(&exp.colorize_2d).enumerate() {
            let c_cond = colorize_cond_scales(&case.spec, &case.z_2d[r_idx]);
            match check_vec_close(
                got_row,
                exp_row,
                Some(&c_cond),
                case.exact_zero_null,
                &format!("{}.colorize_2d[{r_idx}]", case.case_id),
            ) {
                Ok(r) => max_rel = max_rel.max(r),
                Err(msg) => {
                    c2_ok = false;
                    eprintln!("{msg}");
                }
            }
        }
        ledger.compared("colorize_2d", &case.case_id, c2_ok);
        assert!(c2_ok, "{}: colorize_2d mismatch", case.case_id);

        // Support checks where SciPy exposes `_support_mask`
        if let Some(exp_support) = &exp.support {
            let got_support = cov
                .in_support_many(&case.support_points)
                .expect("in_support_many");
            let sup_ok = got_support == *exp_support;
            ledger.compared("in_support", &case.case_id, sup_ok);
            assert!(
                sup_ok,
                "{}: in_support got={got_support:?} scipy={exp_support:?}",
                case.case_id
            );
        }

        // Dimension-mismatch error checks
        let bad = vec![0.0; cov.dim() + 1];
        assert!(cov.whiten(&bad).is_err());
        assert!(cov.colorize(&bad).is_err());
        assert!(cov.in_support(&bad).is_err());
        assert!(cov.whiten_many(&[case.x_1d.clone(), bad.clone()]).is_err());
        assert!(cov.colorize_many(&[case.z_1d.clone(), bad]).is_err());
    }

    // Documented rank-0 spectral support contract: fsci treats the exact zero
    // vector as in support (unlike SciPy's strict `0.0 < 0.0` in CovViaEigendecomposition).
    let zero_eig = Covariance::from_eigendecomposition(&[0.0, 0.0], &basis_2d_45()).unwrap();
    assert!(zero_eig.in_support(&[0.0, 0.0]).unwrap());
    assert!(!zero_eig.in_support(&[1e-300, 0.0]).unwrap());

    // --- PSD cases against SciPy `_PSD` / `CovViaPSD` ---
    let pmap: HashMap<String, PsdOracle> = oracle
        .psd_cases
        .into_iter()
        .map(|p| (p.case_id.clone(), p))
        .collect();
    for case in &query.psd_cases {
        let exp = pmap.get(&case.case_id).expect("psd oracle entry");
        let cov = Covariance::from_psd(&case.matrix).expect("from_psd");
        let rank_ok = cov.rank() == exp.rank;
        let (pdet_rel, pdet_ok) =
            check_scalar_close(cov.log_pdet(), exp.log_pdet, SCALAR_REL_TOL, SCALAR_ABS_TOL);
        max_rel = max_rel.max(pdet_rel);

        let mat_scale = case
            .matrix
            .iter()
            .flatten()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let check_norm_sq = |x: &[f64], got_n2: f64, exp_n2: f64| -> (f64, bool) {
            if !got_n2.is_finite() || !exp_n2.is_finite() {
                return (f64::INFINITY, false);
            }
            // A vector strictly in the null space has true norm^2 = 0, so
            // Jacobi vs LAPACK eigh orthogonal rounding produces O(eps^2) ~ 1e-30
            // times (||x||^2 / mat_scale). Bound that with TRANSFORM_REL_TOL^2
            // while keeping pure TRANSFORM_REL_TOL relative accuracy on active rows.
            let x_norm_sq: f64 = x.iter().map(|v| v * v).sum();
            let null_floor = if mat_scale > 0.0 && x_norm_sq.is_finite() {
                (x_norm_sq / mat_scale) * TRANSFORM_REL_TOL * TRANSFORM_REL_TOL
            } else {
                0.0
            };
            let diff = (got_n2 - exp_n2).abs();
            let tol = (TRANSFORM_REL_TOL * exp_n2.abs()).max(null_floor);
            let rel = if exp_n2.abs() > null_floor && exp_n2 != 0.0 {
                diff / exp_n2.abs()
            } else {
                0.0
            };
            (rel, diff <= tol)
        };

        let w1 = cov.whiten(&case.x_1d).expect("psd whiten 1d");
        let w1_norm_sq: f64 = w1.iter().map(|v| v * v).sum();
        let (n1_rel, n1_ok) = check_norm_sq(&case.x_1d, w1_norm_sq, exp.whiten_1d_norm_sq);
        max_rel = max_rel.max(n1_rel);

        let w2 = cov.whiten_many(&case.x_2d).expect("psd whiten_many");
        let mut n2_ok = true;
        for (idx, (row, &exp_n2)) in w2.iter().zip(&exp.whiten_2d_norm_sq).enumerate() {
            let got_n2: f64 = row.iter().map(|v| v * v).sum();
            let (r, ok) = check_norm_sq(&case.x_2d[idx], got_n2, exp_n2);
            max_rel = max_rel.max(r);
            if !ok {
                n2_ok = false;
                eprintln!(
                    "{}: psd whiten_2d[{idx}] norm_sq got={got_n2:.17e} scipy={exp_n2:.17e}",
                    case.case_id
                );
            }
        }

        // Basis-independent colorizer invariant: C C^T == effective covariance,
        // and colorize(whiten(x)) is idempotent projection onto range(Sigma_eff).
        let d = cov.dim();
        let cols: Vec<Vec<f64>> = (0..d)
            .map(|j| {
                let mut e = vec![0.0; d];
                e[j] = 1.0;
                cov.colorize(&e).expect("psd colorize basis")
            })
            .collect();
        let c_many = cov
            .colorize_many(
                &(0..d)
                    .map(|j| {
                        let mut e = vec![0.0; d];
                        e[j] = 1.0;
                        e
                    })
                    .collect::<Vec<_>>(),
            )
            .expect("psd colorize_many basis");
        assert_eq!(cols, c_many);

        // Projection idempotence: colorize(whiten(colorize(z))) == colorize(z).
        let z_probe: Vec<f64> = (0..d).map(|i| 0.5 + i as f64).collect();
        let col_z = cov.colorize(&z_probe).expect("psd colorize probe");
        let roundtrip = cov
            .colorize(&cov.whiten(&col_z).expect("psd whiten col_z"))
            .expect("psd re-colorize");
        let proj_ok = check_vec_close(
            &roundtrip,
            &col_z,
            None,
            false,
            &format!("{}.proj_idempotent", case.case_id),
        )
        .is_ok();

        let sup_ok = if case.check_support {
            cov.in_support_many(&case.support_points).unwrap() == exp.support
        } else {
            true
        };

        let all_ok = rank_ok && pdet_ok && n1_ok && n2_ok && proj_ok && sup_ok;
        ledger.compared("psd_invariants", &case.case_id, all_ok);
        assert!(
            all_ok,
            "{}: psd check failed (rank={rank_ok} pdet={pdet_ok} n1={n1_ok} n2={n2_ok} proj={proj_ok} sup={sup_ok})",
            case.case_id
        );
    }

    // --- Cross-representation consistency on the same SPD matrix across scales ---
    for scale in [1e-240_f64, 1.0, 1e240] {
        let s = scale.sqrt();
        // A = [[2, 1], [1, 2]] * scale -> eigenvalues [3, 1] * scale, basis 45 deg,
        // P = A^-1 = [[2/3, -1/3], [-1/3, 2/3]] / scale,
        // L = [[sqrt(2), 0], [1/sqrt(2), sqrt(1.5)]] * s.
        let mat = vec![vec![2.0 * scale, scale], vec![scale, 2.0 * scale]];
        let lower = vec![
            vec![2.0_f64.sqrt() * s, 0.0],
            vec![0.5_f64.sqrt() * s, 1.5_f64.sqrt() * s],
        ];
        let prec = vec![
            vec![(2.0 / 3.0) / scale, (-1.0 / 3.0) / scale],
            vec![(-1.0 / 3.0) / scale, (2.0 / 3.0) / scale],
        ];
        let reps = [
            Covariance::from_cholesky(&lower).unwrap(),
            Covariance::from_precision(&prec).unwrap(),
            Covariance::from_eigendecomposition(&[3.0 * scale, scale], &basis_2d_45()).unwrap(),
            Covariance::from_psd(&mat).unwrap(),
        ];
        let x = [1.5 * s, -0.75 * s];
        let ref_pdet = reps[0].log_pdet();
        let ref_norm_sq: f64 = reps[0].whiten(&x).unwrap().iter().map(|v| v * v).sum();
        for cov in &reps {
            assert_eq!(cov.rank(), 2);
            assert!(check_scalar_close(cov.log_pdet(), ref_pdet, SCALAR_REL_TOL, SCALAR_ABS_TOL).1);
            let w = cov.whiten(&x).unwrap();
            let norm_sq: f64 = w.iter().map(|v| v * v).sum();
            assert!(check_scalar_close(norm_sq, ref_norm_sq, TRANSFORM_REL_TOL, SCALAR_ABS_TOL).1);
            let back = cov.colorize(&w).unwrap();
            check_vec_close(&back, &x, None, false, "cross_rep_roundtrip").unwrap();
        }
    }

    // Negative controls: verify our scale-relative comparator catches a broken
    // zero-return at tiny scale (1e-120) and any off-tolerance perturbation.
    assert!(
        check_vec_close(
            &[0.0, 0.0],
            &[2e-120, 2.5e-121],
            Some(&[2e-120, 2.5e-121]),
            false,
            "neg_ctrl_tiny_zero",
        )
        .is_err(),
        "negative control failed: zero output at 1e-120 must be rejected"
    );
    assert!(
        check_vec_close(
            &[1.0 + 1e-11, -0.5],
            &[1.0, -0.5],
            Some(&[1.0, 0.5]),
            false,
            "neg_ctrl_perturbation",
        )
        .is_err(),
        "negative control failed: 1e-11 perturbation must exceed TRANSFORM_REL_TOL"
    );

    let log = DiffLog {
        test_id: "diff_stats_covariance".into(),
        category: "scipy.stats.Covariance whiten/colorize/metadata across representations & scales"
            .into(),
        compared: ledger.counts().clone(),
        max_rel_diff: max_rel,
        pass: true,
        timestamp_ms: timestamp_ms(),
        duration_ns: start.elapsed().as_nanos(),
    };
    emit_log(&log);
    ledger.finish(10);
}

#[derive(Debug, Clone, Serialize)]
struct CallerCase {
    case_id: String,
    scale: f64,
    mat: Vec<Vec<f64>>,
    x_vec: Vec<f64>,
    x_spd: Vec<Vec<f64>>,
    x_mat: Vec<Vec<f64>>,
    df: f64,
}

#[derive(Debug, Clone, Serialize)]
struct CallerOracleQuery {
    cases: Vec<CallerCase>,
}

#[derive(Debug, Clone, Deserialize)]
struct CallerOracleRow {
    case_id: String,
    mvt_logpdf: f64,
    wishart_logpdf: f64,
    wishart_entropy: f64,
    invwishart_logpdf: f64,
    matrix_normal_logpdf: f64,
    matrix_normal_entropy: f64,
    matrix_t_logpdf: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct CallerOracleResult {
    scipy_version: String,
    numpy_version: String,
    cases: Vec<CallerOracleRow>,
}

fn run_caller_oracle(query: &CallerOracleQuery) -> Option<CallerOracleResult> {
    let script = r#"
import json
import sys
import numpy as np
import scipy
from scipy.stats import invwishart, matrix_normal, matrix_t, multivariate_t, wishart

q = json.load(sys.stdin)
rows = []
for c in q["cases"]:
    mat = np.asarray(c["mat"], dtype=float)
    x_vec = np.asarray(c["x_vec"], dtype=float)
    x_spd = np.asarray(c["x_spd"], dtype=float)
    x_mat = np.asarray(c["x_mat"], dtype=float)
    df = float(c["df"])
    mvt = multivariate_t(loc=np.zeros(2), shape=mat, df=df)
    w = wishart(df=df, scale=mat)
    iw = invwishart(df=df, scale=mat)
    mn = matrix_normal(mean=np.zeros((2, 2)), rowcov=np.eye(2), colcov=mat)
    mt = matrix_t(mean=np.zeros((2, 2)), row_spread=np.eye(2), col_spread=mat, df=df)
    rows.append({
        "case_id": c["case_id"],
        "mvt_logpdf": float(mvt.logpdf(x_vec)),
        "wishart_logpdf": float(w.logpdf(x_spd)),
        "wishart_entropy": float(w.entropy()),
        "invwishart_logpdf": float(iw.logpdf(x_spd)),
        "matrix_normal_logpdf": float(mn.logpdf(x_mat)),
        "matrix_normal_entropy": float(mn.entropy()),
        "matrix_t_logpdf": float(mt.logpdf(x_mat)),
    })

print(json.dumps({
    "scipy_version": scipy.__version__,
    "numpy_version": np.__version__,
    "cases": rows,
}))
"#;

    let query_json = serde_json::to_string(query).expect("serialize caller query");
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
                "failed to spawn python3 for caller oracle: {e}"
            );
            eprintln!("skipping caller oracle: python3 not available ({e})");
            return None;
        }
    };
    {
        let stdin = child.stdin.as_mut().expect("open caller oracle stdin");
        stdin
            .write_all(query_json.as_bytes())
            .expect("write caller oracle query");
    }
    let output = child.wait_with_output().expect("wait for caller oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            std::env::var(REQUIRE_SCIPY_ENV).is_err(),
            "caller oracle failed: {stderr}"
        );
        eprintln!("skipping caller oracle: scipy not available\n{stderr}");
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    Some(serde_json::from_str(&stdout).expect("parse caller oracle JSON"))
}

#[test]
fn diff_stats_from_covariance_callers_across_scales() {
    // Compare MultivariateT, Wishart, InvWishart, MatrixNormal, and MatrixT
    // constructed via `from_covariance` (diagonal, Cholesky, eigendecomposition,
    // precision, and PSD representations) against live SciPy across unit, tiny
    // (1e-240), and huge (1e240) scales.
    let mut cases = Vec::new();
    for (label, scale) in [
        ("unit", 1.0_f64),
        ("tiny_1e_240", 1e-240),
        ("huge_1e240", 1e240),
    ] {
        let s = scale.sqrt();
        // Diagonal SPD matrix (tests all 5 representations on the same matrix)
        cases.push(CallerCase {
            case_id: format!("diag_{label}"),
            scale,
            mat: vec![vec![2.0 * scale, 0.0], vec![0.0, 4.0 * scale]],
            x_vec: vec![1.0 * s, -1.5 * s],
            x_spd: vec![
                vec![3.0 * scale, 0.5 * scale],
                vec![0.5 * scale, 5.0 * scale],
            ],
            x_mat: vec![vec![1.0 * s, -0.5 * s], vec![0.5 * s, 1.25 * s]],
            df: 5.0,
        });
        // Correlated SPD matrix [[2, 1], [1, 2]] * scale (tests Cholesky, eig, precision, PSD)
        cases.push(CallerCase {
            case_id: format!("corr_{label}"),
            scale,
            mat: vec![vec![2.0 * scale, scale], vec![scale, 2.0 * scale]],
            x_vec: vec![1.0 * s, -0.5 * s],
            x_spd: vec![
                vec![4.0 * scale, 1.5 * scale],
                vec![1.5 * scale, 3.5 * scale],
            ],
            x_mat: vec![vec![1.0 * s, -0.5 * s], vec![0.5 * s, 1.0 * s]],
            df: 5.0,
        });
    }

    let query = CallerOracleQuery {
        cases: cases.clone(),
    };
    let Some(oracle) = run_caller_oracle(&query) else {
        return;
    };
    eprintln!(
        "diff_stats_from_covariance_callers oracle: SciPy {} / NumPy {}",
        oracle.scipy_version, oracle.numpy_version
    );

    let omap: HashMap<String, CallerOracleRow> = oracle
        .cases
        .into_iter()
        .map(|r| (r.case_id.clone(), r))
        .collect();

    let mut ledger = CompareLedger::new(
        "diff_stats_from_covariance_callers",
        &[
            "mvt_logpdf",
            "wishart_logpdf",
            "wishart_entropy",
            "invwishart_logpdf",
            "matrix_normal_logpdf",
            "matrix_normal_entropy",
            "matrix_t_logpdf",
        ],
    );

    let eye_cov = Covariance::from_diagonal(&[1.0, 1.0]).unwrap();
    let zero_mean = vec![vec![0.0, 0.0], vec![0.0, 0.0]];

    for case in &cases {
        let exp = omap.get(&case.case_id).expect("caller oracle row");
        let scale = case.scale;
        let s = scale.sqrt();

        let reps: Vec<(&str, Covariance)> = if case.case_id.starts_with("diag_") {
            vec![
                (
                    "diagonal",
                    Covariance::from_diagonal(&[2.0 * scale, 4.0 * scale]).unwrap(),
                ),
                (
                    "cholesky",
                    Covariance::from_cholesky(&[vec![2.0_f64.sqrt() * s, 0.0], vec![0.0, 2.0 * s]])
                        .unwrap(),
                ),
                (
                    "eigen",
                    Covariance::from_eigendecomposition(
                        &[2.0 * scale, 4.0 * scale],
                        &[vec![1.0, 0.0], vec![0.0, 1.0]],
                    )
                    .unwrap(),
                ),
                (
                    "precision",
                    Covariance::from_precision(&[vec![0.5 / scale, 0.0], vec![0.0, 0.25 / scale]])
                        .unwrap(),
                ),
                ("psd", Covariance::from_psd(&case.mat).unwrap()),
            ]
        } else {
            vec![
                (
                    "cholesky",
                    Covariance::from_cholesky(&[
                        vec![2.0_f64.sqrt() * s, 0.0],
                        vec![0.5_f64.sqrt() * s, 1.5_f64.sqrt() * s],
                    ])
                    .unwrap(),
                ),
                (
                    "eigen",
                    Covariance::from_eigendecomposition(&[3.0 * scale, scale], &basis_2d_45())
                        .unwrap(),
                ),
                (
                    "precision",
                    Covariance::from_precision(&[
                        vec![(2.0 / 3.0) / scale, (-1.0 / 3.0) / scale],
                        vec![(-1.0 / 3.0) / scale, (2.0 / 3.0) / scale],
                    ])
                    .unwrap(),
                ),
                ("psd", Covariance::from_psd(&case.mat).unwrap()),
            ]
        };

        for (rep_name, cov) in &reps {
            let tag = format!("{}_{rep_name}", case.case_id);

            let mvt = MultivariateT::from_covariance(&[0.0, 0.0], cov, case.df).unwrap();
            let (_, mvt_ok) = check_scalar_close(
                mvt.logpdf(&case.x_vec).unwrap(),
                exp.mvt_logpdf,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("mvt_logpdf", &tag, mvt_ok);
            assert!(
                mvt_ok,
                "{tag} mvt_logpdf: got={} scipy={}",
                mvt.logpdf(&case.x_vec).unwrap(),
                exp.mvt_logpdf
            );

            let w = Wishart::from_covariance(case.df, cov).unwrap();
            let (_, w_ok) = check_scalar_close(
                w.logpdf(&case.x_spd).unwrap(),
                exp.wishart_logpdf,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("wishart_logpdf", &tag, w_ok);
            assert!(
                w_ok,
                "{tag} wishart_logpdf: got={} scipy={}",
                w.logpdf(&case.x_spd).unwrap(),
                exp.wishart_logpdf
            );

            let (_, we_ok) = check_scalar_close(
                w.entropy(),
                exp.wishart_entropy,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("wishart_entropy", &tag, we_ok);
            assert!(
                we_ok,
                "{tag} wishart_entropy: got={} scipy={}",
                w.entropy(),
                exp.wishart_entropy
            );

            let iw = InvWishart::from_covariance(case.df, cov).unwrap();
            let (_, iw_ok) = check_scalar_close(
                iw.logpdf(&case.x_spd).unwrap(),
                exp.invwishart_logpdf,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("invwishart_logpdf", &tag, iw_ok);
            assert!(
                iw_ok,
                "{tag} invwishart_logpdf: got={} scipy={}",
                iw.logpdf(&case.x_spd).unwrap(),
                exp.invwishart_logpdf
            );

            let mn = MatrixNormal::from_covariance(&zero_mean, &eye_cov, cov).unwrap();
            let (_, mn_ok) = check_scalar_close(
                mn.logpdf(&case.x_mat).unwrap(),
                exp.matrix_normal_logpdf,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("matrix_normal_logpdf", &tag, mn_ok);
            assert!(
                mn_ok,
                "{tag} matrix_normal_logpdf: got={} scipy={}",
                mn.logpdf(&case.x_mat).unwrap(),
                exp.matrix_normal_logpdf
            );

            let (_, mne_ok) = check_scalar_close(
                mn.entropy(),
                exp.matrix_normal_entropy,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("matrix_normal_entropy", &tag, mne_ok);
            assert!(
                mne_ok,
                "{tag} matrix_normal_entropy: got={} scipy={}",
                mn.entropy(),
                exp.matrix_normal_entropy
            );

            let mt = MatrixT::from_covariance(&zero_mean, &eye_cov, cov, case.df).unwrap();
            let (_, mt_ok) = check_scalar_close(
                mt.logpdf(&case.x_mat).unwrap(),
                exp.matrix_t_logpdf,
                CALLER_REL_TOL,
                SCALAR_ABS_TOL,
            );
            ledger.compared("matrix_t_logpdf", &tag, mt_ok);
            assert!(
                mt_ok,
                "{tag} matrix_t_logpdf: got={} scipy={}",
                mt.logpdf(&case.x_mat).unwrap(),
                exp.matrix_t_logpdf
            );
        }
    }

    // Matrix-valued callers refuse singular covariances across diagonal,
    // eigendecomposition, and PSD representations.
    for singular in [
        Covariance::from_diagonal(&[4.0, 0.0]).unwrap(),
        Covariance::from_eigendecomposition(&[4.0, 0.0], &basis_2d_45()).unwrap(),
        Covariance::from_psd(&[vec![1.0, 1.0], vec![1.0, 1.0]]).unwrap(),
    ] {
        assert!(Wishart::from_covariance(5.0, &singular).is_err());
        assert!(InvWishart::from_covariance(5.0, &singular).is_err());
        assert!(MatrixNormal::from_covariance(&zero_mean, &eye_cov, &singular).is_err());
        assert!(MatrixT::from_covariance(&zero_mean, &eye_cov, &singular, 5.0).is_err());
        // MultivariateT accepts singular Covariance on its affine support.
        let mvt = MultivariateT::from_covariance(&[0.0, 0.0], &singular, 5.0).unwrap();
        assert_eq!(mvt.rank(), 1);
    }

    ledger.finish(27);
}
