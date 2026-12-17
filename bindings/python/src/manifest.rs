//! Machine-readable qualified Python denominator and semantics manifest.
//!
//! Keeps the qualified Python adapter denominator strictly separate from the
//! pure-Rust 19-crate workspace API coverage census.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct QualifiedOperation {
    pub domain: &'static str,
    pub name: &'static str,
    pub rust_crate: &'static str,
    pub rust_backing: &'static str,
    pub notes: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExplicitExclusion {
    pub domain: &'static str,
    pub feature: &'static str,
    pub exception: &'static str,
    pub reason: &'static str,
}

pub const QUALIFIED_OPERATIONS: &[QualifiedOperation] = &[
    // ── linalg (12 qualified operations) ──
    QualifiedOperation {
        domain: "linalg",
        name: "solve",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::solve",
        notes: "Real float64 square systems with 1D/2D RHS, assume_a, CASP solver selection, ill-conditioned LinAlgWarning, Strict/Hardened modes.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "solve_with_certificate",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::solve",
        notes: "Exposes core CASP SolveCertificate decision metadata alongside the solution.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "solve_triangular",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::solve_triangular / solve_triangular_matrix",
        notes: "Real float64 triangular systems with 1D/2D RHS, trans, lower, unit_diagonal.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "inv",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::inv",
        notes: "Real float64 square matrix inverse with CASP conditioning checks and LinAlgWarning.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "det",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::det",
        notes: "Real float64 determinant (returns 1.0 for 0x0 empty matrix).",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "lstsq",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::lstsq",
        notes: "Real float64 minimum-norm least squares for 1D/2D RHS with gelsd/gelsy/gelss drivers.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "pinv",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::pinv",
        notes: "Real float64 Moore-Penrose pseudoinverse with optional atol/rtol and return_rank.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "lu",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::lu",
        notes: "Real float64 square pivoted LU decomposition (A = P @ L @ U, permute_l, p_indices).",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "qr",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::qr / qr_economic / qr_r",
        notes: "Real float64 QR decomposition in full, economic, and r modes.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "svd",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::svd / svdvals",
        notes: "Real float64 SVD with full_matrices=True/False and compute_uv=True/False.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "cholesky",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::cholesky",
        notes: "Real float64 Cholesky decomposition (upper or lower) raising LinAlgError on non-PD.",
    },
    QualifiedOperation {
        domain: "linalg",
        name: "eigh",
        rust_crate: "fsci-linalg",
        rust_backing: "fsci_linalg::eigh / eigh_subset / eigh_subset_by_value",
        notes: "Real symmetric eigendecomposition with lower/upper triangle selection, eigvals_only, and index/value subsets.",
    },
    // ── optimize (5 qualified operations) ──
    QualifiedOperation {
        domain: "optimize",
        name: "minimize",
        rust_crate: "fsci-opt",
        rust_backing: "fsci_opt::minimize",
        notes: "Multivariate minimization across BFGS, L-BFGS-B, CG, Powell, Nelder-Mead, Newton-CG, trust-ncg, COBYLA, SLSQP with bounds, analytic jac, CASP default method selection, and convergence metadata.",
    },
    QualifiedOperation {
        domain: "optimize",
        name: "select_method",
        rust_crate: "fsci-opt",
        rust_backing: "fsci_opt::select_minimize_method",
        notes: "Exposes core CASP optimization solver selection decision directly.",
    },
    QualifiedOperation {
        domain: "optimize",
        name: "root_scalar",
        rust_crate: "fsci-opt",
        rust_backing: "fsci_opt::root_scalar / newton_scalar / halley",
        notes: "Scalar root finding across brentq, brenth, bisect, ridder, toms748, secant, newton, halley.",
    },
    QualifiedOperation {
        domain: "optimize",
        name: "brentq",
        rust_crate: "fsci-opt",
        rust_backing: "fsci_opt::brentq",
        notes: "Direct Brent bracketed scalar root finder with full_output and disp semantics.",
    },
    QualifiedOperation {
        domain: "optimize",
        name: "linprog",
        rust_crate: "fsci-opt",
        rust_backing: "fsci_opt::linprog",
        notes: "Linear programming via highs, highs-ds, highs-ipm with sensitivity marginals and residuals.",
    },
    // ── stats (17 qualified operations/families) ──
    QualifiedOperation {
        domain: "stats",
        name: "norm",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::Normal",
        notes: "Continuous normal distribution (pdf/logpdf/cdf/logcdf/sf/logsf/ppf/isf/mean/var/std/entropy).",
    },
    QualifiedOperation {
        domain: "stats",
        name: "t",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::StudentT",
        notes: "Continuous Student's t distribution with loc/scale.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "chi2",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::ChiSquared",
        notes: "Continuous chi-squared distribution with loc/scale.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "f",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::FDistribution",
        notes: "Continuous Fisher-Snedecor F distribution with loc/scale.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "beta",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::BetaDist",
        notes: "Continuous Beta distribution with loc/scale.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "gamma",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::GammaDist",
        notes: "Continuous Gamma distribution with loc/scale.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "expon",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::Exponential",
        notes: "Continuous exponential distribution with loc/scale.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "poisson",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::Poisson",
        notes: "Discrete Poisson distribution (pmf/logpmf/cdf/logcdf/sf/logsf/ppf/isf/mean/var/std).",
    },
    QualifiedOperation {
        domain: "stats",
        name: "binom",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::Binomial",
        notes: "Discrete Binomial distribution (pmf/logpmf/cdf/logcdf/sf/logsf/ppf/isf/mean/var/std).",
    },
    QualifiedOperation {
        domain: "stats",
        name: "Covariance",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::Covariance",
        notes: "from_diagonal, from_cholesky, from_eigendecomposition, from_precision, from_psd, whiten, colorize, log_pdet, rank.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "multivariate_normal",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::MultivariateNormal",
        notes: "pdf, logpdf, cdf, entropy supporting dense covariance matrices, Covariance objects, and allow_singular.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "ttest_ind",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::ttest_ind / ttest_ind_alternative / ttest_ind_welch",
        notes: "Two-sample independent t-test (Student and Welch) with alternatives and Strict/Hardened modes.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "ttest_1samp",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::ttest_1samp / ttest_1samp_alternative / ttest_1samp_with_options",
        notes: "One-sample t-test with alternatives and Strict/Hardened modes.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "pearsonr",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::pearsonr / pearsonr_alternative / pearsonr_with_options",
        notes: "Pearson correlation with ConstantInputWarning / NearConstantInputWarning forwarded from core.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "spearmanr",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::spearmanr / spearmanr_alternative / spearmanr_with_options",
        notes: "Spearman rank correlation with ConstantInputWarning forwarded from core.",
    },
    QualifiedOperation {
        domain: "stats",
        name: "describe",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::describe / describe_with_options",
        notes: "Descriptive summary statistics (nobs, minmax, mean, variance, skewness, kurtosis).",
    },
    QualifiedOperation {
        domain: "stats",
        name: "ks_1samp",
        rust_crate: "fsci-stats",
        rust_backing: "fsci_stats::ks_1samp / ks_1samp_with_options",
        notes: "One-sample Kolmogorov-Smirnov test with Python callable or qualified distribution CDF.",
    },
];

pub const EXPLICIT_EXCLUSIONS: &[ExplicitExclusion] = &[
    ExplicitExclusion {
        domain: "global",
        feature: "complex64 / complex128 inputs",
        exception: "UnsupportedFeatureError",
        reason: "Qualified Python adapter covers real float64 workloads; complex dtypes fail closed instead of dropping imaginary parts or delegating to SciPy.",
    },
    ExplicitExclusion {
        domain: "global",
        feature: "overwrite_a=True / overwrite_b=True in-place buffer mutation",
        exception: "UnsupportedFeatureError",
        reason: "Adapter enforces non-mutating copy-on-boundary semantics to protect caller and read-only views.",
    },
    ExplicitExclusion {
        domain: "linalg",
        feature: "rectangular lu(a) (m != n), qr(pivoting=True / mode='raw'), unsupported assume_a",
        exception: "UnsupportedFeatureError",
        reason: "Outside the qualified linalg binding subset; fails closed with no SciPy fallback.",
    },
    ExplicitExclusion {
        domain: "optimize",
        feature: "unqualified minimize/root_scalar/linprog methods, legacy simplex/interior-point linprog, MILP integrality, general nonlinear constraints",
        exception: "UnsupportedFeatureError",
        reason: "Outside the qualified optimization subset; fails closed with no SciPy fallback.",
    },
    ExplicitExclusion {
        domain: "stats",
        feature: "unqualified distributions, nan_policy!='propagate' in strict mode, multi-axis reductions, rvs/fit",
        exception: "UnsupportedFeatureError",
        reason: "Outside the qualified statistics subset; fails closed with no SciPy fallback.",
    },
    ExplicitExclusion {
        domain: "runtime",
        feature: "silent SciPy delegation",
        exception: "UnsupportedFeatureError",
        reason: "SciPy is never imported or invoked by frankenscipy; unsupported operations always raise explicitly.",
    },
];

pub fn build_coverage_manifest(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let manifest = PyDict::new(py);
    manifest.set_item("package", "frankenscipy")?;
    manifest.set_item("version", env!("CARGO_PKG_VERSION"))?;
    manifest.set_item("scipy_delegation", false)?;
    manifest.set_item("rust_workspace_isolated", true)?;

    let mut linalg_count = 0usize;
    let mut optimize_count = 0usize;
    let mut stats_count = 0usize;

    let ops_list = PyList::empty(py);
    for op in QUALIFIED_OPERATIONS {
        match op.domain {
            "linalg" => linalg_count += 1,
            "optimize" => optimize_count += 1,
            "stats" => stats_count += 1,
            _ => {}
        }
        let d = PyDict::new(py);
        d.set_item("domain", op.domain)?;
        d.set_item("name", op.name)?;
        d.set_item("rust_crate", op.rust_crate)?;
        d.set_item("rust_backing", op.rust_backing)?;
        d.set_item("notes", op.notes)?;
        ops_list.append(d)?;
    }

    let denom = PyDict::new(py);
    denom.set_item("total_qualified_operations", QUALIFIED_OPERATIONS.len())?;
    let by_domain = PyDict::new(py);
    by_domain.set_item("linalg", linalg_count)?;
    by_domain.set_item("optimize", optimize_count)?;
    by_domain.set_item("stats", stats_count)?;
    denom.set_item("by_domain", by_domain)?;
    denom.set_item(
        "note",
        "Python adapter denominator is scoped to this qualified subset and is reported separately from the 19-crate pure-Rust workspace symbol census.",
    )?;
    manifest.set_item("python_qualified_denominator", denom)?;

    let rust_sep = PyDict::new(py);
    rust_sep.set_item("pure_rust_workspace_crates", 19usize)?;
    rust_sep.set_item("python_binding_in_default_workspace", false)?;
    rust_sep.set_item("tracked_separately_in", "docs/planning/symbol_census.json")?;
    manifest.set_item("rust_api_coverage_separation", rust_sep)?;

    manifest.set_item("qualified_operations", ops_list)?;

    let excl_list = PyList::empty(py);
    for ex in EXPLICIT_EXCLUSIONS {
        let d = PyDict::new(py);
        d.set_item("domain", ex.domain)?;
        d.set_item("feature", ex.feature)?;
        d.set_item("exception", ex.exception)?;
        d.set_item("reason", ex.reason)?;
        excl_list.append(d)?;
    }
    manifest.set_item("explicit_exclusions", excl_list)?;

    let policy = build_array_policy(py)?;
    manifest.set_item("array_semantics", policy)?;

    Ok(manifest.into_any().unbind())
}

pub fn build_array_policy(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let policy = PyDict::new(py);
    policy.set_item(
        "accepted_real_dtypes",
        vec![
            "float64", "float32", "float16", "int64", "int32", "int16", "int8", "uint64", "uint32",
            "uint16", "uint8", "bool",
        ],
    )?;
    policy.set_item("output_float_dtype", "float64")?;
    policy.set_item("promotion_rule", "All accepted non-float64 real numeric dtypes are promoted on a fresh copy via NumPy float64 conversion; original buffers are never mutated.")?;
    policy.set_item(
        "complex_dtype_policy",
        "fail_closed: UnsupportedFeatureError",
    )?;
    policy.set_item("non_numeric_dtype_policy", "fail_closed: TypeError")?;
    policy.set_item(
        "strides_and_layout",
        "Supports C-contiguous, Fortran-contiguous, sliced, transposed, broadcast, and negative-stride views by reading in logical C-order; returns freshly allocated C-contiguous outputs.",
    )?;
    policy.set_item(
        "mutation_safety",
        "Strict non-mutation guarantee on all input buffers including read-only arrays; overwrite_a=True and overwrite_b=True raise UnsupportedFeatureError.",
    )?;
    policy.set_item("runtime_modes", vec!["strict", "hardened"])?;
    policy.set_item(
        "warning_classes",
        vec![
            "LinAlgWarning",
            "OptimizeWarning",
            "DegenerateDataWarning",
            "ConstantInputWarning",
            "NearConstantInputWarning",
            "FrankenSciPyWarning",
        ],
    )?;
    policy.set_item(
        "exception_classes",
        vec![
            "FrankenSciPyError",
            "UnsupportedFeatureError",
            "LinAlgError",
            "ValueError",
            "TypeError",
            "RuntimeError",
        ],
    )?;
    Ok(policy.into_any().unbind())
}
