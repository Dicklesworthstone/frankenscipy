//! Qualified Python bindings for `fsci-stats`.

use std::sync::Mutex;

use fsci_runtime::{RuntimeMode, catch_warnings};
use fsci_stats::{
    BetaDist, Binomial, ChiSquared, ContinuousDistribution, Covariance as CoreCovariance,
    DiscreteDistribution, Exponential, FDistribution, GammaDist, MultivariateNormal, Normal,
    Poisson, StatsOptions, StudentT, describe as core_describe,
    describe_with_options as core_describe_with_options, ks_1samp as core_ks_1samp,
    ks_1samp_with_options as core_ks_1samp_with_options,
    pearsonr_alternative as core_pearsonr_alternative,
    pearsonr_with_options as core_pearsonr_with_options,
    spearmanr_alternative as core_spearmanr_alternative,
    spearmanr_with_options as core_spearmanr_with_options,
    ttest_1samp_alternative as core_ttest_1samp_alternative,
    ttest_1samp_with_options as core_ttest_1samp_with_options,
    ttest_ind_alternative as core_ttest_ind_alternative, ttest_ind_welch as core_ttest_ind_welch,
    ttest_ind_with_options as core_ttest_ind_with_options,
};
use numpy::PyArray2;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{
    RhsInput, extract_f64_1d, extract_f64_2d, extract_f64_nd, extract_rhs, mat2d_to_pyarray,
    nd_to_py, vec1d_to_pyarray,
};
use crate::errors::{
    emit_core_warnings, linalg_err, map_stats_error, parse_runtime_mode, runtime_mode_name,
    unsupported_err,
};

fn validate_loc_scale(loc: f64, scale: f64) -> PyResult<()> {
    if !loc.is_finite() {
        return Err(PyValueError::new_err(format!(
            "loc must be finite, got {loc}"
        )));
    }
    if !scale.is_finite() || scale <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "scale must be finite and strictly positive, got {scale}"
        )));
    }
    Ok(())
}

fn validate_positive(name: &str, val: f64) -> PyResult<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite and strictly positive, got {val}"
        )));
    }
    Ok(())
}

fn eval_unit_continuous<D: ContinuousDistribution>(
    py: Python<'_>,
    dist: &D,
    loc: f64,
    scale: f64,
    op: &str,
    x_obj: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let arr = extract_f64_nd(py, x_obj, "x")?;
    let ln_scale = scale.ln();
    let out: Vec<f64> = match op {
        "pdf" => arr
            .data
            .iter()
            .map(|&x| dist.pdf((x - loc) / scale) / scale)
            .collect(),
        "logpdf" => arr
            .data
            .iter()
            .map(|&x| dist.logpdf((x - loc) / scale) - ln_scale)
            .collect(),
        "cdf" => arr
            .data
            .iter()
            .map(|&x| dist.cdf((x - loc) / scale))
            .collect(),
        "logcdf" => arr
            .data
            .iter()
            .map(|&x| dist.logcdf((x - loc) / scale))
            .collect(),
        "sf" => arr
            .data
            .iter()
            .map(|&x| dist.sf((x - loc) / scale))
            .collect(),
        "logsf" => arr
            .data
            .iter()
            .map(|&x| dist.logsf((x - loc) / scale))
            .collect(),
        "ppf" => arr
            .data
            .iter()
            .map(|&q| loc + scale * dist.ppf(q))
            .collect(),
        "isf" => arr
            .data
            .iter()
            .map(|&q| loc + scale * dist.isf(q))
            .collect(),
        other => {
            return Err(unsupported_err(
                py,
                format!("distribution operation '{other}' is not supported"),
            ));
        }
    };
    nd_to_py(py, out, &arr.shape, arr.was_scalar)
}

fn eval_unit_continuous_moment<D: ContinuousDistribution>(
    py: Python<'_>,
    dist: &D,
    loc: f64,
    scale: f64,
    op: &str,
) -> PyResult<f64> {
    match op {
        "mean" => Ok(loc + scale * dist.mean()),
        "var" => Ok(scale * scale * dist.var()),
        "std" => Ok(scale * dist.std()),
        "entropy" => Ok(dist.entropy() + scale.ln()),
        other => Err(unsupported_err(
            py,
            format!("moment '{other}' is not supported"),
        )),
    }
}

fn eval_normal_direct(
    py: Python<'_>,
    dist: &Normal,
    op: &str,
    x_obj: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let arr = extract_f64_nd(py, x_obj, "x")?;
    let out: Vec<f64> = match op {
        "pdf" => arr.data.iter().map(|&x| dist.pdf(x)).collect(),
        "logpdf" => arr.data.iter().map(|&x| dist.logpdf(x)).collect(),
        "cdf" => arr.data.iter().map(|&x| dist.cdf(x)).collect(),
        "logcdf" => arr.data.iter().map(|&x| dist.logcdf(x)).collect(),
        "sf" => arr.data.iter().map(|&x| dist.sf(x)).collect(),
        "logsf" => arr.data.iter().map(|&x| dist.logsf(x)).collect(),
        "ppf" => arr.data.iter().map(|&q| dist.ppf(q)).collect(),
        "isf" => arr.data.iter().map(|&q| dist.isf(q)).collect(),
        other => {
            return Err(unsupported_err(
                py,
                format!("distribution operation '{other}' is not supported"),
            ));
        }
    };
    nd_to_py(py, out, &arr.shape, arr.was_scalar)
}

fn eval_discrete_op<D: DiscreteDistribution>(
    py: Python<'_>,
    dist: &D,
    loc: f64,
    op: &str,
    x_obj: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !loc.is_finite() {
        return Err(PyValueError::new_err(format!(
            "loc must be finite, got {loc}"
        )));
    }
    let arr = extract_f64_nd(py, x_obj, "k")?;
    let min_i64 = i64::MIN as f64;
    let max_i64 = i64::MAX as f64;
    let out: Vec<f64> = match op {
        "pmf" => arr
            .data
            .iter()
            .map(|&x| {
                let y = x - loc;
                if y.is_nan() {
                    f64::NAN
                } else if !y.is_finite() || y.fract() != 0.0 || y < min_i64 || y > max_i64 {
                    0.0
                } else {
                    dist.pmf(y as i64)
                }
            })
            .collect(),
        "logpmf" => arr
            .data
            .iter()
            .map(|&x| {
                let y = x - loc;
                if y.is_nan() {
                    f64::NAN
                } else if !y.is_finite() || y.fract() != 0.0 || y < min_i64 || y > max_i64 {
                    f64::NEG_INFINITY
                } else {
                    dist.logpmf(y as i64)
                }
            })
            .collect(),
        "cdf" => arr
            .data
            .iter()
            .map(|&x| {
                let y = x - loc;
                if y.is_nan() {
                    f64::NAN
                } else if y == f64::NEG_INFINITY {
                    0.0
                } else if y == f64::INFINITY {
                    1.0
                } else {
                    let fl = y.floor();
                    if fl < min_i64 {
                        0.0
                    } else if fl > max_i64 {
                        1.0
                    } else {
                        dist.cdf(fl as i64)
                    }
                }
            })
            .collect(),
        "logcdf" => arr
            .data
            .iter()
            .map(|&x| {
                let y = x - loc;
                if y.is_nan() {
                    f64::NAN
                } else if y == f64::NEG_INFINITY {
                    f64::NEG_INFINITY
                } else if y == f64::INFINITY {
                    0.0
                } else {
                    let fl = y.floor();
                    if fl < min_i64 {
                        f64::NEG_INFINITY
                    } else if fl > max_i64 {
                        0.0
                    } else {
                        dist.logcdf(fl as i64)
                    }
                }
            })
            .collect(),
        "sf" => arr
            .data
            .iter()
            .map(|&x| {
                let y = x - loc;
                if y.is_nan() {
                    f64::NAN
                } else if y == f64::NEG_INFINITY {
                    1.0
                } else if y == f64::INFINITY {
                    0.0
                } else {
                    let fl = y.floor();
                    if fl < min_i64 {
                        1.0
                    } else if fl > max_i64 {
                        0.0
                    } else {
                        dist.sf(fl as i64)
                    }
                }
            })
            .collect(),
        "logsf" => arr
            .data
            .iter()
            .map(|&x| {
                let y = x - loc;
                if y.is_nan() {
                    f64::NAN
                } else if y == f64::NEG_INFINITY {
                    0.0
                } else if y == f64::INFINITY {
                    f64::NEG_INFINITY
                } else {
                    let fl = y.floor();
                    if fl < min_i64 {
                        0.0
                    } else if fl > max_i64 {
                        f64::NEG_INFINITY
                    } else {
                        dist.logsf(fl as i64)
                    }
                }
            })
            .collect(),
        "ppf" => arr.data.iter().map(|&q| loc + dist.ppf(q)).collect(),
        "isf" => arr.data.iter().map(|&q| loc + dist.isf(q)).collect(),
        other => {
            return Err(unsupported_err(
                py,
                format!("discrete distribution operation '{other}' is not supported"),
            ));
        }
    };
    nd_to_py(py, out, &arr.shape, arr.was_scalar)
}

fn eval_discrete_moment<D: DiscreteDistribution>(
    py: Python<'_>,
    dist: &D,
    loc: f64,
    op: &str,
) -> PyResult<f64> {
    if !loc.is_finite() {
        return Err(PyValueError::new_err(format!(
            "loc must be finite, got {loc}"
        )));
    }
    match op {
        "mean" => Ok(loc + dist.mean()),
        "var" => Ok(dist.var()),
        "std" => Ok(dist.std()),
        other => Err(unsupported_err(
            py,
            format!("discrete moment '{other}' is not supported"),
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (family, op, x, shapes, loc=0.0, scale=1.0))]
pub fn continuous_eval(
    py: Python<'_>,
    family: &str,
    op: &str,
    x: &Bound<'_, PyAny>,
    shapes: Vec<f64>,
    loc: f64,
    scale: f64,
) -> PyResult<Py<PyAny>> {
    validate_loc_scale(loc, scale)?;
    match family {
        "norm" => {
            if !shapes.is_empty() {
                return Err(PyValueError::new_err("norm takes no shape parameters"));
            }
            let d = Normal::new(loc, scale);
            eval_normal_direct(py, &d, op, x)
        }
        "t" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err("t requires 1 shape parameter (df)"));
            }
            validate_positive("df", shapes[0])?;
            let d = StudentT::new(shapes[0]);
            eval_unit_continuous(py, &d, loc, scale, op, x)
        }
        "chi2" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err(
                    "chi2 requires 1 shape parameter (df)",
                ));
            }
            validate_positive("df", shapes[0])?;
            let d = ChiSquared::new(shapes[0]);
            eval_unit_continuous(py, &d, loc, scale, op, x)
        }
        "f" => {
            if shapes.len() != 2 {
                return Err(PyValueError::new_err(
                    "f requires 2 shape parameters (dfn, dfd)",
                ));
            }
            validate_positive("dfn", shapes[0])?;
            validate_positive("dfd", shapes[1])?;
            let d = FDistribution::new(shapes[0], shapes[1]);
            eval_unit_continuous(py, &d, loc, scale, op, x)
        }
        "beta" => {
            if shapes.len() != 2 {
                return Err(PyValueError::new_err(
                    "beta requires 2 shape parameters (a, b)",
                ));
            }
            validate_positive("a", shapes[0])?;
            validate_positive("b", shapes[1])?;
            let d = BetaDist::new(shapes[0], shapes[1]);
            eval_unit_continuous(py, &d, loc, scale, op, x)
        }
        "gamma" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err(
                    "gamma requires 1 shape parameter (a)",
                ));
            }
            validate_positive("a", shapes[0])?;
            let d = GammaDist::new(shapes[0], 1.0);
            eval_unit_continuous(py, &d, loc, scale, op, x)
        }
        "expon" => {
            if !shapes.is_empty() {
                return Err(PyValueError::new_err("expon takes no shape parameters"));
            }
            let d = Exponential::new(1.0);
            eval_unit_continuous(py, &d, loc, scale, op, x)
        }
        other => Err(unsupported_err(
            py,
            format!("continuous distribution '{other}' is not in the qualified stats subset"),
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (family, op, shapes, loc=0.0, scale=1.0))]
pub fn continuous_moment(
    py: Python<'_>,
    family: &str,
    op: &str,
    shapes: Vec<f64>,
    loc: f64,
    scale: f64,
) -> PyResult<f64> {
    validate_loc_scale(loc, scale)?;
    match family {
        "norm" => {
            if !shapes.is_empty() {
                return Err(PyValueError::new_err("norm takes no shape parameters"));
            }
            let d = Normal::new(loc, scale);
            match op {
                "mean" => Ok(d.mean()),
                "var" => Ok(d.var()),
                "std" => Ok(d.std()),
                "entropy" => Ok(d.entropy()),
                other => Err(unsupported_err(
                    py,
                    format!("moment '{other}' is not supported"),
                )),
            }
        }
        "t" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err("t requires 1 shape parameter (df)"));
            }
            validate_positive("df", shapes[0])?;
            let d = StudentT::new(shapes[0]);
            eval_unit_continuous_moment(py, &d, loc, scale, op)
        }
        "chi2" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err(
                    "chi2 requires 1 shape parameter (df)",
                ));
            }
            validate_positive("df", shapes[0])?;
            let d = ChiSquared::new(shapes[0]);
            eval_unit_continuous_moment(py, &d, loc, scale, op)
        }
        "f" => {
            if shapes.len() != 2 {
                return Err(PyValueError::new_err(
                    "f requires 2 shape parameters (dfn, dfd)",
                ));
            }
            validate_positive("dfn", shapes[0])?;
            validate_positive("dfd", shapes[1])?;
            let d = FDistribution::new(shapes[0], shapes[1]);
            eval_unit_continuous_moment(py, &d, loc, scale, op)
        }
        "beta" => {
            if shapes.len() != 2 {
                return Err(PyValueError::new_err(
                    "beta requires 2 shape parameters (a, b)",
                ));
            }
            validate_positive("a", shapes[0])?;
            validate_positive("b", shapes[1])?;
            let d = BetaDist::new(shapes[0], shapes[1]);
            eval_unit_continuous_moment(py, &d, loc, scale, op)
        }
        "gamma" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err(
                    "gamma requires 1 shape parameter (a)",
                ));
            }
            validate_positive("a", shapes[0])?;
            let d = GammaDist::new(shapes[0], 1.0);
            eval_unit_continuous_moment(py, &d, loc, scale, op)
        }
        "expon" => {
            if !shapes.is_empty() {
                return Err(PyValueError::new_err("expon takes no shape parameters"));
            }
            let d = Exponential::new(1.0);
            eval_unit_continuous_moment(py, &d, loc, scale, op)
        }
        other => Err(unsupported_err(
            py,
            format!("continuous distribution '{other}' is not in the qualified stats subset"),
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (family, op, k, shapes, loc=0.0))]
pub fn discrete_eval(
    py: Python<'_>,
    family: &str,
    op: &str,
    k: &Bound<'_, PyAny>,
    shapes: Vec<f64>,
    loc: f64,
) -> PyResult<Py<PyAny>> {
    match family {
        "poisson" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err(
                    "poisson requires 1 shape parameter (mu)",
                ));
            }
            validate_positive("mu", shapes[0])?;
            let d = Poisson::new(shapes[0]);
            eval_discrete_op(py, &d, loc, op, k)
        }
        "binom" => {
            if shapes.len() != 2 {
                return Err(PyValueError::new_err(
                    "binom requires 2 shape parameters (n, p)",
                ));
            }
            let n_f = shapes[0];
            let p = shapes[1];
            if !n_f.is_finite() || n_f < 0.0 || n_f.fract() != 0.0 || n_f > (u64::MAX as f64) {
                return Err(PyValueError::new_err(format!(
                    "n must be a non-negative integer, got {n_f}"
                )));
            }
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(PyValueError::new_err(format!(
                    "p must be in [0, 1], got {p}"
                )));
            }
            let d = Binomial::new(n_f as u64, p);
            eval_discrete_op(py, &d, loc, op, k)
        }
        other => Err(unsupported_err(
            py,
            format!("discrete distribution '{other}' is not in the qualified stats subset"),
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (family, op, shapes, loc=0.0))]
pub fn discrete_moment(
    py: Python<'_>,
    family: &str,
    op: &str,
    shapes: Vec<f64>,
    loc: f64,
) -> PyResult<f64> {
    match family {
        "poisson" => {
            if shapes.len() != 1 {
                return Err(PyValueError::new_err(
                    "poisson requires 1 shape parameter (mu)",
                ));
            }
            validate_positive("mu", shapes[0])?;
            let d = Poisson::new(shapes[0]);
            eval_discrete_moment(py, &d, loc, op)
        }
        "binom" => {
            if shapes.len() != 2 {
                return Err(PyValueError::new_err(
                    "binom requires 2 shape parameters (n, p)",
                ));
            }
            let n_f = shapes[0];
            let p = shapes[1];
            if !n_f.is_finite() || n_f < 0.0 || n_f.fract() != 0.0 || n_f > (u64::MAX as f64) {
                return Err(PyValueError::new_err(format!(
                    "n must be a non-negative integer, got {n_f}"
                )));
            }
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(PyValueError::new_err(format!(
                    "p must be in [0, 1], got {p}"
                )));
            }
            let d = Binomial::new(n_f as u64, p);
            eval_discrete_moment(py, &d, loc, op)
        }
        other => Err(unsupported_err(
            py,
            format!("discrete distribution '{other}' is not in the qualified stats subset"),
        )),
    }
}

/// Qualified Python wrapper around `fsci_stats::Covariance`.
#[pyclass(name = "Covariance", module = "frankenscipy.stats", from_py_object)]
#[derive(Clone)]
pub struct PyCovariance {
    pub(crate) inner: CoreCovariance,
}

#[pymethods]
impl PyCovariance {
    #[staticmethod]
    fn from_diagonal(py: Python<'_>, diagonal: &Bound<'_, PyAny>) -> PyResult<Self> {
        let diag = extract_f64_1d(py, diagonal, "diagonal")?;
        let inner = CoreCovariance::from_diagonal(&diag).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_cholesky(py: Python<'_>, cholesky: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mat = extract_f64_2d(py, cholesky, "cholesky")?;
        let inner = CoreCovariance::from_cholesky(&mat.rows).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_eigendecomposition(
        py: Python<'_>,
        eigendecomposition: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let items: Vec<Bound<'_, PyAny>> = eigendecomposition
            .try_iter()
            .map_err(|_| PyTypeError::new_err("eigendecomposition must be a (w, v) 2-tuple"))?
            .collect::<PyResult<_>>()?;
        if items.len() != 2 {
            return Err(PyValueError::new_err(
                "eigendecomposition must have length 2: (eigenvalues, eigenvectors)",
            ));
        }
        let w = extract_f64_1d(py, &items[0], "eigenvalues")?;
        let v = extract_f64_2d(py, &items[1], "eigenvectors")?;
        let inner =
            CoreCovariance::from_eigendecomposition(&w, &v.rows).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (precision, covariance=None))]
    fn from_precision(
        py: Python<'_>,
        precision: &Bound<'_, PyAny>,
        covariance: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let prec = extract_f64_2d(py, precision, "precision")?;
        let inner = match covariance {
            Some(cov_obj) if !cov_obj.is_none() => {
                let cov = extract_f64_2d(py, cov_obj, "covariance")?;
                CoreCovariance::from_precision_with_covariance(&prec.rows, Some(&cov.rows))
                    .map_err(PyValueError::new_err)?
            }
            _ => CoreCovariance::from_precision(&prec.rows).map_err(PyValueError::new_err)?,
        };
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_psd(py: Python<'_>, psd: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mat = extract_f64_2d(py, psd, "psd")?;
        let inner = CoreCovariance::from_psd(&mat.rows).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = self.inner.dim();
        mat2d_to_pyarray(py, self.inner.covariance(), d, d)
    }

    #[getter]
    fn log_pdet(&self) -> f64 {
        self.inner.log_pdet()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn whiten(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let rhs = extract_rhs(py, x, "x")?;
        match rhs {
            RhsInput::Vec1D(v) => {
                let w = self.inner.whiten(&v).map_err(PyValueError::new_err)?;
                Ok(vec1d_to_pyarray(py, w).into_any().unbind())
            }
            RhsInput::Mat2D(m) => {
                if m.ncols != self.inner.dim() {
                    return Err(PyValueError::new_err(format!(
                        "x last dimension ({}) must match covariance dimension ({})",
                        m.ncols,
                        self.inner.dim()
                    )));
                }
                if m.nrows == 0 {
                    return Ok(mat2d_to_pyarray(py, &[], 0, self.inner.dim())?
                        .into_any()
                        .unbind());
                }
                let out = self
                    .inner
                    .whiten_many(&m.rows)
                    .map_err(PyValueError::new_err)?;
                Ok(mat2d_to_pyarray(py, &out, m.nrows, self.inner.dim())?
                    .into_any()
                    .unbind())
            }
        }
    }

    fn colorize(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let rhs = extract_rhs(py, x, "x")?;
        match rhs {
            RhsInput::Vec1D(v) => {
                let c = self.inner.colorize(&v).map_err(PyValueError::new_err)?;
                Ok(vec1d_to_pyarray(py, c).into_any().unbind())
            }
            RhsInput::Mat2D(m) => {
                if m.ncols != self.inner.dim() {
                    return Err(PyValueError::new_err(format!(
                        "x last dimension ({}) must match covariance dimension ({})",
                        m.ncols,
                        self.inner.dim()
                    )));
                }
                if m.nrows == 0 {
                    return Ok(mat2d_to_pyarray(py, &[], 0, self.inner.dim())?
                        .into_any()
                        .unbind());
                }
                let out = self
                    .inner
                    .colorize_many(&m.rows)
                    .map_err(PyValueError::new_err)?;
                Ok(mat2d_to_pyarray(py, &out, m.nrows, self.inner.dim())?
                    .into_any()
                    .unbind())
            }
        }
    }
}

fn build_mvn(
    py: Python<'_>,
    mean_obj: Option<&Bound<'_, PyAny>>,
    cov_obj: Option<&Bound<'_, PyAny>>,
    allow_singular: bool,
) -> PyResult<MultivariateNormal> {
    // Check if cov_obj is a PyCovariance instance first.
    if let Some(c) = cov_obj
        && !c.is_none()
        && let Ok(py_cov) = c.extract::<PyRef<'_, PyCovariance>>()
    {
        let dim = py_cov.inner.dim();
        let mean_vec = match mean_obj {
            Some(m) if !m.is_none() => {
                let arr = extract_f64_nd(py, m, "mean")?;
                if (arr.shape.is_empty() && dim == 1) || arr.shape == [dim] {
                    arr.data
                } else {
                    return Err(PyValueError::new_err(format!(
                        "mean shape {:?} does not match covariance dimension ({dim})",
                        arr.shape
                    )));
                }
            }
            _ => vec![0.0; dim],
        };
        return MultivariateNormal::from_covariance(&mean_vec, &py_cov.inner)
            .map_err(|e| map_stats_error(py, e));
    }

    let mean_opt: Option<Vec<f64>> = match mean_obj {
        Some(m) if !m.is_none() => {
            let arr = extract_f64_nd(py, m, "mean")?;
            if arr.shape.len() > 1 {
                return Err(PyValueError::new_err("mean must be a 1-D vector or scalar"));
            }
            Some(arr.data)
        }
        _ => None,
    };

    let (mean_vec, cov_rows): (Vec<f64>, Vec<Vec<f64>>) = match cov_obj {
        None => {
            let m = mean_opt.unwrap_or_else(|| vec![0.0]);
            let d = m.len();
            let mut eye = vec![vec![0.0; d]; d];
            for (i, row) in eye.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            (m, eye)
        }
        Some(c) if c.is_none() => {
            let m = mean_opt.unwrap_or_else(|| vec![0.0]);
            let d = m.len();
            let mut eye = vec![vec![0.0; d]; d];
            for (i, row) in eye.iter_mut().enumerate() {
                row[i] = 1.0;
            }
            (m, eye)
        }
        Some(c) => {
            let arr = extract_f64_nd(py, c, "cov")?;
            match arr.shape.len() {
                0 => {
                    let s = arr.data[0];
                    let m = mean_opt.unwrap_or_else(|| vec![0.0]);
                    let d = m.len();
                    let mut diag = vec![vec![0.0; d]; d];
                    for (i, row) in diag.iter_mut().enumerate() {
                        row[i] = s;
                    }
                    (m, diag)
                }
                1 => {
                    let d = arr.data.len();
                    let m = mean_opt.unwrap_or_else(|| vec![0.0; d]);
                    let mut diag = vec![vec![0.0; d]; d];
                    for (i, &v) in arr.data.iter().enumerate() {
                        diag[i][i] = v;
                    }
                    (m, diag)
                }
                2 => {
                    let nrows = arr.shape[0];
                    let ncols = arr.shape[1];
                    if nrows != ncols {
                        return Err(PyValueError::new_err(format!(
                            "cov must be square, got shape ({nrows}, {ncols})"
                        )));
                    }
                    let mut rows = Vec::with_capacity(nrows);
                    for i in 0..nrows {
                        rows.push(arr.data[i * ncols..(i + 1) * ncols].to_vec());
                    }
                    let m = mean_opt.unwrap_or_else(|| vec![0.0; nrows]);
                    (m, rows)
                }
                ndim => {
                    return Err(PyValueError::new_err(format!(
                        "cov must be 0-D, 1-D, or 2-D, got {ndim}-D"
                    )));
                }
            }
        }
    };

    if allow_singular {
        let cov_repr = CoreCovariance::from_psd(&cov_rows).map_err(|msg| {
            if msg.to_ascii_lowercase().contains("positive semidefinite")
                || msg.to_ascii_lowercase().contains("singular")
            {
                linalg_err(py, msg)
            } else {
                PyValueError::new_err(msg)
            }
        })?;
        MultivariateNormal::from_covariance(&mean_vec, &cov_repr)
            .map_err(|e| map_stats_error(py, e))
    } else {
        MultivariateNormal::new(&mean_vec, &cov_rows).map_err(|e| {
            let msg = e.to_string();
            if msg.to_ascii_lowercase().contains("positive definite")
                || msg.to_ascii_lowercase().contains("singular")
            {
                linalg_err(py, msg)
            } else {
                map_stats_error(py, e)
            }
        })
    }
}

#[pyfunction]
#[pyo3(signature = (op, x=None, mean=None, cov=None, allow_singular=false))]
pub fn mvn_eval(
    py: Python<'_>,
    op: &str,
    x: Option<&Bound<'_, PyAny>>,
    mean: Option<&Bound<'_, PyAny>>,
    cov: Option<&Bound<'_, PyAny>>,
    allow_singular: bool,
) -> PyResult<Py<PyAny>> {
    let mvn = build_mvn(py, mean, cov, allow_singular)?;
    if op == "entropy" {
        return Ok(mvn.entropy().into_pyobject(py)?.into_any().unbind());
    }
    let x_obj = x.ok_or_else(|| PyValueError::new_err(format!("x is required for {op}")))?;
    let arr = extract_f64_nd(py, x_obj, "x")?;
    let dim = mvn.dim();

    // Determine single point vs batch points along last axis.
    let (points, out_shape, single): (Vec<Vec<f64>>, Vec<usize>, bool) = if arr.shape.is_empty() {
        if dim != 1 {
            return Err(PyValueError::new_err(format!(
                "scalar x only valid for 1-D multivariate_normal, got dim={dim}"
            )));
        }
        (vec![arr.data], Vec::new(), true)
    } else if arr.shape.len() == 1 && arr.shape[0] == dim {
        (vec![arr.data], Vec::new(), true)
    } else if arr.shape.len() == 1 && dim == 1 {
        let n = arr.shape[0];
        let pts = arr.data.into_iter().map(|v| vec![v]).collect();
        (pts, vec![n], false)
    } else {
        let last = *arr.shape.last().expect("non-empty shape");
        if last != dim {
            return Err(PyValueError::new_err(format!(
                "x last dimension ({last}) must match distribution dimension ({dim})"
            )));
        }
        let batch_shape = arr.shape[..arr.shape.len() - 1].to_vec();
        let batch_len: usize = batch_shape.iter().product();
        let mut pts = Vec::with_capacity(batch_len);
        for i in 0..batch_len {
            pts.push(arr.data[i * dim..(i + 1) * dim].to_vec());
        }
        (pts, batch_shape, false)
    };

    let values: Vec<f64> = match op {
        "logpdf" => mvn
            .logpdf_many(&points)
            .map_err(|e| map_stats_error(py, e))?,
        "pdf" => mvn
            .logpdf_many(&points)
            .map_err(|e| map_stats_error(py, e))?
            .into_iter()
            .map(f64::exp)
            .collect(),
        "cdf" => {
            let mut out = Vec::with_capacity(points.len());
            for pt in &points {
                out.push(mvn.cdf(pt).map_err(|e| map_stats_error(py, e))?);
            }
            out
        }
        other => {
            return Err(unsupported_err(
                py,
                format!("multivariate_normal.{other} is not in the qualified stats subset"),
            ));
        }
    };

    if single {
        Ok(values[0].into_pyobject(py)?.into_any().unbind())
    } else {
        nd_to_py(py, values, &out_shape, false)
    }
}

fn validate_alternative(alt: &str) -> PyResult<()> {
    match alt {
        "two-sided" | "less" | "greater" => Ok(()),
        other => Err(PyValueError::new_err(format!(
            "invalid alternative='{other}'; expected 'two-sided', 'less', or 'greater'"
        ))),
    }
}

fn adjust_t_pvalue(stat: f64, df: f64, alternative: &str) -> f64 {
    if stat.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    let tdist = StudentT::new(df);
    match alternative {
        "two-sided" => 2.0 * tdist.sf(stat.abs()),
        "less" => tdist.cdf(stat),
        "greater" => tdist.sf(stat),
        _ => f64::NAN,
    }
}

#[pyfunction]
#[pyo3(signature = (a, b, equal_var=true, alternative="two-sided", mode="strict"))]
pub fn ttest_ind(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    equal_var: bool,
    alternative: &str,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_alternative(alternative)?;
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_vec = extract_f64_1d(py, a, "a")?;
    let b_vec = extract_f64_1d(py, b, "b")?;

    let (res, core_warnings) = catch_warnings(|| -> Result<_, fsci_stats::StatsError> {
        if runtime_mode == RuntimeMode::Hardened {
            // Reuse core Hardened validation & resource guards before dispatching alternative/Welch.
            let opts = StatsOptions::new(RuntimeMode::Hardened);
            let _ = core_ttest_ind_with_options(&a_vec, &b_vec, opts, None)?;
        }
        let mut r = if equal_var {
            core_ttest_ind_alternative(&a_vec, &b_vec, alternative)
        } else {
            let mut w = core_ttest_ind_welch(&a_vec, &b_vec);
            if alternative != "two-sided" {
                w.pvalue = adjust_t_pvalue(w.statistic, w.df, alternative);
            }
            w
        };
        if equal_var && alternative == "two-sided" && runtime_mode == RuntimeMode::Strict {
            // Preserve exact core result.
            r = core_ttest_ind_alternative(&a_vec, &b_vec, alternative);
        }
        Ok(r)
    });
    emit_core_warnings(py, core_warnings)?;
    let out = res.map_err(|e| map_stats_error(py, e))?;
    let d = PyDict::new(py);
    d.set_item("statistic", out.statistic)?;
    d.set_item("pvalue", out.pvalue)?;
    d.set_item("df", out.df)?;
    d.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (a, popmean, alternative="two-sided", mode="strict"))]
pub fn ttest_1samp(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    popmean: f64,
    alternative: &str,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_alternative(alternative)?;
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_vec = extract_f64_1d(py, a, "a")?;

    let (res, core_warnings) = catch_warnings(|| -> Result<_, fsci_stats::StatsError> {
        if runtime_mode == RuntimeMode::Hardened {
            let opts = StatsOptions::new(RuntimeMode::Hardened);
            let _ = core_ttest_1samp_with_options(&a_vec, popmean, opts, None)?;
        }
        Ok(core_ttest_1samp_alternative(&a_vec, popmean, alternative))
    });
    emit_core_warnings(py, core_warnings)?;
    let out = res.map_err(|e| map_stats_error(py, e))?;
    let d = PyDict::new(py);
    d.set_item("statistic", out.statistic)?;
    d.set_item("pvalue", out.pvalue)?;
    d.set_item("df", out.df)?;
    d.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (x, y, alternative="two-sided", mode="strict"))]
pub fn pearsonr(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_alternative(alternative)?;
    let runtime_mode = parse_runtime_mode(mode)?;
    let x_vec = extract_f64_1d(py, x, "x")?;
    let y_vec = extract_f64_1d(py, y, "y")?;
    if x_vec.len() != y_vec.len() {
        return Err(PyValueError::new_err(format!(
            "x and y must have the same length (got {} and {})",
            x_vec.len(),
            y_vec.len()
        )));
    }
    if x_vec.len() < 2 {
        return Err(PyValueError::new_err(
            "x and y must have length at least 2.",
        ));
    }

    let (res, core_warnings) = catch_warnings(|| -> Result<_, fsci_stats::StatsError> {
        if runtime_mode == RuntimeMode::Hardened {
            let opts = StatsOptions::new(RuntimeMode::Hardened);
            let _ = core_pearsonr_with_options(&x_vec, &y_vec, opts, None)?;
        }
        Ok(core_pearsonr_alternative(&x_vec, &y_vec, alternative))
    });
    emit_core_warnings(py, core_warnings)?;
    let out = res.map_err(|e| map_stats_error(py, e))?;
    let d = PyDict::new(py);
    d.set_item("statistic", out.statistic)?;
    d.set_item("pvalue", out.pvalue)?;
    d.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (a, b, alternative="two-sided", mode="strict"))]
pub fn spearmanr(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    alternative: &str,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_alternative(alternative)?;
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_vec = extract_f64_1d(py, a, "a")?;
    let b_vec = extract_f64_1d(py, b, "b")?;
    if a_vec.len() != b_vec.len() {
        return Err(PyValueError::new_err(format!(
            "a and b must have the same length (got {} and {})",
            a_vec.len(),
            b_vec.len()
        )));
    }

    let (res, core_warnings) = catch_warnings(|| -> Result<_, fsci_stats::StatsError> {
        if runtime_mode == RuntimeMode::Hardened {
            let opts = StatsOptions::new(RuntimeMode::Hardened);
            let _ = core_spearmanr_with_options(&a_vec, &b_vec, opts, None)?;
        }
        Ok(core_spearmanr_alternative(&a_vec, &b_vec, alternative))
    });
    emit_core_warnings(py, core_warnings)?;
    let out = res.map_err(|e| map_stats_error(py, e))?;
    let d = PyDict::new(py);
    d.set_item("statistic", out.statistic)?;
    d.set_item("pvalue", out.pvalue)?;
    d.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (a, mode="strict"))]
pub fn describe(py: Python<'_>, a: &Bound<'_, PyAny>, mode: &str) -> PyResult<Py<PyAny>> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_vec = extract_f64_1d(py, a, "a")?;
    if a_vec.is_empty() {
        return Err(PyValueError::new_err("The input must not be empty."));
    }
    let (res, core_warnings) = catch_warnings(|| -> Result<_, fsci_stats::StatsError> {
        if runtime_mode == RuntimeMode::Hardened {
            let opts = StatsOptions::new(RuntimeMode::Hardened);
            core_describe_with_options(&a_vec, opts, None)
        } else {
            Ok(core_describe(&a_vec))
        }
    });
    emit_core_warnings(py, core_warnings)?;
    let out = res.map_err(|e| map_stats_error(py, e))?;
    let d = PyDict::new(py);
    d.set_item("nobs", out.nobs)?;
    d.set_item("minmax", out.minmax)?;
    d.set_item("mean", out.mean)?;
    d.set_item("variance", out.variance)?;
    d.set_item("skewness", out.skewness)?;
    d.set_item("kurtosis", out.kurtosis)?;
    d.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(d.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (x, cdf, mode="strict"))]
pub fn ks_1samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    cdf: &Bound<'_, PyAny>,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if !cdf.is_callable() {
        return Err(PyTypeError::new_err("cdf must be callable"));
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let x_vec = extract_f64_1d(py, x, "x")?;
    if x_vec.is_empty() {
        return Err(PyValueError::new_err(
            "Data passed to ks_1samp must not be empty",
        ));
    }

    let cdf_py = cdf.clone().unbind();
    let cb_err: Mutex<Option<PyErr>> = Mutex::new(None);
    let eval_cdf = |val: f64| -> f64 {
        if cb_err.lock().is_ok_and(|g| g.is_some()) {
            return f64::NAN;
        }
        Python::attach(|py| match cdf_py.bind(py).call1((val,)) {
            Ok(res) => match res.extract::<f64>() {
                Ok(v) => v,
                Err(e) => {
                    if let Ok(mut g) = cb_err.lock()
                        && g.is_none()
                    {
                        *g = Some(e);
                    }
                    f64::NAN
                }
            },
            Err(e) => {
                if let Ok(mut g) = cb_err.lock()
                    && g.is_none()
                {
                    *g = Some(e);
                }
                f64::NAN
            }
        })
    };

    // Release the GIL while core_ks_1samp runs so any parallel worker threads can acquire it
    // safely via Python::attach without risking GIL deadlock.
    let (res, core_warnings) = py.detach(|| {
        catch_warnings(|| -> Result<_, fsci_stats::StatsError> {
            if runtime_mode == RuntimeMode::Hardened {
                let opts = StatsOptions::new(RuntimeMode::Hardened);
                core_ks_1samp_with_options(&x_vec, eval_cdf, opts, None)
            } else {
                Ok(core_ks_1samp(&x_vec, eval_cdf))
            }
        })
    });
    if let Some(py_err) = cb_err.lock().ok().and_then(|mut g| g.take()) {
        return Err(py_err);
    }
    emit_core_warnings(py, core_warnings)?;
    let out = res.map_err(|e| map_stats_error(py, e))?;
    let d = PyDict::new(py);
    d.set_item("statistic", out.statistic)?;
    d.set_item("pvalue", out.pvalue)?;
    d.set_item("mode", runtime_mode_name(runtime_mode))?;
    Ok(d.into_any().unbind())
}

pub fn register_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "stats")?;
    m.add_class::<PyCovariance>()?;
    m.add_function(wrap_pyfunction!(continuous_eval, &m)?)?;
    m.add_function(wrap_pyfunction!(continuous_moment, &m)?)?;
    m.add_function(wrap_pyfunction!(discrete_eval, &m)?)?;
    m.add_function(wrap_pyfunction!(discrete_moment, &m)?)?;
    m.add_function(wrap_pyfunction!(mvn_eval, &m)?)?;
    m.add_function(wrap_pyfunction!(ttest_ind, &m)?)?;
    m.add_function(wrap_pyfunction!(ttest_1samp, &m)?)?;
    m.add_function(wrap_pyfunction!(pearsonr, &m)?)?;
    m.add_function(wrap_pyfunction!(spearmanr, &m)?)?;
    m.add_function(wrap_pyfunction!(describe, &m)?)?;
    m.add_function(wrap_pyfunction!(ks_1samp, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
