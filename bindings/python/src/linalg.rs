//! Qualified Python bindings for `fsci-linalg`.

use fsci_linalg::{
    DecompOptions, InvOptions, LinalgWarning, LstsqDriver, LstsqOptions, MatrixAssumption,
    PinvOptions, SolveCertificate, SolveOptions, TriangularSolveOptions, TriangularTranspose,
    cholesky as core_cholesky, det as core_det, eigh as core_eigh, eigh_subset as core_eigh_subset,
    eigh_subset_by_value as core_eigh_subset_by_value, inv as core_inv, lstsq as core_lstsq,
    lu as core_lu, pinv as core_pinv, qr as core_qr, qr_economic as core_qr_economic,
    qr_r as core_qr_r, solve as core_solve, solve_triangular as core_solve_triangular,
    solve_triangular_matrix as core_solve_triangular_matrix, svd as core_svd,
    svdvals as core_svdvals,
};
use fsci_runtime::{RecoveryPolicy, RuntimeMode, catch_warnings};
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::convert::{RhsInput, extract_f64_2d, extract_rhs, mat2d_to_pyarray, vec1d_to_pyarray};
use crate::errors::{
    emit_core_warnings, emit_warning, map_linalg_error, parse_runtime_mode, runtime_mode_name,
    unsupported_err,
};

fn parse_assume_a(py: Python<'_>, assume_a: Option<&str>) -> PyResult<Option<MatrixAssumption>> {
    match assume_a.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(None),
        Some("gen") | Some("general") => Ok(Some(MatrixAssumption::General)),
        Some("sym") | Some("symmetric") => Ok(Some(MatrixAssumption::Symmetric)),
        Some("her") | Some("hermitian") => Ok(Some(MatrixAssumption::Hermitian)),
        Some("pos") | Some("positive definite") => Ok(Some(MatrixAssumption::PositiveDefinite)),
        Some("diagonal") => Ok(Some(MatrixAssumption::Diagonal)),
        Some("upper triangular") => Ok(Some(MatrixAssumption::UpperTriangular)),
        Some("lower triangular") => Ok(Some(MatrixAssumption::LowerTriangular)),
        Some(other) => Err(unsupported_err(
            py,
            format!("assume_a='{other}' is not supported in the qualified linalg subset"),
        )),
    }
}

fn parse_trans(trans: &Bound<'_, PyAny>) -> PyResult<TriangularTranspose> {
    if let Ok(code) = trans.extract::<i64>() {
        return match code {
            0 => Ok(TriangularTranspose::NoTranspose),
            1 => Ok(TriangularTranspose::Transpose),
            2 => Ok(TriangularTranspose::ConjugateTranspose),
            _ => Err(PyValueError::new_err(format!(
                "invalid trans={code}; expected 0, 1, 2, 'N', 'T', or 'C'"
            ))),
        };
    }
    if let Ok(s) = trans.extract::<String>() {
        return match s.to_ascii_uppercase().as_str() {
            "N" => Ok(TriangularTranspose::NoTranspose),
            "T" => Ok(TriangularTranspose::Transpose),
            "C" => Ok(TriangularTranspose::ConjugateTranspose),
            _ => Err(PyValueError::new_err(format!(
                "invalid trans='{s}'; expected 0, 1, 2, 'N', 'T', or 'C'"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "trans must be an integer (0, 1, 2) or string ('N', 'T', 'C')",
    ))
}

fn parse_lstsq_driver(py: Python<'_>, driver: &str) -> PyResult<LstsqDriver> {
    match driver.to_ascii_lowercase().as_str() {
        "gelsd" => Ok(LstsqDriver::Gelsd),
        "gelsy" => Ok(LstsqDriver::Gelsy),
        "gelss" => Ok(LstsqDriver::Gelss),
        other => Err(unsupported_err(
            py,
            format!(
                "lapack_driver='{other}' is not supported; expected 'gelsd', 'gelsy', or 'gelss'"
            ),
        )),
    }
}

fn emit_linalg_warning(py: Python<'_>, warning: Option<LinalgWarning>) -> PyResult<()> {
    if let Some(LinalgWarning::IllConditioned {
        reciprocal_condition,
    }) = warning
    {
        let msg = format!(
            "Ill-conditioned matrix (rcond={reciprocal_condition:.6e}): result may not be accurate."
        );
        emit_warning(py, "LinAlgWarning", &msg, 3)?;
    }
    Ok(())
}

fn identity_rows(n: usize) -> Vec<Vec<f64>> {
    let mut rows = vec![vec![0.0; n]; n];
    for (i, row) in rows.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    rows
}

fn certificate_to_pydict<'py>(
    py: Python<'py>,
    cert: Option<&SolveCertificate>,
    backward_error: Option<f64>,
    warning: Option<LinalgWarning>,
    mode: RuntimeMode,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mode", runtime_mode_name(mode))?;
    d.set_item("backward_error", backward_error)?;
    match warning {
        Some(LinalgWarning::IllConditioned {
            reciprocal_condition,
        }) => {
            d.set_item("warning", "ill_conditioned")?;
            d.set_item("warning_rcond", reciprocal_condition)?;
        }
        None => {
            d.set_item("warning", py.None())?;
            d.set_item("warning_rcond", py.None())?;
        }
    }
    if let Some(c) = cert {
        d.set_item("action", format!("{:?}", c.action))?;
        d.set_item("matrix_shape", c.matrix_shape)?;
        d.set_item("rcond_estimate", c.rcond_estimate)?;
        d.set_item(
            "structural_evidence",
            format!("{:?}", c.structural_evidence),
        )?;
        d.set_item("posterior", c.posterior.clone())?;
        d.set_item("expected_losses", c.expected_losses.clone())?;
        d.set_item("chosen_expected_loss", c.chosen_expected_loss)?;
        d.set_item("fallback_active", c.fallback_active)?;
        d.set_item("portfolio_action", format!("{:?}", c.decision.action))?;
        d.set_item("scipy_route_first", c.decision.scipy_route_first)?;
        d.set_item("state_digest", c.decision.state_digest.clone())?;
    } else {
        d.set_item("action", py.None())?;
        d.set_item("rcond_estimate", py.None())?;
        d.set_item("fallback_active", false)?;
    }
    Ok(d)
}

/// Complete an `m x k` matrix with orthonormal columns (`k < m`) to an `m x m` orthogonal matrix
/// via two-pass Modified Gram-Schmidt against canonical basis vectors.
fn complete_orthonormal_columns(u_thin: &[Vec<f64>], m: usize, k: usize) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = (0..k)
        .map(|j| u_thin.iter().take(m).map(|row| row[j]).collect())
        .collect();
    cols.reserve(m.saturating_sub(k));
    for cand_idx in 0..m {
        if cols.len() == m {
            break;
        }
        let mut v = vec![0.0_f64; m];
        v[cand_idx] = 1.0;
        // Two passes of Modified Gram-Schmidt for full double-precision orthogonality.
        for _ in 0..2 {
            for q in &cols {
                let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for vi in &mut v {
                *vi /= norm;
            }
            cols.push(v);
        }
    }
    let mut full = vec![vec![0.0; m]; m];
    for (j, col) in cols.iter().enumerate() {
        for (i, &val) in col.iter().enumerate() {
            full[i][j] = val;
        }
    }
    full
}

/// Complete a `k x n` matrix with orthonormal rows (`k < n`) to an `n x n` orthogonal matrix.
fn complete_orthonormal_rows(vt_thin: &[Vec<f64>], k: usize, n: usize) -> Vec<Vec<f64>> {
    let mut rows: Vec<Vec<f64>> = vt_thin.iter().take(k).cloned().collect();
    for cand_idx in 0..n {
        if rows.len() == n {
            break;
        }
        let mut v = vec![0.0_f64; n];
        v[cand_idx] = 1.0;
        for _ in 0..2 {
            for q in &rows {
                let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= dot * qi;
                }
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for vi in &mut v {
                *vi /= norm;
            }
            rows.push(v);
        }
    }
    rows
}

#[allow(clippy::too_many_arguments)]
fn solve_impl<'py>(
    py: Python<'py>,
    a_obj: &Bound<'py, PyAny>,
    b_obj: &Bound<'py, PyAny>,
    assume_a: Option<&str>,
    lower: bool,
    transposed: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<(Py<PyAny>, Bound<'py, PyDict>)> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let assumption = parse_assume_a(py, assume_a)?;
    let a = extract_f64_2d(py, a_obj, "a")?;
    let rhs = extract_rhs(py, b_obj, "b")?;

    if a.nrows != a.ncols {
        return Err(PyValueError::new_err(format!(
            "expected square matrix a, got shape ({}, {})",
            a.nrows, a.ncols
        )));
    }
    let n = a.nrows;

    let options = SolveOptions {
        mode: runtime_mode,
        check_finite,
        assume_a: assumption,
        lower,
        transposed,
        recovery: RecoveryPolicy::Reject,
    };

    match rhs {
        RhsInput::Vec1D(b) => {
            if b.len() != n {
                return Err(PyValueError::new_err(format!(
                    "incompatible shapes: a has shape ({n}, {n}), b has length {}",
                    b.len()
                )));
            }
            if n == 0 {
                let out = vec1d_to_pyarray(py, Vec::new()).into_any().unbind();
                let cert = certificate_to_pydict(py, None, None, None, runtime_mode)?;
                return Ok((out, cert));
            }
            let (res, core_warnings) = catch_warnings(|| core_solve(&a.rows, &b, options));
            emit_core_warnings(py, core_warnings)?;
            let solved = res.map_err(|e| map_linalg_error(py, e))?;
            emit_linalg_warning(py, solved.warning)?;
            let cert = certificate_to_pydict(
                py,
                solved.certificate.as_ref(),
                solved.backward_error,
                solved.warning,
                runtime_mode,
            )?;
            let out = vec1d_to_pyarray(py, solved.x).into_any().unbind();
            Ok((out, cert))
        }
        RhsInput::Mat2D(b) => {
            if b.nrows != n {
                return Err(PyValueError::new_err(format!(
                    "incompatible shapes: a has shape ({n}, {n}), b has shape ({}, {})",
                    b.nrows, b.ncols
                )));
            }
            if n == 0 || b.ncols == 0 {
                if n > 0 && (check_finite || runtime_mode == RuntimeMode::Hardened) {
                    // Validate A finiteness/hardened limits even when B has zero columns.
                    core_det(&a.rows, runtime_mode, check_finite)
                        .map_err(|e| map_linalg_error(py, e))?;
                }
                let out = mat2d_to_pyarray(py, &vec![Vec::new(); n], n, b.ncols)?
                    .into_any()
                    .unbind();
                let cert = certificate_to_pydict(py, None, None, None, runtime_mode)?;
                return Ok((out, cert));
            }
            let k = b.ncols;
            let mut x_rows = vec![vec![0.0; k]; n];
            let mut first_warning = None;
            let mut first_cert = None;
            let mut max_backward_err: Option<f64> = None;

            for col_idx in 0..k {
                let col_b: Vec<f64> = (0..n).map(|r| b.rows[r][col_idx]).collect();
                let (res, core_warnings) = catch_warnings(|| core_solve(&a.rows, &col_b, options));
                emit_core_warnings(py, core_warnings)?;
                let solved = res.map_err(|e| map_linalg_error(py, e))?;
                if first_warning.is_none() {
                    first_warning = solved.warning;
                }
                if first_cert.is_none() {
                    first_cert = solved.certificate;
                }
                if let Some(be) = solved.backward_error {
                    max_backward_err = Some(max_backward_err.map_or(be, |prev| prev.max(be)));
                }
                for (r, val) in solved.x.into_iter().enumerate() {
                    x_rows[r][col_idx] = val;
                }
            }
            emit_linalg_warning(py, first_warning)?;
            let cert = certificate_to_pydict(
                py,
                first_cert.as_ref(),
                max_backward_err,
                first_warning,
                runtime_mode,
            )?;
            let out = mat2d_to_pyarray(py, &x_rows, n, k)?.into_any().unbind();
            Ok((out, cert))
        }
    }
}

#[pyfunction]
#[pyo3(signature = (a, b, assume_a=None, lower=false, transposed=false, check_finite=true, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn solve(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    assume_a: Option<&str>,
    lower: bool,
    transposed: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    let (out, _cert) = solve_impl(py, a, b, assume_a, lower, transposed, check_finite, mode)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (a, b, assume_a=None, lower=false, transposed=false, check_finite=true, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn solve_with_certificate(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    assume_a: Option<&str>,
    lower: bool,
    transposed: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (out, cert) = solve_impl(py, a, b, assume_a, lower, transposed, check_finite, mode)?;
    Ok((out, cert.into_any().unbind()))
}

#[pyfunction]
#[pyo3(signature = (a, b, trans=None, lower=false, unit_diagonal=false, check_finite=true, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn solve_triangular(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    trans: Option<&Bound<'_, PyAny>>,
    lower: bool,
    unit_diagonal: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let trans_enum = match trans {
        Some(obj) => parse_trans(obj)?,
        None => TriangularTranspose::NoTranspose,
    };
    let a_mat = extract_f64_2d(py, a, "a")?;
    let rhs = extract_rhs(py, b, "b")?;
    if a_mat.nrows != a_mat.ncols {
        return Err(PyValueError::new_err(format!(
            "expected square matrix a, got shape ({}, {})",
            a_mat.nrows, a_mat.ncols
        )));
    }
    let options = TriangularSolveOptions {
        mode: runtime_mode,
        check_finite,
        trans: trans_enum,
        lower,
        unit_diagonal,
    };
    match rhs {
        RhsInput::Vec1D(b_vec) => {
            if a_mat.nrows == 0 {
                if !b_vec.is_empty() {
                    return Err(PyValueError::new_err(format!(
                        "incompatible shapes: a=(0, 0), b=({},)",
                        b_vec.len()
                    )));
                }
                return Ok(vec1d_to_pyarray(py, Vec::new()).into_any().unbind());
            }
            let solved = core_solve_triangular(&a_mat.rows, &b_vec, options)
                .map_err(|e| map_linalg_error(py, e))?;
            Ok(vec1d_to_pyarray(py, solved.x).into_any().unbind())
        }
        RhsInput::Mat2D(b_mat) => {
            if b_mat.nrows != a_mat.nrows {
                return Err(PyValueError::new_err(format!(
                    "incompatible shapes: a=({}, {}), b=({}, {})",
                    a_mat.nrows, a_mat.ncols, b_mat.nrows, b_mat.ncols
                )));
            }
            if a_mat.nrows == 0 || b_mat.ncols == 0 {
                return Ok(mat2d_to_pyarray(
                    py,
                    &vec![Vec::new(); a_mat.nrows],
                    a_mat.nrows,
                    b_mat.ncols,
                )?
                .into_any()
                .unbind());
            }
            let solved = core_solve_triangular_matrix(&a_mat.rows, &b_mat.rows, options)
                .map_err(|e| map_linalg_error(py, e))?;
            Ok(mat2d_to_pyarray(py, &solved.x, a_mat.nrows, b_mat.ncols)?
                .into_any()
                .unbind())
        }
    }
}

#[pyfunction]
#[pyo3(signature = (a, check_finite=true, assume_a=None, lower=false, mode="strict"))]
pub fn inv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    check_finite: bool,
    assume_a: Option<&str>,
    lower: bool,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let assumption = parse_assume_a(py, assume_a)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    if a_mat.nrows != a_mat.ncols {
        return Err(PyValueError::new_err(format!(
            "expected square matrix a, got shape ({}, {})",
            a_mat.nrows, a_mat.ncols
        )));
    }
    if a_mat.nrows == 0 {
        return mat2d_to_pyarray(py, &[], 0, 0);
    }
    let options = InvOptions {
        mode: runtime_mode,
        check_finite,
        assume_a: assumption,
        lower,
    };
    let (res, core_warnings) = catch_warnings(|| core_inv(&a_mat.rows, options));
    emit_core_warnings(py, core_warnings)?;
    let inverted = res.map_err(|e| map_linalg_error(py, e))?;
    emit_linalg_warning(py, inverted.warning)?;
    mat2d_to_pyarray(py, &inverted.inverse, a_mat.nrows, a_mat.ncols)
}

#[pyfunction]
#[pyo3(signature = (a, check_finite=true, mode="strict"))]
pub fn det(py: Python<'_>, a: &Bound<'_, PyAny>, check_finite: bool, mode: &str) -> PyResult<f64> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    if a_mat.nrows != a_mat.ncols {
        return Err(PyValueError::new_err(format!(
            "expected square matrix a, got shape ({}, {})",
            a_mat.nrows, a_mat.ncols
        )));
    }
    if a_mat.nrows == 0 {
        return Ok(1.0);
    }
    core_det(&a_mat.rows, runtime_mode, check_finite).map_err(|e| map_linalg_error(py, e))
}

type LstsqPyReturn = (Py<PyAny>, Py<PyAny>, usize, Py<PyAny>);

#[pyfunction]
#[pyo3(signature = (a, b, cond=None, check_finite=true, lapack_driver="gelsd", mode="strict"))]
pub fn lstsq(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    cond: Option<f64>,
    check_finite: bool,
    lapack_driver: &str,
    mode: &str,
) -> PyResult<LstsqPyReturn> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let driver = parse_lstsq_driver(py, lapack_driver)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    let rhs = extract_rhs(py, b, "b")?;
    let m = a_mat.nrows;
    let n = a_mat.ncols;

    let options = LstsqOptions {
        mode: runtime_mode,
        check_finite,
        cond,
        driver,
        recovery: RecoveryPolicy::Reject,
    };

    match rhs {
        RhsInput::Vec1D(b_vec) => {
            if b_vec.len() != m {
                return Err(PyValueError::new_err(format!(
                    "incompatible shapes: a=({m}, {n}), b=({},)",
                    b_vec.len()
                )));
            }
            if m == 0 || n == 0 {
                if (check_finite || runtime_mode == RuntimeMode::Hardened)
                    && b_vec.iter().any(|v| !v.is_finite())
                {
                    return Err(PyValueError::new_err("array must not contain infs or NaNs"));
                }
                let x = vec1d_to_pyarray(py, vec![0.0; n]).into_any().unbind();
                let residuals = vec1d_to_pyarray(py, Vec::new()).into_any().unbind();
                let s = vec1d_to_pyarray(py, Vec::new()).into_any().unbind();
                return Ok((x, residuals, 0, s));
            }
            let res =
                core_lstsq(&a_mat.rows, &b_vec, options).map_err(|e| map_linalg_error(py, e))?;
            let x = vec1d_to_pyarray(py, res.x).into_any().unbind();
            let residuals = if res.residuals.len() == 1 {
                res.residuals[0].into_pyobject(py)?.into_any().unbind()
            } else {
                vec1d_to_pyarray(py, res.residuals).into_any().unbind()
            };
            let s = vec1d_to_pyarray(py, res.singular_values)
                .into_any()
                .unbind();
            Ok((x, residuals, res.rank, s))
        }
        RhsInput::Mat2D(b_mat) => {
            if b_mat.nrows != m {
                return Err(PyValueError::new_err(format!(
                    "incompatible shapes: a=({m}, {n}), b=({}, {})",
                    b_mat.nrows, b_mat.ncols
                )));
            }
            let k = b_mat.ncols;
            if m == 0 || n == 0 || k == 0 {
                let x = mat2d_to_pyarray(py, &vec![vec![0.0; k]; n], n, k)?
                    .into_any()
                    .unbind();
                let residuals = vec1d_to_pyarray(py, Vec::new()).into_any().unbind();
                let s = vec1d_to_pyarray(py, Vec::new()).into_any().unbind();
                return Ok((x, residuals, 0, s));
            }
            let mut x_rows = vec![vec![0.0; k]; n];
            let mut res_vec = Vec::with_capacity(k);
            let mut rank = 0usize;
            let mut singular_values = Vec::new();
            let mut has_residuals = true;

            for col_idx in 0..k {
                let col_b: Vec<f64> = (0..m).map(|r| b_mat.rows[r][col_idx]).collect();
                let res = core_lstsq(&a_mat.rows, &col_b, options)
                    .map_err(|e| map_linalg_error(py, e))?;
                if col_idx == 0 {
                    rank = res.rank;
                    singular_values = res.singular_values;
                }
                if res.residuals.len() == 1 {
                    res_vec.push(res.residuals[0]);
                } else {
                    has_residuals = false;
                }
                for (r, val) in res.x.into_iter().enumerate() {
                    x_rows[r][col_idx] = val;
                }
            }
            let x = mat2d_to_pyarray(py, &x_rows, n, k)?.into_any().unbind();
            let residuals = if has_residuals && res_vec.len() == k {
                vec1d_to_pyarray(py, res_vec).into_any().unbind()
            } else {
                vec1d_to_pyarray(py, Vec::new()).into_any().unbind()
            };
            let s = vec1d_to_pyarray(py, singular_values).into_any().unbind();
            Ok((x, residuals, rank, s))
        }
    }
}

#[pyfunction]
#[pyo3(signature = (a, atol=None, rtol=None, return_rank=false, check_finite=true, mode="strict"))]
pub fn pinv(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    atol: Option<f64>,
    rtol: Option<f64>,
    return_rank: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    let m = a_mat.nrows;
    let n = a_mat.ncols;
    if m == 0 || n == 0 {
        let out = mat2d_to_pyarray(py, &vec![vec![0.0; m]; n], n, m)?;
        if return_rank {
            return Ok(
                PyTuple::new(py, [out.into_any(), 0usize.into_pyobject(py)?.into_any()])?
                    .into_any()
                    .unbind(),
            );
        }
        return Ok(out.into_any().unbind());
    }
    let options = PinvOptions {
        mode: runtime_mode,
        check_finite,
        atol,
        rtol,
    };
    let res = core_pinv(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;
    let out = mat2d_to_pyarray(py, &res.pseudo_inverse, n, m)?;
    if return_rank {
        Ok(
            PyTuple::new(py, [out.into_any(), res.rank.into_pyobject(py)?.into_any()])?
                .into_any()
                .unbind(),
        )
    } else {
        Ok(out.into_any().unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (a, permute_l=false, p_indices=false, check_finite=true, mode="strict"))]
pub fn lu(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    permute_l: bool,
    p_indices: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if permute_l && p_indices {
        return Err(PyValueError::new_err(
            "permute_l and p_indices cannot both be True",
        ));
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    if a_mat.nrows != a_mat.ncols {
        return Err(unsupported_err(
            py,
            format!(
                "rectangular lu(a) with shape ({}, {}) is not supported in the qualified linalg subset; provide a square matrix",
                a_mat.nrows, a_mat.ncols
            ),
        ));
    }
    let n = a_mat.nrows;
    if n == 0 {
        let empty = mat2d_to_pyarray(py, &[], 0, 0)?;
        if permute_l {
            let empty2 = mat2d_to_pyarray(py, &[], 0, 0)?;
            return Ok(PyTuple::new(py, [empty.into_any(), empty2.into_any()])?
                .into_any()
                .unbind());
        }
        if p_indices {
            let idx = PyArray1::<i64>::from_vec(py, Vec::new());
            let empty2 = mat2d_to_pyarray(py, &[], 0, 0)?;
            return Ok(
                PyTuple::new(py, [idx.into_any(), empty.into_any(), empty2.into_any()])?
                    .into_any()
                    .unbind(),
            );
        }
        let empty2 = mat2d_to_pyarray(py, &[], 0, 0)?;
        let empty3 = mat2d_to_pyarray(py, &[], 0, 0)?;
        return Ok(
            PyTuple::new(py, [empty.into_any(), empty2.into_any(), empty3.into_any()])?
                .into_any()
                .unbind(),
        );
    }

    let options = DecompOptions {
        mode: runtime_mode,
        check_finite,
    };
    let res = core_lu(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;

    if permute_l {
        // Compute PL = P @ L.
        let mut pl = vec![vec![0.0; n]; n];
        for i in 0..n {
            for k in 0..n {
                let pik = res.p[i][k];
                if pik != 0.0 {
                    for j in 0..n {
                        pl[i][j] += pik * res.l[k][j];
                    }
                }
            }
        }
        let pl_arr = mat2d_to_pyarray(py, &pl, n, n)?;
        let u_arr = mat2d_to_pyarray(py, &res.u, n, n)?;
        return Ok(PyTuple::new(py, [pl_arr.into_any(), u_arr.into_any()])?
            .into_any()
            .unbind());
    }

    if p_indices {
        // P @ L @ U = A => row i of (P @ M) is row p[i] of M, where P[i][p[i]] == 1.
        let mut p_idx = vec![0_i64; n];
        for (i, row) in res.p.iter().enumerate() {
            if let Some((j, _)) = row.iter().enumerate().find(|&(_, &v)| v != 0.0) {
                p_idx[i] = j as i64;
            }
        }
        let p_arr = PyArray1::from_vec(py, p_idx);
        let l_arr = mat2d_to_pyarray(py, &res.l, n, n)?;
        let u_arr = mat2d_to_pyarray(py, &res.u, n, n)?;
        return Ok(
            PyTuple::new(py, [p_arr.into_any(), l_arr.into_any(), u_arr.into_any()])?
                .into_any()
                .unbind(),
        );
    }

    let p_arr = mat2d_to_pyarray(py, &res.p, n, n)?;
    let l_arr = mat2d_to_pyarray(py, &res.l, n, n)?;
    let u_arr = mat2d_to_pyarray(py, &res.u, n, n)?;
    Ok(
        PyTuple::new(py, [p_arr.into_any(), l_arr.into_any(), u_arr.into_any()])?
            .into_any()
            .unbind(),
    )
}

#[pyfunction]
#[pyo3(signature = (a, qr_mode="full", pivoting=false, check_finite=true, runtime_mode="strict"))]
pub fn qr(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    qr_mode: &str,
    pivoting: bool,
    check_finite: bool,
    runtime_mode: &str,
) -> PyResult<Py<PyAny>> {
    if pivoting {
        return Err(unsupported_err(
            py,
            "qr(..., pivoting=True) is not supported in the qualified linalg subset",
        ));
    }
    let rt_mode = parse_runtime_mode(runtime_mode)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    let m = a_mat.nrows;
    let n = a_mat.ncols;
    let options = DecompOptions {
        mode: rt_mode,
        check_finite,
    };

    match qr_mode {
        "full" => {
            if m == 0 || n == 0 {
                let q = mat2d_to_pyarray(py, &identity_rows(m), m, m)?;
                let r = mat2d_to_pyarray(py, &vec![vec![0.0; n]; m], m, n)?;
                return Ok(PyTuple::new(py, [q.into_any(), r.into_any()])?
                    .into_any()
                    .unbind());
            }
            let res = core_qr(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;
            let q = mat2d_to_pyarray(py, &res.q, m, m)?;
            let r = mat2d_to_pyarray(py, &res.r, m, n)?;
            Ok(PyTuple::new(py, [q.into_any(), r.into_any()])?
                .into_any()
                .unbind())
        }
        "economic" => {
            let k = m.min(n);
            if k == 0 {
                let q = mat2d_to_pyarray(py, &vec![Vec::new(); m], m, 0)?;
                let r = mat2d_to_pyarray(py, &[], 0, n)?;
                return Ok(PyTuple::new(py, [q.into_any(), r.into_any()])?
                    .into_any()
                    .unbind());
            }
            let res =
                core_qr_economic(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;
            let q = mat2d_to_pyarray(py, &res.q, m, k)?;
            let r = mat2d_to_pyarray(py, &res.r, k, n)?;
            Ok(PyTuple::new(py, [q.into_any(), r.into_any()])?
                .into_any()
                .unbind())
        }
        "r" => {
            if m == 0 || n == 0 {
                let r = mat2d_to_pyarray(py, &vec![vec![0.0; n]; m], m, n)?;
                return Ok(PyTuple::new(py, [r.into_any()])?.into_any().unbind());
            }
            let r_rows = core_qr_r(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;
            let r_nrows = r_rows.len();
            let r_ncols = r_rows.first().map_or(n, Vec::len);
            let r = mat2d_to_pyarray(py, &r_rows, r_nrows, r_ncols)?;
            Ok(PyTuple::new(py, [r.into_any()])?.into_any().unbind())
        }
        other => Err(unsupported_err(
            py,
            format!("qr mode='{other}' is not supported; expected 'full', 'economic', or 'r'"),
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (a, full_matrices=true, compute_uv=true, check_finite=true, lapack_driver="gesdd", mode="strict"))]
pub fn svd(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    full_matrices: bool,
    compute_uv: bool,
    check_finite: bool,
    lapack_driver: &str,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    match lapack_driver {
        "gesdd" | "gesvd" => {}
        other => {
            return Err(unsupported_err(
                py,
                format!(
                    "svd lapack_driver='{other}' is not supported; expected 'gesdd' or 'gesvd'"
                ),
            ));
        }
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    let m = a_mat.nrows;
    let n = a_mat.ncols;
    let k = m.min(n);
    let options = DecompOptions {
        mode: runtime_mode,
        check_finite,
    };

    if k == 0 {
        let s = vec1d_to_pyarray(py, Vec::new());
        if !compute_uv {
            return Ok(s.into_any().unbind());
        }
        let (u, vt) = if full_matrices {
            (
                mat2d_to_pyarray(py, &identity_rows(m), m, m)?,
                mat2d_to_pyarray(py, &identity_rows(n), n, n)?,
            )
        } else {
            (
                mat2d_to_pyarray(py, &vec![Vec::new(); m], m, 0)?,
                mat2d_to_pyarray(py, &[], 0, n)?,
            )
        };
        return Ok(
            PyTuple::new(py, [u.into_any(), s.into_any(), vt.into_any()])?
                .into_any()
                .unbind(),
        );
    }

    if !compute_uv {
        let s = core_svdvals(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;
        return Ok(vec1d_to_pyarray(py, s).into_any().unbind());
    }

    let res = core_svd(&a_mat.rows, options).map_err(|e| map_linalg_error(py, e))?;
    let s_arr = vec1d_to_pyarray(py, res.s);
    if !full_matrices || m == n {
        let u_arr = mat2d_to_pyarray(py, &res.u, m, k)?;
        let vt_arr = mat2d_to_pyarray(py, &res.vt, k, n)?;
        return Ok(
            PyTuple::new(py, [u_arr.into_any(), s_arr.into_any(), vt_arr.into_any()])?
                .into_any()
                .unbind(),
        );
    }

    let (u_rows, u_cols) = if m > k {
        (complete_orthonormal_columns(&res.u, m, k), m)
    } else {
        (res.u, k)
    };
    let (vt_rows, vt_nrows) = if n > k {
        (complete_orthonormal_rows(&res.vt, k, n), n)
    } else {
        (res.vt, k)
    };
    let u_arr = mat2d_to_pyarray(py, &u_rows, m, u_cols)?;
    let vt_arr = mat2d_to_pyarray(py, &vt_rows, vt_nrows, n)?;
    Ok(
        PyTuple::new(py, [u_arr.into_any(), s_arr.into_any(), vt_arr.into_any()])?
            .into_any()
            .unbind(),
    )
}

#[pyfunction]
#[pyo3(signature = (a, lower=false, check_finite=true, mode="strict"))]
pub fn cholesky<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    lower: bool,
    check_finite: bool,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let runtime_mode = parse_runtime_mode(mode)?;
    let a_mat = extract_f64_2d(py, a, "a")?;
    if a_mat.nrows != a_mat.ncols {
        return Err(PyValueError::new_err(format!(
            "expected square matrix a, got shape ({}, {})",
            a_mat.nrows, a_mat.ncols
        )));
    }
    let n = a_mat.nrows;
    if n == 0 {
        return mat2d_to_pyarray(py, &[], 0, 0);
    }
    let options = DecompOptions {
        mode: runtime_mode,
        check_finite,
    };
    let res = core_cholesky(&a_mat.rows, lower, options).map_err(|e| map_linalg_error(py, e))?;
    mat2d_to_pyarray(py, &res.factor, n, n)
}

#[pyfunction]
#[pyo3(signature = (a, lower=true, eigvals_only=false, subset_by_index=None, subset_by_value=None, check_finite=true, mode="strict"))]
#[allow(clippy::too_many_arguments)]
pub fn eigh(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    lower: bool,
    eigvals_only: bool,
    subset_by_index: Option<(usize, usize)>,
    subset_by_value: Option<(f64, f64)>,
    check_finite: bool,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    if subset_by_index.is_some() && subset_by_value.is_some() {
        return Err(PyValueError::new_err(
            "subset_by_index and subset_by_value cannot both be specified",
        ));
    }
    let runtime_mode = parse_runtime_mode(mode)?;
    let mut a_mat = extract_f64_2d(py, a, "a")?;
    if a_mat.nrows != a_mat.ncols {
        return Err(PyValueError::new_err(format!(
            "expected square matrix a, got shape ({}, {})",
            a_mat.nrows, a_mat.ncols
        )));
    }
    let n = a_mat.nrows;
    if n == 0 {
        let w = vec1d_to_pyarray(py, Vec::new());
        if eigvals_only {
            return Ok(w.into_any().unbind());
        }
        let v = mat2d_to_pyarray(py, &[], 0, 0)?;
        return Ok(PyTuple::new(py, [w.into_any(), v.into_any()])?
            .into_any()
            .unbind());
    }

    // Mirror only the requested triangle (matching SciPy's lower=True/False contract) AFTER
    // checking finiteness of the full input when check_finite or Hardened mode demands it.
    if check_finite || runtime_mode == RuntimeMode::Hardened {
        for row in &a_mat.rows {
            if row.iter().any(|v| !v.is_finite()) {
                return Err(PyValueError::new_err("array must not contain infs or NaNs"));
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if lower {
                a_mat.rows[i][j] = a_mat.rows[j][i];
            } else {
                a_mat.rows[j][i] = a_mat.rows[i][j];
            }
        }
    }

    let options = DecompOptions {
        mode: runtime_mode,
        check_finite,
    };
    let res = if let Some(idx_range) = subset_by_index {
        core_eigh_subset(&a_mat.rows, idx_range, eigvals_only, options)
    } else if let Some(val_range) = subset_by_value {
        core_eigh_subset_by_value(&a_mat.rows, val_range, eigvals_only, options)
    } else {
        core_eigh(&a_mat.rows, options)
    }
    .map_err(|e| map_linalg_error(py, e))?;

    let w_len = res.eigenvalues.len();
    let w = vec1d_to_pyarray(py, res.eigenvalues);
    if eigvals_only {
        return Ok(w.into_any().unbind());
    }
    let v = mat2d_to_pyarray(py, &res.eigenvectors, n, w_len)?;
    Ok(PyTuple::new(py, [w.into_any(), v.into_any()])?
        .into_any()
        .unbind())
}

pub fn register_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "linalg")?;
    m.add_function(wrap_pyfunction!(solve, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_with_certificate, &m)?)?;
    m.add_function(wrap_pyfunction!(solve_triangular, &m)?)?;
    m.add_function(wrap_pyfunction!(inv, &m)?)?;
    m.add_function(wrap_pyfunction!(det, &m)?)?;
    m.add_function(wrap_pyfunction!(lstsq, &m)?)?;
    m.add_function(wrap_pyfunction!(pinv, &m)?)?;
    m.add_function(wrap_pyfunction!(lu, &m)?)?;
    m.add_function(wrap_pyfunction!(qr, &m)?)?;
    m.add_function(wrap_pyfunction!(svd, &m)?)?;
    m.add_function(wrap_pyfunction!(cholesky, &m)?)?;
    m.add_function(wrap_pyfunction!(eigh, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
