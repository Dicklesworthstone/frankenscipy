//! Array conversion, stride handling, dtype promotion, and mutation-safety layer.
//!
//! Semantics enforced at the Python/Rust boundary:
//! - Inputs are read without mutating caller buffers (read-only NumPy arrays, strided slices,
//!   negative-stride views, transposed views, and Fortran-contiguous arrays are all supported).
//! - Real numeric dtypes (`float64`, `float32`, `float16`, signed/unsigned integers, `bool`)
//!   are promoted to `float64` using NumPy IEEE-754 conversion on a fresh copy when not already
//!   `float64`.
//! - Complex dtypes (`complex64`, `complex128`, ...) fail closed with `UnsupportedFeatureError`
//!   because the qualified Python subset covers real float64 operations.
//! - Non-numeric dtypes (`object`, `str`, `bytes`, `datetime64`, `timedelta64`, `void`) fail
//!   closed with `TypeError`.
//! - Outputs are newly allocated C-contiguous `float64` NumPy arrays (or Python `float` for
//!   scalar inputs where matching SciPy), guaranteeing no shared aliasing with input buffers.

use numpy::{PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::{type_err, unsupported_err};

/// Validated real 2D matrix with explicit shape preserved even for empty `(0, n)` or `(m, 0)` arrays.
#[derive(Debug, Clone)]
pub struct DenseMatrix2D {
    pub rows: Vec<Vec<f64>>,
    pub nrows: usize,
    pub ncols: usize,
}

/// Validated right-hand side for linear solvers: either a 1D vector `(n,)` or 2D matrix `(n, k)`.
#[derive(Debug, Clone)]
pub enum RhsInput {
    Vec1D(Vec<f64>),
    Mat2D(DenseMatrix2D),
}

/// Validated N-D real array extracted in logical C-order along with its original shape.
#[derive(Debug, Clone)]
pub struct ArrayND {
    pub data: Vec<f64>,
    pub shape: Vec<usize>,
    pub was_scalar: bool,
}

/// Normalize any Python array-like object into a validated real `float64` NumPy `ndarray`
/// without ever mutating the caller's object or buffer.
fn to_validated_f64_array<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let np = py.import("numpy")?;
    let is_scalar = np.call_method1("isscalar", (obj,))?.is_truthy()?;
    let arr = np.call_method1("asarray", (obj,))?;
    let dtype = arr.getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    let dtype_name: String = dtype.str()?.extract()?;

    match kind.as_str() {
        "c" => {
            return Err(unsupported_err(
                py,
                format!(
                    "{name}: complex dtype '{dtype_name}' is not supported in the qualified real float64 Python subset"
                ),
            ));
        }
        "f" | "i" | "u" | "b" => {}
        _ => {
            return Err(type_err(format!(
                "{name}: unsupported non-numeric dtype '{dtype_name}' (kind '{kind}')"
            )));
        }
    }

    if dtype_name == "float64" {
        // Keep the existing array object untouched (even if Fortran-order, strided, or read-only);
        // PyReadonlyArrayDyn handles arbitrary strides without mutating or copying the Python buffer.
        Ok((arr, is_scalar))
    } else {
        // Explicitly promote float32/float16/int/uint/bool onto a fresh C-contiguous float64 array.
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", np.getattr("float64")?)?;
        kwargs.set_item("order", "C")?;
        kwargs.set_item("copy", true)?;
        let promoted = np.call_method("array", (&arr,), Some(&kwargs))?;
        Ok((promoted, is_scalar))
    }
}

/// Extract a 1D real vector `(n,)` (accepting C-order, F-order, strided, negative-stride, and
/// read-only NumPy arrays as well as Python sequences).
pub fn extract_f64_1d(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let (arr_obj, _is_scalar) = to_validated_f64_array(py, obj, name)?;
    let readonly: PyReadonlyArrayDyn<'_, f64> = arr_obj.extract()?;
    let view = readonly.as_array();
    if view.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected 1-D array, got {}-D array with shape {:?}",
            view.ndim(),
            view.shape()
        )));
    }
    Ok(view.iter().copied().collect())
}

/// Extract a 2D real matrix `(nrows, ncols)` preserving exact shape on empty arrays.
pub fn extract_f64_2d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<DenseMatrix2D> {
    let (arr_obj, _is_scalar) = to_validated_f64_array(py, obj, name)?;
    let readonly: PyReadonlyArrayDyn<'_, f64> = arr_obj.extract()?;
    let view = readonly.as_array();
    if view.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "{name}: expected 2-D array, got {}-D array with shape {:?}",
            view.ndim(),
            view.shape()
        )));
    }
    let nrows = view.shape()[0];
    let ncols = view.shape()[1];
    let mut rows = Vec::with_capacity(nrows);
    if nrows > 0 {
        let mut flat_iter = view.iter();
        for _ in 0..nrows {
            let mut row = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                row.push(
                    *flat_iter
                        .next()
                        .expect("2-D view has nrows * ncols elements"),
                );
            }
            rows.push(row);
        }
    }
    Ok(DenseMatrix2D { rows, nrows, ncols })
}

/// Extract a 1D or 2D right-hand side array for linear solvers (`solve`, `solve_triangular`, `lstsq`).
pub fn extract_rhs(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<RhsInput> {
    let (arr_obj, _is_scalar) = to_validated_f64_array(py, obj, name)?;
    let readonly: PyReadonlyArrayDyn<'_, f64> = arr_obj.extract()?;
    let view = readonly.as_array();
    match view.ndim() {
        1 => Ok(RhsInput::Vec1D(view.iter().copied().collect())),
        2 => {
            let nrows = view.shape()[0];
            let ncols = view.shape()[1];
            let mut rows = Vec::with_capacity(nrows);
            if nrows > 0 {
                let mut flat_iter = view.iter();
                for _ in 0..nrows {
                    let mut row = Vec::with_capacity(ncols);
                    for _ in 0..ncols {
                        row.push(
                            *flat_iter
                                .next()
                                .expect("2-D view has nrows * ncols elements"),
                        );
                    }
                    rows.push(row);
                }
            }
            Ok(RhsInput::Mat2D(DenseMatrix2D { rows, nrows, ncols }))
        }
        ndim => Err(PyValueError::new_err(format!(
            "{name}: expected 1-D or 2-D array, got {ndim}-D array with shape {:?}",
            view.shape()
        ))),
    }
}

/// Extract an arbitrary N-D real array or scalar in logical C-order.
pub fn extract_f64_nd(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<ArrayND> {
    let (arr_obj, was_scalar) = to_validated_f64_array(py, obj, name)?;
    let readonly: PyReadonlyArrayDyn<'_, f64> = arr_obj.extract()?;
    let view = readonly.as_array();
    let shape = view.shape().to_vec();
    let data = view.iter().copied().collect();
    Ok(ArrayND {
        data,
        shape,
        was_scalar,
    })
}

/// Convert a 1D Rust `Vec<f64>` into a freshly allocated C-contiguous `float64` NumPy array.
pub fn vec1d_to_pyarray<'py>(py: Python<'py>, data: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, data)
}

/// Convert a 2D Rust matrix with explicit `(nrows, ncols)` into a freshly allocated C-contiguous
/// `float64` NumPy array, preserving exact `(0, ncols)` and `(nrows, 0)` shapes.
pub fn mat2d_to_pyarray<'py>(
    py: Python<'py>,
    rows: &[Vec<f64>],
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut flat = Vec::with_capacity(nrows.saturating_mul(ncols));
    for row in rows {
        if row.len() != ncols {
            return Err(PyValueError::new_err(format!(
                "internal matrix row width mismatch: expected {ncols}, got {}",
                row.len()
            )));
        }
        flat.extend_from_slice(row);
    }
    let arr1 = PyArray::from_vec(py, flat);
    arr1.reshape((nrows, ncols))
}

/// Convert a flat logical C-order result back into a Python `float` (for scalar input) or a
/// freshly allocated C-contiguous `float64` NumPy array with `shape`.
pub fn nd_to_py(
    py: Python<'_>,
    data: Vec<f64>,
    shape: &[usize],
    was_scalar: bool,
) -> PyResult<Py<PyAny>> {
    if was_scalar && shape.is_empty() && data.len() == 1 {
        return Ok(data[0].into_pyobject(py)?.into_any().unbind());
    }
    let arr1 = PyArray::from_vec(py, data);
    let reshaped = arr1.reshape(shape)?;
    Ok(reshaped.into_any().unbind())
}
