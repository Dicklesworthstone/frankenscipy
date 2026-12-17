//! `frankenscipy._native` — PyO3 extension module for qualified FrankenSciPy workloads.

mod convert;
mod errors;
mod linalg;
mod manifest;
mod optimize;
mod stats;

use pyo3::prelude::*;

#[pyfunction]
fn coverage_manifest(py: Python<'_>) -> PyResult<Py<PyAny>> {
    manifest::build_coverage_manifest(py)
}

#[pyfunction]
fn array_policy(py: Python<'_>) -> PyResult<Py<PyAny>> {
    manifest::build_array_policy(py)
}

#[pymodule]
fn _native(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(coverage_manifest, m)?)?;
    m.add_function(wrap_pyfunction!(array_policy, m)?)?;
    linalg::register_module(py, m)?;
    optimize::register_module(py, m)?;
    stats::register_module(py, m)?;
    Ok(())
}
