//! Exception, warning, and `RuntimeMode` bridges between FrankenSciPy core and Python.

use fsci_linalg::LinalgError;
use fsci_opt::OptError;
use fsci_runtime::{RuntimeMode, Warning, WarningCategory};
use fsci_stats::StatsError;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

const EXCEPTIONS_MODULE: &str = "frankenscipy.exceptions";

fn exception_class<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import(EXCEPTIONS_MODULE)?.getattr(name)
}

/// Construct a Python `UnsupportedFeatureError` (subclass of `FrankenSciPyError` and
/// `NotImplementedError`).
pub fn unsupported_err(py: Python<'_>, message: impl Into<String>) -> PyErr {
    let msg = message.into();
    match exception_class(py, "UnsupportedFeatureError") {
        Ok(cls) => match cls.call1((msg.clone(),)) {
            Ok(instance) => PyErr::from_value(instance),
            Err(_) => PyRuntimeError::new_err(msg),
        },
        Err(_) => PyRuntimeError::new_err(msg),
    }
}

/// Construct a Python `LinAlgError` (subclass of `FrankenSciPyError`).
pub fn linalg_err(py: Python<'_>, message: impl Into<String>) -> PyErr {
    let msg = message.into();
    match exception_class(py, "LinAlgError") {
        Ok(cls) => match cls.call1((msg.clone(),)) {
            Ok(instance) => PyErr::from_value(instance),
            Err(_) => PyValueError::new_err(msg),
        },
        Err(_) => PyValueError::new_err(msg),
    }
}

/// Emit a Python warning via `warnings.warn(message, category=..., stacklevel=stacklevel)`.
pub fn emit_warning(
    py: Python<'_>,
    category_name: &str,
    message: &str,
    stacklevel: usize,
) -> PyResult<()> {
    let warnings_mod = py.import("warnings")?;
    let category = exception_class(py, category_name)?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("category", category)?;
    kwargs.set_item("stacklevel", stacklevel)?;
    warnings_mod.call_method("warn", PyTuple::new(py, [message])?, Some(&kwargs))?;
    Ok(())
}

/// Forward every warning captured by `fsci_runtime::catch_warnings` into Python's `warnings`
/// machinery using matching SciPy-compatible warning categories.
pub fn emit_core_warnings(py: Python<'_>, warnings: Vec<Warning>) -> PyResult<()> {
    for warning in warnings {
        let category_name = match warning.category {
            WarningCategory::ConstantInputWarning => "ConstantInputWarning",
            WarningCategory::NearConstantInputWarning => "NearConstantInputWarning",
            WarningCategory::DegenerateDataWarning => "DegenerateDataWarning",
            WarningCategory::OptimizeWarning => "OptimizeWarning",
            WarningCategory::IntegrationWarning
            | WarningCategory::BadCoefficients
            | WarningCategory::SpecialFunctionWarning => "FrankenSciPyWarning",
        };
        emit_warning(py, category_name, &warning.message, 3)?;
    }
    Ok(())
}

/// Parse Python runtime mode string into `fsci_runtime::RuntimeMode`.
pub fn parse_runtime_mode(mode: &str) -> PyResult<RuntimeMode> {
    match mode.to_ascii_lowercase().as_str() {
        "strict" => Ok(RuntimeMode::Strict),
        "hardened" => Ok(RuntimeMode::Hardened),
        other => Err(PyValueError::new_err(format!(
            "invalid mode '{other}'; expected 'strict' or 'hardened'"
        ))),
    }
}

/// Canonical string name for a `RuntimeMode`.
pub const fn runtime_mode_name(mode: RuntimeMode) -> &'static str {
    match mode {
        RuntimeMode::Strict => "strict",
        RuntimeMode::Hardened => "hardened",
    }
}

/// Map `fsci_linalg::LinalgError` to the explicit Python exception contract.
pub fn map_linalg_error(py: Python<'_>, err: LinalgError) -> PyErr {
    match err {
        LinalgError::SingularMatrix => linalg_err(py, "Matrix is singular."),
        LinalgError::ConditionTooHigh { rcond, threshold } => linalg_err(
            py,
            format!(
                "Matrix is too ill-conditioned under hardened mode (rcond={rcond:.3e} < threshold={threshold:.3e})."
            ),
        ),
        LinalgError::ConvergenceFailure { detail } => linalg_err(py, detail),
        LinalgError::NotSupported { detail } => unsupported_err(py, detail),
        LinalgError::UnsupportedAssumption => unsupported_err(
            py,
            "unsupported matrix assumption in qualified linalg subset",
        ),
        LinalgError::PolicyRejected { reason } => {
            linalg_err(py, format!("policy rejected: {reason}"))
        }
        LinalgError::ResourceExhausted { detail } => {
            PyValueError::new_err(format!("resource limit exceeded: {detail}"))
        }
        LinalgError::NonFiniteInput => PyValueError::new_err("array must not contain infs or NaNs"),
        LinalgError::InvalidArgument { detail }
            if detail
                .to_ascii_lowercase()
                .contains("not positive definite") =>
        {
            linalg_err(py, detail)
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Map `fsci_opt::OptError` to the explicit Python exception contract.
pub fn map_opt_error(py: Python<'_>, err: OptError) -> PyErr {
    match err {
        OptError::NotImplemented { detail } => unsupported_err(py, detail),
        OptError::NotConverged { detail } | OptError::NoConvergence { detail } => {
            PyRuntimeError::new_err(detail)
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Map `fsci_stats::StatsError` to the explicit Python exception contract.
pub fn map_stats_error(py: Python<'_>, err: StatsError) -> PyErr {
    match err {
        StatsError::Unsupported {
            operation,
            distribution,
        } => unsupported_err(
            py,
            format!("{operation} is not supported for {distribution} in the qualified subset"),
        ),
        StatsError::Arithmetic { detail } => PyValueError::new_err(detail),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Helper to reject an unexpected type with a uniform message.
pub fn type_err(message: impl Into<String>) -> PyErr {
    PyTypeError::new_err(message.into())
}
