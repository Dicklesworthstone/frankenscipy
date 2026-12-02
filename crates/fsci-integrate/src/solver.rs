#![forbid(unsafe_code)]

use fsci_runtime::RuntimeMode;

/// Keep fallible evaluation inside the kernels while preserving the existing
/// Vec-returning public callback signatures and their type inference.
pub(crate) trait IntoRhsResult {
    fn into_rhs_result(self) -> Result<Vec<f64>, crate::IntegrateValidationError>;
}

impl IntoRhsResult for Vec<f64> {
    fn into_rhs_result(self) -> Result<Vec<f64>, crate::IntegrateValidationError> {
        Ok(self)
    }
}

impl IntoRhsResult for Result<Vec<f64>, crate::IntegrateValidationError> {
    fn into_rhs_result(self) -> Result<Vec<f64>, crate::IntegrateValidationError> {
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdeSolverState {
    Running,
    Finished,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutcome {
    pub message: Option<String>,
    pub state: OdeSolverState,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepFailure {
    RuntimeError(&'static str),
    StepSizeTooSmall,
    ConvergenceFailure,
    SolverError,
    NonFiniteState,
    InvalidJacobian(crate::IntegrateValidationError),
    InvalidRhs(crate::IntegrateValidationError),
    /// A sparse factorization failed for a reason that step reduction cannot repair.
    SparseLinearSolve {
        message: String,
    },
    NotYetImplemented(&'static str),
}

/// A malformed derivative cannot be repaired by Newton iteration or step reduction.
pub(crate) fn validate_step_rhs(rhs: &[f64], dimension: usize) -> Result<(), StepFailure> {
    crate::validation::validate_rhs_shape(rhs.len(), dimension).map_err(StepFailure::InvalidRhs)
}

pub trait OdeSolver {
    fn mode(&self) -> RuntimeMode;

    fn state(&self) -> OdeSolverState;

    fn step(&mut self) -> Result<StepOutcome, StepFailure>;
}
