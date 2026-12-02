#![forbid(unsafe_code)]
//! Two-sided QMR preconditioning checked against the pinned live SciPy solver.
//! Nonsymmetric factors and short budgets pin the transpose recurrences, while
//! every success is checked using the actual, unpreconditioned residual.

use std::cell::Cell;
use std::io::Write;
use std::process::{Command, Stdio};

use fsci_sparse::{
    CooMatrix, DenseLinearOperator, FormatConvertible, FunctionOperator, IterativeSolveOptions,
    LinearOperator, QmrOptions, Shape2D, SparseError, SparseResult, qmr, qmr_with_options,
};
use serde_json::{Value, json};

fn product(matrix: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
        .collect()
}

fn transpose_product(matrix: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    (0..matrix.len())
        .map(|j| matrix.iter().zip(x).map(|(row, x)| row[j] * x).sum())
        .collect()
}

fn diagonal(values: &[f64]) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![0.0; values.len()]; values.len()];
    for (i, &value) in values.iter().enumerate() {
        matrix[i][i] = value;
    }
    matrix
}

fn options() -> QmrOptions<'static> {
    QmrOptions {
        iterative: IterativeSolveOptions {
            tol: 1e-11,
            max_iter: Some(100),
            ..IterativeSolveOptions::default()
        },
        ..QmrOptions::default()
    }
}

fn norm(x: &[f64]) -> f64 {
    x.iter().fold(0.0_f64, |sum, &x| sum.hypot(x))
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "{context}, coordinate {i}: {actual:.17e} != {expected:.17e}"
        );
    }
}

#[test]
fn qmr_uses_both_directions_of_each_nonsymmetric_factor() {
    let a = DenseLinearOperator::from_rows(&[vec![5.0, 2.0], vec![1.0, 3.0]]).unwrap();
    let left = [vec![0.5, 0.0], vec![0.3, 0.25]];
    let right = [vec![0.25, -0.2], vec![0.0, 0.5]];
    let forward_left = Cell::new(0);
    let transpose_left = Cell::new(0);
    let forward_right = Cell::new(0);
    let transpose_right = Cell::new(0);
    let m1 = FunctionOperator::new(Shape2D::new(2, 2), |x| {
        forward_left.set(forward_left.get() + 1);
        Ok(product(&left, x))
    })
    .with_rmatvec(|x| {
        transpose_left.set(transpose_left.get() + 1);
        Ok(transpose_product(&left, x))
    });
    let m2 = FunctionOperator::new(Shape2D::new(2, 2), |x| {
        forward_right.set(forward_right.get() + 1);
        Ok(product(&right, x))
    })
    .with_rmatvec(|x| {
        transpose_right.set(transpose_right.get() + 1);
        Ok(transpose_product(&right, x))
    });
    let result = qmr_with_options(
        &a,
        &[-1.0, 5.0],
        None,
        QmrOptions {
            left_preconditioner: Some(&m1),
            right_preconditioner: Some(&m2),
            ..options()
        },
    )
    .unwrap();
    assert!(result.converged, "{result:?}");
    assert_close(&result.solution, &[-1.0, 2.0], 1e-11, "two-sided solution");
    assert!(forward_left.get() > result.iterations);
    assert!(transpose_right.get() > result.iterations);
    assert!(transpose_left.get() >= result.iterations);
    assert!(forward_right.get() >= result.iterations);
}

#[test]
fn qmr_preconditioning_solves_a_graded_system_on_the_last_allowed_step() {
    let diagonal_values = [1e-4_f64, 1e-2, 1.0, 1e2, 1e4];
    let a = DenseLinearOperator::from_rows(&diagonal(&diagonal_values)).unwrap();
    let inverse = diagonal(&diagonal_values.map(f64::recip));
    let m = DenseLinearOperator::from_rows(&inverse).unwrap();
    for left in [false, true] {
        let result = qmr_with_options(
            &a,
            &diagonal_values,
            None,
            QmrOptions {
                iterative: IterativeSolveOptions {
                    max_iter: Some(1),
                    ..options().iterative
                },
                left_preconditioner: left.then_some(&m),
                right_preconditioner: (!left).then_some(&m),
                ..options()
            },
        )
        .unwrap();
        assert!(result.converged, "left={left}: {result:?}");
        assert_eq!(result.iterations, 1);
        assert_close(&result.solution, &[1.0; 5], 1e-11, "graded solution");
    }
    let plain = qmr(
        &a,
        &diagonal_values,
        None,
        IterativeSolveOptions {
            max_iter: Some(1),
            ..options().iterative
        },
    )
    .unwrap();
    assert!(!plain.converged, "unpreconditioned control: {plain:?}");
    assert!(plain.residual_norm > 1e-4);
}

#[test]
fn qmr_absolute_tolerance_warm_starts_and_zero_budgets_use_true_residuals() {
    // No transpose is needed if no iteration is requested or necessary.
    let a = FunctionOperator::new(Shape2D::new(2, 2), |x| Ok(x.to_vec()));
    let initial = [1.0, 2.0001];
    let opts = QmrOptions {
        iterative: IterativeSolveOptions {
            tol: 0.0,
            max_iter: Some(0),
            ..options().iterative
        },
        atol: 0.00011,
        ..options()
    };
    let accepted = qmr_with_options(&a, &[1.0, 2.0], Some(&initial), opts).unwrap();
    assert!(accepted.converged);
    assert_eq!(accepted.iterations, 0);
    assert_eq!(accepted.solution, initial);
    let unfinished = qmr_with_options(&a, &[1.0, 2.0], None, opts).unwrap();
    assert!(!unfinished.converged);
    assert_eq!(unfinished.iterations, 0);
    assert_eq!(unfinished.residual_norm, 1.0);
    let exact = qmr_with_options(
        &a,
        &[1.0, 2.0],
        Some(&[1.0, 2.0]),
        QmrOptions { atol: 0.0, ..opts },
    )
    .unwrap();
    assert!(exact.converged);
    let zero = qmr_with_options(&a, &[0.0; 2], Some(&initial), opts).unwrap();
    assert!(zero.converged);
    assert_eq!(zero.solution, [0.0; 2]);
    assert_eq!(zero.iterations, 0);

    // The relative residual underflows, but zero tolerance still requires a
    // truly zero residual rather than a rounded-to-zero ratio.
    let underflow = qmr_with_options(
        &a,
        &[1e308, 1e-320],
        Some(&[1e308, 0.0]),
        QmrOptions { atol: 0.0, ..opts },
    )
    .unwrap();
    assert!(!underflow.converged, "{underflow:?}");
    assert_eq!(underflow.iterations, 0);
}

#[test]
fn qmr_annihilated_preconditioned_residual_is_breakdown_not_convergence() {
    let a = DenseLinearOperator::from_rows(&diagonal(&[1.0, 2.0])).unwrap();
    let zero = DenseLinearOperator::from_rows(&diagonal(&[0.0, 0.0])).unwrap();
    for left in [false, true] {
        let result = qmr_with_options(
            &a,
            &[1.0, 2.0],
            None,
            QmrOptions {
                left_preconditioner: left.then_some(&zero),
                right_preconditioner: (!left).then_some(&zero),
                ..options()
            },
        )
        .unwrap();
        assert!(!result.converged, "left={left}: {result:?}");
        assert_eq!(result.iterations, 0);
        assert_eq!(result.residual_norm, 1.0);
        assert_eq!(result.solution, [0.0; 2]);
    }
}

#[test]
fn qmr_rejects_invalid_controls_and_preconditioner_shapes_before_shortcuts() {
    let a = DenseLinearOperator::from_rows(&diagonal(&[1.0, 1.0])).unwrap();
    for atol in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(matches!(
            qmr_with_options(&a, &[0.0; 2], None, QmrOptions { atol, ..options() }),
            Err(SparseError::InvalidArgument { .. })
        ));
    }
    let bad = DenseLinearOperator::from_rows(&[vec![1.0]]).unwrap();
    for left in [false, true] {
        assert!(matches!(
            qmr_with_options(
                &a,
                &[0.0; 2],
                None,
                QmrOptions {
                    left_preconditioner: left.then_some(&bad),
                    right_preconditioner: (!left).then_some(&bad),
                    ..options()
                }
            ),
            Err(SparseError::IncompatibleShape { .. })
        ));
    }
    for value in [f64::NAN, f64::INFINITY] {
        let bad = DenseLinearOperator::from_rows(&diagonal(&[1.0, value])).unwrap();
        assert!(matches!(
            qmr_with_options(
                &a,
                &[1.0; 2],
                None,
                QmrOptions {
                    left_preconditioner: Some(&bad),
                    iterative: IterativeSolveOptions {
                        check_finite: false,
                        ..options().iterative
                    },
                    ..options()
                }
            ),
            Err(SparseError::NonFiniteInput { .. })
        ));
    }
}

struct PartialOperator {
    forward: bool,
}

impl LinearOperator for PartialOperator {
    fn shape(&self) -> Shape2D {
        Shape2D::new(2, 2)
    }

    fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> SparseResult<()> {
        if self.forward {
            out[0] = x[0];
        } else {
            out.copy_from_slice(x);
        }
        Ok(())
    }

    fn rmatvec_into(&self, x: &[f64], out: &mut [f64]) -> SparseResult<()> {
        if self.forward {
            out.copy_from_slice(x);
        } else {
            out[0] = x[0];
        }
        Ok(())
    }
}

#[test]
fn qmr_rejects_incomplete_forward_and_transpose_products_in_every_role() {
    let a = DenseLinearOperator::from_rows(&diagonal(&[1.0, 2.0])).unwrap();
    for forward in [false, true] {
        let bad = PartialOperator { forward };
        for role in 0..3 {
            let result = qmr_with_options(
                if role == 0 { &bad } else { &a },
                &[1.0, 2.0],
                None,
                QmrOptions {
                    left_preconditioner: (role == 1).then_some(&bad),
                    right_preconditioner: (role == 2).then_some(&bad),
                    ..options()
                },
            );
            assert!(
                matches!(result, Err(SparseError::NonFiniteInput { .. })),
                "forward={forward}, role={role}: {result:?}"
            );
        }
    }
}

#[test]
fn qmr_propagates_missing_transposes_and_explicit_operator_failures() {
    let a = DenseLinearOperator::from_rows(&diagonal(&[1.0, 2.0])).unwrap();
    let no_transpose = FunctionOperator::new(Shape2D::new(2, 2), |x| Ok(x.to_vec()));
    for role in 0..3 {
        let result = qmr_with_options(
            if role == 0 { &no_transpose } else { &a },
            &[1.0, 2.0],
            None,
            QmrOptions {
                left_preconditioner: (role == 1).then_some(&no_transpose),
                right_preconditioner: (role == 2).then_some(&no_transpose),
                ..options()
            },
        );
        assert!(matches!(result, Err(SparseError::Unsupported { .. })));
    }
    let error = SparseError::InvalidArgument {
        message: "preconditioner failure sentinel".to_string(),
    };
    let failed = FunctionOperator::new(Shape2D::new(2, 2), |_| Err(error.clone()));
    assert_eq!(
        qmr_with_options(
            &a,
            &[1.0, 2.0],
            None,
            QmrOptions {
                left_preconditioner: Some(&failed),
                ..options()
            }
        )
        .unwrap_err(),
        error
    );
}

struct ChangingShape {
    changed: Cell<bool>,
    during_transpose: bool,
}

impl LinearOperator for ChangingShape {
    fn shape(&self) -> Shape2D {
        let n = if self.changed.get() { 3 } else { 2 };
        Shape2D::new(n, n)
    }

    fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> SparseResult<()> {
        out.copy_from_slice(x);
        if !self.during_transpose {
            self.changed.set(true);
        }
        Ok(())
    }

    fn rmatvec_into(&self, x: &[f64], out: &mut [f64]) -> SparseResult<()> {
        out.copy_from_slice(x);
        self.changed.set(true);
        Ok(())
    }
}

#[test]
fn qmr_rejects_shapes_changed_by_forward_or_transpose_products() {
    let a = DenseLinearOperator::from_rows(&diagonal(&[1.0, 2.0])).unwrap();
    for during_transpose in [false, true] {
        for role in 0..3 {
            let bad = ChangingShape {
                changed: Cell::new(false),
                during_transpose,
            };
            let result = qmr_with_options(
                if role == 0 { &bad } else { &a },
                &[1.0, 2.0],
                None,
                QmrOptions {
                    left_preconditioner: (role == 1).then_some(&bad),
                    right_preconditioner: (role == 2).then_some(&bad),
                    ..options()
                },
            );
            assert!(
                matches!(result, Err(SparseError::IncompatibleShape { .. })),
                "transpose={during_transpose}, role={role}: {result:?}"
            );
        }
    }
}

#[derive(Clone)]
struct Case {
    id: String,
    matrix: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    left: Option<Vec<Vec<f64>>>,
    right: Option<Vec<Vec<f64>>>,
    initial: Option<Vec<f64>>,
    rtol: f64,
    atol: f64,
    max_iter: usize,
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for n in [3, 7, 12] {
        let values: Vec<f64> = (0..n).map(|i| 4.0 + 0.2 * i as f64).collect();
        let mut matrix = diagonal(&values);
        let mut left = diagonal(&values.iter().map(|v| 1.0 / v).collect::<Vec<_>>());
        let mut right = diagonal(&vec![1.0; n]);
        for i in 1..n {
            matrix[i - 1][i] = -1.2;
            matrix[i][i - 1] = 0.4;
            left[i][i - 1] = 0.07;
            right[i - 1][i] = -0.13;
        }
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.71).cos()).collect();
        let base = Case {
            id: format!("two_sided_{n}"),
            rhs: product(&matrix, &x),
            matrix,
            left: Some(left),
            right: Some(right),
            initial: None,
            rtol: 1e-11,
            atol: 0.0,
            max_iter: 100,
        };
        cases.push(base.clone());
        for budget in [1, 2] {
            cases.push(Case {
                id: format!("two_sided_{n}_budget_{budget}"),
                max_iter: budget,
                ..base.clone()
            });
        }
        cases.push(Case {
            id: format!("left_only_{n}"),
            right: None,
            ..base.clone()
        });
        cases.push(Case {
            id: format!("right_only_{n}"),
            left: None,
            ..base.clone()
        });
        cases.push(Case {
            id: format!("warm_start_{n}"),
            initial: Some(vec![0.25; n]),
            ..base.clone()
        });
        cases.push(Case {
            id: format!("exact_start_{n}"),
            initial: Some(x),
            ..base.clone()
        });
        cases.push(Case {
            id: format!("unpreconditioned_{n}"),
            left: None,
            right: None,
            ..base.clone()
        });
        cases.push(Case {
            id: format!("absolute_tolerance_{n}"),
            rtol: 0.0,
            atol: 0.1,
            ..base.clone()
        });
        cases.push(Case {
            id: format!("zero_rhs_warm_{n}"),
            rhs: vec![0.0; n],
            initial: Some(vec![1.0; n]),
            ..base
        });
    }
    let values = [1e-4_f64, 1e-2, 1.0, 1e2, 1e4];
    cases.push(Case {
        id: "graded_exact_inverse_last_step".to_string(),
        matrix: diagonal(&values),
        rhs: values.to_vec(),
        left: Some(diagonal(&values.map(f64::recip))),
        right: None,
        initial: None,
        rtol: 1e-11,
        atol: 0.0,
        max_iter: 1,
    });
    cases.push(Case {
        id: "singular_left_factor".to_string(),
        matrix: diagonal(&[2.0, 3.0]),
        rhs: vec![1.0, 2.0],
        left: Some(diagonal(&[0.0; 2])),
        right: None,
        initial: None,
        rtol: 1e-11,
        atol: 0.0,
        max_iter: 20,
    });
    cases
}

fn oracle(cases: &[Case]) -> Option<Value> {
    let script = r#"
import json
import sys
import numpy as np
import scipy
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import aslinearoperator, qmr
assert scipy.__version__ == "1.17.1", scipy.__version__
assert np.__version__ == "2.4.3", np.__version__
out = []
for case in json.load(sys.stdin):
    a = csr_matrix(case["a"])
    b = np.asarray(case["b"], dtype=float)
    # SciPy needs explicit identity on an omitted side when the other is set.
    m1 = aslinearoperator(eye(a.shape[0], format="csr") if case["m1"] is None else csr_matrix(case["m1"]))
    m2 = aslinearoperator(eye(a.shape[0], format="csr") if case["m2"] is None else csr_matrix(case["m2"]))
    x0 = None if case["x0"] is None else np.asarray(case["x0"], dtype=float)
    steps = []
    x, info = qmr(a, b, M1=m1, M2=m2, x0=x0, rtol=case["rtol"],
                  atol=case["atol"], maxiter=case["maxiter"],
                  callback=lambda x: steps.append(1))
    residual = float(np.linalg.norm(b-a@x))
    out.append({"id": case["id"], "x": x.tolist(), "info": int(info),
                "iterations": len(steps), "residual": residual})
print(json.dumps(out, allow_nan=False))
"#;
    let required = std::env::var_os("FSCI_REQUIRE_SCIPY_ORACLE").is_some();
    let python = std::env::var("SCIPY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let child = Command::new(python)
        .arg("-c")
        .arg(script)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(child) => child,
        Err(error) => {
            assert!(
                !required,
                "required SciPy QMR oracle failed to start: {error}"
            );
            eprintln!("skipping optional SciPy QMR oracle: {error}");
            return None;
        }
    };
    let query: Vec<Value> = cases
        .iter()
        .map(|case| {
            json!({"id": case.id, "a": case.matrix, "b": case.rhs,
                "m1": case.left, "m2": case.right, "x0": case.initial,
                "rtol": case.rtol, "atol": case.atol, "maxiter": case.max_iter})
        })
        .collect();
    let input = serde_json::to_vec(&query).unwrap();
    let written = child.stdin.take().unwrap().write_all(&input);
    let output = child.wait_with_output().unwrap();
    if !output.status.success() || written.is_err() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !required,
            "required SciPy QMR oracle failed: {stderr}; input={written:?}"
        );
        eprintln!("skipping optional SciPy QMR oracle: {stderr}");
        return None;
    }
    Some(serde_json::from_slice(&output.stdout).expect("parse SciPy QMR oracle"))
}

#[test]
fn qmr_two_sided_options_match_live_scipy_with_true_residual_checks() {
    let cases = cases();
    let Some(expected) = oracle(&cases) else {
        return;
    };
    let expected = expected.as_array().unwrap();
    assert_eq!(expected.len(), cases.len());
    let mut compared = 0;
    for (case, expected) in cases.iter().zip(expected) {
        assert_eq!(expected["id"].as_str(), Some(case.id.as_str()));
        let n = case.rhs.len();
        let mut values = Vec::new();
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        for (i, row) in case.matrix.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    values.push(value);
                    rows.push(i);
                    columns.push(j);
                }
            }
        }
        let a = CooMatrix::from_triplets(Shape2D::new(n, n), values, rows, columns, true)
            .unwrap()
            .to_csr()
            .unwrap();
        let matrix_free =
            FunctionOperator::new(Shape2D::new(n, n), |x| Ok(product(&case.matrix, x)))
                .with_rmatvec(|x| Ok(transpose_product(&case.matrix, x)));
        let left = case
            .left
            .as_ref()
            .map(|matrix| DenseLinearOperator::from_rows(matrix).unwrap());
        let right = case
            .right
            .as_ref()
            .map(|matrix| DenseLinearOperator::from_rows(matrix).unwrap());
        let left_free = case.left.as_ref().map(|matrix| {
            FunctionOperator::new(Shape2D::new(n, n), move |x| Ok(product(matrix, x)))
                .with_rmatvec(move |x| Ok(transpose_product(matrix, x)))
        });
        let right_free = case.right.as_ref().map(|matrix| {
            FunctionOperator::new(Shape2D::new(n, n), move |x| Ok(product(matrix, x)))
                .with_rmatvec(move |x| Ok(transpose_product(matrix, x)))
        });
        let expected_x: Vec<f64> = expected["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        let rhs_norm = norm(&case.rhs);
        let tolerance = case.atol.max(case.rtol * rhs_norm);
        let oracle_residual = expected["residual"].as_f64().unwrap();
        let info = expected["info"].as_i64().unwrap();
        // SciPy checks its recursive residual at the start of the next step;
        // fsci also recognizes a true solution on the final permitted step.
        let final_step_solution = info > 0 && oracle_residual <= tolerance;
        for (storage, a, left, right) in [
            (
                "csr",
                &a as &dyn LinearOperator,
                left.as_ref().map(|m| m as &dyn LinearOperator),
                right.as_ref().map(|m| m as &dyn LinearOperator),
            ),
            (
                "matrix_free",
                &matrix_free as &dyn LinearOperator,
                left_free.as_ref().map(|m| m as &dyn LinearOperator),
                right_free.as_ref().map(|m| m as &dyn LinearOperator),
            ),
        ] {
            let context = format!("{} {storage}", case.id);
            let result = qmr_with_options(
                a,
                &case.rhs,
                case.initial.as_deref(),
                QmrOptions {
                    iterative: IterativeSolveOptions {
                        tol: case.rtol,
                        max_iter: Some(case.max_iter),
                        ..IterativeSolveOptions::default()
                    },
                    atol: case.atol,
                    left_preconditioner: left,
                    right_preconditioner: right,
                },
            )
            .unwrap();
            assert_close(&result.solution, &expected_x, 2e-10, &context);
            assert_eq!(
                result.converged,
                info == 0 || final_step_solution,
                "{context}: {result:?}, oracle={expected}"
            );
            assert_eq!(
                result.iterations,
                expected["iterations"].as_u64().unwrap() as usize,
                "{context}: completed updates"
            );
            let residual: Vec<f64> = case
                .rhs
                .iter()
                .zip(product(&case.matrix, &result.solution))
                .map(|(&b, ax)| b - ax)
                .collect();
            let actual_norm = norm(&residual);
            if result.converged {
                assert!(
                    actual_norm <= tolerance,
                    "{context}: false success {actual_norm:e}"
                );
            }
            let relative = if rhs_norm == 0.0 {
                0.0
            } else {
                actual_norm / rhs_norm
            };
            assert!(
                (result.residual_norm - relative).abs() <= 5e-14 * (1.0 + relative),
                "{context}: reported residual={}, actual={relative}",
                result.residual_norm
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 64);
    eprintln!("QMR: {compared} CSR/matrix-free cases compared with SciPy 1.17.1");
}
