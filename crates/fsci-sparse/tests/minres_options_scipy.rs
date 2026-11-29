#![forbid(unsafe_code)]
//! Preconditioned and shifted MINRES compared with pinned, live SciPy.
//!
//! The solution and actual unpreconditioned residual are checked for CSR and
//! matrix-free inputs. SciPy's stop is a backward-error test, whereas fsci's
//! established contract is relative residual, so iteration counts need not agree.
//! For nonzero shifted warm starts, the oracle passes A-shift*I explicitly:
//! SciPy 1.17.1's shift argument is omitted from its initial b-A*x0 residual.
//! Extreme right-hand sides are normalized only for the SciPy reference solve
//! and its solution is rescaled. A raw large-RHS negative control records the
//! pinned oracle's false success; fsci always solves the original inputs.

use std::io::Write;
use std::process::{Command, Stdio};

use fsci_sparse::{
    CooMatrix, DenseLinearOperator, FormatConvertible, FunctionOperator, IterativeSolveOptions,
    LinearOperator, MinresOptions, Shape2D, minres_with_options,
};
use serde_json::{Value, json};

struct Case {
    id: &'static str,
    matrix: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    inverse: Option<Vec<Vec<f64>>>,
    initial: Option<Vec<f64>>,
    shift: f64,
    max_iter: usize,
}

fn product(matrix: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    matrix
        .iter()
        .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
        .collect()
}

fn diagonal(values: &[f64]) -> Vec<Vec<f64>> {
    let mut matrix = vec![vec![0.0; values.len()]; values.len()];
    for (i, &value) in values.iter().enumerate() {
        matrix[i][i] = value;
    }
    matrix
}

fn tridiagonal(id: &'static str, n: usize, scale: f64) -> Case {
    let mut matrix = diagonal(&vec![3.0; n]);
    for i in 1..n {
        matrix[i - 1][i] = -0.75;
        matrix[i][i - 1] = -0.75;
    }
    let expected: Vec<f64> = (0..n).map(|i| (0.3 * i as f64).cos() * scale).collect();
    let rhs = product(&matrix, &expected);
    Case {
        id,
        matrix,
        rhs,
        inverse: Some(diagonal(&vec![1.0 / 3.0; n])),
        initial: None,
        shift: 0.0,
        max_iter: n * 10,
    }
}

fn cases() -> Vec<Case> {
    let mut cases = vec![
        tridiagonal("spd", 9, 1.0),
        tridiagonal("small_rhs", 9, 1e-100),
        tridiagonal("large_rhs", 9, 1e100),
    ];
    let mut indefinite = tridiagonal("indefinite", 12, 1.0);
    for i in 0..12 {
        indefinite.matrix[i][i] *= if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    indefinite.rhs = product(&indefinite.matrix, &vec![1.0; 12]);
    cases.push(indefinite);

    let mut shifted = tridiagonal("shifted", 8, 1.0);
    shifted.shift = 3.25;
    cases.push(shifted);

    for (id, initial) in [
        ("shifted_warm_start", vec![1.0, 2.0, -3.0]),
        ("shifted_exact_start", vec![2.0, -1.0, 3.0]),
    ] {
        cases.push(Case {
            id,
            matrix: diagonal(&[2.0, 4.0, 6.0]),
            rhs: vec![-2.0, -1.0, 9.0],
            inverse: Some(diagonal(&[1.0, 1.0, 1.0 / 3.0])),
            initial: Some(initial),
            shift: 3.0,
            max_iter: 30,
        });
    }

    let values = [1e-8_f64, -1e-4, 1.0, -1e4, 1e8];
    let inverse: Vec<f64> = values.iter().map(|value| value.abs().recip()).collect();
    cases.push(Case {
        id: "graded_indefinite",
        matrix: diagonal(&values),
        rhs: values.to_vec(),
        inverse: Some(diagonal(&inverse)),
        initial: None,
        shift: 0.0,
        max_iter: 50,
    });

    let matrix = vec![
        vec![2.0, 0.0, 0.0, 1.0, 0.0],
        vec![0.0, 3.0, 0.0, 1.0, 1.0],
        vec![0.0, 0.0, 4.0, 0.0, 1.0],
        vec![1.0, 1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 1.0, 0.0, 0.0],
    ];
    let mut inverse = diagonal(&[0.5, 1.0 / 3.0, 0.25, 1.0, 1.0]);
    inverse[0][1] = 0.05;
    inverse[1][0] = 0.05;
    cases.push(Case {
        id: "saddle_point_block_preconditioner",
        rhs: product(&matrix, &[1.0, -2.0, 3.0, 4.0, -5.0]),
        matrix,
        inverse: Some(inverse),
        initial: None,
        shift: 0.0,
        max_iter: 50,
    });

    let mut budget = tridiagonal("iteration_budget", 9, 1.0);
    budget.max_iter = 1;
    cases.push(budget);
    let mut zero = tridiagonal("zero_rhs", 4, 1.0);
    zero.rhs.fill(0.0);
    cases.push(zero);
    let mut unpreconditioned = tridiagonal("identity_preconditioner_default", 7, 1.0);
    unpreconditioned.inverse = None;
    cases.push(unpreconditioned);
    cases
}

fn oracle(cases: &[Case]) -> Option<Value> {
    let script = r#"
import json
import sys
import numpy as np
import scipy
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import minres
assert scipy.__version__ == "1.17.1", scipy.__version__
assert np.__version__ == "2.4.3", np.__version__
out = []
for case in json.load(sys.stdin):
    a = csr_matrix(case["a"])
    b = np.asarray(case["b"], dtype=float)
    m = None if case["m"] is None else csr_matrix(case["m"])
    x0 = None if case["x0"] is None else np.asarray(case["x0"], dtype=float)
    shift = case["shift"]
    shifted = a - shift*eye(a.shape[0], format="csr")
    # SciPy's b-A*x0 initialization does not account for shift. Supply the
    # actual shifted operator for this combination so the oracle solves the
    # requested equation, while zero-start cases exercise its shift argument.
    oracle_a, oracle_shift = (a, shift) if x0 is None else (shifted, 0.0)
    # At extreme RHS scales the pinned SciPy implementation can report info=0
    # with a large true residual. Homogeneity permits a normalized reference
    # solve followed by solution rescaling. Keep the raw failure observable.
    rhs_scale = float(np.max(np.abs(b))) if b.size else 0.0
    scale = rhs_scale if rhs_scale > 1e50 or 0.0 < rhs_scale < 1e-50 else 1.0
    raw_scale_control = None
    if case["id"] == "large_rhs":
        raw_x, raw_info = minres(oracle_a, b, x0=x0, shift=oracle_shift, M=m,
                                rtol=1e-12, maxiter=case["maxiter"])
        raw_scale_control = {"info": int(raw_info),
            "residual": float(np.linalg.norm(b-shifted@raw_x)/np.linalg.norm(b))}
    steps = []
    oracle_x0 = None if x0 is None else x0/scale
    x, info = minres(oracle_a, b/scale, x0=oracle_x0, shift=oracle_shift, M=m,
                     rtol=1e-12, maxiter=case["maxiter"],
                     callback=lambda x: steps.append(1))
    x *= scale
    assert np.isfinite(x).all(), case["id"]
    norm_b = np.linalg.norm(b)
    residual = 0.0 if norm_b == 0 else np.linalg.norm(b-shifted@x)/norm_b
    out.append({"id": case["id"], "x": x.tolist(), "info": int(info),
                "iterations": len(steps), "residual": float(residual),
                "raw_scale_control": raw_scale_control, "oracle_rhs_scale": scale})
print(json.dumps(out, allow_nan=False))
"#;
    let required = std::env::var_os("FSCI_REQUIRE_SCIPY_ORACLE").is_some();
    let python = std::env::var("SCIPY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let spawned = Command::new(python)
        .arg("-c")
        .arg(script)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            assert!(
                !required,
                "required SciPy MINRES oracle failed to start: {error}"
            );
            eprintln!("skipping optional SciPy MINRES oracle: {error}");
            return None;
        }
    };
    let query: Vec<Value> = cases
        .iter()
        .map(|case| {
            json!({"id": case.id, "a": case.matrix, "b": case.rhs, "m": case.inverse,
                   "x0": case.initial, "shift": case.shift, "maxiter": case.max_iter})
        })
        .collect();
    let input = serde_json::to_vec(&query).expect("serialize MINRES cases");
    let written = child.stdin.take().unwrap().write_all(&input);
    let output = child.wait_with_output().expect("wait for MINRES oracle");
    if !output.status.success() || written.is_err() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !required,
            "required SciPy MINRES oracle failed: {stderr}; input={written:?}"
        );
        eprintln!("skipping optional SciPy MINRES oracle: {stderr}");
        return None;
    }
    Some(serde_json::from_slice(&output.stdout).expect("parse MINRES oracle"))
}

#[test]
fn minres_preconditioning_and_shifts_match_live_scipy() {
    let cases = cases();
    let Some(expected) = oracle(&cases) else {
        return;
    };
    let expected = expected.as_array().unwrap();
    assert_eq!(expected.len(), cases.len());
    let mut compared = 0;
    let mut raw_scale_controls = 0;
    for (case, expected) in cases.iter().zip(expected) {
        assert_eq!(expected["id"].as_str(), Some(case.id));
        if case.id == "large_rhs" {
            let control = &expected["raw_scale_control"];
            assert_eq!(control["info"].as_i64(), Some(0));
            let raw_residual = control["residual"].as_f64().unwrap();
            assert!(
                raw_residual > 1e-3,
                "pinned SciPy raw-scale negative control: {control}"
            );
            assert!(expected["oracle_rhs_scale"].as_f64().unwrap() > 1e50);
            eprintln!(
                "large_rhs pinned SciPy raw-scale false-success negative control: residual={raw_residual:e}"
            );
            raw_scale_controls += 1;
        }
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
        let operator = FunctionOperator::new(Shape2D::new(n, n), |x| Ok(product(&case.matrix, x)));
        let m = case
            .inverse
            .as_ref()
            .map(|rows| DenseLinearOperator::from_rows(rows).unwrap());
        let matrix_free_m = case
            .inverse
            .as_ref()
            .map(|rows| FunctionOperator::new(Shape2D::new(n, n), move |x| Ok(product(rows, x))));
        let expected_x: Vec<f64> = expected["x"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert_eq!(expected_x.len(), n);
        let scale = expected_x
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max);
        for (storage, a, m) in [
            (
                "csr",
                &a as &dyn LinearOperator,
                m.as_ref().map(|m| m as &dyn LinearOperator),
            ),
            (
                "matrix_free",
                &operator as &dyn LinearOperator,
                matrix_free_m.as_ref().map(|m| m as &dyn LinearOperator),
            ),
        ] {
            let result = minres_with_options(
                a,
                &case.rhs,
                case.initial.as_deref(),
                MinresOptions {
                    iterative: IterativeSolveOptions {
                        tol: 1e-12,
                        max_iter: Some(case.max_iter),
                        ..IterativeSolveOptions::default()
                    },
                    shift: case.shift,
                    preconditioner: m,
                    check_symmetry: false,
                },
            )
            .unwrap();
            let image = product(&case.matrix, &result.solution);
            let actual_norm = case
                .rhs
                .iter()
                .zip(&image)
                .zip(&result.solution)
                .map(|((&b, &ax), &x)| b - ax + case.shift * x)
                .fold(0.0_f64, f64::hypot);
            let rhs_norm = case.rhs.iter().copied().fold(0.0_f64, f64::hypot);
            let actual_residual = if rhs_norm == 0.0 {
                actual_norm
            } else {
                actual_norm / rhs_norm
            };
            assert!(
                actual_residual.is_finite(),
                "{} {storage}: nonfinite true residual",
                case.id
            );
            assert!(
                (actual_residual - result.residual_norm).abs() <= 5e-14,
                "{} {storage}: reported={}, actual={actual_residual:e}",
                case.id,
                result.residual_norm
            );
            assert_eq!(
                result.converged,
                expected["info"].as_i64() == Some(0),
                "{} {storage}: {result:?}",
                case.id
            );
            let error = result
                .solution
                .iter()
                .zip(&expected_x)
                .map(|(a, b)| {
                    if scale == 0.0 {
                        (a - b).abs()
                    } else {
                        ((a - b) / scale).abs()
                    }
                })
                .fold(0.0, f64::max);
            // These small systems have conditioned preconditioned spectra;
            // allow 1e-9 for different Lanczos reductions and stop tests, and
            // independently require fsci's advertised 1e-12 residual bound.
            assert!(
                error <= 1e-9,
                "{} {storage}: solution error={error:e}",
                case.id
            );
            if result.converged {
                assert!(result.residual_norm <= 1e-12, "{} {result:?}", case.id);
                assert!(
                    actual_residual <= 1e-12,
                    "{} {storage}: actual residual={actual_residual:e}",
                    case.id
                );
            }
            if case.id == "shifted_exact_start" {
                assert_eq!(result.iterations, 0);
            }
            if case.id == "graded_indefinite" {
                assert!(result.iterations <= 3);
            }
            eprintln!(
                "{} {storage}: max_relative_error={error:e}, residual={:e}, iterations={} (SciPy {})",
                case.id, result.residual_norm, result.iterations, expected["iterations"]
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 24);
    assert_eq!(raw_scale_controls, 1);
    eprintln!("MINRES live SciPy comparisons: {compared}");
}
