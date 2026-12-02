#![forbid(unsafe_code)]
//! Configurable GMRES: restart stagnation, absolute stopping, and live SciPy.
//! Set FSCI_REQUIRE_SCIPY_ORACLE=1 and SCIPY_PYTHON to require the pinned oracle.

use std::io::Write;
use std::process::{Command, Stdio};

use fsci_sparse::{
    CooMatrix, DenseLinearOperator, FormatConvertible, FunctionOperator, GmresOptions,
    IterativeSolveOptions, LinearOperator, Shape2D, SparseError, gmres,
    gmres_preconditioned_with_options, gmres_with_options,
};
use serde_json::{Value, json};

fn product(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
        .collect()
}

fn cycle_matrix(n: usize) -> Vec<Vec<f64>> {
    let mut a = vec![vec![0.0; n]; n];
    for (i, row) in a.iter_mut().enumerate() {
        row[(i + n - 1) % n] = 1.0;
    }
    a
}

#[test]
fn increasing_restart_resolves_stagnation_for_a_matrix_free_system() {
    // Each Krylov direction is a distinct coordinate vector. Until all 24
    // directions are present the residual remains exactly one, so GMRES(20)
    // cannot progress regardless of how many times it restarts.
    let n = 24;
    let a = FunctionOperator::new(Shape2D::new(n, n), move |x| {
        Ok((0..n).map(|i| x[(i + n - 1) % n]).collect())
    });
    let mut b = vec![0.0; n];
    b[0] = 1.0;
    let stalled = gmres(
        &a,
        &b,
        None,
        IterativeSolveOptions {
            max_iter: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!stalled.converged);
    assert_eq!(stalled.iterations, 40);
    assert_eq!(stalled.residual_norm, 1.0);

    for restart in [24, 100] {
        let options = GmresOptions {
            restart: Some(restart),
            max_cycles: Some(1),
            rtol: 1e-12,
            ..Default::default()
        };
        for result in [
            gmres_with_options(&a, &b, options).unwrap(),
            gmres_preconditioned_with_options(&a, &b, |r| Ok(r.to_vec()), options).unwrap(),
        ] {
            assert!(result.converged, "{result:?}");
            assert_eq!(result.iterations, n);
            assert_eq!(result.residual_norm, 0.0);
            assert_eq!(result.solution[n - 1], 1.0);
            assert!(result.solution[..n - 1].iter().all(|x| *x == 0.0));
        }
    }
}

#[test]
fn absolute_tolerance_and_budgets_use_the_true_initial_residual() {
    let identity = DenseLinearOperator::from_rows(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
    for scale in [1e-200_f64, 1.0, 1e200] {
        let b = [3.0 * scale, 4.0 * scale];
        for atol in [4.0 * scale, 6.0 * scale] {
            let options = GmresOptions {
                rtol: 0.0,
                atol,
                max_cycles: Some(0),
                ..Default::default()
            };
            let plain = gmres_with_options(&identity, &b, options).unwrap();
            let left = gmres_preconditioned_with_options(
                &identity,
                &b,
                |_| panic!("a zero cycle budget must not apply the preconditioner"),
                options,
            )
            .unwrap();
            assert_eq!(plain, left);
            assert_eq!(plain.converged, atol > 5.0 * scale);
            assert_eq!(plain.iterations, 0);
            assert_eq!(plain.solution, vec![0.0; 2]);
            assert_eq!(plain.residual_norm, 1.0);
        }
    }
    let start = [2.0, 2.0];
    let accepted = gmres_with_options(
        &identity,
        &[1.0, 2.0],
        GmresOptions {
            rtol: 0.0,
            atol: 1.0,
            x0: Some(&start),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(accepted.converged);
    assert_eq!(accepted.iterations, 0);
    assert_eq!(accepted.solution, start);

    let zero = gmres_with_options(
        &identity,
        &[0.0; 2],
        GmresOptions {
            rtol: 0.0,
            x0: Some(&start),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(zero.converged);
    assert_eq!(zero.solution, vec![0.0; 2]);
    assert_eq!(zero.residual_norm, 0.0);
}

#[test]
fn a_singular_or_scaled_preconditioner_cannot_certify_a_wrong_solution() {
    let a = DenseLinearOperator::from_rows(&[vec![2.0, 0.0], vec![0.0, 3.0]]).unwrap();
    for scale in [1e-200_f64, 1.0, 1e200] {
        let b = [2.0 * scale, 3.0 * scale];
        let result = gmres_preconditioned_with_options(
            &a,
            &b,
            |_| Ok(vec![0.0; 2]),
            GmresOptions {
                rtol: 1e-12,
                atol: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!result.converged);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.residual_norm, 1.0);
    }
    for scale in [1e-100_f64, 1.0, 1e100] {
        let result = gmres_preconditioned_with_options(
            &a,
            &[2.0, 3.0],
            |r| Ok(vec![scale * r[0] / 2.0, scale * r[1] / 3.0]),
            GmresOptions {
                rtol: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(result.converged, "{result:?}");
        assert!(result.solution.iter().all(|x| (x - 1.0).abs() < 1e-12));
        assert!(result.residual_norm < 1e-12);
    }
}

#[test]
fn gmres_options_validate_controls_guesses_and_user_products() {
    let a = DenseLinearOperator::from_rows(&[vec![1.0]]).unwrap();
    for invalid in [-1.0, f64::NAN, f64::INFINITY] {
        for options in [
            GmresOptions {
                rtol: invalid,
                ..Default::default()
            },
            GmresOptions {
                atol: invalid,
                ..Default::default()
            },
        ] {
            assert!(gmres_with_options(&a, &[1.0], options).is_err());
        }
    }
    assert!(
        gmres_with_options(
            &a,
            &[1.0],
            GmresOptions {
                restart: Some(0),
                ..Default::default()
            },
        )
        .is_err()
    );
    for initial in [&[f64::NAN][..], &[1.0, 2.0][..]] {
        for check_finite in [true, false] {
            assert!(
                gmres_with_options(
                    &a,
                    &[0.0],
                    GmresOptions {
                        check_finite,
                        x0: Some(initial),
                        ..Default::default()
                    },
                )
                .is_err()
            );
        }
    }
    for bad_output in [vec![], vec![f64::NAN]] {
        assert!(
            gmres_preconditioned_with_options(
                &a,
                &[1.0],
                |_| Ok(bad_output.clone()),
                Default::default(),
            )
            .is_err()
        );
    }
    let failure = SparseError::InvalidArgument {
        message: "operator failure".into(),
    };
    let failing = FunctionOperator::new(Shape2D::new(1, 1), |_| Err(failure.clone()));
    assert_eq!(
        gmres_with_options(&failing, &[1.0], Default::default()).unwrap_err(),
        failure
    );
}

#[derive(Clone)]
struct Case {
    id: &'static str,
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    x0: Option<Vec<f64>>,
    rtol: f64,
    atol: f64,
    restart: usize,
    max_cycles: usize,
    inverse_diagonal: Option<Vec<f64>>,
}

fn cases() -> Vec<Case> {
    let base = Case {
        id: "nonsymmetric",
        a: vec![
            vec![4.0, 1.0, 0.0],
            vec![0.0, 3.0, 1.0],
            vec![1.0, 0.0, 2.0],
        ],
        b: vec![1.0, 2.0, 3.0],
        x0: None,
        rtol: 1e-10,
        atol: 0.0,
        restart: 3,
        max_cycles: 40,
        inverse_diagonal: None,
    };
    let mut cases = vec![base.clone()];
    let mut short = base.clone();
    short.id = "multiple_restart_cycles";
    short.restart = 2;
    cases.push(short.clone());
    short.id = "one_restart_cycle_budget";
    short.max_cycles = 1;
    cases.push(short);
    let mut warm = base.clone();
    warm.id = "warm_start";
    warm.x0 = Some(vec![0.1, 0.2, 0.3]);
    cases.push(warm);
    for (id, restart) in [("cyclic_stagnation", 20), ("cyclic_full_space", 24)] {
        let mut cyclic = base.clone();
        cyclic.id = id;
        cyclic.a = cycle_matrix(24);
        cyclic.b = vec![0.0; 24];
        cyclic.b[0] = 1.0;
        cyclic.restart = restart;
        cyclic.max_cycles = 2;
        cases.push(cyclic);
    }
    let mut absolute = base.clone();
    absolute.id = "absolute_initial_exit";
    absolute.b = vec![1e-12, 2e-12, 3e-12];
    absolute.rtol = 0.0;
    absolute.atol = 4e-12;
    cases.push(absolute);
    let mut absolute_solve = base.clone();
    absolute_solve.id = "absolute_solve";
    absolute_solve.rtol = 0.0;
    absolute_solve.atol = 1e-10;
    absolute_solve.restart = 2;
    cases.push(absolute_solve);
    let mut zero = base.clone();
    zero.id = "zero_rhs_nonzero_start";
    zero.b.fill(0.0);
    zero.x0 = Some(vec![2.0, -3.0, 4.0]);
    cases.push(zero);
    for (id, scale) in [
        ("left_preconditioned", 1.0),
        ("small_preconditioner", 1e-100),
        ("large_preconditioner", 1e100),
    ] {
        let mut left = base.clone();
        left.id = id;
        left.inverse_diagonal = Some(vec![scale / 4.0, scale / 3.0, scale / 2.0]);
        left.restart = 2;
        cases.push(left);
    }
    cases
}

fn oracle(cases: &[Case]) -> Option<Value> {
    let required = std::env::var_os("FSCI_REQUIRE_SCIPY_ORACLE").is_some();
    let python = std::env::var("SCIPY_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let script = r#"
import json, sys
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
assert scipy.__version__ == '1.17.1', scipy.__version__
assert np.__version__ == '2.4.3', np.__version__
out = []
for c in json.load(sys.stdin):
    a = csr_matrix(c['a'])
    b = np.asarray(c['b'], dtype=float)
    diagonal = c['inverse_diagonal']
    m = None if diagonal is None else LinearOperator(a.shape, matvec=lambda x: np.asarray(diagonal)*x, dtype=float)
    steps = []
    x, info = gmres(a, b, x0=c['x0'], M=m, rtol=c['rtol'], atol=c['atol'],
                    restart=c['restart'], maxiter=c['max_cycles'],
                    callback=lambda r: steps.append(r), callback_type='pr_norm')
    normb = np.linalg.norm(b)
    residual = np.linalg.norm(b-a@x) / normb if normb else 0.0
    assert np.isfinite(x).all() and np.isfinite(residual), c['id']
    out.append(dict(id=c['id'], x=x.tolist(), converged=info == 0,
                    iterations=len(steps), residual=float(residual)))
print(json.dumps(out, allow_nan=False))
"#;
    let spawned = Command::new(&python)
        .args(["-c", script])
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) => {
            assert!(!required, "required SciPy oracle could not start: {error}");
            eprintln!("optional SciPy GMRES oracle unavailable: {error}");
            return None;
        }
    };
    let query: Vec<Value> = cases
        .iter()
        .map(|c| {
            json!({
                "id": c.id, "a": c.a, "b": c.b, "x0": c.x0,
                "rtol": c.rtol, "atol": c.atol, "restart": c.restart,
                "max_cycles": c.max_cycles, "inverse_diagonal": c.inverse_diagonal,
            })
        })
        .collect();
    let write = child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&query).unwrap());
    let output = child.wait_with_output().expect("wait for GMRES oracle");
    if !output.status.success() || write.is_err() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !required,
            "required SciPy GMRES oracle failed: {stderr}; input={write:?}"
        );
        eprintln!("optional SciPy GMRES oracle unavailable: {stderr}");
        return None;
    }
    Some(serde_json::from_slice(&output.stdout).expect("valid GMRES oracle JSON"))
}

#[test]
fn gmres_restart_and_tolerances_match_scipy_across_operator_representations() {
    let cases = cases();
    let Some(expected) = oracle(&cases) else {
        return;
    };
    let expected = expected.as_array().unwrap();
    assert_eq!(expected.len(), cases.len());
    let mut compared = 0;
    for (case, expected) in cases.iter().zip(expected) {
        assert_eq!(expected["id"].as_str(), Some(case.id));
        let n = case.b.len();
        let mut data = Vec::new();
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        for (i, row) in case.a.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    data.push(value);
                    rows.push(i);
                    columns.push(j);
                }
            }
        }
        let csr = CooMatrix::from_triplets(Shape2D::new(n, n), data, rows, columns, true)
            .unwrap()
            .to_csr()
            .unwrap();
        let dense = DenseLinearOperator::from_rows(&case.a).unwrap();
        let operator = FunctionOperator::new(Shape2D::new(n, n), |x| Ok(product(&case.a, x)));
        for (storage, a) in [
            ("dense", &dense as &dyn LinearOperator),
            ("csr", &csr as &dyn LinearOperator),
            ("operator", &operator as &dyn LinearOperator),
        ] {
            let options = GmresOptions {
                rtol: case.rtol,
                atol: case.atol,
                restart: Some(case.restart),
                max_cycles: Some(case.max_cycles),
                x0: case.x0.as_deref(),
                ..Default::default()
            };
            let actual = match &case.inverse_diagonal {
                Some(diagonal) => gmres_preconditioned_with_options(
                    a,
                    &case.b,
                    |r| Ok(r.iter().zip(diagonal).map(|(r, d)| r * d).collect()),
                    options,
                ),
                None => gmres_with_options(a, &case.b, options),
            }
            .unwrap_or_else(|error| panic!("{}/{storage}: {error}", case.id));
            assert_eq!(
                actual.converged,
                expected["converged"].as_bool().unwrap(),
                "{}/{storage}",
                case.id
            );
            assert_eq!(
                actual.iterations,
                expected["iterations"].as_u64().unwrap() as usize,
                "{}/{storage}",
                case.id
            );
            for (&actual_x, expected_x) in actual
                .solution
                .iter()
                .zip(expected["x"].as_array().unwrap())
            {
                let expected_x = expected_x.as_f64().unwrap();
                assert!(
                    (actual_x - expected_x).abs() <= 2e-10 * expected_x.abs().max(1.0),
                    "{}/{storage}: x {actual_x:e} vs {expected_x:e}",
                    case.id
                );
            }
            let residual = expected["residual"].as_f64().unwrap();
            assert!(
                (actual.residual_norm - residual).abs() <= 2e-12 + 2e-10 * residual,
                "{}/{storage}: residual {} vs {residual}",
                case.id,
                actual.residual_norm
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 36);
    eprintln!("GMRES compared {compared} operator/case pairs against SciPy 1.17.1 / NumPy 2.4.3");
}
