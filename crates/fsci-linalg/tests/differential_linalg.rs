//! Differential oracle, metamorphic relation, and adversarial tests
//! for fsci-linalg operations (bd-3jh.13.6).
//!
//! Oracle values are hand-computed, derived from matrix algebra identities,
//! or compared with a live SciPy installation when available.

use fsci_linalg::{
    InvOptions, LstsqOptions, PinvOptions, SolveOptions, TriangularSolveOptions, det, inv, lstsq,
    pinv, solve, solve_banded, solve_continuous_are, solve_discrete_are, solve_triangular,
};
use fsci_runtime::RuntimeMode;

const ATOL: f64 = 1e-10;
const RTOL: f64 = 1e-10;

fn assert_close(actual: f64, expected: f64) {
    let tol = ATOL + RTOL * expected.abs();
    assert!(
        (actual - expected).abs() <= tol,
        "assert_close: actual={actual} expected={expected} diff={} tol={tol}",
        (actual - expected).abs()
    );
}

fn assert_vec_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let tol = ATOL + RTOL * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "[{i}]: actual={a} expected={e} diff={} tol={tol}",
            (a - e).abs()
        );
    }
}

fn assert_mat_close(actual: &[Vec<f64>], expected: &[Vec<f64>]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (ar, er)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(ar.len(), er.len(), "row {i} length mismatch");
        for (j, (a, e)) in ar.iter().zip(er.iter()).enumerate() {
            let tol = ATOL + RTOL * e.abs();
            assert!(
                (a - e).abs() <= tol,
                "[{i},{j}]: actual={a} expected={e} diff={}",
                (a - e).abs()
            );
        }
    }
}

/// Matrix-vector multiply: A @ x.
fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x.iter()).map(|(a, b)| a * b).sum())
        .collect()
}

/// Matrix-matrix multiply: A @ B.
fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b[0].len();
    let k = b.len();
    let mut c = vec![vec![0.0; m]; n];
    for i in 0..n {
        for j in 0..m {
            for p in 0..k {
                c[i][j] += a[i][p] * b[p][j];
            }
        }
    }
    c
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; n];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn vec_add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

#[test]
fn care_selects_the_stabilizing_zero_state_cost_branch() {
    // Q = 0 admits X = 0 even for unstable A; the stabilizing scalar answer is 2a.
    for (a, expected) in [(2.0, 4.0), (-2.0, 0.0)] {
        let x = solve_continuous_are(
            &[vec![a]],
            &[vec![1.0]],
            &[vec![0.0]],
            &[vec![1.0]],
            Default::default(),
        )
        .unwrap()[0][0];
        assert_close(x, expected);
        assert!(a - x < 0.0);
    }

    // A complex-conjugate pair shifts from 1.25 ± 0.875i to −1.25 ± 0.875i.
    let x = solve_continuous_are(
        &[vec![1.25, -0.875], vec![0.875, 1.25]],
        &identity(2),
        &[vec![0.0; 2], vec![0.0; 2]],
        &identity(2),
        Default::default(),
    )
    .unwrap();
    assert_mat_close(&x, &[vec![2.5, 0.0], vec![0.0, 2.5]]);
}

#[test]
fn care_handles_mixed_modes_and_rejects_an_unstabilizable_system() {
    let x = solve_continuous_are(
        &[vec![2.0, 0.0], vec![0.0, -1.0]],
        &[vec![1.0], vec![0.0]],
        &[vec![0.0, 0.0], vec![0.0, 2.0]],
        &[vec![1.0]],
        Default::default(),
    )
    .unwrap();
    assert_mat_close(&x, &[vec![4.0, 0.0], vec![0.0, 1.0]]);

    assert!(
        solve_continuous_are(
            &[vec![2.0]],
            &[vec![0.0]],
            &[vec![0.0]],
            &[vec![1.0]],
            Default::default(),
        )
        .is_err()
    );
}

#[test]
fn dare_selects_the_stabilizing_zero_state_cost_branch() {
    // Both zero and a² − 1 solve the scalar equation. Only one stabilizes a given a.
    for (a, expected) in [(2.0, 3.0), (1.01, 0.0201), (0.5, 0.0)] {
        let x = solve_discrete_are(
            &[vec![a]],
            &[vec![1.0]],
            &[vec![0.0]],
            &[vec![1.0]],
            Default::default(),
        )
        .unwrap()[0][0];
        assert_close(x, expected);
        assert!((a / (1.0 + x)).abs() < 1.0);
    }
    // An unpenalized unstable complex-conjugate pair must move as one block.
    let x = solve_discrete_are(
        &[vec![1.25, -0.875], vec![0.875, 1.25]],
        &identity(2),
        &[vec![0.0; 2], vec![0.0; 2]],
        &identity(2),
        Default::default(),
    )
    .unwrap();
    assert_mat_close(&x, &[vec![1.328125, 0.0], vec![0.0, 1.328125]]);
}

#[test]
fn dare_accepts_singular_input_cost_when_feedback_is_well_defined() {
    // SciPy 1.17.1, both input channels active but only the second penalized.
    let x = solve_discrete_are(
        &[vec![0.8, 0.3], vec![-0.1, 0.6]],
        &identity(2),
        &[vec![1.0, 0.2], vec![0.2, 2.0]],
        &[vec![0.0, 0.0], vec![0.0, 1.0]],
        Default::default(),
    )
    .unwrap();
    assert_mat_close(
        &x,
        &[
            vec![1.0068976164143055, 0.1586143015141654],
            vec![0.1586143015141654, 2.248314190915009],
        ],
    );
}

#[test]
fn dare_rejects_uncontrollable_unstable_modes() {
    for q in [0.0, 1.0] {
        assert!(
            solve_discrete_are(
                &[vec![2.0]],
                &[vec![0.0]],
                &[vec![q]],
                &[vec![1.0]],
                Default::default(),
            )
            .is_err()
        );
    }
}

// ═══════════════════════════════════════════════════════════════════
// §1  Differential Oracle Tests (>=15)
// ═══════════════════════════════════════════════════════════════════

// D1: solve 2x2 general
#[test]
fn diff_solve_2x2() {
    // A = [[2, 1], [1, 3]], b = [5, 7]
    // Solution: x = [8/5, 9/5] = [1.6, 1.8]
    let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
    let b = vec![5.0, 7.0];
    let result = solve(&a, &b, SolveOptions::default()).unwrap();
    assert_vec_close(&result.x, &[1.6, 1.8]);
}

// D2: solve 3x3 general
#[test]
fn diff_solve_3x3() {
    // A = [[1,0,0],[0,2,0],[0,0,3]], b = [1,4,9] → x = [1,2,3]
    let a = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 2.0, 0.0],
        vec![0.0, 0.0, 3.0],
    ];
    let b = vec![1.0, 4.0, 9.0];
    let result = solve(&a, &b, SolveOptions::default()).unwrap();
    assert_vec_close(&result.x, &[1.0, 2.0, 3.0]);
}

// D3: solve_triangular lower 3x3
#[test]
fn diff_solve_triangular_lower_3x3() {
    // L = [[2,0,0],[1,3,0],[4,2,5]], x = [1,2,2]
    // b = L @ x = [2, 1+6, 4+4+10] = [2, 7, 18]
    let a = vec![
        vec![2.0, 0.0, 0.0],
        vec![1.0, 3.0, 0.0],
        vec![4.0, 2.0, 5.0],
    ];
    let b = vec![2.0, 7.0, 18.0];
    let opts = TriangularSolveOptions {
        lower: true,
        ..Default::default()
    };
    let result = solve_triangular(&a, &b, opts).unwrap();
    assert_vec_close(&result.x, &[1.0, 2.0, 2.0]);
}

// D4: solve_triangular upper 3x3
#[test]
fn diff_solve_triangular_upper_3x3() {
    // U = [[2,1,3],[0,4,2],[0,0,5]], b = [17,14,10] → x = [1,1,2]
    let a = vec![
        vec![2.0, 1.0, 3.0],
        vec![0.0, 4.0, 2.0],
        vec![0.0, 0.0, 5.0],
    ];
    let _b = [17.0, 14.0, 10.0];
    // Verify: U @ [1,1,2] = [2+1+6, 0+4+4, 0+0+10] = [9,8,10]... let me recompute
    // Actually: U @ [1,1,2] = [2*1+1*1+3*2, 0*1+4*1+2*2, 0*1+0*1+5*2] = [9,8,10]
    // So b should be [9,8,10]
    let b = vec![9.0, 8.0, 10.0];
    let opts = TriangularSolveOptions {
        lower: false,
        ..Default::default()
    };
    let result = solve_triangular(&a, &b, opts).unwrap();
    assert_vec_close(&result.x, &[1.0, 1.0, 2.0]);
}

// D5: solve_banded tridiagonal 4x4
#[test]
fn diff_solve_banded_tridiag() {
    // Tridiagonal: diag=[4,4,4,4], off-diag=[-1,-1,-1]
    // Dense: [[4,-1,0,0],[-1,4,-1,0],[0,-1,4,-1],[0,0,-1,4]]
    // b = [3,2,2,3] → x = [1,1,1,1] (verify: [4-1,  -1+4-1,  -1+4-1,  -1+4] = [3,2,2,3])
    let ab = vec![
        vec![0.0, -1.0, -1.0, -1.0], // upper diagonal
        vec![4.0, 4.0, 4.0, 4.0],    // main diagonal
        vec![-1.0, -1.0, -1.0, 0.0], // lower diagonal
    ];
    let b = vec![3.0, 2.0, 2.0, 3.0];
    let result = solve_banded((1, 1), &ab, &b, SolveOptions::default()).unwrap();
    assert_vec_close(&result.x, &[1.0, 1.0, 1.0, 1.0]);
}

// D6: inv 2x2
#[test]
fn diff_inv_2x2() {
    // A = [[4, 7], [2, 6]], det=10, inv = 1/10 * [[6,-7],[-2,4]]
    let a = vec![vec![4.0, 7.0], vec![2.0, 6.0]];
    let result = inv(&a, InvOptions::default()).unwrap();
    assert_mat_close(&result.inverse, &[vec![0.6, -0.7], vec![-0.2, 0.4]]);
}

// D7: inv 3x3 diagonal
#[test]
fn diff_inv_3x3_diag() {
    let a = vec![
        vec![2.0, 0.0, 0.0],
        vec![0.0, 4.0, 0.0],
        vec![0.0, 0.0, 5.0],
    ];
    let result = inv(&a, InvOptions::default()).unwrap();
    assert_mat_close(
        &result.inverse,
        &[
            vec![0.5, 0.0, 0.0],
            vec![0.0, 0.25, 0.0],
            vec![0.0, 0.0, 0.2],
        ],
    );
}

// D8: det 2x2
#[test]
fn diff_det_2x2() {
    // det([[3, 8], [4, 6]]) = 3*6 - 8*4 = 18 - 32 = -14
    let a = vec![vec![3.0, 8.0], vec![4.0, 6.0]];
    let d = det(&a, RuntimeMode::Strict, true).unwrap();
    assert_close(d, -14.0);
}

// D9: det 3x3
#[test]
fn diff_det_3x3() {
    // det([[1,2,3],[4,5,6],[7,8,10]]) = 1*(50-48) - 2*(40-42) + 3*(32-35) = 2+4-9 = -3
    let a = vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
        vec![7.0, 8.0, 10.0],
    ];
    let d = det(&a, RuntimeMode::Strict, true).unwrap();
    assert_close(d, -3.0);
}

// D10: lstsq overdetermined 3x2
#[test]
fn diff_lstsq_overdetermined() {
    // A = [[1,0],[0,1],[1,1]], b = [1,2,3]
    // Normal eq: A^T A x = A^T b
    // A^T A = [[2,1],[1,2]], A^T b = [4,5]
    // x = [1, 2] from (2x-1)(2-1) system... let me solve:
    // 2x1 + x2 = 4, x1 + 2x2 = 5 → x1 = 1, x2 = 2
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![1.0, 2.0, 3.0];
    let result = lstsq(&a, &b, LstsqOptions::default()).unwrap();
    assert_vec_close(&result.x, &[1.0, 2.0]);
}

// D11: lstsq exact system (full rank square)
#[test]
fn diff_lstsq_exact() {
    // A = [[1,0],[0,1]], b = [3,4] → x = [3,4]
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let b = vec![3.0, 4.0];
    let result = lstsq(&a, &b, LstsqOptions::default()).unwrap();
    assert_vec_close(&result.x, &[3.0, 4.0]);
}

// D12: pinv of identity
#[test]
fn diff_pinv_identity() {
    let a = identity(3);
    let result = pinv(&a, PinvOptions::default()).unwrap();
    assert_mat_close(&result.pseudo_inverse, &identity(3));
}

// D13: pinv of rectangular (wide)
#[test]
fn diff_pinv_wide() {
    // A = [[1,0,0],[0,1,0]] (2x3)
    // pinv(A) = A^T (A A^T)^{-1} = A^T for orthogonal rows
    let a = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
    let result = pinv(&a, PinvOptions::default()).unwrap();
    // Expected pinv: 3x2 = [[1,0],[0,1],[0,0]]
    assert_eq!(result.pseudo_inverse.len(), 3);
    assert_eq!(result.pseudo_inverse[0].len(), 2);
    assert_close(result.pseudo_inverse[0][0], 1.0);
    assert_close(result.pseudo_inverse[1][1], 1.0);
    assert_close(result.pseudo_inverse[2][0], 0.0);
    assert_close(result.pseudo_inverse[2][1], 0.0);
}

// D14: solve + inv consistency: solve(A,b) == inv(A) @ b
#[test]
fn diff_solve_inv_consistency() {
    let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
    let b = vec![5.0, 7.0];
    let x_solve = solve(&a, &b, SolveOptions::default()).unwrap().x;
    let a_inv = inv(&a, InvOptions::default()).unwrap().inverse;
    let x_inv = matvec(&a_inv, &b);
    assert_vec_close(&x_solve, &x_inv);
}

// D15: det identity = 1
#[test]
fn diff_det_identity() {
    for n in 1..=4 {
        let a = identity(n);
        let d = det(&a, RuntimeMode::Strict, true).unwrap();
        assert_close(d, 1.0);
    }
}

// D16: det diagonal = product
#[test]
fn diff_det_diagonal() {
    let a = vec![
        vec![2.0, 0.0, 0.0],
        vec![0.0, 3.0, 0.0],
        vec![0.0, 0.0, 5.0],
    ];
    let d = det(&a, RuntimeMode::Strict, true).unwrap();
    assert_close(d, 30.0);
}

// ═══════════════════════════════════════════════════════════════════
// §2  Metamorphic Relation Tests (>=6)
// ═══════════════════════════════════════════════════════════════════

// M1: solve linearity: solve(A, b1+b2) == solve(A, b1) + solve(A, b2)
#[test]
fn meta_solve_linearity() {
    let a = vec![vec![3.0, 1.0], vec![1.0, 2.0]];
    let b1 = vec![4.0, 3.0];
    let b2 = vec![1.0, 2.0];
    let b_sum = vec_add(&b1, &b2);
    let x1 = solve(&a, &b1, SolveOptions::default()).unwrap().x;
    let x2 = solve(&a, &b2, SolveOptions::default()).unwrap().x;
    let x_sum = solve(&a, &b_sum, SolveOptions::default()).unwrap().x;
    let x12_sum = vec_add(&x1, &x2);
    assert_vec_close(&x_sum, &x12_sum);
}

// M2: inv(A) @ A == I
#[test]
fn meta_inv_identity() {
    let a = vec![
        vec![2.0, 1.0, 0.0],
        vec![1.0, 3.0, 1.0],
        vec![0.0, 1.0, 4.0],
    ];
    let a_inv = inv(&a, InvOptions::default()).unwrap().inverse;
    let product = matmul(&a_inv, &a);
    assert_mat_close(&product, &identity(3));
}

// M3: det(A^T) == det(A) — transpose via index swap
#[test]
fn meta_det_transpose_invariance() {
    let a = vec![
        vec![1.0, 2.0, 3.0],
        vec![4.0, 5.0, 6.0],
        vec![7.0, 8.0, 10.0],
    ];
    let at = vec![
        vec![1.0, 4.0, 7.0],
        vec![2.0, 5.0, 8.0],
        vec![3.0, 6.0, 10.0],
    ];
    let da = det(&a, RuntimeMode::Strict, true).unwrap();
    let dat = det(&at, RuntimeMode::Strict, true).unwrap();
    assert_close(da, dat);
}

// M4: pinv(A) @ A @ pinv(A) == pinv(A) (Moore-Penrose condition 2)
#[test]
fn meta_pinv_moore_penrose() {
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let pi = pinv(&a, PinvOptions::default()).unwrap().pseudo_inverse;
    // pi @ A @ pi should equal pi
    let pi_a = matmul(&pi, &a);
    let pi_a_pi = matmul(&pi_a, &pi);
    // pi is 2x3, pi_a is 2x2, pi_a_pi is 2x3
    assert_mat_close(&pi_a_pi, &pi);
}

// M5: lstsq(A, A @ x) recovers x for full-rank A
#[test]
fn meta_lstsq_recovery() {
    let a = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let x_true = vec![1.0, 2.0];
    let b = matvec(&a, &x_true);
    let result = lstsq(&a, &b, LstsqOptions::default()).unwrap();
    assert_vec_close(&result.x, &x_true);
}

// M6: solve(A, b) roundtrip: A @ solve(A, b) == b
#[test]
fn meta_solve_roundtrip() {
    let a = vec![
        vec![4.0, 1.0, 2.0],
        vec![1.0, 5.0, 1.0],
        vec![2.0, 1.0, 6.0],
    ];
    let b = vec![7.0, 8.0, 9.0];
    let x = solve(&a, &b, SolveOptions::default()).unwrap().x;
    let b_recon = matvec(&a, &x);
    assert_vec_close(&b_recon, &b);
}

// M7: det(c*A) = c^n * det(A) for scalar c
#[test]
fn meta_det_scaling() {
    let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let c = 3.0;
    let ca: Vec<Vec<f64>> = a
        .iter()
        .map(|row| row.iter().map(|v| v * c).collect())
        .collect();
    let da = det(&a, RuntimeMode::Strict, true).unwrap();
    let dca = det(&ca, RuntimeMode::Strict, true).unwrap();
    let n = a.len() as f64;
    assert_close(dca, c.powf(n) * da);
}

// ═══════════════════════════════════════════════════════════════════
// §3  Adversarial Tests (>=8)
// ═══════════════════════════════════════════════════════════════════

// A1: Singular matrix (det=0) → solve should fail
#[test]
fn adv_singular_solve() {
    let a = vec![vec![1.0, 2.0], vec![2.0, 4.0]]; // rank 1
    let b = vec![1.0, 2.0];
    let result = solve(&a, &b, SolveOptions::default());
    assert!(result.is_err() || result.unwrap().warning.is_some());
}

// A2: NaN in matrix
#[test]
fn adv_nan_in_matrix() {
    let a = vec![vec![1.0, f64::NAN], vec![0.0, 1.0]];
    let b = vec![1.0, 1.0];
    let opts = SolveOptions {
        check_finite: true,
        ..Default::default()
    };
    let result = solve(&a, &b, opts);
    assert!(result.is_err());
}

// A3: Infinity in matrix
#[test]
fn adv_inf_in_matrix() {
    let a = vec![vec![1.0, f64::INFINITY], vec![0.0, 1.0]];
    let b = vec![1.0, 1.0];
    let opts = SolveOptions {
        check_finite: true,
        ..Default::default()
    };
    let result = solve(&a, &b, opts);
    assert!(result.is_err());
}

// A4: Ill-conditioned Hilbert matrix
#[test]
fn adv_hilbert_matrix() {
    // Hilbert 4x4: H[i,j] = 1/(i+j+1)
    let n = 4;
    let a: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| 1.0 / (i as f64 + j as f64 + 1.0)).collect())
        .collect();
    let b = vec![1.0; n];
    // Should not panic; may have warning about conditioning
    let result = solve(&a, &b, SolveOptions::default());
    assert!(result.is_ok());
}

// A5: Empty matrix — nalgebra panics on empty, so this tests that path
#[test]
fn adv_empty_matrix() {
    let a: Vec<Vec<f64>> = vec![];
    let b: Vec<f64> = vec![];
    let res = solve(&a, &b, SolveOptions::default());
    assert!(res.is_ok());
}

// A6: Mismatched dimensions
#[test]
fn adv_dimension_mismatch() {
    let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let b = vec![1.0, 2.0, 3.0]; // 3 elements vs 2x2 matrix
    let result = solve(&a, &b, SolveOptions::default());
    assert!(result.is_err());
}

// A7: Non-square matrix for solve
#[test]
fn adv_non_square_solve() {
    let a = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let b = vec![1.0, 2.0];
    let result = solve(&a, &b, SolveOptions::default());
    assert!(result.is_err());
}

// A8: Very large entries near overflow
#[test]
fn adv_large_entries() {
    let a = vec![vec![1e150, 0.0], vec![0.0, 1e150]];
    let b = vec![1e150, 1e150];
    let result = solve(&a, &b, SolveOptions::default());
    if let Ok(r) = result {
        assert_vec_close(&r.x, &[1.0, 1.0]);
    }
    // Either succeeds with correct answer or errors gracefully
}

// A9: Very small entries near underflow
#[test]
fn adv_small_entries() {
    let a = vec![vec![1e-150, 0.0], vec![0.0, 1e-150]];
    let b = vec![1e-150, 1e-150];
    let result = solve(&a, &b, SolveOptions::default());
    if let Ok(r) = result {
        assert_vec_close(&r.x, &[1.0, 1.0]);
    }
}

// A10: Non-square for inv
#[test]
fn adv_inv_non_square() {
    let a = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
    let result = inv(&a, InvOptions::default());
    assert!(result.is_err());
}

// A11: Non-square for det
#[test]
fn adv_det_non_square() {
    let a = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let result = det(&a, RuntimeMode::Strict, true);
    assert!(result.is_err());
}

#[test]
fn default_fast_solve_matches_live_scipy() {
    use fsci_linalg::{
        LinalgWarning, MatrixAssumption, reset_default_solver_portfolio, verify_solve_certificate,
    };
    use fsci_runtime::SolverAction;
    use std::process::Command;

    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let available = Command::new(&python)
        .args(["-c", "import scipy.linalg; import numpy"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP default_fast_solve: SciPy unavailable; compared cases = 0");
        return;
    }
    let script = r#"
import json, os
import numpy as np
import scipy
from scipy.linalg import solve
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
n = 128
known = 1.0 + (np.arange(n) % 11) / 16.0
rows = []
for case, assumption in enumerate(['gen', 'pos', 'sym', 'gen']):
    a = np.zeros((n, n))
    for i in range(n):
        a[i, i] = (2.0**-50 if i == 0 else 1.0) if case == 3 else (-4.0 if case == 2 and i % 2 else 4.0)
        if case != 3 and i+1 < n:
            a[i, i+1] = 0.25
            a[i+1, i] = 0.125 if case == 0 else 0.25
    x = solve(a, a @ known, assume_a=assumption)
    assert np.isfinite(x).all()
    rows.append({'id': case, 'x': x.tolist()})
print(json.dumps({'scipy': scipy.__version__, 'numpy': np.__version__, 'rows': rows}, allow_nan=False))
"#;
    let output = Command::new(&python).args(["-c", script]).output().unwrap();
    assert!(
        output.status.success(),
        "SciPy solve failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let rows = oracle["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 4, "every oracle case must be present");
    let assumptions = [
        MatrixAssumption::General,
        MatrixAssumption::PositiveDefinite,
        MatrixAssumption::Symmetric,
        MatrixAssumption::General,
    ];
    let n = 128;
    let known: Vec<f64> = (0..n).map(|i| 1.0 + (i % 11) as f64 / 16.0).collect();
    let mut compared = 0;
    for (id, (&assumption, row)) in assumptions.iter().zip(rows).enumerate() {
        assert_eq!(row["id"].as_u64().unwrap(), id as u64);
        reset_default_solver_portfolio();
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            a[i][i] = if id == 3 {
                if i == 0 { 2_f64.powi(-50) } else { 1.0 }
            } else if id == 2 && i % 2 == 1 {
                -4.0
            } else {
                4.0
            };
            if id != 3 && i + 1 < n {
                a[i][i + 1] = 0.25;
                a[i + 1][i] = if id == 0 { 0.125 } else { 0.25 };
            }
        }
        let b = matvec(&a, &known);
        let result = solve(
            &a,
            &b,
            SolveOptions {
                assume_a: Some(assumption),
                ..SolveOptions::default()
            },
        )
        .expect("finite fast-path solution");
        let expected: Vec<f64> = serde_json::from_value(row["x"].clone()).unwrap();
        assert_eq!(expected.len(), n);
        assert_vec_close(&result.x, &expected);
        assert_vec_close(&result.x, &known);
        let certificate = result.certificate.as_ref().expect("CASP certificate");
        assert_eq!(
            certificate.action,
            if id == 1 {
                SolverAction::SymmetricFastPath
            } else {
                SolverAction::DirectLU
            }
        );
        let accuracy = certificate.accuracy.as_ref().expect("accuracy certificate");
        assert!(accuracy.componentwise_backward_error.is_finite());
        assert!(accuracy.normwise_backward_error.is_finite());
        let verification = verify_solve_certificate(&a, &b, &result.x, certificate);
        assert!(verification.verified, "case {id}: {}", verification.reason);
        if id == 3 {
            assert!(matches!(result.warning,
                Some(LinalgWarning::IllConditioned { reciprocal_condition })
                    if reciprocal_condition < 1e-12));
        } else {
            assert!(result.warning.is_none(), "case {id}: {:?}", result.warning);
        }
        compared += 1;
    }
    assert_eq!(compared, 4);
    eprintln!(
        "default_fast_solve compared {compared}/4 cases; SciPy {}, NumPy {}",
        oracle["scipy"], oracle["numpy"]
    );
}

mod generalized_riccati {
    use super::{assert_mat_close, identity};
    use fsci_linalg::{
        DecompOptions, solve_continuous_are, solve_continuous_are_generalized, solve_discrete_are,
        solve_discrete_are_generalized,
    };
    use fsci_runtime::RuntimeMode;
    use nalgebra::DMatrix;
    use std::process::Command;

    #[derive(Debug, serde::Deserialize)]
    struct Case {
        name: String,
        a: Vec<Vec<f64>>,
        b: Vec<Vec<f64>>,
        q: Vec<Vec<f64>>,
        r: Vec<Vec<f64>>,
        e: Option<Vec<Vec<f64>>>,
        s: Option<Vec<Vec<f64>>>,
        expected: Vec<Vec<f64>>,
    }

    #[derive(serde::Deserialize)]
    struct Oracle {
        scipy: String,
        numpy: String,
        rows: Vec<Case>,
    }

    fn dense(rows: &[Vec<f64>]) -> DMatrix<f64> {
        DMatrix::from_row_slice(
            rows.len(),
            rows[0].len(),
            &rows.iter().flatten().copied().collect::<Vec<_>>(),
        )
    }

    fn rows(matrix: &DMatrix<f64>) -> Vec<Vec<f64>> {
        (0..matrix.nrows())
            .map(|i| (0..matrix.ncols()).map(|j| matrix[(i, j)]).collect())
            .collect()
    }

    // Manufacture an equation from a known X and stable closed-loop F, rather
    // than treating another Riccati implementation as the only source of truth.
    fn manufactured_case(e: Vec<Vec<f64>>, input_cost: f64, discrete: bool) -> Case {
        let e_matrix = dense(&e);
        let x = dense(&[vec![2.0, 0.2], vec![0.2, 1.2]]);
        let b = dense(&[vec![0.7], vec![1.0]]);
        let feedback = dense(&[vec![0.3, -0.4]]);
        let closed_loop = if discrete {
            dense(&[vec![0.4, 0.1], vec![-0.2, 0.3]])
        } else {
            dense(&[vec![-1.0, 0.3], vec![-0.1, -0.7]])
        };
        let r = DMatrix::from_element(1, 1, input_cost);
        let a = &e_matrix * &closed_loop + &b * &feedback;
        let (s, q) = if discrete {
            let s = (&r * &feedback - b.transpose() * &x * &e_matrix * closed_loop).transpose();
            let q = e_matrix.transpose() * &x * &e_matrix - a.transpose() * &x * &a
                + (a.transpose() * &x * &b + &s) * feedback;
            (s, q)
        } else {
            let s = (&r * &feedback - b.transpose() * &x * &e_matrix).transpose();
            let q = (e_matrix.transpose() * &x * &b + &s) * feedback
                - e_matrix.transpose() * &x * &a
                - a.transpose() * &x * &e_matrix;
            (s, q)
        };
        let q = (&q + q.transpose()) * 0.5;
        Case {
            name: format!(
                "manufactured {}ARE, R={input_cost}",
                if discrete { 'D' } else { 'C' }
            ),
            a: rows(&a),
            b: rows(&b),
            q: rows(&q),
            r: rows(&r),
            e: Some(e),
            s: Some(rows(&s)),
            expected: rows(&x),
        }
    }

    fn certify_solution(case: &Case, actual: &[Vec<f64>], discrete: bool) {
        assert_mat_close(actual, &case.expected);
        let a = dense(&case.a);
        let b = dense(&case.b);
        let q = dense(&case.q);
        let r = dense(&case.r);
        let x = dense(actual);
        let e = case
            .e
            .as_ref()
            .map_or_else(|| DMatrix::identity(a.nrows(), a.nrows()), |e| dense(e));
        let s = case
            .s
            .as_ref()
            .map_or_else(|| DMatrix::zeros(b.nrows(), b.ncols()), |s| dense(s));
        assert!(x.iter().all(|v| v.is_finite()), "{}", case.name);
        assert!((&x - x.transpose()).amax() <= 1e-12, "{}", case.name);

        // These checks evaluate the ORIGINAL equations and descriptor poles.
        // A missing E factor or an anti-stabilizing root can have a convincing
        // looking symmetric answer but must fail these independent invariants.
        let (left, right, feedback) = if discrete {
            let feedback = (&r + b.transpose() * &x * &b)
                .lu()
                .solve(&(b.transpose() * &x * &a + s.transpose()))
                .expect("the DARE feedback matrix must be invertible");
            (
                a.transpose() * &x * &a - e.transpose() * &x * &e,
                (a.transpose() * &x * &b + &s) * &feedback,
                feedback,
            )
        } else {
            let feedback = r
                .lu()
                .solve(&(b.transpose() * &x * &e + s.transpose()))
                .expect("the CARE input cost must be invertible");
            (
                e.transpose() * &x * &a + a.transpose() * &x * &e,
                (e.transpose() * &x * &b + &s) * &feedback,
                feedback,
            )
        };
        let residual = &left - &right + &q;
        let scale = left.amax().max(right.amax()).max(q.amax()).max(1.0);
        assert!(
            residual.amax() <= 2e-10 * scale,
            "{}: original equation residual {} at scale {scale}",
            case.name,
            residual.amax()
        );
        let closed_loop = e
            .lu()
            .solve(&(a - b * feedback))
            .expect("the descriptor must be invertible");
        let schur = nalgebra::linalg::Schur::try_new(closed_loop, f64::EPSILON, 10_000)
            .expect("independent closed-loop Schur decomposition");
        for pole in schur.complex_eigenvalues().iter() {
            assert!(
                if discrete {
                    pole.re.hypot(pole.im) < 1.0
                } else {
                    pole.re < 0.0
                },
                "{}: non-stabilizing descriptor pole {pole}",
                case.name
            );
        }
    }

    fn oracle(kind: &str) -> Option<Oracle> {
        let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
        let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
        let available = Command::new(&python)
            .args(["-c", "import scipy.linalg; import numpy"])
            .output()
            .is_ok_and(|output| output.status.success());
        if !available {
            assert!(!required, "required SciPy oracle unavailable via {python}");
            eprintln!("SKIP generalized {kind}: SciPy unavailable; compared cases = 0");
            return None;
        }
        let script = r#"
import json, os, sys
import numpy as np
import scipy
from scipy.linalg import solve_continuous_are, solve_discrete_are, eigvals
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
discrete = sys.argv[1] == 'DARE'
solver = solve_discrete_are if discrete else solve_continuous_are
cases = []
def add(name, a, b, q, r, e=None, s=None, known=None):
    a, b, q, r = [np.asarray(v, dtype=float) for v in (a, b, q, r)]
    e = None if e is None else np.asarray(e, dtype=float)
    s = None if s is None else np.asarray(s, dtype=float)
    # Use the original, unbalanced descriptor pencil. SciPy's optional
    # balancing can change the answer when E does not commute with its scales;
    # an independent original-equation residual below prevents copying that bug.
    x = solver(a, b, q, r, e=e, s=s, balanced=False)
    ee = np.eye(a.shape[0]) if e is None else e
    ss = np.zeros_like(b) if s is None else s
    if discrete:
        gain = np.linalg.solve(r + b.T @ x @ b, b.T @ x @ a + ss.T)
        left = a.T @ x @ a - ee.T @ x @ ee
        right = (a.T @ x @ b + ss) @ gain
    else:
        gain = np.linalg.solve(r, b.T @ x @ ee + ss.T)
        left = ee.T @ x @ a + a.T @ x @ ee
        right = (ee.T @ x @ b + ss) @ gain
    residual = left - right + q
    scale = max(1.0, np.max(abs(left)), np.max(abs(right)), np.max(abs(q)))
    assert np.isfinite(x).all() and np.max(abs(residual)) <= 2e-10 * scale, name
    poles = eigvals(a - b @ gain, ee)
    assert np.all(abs(poles) < 1) if discrete else np.all(poles.real < 0), name
    if known is not None:
        np.testing.assert_allclose(x, known, rtol=1e-10, atol=1e-10, err_msg=name)
    cases.append(dict(name=name, a=a.tolist(), b=b.tolist(), q=q.tolist(), r=r.tolist(),
                      e=None if e is None else e.tolist(),
                      s=None if s is None else s.tolist(), expected=x.tolist()))
def manufacture(name, e, r, larger=False):
    e, r = np.asarray(e, dtype=float), np.asarray(r, dtype=float)
    if larger:
        x = np.array([[2., .2, -.1], [.2, 1.2, .1], [-.1, .1, 1.5]])
        b = np.array([[.7, .1], [1., -.3], [.2, .8]])
        k = np.array([[.3, -.4, .2], [.1, .3, -.2]])
        f = (np.array([[.4, .1, 0.], [-.2, .3, .1], [.1, 0., .5]]) if discrete
             else np.array([[-1., .3, 0.], [-.1, -.7, .1], [.1, 0., -1.2]]))
    else:
        x = np.array([[2., .2], [.2, 1.2]])
        b = np.array([[.7], [1.]])
        k = np.array([[.3, -.4]])
        f = np.array([[.4, .1], [-.2, .3]]) if discrete else np.array([[-1., .3], [-.1, -.7]])
    a = e @ f + b @ k
    if discrete:
        s = (r @ k - b.T @ x @ e @ f).T
        q = e.T @ x @ e - a.T @ x @ a + (a.T @ x @ b + s) @ k
    else:
        s = (r @ k - b.T @ x @ e).T
        q = (e.T @ x @ b + s) @ k - e.T @ x @ a - a.T @ x @ e
    q = (q + q.T) / 2
    add(name, a, b, q, r, e, s, known=x)
add('ordinary scalar', [[.4]], [[1.]], [[2.]], [[1.]])
add('ordinary double integrator', [[1., .1], [0., 1.]] if discrete else [[0., 1.], [0., 0.]],
    [[0.], [1.]], np.eye(2), [[1.]])
add('descriptor only', [[.6, .1], [-.2, .4]], [[1.], [.2]], np.eye(2), [[1.]],
    e=[[2., 0.], [0., 1.5]])
add('cross term only', [[.6, .1], [-.2, .4]], [[1.], [.2]], np.eye(2), [[1.]],
    s=[[.1], [-.2]])
manufacture('nonsymmetric descriptor and cross term', [[2., .3], [-.2, 1.5]], [[1.3]])
manufacture('negative descriptor eigenvalue', [[-2., .3], [-.2, 1.5]], [[1.3]])
manufacture('negative input cost', [[2., .3], [-.2, 1.5]], [[-.3]] if discrete else [[-1.3]])
if discrete:
    manufacture('singular input cost and cross term', [[2., .3], [-.2, 1.5]], [[0.]])
else:
    add('no control input needed', [[2.]], [[0.]], [[1.]], [[1.]], e=[[-2.]], known=[[.125]])
e3 = [[2., .3, 0.], [-.2, 1.5, .1], [.1, 0., 1.1]]
manufacture('multiple inputs', e3, [[1.2, .1], [.1, .8]], larger=True)
manufacture('indefinite input cost', e3, [[1.2, 0.], [0., -.7]], larger=True)
assert len(cases) == 10
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=cases), allow_nan=False))
"#;
        let output = Command::new(&python)
            .args(["-c", script, kind])
            .output()
            .expect("launch SciPy Riccati oracle");
        assert!(
            output.status.success(),
            "SciPy {kind} oracle failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Some(serde_json::from_slice(&output.stdout).expect("Riccati oracle JSON"))
    }

    #[test]
    fn generalized_care_recovers_known_descriptor_and_cross_term_solutions() {
        for e in [
            identity(2),
            vec![vec![2.0, 0.0], vec![0.0, 1.5]],
            vec![vec![2.0, 0.3], vec![-0.2, 1.5]],
            vec![vec![-2.0, 0.3], vec![-0.2, 1.5]],
        ] {
            for input_cost in [1.3, -1.3] {
                let case = manufactured_case(e.clone(), input_cost, false);
                for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
                    let actual = solve_continuous_are_generalized(
                        &case.a,
                        &case.b,
                        &case.q,
                        &case.r,
                        case.e.as_deref(),
                        case.s.as_deref(),
                        DecompOptions {
                            mode,
                            ..Default::default()
                        },
                    )
                    .unwrap_or_else(|error| panic!("{}: {error}", case.name));
                    certify_solution(&case, &actual, false);
                }
            }
        }
    }

    #[test]
    fn generalized_care_checks_descriptor_poles_instead_of_raw_matrix_poles() {
        let e = [vec![-2.0]];
        let b = [vec![0.0]];
        let q = [vec![1.0]];
        let r = [vec![1.0]];
        let stable = solve_continuous_are_generalized(
            &[vec![2.0]],
            &b,
            &q,
            &r,
            Some(&e),
            None,
            Default::default(),
        )
        .expect("E^-1 A = -1 is stable despite positive A");
        assert_mat_close(&stable, &[vec![0.125]]);
        assert!(
            solve_continuous_are_generalized(
                &[vec![-1.0]],
                &b,
                &q,
                &r,
                Some(&e),
                None,
                Default::default(),
            )
            .is_err(),
            "E^-1 A = 0.5 is unstable and uncontrollable despite negative A"
        );
    }

    #[test]
    fn generalized_care_rejects_invalid_descriptor_and_cost_matrices() {
        let a = vec![vec![-1.0, 0.0], vec![0.0, -2.0]];
        let b = identity(2);
        let q = identity(2);
        let r = identity(2);
        for e in [
            vec![vec![1.0]],
            vec![vec![1.0, 0.0], vec![0.0]],
            vec![vec![1.0, 1.0], vec![2.0, 2.0]],
            vec![vec![1.0, 0.0], vec![0.0, f64::EPSILON / 16.0]],
            vec![vec![1.0, f64::NAN], vec![0.0, 1.0]],
        ] {
            assert!(
                solve_continuous_are_generalized(
                    &a,
                    &b,
                    &q,
                    &r,
                    Some(&e),
                    None,
                    Default::default(),
                )
                .is_err(),
                "invalid E must be rejected: {e:?}"
            );
        }
        for s in [vec![vec![0.0]], vec![vec![f64::INFINITY; 2]; 2]] {
            assert!(
                solve_continuous_are_generalized(
                    &a,
                    &b,
                    &q,
                    &r,
                    None,
                    Some(&s),
                    Default::default(),
                )
                .is_err()
            );
        }
        let asymmetric = vec![vec![1.0, 0.5], vec![0.0, 1.0]];
        for (q, r) in [(&asymmetric, &r), (&q, &asymmetric)] {
            assert!(
                solve_continuous_are_generalized(&a, &b, q, r, None, None, Default::default(),)
                    .is_err(),
                "asymmetric Q/R must be rejected"
            );
        }
        for tiny in [0.0, f64::EPSILON / 16.0] {
            let r = vec![vec![1.0, 0.0], vec![0.0, tiny]];
            assert!(
                solve_continuous_are_generalized(&a, &b, &q, &r, None, None, Default::default(),)
                    .is_err(),
                "CARE requires numerically nonsingular R"
            );
        }
    }

    #[test]
    fn generalized_care_matches_live_scipy() {
        let Some(oracle) = oracle("CARE") else {
            return;
        };
        assert_eq!(oracle.rows.len(), 10, "every CARE oracle case is required");
        let mut compared = 0;
        for case in &oracle.rows {
            for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
                let actual = solve_continuous_are_generalized(
                    &case.a,
                    &case.b,
                    &case.q,
                    &case.r,
                    case.e.as_deref(),
                    case.s.as_deref(),
                    DecompOptions {
                        mode,
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|error| panic!("{} ({mode:?}): {error}", case.name));
                certify_solution(case, &actual, false);
                compared += 1;
            }
        }
        assert_eq!(compared, 20);
        eprintln!(
            "generalized CARE compared {compared}/20 cases; SciPy {}, NumPy {}; balanced=False",
            oracle.scipy, oracle.numpy
        );
    }

    #[test]
    fn generalized_dare_recovers_known_singular_and_indefinite_cost_solutions() {
        for e in [
            identity(2),
            vec![vec![2.0, 0.0], vec![0.0, 1.5]],
            vec![vec![2.0, 0.3], vec![-0.2, 1.5]],
            vec![vec![-2.0, 0.3], vec![-0.2, 1.5]],
        ] {
            // R=0, S!=0 rules out a reduction that incorrectly requires R^-1.
            // Only R + B^T X B must be invertible for the discrete equation.
            for input_cost in [0.0, 0.8, -0.3] {
                let case = manufactured_case(e.clone(), input_cost, true);
                for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
                    let actual = solve_discrete_are_generalized(
                        &case.a,
                        &case.b,
                        &case.q,
                        &case.r,
                        case.e.as_deref(),
                        case.s.as_deref(),
                        DecompOptions {
                            mode,
                            ..Default::default()
                        },
                    )
                    .unwrap_or_else(|error| panic!("{}: {error}", case.name));
                    certify_solution(&case, &actual, true);
                }
            }
        }
    }

    #[test]
    fn generalized_dare_checks_descriptor_poles_instead_of_raw_matrix_poles() {
        let b = [vec![0.0]];
        let q = [vec![1.0]];
        let r = [vec![1.0]];
        for descriptor in [2.0, -2.0] {
            let stable = solve_discrete_are_generalized(
                &[vec![1.5]],
                &b,
                &q,
                &r,
                Some(&[vec![descriptor]]),
                None,
                Default::default(),
            )
            .expect("|E^-1 A| = 0.75 is stable despite |A| > 1");
            assert_mat_close(&stable, &[vec![4.0 / 7.0]]);
        }
        assert!(
            solve_discrete_are_generalized(
                &[vec![-0.75]],
                &b,
                &q,
                &r,
                Some(&[vec![-0.5]]),
                None,
                Default::default(),
            )
            .is_err(),
            "E^-1 A = 1.5 is unstable and uncontrollable despite |A| < 1"
        );
    }

    #[test]
    fn generalized_dare_rejects_invalid_descriptor_and_cost_matrices() {
        let a = vec![vec![0.4, 0.0], vec![0.0, 0.5]];
        let b = identity(2);
        let q = identity(2);
        let r = identity(2);
        for e in [
            vec![vec![1.0]],
            vec![vec![1.0, 0.0], vec![0.0]],
            vec![vec![1.0, 1.0], vec![2.0, 2.0]],
            vec![vec![1.0, 0.0], vec![0.0, f64::EPSILON / 16.0]],
            vec![vec![1.0, f64::NAN], vec![0.0, 1.0]],
        ] {
            assert!(
                solve_discrete_are_generalized(&a, &b, &q, &r, Some(&e), None, Default::default(),)
                    .is_err(),
                "invalid E must be rejected: {e:?}"
            );
        }
        for s in [vec![vec![0.0]], vec![vec![f64::INFINITY; 2]; 2]] {
            assert!(
                solve_discrete_are_generalized(&a, &b, &q, &r, None, Some(&s), Default::default(),)
                    .is_err()
            );
        }
        let asymmetric = vec![vec![1.0, 0.5], vec![0.0, 1.0]];
        for (q, r) in [(&asymmetric, &r), (&q, &asymmetric)] {
            assert!(
                solve_discrete_are_generalized(&a, &b, q, r, None, None, Default::default(),)
                    .is_err(),
                "asymmetric Q/R must be rejected"
            );
        }
    }

    #[test]
    fn generalized_riccati_identity_descriptor_matches_ordinary_solvers() {
        let a = vec![vec![-1.0, 0.3], vec![-0.1, -0.7]];
        let b = vec![vec![0.7], vec![1.0]];
        let q = identity(2);
        let r = vec![vec![1.3]];
        let e = identity(2);
        let s = vec![vec![0.0]; 2];
        let care = solve_continuous_are(&a, &b, &q, &r, Default::default()).unwrap();
        let dare = solve_discrete_are(&a, &b, &q, &r, Default::default()).unwrap();
        for (descriptor, cross_term) in [(None, None), (Some(&e[..]), Some(&s[..]))] {
            let actual = solve_continuous_are_generalized(
                &a,
                &b,
                &q,
                &r,
                descriptor,
                cross_term,
                Default::default(),
            )
            .unwrap();
            assert_mat_close(&actual, &care);
            let actual = solve_discrete_are_generalized(
                &a,
                &b,
                &q,
                &r,
                descriptor,
                cross_term,
                Default::default(),
            )
            .unwrap();
            assert_mat_close(&actual, &dare);
        }
    }

    #[test]
    fn generalized_dare_matches_live_scipy() {
        let Some(oracle) = oracle("DARE") else {
            return;
        };
        assert_eq!(oracle.rows.len(), 10, "every DARE oracle case is required");
        let mut compared = 0;
        for case in &oracle.rows {
            for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
                let actual = solve_discrete_are_generalized(
                    &case.a,
                    &case.b,
                    &case.q,
                    &case.r,
                    case.e.as_deref(),
                    case.s.as_deref(),
                    DecompOptions {
                        mode,
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|error| panic!("{} ({mode:?}): {error}", case.name));
                certify_solution(case, &actual, true);
                compared += 1;
            }
        }
        assert_eq!(compared, 20);
        eprintln!(
            "generalized DARE compared {compared}/20 cases; SciPy {}, NumPy {}; balanced=False",
            oracle.scipy, oracle.numpy
        );
    }
}
