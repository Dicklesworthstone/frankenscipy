//! Generalized dense eigenproblem invariants and a pinned, live SciPy oracle.
//!
//! Set SCIPY_PYTHON to the pinned interpreter and FSCI_REQUIRE_SCIPY_ORACLE=1
//! to make a missing or mismatched oracle fail rather than skip the live test.

use fsci_linalg::complex::{self, C64, ComplexEighResult, ComplexMatrix};
use fsci_linalg::{
    DecompOptions, EigenvalueSubset, GeneralizedEigenType, GeneralizedEighOptions, LinalgError,
    TriangularSolveOptions, eigh, eigh_generalized, eigvalsh_generalized,
};
use fsci_runtime::RuntimeMode;
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};

const TYPES: [GeneralizedEigenType; 3] = [
    GeneralizedEigenType::Type1,
    GeneralizedEigenType::Type2,
    GeneralizedEigenType::Type3,
];
const TOL: f64 = 5e-12;

fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn adjoint(a: &[Vec<C64>]) -> ComplexMatrix {
    let columns = a.first().map_or(0, Vec::len);
    (0..columns)
        .map(|j| a.iter().map(|row| row[j].conj()).collect())
        .collect()
}

fn scaled(a: &[Vec<C64>], scale: f64) -> ComplexMatrix {
    a.iter()
        .map(|row| row.iter().map(|&z| z * scale).collect())
        .collect()
}

fn real(a: &[Vec<C64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|row| row.iter().map(|z| z.re).collect())
        .collect()
}

fn divided(a: &[Vec<C64>], scale: f64) -> ComplexMatrix {
    a.iter()
        .map(|row| row.iter().map(|&z| z / scale).collect())
        .collect()
}

fn as_complex(a: &[Vec<f64>]) -> ComplexMatrix {
    a.iter()
        .map(|row| row.iter().map(|&x| c(x, 0.0)).collect())
        .collect()
}

fn selected(a: &[Vec<C64>], lower: bool) -> ComplexMatrix {
    (0..a.len())
        .map(|i| {
            (0..a.len())
                .map(|j| {
                    if i == j {
                        c(a[i][i].re, 0.0)
                    } else if (i > j) == lower {
                        a[i][j]
                    } else {
                        a[j][i].conj()
                    }
                })
                .collect()
        })
        .collect()
}

fn maximum(a: &[Vec<C64>]) -> f64 {
    let value = a
        .iter()
        .flatten()
        .map(|z| z.re.abs().max(z.im.abs()))
        .fold(0.0, f64::max);
    if value == 0.0 { 1.0 } else { value }
}

fn mv(a: &[Vec<C64>], x: &[C64]) -> Vec<C64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(&a, &b)| a * b).sum())
        .collect()
}

fn assert_values(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: spectrum length");
    let scale = expected.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let scale = if scale == 0.0 { 1.0 } else { scale };
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(
            actual.is_finite() && (actual / scale - expected / scale).abs() < TOL,
            "{context}: actual={actual:e}, expected={expected:e}, scale={scale:e}"
        );
    }
}

fn inf_norm(a: &[Vec<C64>]) -> f64 {
    a.iter()
        .map(|row| row.iter().map(|z| z.norm()).sum())
        .fold(0.0, f64::max)
}

fn solve(
    a: &[Vec<C64>],
    b: &[Vec<C64>],
    is_complex: bool,
    options: GeneralizedEighOptions,
) -> ComplexEighResult {
    if is_complex {
        complex::eigh_generalized(a, b, options).unwrap()
    } else {
        let result = eigh_generalized(&real(a), &real(b), options).unwrap();
        ComplexEighResult {
            eigenvalues: result.eigenvalues,
            eigenvectors: as_complex(&result.eigenvectors),
        }
    }
}

fn assert_invariants(
    a: &[Vec<C64>],
    b: &[Vec<C64>],
    options: GeneralizedEighOptions,
    result: &ComplexEighResult,
) {
    assert!(result.eigenvalues.windows(2).all(|w| w[0] <= w[1]));
    assert!(result.eigenvalues.iter().all(|w| w.is_finite()));
    if options.eigvals_only {
        assert!(result.eigenvectors.is_empty());
        return;
    }
    let n = a.len();
    let k = result.eigenvalues.len();
    assert_eq!(result.eigenvectors.len(), n);
    assert!(result.eigenvectors.iter().all(|row| row.len() == k));
    if k == 0 {
        return;
    }
    let a = selected(a, options.lower);
    let b = selected(b, options.lower);
    let a_scale = maximum(&a);
    let b_scale = maximum(&b);
    let a_unit = divided(&a, a_scale);
    let b_unit = divided(&b, b_scale);

    // Check each original equation in homogeneous units. This avoids overflow
    // in lambda*x for a perfectly representable type-3 pair at a large scale.
    for column in 0..k {
        let mut x: Vec<C64> = result.eigenvectors.iter().map(|row| row[column]).collect();
        let x_scale = x
            .iter()
            .map(|z| z.re.abs().max(z.im.abs()))
            .fold(0.0, f64::max);
        assert!(x_scale > 0.0 && x_scale.is_finite());
        for value in &mut x {
            *value /= x_scale;
        }
        let lambda = result.eigenvalues[column];
        let (lhs, rhs) = match options.problem_type {
            GeneralizedEigenType::Type1 => (
                mv(&a_unit, &x),
                mv(&b_unit, &x)
                    .iter()
                    .map(|&z| z * ((lambda / a_scale) * b_scale))
                    .collect::<Vec<_>>(),
            ),
            GeneralizedEigenType::Type2 => (
                mv(&a_unit, &mv(&b_unit, &x)),
                x.iter()
                    .map(|&z| z * ((lambda / a_scale) / b_scale))
                    .collect(),
            ),
            GeneralizedEigenType::Type3 => (
                mv(&b_unit, &mv(&a_unit, &x)),
                x.iter()
                    .map(|&z| z * ((lambda / a_scale) / b_scale))
                    .collect(),
            ),
        };
        let error = lhs
            .iter()
            .zip(&rhs)
            .map(|(&left, &right)| (left - right).norm())
            .fold(0.0, f64::max);
        let magnitude = match options.problem_type {
            GeneralizedEigenType::Type1 => {
                inf_norm(&a_unit) + ((lambda / a_scale) * b_scale).abs() * inf_norm(&b_unit)
            }
            GeneralizedEigenType::Type2 | GeneralizedEigenType::Type3 => {
                inf_norm(&a_unit) * inf_norm(&b_unit) + ((lambda / a_scale) / b_scale).abs()
            }
        };
        assert!(
            error <= TOL * magnitude.max(f64::MIN_POSITIVE),
            "{:?} column {column}: residual {error:e}, magnitude {magnitude:e}",
            options.problem_type
        );
    }

    // Check normalization in the original B metric, independently of the
    // transformed standard problem. Type 3 uses a triangular solve, not B^-1.
    let metric_x = if options.problem_type == GeneralizedEigenType::Type3 {
        scaled(&result.eigenvectors, 1.0 / b_scale.sqrt())
    } else {
        scaled(&result.eigenvectors, b_scale.sqrt())
    };
    let gram = if options.problem_type == GeneralizedEigenType::Type3 {
        let l = complex::cholesky(&b_unit, true, DecompOptions::default()).unwrap();
        let y = complex::solve_triangular_matrix(
            &l,
            &metric_x,
            TriangularSolveOptions {
                lower: true,
                ..TriangularSolveOptions::default()
            },
        )
        .unwrap();
        complex::matmul(&adjoint(&y), &y).unwrap()
    } else {
        complex::matmul(
            &adjoint(&metric_x),
            &complex::matmul(&b_unit, &metric_x).unwrap(),
        )
        .unwrap()
    };
    for (i, row) in gram.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            let expected = c(if i == j { 1.0 } else { 0.0 }, 0.0);
            assert!(
                (value - expected).norm() < TOL,
                "{:?}: metric[{i},{j}]={value:?}",
                options.problem_type
            );
        }
    }
}

fn sample(n: usize, is_complex: bool) -> (ComplexMatrix, ComplexMatrix) {
    let mut a = vec![vec![c(0.0, 0.0); n]; n];
    let mut l = a.clone();
    for i in 0..n {
        a[i][i] = c(0.7 * i as f64 - 1.2, 0.0);
        l[i][i] = c(1.0 + 0.2 * i as f64, 0.0);
        for j in 0..i {
            let im = if is_complex {
                0.11 * (i - j) as f64
            } else {
                0.0
            };
            a[i][j] = c(0.17 * (1 + (i + j) % 3) as f64, im);
            a[j][i] = a[i][j].conj();
            l[i][j] = c(0.03 * (1 + i + j) as f64, im / 5.0);
        }
    }
    let b = complex::matmul(&l, &adjoint(&l)).unwrap();
    (a, b)
}

#[test]
fn noncommuting_analytic_pair_covers_all_three_equations() {
    let a = as_complex(&[vec![4.0, 1.0], vec![1.0, 3.0]]);
    let b = as_complex(&[vec![2.0, 0.0], vec![0.0, 1.0]]);
    for is_complex in [false, true] {
        for problem_type in TYPES {
            let options = GeneralizedEighOptions {
                problem_type,
                ..GeneralizedEighOptions::default()
            };
            let result = solve(&a, &b, is_complex, options);
            let (trace, discriminant) = if problem_type == GeneralizedEigenType::Type1 {
                (5.0, 3.0_f64.sqrt())
            } else {
                (11.0, 33.0_f64.sqrt())
            };
            let expected = [(trace - discriminant) / 2.0, (trace + discriminant) / 2.0];
            assert_values(&result.eigenvalues, &expected, "analytic noncommuting pair");
            assert_invariants(&a, &b, options, &result);
            let values_only = if is_complex {
                complex::eigvalsh_generalized(&a, &b, options).unwrap()
            } else {
                eigvalsh_generalized(&real(&a), &real(&b), options).unwrap()
            };
            assert_values(&values_only, &expected, "eigenvalues-only wrapper");
        }
    }
    // Negative control: B^-1*A is not symmetric. Feeding its lower triangle to
    // a symmetric eigensolver gives a convincingly finite but wrong answer.
    let wrong = eigh(&[vec![2.0, 0.5], vec![1.0, 3.0]], DecompOptions::default()).unwrap();
    assert!((wrong.eigenvalues[0] - (5.0 - 3.0_f64.sqrt()) / 2.0).abs() > 0.2);
}

#[test]
fn complex_hermitian_pairs_obey_residuals_and_metric_orthogonality() {
    let (a, b) = sample(7, true);
    for problem_type in TYPES {
        for lower in [false, true] {
            let options = GeneralizedEighOptions {
                problem_type,
                lower,
                ..GeneralizedEighOptions::default()
            };
            let result = solve(&a, &b, true, options);
            assert_invariants(&a, &b, options, &result);
        }
    }
}

#[test]
fn subsets_use_inclusive_indices_and_half_open_values() {
    let spectrum = [-2.0, 0.0, 1.0, 3.0, 7.0];
    let mut b = vec![vec![c(0.0, 0.0); 5]; 5];
    for (i, row) in b.iter_mut().enumerate() {
        row[i] = c(4.0, 0.0);
    }
    for is_complex in [false, true] {
        for problem_type in TYPES {
            let mut a = b.clone();
            for (i, row) in a.iter_mut().enumerate() {
                row[i] = c(
                    if problem_type == GeneralizedEigenType::Type1 {
                        spectrum[i] * 4.0
                    } else {
                        spectrum[i] / 4.0
                    },
                    0.0,
                );
            }
            let selections: [(EigenvalueSubset, &[f64]); 5] = [
                (EigenvalueSubset::All, &spectrum),
                (
                    EigenvalueSubset::Index { start: 1, end: 3 },
                    &[0.0, 1.0, 3.0],
                ),
                (
                    EigenvalueSubset::Value {
                        lower: 0.0,
                        upper: 3.0,
                    },
                    &[1.0, 3.0],
                ),
                (
                    EigenvalueSubset::Value {
                        lower: 8.0,
                        upper: 9.0,
                    },
                    &[],
                ),
                (
                    EigenvalueSubset::Value {
                        lower: f64::NEG_INFINITY,
                        upper: f64::INFINITY,
                    },
                    &spectrum,
                ),
            ];
            for (subset, expected) in selections {
                for eigvals_only in [false, true] {
                    let options = GeneralizedEighOptions {
                        problem_type,
                        subset,
                        eigvals_only,
                        ..GeneralizedEighOptions::default()
                    };
                    let result = solve(&a, &b, is_complex, options);
                    assert_values(&result.eigenvalues, expected, "subset boundaries");
                    assert_invariants(&a, &b, options, &result);
                }
            }
        }
    }
}

#[test]
fn homogeneous_extreme_scales_preserve_values_and_original_metrics() {
    for is_complex in [false, true] {
        let (a, b) = sample(4, is_complex);
        for problem_type in TYPES {
            let options = GeneralizedEighOptions {
                problem_type,
                ..GeneralizedEighOptions::default()
            };
            let reference = solve(&a, &b, is_complex, options);
            for (alpha, beta) in [
                (1e-150, 1e-150),
                (1e150, 1e150),
                (1e150, 1e-150),
                (1e-150, 1e150),
            ] {
                let factor = if problem_type == GeneralizedEigenType::Type1 {
                    alpha / beta
                } else {
                    alpha * beta
                };
                let expected: Vec<f64> = reference.eigenvalues.iter().map(|w| w * factor).collect();
                let a_scaled = scaled(&a, alpha);
                let b_scaled = scaled(&b, beta);
                let result = solve(&a_scaled, &b_scaled, is_complex, options);
                assert_values(&result.eigenvalues, &expected, "homogeneous scaling");
                assert_invariants(&a_scaled, &b_scaled, options, &result);
            }
        }
    }
}

#[test]
fn triangle_and_finiteness_policies_cover_both_inputs() {
    for lower in [false, true] {
        let (a, b) = sample(3, true);
        let reference = solve(&a, &b, true, GeneralizedEighOptions::default());
        for poison_b in [false, true] {
            let mut a = a.clone();
            let mut b = b.clone();
            let poisoned = if poison_b { &mut b } else { &mut a };
            let (i, j) = if lower { (0, 2) } else { (2, 0) };
            poisoned[i][j] = c(f64::NAN, f64::INFINITY);
            let options = GeneralizedEighOptions {
                lower,
                ..GeneralizedEighOptions::default()
            };
            assert_eq!(
                complex::eigh_generalized(&a, &b, options),
                Err(LinalgError::NonFiniteInput)
            );
            assert_eq!(
                eigh_generalized(&real(&a), &real(&b), options),
                Err(LinalgError::NonFiniteInput)
            );
            let options = GeneralizedEighOptions {
                decomposition: DecompOptions {
                    check_finite: false,
                    ..DecompOptions::default()
                },
                ..options
            };
            let result = solve(&a, &b, true, options);
            assert_values(
                &result.eigenvalues,
                &reference.eigenvalues,
                "unused triangle ignored",
            );
            assert_invariants(&a, &b, options, &result);
            assert!(eigh_generalized(&real(&a), &real(&b), options).is_ok());
            let hardened = GeneralizedEighOptions {
                decomposition: DecompOptions {
                    mode: RuntimeMode::Hardened,
                    check_finite: false,
                },
                ..options
            };
            assert_eq!(
                complex::eigh_generalized(&a, &b, hardened),
                Err(LinalgError::NonFiniteInput)
            );
            assert_eq!(
                eigh_generalized(&real(&a), &real(&b), hardened),
                Err(LinalgError::NonFiniteInput)
            );
            let (i, j) = if lower { (2, 0) } else { (0, 2) };
            a[i][j] = c(f64::NAN, 0.0);
            assert_eq!(
                complex::eigh_generalized(&a, &b, options),
                Err(LinalgError::NonFiniteInput)
            );
            assert_eq!(
                eigh_generalized(&real(&a), &real(&b), options),
                Err(LinalgError::NonFiniteInput)
            );
        }
    }
    let (mut a, b) = sample(3, true);
    a[0][0].im = f64::NAN;
    let strict = GeneralizedEighOptions {
        decomposition: DecompOptions {
            check_finite: false,
            ..DecompOptions::default()
        },
        ..GeneralizedEighOptions::default()
    };
    assert!(complex::eigh_generalized(&a, &b, strict).is_ok());
    assert_eq!(
        complex::eigh_generalized(&a, &b, GeneralizedEighOptions::default()),
        Err(LinalgError::NonFiniteInput)
    );
}

#[test]
fn invalid_metrics_shapes_subsets_and_unrepresentable_values_fail() {
    let a = [vec![2.0, 0.0], vec![0.0, 3.0]];
    let identity = [vec![1.0, 0.0], vec![0.0, 1.0]];
    let options = GeneralizedEighOptions::default();
    for b in [
        vec![vec![1.0, 0.0], vec![0.0, 0.0]],
        vec![vec![1.0, 2.0], vec![2.0, 1.0]],
    ] {
        assert!(matches!(
            eigh_generalized(&a, &b, options),
            Err(LinalgError::InvalidArgument { .. })
        ));
        assert!(matches!(
            complex::eigh_generalized(&as_complex(&a), &as_complex(&b), options),
            Err(LinalgError::InvalidArgument { .. })
        ));
    }
    assert_eq!(
        eigh_generalized(&[vec![1.0, 2.0]], &identity, options),
        Err(LinalgError::ExpectedSquareMatrix)
    );
    assert_eq!(
        eigh_generalized(&[vec![1.0], vec![1.0, 2.0]], &identity, options),
        Err(LinalgError::RaggedMatrix)
    );
    assert!(matches!(
        eigh_generalized(&a, &[vec![1.0]], options),
        Err(LinalgError::IncompatibleShapes { .. })
    ));
    for subset in [
        EigenvalueSubset::Index { start: 1, end: 0 },
        EigenvalueSubset::Index { start: 0, end: 2 },
        EigenvalueSubset::Value {
            lower: 1.0,
            upper: 1.0,
        },
        EigenvalueSubset::Value {
            lower: f64::NAN,
            upper: 2.0,
        },
    ] {
        let options = GeneralizedEighOptions { subset, ..options };
        assert!(matches!(
            eigh_generalized(&a, &identity, options),
            Err(LinalgError::InvalidArgument { .. })
        ));
        assert!(matches!(
            complex::eigh_generalized(&as_complex(&a), &as_complex(&identity), options),
            Err(LinalgError::InvalidArgument { .. })
        ));
    }
    assert!(
        eigh_generalized(&[], &[], options)
            .unwrap()
            .eigenvalues
            .is_empty()
    );
    assert!(
        complex::eigh_generalized(&[], &[], options)
            .unwrap()
            .eigenvalues
            .is_empty()
    );
    for (a, b) in [(1e300, 1e-300), (1e-300, 1e300)] {
        assert!(matches!(
            eigh_generalized(&[vec![a]], &[vec![b]], options),
            Err(LinalgError::ConvergenceFailure { .. })
        ));
        assert!(matches!(
            complex::eigh_generalized(&[vec![c(a, 0.0)]], &[vec![c(b, 0.0)]], options),
            Err(LinalgError::ConvergenceFailure { .. })
        ));
    }
}

#[test]
fn value_endpoints_survive_normal_and_subnormal_scale_rounding() {
    for is_complex in [false, true] {
        for n in [1, 3] {
            let mut a = vec![vec![c(0.0, 0.0); n]; n];
            let mut b = a.clone();
            for i in 0..n {
                a[i][i] = c((i + 1) as f64, 0.0);
                b[i][i] = c(49.0, 0.0);
            }
            let options = GeneralizedEighOptions {
                subset: EigenvalueSubset::Value {
                    lower: 0.0,
                    upper: 1.0 / 49.0,
                },
                ..GeneralizedEighOptions::default()
            };
            let result = solve(&a, &b, is_complex, options);
            assert_values(
                &result.eigenvalues,
                &[1.0 / 49.0],
                "inclusive scaled upper endpoint",
            );
            assert_invariants(&a, &b, options, &result);
        }

        let tiny = f64::from_bits(1);
        let a = [vec![c(tiny, 0.0)]];
        let b = [vec![c(0.75, 0.0)]];
        let options = GeneralizedEighOptions {
            subset: EigenvalueSubset::Value {
                lower: 0.0,
                upper: tiny,
            },
            ..GeneralizedEighOptions::default()
        };
        let result = solve(&a, &b, is_complex, options);
        // The physical eigenvalue rounds to the least subnormal. Comparing a
        // normwise residual at this quantization limit would be misleading.
        assert_eq!(result.eigenvalues, [tiny]);
        assert!((result.eigenvectors[0][0].norm_sqr() * 0.75 - 1.0).abs() < TOL);

        let empty = solve(
            &[vec![c(f64::MAX, 0.0)]],
            &[vec![c(0.5, 0.0)]],
            is_complex,
            GeneralizedEighOptions {
                subset: EigenvalueSubset::Value {
                    lower: 0.0,
                    upper: f64::MAX,
                },
                ..GeneralizedEighOptions::default()
            },
        );
        assert!(empty.eigenvalues.is_empty());
        assert_eq!(empty.eigenvectors, [Vec::<C64>::new()]);
    }
}

#[test]
fn unrequested_out_of_range_eigenvalues_do_not_reject_valid_subsets() {
    let a = as_complex(&[vec![1e200, 0.0], vec![0.0, 1e200]]);
    let b = as_complex(&[vec![1e100, 0.0], vec![0.0, 1e200]]);
    for is_complex in [false, true] {
        for problem_type in [GeneralizedEigenType::Type2, GeneralizedEigenType::Type3] {
            for subset in [
                EigenvalueSubset::Index { start: 0, end: 0 },
                EigenvalueSubset::Value {
                    lower: 0.0,
                    upper: 1.1e300,
                },
            ] {
                let options = GeneralizedEighOptions {
                    problem_type,
                    subset,
                    ..GeneralizedEighOptions::default()
                };
                let result = solve(&a, &b, is_complex, options);
                assert_values(&result.eigenvalues, &[1e300], "representable subset");
                assert_invariants(&a, &b, options, &result);
            }
            let options = GeneralizedEighOptions {
                problem_type,
                ..GeneralizedEighOptions::default()
            };
            assert!(matches!(
                eigh_generalized(&real(&a), &real(&b), options),
                Err(LinalgError::ConvergenceFailure { .. })
            ));
            assert!(matches!(
                complex::eigh_generalized(&a, &b, options),
                Err(LinalgError::ConvergenceFailure { .. })
            ));
        }
    }
}

#[test]
fn reductions_that_would_erase_nonzero_products_return_range_errors() {
    // All physical eigenvalues fit binary64, but independent A/B normalization
    // would underflow a product in either the first or second congruence GEMM.
    // The supported outcome is an honest error, never a fabricated zero root.
    for (a_diagonal, b_diagonal) in [
        ([1e200, 1e-100, 1.0], [1e-100, 1e200, 1.0]),
        ([1e200, 1e-100, 1e-100], [1e-100, 1e200, 1e-100]),
    ] {
        let mut a = vec![vec![0.0; 3]; 3];
        let mut b = a.clone();
        for i in 0..3 {
            a[i][i] = a_diagonal[i];
            b[i][i] = b_diagonal[i];
        }
        for problem_type in [GeneralizedEigenType::Type2, GeneralizedEigenType::Type3] {
            let options = GeneralizedEighOptions {
                problem_type,
                ..GeneralizedEighOptions::default()
            };
            assert!(matches!(
                eigh_generalized(&a, &b, options),
                Err(LinalgError::ConvergenceFailure { .. })
            ));
            assert!(matches!(
                complex::eigh_generalized(&as_complex(&a), &as_complex(&b), options),
                Err(LinalgError::ConvergenceFailure { .. })
            ));
        }
    }
}

#[test]
fn triangular_reductions_refuse_nonzero_division_underflow() {
    // A wide-range B cannot be normalized without erasing its small diagonal.
    // The first type-1 triangular solve would then drop 1e-300 / 1e100.
    let a = [
        vec![1e-100, 0.0, 0.0],
        vec![0.0, 1e-100, 0.0],
        vec![0.0, 0.0, 1e200],
    ];
    let b = [
        vec![1e200, 0.0, 0.0],
        vec![0.0, 1e-200, 0.0],
        vec![0.0, 0.0, 1e200],
    ];
    let options = GeneralizedEighOptions::default();
    assert!(matches!(
        eigh_generalized(&a, &b, options),
        Err(LinalgError::ConvergenceFailure { .. })
    ));
    assert!(matches!(
        complex::eigh_generalized(&as_complex(&a), &as_complex(&b), options),
        Err(LinalgError::ConvergenceFailure { .. })
    ));
}

struct OracleCase {
    name: String,
    a: ComplexMatrix,
    b: ComplexMatrix,
    is_complex: bool,
    options: GeneralizedEighOptions,
}

fn oracle_cases() -> Vec<OracleCase> {
    let mut cases = Vec::new();
    for is_complex in [false, true] {
        for n in [2, 5] {
            let (a, b) = sample(n, is_complex);
            for problem_type in TYPES {
                for lower in [false, true] {
                    for (variant, subset) in [
                        EigenvalueSubset::All,
                        EigenvalueSubset::Index { start: 0, end: 1 },
                        EigenvalueSubset::Value {
                            lower: -0.5,
                            upper: 1.0,
                        },
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let mut a = a.clone();
                        let mut b = b.clone();
                        // The irrelevant triangle deliberately disagrees.
                        let (i, j) = if lower { (0, 1) } else { (1, 0) };
                        a[i][j] = c(93.0, if is_complex { -17.0 } else { 0.0 });
                        b[i][j] = c(-81.0, if is_complex { 29.0 } else { 0.0 });
                        cases.push(OracleCase {
                            name: format!("complex={is_complex}/n={n}/{problem_type:?}/lower={lower}/subset={variant}"),
                            a,
                            b,
                            is_complex,
                            options: GeneralizedEighOptions {
                                problem_type,
                                lower,
                                subset,
                                eigvals_only: variant == 2 && !lower,
                                ..GeneralizedEighOptions::default()
                            },
                        });
                    }
                }
            }
        }
        let (a, b) = sample(3, is_complex);
        for problem_type in TYPES {
            for (alpha, beta) in [(1e80, 1e-80), (1e-80, 1e80)] {
                cases.push(OracleCase {
                    name: format!(
                        "scaled/complex={is_complex}/{problem_type:?}/{alpha:e}/{beta:e}"
                    ),
                    a: scaled(&a, alpha),
                    b: scaled(&b, beta),
                    is_complex,
                    options: GeneralizedEighOptions {
                        problem_type,
                        ..GeneralizedEighOptions::default()
                    },
                });
            }
        }
    }
    assert_eq!(cases.len(), 84);
    cases
}

const ORACLE: &str = r#"
import json, sys
try:
    import numpy as np
    import scipy
    import scipy.linalg as la
except ImportError as error:
    print('FSCI_ORACLE_UNAVAILABLE: ' + str(error), file=sys.stderr)
    sys.exit(85)
if np.__version__ != '2.4.3' or scipy.__version__ != '1.17.1':
    print('FSCI_ORACLE_UNAVAILABLE: expected NumPy 2.4.3 / SciPy 1.17.1; got '
          + np.__version__ + ' / ' + scipy.__version__, file=sys.stderr)
    sys.exit(85)
results = []
for case in json.load(sys.stdin):
    def matrix(name):
        z = np.asarray(case[name], dtype=float)
        return z[:, :, 0] + 1j*z[:, :, 1] if case['complex'] else z[:, :, 0]
    kwargs = dict(type=case['type'], lower=case['lower'], eigvals_only=case['eigvals_only'])
    if 'index' in case:
        kwargs['subset_by_index'] = case['index']
    if 'value' in case:
        kwargs['subset_by_value'] = case['value']
    result = la.eigh(matrix('a'), matrix('b'), **kwargs)
    values = result if case['eigvals_only'] else result[0]
    results.append(values.tolist())
print(json.dumps(results, allow_nan=False))
"#;

#[test]
fn live_scipy_generalized_eigh_matches_all_types_and_selections() {
    let cases = oracle_cases();
    let encode = |a: &[Vec<C64>]| -> Vec<Vec<[f64; 2]>> {
        a.iter()
            .map(|row| row.iter().map(|z| [z.re, z.im]).collect())
            .collect()
    };
    let inputs: Vec<Value> = cases
        .iter()
        .map(|case| {
            let mut entry = json!({
                "a": encode(&case.a), "b": encode(&case.b), "complex": case.is_complex,
                "type": match case.options.problem_type {
                    GeneralizedEigenType::Type1 => 1,
                    GeneralizedEigenType::Type2 => 2,
                    GeneralizedEigenType::Type3 => 3,
                },
                "lower": case.options.lower, "eigvals_only": case.options.eigvals_only,
            });
            match case.options.subset {
                EigenvalueSubset::All => {}
                EigenvalueSubset::Index { start, end } => entry["index"] = json!([start, end]),
                EigenvalueSubset::Value { lower, upper } => entry["value"] = json!([lower, upper]),
            }
            entry
        })
        .collect();
    let required = std::env::var_os("FSCI_REQUIRE_SCIPY_ORACLE").is_some();
    let python = std::env::var("SCIPY_PYTHON").unwrap_or_else(|_| "python3".into());
    let spawned = Command::new(&python)
        .args(["-c", ORACLE])
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(error) if !required && error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("SKIP: pinned SciPy interpreter unavailable: {python}");
            return;
        }
        Err(error) => panic!("cannot run pinned SciPy interpreter {python}: {error}"),
    };
    let written = child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&inputs).unwrap());
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.code() == Some(85) && !required {
        eprintln!("SKIP: {stderr}");
        return;
    }
    assert!(output.status.success(), "SciPy oracle failed: {stderr}");
    written.expect("failed to send all cases to the SciPy oracle");
    let expected: Vec<Vec<f64>> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        expected.len(),
        84,
        "oracle must return every requested case"
    );
    let mut comparisons = 0;
    for (case, expected) in cases.iter().zip(&expected) {
        let result = solve(&case.a, &case.b, case.is_complex, case.options);
        assert_values(&result.eigenvalues, expected, &case.name);
        assert_invariants(&case.a, &case.b, case.options, &result);
        comparisons += 1;
    }
    assert_eq!(comparisons, 84);
    eprintln!("generalized_eigh: {comparisons} live SciPy 1.17.1 / NumPy 2.4.3 comparisons passed");
}
