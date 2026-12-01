//! Dense real solves with a shared factorization and multiple right-hand sides.
use super::{
    ChoFactorResult, LinalgError, LinalgTrace, LinalgWarning, LuFactorResult, LuFactorStorage,
    RuntimeMode, TriangularSolveOptions, TriangularTranspose, emit_trace, hardened_dimension_check,
    matrix_shape, rcond_warning, validate_finite_matrix,
};
use nalgebra::DVector;

/// Solution of a dense matrix right-hand side. Column `j` solves the system
/// for column `j` of the input. Conditioning warnings apply to every column.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixSolveResult {
    pub x: Vec<Vec<f64>>,
    pub warning: Option<LinalgWarning>,
}

fn rhs_width(n: usize, b: &[Vec<f64>]) -> Result<usize, LinalgError> {
    let (rows, cols) = matrix_shape(b)?;
    if rows != n {
        return Err(LinalgError::IncompatibleShapes {
            a_shape: (n, n),
            b_len: rows,
        });
    }
    Ok(cols)
}

// Each coefficient is read once for an entire contiguous row of right-hand
// sides. The accessor borrows the original factors in their native layout.
fn substitute(
    x: &mut [Vec<f64>],
    lower: bool,
    unit_diagonal: bool,
    entry: impl Fn(usize, usize) -> f64,
) -> Result<(), LinalgError> {
    let n = x.len();
    for step in 0..n {
        let i = if lower { step } else { n - 1 - step };
        let (before, rest) = x.split_at_mut(i);
        let (row, after) = rest.split_first_mut().expect("i is a row index");
        let (known_rows, offset) = if lower { (before, 0) } else { (after, i + 1) };
        for (j, solved) in known_rows.iter().enumerate() {
            let aij = entry(i, offset + j);
            for (value, &prev) in row.iter_mut().zip(solved) {
                *value -= aij * prev;
            }
        }
        if !unit_diagonal {
            let diag = entry(i, i);
            if diag == 0.0 {
                return Err(LinalgError::SingularMatrix);
            }
            for value in row {
                *value /= diag;
            }
        }
    }
    Ok(())
}

/// Solve `op(A) X = B` with a triangular `A` and an n-by-k `B`, using
/// the same triangle, transpose, unit-diagonal and finite-check options as
/// [`super::solve_triangular`].
pub fn solve_triangular_matrix(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    options: TriangularSolveOptions,
) -> Result<MatrixSolveResult, LinalgError> {
    let (n, m) = matrix_shape(a)?;
    if n != m {
        return Err(LinalgError::ExpectedSquareMatrix);
    }
    let width = rhs_width(n, b)?;
    hardened_dimension_check(options.mode, n, n)?;
    hardened_dimension_check(options.mode, n, width)?;
    validate_finite_matrix(a, options.mode, options.check_finite)?;
    validate_finite_matrix(b, options.mode, options.check_finite)?;
    let mut x = b.to_vec();
    if width != 0 {
        if options.trans == TriangularTranspose::NoTranspose {
            substitute(&mut x, options.lower, options.unit_diagonal, |i, j| {
                a[i][j]
            })?;
        } else {
            substitute(&mut x, !options.lower, options.unit_diagonal, |i, j| {
                a[j][i]
            })?;
        }
    }
    emit_trace(LinalgTrace {
        operation: "solve_triangular_matrix",
        matrix_size: (n, n),
        mode: options.mode,
        rcond: None,
        warning: None,
        error: None,
    });
    Ok(MatrixSolveResult { x, warning: None })
}

/// Solve `op(A) X = B` using a [`super::lu_factor`] result, with one
/// right-hand side per column of `B`. For real factors, transpose and
/// conjugate transpose are equivalent.
pub fn lu_solve_matrix(
    factor: &LuFactorResult,
    b: &[Vec<f64>],
    trans: TriangularTranspose,
) -> Result<MatrixSolveResult, LinalgError> {
    let n = factor.n;
    let width = rhs_width(n, b)?;
    validate_finite_matrix(b, RuntimeMode::Strict, true)?;
    let x = if width == 0 {
        b.to_vec()
    } else {
        match &factor.storage {
            LuFactorStorage::Nalgebra(lu) => {
                let mut perm = DVector::from_iterator(n, 0..n);
                lu.p().permute_rows(&mut perm);
                solve_pivoted(b, trans, perm.as_slice(), |i, j| lu.lu_internal()[(i, j)])?
            }
            LuFactorStorage::Flat(lu) => {
                solve_pivoted(b, trans, &lu.perm, |i, j| lu.data[i * n + j])?
            }
        }
    };
    let rcond = factor.rcond_estimate;
    emit_trace(LinalgTrace {
        operation: "lu_solve_matrix",
        matrix_size: (n, n),
        mode: RuntimeMode::Strict,
        rcond: Some(rcond),
        warning: None,
        error: None,
    });
    Ok(MatrixSolveResult {
        x,
        warning: rcond_warning(rcond),
    })
}

// P A = L U. Permute B before a normal solve and undo the permutation
// after a transposed solve. Moving row buffers avoids copying solved columns.
fn solve_pivoted(
    b: &[Vec<f64>],
    trans: TriangularTranspose,
    perm: &[usize],
    entry: impl Fn(usize, usize) -> f64,
) -> Result<Vec<Vec<f64>>, LinalgError> {
    if trans == TriangularTranspose::NoTranspose {
        let mut x: Vec<_> = perm.iter().map(|&i| b[i].clone()).collect();
        substitute(&mut x, true, true, &entry)?;
        substitute(&mut x, false, false, entry)?;
        Ok(x)
    } else {
        let mut y = b.to_vec();
        let transpose = |i, j| entry(j, i);
        substitute(&mut y, true, false, transpose)?;
        substitute(&mut y, false, true, transpose)?;
        let mut x = vec![Vec::new(); b.len()];
        for (&i, row) in perm.iter().zip(y) {
            x[i] = row;
        }
        Ok(x)
    }
}

/// Solve `A X = B` from a [`super::cho_factor`] result, with an n-by-k
/// matrix of right-hand sides. Both substitutions share the stored lower factor.
pub fn cho_solve_matrix(
    factor: &ChoFactorResult,
    b: &[Vec<f64>],
) -> Result<MatrixSolveResult, LinalgError> {
    let n = factor.n;
    let width = rhs_width(n, b)?;
    validate_finite_matrix(b, RuntimeMode::Strict, true)?;
    let mut x = b.to_vec();
    if width != 0 {
        substitute(&mut x, true, false, |i, j| factor.l_flat[i * n + j])?;
        substitute(&mut x, false, false, |i, j| factor.l_flat[j * n + i])?;
    }
    emit_trace(LinalgTrace {
        operation: "cho_solve_matrix",
        matrix_size: (n, n),
        mode: RuntimeMode::Strict,
        rcond: None,
        warning: None,
        error: None,
    });
    Ok(MatrixSolveResult { x, warning: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DecompOptions, cho_factor, lu_factor, lu_factor_blocked};

    fn check(actual: &[Vec<f64>], expected: &[Vec<f64>]) {
        assert_eq!(actual.len(), expected.len());
        for (row, reference) in actual.iter().zip(expected) {
            assert_eq!(row.len(), reference.len());
            for (&got, &want) in row.iter().zip(reference) {
                assert!((got - want).abs() < 2e-14, "{actual:?}");
            }
        }
    }

    #[test]
    fn lu_matrix_rhs_applies_pivots_in_both_directions() {
        // The two interchanges form a three-cycle. P and its inverse differ.
        let a = [vec![0.0, 2.0, 1.0], vec![0.0, 1.0, 4.0], vec![5.0, 0.0, 2.0]];
        let x = [vec![1.0, 2.0], vec![-1.0, 3.0], vec![2.0, -2.0]];
        let b = [vec![0.0, 4.0], vec![7.0, -5.0], vec![9.0, 6.0]];
        let bt = [vec![10.0, -10.0], vec![1.0, 7.0], vec![1.0, 10.0]];
        let small = crate::lu_factor_with_flat_threshold(&a, DecompOptions::default(), usize::MAX)
            .unwrap();
        let flat = LuFactorResult {
            storage: LuFactorStorage::Flat(lu_factor_blocked(&a).unwrap()),
            ..small.clone()
        };
        for factor in [&small, &flat] {
            let solved = lu_solve_matrix(factor, &b, TriangularTranspose::NoTranspose).unwrap();
            check(&solved.x, &x);
            for trans in [
                TriangularTranspose::Transpose,
                TriangularTranspose::ConjugateTranspose,
            ] {
                check(&lu_solve_matrix(factor, &bt, trans).unwrap().x, &x);
            }
            let empty = vec![Vec::<f64>::new(); 3];
            let solved = lu_solve_matrix(factor, &empty, TriangularTranspose::Transpose).unwrap();
            assert_eq!(solved.x, empty);
        }
    }

    #[test]
    fn triangular_matrix_rhs_respects_ignored_triangle_and_unit_diagonal() {
        let a = [vec![99.0, 11.0], vec![2.0, -7.0]];
        let x = [vec![3.0, -1.0], vec![1.0, 2.0]];
        for (trans, b) in [
            (
                TriangularTranspose::NoTranspose,
                [vec![3.0, -1.0], vec![7.0, 0.0]],
            ),
            (
                TriangularTranspose::Transpose,
                [vec![5.0, 3.0], vec![1.0, 2.0]],
            ),
        ] {
            let solved = solve_triangular_matrix(
                &a,
                &b,
                TriangularSolveOptions {
                    trans,
                    unit_diagonal: true,
                    lower: true,
                    ..Default::default()
                },
            )
            .unwrap();
            check(&solved.x, &x);
        }
    }

    #[test]
    fn cholesky_matrix_rhs_and_validation() {
        let factor = cho_factor(
            &[vec![4.0, 2.0], vec![2.0, 5.0]],
            DecompOptions::default(),
        )
        .unwrap();
        let solved = cho_solve_matrix(&factor, &[vec![10.0, 8.0], vec![1.0, 12.0]]).unwrap();
        check(&solved.x, &[vec![3.0, 1.0], vec![-1.0, 2.0]]);
        assert!(matches!(
            cho_solve_matrix(&factor, &[vec![1.0], vec![]]),
            Err(LinalgError::RaggedMatrix)
        ));
        assert!(matches!(
            cho_solve_matrix(&factor, &[vec![1.0]]),
            Err(LinalgError::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            cho_solve_matrix(&factor, &[vec![1.0], vec![f64::NAN]]),
            Err(LinalgError::NonFiniteInput)
        ));
        let singular = lu_factor(
            &[vec![1.0, 2.0], vec![2.0, 4.0]],
            DecompOptions::default(),
        )
        .unwrap();
        assert!(matches!(
            lu_solve_matrix(
                &singular,
                &[vec![1.0], vec![2.0]],
                TriangularTranspose::NoTranspose,
            ),
            Err(LinalgError::SingularMatrix)
        ));
    }
}
