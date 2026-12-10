use crate::construct::eye;
use crate::formats::{CsrMatrix, SparseError, SparseResult};
use crate::linalg::{LuOptions, spmm, spsolve_sparse_rhs};
use crate::ops::{FormatConvertible, add_csr, scale_csr, sub_csr};

// For highly nonnormal inputs ||A|| can overestimate the necessary scaling by
// hundreds of powers of two. The Padé [7/7] backward error begins with A^15.
// Every even power starting at 14 is a product of powers 6 and 8, so the
// larger of their rooted norms bounds the tail relative to A (Higham and
// Al-Mohy). Absolute powers also bound the effects of cancellation. Their
// column sums are found by eight sparse matvecs, without forming any powers.
fn power_bound_squarings(a: &CsrMatrix, norm_steps: i32, theta: f64) -> i32 {
    if norm_steps < 8 {
        return norm_steps;
    }
    let n = a.shape().rows;
    let mut sums = vec![1.0; n];
    let mut next = vec![0.0; n];
    let mut steps = 0.0_f64;
    for k in 1..=8 {
        next.fill(0.0);
        for (row, &sum) in sums.iter().enumerate() {
            for i in a.indptr()[row]..a.indptr()[row + 1] {
                next[a.indices()[i]] += sum * a.data()[i].abs();
            }
        }
        let norm = next.iter().copied().fold(0.0, f64::max);
        if !norm.is_finite() {
            return norm_steps;
        }
        if k == 6 || k == 8 {
            steps = steps.max(norm.log2() / f64::from(k) - theta.log2());
        }
        // Leave headroom in the computed matrix powers for the Padé sums.
        steps = steps.max((norm.log2() - 1018.0) / f64::from(k));
        std::mem::swap(&mut sums, &mut next);
    }
    norm_steps.min(steps.ceil() as i32)
}

// The adjacent entry of exp(t T), for triangular T, is
// t*b*exp(max(t*x,t*y)) * (1-exp(-|t*x-t*y|))/|t*x-t*y|.
// expm1 avoids cancellation when the diagonal entries nearly coincide. Keep
// the ORIGINAL b: t*b can underflow even when the final exponential entry is
// normal. The log fallback also handles exp(t*x) underflow rescued by a large b.
fn triangular_exp_entry(x: f64, y: f64, b: f64, scale: f64) -> f64 {
    if b == 0.0 {
        return b;
    }
    let x = scale * x;
    let y = scale * y;
    let high = x.max(y);
    let gap = (x - y).abs();
    let divided_difference = if gap == 0.0 {
        1.0
    } else {
        -(-gap).exp_m1() / gap
    };
    let weight = scale * divided_difference;
    let coefficient = b * weight;
    let exponential = high.exp();
    let value = coefficient * exponential;
    if weight.is_normal() && coefficient.is_normal() && exponential.is_normal() && value.is_finite()
    {
        return value;
    }

    let log_difference = if gap == 0.0 {
        0.0
    } else {
        (-(-gap).exp_m1()).ln() - gap.ln()
    };
    (b.abs().ln() + scale.ln() + high + log_difference)
        .exp()
        .copysign(b)
}

// Higham's triangular scaling/squaring correction. Correct both the diagonal
// and its adjacent offdiagonal before the next sparse product: a Padé entry
// rounded to zero cannot be recovered by squaring alone. Normally the entries
// are already present, so updates are in place. If sparse zero elimination
// removed one, merge the missing entries in a single linear pass.
fn restore_triangular_entries(
    result: &mut CsrMatrix,
    diagonal: &[f64],
    adjacent: &[f64],
    upper: bool,
    scale: f64,
) {
    let mut missing = Vec::new();
    let mut restore = |row: usize, col: usize, value: f64| {
        let start = result.indptr[row];
        let end = result.indptr[row + 1];
        // spmm may emit a deduplicated row in reverse encounter order.
        match result.indices[start..end].iter().position(|&c| c == col) {
            Some(offset) => result.data[start + offset] = value,
            None if value != 0.0 => missing.push((row, col, value)),
            None => {}
        }
    };
    for (row, &value) in diagonal.iter().enumerate() {
        if !upper && row > 0 {
            restore(
                row,
                row - 1,
                triangular_exp_entry(value, diagonal[row - 1], adjacent[row - 1], scale),
            );
        }
        restore(row, row, (scale * value).exp());
        if upper && row + 1 < diagonal.len() {
            restore(
                row,
                row + 1,
                triangular_exp_entry(value, diagonal[row + 1], adjacent[row], scale),
            );
        }
    }
    if missing.is_empty() {
        return;
    }

    let shape = result.shape();
    let mut data = Vec::with_capacity(result.nnz() + missing.len());
    let mut indices = Vec::with_capacity(data.capacity());
    let mut indptr = Vec::with_capacity(shape.rows + 1);
    let mut corrections = missing.into_iter().peekable();
    indptr.push(0);
    for row in 0..shape.rows {
        let start = result.indptr[row];
        let end = result.indptr[row + 1];
        indices.extend_from_slice(&result.indices[start..end]);
        data.extend_from_slice(&result.data[start..end]);
        while corrections.peek().is_some_and(|&(r, _, _)| r == row) {
            let (_, col, value) = corrections.next().expect("peeked correction");
            indices.push(col);
            data.push(value);
        }
        indptr.push(data.len());
    }
    // Original rows are duplicate-free, and only absent columns were appended.
    // Appending does not promise sorted indices; retain the correct metadata.
    *result = CsrMatrix::from_components_unchecked(shape, data, indices, indptr);
    result.canonical.deduplicated = true;
}

/// Matrix exponential of a finite, real, square CSR matrix, returned in CSR storage.
///
/// The diagonal case needs linear work and storage. For other matrices, a
/// scaled degree-seven Padé approximant uses sparse products and one sparse LU
/// factorization for all columns, followed by repeated squaring. Factor and
/// output fill depend on the matrix. Triangular diagonal and adjacent entries
/// are restored from the original values after scaling and each square. For
/// just `exp(A) b`, use
/// [`crate::expm_multiply`] to avoid constructing these columns.
pub fn expm_sparse(a: &CsrMatrix) -> SparseResult<CsrMatrix> {
    let shape = a.shape();
    if !shape.is_square() {
        return Err(SparseError::InvalidShape {
            message: "expm_sparse requires a square matrix".into(),
        });
    }
    let nonfinite = || SparseError::NonFiniteInput {
        message: "expm_sparse encountered a non-finite value".into(),
    };
    if a.data().iter().any(|v| !v.is_finite()) {
        return Err(nonfinite());
    }
    // Coalesce before measuring the norm or deciding that the matrix is diagonal.
    let canonical;
    let a = if a.canonical_meta().sorted_indices && a.canonical_meta().deduplicated {
        a
    } else {
        canonical = a.to_coo()?.to_csr()?;
        &canonical
    };
    let mut max_entry = 0.0f64;
    let mut upper = true;
    let mut lower = true;
    for row in 0..shape.rows {
        for i in a.indptr()[row]..a.indptr()[row + 1] {
            let v = a.data()[i];
            if !v.is_finite() {
                return Err(nonfinite());
            }
            max_entry = max_entry.max(v.abs());
            if v != 0.0 {
                upper &= row <= a.indices()[i];
                lower &= row >= a.indices()[i];
            }
        }
    }
    if upper && lower {
        let mut indptr = vec![0];
        let mut indices = Vec::with_capacity(shape.rows);
        let mut data = Vec::with_capacity(shape.rows);
        for row in 0..shape.rows {
            let value = (a.indptr()[row]..a.indptr()[row + 1])
                .find(|&i| a.indices()[i] == row)
                .map_or(1.0, |i| a.data()[i].exp());
            if !value.is_finite() {
                return Err(nonfinite());
            }
            if value != 0.0 {
                indices.push(row);
                data.push(value);
            }
            indptr.push(data.len());
        }
        return Ok(CsrMatrix::from_components_trusted_canonical(
            shape, data, indices, indptr,
        ));
    }

    // Compute log2(||A||_1) without overflowing the column sums.
    let mut col_sums = vec![0.0; shape.cols];
    for (&col, &value) in a.indices().iter().zip(a.data()) {
        col_sums[col] += value.abs() / max_entry;
    }
    let max_sum = col_sums.into_iter().fold(0.0, f64::max);
    // Higham's double-precision backward error threshold for Padé [7/7].
    let theta = 0.950_417_899_616_293_2_f64;
    let squarings = (max_entry.log2() + max_sum.log2() - theta.log2())
        .ceil()
        .max(0.0) as i32;
    let squarings = power_bound_squarings(a, squarings, theta);
    // exp2 keeps subnormal powers of two representable when s exceeds 1022.
    let scaled = scale_csr(a, (-f64::from(squarings)).exp2())?;
    let ident = eye(shape.rows)?;
    let a2 = spmm(&scaled, &scaled);
    let a4 = spmm(&a2, &a2);
    let a6 = spmm(&a4, &a2);
    let polynomial = |coeff: [f64; 4]| -> SparseResult<CsrMatrix> {
        let mut result = scale_csr(&ident, coeff[0] / 17_297_280.0)?;
        for (power, coefficient) in [&a2, &a4, &a6].into_iter().zip(&coeff[1..]) {
            result = add_csr(&result, &scale_csr(power, *coefficient / 17_297_280.0)?)?;
        }
        Ok(result)
    };
    let v = polynomial([17_297_280.0, 1_995_840.0, 25_200.0, 56.0])?;
    let u = spmm(
        &scaled,
        &polynomial([8_648_640.0, 277_200.0, 1_512.0, 1.0])?,
    );
    let numerator = add_csr(&v, &u)?.to_csc()?;
    let denominator = sub_csr(&v, &u)?.to_csc()?;
    let mut result =
        spsolve_sparse_rhs(&denominator, &numerator, LuOptions::default())?.to_csr()?;
    let mut diagonal = Vec::new();
    let mut adjacent = Vec::new();
    if upper || lower {
        diagonal.resize(shape.rows, 0.0);
        adjacent.resize(shape.rows.saturating_sub(1), 0.0);
        for row in 0..shape.rows {
            for i in a.indptr()[row]..a.indptr()[row + 1] {
                let col = a.indices()[i];
                if col == row {
                    diagonal[row] = a.data()[i];
                } else if upper && col == row + 1 {
                    adjacent[row] = a.data()[i];
                } else if lower && row == col + 1 {
                    adjacent[col] = a.data()[i];
                }
            }
        }
    }
    for remaining in (0..=squarings).rev() {
        if !diagonal.is_empty() {
            let scale = (-f64::from(remaining)).exp2();
            restore_triangular_entries(&mut result, &diagonal, &adjacent, upper, scale);
        }
        if result.data().iter().any(|v| !v.is_finite()) {
            return Err(nonfinite());
        }
        if remaining > 0 {
            result = spmm(&result, &result);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape2D;

    fn triangular_pair(x: f64, y: f64, b: f64, upper: bool) -> CsrMatrix {
        let (data, indices, indptr) = if upper {
            (vec![x, b, y], vec![0, 1, 1], vec![0, 2, 3])
        } else {
            (vec![x, b, y], vec![0, 0, 1], vec![0, 1, 3])
        };
        CsrMatrix::from_components(Shape2D::new(2, 2), data, indices, indptr, true).unwrap()
    }

    fn entry(a: &CsrMatrix, row: usize, col: usize) -> f64 {
        (a.indptr()[row]..a.indptr()[row + 1])
            .find(|&i| a.indices()[i] == col)
            .map_or(0.0, |i| a.data()[i])
    }

    fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual / expected - 1.0).abs() <= tolerance,
            "actual={actual:e}, expected={expected:e}"
        );
    }

    #[test]
    fn triangular_exponential_recovers_scaled_away_subnormal_entries() {
        // exp(d I + N) = exp(d) (I + N) when N^2 = 0. With d=709,
        // the initial scaling loses b completely, although its final entry
        // is about 8.2e-14. SciPy 1.17.0 sparse expm agrees with this identity.
        for upper in [true, false] {
            for b in [1e-321, -1e-321, f64::from_bits(1)] {
                let a = triangular_pair(709.0, 709.0, b, upper);
                let result = expm_sparse(&a).unwrap();
                let (row, col) = if upper { (0, 1) } else { (1, 0) };
                assert_relative(entry(&result, row, col), b * 709.0_f64.exp(), 2e-13);
                assert_eq!(entry(&result, col, row), 0.0);
                assert_eq!(entry(&result, 0, 0), 709.0_f64.exp());
                assert_eq!(entry(&result, 1, 1), 709.0_f64.exp());
            }
        }
    }

    #[test]
    fn triangular_exponential_preserves_finite_entries_with_underflowed_diagonal() {
        // 100-digit mpmath: 1e300 * (exp(-1000) - exp(-1001)).
        // Both scalar exponentials underflow in f64, but their product with
        // b is a normal, representable offdiagonal of the matrix exponential.
        let expected = 3.208_617_974_909_752_4e-135;
        for upper in [true, false] {
            let a = triangular_pair(-1000.0, -1001.0, 1e300, upper);
            let result = expm_sparse(&a).unwrap();
            let (row, col) = if upper { (0, 1) } else { (1, 0) };
            assert_relative(entry(&result, row, col), expected, 2e-13);
            assert_eq!(entry(&result, 0, 0), 0.0);
            assert_eq!(entry(&result, 1, 1), 0.0);
        }
    }

    #[test]
    fn triangular_divided_difference_is_stable_for_near_and_wide_diagonal_gaps() {
        let near = 1.0 + 1e-12;
        assert_relative(
            triangular_exp_entry(1.0, near, 2.0, 1.0),
            2.0 * ((1.0 + near) / 2.0).exp(),
            5e-15,
        );
        // exp(700)-exp(-700) rounds to exp(700), while sinh(1400)
        // would overflow. The divided difference remains representable.
        assert_relative(
            triangular_exp_entry(700.0, -700.0, 1e5, 1.0),
            (1e5 / 1400.0) * 700.0_f64.exp(),
            5e-15,
        );
        // The denominator is huge, so the product is finite even though
        // computing b*exp(709) first would overflow.
        assert_relative(
            triangular_exp_entry(709.0, -1e308, 1e308, 1.0),
            709.0_f64.exp(),
            2e-13,
        );
    }

    #[test]
    fn triangular_three_by_three_preserves_higher_offdiagonals() {
        // N^3 = 0: exp(d I + N) = exp(d) (I + N + N^2/2).
        // Adjacent-entry restoration must feed the next square without
        // replacing the higher offdiagonal computed by sparse multiplication.
        let a = CsrMatrix::from_components(
            Shape2D::new(3, 3),
            vec![3.0, 2.0, 3.0, -4.0, 3.0],
            vec![0, 1, 1, 2, 2],
            vec![0, 2, 4, 5],
            true,
        )
        .unwrap();
        let result = expm_sparse(&a).unwrap();
        let e = 3.0_f64.exp();
        for i in 0..3 {
            assert_eq!(entry(&result, i, i), e);
        }
        assert_relative(entry(&result, 0, 1), 2.0 * e, 5e-15);
        assert_relative(entry(&result, 1, 2), -4.0 * e, 5e-15);
        assert_relative(entry(&result, 0, 2), -4.0 * e, 2e-14);
    }

    #[test]
    fn triangular_restoration_accepts_unsorted_rows_and_reinserts_missing_entries() {
        let mut result = CsrMatrix::from_components(
            Shape2D::new(3, 3),
            vec![8.0, 1.0, 2.0, 1.0],
            vec![2, 0, 2, 1],
            vec![0, 2, 4, 4],
            false,
        )
        .unwrap();
        restore_triangular_entries(&mut result, &[0.0; 3], &[2.0, 3.0], true, 1.0);
        assert_eq!(result.nnz(), 6);
        for i in 0..3 {
            assert_eq!(entry(&result, i, i), 1.0);
        }
        assert_eq!(entry(&result, 0, 1), 2.0);
        assert_eq!(entry(&result, 1, 2), 3.0);
        assert_eq!(entry(&result, 0, 2), 8.0);
        assert!(!result.canonical_meta().sorted_indices);
        assert!(result.canonical_meta().deduplicated);
        let canonical = result.to_coo().unwrap().to_csr().unwrap();
        assert_eq!(canonical.nnz(), result.nnz());
    }

    #[test]
    fn noncanonical_nonsymmetric_input_matches_scipy() {
        // scipy.sparse.linalg.expm on [[1,-2,0],[3,0,4],[0,-1,1]]
        let a = CsrMatrix::from_components(
            Shape2D::new(3, 3),
            vec![-3., 1., 1., 4., 3., -1., 1.],
            vec![1, 0, 1, 2, 0, 1, 2],
            vec![0, 3, 5, 7],
            false,
        )
        .unwrap();
        let expected = [
            [
                0.10128461237556932,
                -0.020162185096168513,
                -3.489329621444633,
            ],
            [
                0.03024327764425306,
                -1.6534612908948312,
                0.040324370192336666,
            ],
            [
                -1.3084986080417371,
                -0.010081092548084194,
                0.9736170177367285,
            ],
        ];
        let result = expm_sparse(&a).unwrap();
        assert_eq!(result.nnz(), 9);
        for (row, expected_row) in expected.iter().enumerate() {
            for j in result.indptr()[row]..result.indptr()[row + 1] {
                assert!((result.data()[j] - expected_row[result.indices()[j]]).abs() < 2e-13);
            }
        }
    }

    #[test]
    fn disparate_reciprocal_entries_preserve_both_directions() {
        // A^2 = I, so exp(A) = cosh(1) I + sinh(1) A.
        let a = CsrMatrix::from_components(
            Shape2D::new(2, 2),
            vec![1e40, 1e-40],
            vec![1, 0],
            vec![0, 1, 2],
            false,
        )
        .unwrap();
        let result = expm_sparse(&a).unwrap();
        let expected = [
            [1.0_f64.cosh(), 1e40 * 1.0_f64.sinh()],
            [1e-40 * 1.0_f64.sinh(), 1.0_f64.cosh()],
        ];
        assert_eq!(result.nnz(), 4);
        for (row, values) in expected.iter().enumerate() {
            for i in result.indptr()[row]..result.indptr()[row + 1] {
                let wanted = values[result.indices()[i]];
                assert!((result.data()[i] / wanted - 1.0).abs() < 5e-13);
            }
        }
    }

    #[test]
    fn triangular_squaring_restores_diagonal_growth() {
        let a = CsrMatrix::from_components(
            Shape2D::new(2, 2),
            vec![1., 1e40, 1.],
            vec![0, 1, 1],
            vec![0, 2, 3],
            false,
        )
        .unwrap();
        let result = expm_sparse(&a).unwrap();
        for i in result.indptr()[0]..result.indptr()[1] {
            let expected = if result.indices()[i] == 1 { 1e40 } else { 1.0 };
            assert!((result.data()[i] / expected - std::f64::consts::E).abs() < 3e-13);
        }
        assert_eq!(result.nnz(), 3);
    }

    #[test]
    fn large_diagonal_includes_missing_entries_and_omits_underflowed_zeros() {
        let n = 100_000;
        let mut ptr = vec![2; n + 1];
        ptr[0] = 0;
        ptr[1] = 1;
        let a = CsrMatrix::from_components(
            Shape2D::new(n, n),
            vec![2., -1000.],
            vec![0, 1],
            ptr,
            false,
        )
        .unwrap();
        let result = expm_sparse(&a).unwrap();
        assert_eq!(result.nnz(), n - 1);
        assert_eq!(&result.indptr()[..4], &[0, 1, 1, 2]);
        assert_eq!(result.data()[0], 2.0_f64.exp());
        assert!(result.data()[1..].iter().all(|&v| v == 1.0));
    }

    #[test]
    fn validates_shape_and_finiteness_including_duplicate_overflow() {
        let matrix = |cols, data: Vec<f64>| {
            let nnz = data.len();
            CsrMatrix::from_components(
                Shape2D::new(1, cols),
                data,
                vec![0; nnz],
                vec![0, nnz],
                false,
            )
            .unwrap()
        };
        assert!(matches!(
            expm_sparse(&matrix(2, vec![1.])),
            Err(SparseError::InvalidShape { .. })
        ));
        for values in [vec![f64::NAN], vec![f64::MAX; 2]] {
            assert!(matches!(
                expm_sparse(&matrix(1, values)),
                Err(SparseError::NonFiniteInput { .. })
            ));
        }
        assert_eq!(expm_sparse(&eye(0).unwrap()).unwrap().nnz(), 0);
    }
}
