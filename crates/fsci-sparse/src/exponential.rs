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

/// Matrix exponential of a finite, real, square CSR matrix, returned in CSR storage.
///
/// The diagonal case needs linear work and storage. For other matrices, a
/// scaled degree-seven Padé approximant uses sparse products and one sparse LU
/// factorization for all columns, followed by repeated squaring. Factor and
/// output fill depend on the matrix. For just `exp(A) b`, use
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
    let diagonal: Vec<f64> = if upper || lower {
        (0..shape.rows)
            .map(|row| {
                (a.indptr()[row]..a.indptr()[row + 1])
                    .find(|&i| a.indices()[i] == row)
                    .map_or(0.0, |i| a.data()[i])
            })
            .collect()
    } else {
        Vec::new()
    };
    for remaining in (0..=squarings).rev() {
        // Exact scalar exponentials on the triangular diagonal prevent a
        // rounded-to-one Padé result from losing diagonal growth when squared.
        let scale = (-f64::from(remaining)).exp2();
        for (row, &value) in diagonal.iter().enumerate() {
            if let Some(i) =
                (result.indptr[row]..result.indptr[row + 1]).find(|&i| result.indices[i] == row)
            {
                result.data[i] = (scale * value).exp();
            }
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
