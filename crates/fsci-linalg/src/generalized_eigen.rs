//! Generalized eigendecompositions of real nonsymmetric matrix pencils.
use super::{DecompOptions, LinalgError, QzResult, generalized_schur, qz};
use crate::complex::{C64, ComplexMatrix};

/// Select the eigenvectors to compute for [eig_generalized].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneralizedEigOptions {
    pub decomposition: DecompOptions,
    /// Compute columns satisfying beta Aᴴ u = conj(alpha) Bᴴ u.
    pub left: bool,
    /// Compute columns satisfying beta A v = alpha B v.
    pub right: bool,
}

impl Default for GeneralizedEigOptions {
    fn default() -> Self {
        Self {
            decomposition: DecompOptions::default(),
            left: false,
            right: true,
        }
    }
}

/// Generalized eigenvalues and optional complex eigenvectors of real matrices.
///
/// Eigenvectors are columns in row-major matrices, with unit Euclidean norm.
/// Their largest component is real and nonnegative. Conjugate eigenvalues have
/// conjugate columns. Repeated eigenvalues need not have independent vectors;
/// a (0, 0) homogeneous pair has an arbitrary normalized vector.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralizedEigResult {
    pub eigenvalues: GeneralizedEigenvalues,
    pub left_eigenvectors: Option<ComplexMatrix>,
    pub right_eigenvectors: Option<ComplexMatrix>,
}

/// Homogeneous eigenvalues for `beta[i] * A * v = alpha[i] * B * v`.
///
/// The real and imaginary parts of `alpha` are stored separately. A nonzero
/// alpha with zero beta represents infinity. Both zero denote an indeterminate
/// eigenvalue of a singular pencil. Keeping the pair also preserves finite
/// eigenvalues whose quotient exceeds the range of `f64`.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralizedEigenvalues {
    pub alpha_re: Vec<f64>,
    pub alpha_im: Vec<f64>,
    pub beta: Vec<f64>,
}

impl GeneralizedEigenvalues {
    /// Convert homogeneous values into real and imaginary components.
    ///
    /// Infinite roots use positive projective infinity, as in SciPy.
    /// Indeterminate roots use NaN. A finite quotient can overflow to infinity;
    /// the original homogeneous pair remains available on this result.
    #[must_use]
    pub fn values(&self) -> (Vec<f64>, Vec<f64>) {
        let complex = self.alpha_im.iter().any(|&im| im != 0.0);
        self.alpha_re
            .iter()
            .zip(&self.alpha_im)
            .zip(&self.beta)
            .map(|((&re, &im), &beta)| {
                if beta != 0.0 {
                    (re / beta, im / beta)
                } else if re != 0.0 || im != 0.0 {
                    (f64::INFINITY, 0.0)
                } else {
                    (f64::NAN, if complex { f64::NAN } else { 0.0 })
                }
            })
            .unzip()
    }
}

/// Generalized eigenvalues of `A v = lambda B v` for real square matrices.
///
/// Uses the generalized Schur decomposition and supports singular `B`,
/// complex conjugate pairs and repeated roots. The arrays contain the real
/// and imaginary parts, with the same convention as [`super::eigvals`].
pub fn eigvals_generalized(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    options: DecompOptions,
) -> Result<(Vec<f64>, Vec<f64>), LinalgError> {
    Ok(eigvals_generalized_homogeneous(a, b, options)?.values())
}

/// Compute generalized eigenvalues without dividing alpha by beta.
///
/// Corresponds to `scipy.linalg.eigvals(a, b, homogeneous_eigvals=True)`.
/// Homogeneous pairs have arbitrary common scale. Compare them through their
/// quotient or the equation `beta A v = alpha B v`.
pub fn eigvals_generalized_homogeneous(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    options: DecompOptions,
) -> Result<GeneralizedEigenvalues, LinalgError> {
    let factors = qz(a, b, options)?;
    Ok(schur_eigenvalues(&factors))
}

fn schur_eigenvalues(factors: &QzResult) -> GeneralizedEigenvalues {
    let mut values = GeneralizedEigenvalues {
        alpha_re: Vec::with_capacity(factors.aa.len()),
        alpha_im: Vec::with_capacity(factors.aa.len()),
        beta: Vec::with_capacity(factors.aa.len()),
    };
    for (start, size) in generalized_schur::diagonal_blocks(&factors.aa) {
        let (re, im, beta) =
            generalized_schur::block_eigenvalue(&factors.aa, &factors.bb, start, size);
        values.alpha_re.push(re);
        values.alpha_im.push(im);
        values.beta.push(beta);
        if size == 2 {
            values.alpha_re.push(re);
            values.alpha_im.push(-im);
            values.beta.push(beta);
        }
    }
    values
}

/// Eigenvalues and left and/or right eigenvectors of A v = lambda B v.
///
/// Computes one QZ factorization, then solves the resulting quasi-triangular
/// pencils by block substitution. Singular B and infinite eigenvalues are
/// supported without an inverse of B or a division of alpha by beta.
/// The eigenvalues always retain their homogeneous representation; call
/// [GeneralizedEigenvalues::values] for ordinary quotients.
///
/// The left and right flags are independent; by default only right vectors
/// are computed, as in scipy.linalg.eig(a, b). Both false computes values only.
pub fn eig_generalized(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    options: GeneralizedEigOptions,
) -> Result<GeneralizedEigResult, LinalgError> {
    let mut factors = qz(a, b, options.decomposition)?;
    let eigenvalues = schur_eigenvalues(&factors);
    let n = a.len();
    let mut result = GeneralizedEigResult {
        eigenvalues,
        left_eigenvectors: options.left.then(|| vec![vec![CZERO; n]; n]),
        right_eigenvectors: options.right.then(|| vec![vec![CZERO; n]; n]),
    };
    if n == 0 || (!options.left && !options.right) {
        return Ok(result);
    }

    let blocks = generalized_schur::diagonal_blocks(&factors.aa);
    // Recover coefficients in separately normalized S/T units. Multiplying
    // original alpha and beta directly into the factors could overflow even
    // when the eigenvectors and both homogeneous coordinates are finite.
    let s_scale = normalize_matrix(&mut factors.aa);
    let t_scale = normalize_matrix(&mut factors.bb);
    for (block_index, &(column, size)) in blocks.iter().enumerate() {
        let alpha = C64::new(
            result.eigenvalues.alpha_re[column] / s_scale,
            result.eigenvalues.alpha_im[column] / s_scale,
        );
        let beta = result.eigenvalues.beta[column] / t_scale;
        let scale = complex_abs(alpha).max(beta.abs());
        let (alpha, beta) = if scale == 0.0 {
            (CZERO, 0.0)
        } else {
            (alpha / scale, beta / scale)
        };
        let pencil = EigenvectorPencil {
            s: &factors.aa,
            t: &factors.bb,
            alpha,
            beta,
            pivot_min: (f64::EPSILON * (beta.abs() + alpha.re.abs() + alpha.im.abs()))
                .max(f64::MIN_POSITIVE),
        };
        for (left, destination, transform) in [
            (true, &mut result.left_eigenvectors, &factors.q),
            (false, &mut result.right_eigenvectors, &factors.z),
        ] {
            let Some(destination) = destination else {
                continue;
            };
            let work = pencil.eigenvector(&blocks, block_index, left);
            let vector = backtransform(transform, &work)?;
            for row in 0..n {
                destination[row][column] = vector[row];
                if size == 2 {
                    destination[row][column + 1] = vector[row].conj();
                }
            }
        }
    }
    Ok(result)
}

const CZERO: C64 = C64::new(0.0, 0.0);

fn complex_abs(z: C64) -> f64 {
    z.re.hypot(z.im)
}

fn normalize_matrix(matrix: &mut [Vec<f64>]) -> f64 {
    let scale = matrix
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, x| largest.max(x.abs()));
    if scale == 0.0 {
        return 1.0;
    }
    for row in matrix {
        for x in row {
            *x /= scale;
        }
    }
    scale
}

struct EigenvectorPencil<'a> {
    s: &'a [Vec<f64>],
    t: &'a [Vec<f64>],
    alpha: C64,
    beta: f64,
    pivot_min: f64,
}

impl EigenvectorPencil<'_> {
    fn entry(&self, row: usize, column: usize, left: bool) -> C64 {
        let (row, column) = if left { (column, row) } else { (row, column) };
        let value = C64::new(
            self.beta * self.s[row][column] - self.alpha.re * self.t[row][column],
            -self.alpha.im * self.t[row][column],
        );
        if left { value.conj() } else { value }
    }

    fn eigenvector(&self, blocks: &[(usize, usize)], target: usize, left: bool) -> Vec<C64> {
        let (first, size) = blocks[target];
        let end = first + size;
        let mut vector = vec![CZERO; self.s.len()];
        if size == 1 {
            vector[first] = C64::new(1.0, 0.0);
        } else {
            let row0 = [
                self.entry(first, first, left),
                self.entry(first, first + 1, left),
            ];
            let row1 = [
                self.entry(first + 1, first, left),
                self.entry(first + 1, first + 1, left),
            ];
            let row = if complex_abs(row0[0]) + complex_abs(row0[1])
                >= complex_abs(row1[0]) + complex_abs(row1[1])
            {
                row0
            } else {
                row1
            };
            vector[first] = row[1];
            vector[first + 1] = -row[0];
            if complex_abs(row[0]).max(complex_abs(row[1])) == 0.0 {
                vector[first] = C64::new(1.0, 0.0);
            }
            rescale_vector(&mut vector);
        }

        // The left pencil is lower quasi-triangular; the right one is upper.
        // A 2x2 block is always solved together, including blocks before/after
        // the target complex pair. This is the tgevc block-substitution scheme.
        let count = if left {
            blocks.len() - target - 1
        } else {
            target
        };
        for offset in 0..count {
            let block = if left {
                target + offset + 1
            } else {
                target - offset - 1
            };
            let (start, width) = blocks[block];
            let known = if left {
                first..start
            } else {
                start + width..end
            };
            let mut rhs = [CZERO; 2];
            for local_row in 0..width {
                rhs[local_row] = -known
                    .clone()
                    .map(|k| self.entry(start + local_row, k, left) * vector[k])
                    .sum::<C64>();
            }
            if width == 1 {
                vector[start] = complex_divide(
                    rhs[0],
                    guarded_pivot(self.entry(start, start, left), self.pivot_min),
                );
            } else {
                let matrix = [
                    [
                        self.entry(start, start, left),
                        self.entry(start, start + 1, left),
                    ],
                    [
                        self.entry(start + 1, start, left),
                        self.entry(start + 1, start + 1, left),
                    ],
                ];
                let solved = solve_two(matrix, rhs, self.pivot_min);
                vector[start] = solved[0];
                vector[start + 1] = solved[1];
            }
            // Normalization after every block bounds all following dot products.
            // The common rescaling preserves the homogeneous equation, including
            // nearly defective problems whose unscaled back substitution grows.
            rescale_vector(&mut vector);
        }
        vector
    }
}

fn rescale_vector(vector: &mut [C64]) {
    let scale = vector
        .iter()
        .fold(0.0_f64, |largest, &x| largest.max(complex_abs(x)));
    if scale > 0.0 {
        for x in vector {
            *x /= scale;
        }
    }
}

fn guarded_pivot(value: C64, minimum: f64) -> C64 {
    let norm = complex_abs(value);
    if norm >= minimum {
        value
    } else if norm == 0.0 {
        C64::new(minimum, 0.0)
    } else {
        C64::new(value.re / norm * minimum, value.im / norm * minimum)
    }
}

fn complex_divide(numerator: C64, denominator: C64) -> C64 {
    let scale = denominator.re.abs().max(denominator.im.abs());
    let re = denominator.re / scale;
    let im = denominator.im / scale;
    let norm_squared = re * re + im * im;
    let numerator = numerator / scale;
    C64::new(
        (numerator.re * re + numerator.im * im) / norm_squared,
        (numerator.im * re - numerator.re * im) / norm_squared,
    )
}

fn solve_two(mut matrix: [[C64; 2]; 2], mut rhs: [C64; 2], minimum: f64) -> [C64; 2] {
    let mut pivot = (0, 0);
    for row in 0..2 {
        for column in 0..2 {
            if complex_abs(matrix[row][column]) > complex_abs(matrix[pivot.0][pivot.1]) {
                pivot = (row, column);
            }
        }
    }
    matrix.swap(0, pivot.0);
    rhs.swap(0, pivot.0);
    if pivot.1 == 1 {
        for row in &mut matrix {
            row.swap(0, 1);
        }
    }
    let diagonal = guarded_pivot(matrix[0][0], minimum);
    let multiplier = complex_divide(matrix[1][0], diagonal);
    let trailing = guarded_pivot(matrix[1][1] - multiplier * matrix[0][1], minimum);
    let second = complex_divide(rhs[1] - multiplier * rhs[0], trailing);
    let first = complex_divide(rhs[0] - matrix[0][1] * second, diagonal);
    if pivot.1 == 1 {
        [second, first]
    } else {
        [first, second]
    }
}

fn backtransform(transform: &[Vec<f64>], vector: &[C64]) -> Result<Vec<C64>, LinalgError> {
    let mut result: Vec<C64> = transform
        .iter()
        .map(|row| row.iter().zip(vector).map(|(&q, &x)| x * q).sum())
        .collect();
    let norm = result
        .iter()
        .fold(0.0_f64, |sum, &x| sum.hypot(complex_abs(x)));
    if norm == 0.0 || !norm.is_finite() {
        return Err(LinalgError::ConvergenceFailure {
            detail: "generalized eigenvector could not be normalized".into(),
        });
    }
    let pivot = result
        .iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| complex_abs(**x).total_cmp(&complex_abs(**y)))
        .map_or(0, |(index, _)| index);
    let magnitude = complex_abs(result[pivot]);
    let phase = result[pivot].conj() / magnitude;
    for x in &mut result {
        *x = (*x / norm) * phase;
    }
    result[pivot] = C64::new(magnitude / norm, 0.0);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_complex_and_infinite_generalized_eigenvalues() {
        let a = [
            vec![0.5, -1.25, 0.2, 0.3],
            vec![1.25, 0.5, 0.3, -0.2],
            vec![0.0, 0.0, -6.0, 0.4],
            vec![0.0, 0.0, 0.0, 4.0],
        ];
        let b = [
            vec![1.0, 0.0, 0.1, 0.0],
            vec![0.0, 1.0, 0.2, 0.0],
            vec![0.0, 0.0, 3.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        let (re, im) = eigvals_generalized(&a, &b, DecompOptions::default()).unwrap();
        let values: Vec<_> = re.into_iter().zip(im).collect();
        for (x, y) in [(0.5, 1.25), (0.5, -1.25), (-2.0, 0.0)] {
            assert!(
                values
                    .iter()
                    .any(|&(r, i)| (r - x).abs() < 1e-13 && (i - y).abs() < 1e-13)
            );
        }
        assert_eq!(
            values
                .iter()
                .filter(|&&(r, i)| r == f64::INFINITY && i == 0.0)
                .count(),
            1
        );
    }

    #[test]
    fn homogeneous_roots_preserve_extreme_pencil_units() {
        let a = [vec![1e200, -2e200], vec![2e200, 1e200]];
        let b = [vec![1e-200, 0.0], vec![0.0, 1e-200]];
        let roots = eigvals_generalized_homogeneous(&a, &b, DecompOptions::default()).unwrap();
        for i in 0..2 {
            assert!(roots.alpha_re[i].is_finite());
            assert!(roots.alpha_im[i].is_finite());
            assert!(roots.beta[i] > 0.0);
            let beta = roots.beta[i] / 1e-200;
            assert!((roots.alpha_re[i] / 1e200 / beta - 1.0).abs() < 1e-13);
            assert!((roots.alpha_im[i].abs() / 1e200 / beta - 2.0).abs() < 1e-13);
        }
    }

    #[test]
    fn generalized_eigenvalues_validate_inputs_and_singular_pencils() {
        let zero = vec![vec![0.0; 2]; 2];
        let (re, im) = eigvals_generalized(&zero, &zero, DecompOptions::default()).unwrap();
        assert!(re.iter().all(|v| v.is_nan()));
        assert_eq!(im, vec![0.0, 0.0]);
        assert_eq!(
            eigvals_generalized(&[], &[], DecompOptions::default()).unwrap(),
            (vec![], vec![])
        );
        assert!(matches!(
            eigvals_generalized(&[vec![1.0, 2.0]], &[vec![1.0]], DecompOptions::default()),
            Err(LinalgError::ExpectedSquareMatrix)
        ));
        assert!(matches!(
            eigvals_generalized(&[vec![f64::NAN]], &[vec![1.0]], DecompOptions::default()),
            Err(LinalgError::NonFiniteInput)
        ));
    }
}

#[cfg(test)]
mod vector_tests {
    use super::*;

    fn check_vectors(a: &[Vec<f64>], b: &[Vec<f64>], result: &GeneralizedEigResult) {
        let n = a.len();
        let magnitude = |matrix: &[Vec<f64>]| {
            matrix
                .iter()
                .flatten()
                .fold(0.0_f64, |largest, x| largest.max(x.abs()))
        };
        let a_scale = magnitude(a).max(f64::MIN_POSITIVE);
        let b_scale = magnitude(b).max(f64::MIN_POSITIVE);
        for (left, vectors) in [
            (true, &result.left_eigenvectors),
            (false, &result.right_eigenvectors),
        ] {
            let Some(vectors) = vectors else {
                continue;
            };
            assert_eq!(vectors.len(), n);
            assert!(vectors.iter().all(|row| row.len() == n));
            for column in 0..n {
                let norm = vectors
                    .iter()
                    .fold(0.0_f64, |sum, row| sum.hypot(complex_abs(row[column])));
                assert!((norm - 1.0).abs() < 3.0e-14, "norm {norm}");
                let mut alpha = C64::new(
                    result.eigenvalues.alpha_re[column] / a_scale,
                    result.eigenvalues.alpha_im[column] / a_scale,
                );
                let mut beta = result.eigenvalues.beta[column] / b_scale;
                let scale = complex_abs(alpha).max(beta.abs());
                if scale == 0.0 {
                    continue;
                }
                alpha /= scale;
                beta /= scale;
                if left {
                    alpha = alpha.conj();
                }
                for row in 0..n {
                    let residual: C64 = (0..n)
                        .map(|k| {
                            let (i, j) = if left { (k, row) } else { (row, k) };
                            (C64::new(beta * (a[i][j] / a_scale), 0.0)
                                - alpha * (b[i][j] / b_scale))
                                * vectors[k][column]
                        })
                        .sum();
                    assert!(
                        complex_abs(residual) < 3.0e-12,
                        "left={left}, column={column}, row={row}, residual={residual:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn generalized_eigenvectors_include_left_complex_and_infinite_roots() {
        let a = vec![
            vec![0.5, -1.25, 0.2, 0.3],
            vec![1.25, 0.5, 0.3, -0.2],
            vec![0.0, 0.0, -6.0, 0.4],
            vec![0.0, 0.0, 0.0, 4.0],
        ];
        let b = vec![
            vec![1.0, 0.0, 0.1, 0.0],
            vec![0.0, 1.0, 0.2, 0.0],
            vec![0.0, 0.0, 3.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        let result = eig_generalized(
            &a,
            &b,
            GeneralizedEigOptions {
                left: true,
                ..GeneralizedEigOptions::default()
            },
        )
        .unwrap();
        check_vectors(&a, &b, &result);
        assert_eq!(
            result
                .eigenvalues
                .beta
                .iter()
                .filter(|&&x| x == 0.0)
                .count(),
            1
        );
        let pair = result
            .eigenvalues
            .alpha_im
            .iter()
            .position(|&x| x > 0.0)
            .unwrap();
        for vectors in [
            result.left_eigenvectors.unwrap(),
            result.right_eigenvectors.unwrap(),
        ] {
            for row in vectors {
                assert_eq!(row[pair + 1], row[pair].conj());
            }
        }
    }

    #[test]
    fn generalized_eigenvectors_survive_extreme_independent_units() {
        let original_a = [
            vec![1.0, -2.0, 0.4],
            vec![2.0, 1.0, 0.2],
            vec![0.3, 0.1, -2.0],
        ];
        let original_b = [
            vec![1.0, 0.2, 0.1],
            vec![0.0, 1.0, 0.2],
            vec![0.0, 0.0, 2.0],
        ];
        for (a_scale, b_scale) in [
            (1e200, 1e-200),
            (1e-200, 1e200),
            (1e200, 1e200),
            (1e-200, 1e-200),
        ] {
            let a: Vec<Vec<_>> = original_a
                .iter()
                .map(|r| r.iter().map(|x| x * a_scale).collect())
                .collect();
            let b: Vec<Vec<_>> = original_b
                .iter()
                .map(|r| r.iter().map(|x| x * b_scale).collect())
                .collect();
            let result = eig_generalized(
                &a,
                &b,
                GeneralizedEigOptions {
                    left: true,
                    ..GeneralizedEigOptions::default()
                },
            )
            .unwrap();
            check_vectors(&a, &b, &result);
        }
    }

    #[test]
    fn generalized_eigenvectors_handle_defective_and_indeterminate_pencils() {
        let identity = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let jordan = vec![
            vec![2.0, 1.0, 0.0],
            vec![0.0, 2.0, 1.0],
            vec![0.0, 0.0, 2.0],
        ];
        let zero = vec![vec![0.0; 3]; 3];
        let options = GeneralizedEigOptions {
            left: true,
            ..GeneralizedEigOptions::default()
        };
        for (a, b) in [
            (&jordan, &identity),
            (&identity, &jordan),
            (&identity, &zero),
            (&zero, &zero),
        ] {
            let result = eig_generalized(a, b, options).unwrap();
            check_vectors(a, b, &result);
        }
    }

    #[test]
    fn generalized_eigenvector_selection_empty_and_invalid_inputs() {
        let matrix = [vec![2.0]];
        for (left, right) in [(false, false), (true, false), (false, true), (true, true)] {
            let options = GeneralizedEigOptions {
                left,
                right,
                ..GeneralizedEigOptions::default()
            };
            let result = eig_generalized(&matrix, &matrix, options).unwrap();
            assert_eq!(result.left_eigenvectors.is_some(), left);
            assert_eq!(result.right_eigenvectors.is_some(), right);
            check_vectors(&matrix, &matrix, &result);
            let empty = eig_generalized(&[], &[], options).unwrap();
            assert_eq!(empty.left_eigenvectors, left.then(Vec::new));
            assert_eq!(empty.right_eigenvectors, right.then(Vec::new));
        }
        assert!(matches!(
            eig_generalized(&[vec![1.0, 2.0]], &matrix, GeneralizedEigOptions::default()),
            Err(LinalgError::ExpectedSquareMatrix)
        ));
        assert!(matches!(
            eig_generalized(&[vec![f64::NAN]], &matrix, GeneralizedEigOptions::default()),
            Err(LinalgError::NonFiniteInput)
        ));
    }
}
