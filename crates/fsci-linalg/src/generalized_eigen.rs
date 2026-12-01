//! Generalized eigenvalues of real nonsymmetric matrix pencils.
use super::{DecompOptions, LinalgError, generalized_schur, qz};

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
    let mut values = GeneralizedEigenvalues {
        alpha_re: Vec::with_capacity(a.len()),
        alpha_im: Vec::with_capacity(a.len()),
        beta: Vec::with_capacity(a.len()),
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
    Ok(values)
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
