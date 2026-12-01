//! Generalized Riccati equations in descriptor coordinates.
//!
//! QR deflation and ordered QZ follow the extended-pencil construction of
//! van Dooren. Keeping E and the cross term S in the pencil also supports
//! discrete problems with singular R, which an R-inverse reduction cannot.

use nalgebra::DMatrix;

use crate::{
    DecompOptions, LinalgError, LinalgTrace, OrdQzSort, dmatrix_from_rows, emit_trace,
    generalized_schur, hardened_dimension_check, jacobi_svd, matrix_shape, ordqz,
    ordqz_block_selected, qz, rows_from_dmatrix, solve_continuous_are, solve_discrete_are,
    validate_finite_matrix,
};

/// Solve a generalized continuous-time algebraic Riccati equation.
///
/// Returns the symmetric stabilizing solution of
/// `Eᵀ X A + Aᵀ X E − (Eᵀ X B + S) R⁻¹ (Bᵀ X E + Sᵀ) + Q = 0`.
/// `e = None` means the identity and `s = None` means a zero cross term.
/// This is the real-valued `e`/`s` interface of
/// `scipy.linalg.solve_continuous_are`.
///
/// `A`, `Q`, and `E` are n×n, `B` and `S` are n×m, and `R` is m×m.
/// `Q` and `R` must be symmetric; `E` and `R` must be numerically
/// nonsingular. Positive definiteness is not required if a separated,
/// finite stabilizing solution exists. The closed-loop eigenvalues of
/// `(A − B R⁻¹(Bᵀ X E + Sᵀ), E)` must lie in the open left half-plane.
///
/// An extended Hamiltonian pencil is QR-deflated and ordered by QZ. The
/// descriptor stays in the pencil; neither `E⁻¹` nor `R⁻¹` is formed.
/// The original equation and feedback stability are checked before returning.
/// This path does not balance the pencil. With both optional arguments absent,
/// the ordinary sign-function solver is used.
///
/// # Errors
/// Invalid shapes, nonfinite inputs, nonsymmetric costs, singular `E`/`R`,
/// an inseparable stable subspace, or failed residual/stability checks return
/// a [`LinalgError`]. Hardened mode also enforces the extended-pencil size cap.
pub fn solve_continuous_are_generalized(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    q: &[Vec<f64>],
    r: &[Vec<f64>],
    e: Option<&[Vec<f64>]>,
    s: Option<&[Vec<f64>]>,
    options: DecompOptions,
) -> Result<Vec<Vec<f64>>, LinalgError> {
    solve_generalized(a, b, q, r, e, s, TimeDomain::Continuous, options)
}

/// Solve a generalized discrete-time algebraic Riccati equation.
///
/// Returns the symmetric stabilizing solution of
/// `Aᵀ X A − Eᵀ X E − (Aᵀ X B + S) (R + Bᵀ X B)⁻¹ (Bᵀ X A + Sᵀ) + Q = 0`.
/// `e = None` means the identity and `s = None` means a zero cross term.
/// This is the real-valued `e`/`s` interface of
/// `scipy.linalg.solve_discrete_are`.
///
/// Shapes and symmetry requirements match [`solve_continuous_are_generalized`].
/// `E` must be numerically nonsingular. `R` may be singular or indefinite:
/// only `R + Bᵀ X B` needs to be nonsingular at the solution. The generalized
/// feedback poles of `(A − B K, E)`, with
/// `K = (R + Bᵀ X B)⁻¹(Bᵀ X A + Sᵀ)`, must lie inside the unit circle.
///
/// Uses the stable subspace of an unbalanced extended symplectic pencil,
/// QR deflation, and ordered QZ without an inverse of `E` or `R`. The original
/// equation and feedback stability are checked before returning. With both
/// optional arguments absent, the ordinary doubling/QZ solver is used.
///
/// # Errors
/// Returns [`LinalgError`] for invalid input, singular `E`, an inseparable
/// stable subspace, or a failed original-equation or feedback-stability check.
pub fn solve_discrete_are_generalized(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    q: &[Vec<f64>],
    r: &[Vec<f64>],
    e: Option<&[Vec<f64>]>,
    s: Option<&[Vec<f64>]>,
    options: DecompOptions,
) -> Result<Vec<Vec<f64>>, LinalgError> {
    solve_generalized(a, b, q, r, e, s, TimeDomain::Discrete, options)
}

/// Test symmetry in normalized coordinates, so finite costs of very large or
/// very small magnitude do not overflow or erase the tolerance.
fn validate_symmetry(matrix: &DMatrix<f64>, name: &str) -> Result<(), LinalgError> {
    let scale = matrix.amax();
    if scale == 0.0 {
        return Ok(());
    }
    let normalized = matrix / scale;
    let norm = normalized
        .column_iter()
        .map(|col| col.abs().sum())
        .fold(0.0, f64::max);
    let drift = (&normalized - normalized.transpose())
        .column_iter()
        .map(|col| col.abs().sum())
        .fold(0.0, f64::max);
    if drift > 100.0 * f64::EPSILON * norm {
        return Err(LinalgError::InvalidArgument {
            detail: format!("{name} must be symmetric for a Riccati equation"),
        });
    }
    Ok(())
}

/// Check numerical nonsingularity without an inverse. Normalize before the
/// bounded Jacobi SVD so a matrix in small physical units is not called singular.
fn validate_nonsingular(matrix: &DMatrix<f64>, options: DecompOptions) -> Result<(), LinalgError> {
    if matrix.nrows() == 0 {
        return Ok(());
    }
    let scale = matrix.amax();
    if scale == 0.0 {
        return Err(LinalgError::SingularMatrix);
    }
    let normalized = matrix / scale;
    let norm = normalized
        .column_iter()
        .map(|col| col.abs().sum())
        .fold(0.0, f64::max);
    let values = jacobi_svd(&rows_from_dmatrix(&normalized), options)?.s;
    if values.iter().copied().fold(f64::INFINITY, f64::min) <= f64::EPSILON * norm {
        return Err(LinalgError::SingularMatrix);
    }
    Ok(())
}

struct RiccatiProblem {
    a: DMatrix<f64>,
    b: DMatrix<f64>,
    q: DMatrix<f64>,
    r: DMatrix<f64>,
    e: DMatrix<f64>,
    s: DMatrix<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TimeDomain {
    Continuous,
    Discrete,
}

impl TimeDomain {
    fn stable_region(self) -> OrdQzSort {
        match self {
            Self::Continuous => OrdQzSort::LeftHalfPlane,
            Self::Discrete => OrdQzSort::InsideUnitCircle,
        }
    }
}

fn solve_generalized(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    q: &[Vec<f64>],
    r: &[Vec<f64>],
    e: Option<&[Vec<f64>]>,
    s: Option<&[Vec<f64>]>,
    domain: TimeDomain,
    options: DecompOptions,
) -> Result<Vec<Vec<f64>>, LinalgError> {
    let (n, columns) = matrix_shape(a)?;
    if n != columns {
        return Err(LinalgError::ExpectedSquareMatrix);
    }
    let (b_rows, m) = matrix_shape(b)?;
    if b_rows != n {
        return Err(LinalgError::InvalidArgument {
            detail: format!("B rows ({b_rows}) must match A size ({n})"),
        });
    }
    for (name, matrix, expected) in [("Q", q, (n, n)), ("R", r, (m, m))]
        .into_iter()
        .chain(e.map(|e| ("E", e, (n, n))))
        .chain(s.map(|s| ("S", s, (n, m))))
    {
        let shape = matrix_shape(matrix)?;
        if shape != expected {
            return Err(LinalgError::InvalidArgument {
                detail: format!("{name} shape {shape:?} must be {expected:?}"),
            });
        }
    }
    let size = n
        .checked_mul(2)
        .and_then(|two_n| two_n.checked_add(m))
        .ok_or(LinalgError::InvalidArgument {
            detail: "Riccati pencil dimensions overflow".into(),
        })?;
    hardened_dimension_check(options.mode, size, size)?;
    for matrix in [a, b, q, r].into_iter().chain(e).chain(s) {
        // Nonfinite coefficients have no defined stable pencil. Reject them
        // even when the caller disables the general decomposition pre-scan.
        validate_finite_matrix(matrix, options.mode, true)?;
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let problem = RiccatiProblem {
        a: dmatrix_from_rows(a)?,
        b: dmatrix_from_rows(b)?,
        q: dmatrix_from_rows(q)?,
        r: dmatrix_from_rows(r)?,
        e: e.map(dmatrix_from_rows)
            .transpose()?
            .unwrap_or_else(|| DMatrix::identity(n, n)),
        s: s.map(dmatrix_from_rows)
            .transpose()?
            .unwrap_or_else(|| DMatrix::zeros(n, m)),
    };
    validate_symmetry(&problem.q, "Q")?;
    validate_symmetry(&problem.r, "R")?;
    validate_nonsingular(&problem.e, options)?;
    if domain == TimeDomain::Continuous {
        validate_nonsingular(&problem.r, options)?;
    }
    if e.is_none() && s.is_none() {
        return match domain {
            TimeDomain::Continuous => solve_continuous_are(a, b, q, r, options),
            TimeDomain::Discrete => solve_discrete_are(a, b, q, r, options),
        };
    }
    let x = problem.stable_subspace(domain, options)?;
    let x = &x * 0.5 + x.transpose() * 0.5;
    if !problem.stabilizes(&x, domain, options)? {
        return Err(LinalgError::ConvergenceFailure {
            detail: "failed to find a finite stabilizing generalized Riccati solution".into(),
        });
    }
    emit_trace(LinalgTrace {
        operation: match domain {
            TimeDomain::Continuous => "solve_continuous_are_generalized",
            TimeDomain::Discrete => "solve_discrete_are_generalized",
        },
        matrix_size: (n, n),
        mode: options.mode,
        rcond: None,
        warning: None,
        error: None,
    });
    Ok(rows_from_dmatrix(&x))
}

impl RiccatiProblem {
    fn stable_subspace(
        &self,
        domain: TimeDomain,
        options: DecompOptions,
    ) -> Result<DMatrix<f64>, LinalgError> {
        let (n, m) = self.b.shape();
        let size = 2 * n + m;
        // Only the first 2n columns of H/J are needed after input deflation.
        let mut h = DMatrix::zeros(size, 2 * n);
        let mut j = DMatrix::zeros(size, 2 * n);
        let mut input = DMatrix::zeros(size, m);
        h.view_mut((0, 0), (n, n)).copy_from(&self.a);
        h.view_mut((n, 0), (n, n)).copy_from(&(-&self.q));
        h.view_mut((2 * n, 0), (m, n))
            .copy_from(&self.s.transpose());
        j.view_mut((0, 0), (n, n)).copy_from(&self.e);
        match domain {
            TimeDomain::Discrete => {
                h.view_mut((n, n), (n, n)).copy_from(&self.e.transpose());
                j.view_mut((n, n), (n, n)).copy_from(&self.a.transpose());
                j.view_mut((2 * n, n), (m, n))
                    .copy_from(&(-self.b.transpose()));
            }
            TimeDomain::Continuous => {
                h.view_mut((n, n), (n, n)).copy_from(&(-self.a.transpose()));
                h.view_mut((2 * n, n), (m, n))
                    .copy_from(&self.b.transpose());
                j.view_mut((n, n), (n, n)).copy_from(&self.e.transpose());
            }
        }
        input.view_mut((0, 0), (n, m)).copy_from(&self.b);
        input.view_mut((n, 0), (n, m)).copy_from(&(-&self.s));
        input.view_mut((2 * n, 0), (m, m)).copy_from(&self.r);
        if m > 0 {
            let input_qr = input.qr();
            input_qr.q_tr_mul(&mut h);
            input_qr.q_tr_mul(&mut j);
        }
        let h = rows_from_dmatrix(&h.rows(m, 2 * n).into_owned());
        let j = rows_from_dmatrix(&j.rows(m, 2 * n).into_owned());
        let sort = domain.stable_region();
        let ordered = ordqz(&h, &j, sort, options)?;
        let stable_dim = generalized_schur::diagonal_blocks(&ordered.aa)
            .into_iter()
            .filter(|&(i, len)| {
                let (re, im, beta) =
                    generalized_schur::block_eigenvalue(&ordered.aa, &ordered.bb, i, len);
                ordqz_block_selected(re, im, beta, sort)
            })
            .map(|(_, len)| len)
            .sum::<usize>();
        if stable_dim != n {
            return Err(LinalgError::ConvergenceFailure {
                detail: "Riccati pencil has no separated stable subspace of the required dimension"
                    .into(),
            });
        }
        // Z_bottom = X E Z_top. QR of [E Z_top; Z_bottom] recovers X in
        // ORIGINAL descriptor coordinates without forming E⁻¹. Simply taking
        // Z_bottom/Z_top would return X E, wrong for nonsymmetric descriptors.
        let z = dmatrix_from_rows(&ordered.z)?;
        let mut basis = z.columns(0, n).into_owned();
        let top = &self.e * basis.rows(0, n);
        if !top.iter().all(|value| value.is_finite()) {
            return Err(LinalgError::ConvergenceFailure {
                detail: "Riccati descriptor subspace exceeds the finite numeric range".into(),
            });
        }
        basis.rows_mut(0, n).copy_from(&top);
        let basis = basis.qr().q();
        let top = basis.view((0, 0), (n, n));
        let bottom = basis.view((n, 0), (n, n));
        top.transpose()
            .lu()
            .solve(&bottom.transpose())
            .map(|xt| xt.transpose())
            .ok_or(LinalgError::SingularMatrix)
    }

    /// Certify the ORIGINAL equation and feedback poles. A small pencil
    /// residual does not establish the equation, and a root need not stabilize.
    fn stabilizes(
        &self,
        x: &DMatrix<f64>,
        domain: TimeDomain,
        options: DecompOptions,
    ) -> Result<bool, LinalgError> {
        if !x.iter().all(|value| value.is_finite()) {
            return Ok(false);
        }
        let btx = self.b.transpose() * x;
        let (gain_matrix, gain_rhs) = match domain {
            TimeDomain::Continuous => (self.r.clone(), &btx * &self.e + self.s.transpose()),
            TimeDomain::Discrete => (
                &self.r + &btx * &self.b,
                &btx * &self.a + self.s.transpose(),
            ),
        };
        let Some(gain) = gain_matrix.lu().solve(&gain_rhs) else {
            return Ok(false);
        };
        let closed_loop = &self.a - &self.b * &gain;
        let (left, right) = match domain {
            TimeDomain::Continuous => (
                self.e.transpose() * x * &self.a,
                self.a.transpose() * x * &self.e,
            ),
            TimeDomain::Discrete => (
                self.a.transpose() * x * &self.a,
                -(self.e.transpose() * x * &self.e),
            ),
        };
        let feedback = gain_rhs.transpose() * gain;
        if !closed_loop
            .iter()
            .chain(left.iter())
            .chain(right.iter())
            .chain(feedback.iter())
            .all(|value| value.is_finite())
        {
            return Ok(false);
        }
        let scale = left
            .amax()
            .max(right.amax())
            .max(feedback.amax())
            .max(self.q.amax());
        if scale != 0.0 {
            // Normalize before addition so finite terms cannot overflow and
            // a tiny residual tolerance cannot underflow to zero.
            let residual = &left / scale + &right / scale - &feedback / scale + &self.q / scale;
            if residual.amax() > 2048.0 * self.a.nrows() as f64 * f64::EPSILON {
                return Ok(false);
            }
        }
        let poles = qz(
            &rows_from_dmatrix(&closed_loop),
            &rows_from_dmatrix(&self.e),
            options,
        )?;
        Ok(generalized_schur::diagonal_blocks(&poles.aa)
            .into_iter()
            .all(|(i, len)| {
                let (re, im, beta) =
                    generalized_schur::block_eigenvalue(&poles.aa, &poles.bb, i, len);
                ordqz_block_selected(re, im, beta, domain.stable_region())
            }))
    }
}
