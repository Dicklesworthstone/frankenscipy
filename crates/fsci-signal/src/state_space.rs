//! Matrix-valued state-space models and physical-state trajectories.
//!
//! Propagate all input and output channels directly in state coordinates.
//! Continuous transitions use block exponentials, including singular A;
//! discrete transitions preserve the supplied realization and initial state.

use crate::{HARDENED_MAX_DIM, RuntimeMode, SignalError};
use fsci_linalg::{DecompOptions, expm};

/// A real state-space model with any positive number of inputs and outputs.
///
/// A is n-by-n, B is n-by-m, C is p-by-n, and D is p-by-m. Zero-state
/// static gains are supported: A and B are empty and C has p empty rows.
/// A missing sampling period denotes a continuous system; a positive period
/// denotes a discrete system. Public fields are revalidated before use.
///
/// Continuous dynamics are x'(t) = A x(t) + B u(t); discrete dynamics are
/// x[k+1] = A x[k] + B u[k]. Both use y = C x + D u.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpaceMimo {
    pub a: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
    pub c: Vec<Vec<f64>>,
    pub d: Vec<Vec<f64>>,
    pub dt: Option<f64>,
}

/// Full response, with rows indexed by time and columns by output or state.
///
/// Channel axes are retained even for single-input, single-output systems.
/// The state in row k is the state used to compute output row k.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpaceResponse {
    pub t: Vec<f64>,
    pub y: Vec<Vec<f64>>,
    pub x: Vec<Vec<f64>>,
}

impl StateSpaceMimo {
    /// Construct and validate a continuous-time model.
    pub fn new(
        a: Vec<Vec<f64>>,
        b: Vec<Vec<f64>>,
        c: Vec<Vec<f64>>,
        d: Vec<Vec<f64>>,
    ) -> Result<Self, SignalError> {
        let system = Self {
            a,
            b,
            c,
            d,
            dt: None,
        };
        system.dimensions()?;
        Ok(system)
    }

    /// Construct and validate a discrete-time model with sampling period dt.
    pub fn new_discrete(
        a: Vec<Vec<f64>>,
        b: Vec<Vec<f64>>,
        c: Vec<Vec<f64>>,
        d: Vec<Vec<f64>>,
        dt: f64,
    ) -> Result<Self, SignalError> {
        let system = Self {
            a,
            b,
            c,
            d,
            dt: Some(dt),
        };
        system.dimensions()?;
        Ok(system)
    }

    /// Simulate a continuous system on a nonnegative, increasing, uniform grid.
    ///
    /// Input rows correspond to time samples and columns to input channels.
    /// None means zero input. With interp=true the input varies linearly
    /// between samples; otherwise it is held constant on each interval.
    /// The initial state is at physical time zero. If t[0] is positive, the
    /// state first evolves to t[0] under zero input, matching scipy.signal.lsim.
    ///
    /// Both modes reject invalid or nonfinite inputs and nonfinite numerical
    /// results. Hardened mode also bounds dimensions, sample counts, and the
    /// augmented exponential by HARDENED_MAX_DIM.
    pub fn lsim(
        &self,
        u: Option<&[Vec<f64>]>,
        t: &[f64],
        x0: Option<&[f64]>,
        interp: bool,
        mode: RuntimeMode,
    ) -> Result<StateSpaceResponse, SignalError> {
        let (n, m, p) = self.dimensions()?;
        if self.dt.is_some() {
            return Err(SignalError::UnsupportedMode {
                detail: "lsim requires a continuous-time state-space model".into(),
            });
        }
        check_size(mode, &[n, m, p, t.len()])?;
        check_trajectory(t.len(), n, p)?;
        if let Some(input) = u {
            check_matrix("input", input, t.len(), m)?;
        }
        let mut state = initial_state(x0, n)?;
        continuous_grid(t)?;
        if t.is_empty() {
            return Ok(StateSpaceResponse {
                t: Vec::new(),
                y: Vec::new(),
                x: Vec::new(),
            });
        }
        let no_input = u.is_none_or(|input| input.iter().flatten().all(|&value| value == 0.0));
        if n > 0 && t[0] > 0.0 && state.iter().any(|&value| value != 0.0) {
            state = matvec(&exponential(scaled(&self.a, t[0]), mode)?, &state)?;
        }

        let mut states = Vec::with_capacity(t.len());
        states.push(state);
        if n == 0 || (no_input && states[0].iter().all(|&value| value == 0.0)) {
            states.resize(t.len(), vec![0.0; n]);
        } else if t.len() > 1 {
            let dt = t[1] - t[0];
            if no_input {
                let transition = exponential(scaled(&self.a, dt), mode)?;
                for k in 1..t.len() {
                    states.push(matvec(&transition, &states[k - 1])?);
                }
            } else {
                let input = u.expect("a nonzero input is present");
                let (transition, left, right) = self.hold_transition(dt, interp, mode)?;
                for k in 1..t.len() {
                    let mut next = matvec(&transition, &states[k - 1])?;
                    add_matvec(&mut next, &left, &input[k - 1])?;
                    if interp {
                        add_matvec(&mut next, &right, &input[k])?;
                    }
                    states.push(next);
                }
            }
        }
        let mut outputs = Vec::with_capacity(t.len());
        for (k, state) in states.iter().enumerate() {
            let mut output = matvec(&self.c, state)?;
            if let Some(input) = u {
                add_matvec(&mut output, &self.d, &input[k])?;
            }
            outputs.push(output);
        }
        Ok(StateSpaceResponse {
            t: t.to_vec(),
            y: outputs,
            x: states,
        })
    }

    /// Simulate a discrete system, retaining both outputs and state vectors.
    ///
    /// Without t, each input row advances the system by one sample. With t,
    /// input rows are linearly interpolated (or extrapolated) onto SciPy's
    /// output grid: floor(t_last / dt) + 1 points from zero through t_last.
    /// This endpoint convention also applies when t_last is not a multiple
    /// of dt. Supplied input times must be finite, strictly increasing, and
    /// contain at least two points; the last time must be nonnegative.
    /// The initial state is the state at output time zero.
    pub fn dlsim(
        &self,
        u: &[Vec<f64>],
        t: Option<&[f64]>,
        x0: Option<&[f64]>,
        mode: RuntimeMode,
    ) -> Result<StateSpaceResponse, SignalError> {
        let (n, m, p) = self.dimensions()?;
        let dt = self.dt.ok_or_else(|| SignalError::UnsupportedMode {
            detail: "dlsim requires a discrete-time state-space model".into(),
        })?;
        check_size(mode, &[n, m, p, u.len()])?;
        check_matrix("input", u, u.len(), m)?;
        let mut state = initial_state(x0, n)?;
        let (count, stop) = if let Some(times) = t {
            if times.len() != u.len() || times.len() < 2 {
                return Err(SignalError::InvalidInputShape {
                    detail:
                        "discrete input times must match input rows and contain at least two points"
                            .into(),
                });
            }
            finite_slice("input times", times)?;
            if times
                .windows(2)
                .any(|pair| pair[1] <= pair[0] || !(pair[1] - pair[0]).is_finite())
            {
                return Err(SignalError::InvalidParameter {
                    detail:
                        "discrete input times must be strictly increasing with finite intervals"
                            .into(),
                });
            }
            let stop = times[times.len() - 1];
            let steps = (stop / dt).floor();
            if stop < 0.0 || !steps.is_finite() || steps >= usize::MAX as f64 {
                return Err(SignalError::InvalidParameter {
                    detail: "discrete output time grid is negative or exceeds the representable sample count".into(),
                });
            }
            let count =
                (steps as usize)
                    .checked_add(1)
                    .ok_or_else(|| SignalError::InvalidParameter {
                        detail: "discrete sample count overflow".into(),
                    })?;
            (count, stop)
        } else {
            let stop = u.len().saturating_sub(1) as f64 * dt;
            if !stop.is_finite() {
                return Err(SignalError::InvalidParameter {
                    detail: "discrete output times exceed the finite numeric range".into(),
                });
            }
            (u.len(), stop)
        };
        check_size(mode, &[count])?;
        check_trajectory(count, n, p)?;
        let times = linspace(stop, count);
        let mut states = Vec::with_capacity(count);
        let mut outputs = Vec::with_capacity(count);
        let mut interval = 0;
        for k in 0..count {
            let interpolated;
            let input = if let Some(source_times) = t {
                while interval + 2 < source_times.len() && times[k] > source_times[interval + 1] {
                    interval += 1;
                }
                let fraction = (times[k] - source_times[interval])
                    / (source_times[interval + 1] - source_times[interval]);
                interpolated = u[interval]
                    .iter()
                    .zip(&u[interval + 1])
                    .map(|(&left, &right)| {
                        if left == right {
                            left
                        } else if (0.0..=1.0).contains(&fraction) {
                            (1.0 - fraction) * left + fraction * right
                        } else {
                            let extrapolated = left + fraction * (right - left);
                            if extrapolated.is_finite() {
                                extrapolated
                            } else {
                                // Opposite-sign finite endpoints can overflow
                                // their difference even for mild extrapolation.
                                (1.0 - fraction) * left + fraction * right
                            }
                        }
                    })
                    .collect::<Vec<_>>();
                finite_result(&interpolated)?;
                &interpolated
            } else {
                &u[k]
            };
            let mut output = matvec(&self.c, &state)?;
            add_matvec(&mut output, &self.d, input)?;
            outputs.push(output);
            states.push(state.clone());
            if k + 1 < count {
                let mut next = matvec(&self.a, &state)?;
                add_matvec(&mut next, &self.b, input)?;
                state = next;
            }
        }
        Ok(StateSpaceResponse {
            t: times,
            y: outputs,
            x: states,
        })
    }

    /// Discretize a continuous model without converting through a transfer function.
    ///
    /// Methods match scipy.signal.cont2discrete: zoh, foh, impulse, gbt,
    /// bilinear/tustin, euler/forward_diff, and backward_diff. GBT requires
    /// a finite alpha in [0, 1]; other methods ignore alpha. Impulse matching
    /// requires D to be zero within absolute tolerance 1e-8, as in SciPy.
    ///
    /// ZOH retains physical state coordinates. FOH returns the causal
    /// realization z[k] = x[k] - H u[k], where H is the input-slope block of
    /// the augmented exponential. GBT returns `z[k] = (I-alpha*dt*A)x[k] - alpha*dt*B*u[k]`.
    /// Initial states for those realizations therefore
    /// differ from the physical continuous state when the initial input
    /// is nonzero. The resulting matrices follow SciPy's convention.
    pub fn to_discrete(
        &self,
        dt: f64,
        method: &str,
        alpha: Option<f64>,
        mode: RuntimeMode,
    ) -> Result<Self, SignalError> {
        let (n, m, p) = self.dimensions()?;
        if self.dt.is_some() {
            return Err(SignalError::UnsupportedMode {
                detail: "to_discrete requires a continuous-time state-space model".into(),
            });
        }
        sampling_period(dt)?;
        check_size(mode, &[n, m, p])?;
        let weight = match method {
            "gbt" => Some(alpha.ok_or_else(|| SignalError::InvalidParameter {
                detail: "generalized bilinear discretization requires alpha".into(),
            })?),
            "euler" | "forward_diff" => Some(0.0),
            "bilinear" | "tustin" => Some(0.5),
            "backward_diff" => Some(1.0),
            "zoh" | "foh" | "impulse" => None,
            other => {
                return Err(SignalError::UnsupportedMode {
                    detail: format!("unknown state-space discretization method: {other}"),
                });
            }
        };
        if weight.is_some_and(|weight| !weight.is_finite() || !(0.0..=1.0).contains(&weight)) {
            return Err(SignalError::InvalidParameter {
                detail: "generalized bilinear alpha must be finite and in [0, 1]".into(),
            });
        }
        if method == "impulse" && self.d.iter().flatten().any(|value| value.abs() > 1.0e-8) {
            return Err(SignalError::InvalidParameter {
                detail: "impulse discretization requires a strictly proper system".into(),
            });
        }
        if n == 0 {
            return Self::new_discrete(
                self.a.clone(),
                self.b.clone(),
                self.c.clone(),
                if method == "impulse" {
                    vec![vec![0.0; m]; p]
                } else {
                    self.d.clone()
                },
                dt,
            );
        }

        let (a, b, c, d) = if let Some(weight) = weight {
            let mut denominator = vec![vec![0.0; n]; n];
            let mut numerator = vec![vec![0.0; n]; n];
            for i in 0..n {
                for j in 0..n {
                    let identity = if i == j { 1.0 } else { 0.0 };
                    denominator[i][j] = identity - weight * dt * self.a[i][j];
                    numerator[i][j] = identity + (1.0 - weight) * dt * self.a[i][j];
                }
                finite_result(&denominator[i])?;
                finite_result(&numerator[i])?;
            }
            let options = DecompOptions {
                mode,
                check_finite: true,
            };
            // Factor each coefficient matrix once, then reuse it for all
            // state, input, and output right-hand sides. No inverse is formed.
            let factor =
                fsci_linalg::lu_factor(&denominator, options).map_err(discretization_error)?;
            let a = solve_columns(&factor, &numerator)?;
            let b = solve_columns(&factor, &scaled(&self.b, dt))?;
            let transposed_factor = fsci_linalg::lu_factor(&transpose(&denominator), options)
                .map_err(discretization_error)?;
            let c = transpose(&solve_columns(&transposed_factor, &transpose(&self.c))?);
            let mut d = self.d.clone();
            add_product(&mut d, &self.c, &b, weight)?;
            (a, b, c, d)
        } else if method == "impulse" {
            let a = exponential(scaled(&self.a, dt), mode)?;
            let mut b = vec![vec![0.0; m]; n];
            add_product(&mut b, &a, &self.b, dt)?;
            let mut d = vec![vec![0.0; m]; p];
            add_product(&mut d, &self.c, &self.b, dt)?;
            (a, b, self.c.clone(), d)
        } else {
            let linear = method == "foh";
            let (a, mut b, slope) = self.hold_transition(dt, linear, mode)?;
            let mut d = self.d.clone();
            if linear {
                // Simulation uses physical x and both endpoint inputs.
                // A causal FOH model instead uses z=x-Hu, requiring BOTH
                // the A*H input correction and the C*H feedthrough.
                add_product(&mut b, &a, &slope, 1.0)?;
                add_product(&mut d, &self.c, &slope, 1.0)?;
            }
            (a, b, self.c.clone(), d)
        };
        Self::new_discrete(a, b, c, d, dt)
    }

    fn dimensions(&self) -> Result<(usize, usize, usize), SignalError> {
        let n = self.a.len();
        let p = self.d.len();
        let m = self.d.first().map_or(0, Vec::len);
        if m == 0 || p == 0 {
            return Err(SignalError::InvalidInputShape {
                detail: "state-space models require at least one input and one output".into(),
            });
        }
        for (name, matrix, rows, columns) in [
            ("A", &self.a, n, n),
            ("B", &self.b, n, m),
            ("C", &self.c, p, n),
            ("D", &self.d, p, m),
        ] {
            check_matrix(name, matrix, rows, columns)?;
        }
        if let Some(dt) = self.dt {
            sampling_period(dt)?;
        }
        Ok((n, m, p))
    }

    /// Physical-state transition: x_next = F x + G0 u_left + G1 u_right.
    /// The augmented input-slope block is an identity, not dt times identity.
    fn hold_transition(
        &self,
        dt: f64,
        linear: bool,
        mode: RuntimeMode,
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>), SignalError> {
        let n = self.a.len();
        let m = self.d[0].len();
        let size = m
            .checked_mul(if linear { 2 } else { 1 })
            .and_then(|inputs| n.checked_add(inputs))
            .ok_or_else(|| SignalError::InvalidParameter {
                detail: "state-space exponential dimension overflow".into(),
            })?;
        check_size(mode, &[size])?;
        let mut augmented = vec![vec![0.0; size]; size];
        for i in 0..n {
            for j in 0..n {
                augmented[i][j] = self.a[i][j] * dt;
            }
            for j in 0..m {
                augmented[i][n + j] = self.b[i][j] * dt;
            }
        }
        if linear {
            for i in 0..m {
                augmented[n + i][n + m + i] = 1.0;
            }
        }
        let e = exponential(augmented, mode)?;
        let transition = e[..n].iter().map(|row| row[..n].to_vec()).collect();
        let mut left: Vec<Vec<f64>> = e[..n].iter().map(|row| row[n..n + m].to_vec()).collect();
        let mut right = vec![vec![0.0; m]; n];
        if linear {
            for i in 0..n {
                for j in 0..m {
                    right[i][j] = e[i][n + m + j];
                    left[i][j] -= right[i][j];
                }
                finite_result(&left[i])?;
            }
        }
        Ok((transition, left, right))
    }
}

fn check_matrix(
    name: &str,
    matrix: &[Vec<f64>],
    rows: usize,
    columns: usize,
) -> Result<(), SignalError> {
    if matrix.len() != rows || matrix.iter().any(|row| row.len() != columns) {
        return Err(SignalError::InvalidInputShape {
            detail: format!("{name} must have shape ({rows}, {columns})"),
        });
    }
    for row in matrix {
        finite_slice(name, row)?;
    }
    Ok(())
}

fn finite_slice(name: &str, values: &[f64]) -> Result<(), SignalError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SignalError::NonFiniteInput {
            detail: format!("{name} must contain only finite values"),
        });
    }
    Ok(())
}

fn finite_result(values: &[f64]) -> Result<(), SignalError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SignalError::NumericalFailure(
            "state-space calculation exceeded the finite numeric range".into(),
        ));
    }
    Ok(())
}

fn sampling_period(dt: f64) -> Result<(), SignalError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(SignalError::InvalidParameter {
            detail: "sampling period must be finite and positive".into(),
        });
    }
    Ok(())
}

fn check_size(mode: RuntimeMode, dimensions: &[usize]) -> Result<(), SignalError> {
    if mode == RuntimeMode::Hardened && dimensions.iter().any(|&size| size > HARDENED_MAX_DIM) {
        return Err(SignalError::InvalidInputShape {
            detail: format!("state-space dimension exceeds hardened limit {HARDENED_MAX_DIM}"),
        });
    }
    Ok(())
}

fn check_trajectory(samples: usize, states: usize, outputs: usize) -> Result<(), SignalError> {
    let bytes = states
        .checked_add(outputs)
        .and_then(|width| width.checked_add(1))
        .and_then(|width| width.checked_mul(std::mem::size_of::<f64>()))
        .and_then(|row_bytes| row_bytes.checked_add(2 * std::mem::size_of::<Vec<f64>>()))
        .and_then(|row_bytes| samples.checked_mul(row_bytes));
    if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
        return Err(SignalError::InvalidInputShape {
            detail: "state-space response size exceeds the addressable range".into(),
        });
    }
    Ok(())
}

fn initial_state(x0: Option<&[f64]>, n: usize) -> Result<Vec<f64>, SignalError> {
    if let Some(state) = x0 {
        if state.len() != n {
            return Err(SignalError::InvalidInputLength {
                expected: n,
                actual: state.len(),
            });
        }
        finite_slice("initial state", state)?;
        Ok(state.to_vec())
    } else {
        Ok(vec![0.0; n])
    }
}

fn continuous_grid(t: &[f64]) -> Result<(), SignalError> {
    finite_slice("time grid", t)?;
    if t.first().is_some_and(|&first| first < 0.0) {
        return Err(SignalError::InvalidParameter {
            detail: "continuous time grid must start at a nonnegative time".into(),
        });
    }
    if t.len() > 1 {
        let step = t[1] - t[0];
        if step <= 0.0
            || t.windows(2).any(|pair| {
                let difference = pair[1] - pair[0];
                difference <= 0.0 || (difference - step).abs() > 1.0e-8 + 1.0e-5 * step.abs()
            })
        {
            return Err(SignalError::InvalidParameter {
                detail: "continuous time grid must be increasing and equally spaced".into(),
            });
        }
    }
    Ok(())
}

fn scaled(matrix: &[Vec<f64>], factor: f64) -> Vec<Vec<f64>> {
    matrix
        .iter()
        .map(|row| row.iter().map(|value| value * factor).collect())
        .collect()
}

fn exponential(matrix: Vec<Vec<f64>>, mode: RuntimeMode) -> Result<Vec<Vec<f64>>, SignalError> {
    for row in &matrix {
        finite_result(row)?;
    }
    let result = expm(
        &matrix,
        DecompOptions {
            mode,
            check_finite: true,
        },
    )
    .map_err(|error| {
        SignalError::NumericalFailure(format!("state-space exponential failed: {error}"))
    })?;
    for row in &result {
        finite_result(row)?;
    }
    Ok(result)
}

fn matvec(matrix: &[Vec<f64>], vector: &[f64]) -> Result<Vec<f64>, SignalError> {
    let result: Vec<f64> = matrix
        .iter()
        .map(|row| row.iter().zip(vector).map(|(a, x)| a * x).sum())
        .collect();
    finite_result(&result)?;
    Ok(result)
}

fn add_matvec(target: &mut [f64], matrix: &[Vec<f64>], vector: &[f64]) -> Result<(), SignalError> {
    for (value, row) in target.iter_mut().zip(matrix) {
        *value += row.iter().zip(vector).map(|(a, x)| a * x).sum::<f64>();
    }
    finite_result(target)
}

fn linspace(stop: f64, count: usize) -> Vec<f64> {
    if count < 2 {
        return vec![0.0; count];
    }
    let step = stop / (count - 1) as f64;
    let mut times: Vec<f64> = (0..count).map(|index| index as f64 * step).collect();
    times[count - 1] = stop;
    times
}

fn transpose(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let columns = matrix.first().map_or(0, Vec::len);
    (0..columns)
        .map(|j| matrix.iter().map(|row| row[j]).collect())
        .collect()
}

fn discretization_error(error: fsci_linalg::LinalgError) -> SignalError {
    SignalError::NumericalFailure(format!("state-space discretization solve failed: {error}"))
}

fn solve_columns(
    factor: &fsci_linalg::LuFactorResult,
    rhs: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, SignalError> {
    for row in rhs {
        finite_result(row)?;
    }
    let columns = rhs.first().map_or(0, Vec::len);
    let mut result = vec![vec![0.0; columns]; rhs.len()];
    for j in 0..columns {
        let column: Vec<f64> = rhs.iter().map(|row| row[j]).collect();
        let solution = fsci_linalg::lu_solve(factor, &column)
            .map_err(discretization_error)?
            .x;
        finite_result(&solution)?;
        for (row, value) in result.iter_mut().zip(solution) {
            row[j] = value;
        }
    }
    Ok(result)
}

fn add_product(
    target: &mut [Vec<f64>],
    left: &[Vec<f64>],
    right: &[Vec<f64>],
    factor: f64,
) -> Result<(), SignalError> {
    if factor == 0.0 {
        return Ok(());
    }
    for (row, left_row) in target.iter_mut().zip(left) {
        for (j, value) in row.iter_mut().enumerate() {
            let product = left_row
                .iter()
                .zip(right)
                .map(|(coefficient, right_row)| coefficient * right_row[j])
                .sum::<f64>();
            *value += factor * product;
        }
        finite_result(row)?;
    }
    Ok(())
}
