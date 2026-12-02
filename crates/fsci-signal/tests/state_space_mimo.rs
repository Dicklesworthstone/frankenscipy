//! Matrix-valued state-space simulation: independent analytical solutions and
//! a live SciPy oracle. Set FSCI_REQUIRE_SCIPY_ORACLE=1 to require the pinned
//! SciPy 1.17.1 / NumPy 2.4.3 oracle instead of allowing an unavailable oracle.

use fsci_signal::{
    Dlti, HARDENED_MAX_DIM, Lti, RuntimeMode, StateSpaceMimo, StateSpaceResponse, dimpulse, dlsim,
    dlsim_with_time, dstep, tf2ss,
};
use std::process::Command;

const MODES: [RuntimeMode; 2] = [RuntimeMode::Strict, RuntimeMode::Hardened];

fn assert_vector(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite()
                && expected.is_finite()
                && (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
            "entry {index}: actual={actual:.17e}, expected={expected:.17e}"
        );
    }
}

fn assert_matrix(actual: &[Vec<f64>], expected: &[Vec<f64>], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_vector(actual, expected, tolerance);
    }
}

fn assert_response(
    actual: &StateSpaceResponse,
    t: &[f64],
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    tolerance: f64,
) {
    assert_vector(&actual.t, t, 2.0e-14);
    assert_matrix(&actual.x, x, tolerance);
    assert_matrix(&actual.y, y, tolerance);
}

fn integrator() -> StateSpaceMimo {
    StateSpaceMimo::new(
        vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        vec![vec![1.0, 2.0], vec![-1.0, 0.5]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![2.0, -1.0]],
        vec![vec![0.2, -0.3], vec![0.0, 1.0], vec![-1.0, 0.0]],
    )
    .unwrap()
}

fn integrator_output(x: &[f64], u: &[f64]) -> Vec<f64> {
    vec![
        x[0] + 0.2 * u[0] - 0.3 * u[1],
        x[1] + u[1],
        2.0 * x[0] - x[1] - u[0],
    ]
}

#[test]
fn mimo_lsim_integrates_affine_input_and_keeps_all_outputs_and_states() {
    let model = integrator();
    let t: Vec<f64> = (0..9).map(|i| f64::from(i) / 8.0).collect();
    let u: Vec<Vec<f64>> = t
        .iter()
        .map(|&time| vec![1.0 + 2.0 * time, -0.5 + 3.0 * time])
        .collect();
    let x0 = [0.25, -0.5];

    for interp in [false, true] {
        let x: Vec<Vec<f64>> = t
            .iter()
            .map(|&time| {
                // Integral of the ramp, or the left-endpoint staircase.
                let ramp_integral = if interp {
                    0.5 * time * time
                } else {
                    0.5 * time * (time - 0.125)
                };
                let i0 = time + 2.0 * ramp_integral;
                let i1 = -0.5 * time + 3.0 * ramp_integral;
                vec![x0[0] + i0 + 2.0 * i1, x0[1] - i0 + 0.5 * i1]
            })
            .collect();
        let y: Vec<Vec<f64>> = x
            .iter()
            .zip(&u)
            .map(|(x, u)| integrator_output(x, u))
            .collect();
        for mode in MODES {
            let actual = model.lsim(Some(&u), &t, Some(&x0), interp, mode).unwrap();
            assert_response(&actual, &t, &x, &y, 2.0e-12);
        }
    }
}

#[test]
fn mimo_lsim_nilpotent_dynamics_distinguish_zoh_and_foh() {
    // A^2=0: the augmented exponentials terminate as finite polynomials.
    // The mixed A*B terms make this stronger than a decoupled integrator.
    let model = StateSpaceMimo::new(
        vec![vec![0.0, 1.0], vec![0.0, 0.0]],
        vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        vec![vec![1.0, -1.0], vec![2.0, 1.0]],
        vec![vec![0.5, -0.25], vec![1.0, 0.0]],
    )
    .unwrap();
    let u = [vec![1.0, -2.0], vec![2.0, 0.5]];
    let t = [0.0, 0.2];
    let x0 = [0.3, -0.2];
    for mode in MODES {
        let zoh = model.lsim(Some(&u), &t, Some(&x0), false, mode).unwrap();
        assert_response(
            &zoh,
            &t,
            &[x0.to_vec(), vec![-0.44, -1.2]],
            &[vec![1.5, 1.4], vec![1.635, -0.08]],
            2.0e-13,
        );
        let foh = model.lsim(Some(&u), &t, Some(&x0), true, mode).unwrap();
        assert_response(
            &foh,
            &t,
            &[x0.to_vec(), vec![0.246_666_666_666_666_67, 0.1]],
            &[
                vec![1.5, 1.4],
                vec![1.021_666_666_666_666_7, 2.593_333_333_333_333_3],
            ],
            2.0e-13,
        );
    }
}

#[test]
fn mimo_lsim_resolves_stiff_decay_with_large_sample_intervals() {
    let model = StateSpaceMimo::new(
        vec![vec![-1.0, 0.0], vec![0.0, -10_000.0]],
        vec![vec![1.0, 2.0], vec![-0.5, 1.0]],
        vec![vec![1.0, -2.0], vec![0.5, 1.0]],
        vec![vec![0.3, 0.0], vec![0.0, -0.2]],
    )
    .unwrap();
    let t: Vec<f64> = (0..51).map(|i| f64::from(i) * 0.01).collect();
    let u = vec![vec![0.7, -1.2]; t.len()];
    let x0 = [0.2, -0.4];
    let force = [-1.7, -1.55];
    let x: Vec<Vec<f64>> = t
        .iter()
        .map(|&time| {
            [-1.0_f64, -10_000.0]
                .iter()
                .enumerate()
                .map(|(i, &rate)| {
                    x0[i] * (rate * time).exp() + force[i] * (rate * time).exp_m1() / rate
                })
                .collect()
        })
        .collect();
    let y: Vec<Vec<f64>> = x
        .iter()
        .map(|state| {
            vec![
                state[0] - 2.0 * state[1] + 0.21,
                0.5 * state[0] + state[1] + 0.24,
            ]
        })
        .collect();
    for mode in MODES {
        for interp in [false, true] {
            let actual = model.lsim(Some(&u), &t, Some(&x0), interp, mode).unwrap();
            assert_response(&actual, &t, &x, &y, 3.0e-10);
        }
    }
}

#[test]
fn mimo_lsim_advances_initial_state_to_the_first_requested_time() {
    let model = StateSpaceMimo::new(
        vec![vec![-1.0, 0.0], vec![0.0, -2.0]],
        vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        vec![vec![1.0, -1.0], vec![2.0, 1.0]],
        vec![vec![0.5, -0.25], vec![1.0, 0.0]],
    )
    .unwrap();
    let x0 = [2.0, -1.0];
    for t in [vec![0.4_f64], vec![0.4_f64, 0.6, 0.8]] {
        let x: Vec<Vec<f64>> = t
            .iter()
            .map(|&time| vec![2.0 * (-time).exp(), -(-2.0 * time).exp()])
            .collect();
        let y: Vec<Vec<f64>> = x
            .iter()
            .map(|state| vec![state[0] - state[1], 2.0 * state[0] + state[1]])
            .collect();
        let zero = vec![vec![0.0; 2]; t.len()];
        for mode in MODES {
            let none = model.lsim(None, &t, Some(&x0), true, mode).unwrap();
            let zeros = model.lsim(Some(&zero), &t, Some(&x0), false, mode).unwrap();
            assert_response(&none, &t, &x, &y, 2.0e-12);
            assert_response(&zeros, &t, &x, &y, 2.0e-12);
        }
    }
}

#[test]
fn mimo_zero_equilibrium_does_not_evaluate_an_irrelevant_overflowing_exponential() {
    let model = StateSpaceMimo::new(
        vec![vec![1.0e300]],
        vec![vec![1.0, 2.0]],
        vec![vec![1.0], vec![-2.0]],
        vec![vec![0.5, -0.25], vec![1.0, 0.0]],
    )
    .unwrap();
    let t = [1.0, 2.0];
    let zeros = vec![vec![0.0, 0.0]; 2];
    for mode in MODES {
        for input in [None, Some(zeros.as_slice())] {
            let actual = model.lsim(input, &t, None, true, mode).unwrap();
            assert_response(
                &actual,
                &t,
                &[vec![0.0], vec![0.0]],
                &[vec![0.0, 0.0], vec![0.0, 0.0]],
                0.0,
            );
        }
    }
}

#[test]
fn mimo_dlsim_preserves_state_coordinates_and_direct_feedthrough() {
    let model = StateSpaceMimo::new_discrete(
        vec![vec![1.0, 1.0], vec![0.0, 1.0]],
        vec![vec![1.0, 0.5], vec![0.0, 2.0]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, -1.0]],
        vec![vec![0.1, 0.0], vec![0.0, -0.2], vec![1.0, 0.5]],
        0.25,
    )
    .unwrap();
    let u = [
        vec![1.0, 2.0],
        vec![-1.0, 0.5],
        vec![0.0, -1.0],
        vec![2.0, 0.0],
    ];
    let x0 = [0.5, -0.25];
    let x = [
        vec![0.5, -0.25],
        vec![2.25, 3.75],
        vec![5.25, 4.75],
        vec![9.5, 2.75],
    ];
    let y = [
        vec![0.6, -0.65, 2.75],
        vec![2.15, 3.65, -2.25],
        vec![5.25, 4.95, 0.0],
        vec![9.7, 2.75, 8.75],
    ];
    for mode in MODES {
        let actual = model.dlsim(&u, None, Some(&x0), mode).unwrap();
        assert_response(&actual, &[0.0, 0.25, 0.5, 0.75], &x, &y, 2.0e-13);
    }
}

#[test]
fn mimo_dlsim_resamples_and_extrapolates_each_input_on_the_scipy_grid() {
    let mut model = integrator();
    model.a = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    model.dt = Some(0.25);
    // floor(1.05/.25)+1 = 5 samples, spanning 0..1.05 rather than 0..1.
    // The first requested output is before the first input observation.
    let input_t = [0.2, 0.65, 1.05];
    let u: Vec<Vec<f64>> = input_t
        .iter()
        .map(|&time| vec![1.0 + 2.0 * time, -0.5 + 3.0 * time])
        .collect();
    let t = [0.0, 0.2625, 0.525, 0.7875, 1.05];
    let x0 = [0.25, -0.5];
    let x: Vec<Vec<f64>> = (0..5)
        .map(|index| {
            let k = f64::from(index);
            let sum_t = 0.2625 * k * (k - 1.0) / 2.0;
            let i0 = k + 2.0 * sum_t;
            let i1 = -0.5 * k + 3.0 * sum_t;
            vec![x0[0] + i0 + 2.0 * i1, x0[1] - i0 + 0.5 * i1]
        })
        .collect();
    let y: Vec<Vec<f64>> = x
        .iter()
        .zip(t)
        .map(|(x, time)| integrator_output(x, &[1.0 + 2.0 * time, -0.5 + 3.0 * time]))
        .collect();
    for mode in MODES {
        let actual = model.dlsim(&u, Some(&input_t), Some(&x0), mode).unwrap();
        assert_response(&actual, &t, &x, &y, 2.0e-12);
    }
}

#[test]
fn mimo_static_gain_and_siso_outputs_keep_two_dimensional_shapes() {
    let continuous = StateSpaceMimo::new(
        vec![],
        vec![],
        vec![vec![], vec![]],
        vec![vec![2.0, -1.0], vec![0.5, 3.0]],
    )
    .unwrap();
    let discrete = StateSpaceMimo::new_discrete(
        vec![],
        vec![],
        vec![vec![], vec![]],
        vec![vec![2.0, -1.0], vec![0.5, 3.0]],
        0.2,
    )
    .unwrap();
    let u = [vec![1.0, 2.0], vec![-1.0, 0.5], vec![2.0, -1.0]];
    let t = [0.0, 0.2, 0.4];
    let x = vec![Vec::new(); t.len()];
    let y = [vec![0.0, 6.5], vec![-2.5, 1.0], vec![5.0, -2.0]];
    for mode in MODES {
        assert_response(
            &continuous.lsim(Some(&u), &t, None, true, mode).unwrap(),
            &t,
            &x,
            &y,
            1.0e-14,
        );
        assert_response(
            &discrete.dlsim(&u, None, None, mode).unwrap(),
            &t,
            &x,
            &y,
            1.0e-14,
        );

        let siso = StateSpaceMimo::new(
            vec![vec![-2.0]],
            vec![vec![1.0]],
            vec![vec![3.0]],
            vec![vec![0.25]],
        )
        .unwrap();
        let input = [vec![1.0], vec![-0.5], vec![2.0]];
        let actual = siso
            .lsim(Some(&input), &t, Some(&[0.4]), true, mode)
            .unwrap();
        let reference = Lti::new(vec![0.25, 3.5], vec![1.0, 2.0])
            .unwrap()
            .lsim(&[1.0, -0.5, 2.0], &t, Some(&[0.4]), true)
            .unwrap();
        assert_eq!(actual.x.len(), 3);
        assert!(actual.x.iter().all(|row| row.len() == 1));
        assert!(actual.y.iter().all(|row| row.len() == 1));
        assert_vector(
            &actual.y.iter().map(|row| row[0]).collect::<Vec<_>>(),
            &reference,
            2.0e-12,
        );
    }
}

#[test]
fn mimo_state_space_rejects_bad_shapes_nonfinite_data_and_time_domains() {
    let base = integrator();
    for bad in [
        (
            vec![vec![0.0]],
            base.b.clone(),
            base.c.clone(),
            base.d.clone(),
        ),
        (
            base.a.clone(),
            vec![vec![1.0], vec![2.0, 3.0]],
            base.c.clone(),
            base.d.clone(),
        ),
        (
            base.a.clone(),
            base.b.clone(),
            vec![vec![1.0]],
            base.d.clone(),
        ),
        (
            base.a.clone(),
            base.b.clone(),
            base.c.clone(),
            vec![vec![0.0]],
        ),
        (
            base.a.clone(),
            vec![vec![], vec![]],
            base.c.clone(),
            vec![vec![], vec![], vec![]],
        ),
        (base.a.clone(), base.b.clone(), vec![], vec![]),
        (
            vec![vec![f64::NAN, 0.0], vec![0.0, 0.0]],
            base.b.clone(),
            base.c.clone(),
            base.d.clone(),
        ),
    ] {
        assert!(StateSpaceMimo::new(bad.0, bad.1, bad.2, bad.3).is_err());
    }
    for dt in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(
            StateSpaceMimo::new_discrete(
                base.a.clone(),
                base.b.clone(),
                base.c.clone(),
                base.d.clone(),
                dt,
            )
            .is_err()
        );
    }
    let u = [vec![1.0, 2.0], vec![2.0, 1.0], vec![0.0, 1.0]];
    let wrong_channels = vec![vec![1.0]; 3];
    let nonfinite_input = vec![vec![f64::INFINITY, 0.0]; 3];
    for mode in MODES {
        for t in [
            vec![-0.1, 0.0, 0.1],
            vec![0.0, 0.1, 0.3],
            vec![0.2, 0.1, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.1, f64::NAN],
        ] {
            assert!(base.lsim(Some(&u), &t, None, true, mode).is_err());
        }
        assert!(
            base.lsim(Some(&u[..2]), &[0.0, 0.1, 0.2], None, true, mode)
                .is_err()
        );
        assert!(
            base.lsim(Some(&wrong_channels), &[0.0, 0.1, 0.2], None, true, mode)
                .is_err()
        );
        assert!(
            base.lsim(Some(&u), &[0.0, 0.1, 0.2], Some(&[1.0]), true, mode)
                .is_err()
        );
        assert!(
            base.lsim(Some(&nonfinite_input), &[0.0, 0.1, 0.2], None, true, mode)
                .is_err()
        );
        assert!(
            base.lsim(
                Some(&u),
                &[0.0, 0.1, 0.2],
                Some(&[f64::NAN, 0.0]),
                true,
                mode
            )
            .is_err()
        );
        assert!(base.dlsim(&u, None, None, mode).is_err());

        let mut changed = integrator();
        changed.b[0][0] = f64::INFINITY;
        assert!(
            changed
                .lsim(Some(&u), &[0.0, 0.1, 0.2], None, true, mode)
                .is_err()
        );
        changed.dt = Some(0.1);
        assert!(changed.dlsim(&u, None, None, mode).is_err());

        let discrete = StateSpaceMimo::new_discrete(
            base.a.clone(),
            base.b.clone(),
            base.c.clone(),
            base.d.clone(),
            0.1,
        )
        .unwrap();
        assert!(
            discrete
                .lsim(Some(&u), &[0.0, 0.1, 0.2], None, true, mode)
                .is_err()
        );
        assert!(discrete.dlsim(&u, Some(&[0.0, 0.2]), None, mode).is_err());
        assert!(
            discrete
                .dlsim(&u, Some(&[0.0, 0.0, 0.2]), None, mode)
                .is_err()
        );
        assert!(
            discrete
                .dlsim(&[vec![1.0, 0.0]], Some(&[0.0]), None, mode)
                .is_err()
        );
    }
}

#[test]
fn mimo_dlsim_extrapolation_preserves_finite_extreme_inputs() {
    let model =
        StateSpaceMimo::new_discrete(vec![], vec![], vec![vec![]], vec![vec![1.0]], 2.0).unwrap();
    // The direct difference of the endpoints overflows, while the
    // extrapolated value at zero is finite.
    let u = [vec![-1.0e308], vec![1.0e308]];
    let t = [0.0001, 1.0001];
    for mode in MODES {
        let actual = model.dlsim(&u, Some(&t), None, mode).unwrap();
        assert_response(&actual, &[0.0], &[vec![]], &[vec![-1.0002e308]], 5.0e-15);
    }
}

#[test]
fn mimo_dlsim_rejects_unaddressable_row_storage_before_allocating() {
    let model =
        StateSpaceMimo::new_discrete(vec![], vec![], vec![vec![]], vec![vec![1.0]], 1.0).unwrap();
    // The scalar data alone fit in isize, but the two row-vector headers
    // for each sample do not. Exercise the strict-mode capacity check.
    assert!(
        model
            .dlsim(
                &[vec![0.0], vec![0.0]],
                Some(&[0.0, 4.0e17]),
                None,
                RuntimeMode::Strict,
            )
            .is_err()
    );
}

#[test]
fn mimo_hardened_limits_precede_large_simulation_allocations() {
    let model = integrator();
    let t: Vec<f64> = (0..=HARDENED_MAX_DIM).map(|i| i as f64).collect();
    assert!(
        model
            .lsim(None, &t, None, true, RuntimeMode::Hardened)
            .is_err()
    );

    // Each model dimension is within the cap; the FOH augmented exponential is not.
    let inputs = HARDENED_MAX_DIM / 2;
    let wide = StateSpaceMimo::new(
        vec![vec![0.0]],
        vec![vec![1.0; inputs]],
        vec![vec![1.0]],
        vec![vec![0.0; inputs]],
    )
    .unwrap();
    let input = vec![vec![1.0; inputs]; 2];
    assert!(
        wide.lsim(Some(&input), &[0.0, 1.0], None, true, RuntimeMode::Hardened)
            .is_err()
    );
}

struct OracleCase {
    name: String,
    discrete: bool,
    interp: bool,
    has_input: bool,
    dt: f64,
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
    d: Vec<Vec<f64>>,
    t: Vec<f64>,
    u: Vec<Vec<f64>>,
    x0: Vec<f64>,
    expected_t: Vec<f64>,
    expected_y: Vec<Vec<f64>>,
    expected_x: Vec<Vec<f64>>,
}

fn parse_vector(lines: &mut std::str::Lines<'_>, label: &str) -> Vec<f64> {
    let mut words = lines.next().expect("oracle vector line").split_whitespace();
    assert_eq!(words.next(), Some(label));
    let len: usize = words.next().unwrap().parse().unwrap();
    let values: Vec<f64> = words.map(|value| value.parse().unwrap()).collect();
    assert_eq!(values.len(), len, "oracle vector {label}");
    values
}

fn parse_matrix(lines: &mut std::str::Lines<'_>, label: &str) -> Vec<Vec<f64>> {
    let mut words = lines.next().expect("oracle matrix line").split_whitespace();
    assert_eq!(words.next(), Some(label));
    let rows: usize = words.next().unwrap().parse().unwrap();
    let cols: usize = words.next().unwrap().parse().unwrap();
    let values: Vec<f64> = words.map(|value| value.parse().unwrap()).collect();
    assert_eq!(values.len(), rows * cols, "oracle matrix {label}");
    (0..rows)
        .map(|i| values[i * cols..(i + 1) * cols].to_vec())
        .collect()
}

fn scipy_cases() -> Option<Vec<OracleCase>> {
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let available = Command::new(&python)
        .args(["-c", "import scipy.signal; import numpy"])
        .output()
        .is_ok_and(|out| out.status.success());
    if !available {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP MIMO state-space SciPy oracle; compared cases = 0");
        return None;
    }
    let script = r#"
import os
import numpy as np
import scipy
from scipy import signal
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
print('versions', scipy.__version__, np.__version__)
def vector(label, value):
    value = np.asarray(value, dtype=float).reshape(-1)
    print(label, value.size, *(format(v, '.17g') for v in value))
def matrix(label, value):
    value = np.asarray(value, dtype=float)
    assert value.ndim == 2 and np.isfinite(value).all(), label
    print(label, *value.shape, *(format(v, '.17g') for v in value.flat))
count = 0
def add(name, a, b, c, d, u, t, x0, discrete=False, dt=0., interp=True):
    global count
    a, b, c, d = [np.asarray(v, dtype=float) for v in (a, b, c, d)]
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    u = None if u is None else np.asarray(u, dtype=float).reshape(-1, m)
    t = None if t is None else np.asarray(t, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    if discrete:
        out_t, y, x = signal.dlsim((a,b,c,d,dt), u, t=t, x0=x0)
    else:
        out_t, y, x = signal.lsim((a,b,c,d), u, t, X0=x0, interp=interp)
    y = np.asarray(y).reshape(len(out_t), p)
    x = np.asarray(x).reshape(len(out_t), n)
    print('case', name, int(discrete), int(interp), int(u is not None), format(dt, '.17g'))
    matrix('a', a); matrix('b', b); matrix('c', c); matrix('d', d)
    vector('t', [] if t is None else t)
    matrix('u', np.empty((0,m)) if u is None else u)
    vector('x0', x0)
    vector('expected_t', out_t)
    matrix('expected_y', y); matrix('expected_x', x)
    count += 1
a = [[-1.5,.4,.2],[0.,-.5,.3],[-.1,0.,-2.]]
b = [[1.,-.5],[.2,1.],[.7,.3]]
c = [[1.,0.,-.5],[.2,1.,.4]]
d = [[.2,-.1],[.4,.3]]
t = np.linspace(0.,1.,11)
u = np.column_stack((np.sin(2*t), 1.-.7*t))
x0 = [.25,-.4,.8]
add('continuous_mimo_zoh',a,b,c,d,u,t,x0,interp=False)
add('continuous_mimo_foh',a,b,c,d,u,t,x0)
add('continuous_nonzero_start',a,b,c,d,u,t+.4,x0)
add('continuous_zero_input',a,b,c,d,None,t+.2,x0)
add('continuous_single_sample',a,b,c,d,[[.7,-.2]],[.35],x0)
add('continuous_siso',[[-2.]],[[1.]],[[3.]],[[.25]],u[:,:1],t,[.4])
add('continuous_simo',[[-.7]],[[1.]],[[1.],[-2.],[.5]],[[.1],[0.],[.4]],u[:,:1],t,[.3])
add('continuous_miso',[[-1.]],[[1.,-.5,.2]],[[2.]],[[.3,.1,-.4]],np.column_stack((u,t*t)),t,[-.2])
add('continuous_static_gain',np.zeros((0,0)),np.zeros((0,2)),np.zeros((3,0)),[[1.,2.],[-.5,.3],[.2,-1.]],u,t,[])
st = np.linspace(0.,.2,21)
add('continuous_stiff',np.diag([-1.,-1.e4]),[[1.,2.],[-.5,1.]],[[1.,-2.],[.5,1.]],[[.3,0.],[0.,-.2]],np.tile([.7,-1.2],(len(st),1)),st,[.2,-.4])
ad = [[.7,.1,0.],[-.2,.5,.3],[0.,0.,.2]]
add('discrete_mimo',ad,b,c,d,u,None,x0,discrete=True,dt=.2)
add('discrete_resampled',ad,b,c,d,[[1.,-2.],[.4,.7],[-.2,1.3],[2.,.1]],[0.,.31,.85,1.13],x0,discrete=True,dt=.2)
add('discrete_extrapolated',ad,b,c,d,[[1.,-2.],[-.2,1.3],[2.,.1]],[.15,.7,1.13],x0,discrete=True,dt=.2)
add('discrete_siso',[[.7]],[[1.]],[[3.]],[[.25]],u[:,:1],None,[.4],discrete=True,dt=.15)
add('discrete_static_gain',np.zeros((0,0)),np.zeros((0,2)),np.zeros((3,0)),[[1.,2.],[-.5,.3],[.2,-1.]],u,None,[],discrete=True,dt=.1)
assert count == 15
"#;
    let output = Command::new(&python)
        .args(["-c", script])
        .output()
        .expect("launch state-space SciPy oracle");
    assert!(
        output.status.success(),
        "state-space oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut lines = stdout.lines();
    let versions = lines.next().expect("oracle versions");
    assert!(versions.starts_with("versions "));
    if required {
        assert_eq!(versions, "versions 1.17.1 2.4.3");
    }
    eprintln!("{versions}");
    let mut cases = Vec::new();
    while let Some(header) = lines.next() {
        let mut header = header.split_whitespace();
        assert_eq!(header.next(), Some("case"));
        let name = header.next().unwrap().to_string();
        let discrete = header.next().unwrap() == "1";
        let interp = header.next().unwrap() == "1";
        let has_input = header.next().unwrap() == "1";
        let dt = header.next().unwrap().parse().unwrap();
        assert!(header.next().is_none());
        cases.push(OracleCase {
            name,
            discrete,
            interp,
            has_input,
            dt,
            a: parse_matrix(&mut lines, "a"),
            b: parse_matrix(&mut lines, "b"),
            c: parse_matrix(&mut lines, "c"),
            d: parse_matrix(&mut lines, "d"),
            t: parse_vector(&mut lines, "t"),
            u: parse_matrix(&mut lines, "u"),
            x0: parse_vector(&mut lines, "x0"),
            expected_t: parse_vector(&mut lines, "expected_t"),
            expected_y: parse_matrix(&mut lines, "expected_y"),
            expected_x: parse_matrix(&mut lines, "expected_x"),
        });
    }
    assert_eq!(
        cases.len(),
        15,
        "every declared oracle case must be compared"
    );
    Some(cases)
}

#[test]
fn mimo_state_space_matches_live_scipy_for_outputs_and_original_states() {
    let Some(cases) = scipy_cases() else {
        return;
    };
    let mut compared = 0;
    for case in &cases {
        let model = if case.discrete {
            StateSpaceMimo::new_discrete(
                case.a.clone(),
                case.b.clone(),
                case.c.clone(),
                case.d.clone(),
                case.dt,
            )
        } else {
            StateSpaceMimo::new(
                case.a.clone(),
                case.b.clone(),
                case.c.clone(),
                case.d.clone(),
            )
        }
        .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        for mode in MODES {
            let actual = if case.discrete {
                model.dlsim(
                    &case.u,
                    (!case.t.is_empty()).then_some(case.t.as_slice()),
                    Some(&case.x0),
                    mode,
                )
            } else {
                model.lsim(
                    case.has_input.then_some(case.u.as_slice()),
                    &case.t,
                    Some(&case.x0),
                    case.interp,
                    mode,
                )
            }
            .unwrap_or_else(|error| panic!("{} ({mode:?}): {error}", case.name));
            eprintln!("comparing {} ({mode:?})", case.name);
            assert_response(
                &actual,
                &case.expected_t,
                &case.expected_x,
                &case.expected_y,
                3.0e-10,
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 30);
    eprintln!("MIMO state-space compared cases = 30/30; outputs and original states");
}

#[test]
fn transfer_dlsim_preserves_delays_and_controller_initial_states() {
    let delayed = Dlti::new(vec![1.0], vec![1.0, -0.5], 0.25).unwrap();
    let impulse = [1.0, 0.0, 0.0, 0.0];
    assert_vector(
        &delayed.dlsim(&impulse, None).unwrap(),
        &[0.0, 1.0, 0.5, 0.25],
        0.0,
    );
    assert_vector(&delayed.impulse(4).unwrap(), &[0.0, 1.0, 0.5, 0.25], 0.0);
    assert_vector(&delayed.step(4).unwrap(), &[0.0, 1.0, 1.5, 1.75], 0.0);
    assert_vector(
        &dimpulse(&delayed, Some(4)).unwrap().1,
        &[0.0, 1.0, 0.5, 0.25],
        0.0,
    );
    assert_vector(
        &dstep(&delayed, Some(4)).unwrap().1,
        &[0.0, 1.0, 1.5, 1.75],
        0.0,
    );

    let pure_delay = Dlti::new(vec![2.0], vec![1.0, 0.0, 0.0], 0.1).unwrap();
    assert_vector(
        &pure_delay.dlsim(&impulse, None).unwrap(),
        &[0.0, 0.0, 2.0, 0.0],
        0.0,
    );

    // x0 is a physical controller state, not a direct-form filter delay buffer.
    let system = Dlti::new(vec![1.0, 2.0], vec![1.0, -0.5, 0.06], 0.25).unwrap();
    let input = [1.0, -1.0, 0.5, 0.0];
    let x0 = [0.3, -0.2];
    let expected = [-0.1, 1.762, 1.887, -0.66222];
    assert_vector(
        &system.dlsim(&input, Some(&x0)).unwrap(),
        &expected,
        2.0e-15,
    );
    assert_vector(
        &dlsim(&system, &input, Some(&x0)).unwrap(),
        &expected,
        2.0e-15,
    );
    for mode in MODES {
        let result = system
            .dlsim_with_time(&input, None, Some(&x0), mode)
            .unwrap();
        assert_response(
            &result,
            &[0.0, 0.25, 0.5, 0.75],
            &[
                vec![0.3, -0.2],
                vec![1.162, 0.3],
                vec![-0.437, 1.162],
                vec![0.21178, -0.437],
            ],
            &expected
                .iter()
                .map(|&value| vec![value])
                .collect::<Vec<_>>(),
            2.0e-15,
        );
    }
}

#[test]
fn transfer_dlsim_resamples_input_and_exposes_the_full_trajectory() {
    let system = Dlti::new(vec![1.0], vec![1.0, -1.0], 0.25).unwrap();
    let times = [0.2, 0.65, 1.05];
    let input = [1.4, 2.3, 3.1];
    let expected_t = [0.0, 0.2625, 0.525, 0.7875, 1.05];
    let expected_x = [vec![0.25], vec![1.25], vec![2.775], vec![4.825], vec![7.4]];
    for mode in MODES {
        let result = dlsim_with_time(&system, &input, Some(&times), Some(&[0.25]), mode).unwrap();
        assert_response(&result, &expected_t, &expected_x, &expected_x, 2.0e-15);
    }
    let model = system.to_state_space().unwrap();
    assert_eq!(model.dt, Some(0.25));
    assert_eq!(model.a, vec![vec![1.0]]);
    assert_eq!(model.b, vec![vec![1.0]]);
    assert_eq!(model.c, vec![vec![1.0]]);
    assert_eq!(model.d, vec![vec![0.0]]);
}

#[test]
fn transfer_state_space_normalizes_coefficients_and_rejects_invalid_models() {
    let system = Dlti::new(vec![0.0, 2.0], vec![0.0, 2.0, -1.0], 0.1).unwrap();
    assert_vector(
        &system.dlsim(&[1.0, 0.0, 0.0], None).unwrap(),
        &[0.0, 1.0, 0.5],
        0.0,
    );
    assert_eq!(
        tf2ss(&[2.0], &[1.0]).unwrap(),
        (vec![vec![0.0]], vec![0.0], vec![0.0], 2.0)
    );
    let gain = Dlti::new(vec![2.0], vec![1.0], 0.1).unwrap();
    let response = gain
        .dlsim_with_time(&[1.0, -2.0], None, Some(&[3.0]), RuntimeMode::Strict)
        .unwrap();
    assert_response(
        &response,
        &[0.0, 0.1],
        &[vec![3.0], vec![0.0]],
        &[vec![2.0], vec![-4.0]],
        0.0,
    );
    for (num, den) in [
        (vec![1.0, 2.0, 3.0], vec![1.0, 2.0]),
        (vec![1.0], vec![0.0, 0.0]),
        (vec![f64::NAN], vec![1.0]),
        (vec![1.0], vec![1.0, f64::INFINITY]),
        (vec![1.0], vec![]),
        (vec![], vec![1.0]),
    ] {
        assert!(tf2ss(&num, &den).is_err());
    }
    let improper = Dlti::new(vec![1.0, 2.0, 3.0], vec![1.0, 2.0], 0.1).unwrap();
    assert!(improper.dlsim(&[1.0], None).is_err());
    assert!(system.dlsim(&[1.0], Some(&[1.0, 2.0])).is_err());
    assert!(system.dlsim(&[f64::NAN], None).is_err());
    assert!(system.dlsim(&[1.0], Some(&[f64::INFINITY])).is_err());
    for mode in MODES {
        assert!(
            system
                .dlsim_with_time(&[1.0, 2.0], Some(&[0.0, 0.0]), None, mode)
                .is_err()
        );
        assert!(
            system
                .dlsim_with_time(&[1.0, 2.0], Some(&[0.0, 0.1, 0.2]), None, mode)
                .is_err()
        );
    }
    assert!(system.dlsim(&[], None).unwrap().is_empty());
}

#[test]
fn transfer_dlsim_matches_live_scipy_for_delays_states_and_timed_inputs() {
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    if !Command::new(&python)
        .args(["-c", "import scipy.signal; import numpy"])
        .output()
        .is_ok_and(|out| out.status.success())
    {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP transfer-function simulation oracle; compared cases = 0");
        return;
    }
    let script = r#"
import os, warnings
import numpy as np
import scipy
from scipy import signal
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
print('versions', scipy.__version__, np.__version__)
warnings.filterwarnings('ignore', category=signal.BadCoefficients)
def vector(label, value):
    value = np.asarray(value, dtype=float).reshape(-1)
    assert np.isfinite(value).all()
    print(label, value.size, *(format(v, '.17g') for v in value))
def matrix(label, value):
    value = np.asarray(value, dtype=float)
    assert value.ndim == 2 and np.isfinite(value).all()
    print(label, *value.shape, *(format(v, '.17g') for v in value.flat))
models = [([1.], [1.,-.5]), ([2.], [1.,0.,0.]),
          ([1.,2.], [1.,-.5,.06]), ([.7,-.2,.1], [1.,-.6,.08]),
          ([0.,2.], [0.,2.,-1.]), ([0.], [1.,-.5]), ([2.], [1.]),
          ([1e-16,1.], [1.,-.4])]
rng = np.random.default_rng(73491)
for order in range(1,6):
    den = np.poly(rng.uniform(-.8,.8,order))
    for degree in (0,order):
        models.append((rng.normal(size=degree+1),den))
for index, (num,den) in enumerate(models):
    a,b,c,d = signal.tf2ss(num,den)
    x0 = np.linspace(-.3,.4,a.shape[0])
    for timed in (False,True):
        t = np.array([.15,.45,.9,1.13]) if timed else None
        u = np.array([1.3,-.2,.7,2.]) if timed else np.sin(np.arange(13)*.37)
        out_t,y,x = signal.dlsim((a,b,c,d,.2),u,t=t,x0=x0)
        print('case', index, int(timed))
        vector('num',num); vector('den',den); vector('u',u)
        vector('t',[] if t is None else t); vector('x0',x0)
        vector('expected_t',out_t); matrix('expected_y',y); matrix('expected_x',x)
assert len(models) == 18
"#;
    let output = Command::new(&python)
        .args(["-c", script])
        .output()
        .expect("launch transfer-function oracle");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut lines = stdout.lines();
    let versions = lines.next().unwrap();
    if required {
        assert_eq!(versions, "versions 1.17.1 2.4.3");
    }
    let mut compared = 0;
    while let Some(header) = lines.next() {
        assert!(header.starts_with("case "));
        let num = parse_vector(&mut lines, "num");
        let den = parse_vector(&mut lines, "den");
        let input = parse_vector(&mut lines, "u");
        let times = parse_vector(&mut lines, "t");
        let x0 = parse_vector(&mut lines, "x0");
        let expected_t = parse_vector(&mut lines, "expected_t");
        let expected_y = parse_matrix(&mut lines, "expected_y");
        let expected_x = parse_matrix(&mut lines, "expected_x");
        let system = Dlti::new(num, den, 0.2).unwrap();
        for mode in MODES {
            let result = system
                .dlsim_with_time(
                    &input,
                    (!times.is_empty()).then_some(times.as_slice()),
                    Some(&x0),
                    mode,
                )
                .unwrap_or_else(|error| panic!("{header} ({mode:?}): {error}"));
            assert_response(&result, &expected_t, &expected_x, &expected_y, 2.0e-12);
            compared += 1;
        }
        if times.is_empty() {
            assert_vector(
                &system.dlsim(&input, Some(&x0)).unwrap(),
                &expected_y.iter().map(|row| row[0]).collect::<Vec<_>>(),
                2.0e-12,
            );
        }
    }
    assert_eq!(
        compared, 72,
        "every declared transfer-function case must be compared in both modes"
    );
    eprintln!("transfer-function dlsim compared cases = 72/72; {versions}");
}
