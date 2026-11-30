//! Matrix-valued continuous-to-discrete conversion, including transformed FOH
//! state coordinates, all GBT aliases, and the transfer-function entry point.

use fsci_signal::{HARDENED_MAX_DIM, RuntimeMode, StateSpaceMimo, cont2discrete};
use std::process::Command;

const MODES: [RuntimeMode; 2] = [RuntimeMode::Strict, RuntimeMode::Hardened];
const METHODS: [(&str, Option<f64>); 9] = [
    ("zoh", None),
    ("foh", None),
    ("gbt", Some(0.3)),
    ("euler", None),
    ("forward_diff", None),
    ("bilinear", None),
    ("tustin", None),
    ("backward_diff", None),
    ("impulse", None),
];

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

fn nilpotent() -> StateSpaceMimo {
    StateSpaceMimo::new(
        vec![vec![0.0, 1.0], vec![0.0, 0.0]],
        vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        vec![vec![1.0, -1.0], vec![2.0, 1.0]],
        vec![vec![0.5, -0.25], vec![1.0, 0.0]],
    )
    .unwrap()
}

#[test]
fn mimo_discretization_matches_finite_polynomials_for_every_method() {
    // A^2=0 gives exact, short polynomial formulas. In particular, no
    // inverse of A exists, and C*A differs from A*C.
    for (method, alpha) in METHODS {
        let mut model = nilpotent();
        let (b, c, d) = match method {
            "zoh" => (
                vec![vec![0.26, 0.48], vec![0.6, 0.8]],
                model.c.clone(),
                model.d.clone(),
            ),
            "foh" => (
                vec![vec![0.32, 0.56], vec![0.6, 0.8]],
                model.c.clone(),
                vec![
                    vec![0.32, -0.423_333_333_333_333_34],
                    vec![1.54, 0.853_333_333_333_333_4],
                ],
            ),
            "gbt" => (
                vec![vec![0.236, 0.448], vec![0.6, 0.8]],
                vec![vec![1.0, -0.94], vec![2.0, 1.12]],
                vec![vec![0.3908, -0.3556], vec![1.3216, 0.5088]],
            ),
            "euler" | "forward_diff" => (
                vec![vec![0.2, 0.4], vec![0.6, 0.8]],
                model.c.clone(),
                model.d.clone(),
            ),
            "bilinear" | "tustin" => (
                vec![vec![0.26, 0.48], vec![0.6, 0.8]],
                vec![vec![1.0, -0.9], vec![2.0, 1.2]],
                vec![vec![0.33, -0.41], vec![1.56, 0.88]],
            ),
            "backward_diff" => (
                vec![vec![0.32, 0.56], vec![0.6, 0.8]],
                vec![vec![1.0, -0.8], vec![2.0, 1.4]],
                vec![vec![0.22, -0.49], vec![2.24, 1.92]],
            ),
            "impulse" => {
                model.d = vec![vec![0.0; 2]; 2];
                (
                    vec![vec![0.32, 0.56], vec![0.6, 0.8]],
                    model.c.clone(),
                    vec![vec![-0.4, -0.4], vec![1.0, 1.6]],
                )
            }
            _ => unreachable!(),
        };
        for mode in MODES {
            let actual = model
                .to_discrete(0.2, method, alpha, mode)
                .unwrap_or_else(|error| panic!("{method} ({mode:?}): {error}"));
            assert_eq!(actual.dt, Some(0.2));
            assert_matrix(&actual.a, &[vec![1.0, 0.2], vec![0.0, 1.0]], 2.0e-12);
            assert_matrix(&actual.b, &b, 2.0e-12);
            assert_matrix(&actual.c, &c, 2.0e-12);
            assert_matrix(&actual.d, &d, 2.0e-12);
        }
    }
}

#[test]
fn mimo_hold_discretizations_reproduce_physical_trajectories() {
    let model = nilpotent();
    let u = [
        vec![1.0, -2.0],
        vec![2.0, 0.5],
        vec![-1.0, 3.0],
        vec![0.1, -0.4],
        vec![2.0, 1.0],
    ];
    let t: Vec<f64> = (0..5).map(|i| f64::from(i) * 0.2).collect();
    let x0 = [0.3, -0.2];
    // H = h*B/2 + h^2*A*B/6, computed analytically for A^2=0.
    let h = [[0.12, 0.226_666_666_666_666_66], [0.3, 0.4]];
    let z0 = [
        x0[0] - h[0][0] * u[0][0] - h[0][1] * u[0][1],
        x0[1] - h[1][0] * u[0][0] - h[1][1] * u[0][1],
    ];
    for mode in MODES {
        let continuous_zoh = model.lsim(Some(&u), &t, Some(&x0), false, mode).unwrap();
        let zoh = model
            .to_discrete(0.2, "zoh", None, mode)
            .unwrap()
            .dlsim(&u, None, Some(&x0), mode)
            .unwrap();
        assert_matrix(&zoh.x, &continuous_zoh.x, 3.0e-11);
        assert_matrix(&zoh.y, &continuous_zoh.y, 3.0e-11);

        let continuous_foh = model.lsim(Some(&u), &t, Some(&x0), true, mode).unwrap();
        let foh = model
            .to_discrete(0.2, "foh", None, mode)
            .unwrap()
            .dlsim(&u, None, Some(&z0), mode)
            .unwrap();
        assert_matrix(&foh.y, &continuous_foh.y, 3.0e-11);
        let physical: Vec<Vec<f64>> = foh
            .x
            .iter()
            .zip(&u)
            .map(|(z, input)| {
                vec![
                    z[0] + h[0][0] * input[0] + h[0][1] * input[1],
                    z[1] + h[1][0] * input[0] + h[1][1] * input[1],
                ]
            })
            .collect();
        assert_matrix(&physical, &continuous_foh.x, 3.0e-11);
        assert!((foh.x[0][0] - continuous_foh.x[0][0]).abs() > 0.1);
        assert_vector(&foh.t, &t, 2.0e-14);
    }
}

#[test]
fn mimo_impulse_discretization_samples_the_continuous_impulse_response() {
    let mut model = nilpotent();
    model.d = vec![vec![0.0; 2]; 2];
    // C*B and C*A*B; exp(A*t) = I+t*A.
    let cb = [[-2.0, -2.0], [5.0, 8.0]];
    let cab = [[3.0, 4.0], [6.0, 8.0]];
    for mode in MODES {
        let discrete = model.to_discrete(0.2, "impulse", None, mode).unwrap();
        for input in 0..2 {
            let mut u = vec![vec![0.0; 2]; 6];
            u[0][input] = 1.0;
            let actual = discrete.dlsim(&u, None, None, mode).unwrap();
            let expected: Vec<Vec<f64>> = (0..6)
                .map(|sample| {
                    let time = f64::from(sample) * 0.2;
                    vec![
                        0.2 * (cb[0][input] + time * cab[0][input]),
                        0.2 * (cb[1][input] + time * cab[1][input]),
                    ]
                })
                .collect();
            assert_matrix(&actual.y, &expected, 2.0e-12);
        }
    }
}

#[test]
fn mimo_stateless_discretization_preserves_gain_and_validates_method_controls() {
    let model = StateSpaceMimo::new(
        vec![],
        vec![],
        vec![vec![], vec![]],
        vec![vec![2.0, -1.0], vec![0.5, 3.0]],
    )
    .unwrap();
    for (method, alpha) in METHODS {
        if method == "impulse" {
            continue;
        }
        for mode in MODES {
            let actual = model.to_discrete(0.2, method, alpha, mode).unwrap();
            assert!(actual.a.is_empty() && actual.b.is_empty());
            assert_eq!(actual.c, vec![Vec::<f64>::new(); 2]);
            assert_matrix(&actual.d, &model.d, 0.0);
            assert_eq!(actual.dt, Some(0.2));
        }
    }
    for mode in MODES {
        assert!(model.to_discrete(0.2, "impulse", None, mode).is_err());
        assert!(model.to_discrete(0.2, "unknown", None, mode).is_err());
        for alpha in [
            None,
            Some(-0.1),
            Some(1.1),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            assert!(model.to_discrete(0.2, "gbt", alpha, mode).is_err());
        }

        let zero = StateSpaceMimo::new(vec![], vec![], vec![vec![], vec![]], vec![vec![0.0; 2]; 2])
            .unwrap();
        let actual = zero.to_discrete(0.2, "impulse", None, mode).unwrap();
        assert!(actual.a.is_empty() && actual.b.is_empty());
        assert_eq!(actual.c, vec![Vec::<f64>::new(); 2]);
        assert_eq!(actual.d, vec![vec![0.0; 2]; 2]);
    }
}

#[test]
fn mimo_discretization_rejects_invalid_periods_mutations_and_singular_gbt() {
    let model = nilpotent();
    for mode in MODES {
        for dt in [0.0, -0.2, f64::NAN, f64::INFINITY] {
            assert!(model.to_discrete(dt, "zoh", None, mode).is_err());
        }
        for alpha in [
            None,
            Some(-0.1),
            Some(1.1),
            Some(f64::NAN),
            Some(f64::INFINITY),
        ] {
            assert!(model.to_discrete(0.2, "gbt", alpha, mode).is_err());
        }
        assert!(model.to_discrete(0.2, "unsupported", None, mode).is_err());

        let mut changed = nilpotent();
        changed.c[0].pop();
        assert!(changed.to_discrete(0.2, "zoh", None, mode).is_err());
        changed = nilpotent();
        changed.b[0][0] = f64::INFINITY;
        assert!(changed.to_discrete(0.2, "zoh", None, mode).is_err());
        changed = nilpotent();
        changed.dt = Some(0.1);
        assert!(changed.to_discrete(0.2, "zoh", None, mode).is_err());

        let singular = StateSpaceMimo::new(
            vec![vec![2.0]],
            vec![vec![1.0]],
            vec![vec![1.0]],
            vec![vec![0.0]],
        )
        .unwrap();
        assert!(singular.to_discrete(1.0, "bilinear", None, mode).is_err());

        // SciPy's impulse gate is allclose(D, 0), with absolute tolerance 1e-8.
        let mut near_proper = nilpotent();
        near_proper.d = vec![vec![5.0e-9; 2]; 2];
        let accepted = near_proper.to_discrete(0.2, "impulse", None, mode).unwrap();
        assert_matrix(&accepted.d, &[vec![-0.4, -0.4], vec![1.0, 1.6]], 2.0e-12);
        near_proper.d[0][0] = 2.0e-8;
        assert!(near_proper.to_discrete(0.2, "impulse", None, mode).is_err());
    }
}

#[test]
fn mimo_discretization_hardened_limits_include_augmented_input_blocks() {
    let inputs = HARDENED_MAX_DIM / 2;
    let model = StateSpaceMimo::new(
        vec![vec![0.0]],
        vec![vec![1.0; inputs]],
        vec![vec![1.0]],
        vec![vec![0.0; inputs]],
    )
    .unwrap();
    assert!(
        model
            .to_discrete(0.2, "foh", None, RuntimeMode::Hardened)
            .is_err()
    );
}

#[test]
fn transfer_function_cont2discrete_supports_every_method_with_analytic_coefficients() {
    // H(s)=1/(s+1); every resulting numerator and denominator is known
    // directly from its first-order recurrence, independently of ss2tf.
    let dt = 0.2_f64;
    let decay = (-dt).exp();
    for (method, alpha) in METHODS {
        let (num, den) = match method {
            "zoh" => (vec![0.0, 1.0 - decay], vec![1.0, -decay]),
            "foh" => (
                vec![(dt - 1.0 + decay) / dt, (1.0 - (1.0 + dt) * decay) / dt],
                vec![1.0, -decay],
            ),
            "impulse" => (vec![dt, 0.0], vec![1.0, -decay]),
            _ => {
                let weight = match method {
                    "gbt" => alpha.unwrap(),
                    "euler" | "forward_diff" => 0.0,
                    "bilinear" | "tustin" => 0.5,
                    "backward_diff" => 1.0,
                    _ => unreachable!(),
                };
                let gain = dt / (1.0 + weight * dt);
                let transition = (1.0 - (1.0 - weight) * dt) / (1.0 + weight * dt);
                (
                    vec![weight * gain, (1.0 - weight) * gain],
                    vec![1.0, -transition],
                )
            }
        };
        let actual = cont2discrete(&[1.0], &[1.0, 1.0], dt, method, alpha)
            .unwrap_or_else(|error| panic!("legacy {method}: {error}"));
        assert_vector(&actual.0, &num, 2.0e-12);
        assert_vector(&actual.1, &den, 2.0e-12);
    }
    assert!(cont2discrete(&[1.0, 1.0], &[1.0, 1.0], dt, "impulse", None).is_err());
    assert!(cont2discrete(&[1.0], &[1.0, 1.0], dt, "gbt", Some(1.1)).is_err());
    assert!(cont2discrete(&[1.0], &[1.0, 1.0], f64::NAN, "zoh", None).is_err());
}

struct OracleCase {
    name: String,
    method: String,
    alpha: Option<f64>,
    dt: f64,
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
    d: Vec<Vec<f64>>,
    expected_a: Vec<Vec<f64>>,
    expected_b: Vec<Vec<f64>>,
    expected_c: Vec<Vec<f64>>,
    expected_d: Vec<Vec<f64>>,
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
        eprintln!("SKIP MIMO cont2discrete SciPy oracle; compared cases = 0");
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
def matrix(label, value):
    value = np.asarray(value, dtype=float)
    assert value.ndim == 2 and np.isfinite(value).all(), label
    print(label, *value.shape, *(format(v, '.17g') for v in value.flat))
count = 0
def add(name, a, b, c, d, dt, method, alpha=None):
    global count
    a, b, c, d = [np.asarray(v, dtype=float) for v in (a, b, c, d)]
    out = signal.cont2discrete((a,b,c,d), dt, method=method, alpha=alpha)
    assert out[-1] == dt
    print('case',name,method,int(alpha is not None),
          format(0. if alpha is None else alpha,'.17g'),format(dt,'.17g'))
    for key,value in zip(('a','b','c','d'),(a,b,c,d)):
        matrix(key,value)
    for key,value in zip(('expected_a','expected_b','expected_c','expected_d'),out[:4]):
        matrix(key,value)
    count += 1
a = [[-1.5,.4,.2],[0.,-.5,.3],[-.1,0.,-2.]]
b = [[1.,-.5],[.2,1.],[.7,.3]]
c = [[1.,0.,-.5],[.2,1.,.4]]
d = [[.2,-.1],[.4,.3]]
methods = [('zoh',None),('foh',None),('gbt',.3),('euler',None),
           ('forward_diff',None),('bilinear',None),('tustin',None),
           ('backward_diff',None),('impulse',None)]
for method,alpha in methods:
    add('general_'+method,a,b,c,np.zeros((2,2)) if method=='impulse' else d,
        .17,method,alpha)
singular = [[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]]
for method,alpha in [('zoh',None),('foh',None),('gbt',.7),('impulse',None)]:
    add('singular_'+method,singular,b,c,np.zeros((2,2)) if method=='impulse' else d,
        .35,method,alpha)
for method,alpha in [('zoh',None),('foh',None),('gbt',.3),('impulse',None)]:
    gain = np.zeros((3,2)) if method=='impulse' else [[1.,2.],[-.5,.3],[.2,-1.]]
    add('static_'+method,np.zeros((0,0)),np.zeros((0,2)),np.zeros((3,0)),
        gain,.2,method,alpha)
for method in ['foh','impulse']:
    add('siso_'+method,[[-2.]],[[1.]],[[3.]],
        [[0.]] if method=='impulse' else [[.25]],.2,method)
for method in ['zoh','foh']:
    add('stiff_'+method,np.diag([-.1,-1.e4]),[[1.,2.],[-.5,1.]],
        [[1.,-2.],[.5,1.]],d,.01,method)
add('nearly_proper_impulse',a,b,c,np.full((2,2),5.e-9),.17,'impulse')
assert count == 22
"#;
    let output = Command::new(&python)
        .args(["-c", script])
        .output()
        .expect("launch cont2discrete SciPy oracle");
    assert!(
        output.status.success(),
        "cont2discrete oracle failed: {}",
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
        let method = header.next().unwrap().to_string();
        let has_alpha = header.next().unwrap() == "1";
        let alpha: f64 = header.next().unwrap().parse().unwrap();
        let dt = header.next().unwrap().parse().unwrap();
        assert!(header.next().is_none());
        cases.push(OracleCase {
            name,
            method,
            alpha: has_alpha.then_some(alpha),
            dt,
            a: parse_matrix(&mut lines, "a"),
            b: parse_matrix(&mut lines, "b"),
            c: parse_matrix(&mut lines, "c"),
            d: parse_matrix(&mut lines, "d"),
            expected_a: parse_matrix(&mut lines, "expected_a"),
            expected_b: parse_matrix(&mut lines, "expected_b"),
            expected_c: parse_matrix(&mut lines, "expected_c"),
            expected_d: parse_matrix(&mut lines, "expected_d"),
        });
    }
    assert_eq!(
        cases.len(),
        22,
        "every declared oracle case must be compared"
    );
    Some(cases)
}

#[test]
fn mimo_cont2discrete_matches_live_scipy_including_foh_and_impulse() {
    let Some(cases) = scipy_cases() else {
        return;
    };
    let mut compared = 0;
    for case in &cases {
        let model = StateSpaceMimo::new(
            case.a.clone(),
            case.b.clone(),
            case.c.clone(),
            case.d.clone(),
        )
        .unwrap();
        for mode in MODES {
            let actual = model
                .to_discrete(case.dt, &case.method, case.alpha, mode)
                .unwrap_or_else(|error| panic!("{} ({mode:?}): {error}", case.name));
            eprintln!("comparing {} ({mode:?})", case.name);
            assert_eq!(actual.dt, Some(case.dt));
            assert_matrix(&actual.a, &case.expected_a, 3.0e-10);
            assert_matrix(&actual.b, &case.expected_b, 3.0e-10);
            assert_matrix(&actual.c, &case.expected_c, 3.0e-10);
            assert_matrix(&actual.d, &case.expected_d, 3.0e-10);
            compared += 1;
        }
    }
    assert_eq!(compared, 44);
    eprintln!("MIMO cont2discrete compared cases = 44/44; all four state-space matrices");
}
