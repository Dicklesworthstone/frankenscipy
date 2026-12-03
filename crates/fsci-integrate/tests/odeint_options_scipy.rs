//! Compare the configured ODEPACK driver against SciPy on stiff, mixed-scale states.

use fsci_integrate::{
    DenseJacobian, LsodaMethod, OdeintOptions, ToleranceValue, odeint_full_output,
    odeint_with_options,
};
use std::process::Command;

#[test]
fn configured_odeint_matches_scipy() {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    if !Command::new(&python)
        .args(["-c", "import scipy.integrate, numpy"])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP odeint options: SciPy unavailable; compared cases = 0");
        return;
    }
    let script = r#"
import json, os, warnings, numpy as np, scipy
from scipy.integrate import odeint, ODEintWarning
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
warnings.simplefilter('error', ODEintWarning)
rates = np.array([-1., -2000., -.5])
rows, info = odeint(lambda y, t: rates*y, [1., 1e-14, 1e8],
    [0., .0001, .002, .1, 1.], rtol=[0., 1e-8, 1e-10], atol=[1e-10, 1e-26, 0.],
    ml=0, mu=0, Dfun=lambda y, t: rates.reshape(1, 3), full_output=True)
assert info['mused'][-1] == 2 and info['nje'][-1] > 0
print(json.dumps(rows.tolist()))
"#;
    let output = Command::new(&python).args(["-c", script]).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let expected: Vec<[f64; 3]> = serde_json::from_slice(&output.stdout).unwrap();
    let times = [0.0, 0.0001, 0.002, 0.1, 1.0];
    let options = OdeintOptions {
        rtol: ToleranceValue::Vector(vec![0.0, 1e-8, 1e-10]),
        atol: ToleranceValue::Vector(vec![1e-10, 1e-26, 0.0]),
        jac: Some(DenseJacobian::new(|_, _| vec![vec![-1.0, -2000.0, -0.5]])),
        bandwidth: Some((0, 0)),
        ..OdeintOptions::default()
    };
    let result = odeint_with_options(
        &mut |y, _| vec![-y[0], -2000.0 * y[1], -0.5 * y[2]],
        &[1.0, 1e-14, 1e8],
        &times,
        &options,
    )
    .unwrap();
    assert_eq!(expected.len(), times.len());
    assert_eq!(result.len(), times.len());
    for (row, scipy) in result.iter().zip(expected) {
        assert_eq!(row.len(), 3);
        for (i, floor) in [2e-9, 4e-24, 0.1].into_iter().enumerate() {
            let error = (row[i] - scipy[i]).abs();
            assert!(
                error <= floor + 1e-8 * scipy[i].abs(),
                "{i}: {row:?}, {scipy:?}"
            );
        }
    }
}

#[test]
fn odeint_full_output_and_order_limits_match_scipy() {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    if !Command::new(&python)
        .args(["-c", "import scipy.integrate, numpy"])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP odeint diagnostics: SciPy unavailable; compared cases = 0");
        return;
    }
    let script = r#"
import json, os, warnings, numpy as np, scipy
from scipy.integrate import odeint, ODEintWarning
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
warnings.simplefilter('error', ODEintWarning)
cases = []
for model, direction, mxordn, mxords in [
    ('constant', 1, 12, 5), ('constant', -1, 12, 5),
    ('decay', 1, 12, 5), ('decay', 1, 1, 5), ('decay', 1, 2, 5),
    ('stiff', 1, 12, 5), ('stiff', 1, 12, 1), ('stiff', 1, 12, 2),
]:
    times = np.array([0., .1, .4, 1.])
    if direction < 0:
        times = 1 - times
    if model == 'constant':
        fun = lambda y, t: np.ones_like(y)
        y0 = [2.]
        jac = None
    elif model == 'decay':
        fun = lambda y, t: -y
        y0 = [1.]
        jac = None
    else:
        fun = lambda y, t: -1000*y
        y0 = [1.]
        jac = lambda y, t: np.array([[-1000.]])
    y, info = odeint(fun, y0, times, Dfun=jac, rtol=1e-6, atol=1e-9,
        h0=direction*1e-4, mxstep=100000, mxordn=mxordn, mxords=mxords,
        full_output=True)
    assert info['message'] == 'Integration successful.', info['message']
    cases.append(dict(model=model, times=times.tolist(), y0=y0,
        mxordn=mxordn, mxords=mxords, direction=direction, y=y.tolist(),
        info={key:info[key].tolist() for key in
            ['hu', 'tcur', 'tsw', 'nst', 'nfe', 'nje', 'nqu', 'mused']}))
print(json.dumps(cases, allow_nan=False))
"#;
    let output = Command::new(&python).args(["-c", script]).output().unwrap();
    assert!(
        output.status.success(),
        "SciPy diagnostic capture failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cases: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(cases.len(), 8);
    let mut compared_values = 0;
    for case in cases {
        let model = case["model"].as_str().unwrap();
        let times: Vec<f64> = serde_json::from_value(case["times"].clone()).unwrap();
        let y0: Vec<f64> = serde_json::from_value(case["y0"].clone()).unwrap();
        let expected: Vec<Vec<f64>> = serde_json::from_value(case["y"].clone()).unwrap();
        let mxordn = case["mxordn"].as_u64().unwrap() as usize;
        let mxords = case["mxords"].as_u64().unwrap() as usize;
        let options = OdeintOptions {
            rtol: ToleranceValue::Scalar(1e-6),
            atol: ToleranceValue::Scalar(1e-9),
            h0: case["direction"].as_f64().unwrap() * 1e-4,
            mxstep: 100_000,
            mxordn,
            mxords,
            jac: (model == "stiff").then(|| DenseJacobian::new(|_, _| vec![vec![-1000.0]])),
            ..Default::default()
        };
        let result = odeint_full_output(
            &mut |y, _t| match model {
                "constant" => vec![1.0],
                "decay" => vec![-y[0]],
                "stiff" => vec![-1000.0 * y[0]],
                _ => unreachable!(),
            },
            &y0,
            &times,
            &options,
        )
        .unwrap();
        assert_eq!(result.y.len(), expected.len());
        assert_eq!(expected.len(), times.len());
        for (row, reference) in result.y.iter().zip(&expected) {
            assert_eq!(row.len(), reference.len());
            for (&actual, &oracle) in row.iter().zip(reference) {
                // Both solves control local error at rtol=1e-6, atol=1e-9.
                // Compare trajectories within five error-control weights.
                assert!(
                    actual.is_finite()
                        && oracle.is_finite()
                        && (actual - oracle).abs() <= 5e-9 + 5e-6 * oracle.abs(),
                    "{model}, orders={mxordn}/{mxords}: fsci={actual}, scipy={oracle}"
                );
                compared_values += 1;
            }
        }
        let info = &result.diagnostics;
        assert_eq!(info.nqu.len(), times.len() - 1);
        for (&method, &order) in info.mused.iter().zip(&info.nqu) {
            let cap = match method {
                Some(LsodaMethod::Adams) => mxordn,
                Some(LsodaMethod::Bdf) => mxords,
                None => panic!("every fixture output follows an actual step"),
            };
            assert!((1..=cap).contains(&order));
        }
        if model == "stiff" {
            assert!(info.mused.contains(&Some(LsodaMethod::Bdf)));
            assert!(
                case["info"]["mused"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_u64() == Some(2))
            );
        }
        if model == "constant" {
            // With an exact constant RHS, method selection and the step history
            // are deterministic. These pins catch invented counters or reporting
            // interpolation times instead of the actual internal time.
            for (name, values) in [("hu", &info.hu), ("tcur", &info.tcur), ("tsw", &info.tsw)] {
                let reference: Vec<f64> =
                    serde_json::from_value(case["info"][name].clone()).unwrap();
                assert_eq!(values.len(), reference.len());
                for (&actual, &oracle) in values.iter().zip(&reference) {
                    assert!(
                        actual.is_finite()
                            && (actual - oracle).abs() <= 2e-12 * oracle.abs().max(1.0),
                        "{model} {name}: {actual} != {oracle}"
                    );
                    compared_values += 1;
                }
            }
            for (name, values) in [
                ("nst", &info.nst),
                ("nfe", &info.nfe),
                ("nje", &info.nje),
                ("nqu", &info.nqu),
            ] {
                let reference: Vec<usize> =
                    serde_json::from_value(case["info"][name].clone()).unwrap();
                assert_eq!(*values, reference, "{model} {name}");
                compared_values += values.len();
            }
            let methods: Vec<usize> = info
                .mused
                .iter()
                .map(|method| match method {
                    Some(LsodaMethod::Adams) => 1,
                    Some(LsodaMethod::Bdf) => 2,
                    None => 0,
                })
                .collect();
            let reference: Vec<usize> =
                serde_json::from_value(case["info"]["mused"].clone()).unwrap();
            assert_eq!(methods, reference);
            compared_values += methods.len();
        }
        eprintln!(
            "odeint {model} orders={mxordn}/{mxords}: nst={:?}, nfe={:?}, nqu={:?}, method={:?}",
            info.nst, info.nfe, info.nqu, info.mused
        );
    }
    assert_eq!(
        compared_values, 80,
        "every declared scalar comparison must run"
    );
    eprintln!("odeint full output: 8 SciPy cases, {compared_values} scalar comparisons");
}
