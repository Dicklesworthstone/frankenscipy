#![forbid(unsafe_code)]

//! Log-domain integrals against SciPy's live `tanhsinh(log=True)`.

use fsci_integrate::tanhsinh_log;
use std::process::Command;

#[test]
fn log_normalizers_and_improper_integrals_match_live_scipy() {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    if !Command::new(&python)
        .args(["-c", "from scipy.integrate import tanhsinh; import numpy"])
        .output()
        .is_ok_and(|output| output.status.success())
    {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP log quadrature: SciPy unavailable; compared cases = 0");
        return;
    }
    let script = r#"
import os, numpy as np, scipy
from scipy.integrate import tanhsinh
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
print(scipy.__version__, np.__version__)
for offset in (-10000., -1000., 0., 1000., 10000.):
    cases = [
        (lambda x: offset+x, 0., 1.),
        (lambda x: offset+x, 1., 0.),
        (lambda x: offset-x, 0., np.inf),
        (lambda x: offset+x, -np.inf, 0.),
        (lambda x: offset-x*x, -np.inf, np.inf),
        (lambda x: offset-.5*np.log(x), 0., 1.),
        (lambda x: offset + 2*np.log(x)-x, 0., np.inf),
    ]
    for f, a, b in cases:
        with np.errstate(all='ignore'):
            result = tanhsinh(f, a, b, log=True, atol=-np.inf,
                              rtol=np.log(1e-10), maxlevel=12)
        assert result.success, result
        print(float(np.real(result.integral)), float(np.real(result.error)))
"#;
    let output = Command::new(&python).args(["-c", script]).output().unwrap();
    assert!(
        output.status.success(),
        "SciPy log quadrature failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let output = String::from_utf8(output.stdout).unwrap();
    let mut lines = output.lines();
    let versions = lines.next().expect("oracle versions");
    let rows: Vec<(f64, f64)> = lines
        .map(|line| {
            let values: Vec<f64> = line
                .split_whitespace()
                .map(|value| value.parse().expect("numeric oracle output"))
                .collect();
            assert_eq!(values.len(), 2);
            (values[0], values[1])
        })
        .collect();
    assert_eq!(rows.len(), 35, "oracle must evaluate every requested case");

    let mut index = 0;
    let mut maximum_log_difference = 0.0_f64;
    for offset in [-10000.0, -1000.0, 0.0, 1000.0, 10000.0] {
        for case in 0..7 {
            let (a, b) = match case {
                1 => (1.0, 0.0),
                2 | 6 => (0.0, f64::INFINITY),
                3 => (f64::NEG_INFINITY, 0.0),
                4 => (f64::NEG_INFINITY, f64::INFINITY),
                _ => (0.0, 1.0),
            };
            let calls = std::cell::Cell::new(0usize);
            let result = tanhsinh_log(
                |x| {
                    calls.set(calls.get() + 1);
                    match case {
                        0 | 1 | 3 => offset + x,
                        2 => offset - x,
                        4 => offset - x * x,
                        5 => offset - 0.5 * x.ln(),
                        6 => offset + 2.0 * x.ln() - x,
                        _ => unreachable!(),
                    }
                },
                a,
                b,
                f64::NEG_INFINITY,
                1e-10_f64.ln(),
                12,
            );
            let (reference, reference_error) = rows[index];
            let difference = (result.log_integral - reference).abs();
            maximum_log_difference = maximum_log_difference.max(difference);
            assert!(result.converged, "offset {offset}, case {case}: {result:?}");
            assert_eq!(result.sign, if case == 1 { -1 } else { 1 });
            assert_eq!(result.neval, calls.get());
            assert!(
                difference <= 1e-10,
                "offset {offset}, case {case}: {result:?}, SciPy log integral {reference}, log error {reference_error}"
            );
            assert!(result.log_error <= result.log_integral + 1e-10_f64.ln());
            index += 1;
        }
    }
    eprintln!(
        "SciPy/NumPy {versions}; compared log integrals = {index}; maximum log difference = {maximum_log_difference:e}"
    );
}
