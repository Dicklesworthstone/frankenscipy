#![forbid(unsafe_code)]
//! Regression coverage for root finding at extreme f64 scales.
//!
//! A sign-changing bracket with finite endpoints must not be rejected because
//! averaging its endpoints or squaring its residuals overflows or underflows.
//! Multivariate relative-parameter convergence must likewise survive changes
//! of residual and coordinate units without accepting a non-root.

use fsci_opt::{RootOptions, bisect, ridder};

fn opts() -> RootOptions {
    RootOptions {
        xtol: 1.0e-12,
        rtol: 1.0e-12,
        maxiter: 200,
        ..RootOptions::default()
    }
}

#[test]
fn bisection_does_not_overflow_the_midpoint_of_finite_endpoints() {
    for (a, b, expected) in [(1.4e308, 1.7e308, 1.5e308), (-1.7e308, -1.4e308, -1.5e308)] {
        let f = |x: f64| x - expected;
        let result = bisect(f, (a, b), opts()).expect("finite bracket is valid");
        assert!(result.converged, "{result:?}");
        assert!(result.root.is_finite());
        assert!(
            (result.root / expected - 1.0).abs() < 2.0e-12,
            "bad root: {result:?}"
        );

        // Even an exhausted iteration budget must return a finite candidate,
        // not an exception caused by a nonfinite evaluation point.
        let limited = bisect(
            f,
            (a, b),
            RootOptions {
                maxiter: 1,
                ..opts()
            },
        )
        .expect("first bisection step must remain finite");
        assert!(limited.root.is_finite(), "{limited:?}");
        assert!(!limited.converged);
    }
}

#[test]
fn ridder_finds_roots_with_finite_huge_bracket_endpoints() {
    for (a, b, expected) in [(1.4e308, 1.7e308, 1.5e308), (-1.7e308, -1.4e308, -1.5e308)] {
        let result = ridder(|x| x - expected, (a, b), opts())
            .expect("Ridder's interpolation stays inside the finite bracket");
        assert!(result.converged, "{result:?}");
        assert!(result.root.is_finite());
        assert!((result.root / expected - 1.0).abs() < 2.0e-12, "{result:?}");
    }
}

#[test]
fn ridder_rescales_discriminants_without_false_precision_loss() {
    // Before the fix 1e-200 squared to zero, giving an invalid discriminant
    // and false PrecisionLoss after one midpoint evaluation. At 1e200 the
    // discriminant overflowed to infinity and collapsed interpolation to a
    // slow bisection trace.
    for scale in [1.0e-200, 1.0, 1.0e200] {
        let result = ridder(|x| scale * (x - 0.3), (0.0, 1.0), opts())
            .expect("finite sign-changing residuals are a valid Ridder problem");
        assert!(result.converged, "scale={scale}: {result:?}");
        assert!((result.root - 0.3).abs() < 1.0e-9, "{result:?}");
        if scale >= 1.0 {
            assert!(
                result.function_calls <= 8,
                "interpolation should not degrade to bisection: {result:?}"
            );
        }
    }
}

#[test]
fn secant_routes_match_live_scipy_across_extreme_units() {
    use std::process::Command;

    use fsci_opt::{newton, root_scalar, secant};
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct OracleRow {
        unit: f64,
        scale: f64,
        root: f64,
        iterations: usize,
        function_calls: usize,
    }

    #[derive(Deserialize)]
    struct Oracle {
        scipy: String,
        numpy: String,
        rows: Vec<OracleRow>,
    }

    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| String::from("python3"));
    let available = Command::new(&python)
        .args(["-c", "import scipy; import numpy"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP secant extreme units: missing SciPy; compared cases = 0");
        return;
    }

    let script = r#"
import json, os
import numpy as np
import scipy
from scipy.optimize import root_scalar
if os.environ.get("FSCI_REQUIRE_SCIPY_ORACLE") == "1":
    assert (scipy.__version__, np.__version__) == ("1.17.1", "2.4.3")
rows = []
for unit in [1e-100, 1., 1e200]:
    for scale in [1e-308, 1., 1e308]:
        result = root_scalar(lambda x: scale*(x/unit-1.), x0=0., x1=2.*unit,
                             method="secant", xtol=np.nextafter(0., 1.),
                             rtol=1e-12, maxiter=20)
        assert result.converged, (unit, scale, result)
        assert abs(result.root/unit-1.) < 2e-14, (unit, scale, result)
        rows.append(dict(unit=unit, scale=scale, root=result.root,
                         iterations=result.iterations, function_calls=result.function_calls))
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=rows),
                 allow_nan=False))
"#;
    let output = Command::new(&python)
        .args(["-c", script])
        .output()
        .expect("launch secant SciPy oracle");
    assert!(
        output.status.success(),
        "secant SciPy oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: Oracle = serde_json::from_slice(&output.stdout).unwrap();
    if required {
        assert_eq!((&*oracle.scipy, &*oracle.numpy), ("1.17.1", "2.4.3"));
    }
    assert_eq!(
        oracle.rows.len(),
        9,
        "every generated case must be retained"
    );
    let options = RootOptions {
        xtol: f64::from_bits(1),
        rtol: 1e-12,
        maxiter: 20,
        ..RootOptions::default()
    };
    let mut compared = 0;
    for reference in &oracle.rows {
        let f = |x: f64| reference.scale * (x / reference.unit - 1.0);
        let direct = secant(f, 0.0, Some(2.0 * reference.unit), options).unwrap();
        let routed = root_scalar(f, None, Some(0.0), Some(2.0 * reference.unit), options).unwrap();
        let unified = newton(
            f,
            0.0,
            None,
            None,
            Some(2.0 * reference.unit),
            options.xtol,
            options.rtol,
            options.maxiter,
        )
        .unwrap();
        for result in [direct, routed, unified] {
            assert!(result.converged && result.root.is_finite(), "{result:?}");
            assert!(
                (result.root / reference.root - 1.0).abs() < 2e-14,
                "unit={}, scale={}: {result:?}",
                reference.unit,
                reference.scale
            );
            assert_eq!(
                (result.iterations, result.function_calls),
                (reference.iterations, reference.function_calls)
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 27);
    eprintln!(
        "secant extreme units: compared {compared} results against SciPy {} / NumPy {}",
        oracle.scipy, oracle.numpy
    );
}

#[test]
fn hybrid_roots_match_live_scipy_across_residual_and_coordinate_units() {
    use std::process::Command;

    use fsci_opt::{MultivariateRootOptions, fsolve, root};
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct OracleRow {
        kind: String,
        unit: f64,
        scale: f64,
        x0: Vec<f64>,
        x: Vec<f64>,
        success: bool,
        nfev: usize,
    }

    #[derive(Deserialize)]
    struct Oracle {
        scipy: String,
        numpy: String,
        rows: Vec<OracleRow>,
    }

    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| String::from("python3"));
    let available = Command::new(&python)
        .args(["-c", "import scipy; import numpy"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !available {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP hybrid root units: missing SciPy; compared cases = 0");
        return;
    }

    let script = r#"
import json, os
import numpy as np
import scipy
from scipy.optimize import root
if os.environ.get("FSCI_REQUIRE_SCIPY_ORACLE") == "1":
    assert (scipy.__version__, np.__version__) == ("1.17.1", "2.4.3")
rows = []
def capture(kind, scale, unit, x0):
    def fun(x):
        z = x / unit
        if kind == "linear": return scale * (z - 10.)
        if kind == "sqrt": return scale * (z*z - 2.)
        if kind == "circle":
            return scale * np.array([z[0]*z[0] + z[1]*z[1] - 5., z[0]-z[1]-1.])
        if kind == "no_root": return scale * (1. + z*z)
        return np.array([scale])
    result = root(fun, x0, method="hybr", options={"xtol":1e-10, "maxfev":300})
    expected = kind not in ("no_root", "constant")
    assert result.success == expected, (kind, scale, unit, result)
    rows.append(dict(kind=kind, scale=scale, unit=unit, x0=x0,
                     x=result.x.tolist(), success=bool(result.success), nfev=result.nfev))
for scale in [1e-200, 1e-12, 1.]:
    capture("linear", scale, 1., [0.])
for unit in [1e-100, 1., 1e100]:
    for scale in [1e-200, 1e-12, 1., 1e200]:
        capture("sqrt", scale, unit, [unit])
for scale in [1e-200, 1e-12, 1., 1e200]:
    capture("circle", scale, 1., [1.5, .5])
    capture("no_root", scale, 1., [1.])
# SciPy 1.17.1 itself reports success on the constant 1e-200 model.
# The independent Rust unit regression requires failure even in that case.
for scale in [1e-12, 1., 1e200]:
    capture("constant", scale, 1., [1.])
assert len(rows) == 26
print(json.dumps(dict(scipy=scipy.__version__, numpy=np.__version__, rows=rows),
                 allow_nan=False))
"#;
    let output = Command::new(&python)
        .args(["-c", script])
        .output()
        .expect("launch hybrid root SciPy oracle");
    assert!(
        output.status.success(),
        "hybrid root SciPy oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let oracle: Oracle = serde_json::from_slice(&output.stdout).unwrap();
    if required {
        assert_eq!((&*oracle.scipy, &*oracle.numpy), ("1.17.1", "2.4.3"));
    }
    assert_eq!(
        oracle.rows.len(),
        26,
        "every generated case must be retained"
    );

    let mut compared = 0usize;
    for reference in oracle.rows {
        let fun = |x: &[f64]| {
            let z: Vec<f64> = x.iter().map(|value| value / reference.unit).collect();
            match reference.kind.as_str() {
                "linear" => vec![reference.scale * (z[0] - 10.0)],
                "sqrt" => vec![reference.scale * (z[0] * z[0] - 2.0)],
                "circle" => vec![
                    reference.scale * (z[0] * z[0] + z[1] * z[1] - 5.0),
                    reference.scale * (z[0] - z[1] - 1.0),
                ],
                "no_root" => vec![reference.scale * (1.0 + z[0] * z[0])],
                "constant" => vec![reference.scale],
                other => panic!("unexpected oracle case: {other}"),
            }
        };
        let direct = fsolve(fun, &reference.x0).expect("valid hybrid root problem");
        let routed = root(fun, &reference.x0, MultivariateRootOptions::default())
            .expect("valid routed hybrid root problem");
        for result in [direct, routed] {
            assert_eq!(
                result.converged, reference.success,
                "{} unit={} scale={}: {result:?}",
                reference.kind, reference.unit, reference.scale
            );
            assert!(
                result
                    .x
                    .iter()
                    .chain(&result.fun)
                    .all(|value| value.is_finite())
            );
            assert_eq!(result.x.len(), reference.x.len());
            if reference.success {
                for (&actual, &expected) in result.x.iter().zip(&reference.x) {
                    let difference = (actual / reference.unit - expected / reference.unit).abs();
                    assert!(
                        difference <= 2e-8 * (expected / reference.unit).abs().max(1.0),
                        "{} unit={} scale={}, difference={difference}: {result:?}",
                        reference.kind,
                        reference.unit,
                        reference.scale
                    );
                }
                assert!(
                    result.function_calls > 1,
                    "the supplied initial point is not a root"
                );
            } else {
                assert!(result.fun[0] / reference.scale >= 1.0);
            }
            eprintln!(
                "hybrid {} unit={} scale={}: converged={}, nfev={} (SciPy {})",
                reference.kind,
                reference.unit,
                reference.scale,
                result.converged,
                result.function_calls,
                reference.nfev
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 52);
    eprintln!(
        "hybrid root units: compared {compared} results against SciPy {} / NumPy {}",
        oracle.scipy, oracle.numpy
    );
}
