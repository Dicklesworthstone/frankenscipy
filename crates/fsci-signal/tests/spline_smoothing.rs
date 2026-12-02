#![forbid(unsafe_code)]

//! Cubic spline smoothing, including the finite-record boundary initialization.
//! Required-oracle runs pin SciPy 1.17.1 and NumPy 2.4.3.

use std::{fmt::Write, process::Command};

use fsci_signal::{cspline1d, cspline1d_eval};

#[test]
fn cubic_smoothing_coefficients_and_reconstruction_match_live_scipy() {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("SCIPY_PYTHON")
        .or_else(|_| std::env::var("FSCI_PYTHON"))
        .unwrap_or_else(|_| "python3".into());
    let mut script = String::from(
        "import sys\ntry:\n import scipy, numpy as np\n from scipy.signal import cspline1d, cspline1d_eval\nexcept ImportError:\n sys.exit(77)\n",
    );
    if required {
        script.push_str("assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')\n");
    }

    let mut cases = Vec::new();
    for n in [3, 5, 19, 128] {
        for kind in 0..3 {
            let samples: Vec<_> = (0..n)
                .map(|i| match kind {
                    0 => 0.2 * i as f64 + 0.3 * (0.7 * i as f64).cos(),
                    1 => f64::from((i * 31 + 3) % 17) - 8.0,
                    _ => {
                        if i == n / 2 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                })
                .collect();
            for lamb in [0.0, 0.05, 0.1, 1.0, 8.0, 100.0] {
                cases.push((
                    format!("n={n}, kind={kind}, lamb={lamb}"),
                    samples.clone(),
                    lamb,
                ));
            }
        }
    }
    // SciPy's small-lambda branch has a negative pole; losing its alternating
    // powers in the boundary sum changes even a short record substantially.
    for lamb in [0.01, 0.025, 0.04, 1e6] {
        cases.push((
            format!("pole edge lamb={lamb}"),
            vec![1.0, 3.0, 2.0, 5.0, 4.0],
            lamb,
        ));
    }

    let mut actual = Vec::new();
    for (name, samples, lamb) in &cases {
        let coefficients =
            cspline1d(samples, *lamb).unwrap_or_else(|error| panic!("{name}: {error}"));
        let points: Vec<_> = (0..2 * samples.len() - 1).map(|i| 0.5 * i as f64).collect();
        let reconstructed = cspline1d_eval(&coefficients, &points, 1.0, 0.0).unwrap();
        writeln!(
            script,
            "c = cspline1d(np.array({samples:?}), {lamb:?})\nprint(*c)\nprint(*cspline1d_eval(c, np.array({points:?})))"
        )
        .unwrap();
        actual.push((name, coefficients));
        actual.push((name, reconstructed));
    }

    let result = Command::new(&python)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .args(["-c", &script])
        .output();
    if matches!(&result, Err(error) if error.kind() == std::io::ErrorKind::NotFound)
        || matches!(&result, Ok(output) if output.status.code() == Some(77))
    {
        assert!(!required, "required SciPy oracle unavailable via {python}");
        eprintln!("SKIP: SciPy unavailable via {python}");
        return;
    }
    let output = result.unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows: Vec<_> = stdout.lines().collect();
    assert_eq!(cases.len(), 76);
    assert_eq!(rows.len(), 2 * cases.len());
    assert_eq!(actual.len(), rows.len());

    let mut compared = 0;
    let mut worst_scaled_error = 0.0_f64;
    for ((name, values), row) in actual.iter().zip(rows) {
        let reference: Vec<f64> = row.split_whitespace().map(|v| v.parse().unwrap()).collect();
        assert_eq!(values.len(), reference.len(), "{name}");
        for (index, (value, expected)) in values.iter().zip(reference).enumerate() {
            let scaled_error = (value - expected).abs() / (1.0 + expected.abs());
            assert!(
                value.is_finite() && expected.is_finite() && scaled_error < 2e-11,
                "{name}, sample {index}: Rust={value}, SciPy={expected}, scaled error={scaled_error}"
            );
            worst_scaled_error = worst_scaled_error.max(scaled_error);
            compared += 1;
        }
    }
    assert!(compared > 0);
    eprintln!(
        "cspline1d: {} cases, {compared} scalar comparisons (coefficients + reconstruction), worst |Rust-SciPy|/(1+|SciPy|)={worst_scaled_error:e}",
        cases.len()
    );
}
