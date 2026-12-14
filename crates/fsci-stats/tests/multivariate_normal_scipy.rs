//! Gaussian CDF and rectangle probabilities against an independent live oracle.
//!
//! `FSCI_REQUIRE_SCIPY_ORACLE=1 cargo test -p fsci-stats --test multivariate_normal_scipy`
//! requires SciPy 1.17.1 and NumPy 2.4.3. `FSCI_PYTHON` selects the interpreter.
//! Mathematical identities and representation-specific marginal regressions also
//! run without Python in the library's `multivariate_normal_` unit tests.

use std::io::Write;
use std::process::{Command, Stdio};

use fsci_stats::{Covariance, MultivariateNormal, MultivariateNormalCdfOptions};
use serde_json::{Value, json};

struct ProbabilityCase {
    name: String,
    mean: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    singular: bool,
    tolerance: f64,
}

fn cases() -> Vec<ProbabilityCase> {
    let mut cases = Vec::new();
    let mut add = |name: &str,
                   mean: Vec<f64>,
                   covariance: Vec<Vec<f64>>,
                   lower: Vec<f64>,
                   upper: Vec<f64>,
                   singular: bool,
                   tolerance: f64| {
        cases.push(ProbabilityCase {
            name: name.to_string(),
            mean,
            covariance,
            lower,
            upper,
            singular,
            tolerance,
        });
    };
    add(
        "univariate_cdf",
        vec![1.0],
        vec![vec![4.0]],
        vec![f64::NEG_INFINITY],
        vec![-0.5],
        false,
        1e-12,
    );
    add(
        "univariate_rectangle",
        vec![1.0],
        vec![vec![4.0]],
        vec![-0.7],
        vec![3.0],
        false,
        1e-12,
    );
    let diagonal = vec![
        vec![4.0, 0.0, 0.0],
        vec![0.0, 0.25, 0.0],
        vec![0.0, 0.0, 9.0],
    ];
    add(
        "independent_cdf",
        vec![1.0, -2.0, 0.5],
        diagonal.clone(),
        vec![f64::NEG_INFINITY; 3],
        vec![2.0, -2.5, 3.5],
        false,
        1e-12,
    );
    add(
        "independent_rectangle",
        vec![1.0, -2.0, 0.5],
        diagonal,
        vec![0.0, -2.5, -5.5],
        vec![3.0, -1.75, 5.0],
        false,
        1e-12,
    );
    for (index, rho) in [-0.9, -0.2, 0.5, 0.95].into_iter().enumerate() {
        let covariance = vec![vec![4.0, 6.0 * rho], vec![6.0 * rho, 9.0]];
        add(
            &format!("correlated_{index}_cdf"),
            vec![1.0, -2.0],
            covariance.clone(),
            vec![f64::NEG_INFINITY; 2],
            vec![1.7, -1.2],
            false,
            2e-8,
        );
        add(
            &format!("correlated_{index}_rectangle"),
            vec![1.0, -2.0],
            covariance,
            vec![-0.4, -3.1],
            vec![1.8, 0.2],
            false,
            2e-8,
        );
    }
    let trivariate = vec![
        vec![1.0, 0.4, -0.2],
        vec![0.4, 1.0, 0.3],
        vec![-0.2, 0.3, 1.0],
    ];
    add(
        "trivariate_cdf",
        vec![1.0, -2.0, 0.5],
        trivariate.clone(),
        vec![f64::NEG_INFINITY; 3],
        vec![0.6, -1.4, 0.7],
        false,
        2e-6,
    );
    add(
        "trivariate_rectangle",
        vec![1.0, -2.0, 0.5],
        trivariate,
        vec![-0.5, -3.0, -0.7],
        vec![1.8, -0.4, 1.2],
        false,
        2e-6,
    );
    let rank_one = vec![
        vec![1.0, 2.0, -1.0],
        vec![2.0, 4.0, -2.0],
        vec![-1.0, -2.0, 1.0],
    ];
    for (index, upper) in [vec![1.5, 1.0, 3.0], vec![1.5, 1.0, 2.0]]
        .into_iter()
        .enumerate()
    {
        add(
            &format!("rank_one_{index}_cdf"),
            vec![0.5, -1.0, 2.0],
            rank_one.clone(),
            vec![f64::NEG_INFINITY; 3],
            upper,
            true,
            2e-8,
        );
    }
    add(
        "rank_one_rectangle",
        vec![0.5, -1.0, 2.0],
        rank_one,
        vec![-0.3, -2.2, 1.2],
        vec![1.4, 0.7, 2.9],
        true,
        2e-8,
    );
    // X = [Z0, Z1, Z0+Z1]. The third coordinate supplies an additional
    // constraint rather than an independent integration dimension.
    let rank_two = vec![
        vec![1.0, 0.0, 1.0],
        vec![0.0, 1.0, 1.0],
        vec![1.0, 1.0, 2.0],
    ];
    add(
        "rank_two_cdf",
        vec![0.0; 3],
        rank_two.clone(),
        vec![f64::NEG_INFINITY; 3],
        vec![0.7, 0.9, 0.5],
        true,
        2e-6,
    );
    add(
        "rank_two_rectangle",
        vec![0.0; 3],
        rank_two,
        vec![-1.0, -0.7, -0.8],
        vec![0.9, 1.1, 1.2],
        true,
        2e-6,
    );
    let deterministic_coordinate = vec![vec![1.0, 0.0], vec![0.0, 0.0]];
    add(
        "deterministic_coordinate_cdf",
        vec![0.3, -1.0],
        deterministic_coordinate.clone(),
        vec![f64::NEG_INFINITY; 2],
        vec![0.5, -0.5],
        true,
        1e-12,
    );
    add(
        "deterministic_coordinate_rectangle",
        vec![0.3, -1.0],
        deterministic_coordinate,
        vec![-0.5, -2.0],
        vec![0.8, 0.0],
        true,
        1e-12,
    );
    assert_eq!(cases.len(), 21);
    cases
}

const ORACLE: &str = r#"
import json, os, sys
import numpy as np
import scipy
from scipy import stats
if os.environ.get("FSCI_REQUIRE_SCIPY_ORACLE") == "1":
    assert (scipy.__version__, np.__version__) == ("1.17.1", "2.4.3"), (
        "required oracle is SciPy 1.17.1 / NumPy 2.4.3, got "
        + scipy.__version__ + " / " + np.__version__
    )
print("versions", scipy.__version__, np.__version__)
for index, case in enumerate(json.load(sys.stdin)):
    value = stats.multivariate_normal.cdf(
        [float(x) for x in case["upper"]],
        mean=case["mean"], cov=case["covariance"],
        allow_singular=case["singular"],
        lower_limit=[float(x) for x in case["lower"]],
        maxpts=3000000, abseps=1e-10, releps=1e-10,
        rng=np.random.default_rng(20261214 + index),
    )
    assert np.isfinite(value) and 0 <= value <= 1, (case["name"], value)
    print(json.dumps({"name": case["name"], "value": float(value)}))
"#;

#[test]
fn multivariate_normal_probabilities_match_live_scipy() {
    let cases = cases();
    let payload: Vec<Value> = cases
        .iter()
        .map(|case| {
            // Decimal strings preserve infinities and every binary64 input
            // through JSON without replacing nonfinite bounds with null.
            json!({
                "name": &case.name,
                "mean": &case.mean,
                "covariance": &case.covariance,
                "lower": case.lower.iter().map(|x| format!("{x:.17e}")).collect::<Vec<_>>(),
                "upper": case.upper.iter().map(|x| format!("{x:.17e}")).collect::<Vec<_>>(),
                "singular": case.singular,
            })
        })
        .collect();
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let mut child = match Command::new(&python)
        .args(["-c", ORACLE])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            assert!(!required, "required SciPy oracle could not start: {error}");
            eprintln!("SKIP normal probabilities oracle: cannot start {python}: {error}");
            return;
        }
    };
    let input = serde_json::to_vec(&payload).unwrap();
    let write_result = child.stdin.take().unwrap().write_all(&input);
    let output = child.wait_with_output().expect("wait for SciPy oracle");
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let missing = stderr.contains("ModuleNotFoundError")
            && (stderr.contains("numpy") || stderr.contains("scipy"));
        assert!(!required && missing, "SciPy oracle failed: {stderr}");
        eprintln!("SKIP normal probabilities oracle: {stderr}");
        return;
    }
    write_result.expect("write probability inputs to SciPy oracle");
    let stdout = String::from_utf8(output.stdout).expect("SciPy output is UTF-8");
    let mut lines = stdout.lines();
    let versions = lines.next().expect("oracle reports its versions");
    assert!(versions.starts_with("versions "));
    eprintln!("normal probabilities oracle: {versions}");
    let expected: Vec<Value> = lines
        .map(|line| serde_json::from_str(line).expect("valid probability result JSON"))
        .collect();
    assert_eq!(
        expected.len(),
        cases.len(),
        "every case must have a comparison"
    );
    for (case, oracle) in cases.iter().zip(expected) {
        assert_eq!(oracle["name"].as_str(), Some(case.name.as_str()));
        let expected = oracle["value"].as_f64().expect("finite oracle probability");
        let distribution = if case.singular {
            MultivariateNormal::from_covariance(
                &case.mean,
                &Covariance::from_psd(&case.covariance).unwrap(),
            )
        } else {
            MultivariateNormal::new(&case.mean, &case.covariance)
        }
        .unwrap();
        let options = MultivariateNormalCdfOptions {
            max_points: 262_144,
            abs_tol: 1e-9,
            rel_tol: 1e-9,
            seed: 20261214,
        };
        let actual = distribution
            .cdf_between_with_options(&case.lower, &case.upper, options)
            .unwrap();
        assert!(
            actual.value.is_finite() && (actual.value - expected).abs() <= case.tolerance,
            "{}: fsci={:.17e}, scipy={:.17e}, difference={:.3e}, tolerance={:.3e}, diagnostics={actual:?}",
            case.name,
            actual.value,
            expected,
            (actual.value - expected).abs(),
            case.tolerance,
        );
        assert!(actual.error.is_finite() && actual.error >= 0.0);
        assert!(actual.evaluations <= options.max_points);
        if actual.converged {
            assert!(actual.error <= options.abs_tol.max(options.rel_tol * actual.value.abs()));
        }
        if case.lower.iter().all(|&x| x == f64::NEG_INFINITY) {
            assert_eq!(
                distribution.cdf_with_options(&case.upper, options).unwrap(),
                actual
            );
        }
        eprintln!("{}: fsci={actual:?}, scipy={expected:.17e}", case.name);
    }
    eprintln!("compared 21 Gaussian probability cases, including singular covariance");
}
