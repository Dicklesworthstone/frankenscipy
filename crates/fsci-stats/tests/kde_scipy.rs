//! Weighted KDE regressions and independent live SciPy comparisons.
//!
//! `FSCI_REQUIRE_SCIPY_ORACLE=1 cargo test -p fsci-stats --test kde_scipy`
//! requires SciPy 1.17.1 and NumPy 2.4.3. A missing optional oracle is reported
//! explicitly; a required oracle, version mismatch, or numerical mismatch fails.
//! `FSCI_PYTHON` selects the Python interpreter.

use std::process::Command;

use fsci_stats::{
    GaussianKde, GaussianKdeNd, KdeBandwidth, RuntimeMode, StatsError, with_hardened_stats_caps,
    with_stats_runtime_mode,
};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
        "actual={actual:.17e}, expected={expected:.17e}"
    );
}

fn data(dimensions: usize) -> Vec<Vec<f64>> {
    [
        [-3.0, 1.0, 0.5],
        [-1.0, -1.0, 2.0],
        [0.2, 0.8, -0.5],
        [1.4, 2.2, 1.0],
        [2.8, -1.0, -2.0],
        [5.0, 3.0, 3.0],
    ]
    .iter()
    .map(|row| row[..dimensions].to_vec())
    .collect()
}

fn other_data(dimensions: usize) -> Vec<Vec<f64>> {
    [
        [-2.0, 1.0, -1.0],
        [-0.4, -2.0, 1.5],
        [2.0, 0.2, -0.5],
        [4.0, 2.0, 2.0],
        [1.0, -1.0, 0.8],
    ]
    .iter()
    .map(|row| row[..dimensions].to_vec())
    .collect()
}

fn points(dimensions: usize) -> Vec<Vec<f64>> {
    [
        [-3.0, -2.0, -1.0],
        [-1.0, 0.5, 0.3],
        [0.0, 0.0, 0.0],
        [2.0, 1.0, -2.0],
        [1000.0, -1000.0, 1000.0],
    ]
    .iter()
    .map(|row| row[..dimensions].to_vec())
    .collect()
}

const WEIGHTS: [f64; 6] = [0.0, 1.0, 2.0, 5.0, 0.5, 3.0];
const OTHER_WEIGHTS: [f64; 5] = [2.0, 1.0, 0.0, 4.0, 0.8];

#[test]
fn weighted_kde_normalization_zero_weights_and_log_tails() {
    for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
        with_stats_runtime_mode(mode, || {
            let rows = data(1);
            let sample: Vec<f64> = rows.iter().map(|row| row[0]).collect();
            let weighted = GaussianKde::with_weights(&sample, &WEIGHTS).unwrap();
            let scaled_weights: Vec<f64> = WEIGHTS.iter().map(|weight| weight * 3.0e307).collect();
            assert!(scaled_weights.iter().sum::<f64>().is_infinite());
            let scaled = GaussianKde::with_weights(&sample, &scaled_weights).unwrap();
            let removed = GaussianKde::with_weights(&sample[1..], &WEIGHTS[1..]).unwrap();
            close(weighted.effective_sample_size(), 132.25 / 39.25, 1.0e-14);
            close(weighted.bandwidth(), scaled.bandwidth(), 1.0e-14);
            close(weighted.bandwidth(), removed.bandwidth(), 1.0e-14);
            for point in [-10.0, -1.0, 0.0, 2.0, 8.0, 1000.0] {
                close(weighted.logpdf(point), scaled.logpdf(point), 1.0e-13);
                close(weighted.logpdf(point), removed.logpdf(point), 1.0e-13);
            }
            assert_eq!(weighted.evaluate(1000.0), 0.0);
            assert!(weighted.logpdf(1000.0).is_finite());
            assert_eq!(weighted.logpdf(f64::INFINITY), f64::NEG_INFINITY);
            assert!(weighted.logpdf(f64::NAN).is_nan());
            let queries = [-2.0, 0.0, 2.0, 1000.0];
            for ((density, log_density), point) in weighted
                .evaluate_many(&queries)
                .iter()
                .zip(weighted.logpdf_many(&queries))
                .zip(queries)
            {
                close(*density, weighted.evaluate(point), 1.0e-14);
                close(log_density, weighted.logpdf(point), 1.0e-14);
            }

            for dimensions in [1, 2, 3] {
                let mut rows = data(dimensions);
                for value in &mut rows[0] {
                    *value = 1.0e300;
                }
                let weighted = GaussianKdeNd::with_weights(&rows, &WEIGHTS).unwrap();
                let removed = GaussianKdeNd::with_weights(&rows[1..], &WEIGHTS[1..]).unwrap();
                let scaled = GaussianKdeNd::with_weights(&rows, &scaled_weights).unwrap();
                close(
                    weighted.effective_sample_size(),
                    scaled.effective_sample_size(),
                    1.0e-14,
                );
                let queries = points(dimensions);
                for point in &queries {
                    close(weighted.logpdf(point), removed.logpdf(point), 1.0e-12);
                    close(weighted.logpdf(point), scaled.logpdf(point), 1.0e-12);
                }
                let values = weighted.evaluate_many(&queries);
                let logarithms = weighted.logpdf_many(&queries);
                for (index, point) in queries.iter().enumerate() {
                    close(values[index], weighted.evaluate(point), 1.0e-14);
                    close(logarithms[index], weighted.logpdf(point), 1.0e-14);
                }
                assert_eq!(*values.last().unwrap(), 0.0);
                assert!(logarithms.last().unwrap().is_finite());
                assert_eq!(
                    weighted.logpdf(&vec![1.0e300; dimensions]),
                    f64::NEG_INFINITY
                );
                assert_eq!(
                    weighted.logpdf(&vec![f64::INFINITY; dimensions]),
                    f64::NEG_INFINITY
                );
                assert!(weighted.logpdf(&vec![f64::NAN; dimensions]).is_nan());
                assert!(weighted.logpdf(&vec![0.0; dimensions + 1]).is_nan());
            }
        });
    }
}

#[test]
fn kde_integrals_preserve_probability_and_agree_across_dimensions() {
    let sample = [-3.0, -1.0, 0.2, 1.4, 2.8, 5.0];
    for method in [
        KdeBandwidth::Scott,
        KdeBandwidth::Silverman,
        KdeBandwidth::Factor(0.4),
    ] {
        let kde = GaussianKde::try_new(&sample, Some(&WEIGHTS), method).unwrap();
        let nd = GaussianKdeNd::try_new(&data(1), Some(&WEIGHTS), method).unwrap();
        close(
            kde.integrate_box_1d(f64::NEG_INFINITY, f64::INFINITY),
            1.0,
            1.0e-14,
        );
        close(
            kde.integrate_box_1d(-2.0, 4.0),
            kde.integrate_box_1d(-2.0, 1.0) + kde.integrate_box_1d(1.0, 4.0),
            1.0e-14,
        );
        close(
            kde.integrate_box_1d(4.0, -2.0),
            -kde.integrate_box_1d(-2.0, 4.0),
            1.0e-14,
        );
        assert_eq!(kde.integrate_box_1d(2.0, 2.0), 0.0);
        assert!(kde.integrate_box_1d(f64::NAN, 2.0).is_nan());
        close(
            kde.integrate_gaussian(0.8, 0.0).unwrap(),
            kde.evaluate(0.8),
            1.0e-13,
        );
        close(
            kde.integrate_gaussian(0.8, 1.7).unwrap(),
            nd.integrate_gaussian(&[0.8], &[vec![1.7]]).unwrap(),
            1.0e-13,
        );
        close(
            kde.integrate_kde(&kde),
            nd.integrate_kde(&nd).unwrap(),
            1.0e-13,
        );
        for point in [-2.0, 0.0, 2.0, 100.0] {
            close(kde.logpdf(point), nd.logpdf(&[point]), 1.0e-12);
        }
    }

    let tail = GaussianKde::with_bandwidth(&[-1.0, 1.0], 1.0);
    let mass = tail.integrate_box_1d(10.0, 11.0);
    assert!(mass > 0.0 && mass < 1.0e-18, "tail interval mass={mass}");
    assert!(mass > tail.integrate_box_1d(11.0, 12.0));

    for dimensions in [1, 2, 3] {
        let rows = data(dimensions);
        let legacy = GaussianKdeNd::new(&rows).unwrap();
        let uniform = GaussianKdeNd::with_weights(&rows, &[1.0; 6]).unwrap();
        for point in points(dimensions) {
            close(uniform.evaluate(&point), legacy.evaluate(&point), 5.0e-13);
        }
        let left = GaussianKdeNd::with_weights(&rows, &WEIGHTS).unwrap();
        let right = GaussianKdeNd::try_new(
            &other_data(dimensions),
            Some(&OTHER_WEIGHTS),
            KdeBandwidth::Factor(0.35),
        )
        .unwrap();
        close(
            left.integrate_kde(&right).unwrap(),
            right.integrate_kde(&left).unwrap(),
            1.0e-13,
        );
        let mean = vec![0.3; dimensions];
        close(
            left.integrate_gaussian(&mean, &vec![vec![0.0; dimensions]; dimensions])
                .unwrap(),
            left.evaluate(&mean),
            1.0e-13,
        );
    }
    let legacy = GaussianKde::new(&sample);
    let uniform = GaussianKde::with_weights(&sample, &[1.0; 6]).unwrap();
    close(legacy.bandwidth(), uniform.bandwidth(), 1.0e-14);
    close(legacy.effective_sample_size(), 6.0, 0.0);
    for point in [-5.0, -1.0, 0.0, 1.0, 8.0] {
        close(legacy.evaluate(point), uniform.evaluate(point), 1.0e-14);
    }
}

#[test]
fn kde_keeps_representable_log_densities_and_covariance_scales() {
    let width = 1.0e308_f64;
    let huge = GaussianKde::with_bandwidth(&[-1.0e308], width);
    let expected_log = -2.0 - width.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
    close(huge.logpdf(1.0e308), expected_log, 1.0e-14);
    assert!(huge.integrate_gaussian(1.0e308, 0.0).unwrap() > 0.0);
    close(
        huge.integrate_box_1d(-1.0e308, 1.0e308),
        0.477_249_868_051_820_8,
        1.0e-14,
    );
    let other = GaussianKde::with_bandwidth(&[1.0e308], width);
    assert!(huge.integrate_kde(&other) > 0.0);

    let method = KdeBandwidth::Factor(std::f64::consts::FRAC_1_SQRT_2);
    let scalar = GaussianKde::try_new(&[-1.0, 1.0], None, method).unwrap();
    let nd = GaussianKdeNd::try_new(&[vec![-1.0], vec![1.0]], None, method).unwrap();
    let far = 1.6e154;
    assert!(scalar.logpdf(far).is_finite());
    close(nd.logpdf(&[far]), scalar.logpdf(far), 1.0e-14);

    let tiny = KdeBandwidth::Factor(1.0e-200);
    let scalar = GaussianKde::try_new(&[-1.0, 1.0], None, tiny).unwrap();
    let nd = GaussianKdeNd::try_new(&[vec![-1.0], vec![1.0]], None, tiny).unwrap();
    close(nd.logpdf(&[1.0]), scalar.logpdf(1.0), 1.0e-13);
    assert!(nd.evaluate(&[0.0]) == 0.0);
    close(
        nd.integrate_gaussian(&[1.0], &[vec![0.0]]).unwrap(),
        scalar.integrate_gaussian(1.0, 0.0).unwrap(),
        1.0e-12,
    );
    close(
        nd.integrate_kde(&nd).unwrap(),
        scalar.integrate_kde(&scalar),
        1.0e-12,
    );
}

#[test]
fn weighted_kde_rejects_invalid_models_and_honors_hardened_caps() {
    let sample = [0.0, 1.0, 2.0];
    for weights in [
        vec![0.0, 0.0, 0.0],
        vec![-1.0, 2.0, 3.0],
        vec![1.0, f64::NAN, 2.0],
        vec![1.0, f64::INFINITY, 2.0],
        vec![0.0, 1.0, 0.0],
        vec![1.0, 0.0, f64::EPSILON / 8.0],
        vec![1.0, 1.0],
    ] {
        assert!(GaussianKde::with_weights(&sample, &weights).is_err());
        assert!(GaussianKdeNd::with_weights(&[vec![0.0], vec![1.0], vec![2.0]], &weights).is_err());
    }
    for method in [
        KdeBandwidth::Factor(0.0),
        KdeBandwidth::Factor(-1.0),
        KdeBandwidth::Factor(f64::NAN),
        KdeBandwidth::Factor(f64::INFINITY),
    ] {
        assert!(GaussianKde::try_new(&sample, None, method).is_err());
        assert!(GaussianKdeNd::try_new(&data(2), None, method).is_err());
    }
    assert!(GaussianKde::with_weights(&[], &[]).is_err());
    assert!(GaussianKde::with_weights(&[1.0], &[1.0]).is_err());
    assert!(GaussianKde::with_weights(&[1.0, 1.0], &[1.0, 1.0]).is_err());
    assert!(GaussianKde::with_weights(&[f64::NAN, 1.0, 2.0], &[0.0, 1.0, 1.0]).is_err());
    assert!(
        GaussianKdeNd::try_new(&[vec![1.0], vec![2.0, 3.0]], None, KdeBandwidth::Scott).is_err()
    );
    assert!(GaussianKdeNd::try_new(&[vec![], vec![]], None, KdeBandwidth::Scott).is_err());
    assert!(
        GaussianKdeNd::try_new(
            &[vec![1.0, 1.0], vec![2.0, 2.0], vec![3.0, 3.0]],
            None,
            KdeBandwidth::Factor(1.0),
        )
        .is_err()
    );

    let one = GaussianKde::with_weights(&sample, &[1.0; 3]).unwrap();
    assert!(one.integrate_gaussian(0.0, -1.0).is_err());
    assert!(one.integrate_gaussian(f64::INFINITY, 1.0).is_err());
    let two = GaussianKdeNd::with_weights(&data(2), &WEIGHTS).unwrap();
    assert!(two.integrate_gaussian(&[0.0], &[vec![1.0]]).is_err());
    assert!(
        two.integrate_gaussian(&[0.0, 0.0], &[vec![1.0], vec![1.0]])
            .is_err()
    );
    assert!(
        two.integrate_gaussian(&[0.0, 0.0], &[vec![1.0, 0.5], vec![0.0, 1.0]])
            .is_err()
    );
    assert!(
        two.integrate_gaussian(&[0.0, 0.0], &[vec![-1.0, 0.0], vec![0.0, 1.0]])
            .is_err()
    );
    // Symmetry is relative to the covariance itself, including subnormal
    // scales; an absolute epsilon would silently average this invalid input.
    assert!(
        two.integrate_gaussian(
            &[0.0, 0.0],
            &[vec![1.0e-300, 1.0e-300], vec![0.0, 1.0e-300]],
        )
        .is_err()
    );
    // An indefinite covariance must be rejected even when the KDE's broad
    // covariance makes the sum positive definite.
    assert!(
        two.integrate_gaussian(&[0.0, 0.0], &[vec![1.0, 2.0], vec![2.0, 1.0]])
            .is_err()
    );
    assert!(
        two.integrate_gaussian(&[0.0, 0.0], &[vec![1.0, 1.0], vec![1.0, 1.0]])
            .is_ok()
    );
    assert!(
        GaussianKdeNd::try_new(
            &[vec![0.0, 0.0], vec![1.0, 1.0]],
            None,
            KdeBandwidth::Factor(1.0),
        )
        .is_err()
    );
    assert!(
        GaussianKdeNd::with_weights(
            &[vec![0.0, 0.0], vec![1.0, 1.0], vec![1.0, 0.0]],
            &[1.0, 1.0, 0.0],
        )
        .is_err()
    );
    let three = GaussianKdeNd::with_weights(&data(3), &WEIGHTS).unwrap();
    assert!(two.integrate_kde(&three).is_err());

    with_stats_runtime_mode(RuntimeMode::Hardened, || {
        with_hardened_stats_caps(100, 4, || {
            assert!(matches!(
                GaussianKde::with_weights(&[0.0; 6], &WEIGHTS),
                Err(StatsError::ResourceExhausted { .. })
            ));
        });
        with_hardened_stats_caps(6, 20, || {
            assert!(matches!(
                GaussianKdeNd::with_weights(&data(2), &WEIGHTS),
                Err(StatsError::ResourceExhausted { .. })
            ));
        });
    });
}

const ORACLE: &str = r#"
import os
import numpy as np
import scipy
from scipy import stats

print("versions", scipy.__version__, np.__version__)
if os.environ.get("FSCI_REQUIRE_SCIPY_ORACLE") == "1":
    assert (scipy.__version__, np.__version__) == ("1.17.1", "2.4.3"), (
        "required oracle is SciPy 1.17.1 / NumPy 2.4.3, got "
        + scipy.__version__ + " / " + np.__version__
    )

data = np.array([[-3, 1, .5], [-1, -1, 2], [.2, .8, -.5],
                 [1.4, 2.2, 1], [2.8, -1, -2], [5, 3, 3]])
other = np.array([[-2, 1, -1], [-.4, -2, 1.5], [2, .2, -.5],
                  [4, 2, 2], [1, -1, .8]])
points = np.array([[-3, -2, -1], [-1, .5, .3], [0, 0, 0],
                   [2, 1, -2], [1000, -1000, 1000]])
weights = np.array([0, 1, 2, 5, .5, 3])
other_weights = np.array([2, 1, 0, 4, .8])
mean = np.array([.8, -.4, 1.2])
covariance = np.array([[1.7, .2, -.1], [.2, 1.1, .3], [-.1, .3, 2.0]])
for d in (1, 2, 3):
    other_kde = stats.gaussian_kde(other[:, :d].T, weights=other_weights, bw_method=.35)
    for weighted in (0, 1):
        for method_index, method in enumerate(("scott", "silverman", .4)):
            kde = stats.gaussian_kde(data[:, :d].T,
                                    weights=weights if weighted else None, bw_method=method)
            values = [kde.neff, kde.integrate_gaussian(mean[:d], covariance[:d, :d]),
                      kde.integrate_kde(other_kde),
                      kde.integrate_gaussian(mean[:d], np.zeros((d, d)))]
            values.extend(kde.pdf(points[:, :d].T))
            values.extend(kde.logpdf(points[:, :d].T))
            if d == 1:
                values.append(np.sqrt(kde.covariance[0, 0]))
                for lo, hi in ((-np.inf, np.inf), (-3, 1), (-1, 3), (3, -1), (4, 6)):
                    values.append(kde.integrate_box_1d(lo, hi))
            print("case", d, weighted, method_index,
                  *[format(float(value), ".17g") for value in values])
"#;

#[test]
fn weighted_kde_matches_live_scipy() {
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".to_string());
    let output = match Command::new(&python).args(["-c", ORACLE]).output() {
        Ok(output) => output,
        Err(error) => {
            assert!(!required, "required SciPy oracle could not start: {error}");
            eprintln!("SKIP weighted KDE SciPy oracle: cannot start {python}: {error}");
            return;
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let missing = stderr.contains("ModuleNotFoundError")
            && (stderr.contains("numpy") || stderr.contains("scipy"));
        assert!(!required && missing, "SciPy oracle failed: {stderr}");
        eprintln!("SKIP weighted KDE SciPy oracle: {stderr}");
        return;
    }
    let stdout = String::from_utf8(output.stdout).expect("SciPy oracle emitted invalid UTF-8");
    let mut case_count = 0;
    for line in stdout.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first() == Some(&"versions") {
            eprintln!("weighted KDE oracle: {line}");
            continue;
        }
        assert_eq!(
            fields.first(),
            Some(&"case"),
            "unexpected oracle output: {line}"
        );
        let d: usize = fields[1].parse().unwrap();
        let weighted: usize = fields[2].parse().unwrap();
        let method_index: usize = fields[3].parse().unwrap();
        let method = [
            KdeBandwidth::Scott,
            KdeBandwidth::Silverman,
            KdeBandwidth::Factor(0.4),
        ][method_index];
        let weights = (weighted == 1).then_some(WEIGHTS.as_slice());
        let expected: Vec<f64> = fields[4..]
            .iter()
            .map(|field| field.parse().unwrap())
            .collect();
        let mean = [0.8, -0.4, 1.2];
        let covariance = [[1.7, 0.2, -0.1], [0.2, 1.1, 0.3], [-0.1, 0.3, 2.0]];
        let covariance: Vec<Vec<f64>> = covariance[..d]
            .iter()
            .map(|row| row[..d].to_vec())
            .collect();
        let queries = points(d);
        for mode in [RuntimeMode::Strict, RuntimeMode::Hardened] {
            with_stats_runtime_mode(mode, || {
                let kde = GaussianKdeNd::try_new(&data(d), weights, method).unwrap();
                let other = GaussianKdeNd::try_new(
                    &other_data(d),
                    Some(&OTHER_WEIGHTS),
                    KdeBandwidth::Factor(0.35),
                )
                .unwrap();
                let mut actual = vec![
                    kde.effective_sample_size(),
                    kde.integrate_gaussian(&mean[..d], &covariance).unwrap(),
                    kde.integrate_kde(&other).unwrap(),
                    kde.integrate_gaussian(&mean[..d], &vec![vec![0.0; d]; d])
                        .unwrap(),
                ];
                actual.extend(kde.evaluate_many(&queries));
                actual.extend(kde.logpdf_many(&queries));
                assert_eq!(actual.len(), 14);
                compare_oracle(&actual, &expected[..14], d, weighted, method_index);
                if d == 1 {
                    let sample: Vec<f64> = data(1).iter().map(|row| row[0]).collect();
                    let other_sample: Vec<f64> = other_data(1).iter().map(|row| row[0]).collect();
                    let one = GaussianKde::try_new(&sample, weights, method).unwrap();
                    let other = GaussianKde::try_new(
                        &other_sample,
                        Some(&OTHER_WEIGHTS),
                        KdeBandwidth::Factor(0.35),
                    )
                    .unwrap();
                    let query: Vec<f64> = queries.iter().map(|point| point[0]).collect();
                    let mut actual = vec![
                        one.effective_sample_size(),
                        one.integrate_gaussian(mean[0], covariance[0][0]).unwrap(),
                        one.integrate_kde(&other),
                        one.integrate_gaussian(mean[0], 0.0).unwrap(),
                    ];
                    actual.extend(one.evaluate_many(&query));
                    actual.extend(one.logpdf_many(&query));
                    actual.push(one.bandwidth());
                    for (low, high) in [
                        (f64::NEG_INFINITY, f64::INFINITY),
                        (-3.0, 1.0),
                        (-1.0, 3.0),
                        (3.0, -1.0),
                        (4.0, 6.0),
                    ] {
                        actual.push(one.integrate_box_1d(low, high));
                    }
                    compare_oracle(&actual, &expected, d, weighted, method_index);
                }
            });
        }
        case_count += 1;
    }
    assert_eq!(
        case_count, 18,
        "oracle must cover dimensions, weights, and bandwidth rules"
    );
}

fn compare_oracle(actual: &[f64], expected: &[f64], d: usize, weighted: usize, method: usize) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = if (9..14).contains(&index) {
            5.0e-11 * (1.0 + expected.abs())
        } else {
            5.0e-11 * expected.abs() + 1.0e-300
        };
        assert!(
            actual.is_finite() && (actual - expected).abs() <= tolerance,
            "d={d}, weighted={weighted}, method={method}, value={index}:              actual={actual:.17e}, scipy={expected:.17e}, tolerance={tolerance:.3e}"
        );
    }
}
