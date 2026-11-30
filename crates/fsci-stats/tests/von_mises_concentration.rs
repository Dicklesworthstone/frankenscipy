//! Concentrated von Mises regressions against independently integrated values.
//!
//! References use 80-decimal-digit integration of the exact transformed density,
//! normalized by its integral. Independent Gauss-Legendre rules of orders 64
//! and 48 (the latter on half-width panels) agree on the principal references.

use std::f64::consts::PI;

use fsci_stats::{ContinuousDistribution, VonMises, VonmisesLine};

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual / expected - 1.0).abs();
    assert!(
        actual.is_finite() && error <= tolerance,
        "actual={actual:.17e}, expected={expected:.17e}, relative error={error:.3e}"
    );
}

#[test]
fn circular_variance_uses_the_resultant_length() {
    assert_eq!(VonMises::new(0.0, 0.0).circular_variance(), 1.0);
    for (kappa, expected) in [
        (0.5, 0.757_500_387_419_198),
        (2.0, 0.302_225_342_035_992),
        (64.0, 0.007_843_506_451_188_804),
        (300.0, 0.001_668_060_209_466_472_9),
    ] {
        assert_relative(
            VonMises::new(kappa, 0.0).circular_variance(),
            expected,
            2.0e-13,
        );
    }
    assert_relative(
        VonMises::new(1.0e308, 0.0).circular_variance(),
        5.0e-309,
        2.0e-13,
    );
}

#[test]
fn concentrated_moments_match_high_precision_integrals() {
    for (kappa, variance, kurtosis) in [
        (
            64.0,
            0.015_749_190_562_332_413,
            0.016_134_526_329_823_803,
        ),
        (
            100.0,
            0.010_050_550_607_134_907,
            0.010_205_465_515_28,
        ),
        (
            300.0,
            0.003_338_909_059_411_936_5,
            0.003_355_753_636_512,
        ),
    ] {
        let circular = VonMises::new(kappa, 0.7);
        let line = VonmisesLine::new(kappa, 0.7);
        assert_relative(circular.var(), variance, 2.0e-12);
        assert_relative(line.var(), variance, 2.0e-12);
        assert!((circular.kurtosis() - kurtosis).abs() <= 2.0e-12);
        assert!((line.kurtosis() - kurtosis).abs() <= 2.0e-12);
    }

    for kappa in [1.0e8, 1.0e16, 1.0e100, 1.0e308, f64::MAX] {
        let dist = VonMises::new(kappa, 0.0);
        let variance = dist.var();
        assert!(variance.is_finite() && variance > 0.0, "kappa={kappa}");
        assert!((variance * kappa - 1.0).abs() < 1.0e-8, "kappa={kappa}");
        assert!(dist.kurtosis().abs() < 2.0e-8, "kappa={kappa}");
    }
}

#[test]
fn concentrated_cdf_preserves_normal_and_subnormal_tails() {
    for (kappa, scaled_angle, expected) in [
        (200.0, 41.0, 8.782_868_272_511_153e-173),
        (1.0e4, 10.0, 7.957_234_062_483_803e-24),
        (1.0e4, 20.0, 5.394_480_702_217_073e-89),
        (1.0e4, 30.0, 1.441_055_029_008_596_2e-196),
        (1.0e8, 37.0, 5.730_057_144_098_719e-300),
    ] {
        let circular = VonMises::new(kappa, 0.0);
        let line = VonmisesLine::new(kappa, 0.0);
        let angle = -scaled_angle / kappa.sqrt();
        assert_relative(circular.cdf(angle), expected, 2.0e-12);
        assert_relative(line.cdf(angle), expected, 2.0e-12);
    }

    let min_subnormal = f64::from_bits(1);
    for (kappa, scaled_angle, expected) in [
        (1.0e8, 38.0, 2.887_943_279_087_164e-316),
        (1.0e8, 38.4, 13.0 * min_subnormal),
        (1.0e308, 38.4, 13.0 * min_subnormal),
    ] {
        let circular = VonMises::new(kappa, 0.0);
        let line = VonmisesLine::new(kappa, 0.0);
        let angle = -scaled_angle / kappa.sqrt();
        for actual in [circular.cdf(angle), line.cdf(angle)] {
            assert!(
                actual > 0.0 && (actual - expected).abs() <= 2.0 * min_subnormal,
                "kappa={kappa}, angle={angle}, actual={actual:e}, expected={expected:e}"
            );
        }
    }
    // Scaling nextDown(PI) at kappa=128 rounds it onto the scaled endpoint.
    // Its physical support distance is still one angular ulp, with finite mass.
    let endpoint_angle = f64::from_bits(PI.to_bits() - 1);
    let circular = VonMises::new(128.0, 0.0);
    let line = VonmisesLine::new(128.0, 0.0);
    let endpoint_tail = 1.324_866_498_909_169_6e-126;
    assert_relative(circular.cdf(-endpoint_angle), endpoint_tail, 2.0e-12);
    assert_relative(line.cdf(-endpoint_angle), endpoint_tail, 2.0e-12);
    assert_relative(
        circular.cdf(endpoint_angle - 2.0 * PI),
        -endpoint_tail,
        2.0e-12,
    );
    for kappa in [64.0, 100.0, 200.0, 300.0] {
        let dist = VonMises::new(kappa, 0.0);
        // Density varies by less than 1e-28 relative over the final angular ulp.
        let expected = dist.pdf(-PI) * (PI - endpoint_angle);
        assert_relative(dist.cdf(-endpoint_angle), expected, 2.0e-12);
    }
}

#[test]
fn circular_cdf_preserves_negative_periodic_tails() {
    let circular = VonMises::new(200.0, 0.0);
    let angle = 41.0 / 200.0_f64.sqrt() - 2.0 * PI;
    let actual = circular.cdf(angle);
    assert!(actual < 0.0);
    assert_relative(actual, -8.782_868_272_511_153e-173, 2.0e-12);
    assert_eq!(VonmisesLine::new(200.0, 0.0).cdf(angle), 0.0);

    for angle in [-0.2, 0.0, 0.2] {
        for cycle in [-3.0, -1.0, 1.0, 3.0] {
            let shifted = circular.cdf(angle + cycle * 2.0 * PI);
            assert!((shifted - (circular.cdf(angle) + cycle)).abs() < 2.0e-13);
        }
    }
}

#[test]
fn quadrature_threshold_and_center_remain_continuous() {
    for (kappa, expected_cdf, expected_var) in [
        (
            63.999,
            0.212_410_362_694_729_2,
            0.015_749_438_621_821_135,
        ),
        (
            64.0,
            0.212_408_546_484_388_2,
            0.015_749_190_562_332_413,
        ),
        (
            64.001,
            0.212_406_730_297_367_66,
            0.015_748_942_510_658_22,
        ),
    ] {
        let dist = VonMises::new(kappa, 0.0);
        assert!((dist.cdf(-0.1) - expected_cdf).abs() < 2.0e-13);
        assert_relative(dist.var(), expected_var, 2.0e-12);
    }

    for kappa in [64.0, 300.0, 1.0e308] {
        let dist = VonMises::new(kappa, 0.0);
        assert_eq!(dist.cdf(0.0), 0.5);
        assert!(dist.cdf(-f64::MIN_POSITIVE) <= 0.5);
        assert!(dist.cdf(f64::MIN_POSITIVE) >= 0.5);
    }
}

#[test]
fn concentrated_cdf_retains_support_and_large_angle_behavior() {
    let circular = VonMises::new(1.0e308, 0.0);
    let line = VonmisesLine::new(1.0e308, 0.0);
    assert_eq!(line.cdf(-PI), 0.0);
    assert_eq!(line.cdf(PI), 1.0);
    assert_eq!(circular.cdf(-PI), 0.0);
    assert_eq!(circular.cdf(PI), 1.0);

    for x in [
        1.28e200,
        -1.28e200,
        1.110_000_000_000_000_1e300,
        -1.110_000_000_000_000_1e300,
        f64::MAX,
        -f64::MAX,
    ] {
        // At this magnitude an entire period is smaller than one CDF ulp.
        // Rounded period reduction can leave an out-of-support residual.
        let expected = ((x + PI) / (2.0 * PI)).floor();
        assert_eq!(circular.cdf(x), expected, "x={x}");
    }
}
