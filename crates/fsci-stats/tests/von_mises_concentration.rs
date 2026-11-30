//! Concentrated von Mises regressions against independently integrated values.
//!
//! References use 80-decimal-digit integration of the exact transformed density,
//! normalized by its integral. Independent Gauss-Legendre rules of orders 64
//! and 48 (the latter on half-width panels) agree on the principal references.

use std::f64::consts::PI;

use fsci_stats::{ContinuousDistribution, VonMises, VonmisesLine};
use rand::{SeedableRng, rngs::StdRng};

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

#[test]
fn concentrated_survival_retains_small_probabilities() {
    for kappa in [64.0_f64, 128.0, 1.0e4, 1.0e30, 1.0e308] {
        let circular = VonMises::new(kappa, 0.0);
        let line = VonmisesLine::new(kappa, 0.0);
        for scaled in [7.0, 8.0, 10.0] {
            let x = scaled / kappa.sqrt();
            let expected = line.cdf(-x);
            assert!(expected > 0.0 && expected < 0.5);
            assert_eq!(circular.sf(x), expected);
            assert_eq!(line.sf(x), expected);
            assert_relative(circular.logsf(x).exp(), expected, 3.0e-12);
            assert_relative(line.logsf(x).exp(), expected, 3.0e-12);
            assert!(circular.logcdf(x) < 0.0);
            assert!(line.logcdf(x) < 0.0);
            if expected < 0.5 * f64::EPSILON {
                assert_eq!(circular.cdf(x), 1.0);
                assert!(circular.sf(x) > 0.0);
            }
        }
    }
}

#[test]
fn concentrated_log_tails_match_independent_integrals() {
    // 80-digit references use both the local-gradient transform and an
    // independent energy-coordinate integral with the represented PI endpoint.
    for (kappa, angle, expected) in [
        (64.0, 1.0, -32.259_668_018_954_955_f64),
        (1.0e4, 0.08, -34.995_302_812_782_9),
        (1.0e4, 0.64, -1_984.051_256_277_858_6),
        (1.0e4, 0.7, -2_356.662_713_971_734_3),
        (1.0e4, 3.1, -19_993.624_691_271_47),
        (1024.0, PI.next_down(), -2_080.803_830_968_94),
        (420.0, 60.0 / 420.0_f64.sqrt(), -832.756_892_763_362_9),
        (1.0e8, 0.008, -3_205.284_044_059_526_3),
    ] {
        let circular = VonMises::new(kappa, 0.0);
        let line = VonmisesLine::new(kappa, 0.0);
        let tolerance = 12.0 * f64::EPSILON * expected.abs();
        for actual in [
            circular.logsf(angle),
            circular.logcdf(-angle),
            line.logsf(angle),
            line.logcdf(-angle),
        ] {
            assert!(actual.is_finite());
            assert!(
                (actual - expected).abs() <= tolerance,
                "kappa={kappa}, angle={angle}, log tail={actual}, expected={expected}"
            );
        }
    }
    for kappa in [1.0e30_f64, 1.0e100, 1.0e308] {
        let x = 100.0 / kappa.sqrt();
        let dist = VonMises::new(kappa, 0.0);
        // Gaussian-limit Mills expansion, including terms through u^-12.
        let inverse_square = 1.0e-4_f64;
        let mills = 1.0 - inverse_square + 3.0 * inverse_square.powi(2)
            - 15.0 * inverse_square.powi(3) + 105.0 * inverse_square.powi(4)
            - 945.0 * inverse_square.powi(5) + 10395.0 * inverse_square.powi(6);
        let expected = -5000.0 - 100.0_f64.ln()
            - 0.5 * (2.0 * PI).ln() + mills.ln();
        assert_eq!(dist.sf(x), 0.0);
        assert!((dist.logsf(x) - expected).abs() < 2.0e-11);
        assert!((dist.logcdf(-x) - expected).abs() < 2.0e-11);
    }
}

#[test]
fn concentrated_quantiles_resolve_tiny_spreads() {
    // Independent 80-digit Gaussian-limit quantiles at exact f64 probabilities.
    let references = [
        (0.1, 1.281_551_565_544_600_4),
        (0.01, 2.326_347_874_040_841),
        (1.0e-100, 21.273_453_560_965_324),
        (f64::from_bits(1), 38.467_405_617_144_344),
    ];
    for kappa in [1.0e30_f64, 1.0e100, 1.0e308] {
        let circular = VonMises::new(kappa, 0.0);
        let line = VonmisesLine::new(kappa, 0.0);
        for (q, expected) in references {
            let lower = circular.ppf(q);
            let upper = circular.isf(q);
            assert!(lower < 0.0 && upper > 0.0);
            assert_relative(-lower * kappa.sqrt(), expected, 2.0e-13);
            assert_relative(upper * kappa.sqrt(), expected, 2.0e-13);
            assert_eq!(lower, line.ppf(q));
            assert_eq!(upper, line.isf(q));
            assert!((circular.logcdf(lower) - q.ln()).abs() < 5.0e-12);
            assert!((circular.logsf(upper) - q.ln()).abs() < 5.0e-12);
        }
        let q = f64::from_bits(1);
        assert_eq!(circular.cdf(circular.ppf(q)), q);
        assert_eq!(circular.sf(circular.isf(q)), q);
    }
}

#[test]
fn concentrated_quantiles_preserve_adjacent_median_probabilities() {
    let below = 0.5_f64.next_down();
    let above = 0.5_f64.next_up();
    let reference = 1.391_458_212_335_883_5e-16;
    for kappa in [1.0e30_f64, 1.0e100, 1.0e308] {
        let dist = VonMises::new(kappa, 0.0);
        assert_eq!(dist.ppf(0.5), 0.0);
        assert_eq!(dist.isf(0.5), 0.0);
        assert_relative(-dist.ppf(below) * kappa.sqrt(), reference, 2.0e-14);
        assert_relative(dist.isf(below) * kappa.sqrt(), reference, 2.0e-14);
        // The spacing immediately above 0.5 is twice the spacing below it.
        assert_relative(dist.ppf(above) * kappa.sqrt(), 2.0 * reference, 2.0e-14);
        assert_relative(-dist.isf(above) * kappa.sqrt(), 2.0 * reference, 2.0e-14);
    }
}

#[test]
fn concentrated_quantiles_round_trip_and_honor_boundaries() {
    for kappa in [64.0_f64, 128.0, 1.0e4, 1.0e8, 1.0e16, 1.0e30] {
        let circular = VonMises::new(kappa, 0.0);
        let line = VonmisesLine::new(kappa, 0.0);
        for q in [1.0e-12_f64, 1.0e-6, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0 - 1.0e-6] {
            let x = circular.ppf(q);
            assert!((-PI..=PI).contains(&x));
            assert_eq!(line.ppf(q), x);
            assert_eq!(circular.isf(q), -x);
            let (actual, expected) = if q < 0.5 {
                (circular.logcdf(x), q.ln())
            } else {
                (circular.logsf(x), (-q).ln_1p())
            };
            assert!(
                (actual - expected).abs() < 5.0e-12,
                "kappa={kappa}, q={q}, x={x}, log tail={actual}, expected={expected}"
            );
        }
        assert_eq!(circular.ppf(0.0), f64::NEG_INFINITY);
        assert_eq!(circular.ppf(1.0), f64::INFINITY);
        assert_eq!(circular.isf(0.0), f64::INFINITY);
        assert_eq!(circular.isf(1.0), f64::NEG_INFINITY);
        assert_eq!(line.ppf(0.0), -PI);
        assert_eq!(line.ppf(1.0), PI);
        assert_eq!(line.isf(0.0), PI);
        assert_eq!(line.isf(1.0), -PI);
        for bad in [-1.0, 2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(circular.ppf(bad).is_nan() && circular.isf(bad).is_nan());
            assert!(line.ppf(bad).is_nan() && line.isf(bad).is_nan());
        }
    }
    for kappa in [64.0, 128.0, 200.0, 300.0] {
        let dist = VonmisesLine::new(kappa, 0.0);
        // These mathematical gaps are smaller than one ulp at +/-PI.
        for q in [1.0e-300, f64::from_bits(1)] {
            assert_eq!(dist.ppf(q), -PI);
            assert_eq!(dist.isf(q), PI);
        }
    }
}

#[test]
fn concentrated_tails_keep_translated_endpoint_distances() {
    let kappa = 128.0;
    let circular = VonMises::new(kappa, 0.0);
    let line = VonmisesLine::new(kappa, 0.0);
    let x = PI.next_down();
    assert!(circular.sf(x) > 0.0);
    assert_eq!(circular.sf(x), line.sf(x));
    assert!(circular.logcdf(x) < 0.0);
    assert!(circular.logsf(x).is_finite());

    let upper = VonmisesLine::new(kappa, -5.14);
    let (_, b) = upper.support();
    let x = b.next_down();
    assert_eq!(x - upper.loc, PI);
    assert_relative(upper.sf(x), 6.624_332_494_545_848e-127, 3.0e-13);
    assert!(upper.logsf(x).is_finite());
    let lower = VonmisesLine::new(kappa, 5.14);
    let (a, _) = lower.support();
    let x = a.next_up();
    assert_eq!(x - lower.loc, -PI);
    assert_relative(lower.cdf(x), 6.624_332_494_545_848e-127, 3.0e-13);
    assert!(lower.logcdf(x).is_finite());

    let circular = VonMises::new(kappa, PI);
    let line = VonmisesLine::new(kappa, PI);
    for distance in [1.0e-20_f64, f64::from_bits(1)] {
        assert_eq!(distance - PI, -PI);
        let expected = distance.ln() + circular.logpdf(0.0);
        assert!(circular.logcdf(distance).is_finite());
        assert!((circular.logcdf(distance) - expected).abs() < 2.0e-12);
        assert!((line.logcdf(distance) - expected).abs() < 2.0e-12);
    }
    // An endpoint of zero can resolve a tiny quantile gap that its angle loses.
    for kappa in [64.0, 200.0, 300.0] {
        let lower = VonmisesLine::new(kappa, PI);
        let upper = VonmisesLine::new(kappa, -PI);
        for q in [1.0e-300_f64, f64::from_bits(1)] {
            let x = lower.ppf(q);
            let y = upper.isf(q);
            assert!(x > 0.0 && y < 0.0);
            assert!((lower.logcdf(x) - q.ln()).abs() < 3.0e-12);
            assert!((upper.logsf(y) - q.ln()).abs() < 3.0e-12);
        }
    }
}

#[test]
fn concentrated_tail_logs_keep_periodic_and_support_semantics() {
    let dist = VonMises::new(128.0, 0.0);
    let period = 2.0 * PI;
    for x in [-0.25, 0.25] {
        assert!((dist.sf(x + period) - (dist.sf(x) - 1.0)).abs() < 2.0e-14);
        assert!(dist.logcdf(x - period).is_nan());
        assert!(dist.logsf(x + period).is_nan());
    }
    let extreme = VonMises::new(1.0e308, 0.0);
    // The periodic probabilities are negative even when their magnitude, and
    // then its logarithm, are outside the finite f64 range.
    assert!(extreme.logcdf(2.5 - period).is_nan());
    assert!(extreme.logsf(-2.5 + period).is_nan());
    let line = VonmisesLine::new(128.0, 0.3);
    let (a, b) = line.support();
    assert_eq!(line.sf(a), 1.0);
    assert_eq!(line.sf(b), 0.0);
    assert_eq!(line.logcdf(a), f64::NEG_INFINITY);
    assert_eq!(line.logcdf(b), 0.0);
    assert_eq!(line.logsf(a), 0.0);
    assert_eq!(line.logsf(b), f64::NEG_INFINITY);
    let x = f64::NAN;
    assert!(dist.sf(x).is_nan() && dist.logcdf(x).is_nan() && dist.logsf(x).is_nan());
    assert!(line.sf(x).is_nan() && line.logcdf(x).is_nan() && line.logsf(x).is_nan());
}

#[test]
fn unconcentrated_tail_fallbacks_remain_unchanged() {
    for kappa in [0.0, 0.5, 2.0, 63.999] {
        let dist = VonMises::new(kappa, 0.0);
        for x in [-0.7, 0.0, 0.7] {
            assert_eq!(dist.sf(x), 1.0 - dist.cdf(x));
            assert_eq!(dist.logcdf(x), dist.cdf(x).ln());
            assert_eq!(dist.logsf(x), dist.sf(x).ln());
        }
    }
    let invalid = VonMises { kappa: f64::NAN, loc: 0.0 };
    assert!(invalid.sf(0.0).is_nan());
    assert!(invalid.logcdf(0.0).is_nan());
    assert!(invalid.logsf(0.0).is_nan());
}

struct VonMisesUnusedRng;

impl rand::TryRng for VonMisesUnusedRng {
    type Error = std::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        panic!("zero-sized or invalid von Mises sampling consumed randomness");
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        panic!("zero-sized or invalid von Mises sampling consumed randomness");
    }

    fn try_fill_bytes(&mut self, _: &mut [u8]) -> Result<(), Self::Error> {
        panic!("zero-sized or invalid von Mises sampling consumed randomness");
    }
}

struct VonMisesBudgetRng {
    inner: StdRng,
    remaining: usize,
}

impl VonMisesBudgetRng {
    fn seeded(seed: u64, samples: usize) -> Self {
        Self {
            inner: StdRng::seed_from_u64(seed),
            remaining: 128 * samples + 1,
        }
    }

    fn charge(&mut self) {
        assert!(self.remaining > 0, "von Mises sampler exhausted its draw budget");
        self.remaining -= 1;
    }
}

impl rand::TryRng for VonMisesBudgetRng {
    type Error = std::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        self.charge();
        rand::TryRng::try_next_u32(&mut self.inner)
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        self.charge();
        rand::TryRng::try_next_u64(&mut self.inner)
    }

    fn try_fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), Self::Error> {
        self.charge();
        rand::TryRng::try_fill_bytes(&mut self.inner, bytes)
    }
}

#[test]
fn direct_sampling_is_seeded_and_uses_the_centered_period() {
    let concentrations = [
        0.0,
        1.0e-12,
        1.0e-9,
        1.0e-8,
        1.0e-7,
        1.0e-5,
        2.0,
        64.0,
        1.0e6_f64.next_down(),
        1.0e6,
        1.0e6_f64.next_up(),
        1.0e7,
        1.0e30,
        1.0e308,
        f64::MAX,
    ];
    let count = 128;
    for (case, kappa) in concentrations.into_iter().enumerate() {
        let seed = 0x564d_5256_5300_u64 + case as u64;
        let offsets = VonMises::new(kappa, 0.0)
            .rvs(count, &mut VonMisesBudgetRng::seeded(seed, count));
        for loc in [-5.14, 0.0, 5.14, 1000.0, f64::MAX] {
            let circular = VonMises::new(kappa, loc);
            let line = VonmisesLine::new(kappa, loc);
            let samples = circular.rvs(count, &mut VonMisesBudgetRng::seeded(seed, count));
            let repeated = circular.rvs(count, &mut VonMisesBudgetRng::seeded(seed, count));
            let line_samples = line.rvs(count, &mut VonMisesBudgetRng::seeded(seed, count));
            assert_eq!(samples, repeated);
            assert_eq!(samples, line_samples);
            assert_eq!(samples.len(), count);
            let (lower, upper) = line.support();
            for (sample, offset) in samples.iter().zip(&offsets) {
                assert!(sample.is_finite());
                assert!(
                    *sample >= lower && *sample <= upper,
                    "kappa={kappa}, loc={loc}, sample={sample}, support=({lower}, {upper})"
                );
                assert_eq!(*sample, *offset + loc);
            }
        }
    }
}

#[test]
fn direct_sampling_matches_circular_moments() {
    let cases: [(f64, f64); 4] = [
        (0.0, 1.0),
        (0.5, 0.757_500_387_419_198),
        (2.0, 0.302_225_342_035_992),
        (64.0, 0.007_843_506_451_188_804),
    ];
    let count = 16_384;
    for (case, (kappa, expected_variance)) in cases.into_iter().enumerate() {
        let samples = VonMises::new(kappa, 0.0).rvs(
            count,
            &mut VonMisesBudgetRng::seeded(0x564d_4d4f_4d00 + case as u64, count),
        );
        let mut mean_sine = 0.0;
        let mut mean_circular_offset = 0.0;
        for sample in samples {
            mean_sine += sample.sin();
            let half_sine = (0.5 * sample).sin();
            mean_circular_offset += 2.0 * half_sine * half_sine;
        }
        mean_sine /= count as f64;
        mean_circular_offset /= count as f64;
        assert_relative(mean_circular_offset, expected_variance, 0.06);
        assert!(
            mean_sine.abs() < 0.06 * expected_variance.sqrt(),
            "kappa={kappa}, mean sine={mean_sine}"
        );
    }
}

#[test]
fn direct_sampling_retains_extreme_concentration_spread() {
    let count = 16_384;
    for (case, kappa) in [
        1.0e6_f64.next_down(),
        1.0e6,
        1.0e6_f64.next_up(),
        1.0e7,
        1.0e30,
        1.0e308,
        f64::MAX,
    ]
    .into_iter()
    .enumerate()
    {
        let samples = VonMises::new(kappa, 0.0).rvs(
            count,
            &mut VonMisesBudgetRng::seeded(0x564d_5350_5200 + case as u64, count),
        );
        let scale = kappa.sqrt();
        let mut mean = 0.0;
        let mut second = 0.0;
        let mut fourth = 0.0;
        for sample in samples {
            // Normalize before taking powers, which can underflow at kappa=MAX.
            let normalized = sample * scale;
            assert!(normalized.is_finite());
            let square = normalized * normalized;
            mean += normalized;
            second += square;
            fourth += square * square;
        }
        mean /= count as f64;
        second /= count as f64;
        fourth /= count as f64;
        // These concentrations have Gaussian-limit moments up to O(1/kappa).
        // The bounds allow sampling variation while rejecting collapsed draws
        // or an incorrect width/tail distribution.
        assert!(mean.abs() < 0.05, "kappa={kappa}, mean={mean}");
        assert!((second - 1.0).abs() < 0.08, "kappa={kappa}, second={second}");
        assert!((fourth - 3.0).abs() < 0.6, "kappa={kappa}, fourth={fourth}");
    }
}

#[test]
fn direct_sampling_validates_before_using_randomness() {
    let mut rng = VonMisesUnusedRng;
    assert!(VonMises::new(2.0, 0.5).rvs(0, &mut rng).is_empty());
    assert!(VonmisesLine::new(2.0, 0.5).rvs(0, &mut rng).is_empty());
    for (kappa, loc) in [
        (f64::NAN, 0.0),
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, 0.0),
        (-1.0, 0.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
        (1.0, f64::NEG_INFINITY),
    ] {
        // Public fields can contain values rejected by the constructors.
        let circular = VonMises { kappa, loc };
        let line = VonmisesLine { kappa, loc };
        assert!(circular.rvs(0, &mut rng).is_empty());
        assert!(line.rvs(0, &mut rng).is_empty());
        for samples in [circular.rvs(16, &mut rng), line.rvs(16, &mut rng)] {
            assert_eq!(samples.len(), 16);
            assert!(samples.iter().all(|sample| sample.is_nan()));
        }
    }
}
