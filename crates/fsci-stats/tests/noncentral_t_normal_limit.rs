//! The infinite-df noncentral t is exactly N(nc, 1), including its tails.

use fsci_stats::{ContinuousDistribution, NoncentralT, Normal};

#[test]
fn infinite_df_density_matches_the_shifted_normal() {
    for nc in [0.0, 1.3, -2.4] {
        let distribution = NoncentralT::new(f64::INFINITY, nc);
        let normal = Normal::new(nc, 1.0);
        for x in [
            f64::NEG_INFINITY,
            -10.0,
            -3.0,
            0.0,
            1.0,
            nc,
            3.0,
            10.0,
            f64::INFINITY,
        ] {
            assert_eq!(distribution.logpdf(x), normal.logpdf(x));
            let expected = normal.pdf(x);
            assert!(
                (distribution.pdf(x) - expected).abs() <= 32.0 * f64::EPSILON * expected,
                "nc={nc}, x={x}: density {} != {expected}",
                distribution.pdf(x)
            );
        }
    }
    // scipy.stats.nct.logpdf with infinite df, SciPy 1.17.1.
    for (nc, x, expected) in [
        (0.0, 0.0, -0.918_938_533_204_672_7),
        (1.3, 1.0, -0.963_938_533_204_672_7),
        (1.3, 0.0, -1.763_938_533_204_672_6),
    ] {
        assert!((NoncentralT::new(f64::INFINITY, nc).logpdf(x) - expected).abs() < 1.0e-15);
    }
}

#[test]
fn infinite_df_tails_and_quantiles_keep_normal_tail_precision() {
    for nc in [0.0, 1.3, -2.4] {
        let distribution = NoncentralT::new(f64::INFINITY, nc);
        let normal = Normal::new(nc, 1.0);
        for x in [
            f64::NEG_INFINITY,
            -1000.0,
            -40.0,
            -1.0,
            0.0,
            nc,
            1.0,
            40.0,
            1000.0,
            f64::INFINITY,
        ] {
            assert_eq!(distribution.cdf(x), normal.cdf(x));
            assert_eq!(distribution.sf(x), normal.sf(x));
            assert_eq!(distribution.logcdf(x), normal.logcdf(x));
            assert_eq!(distribution.logsf(x), normal.logsf(x));
        }
        assert!(distribution.logcdf(nc - 40.0).is_finite());
        assert!(distribution.logsf(nc + 40.0).is_finite());
        for probability in [0.0, 1.0e-30, 0.1, 0.5, 0.9, 1.0 - 1.0e-12, 1.0] {
            assert_eq!(distribution.ppf(probability), normal.ppf(probability));
            assert_eq!(distribution.isf(probability), normal.isf(probability));
        }
        assert!(distribution.ppf(1.0e-30).is_finite());
        assert!(distribution.isf(1.0e-30).is_finite());
    }
}

#[test]
fn infinite_df_moments_and_entropy_are_normal() {
    for nc in [0.0, 1.3, -2.4] {
        let distribution = NoncentralT::new(f64::INFINITY, nc);
        let normal = Normal::new(nc, 1.0);
        assert_eq!(distribution.mean(), normal.mean());
        assert_eq!(distribution.var(), normal.var());
        assert_eq!(distribution.std(), normal.std());
        assert_eq!(distribution.median(), normal.median());
        assert_eq!(distribution.mode(), normal.mode());
        assert_eq!(distribution.interval(0.95), normal.interval(0.95));
        assert_eq!(distribution.skewness(), normal.skewness());
        assert_eq!(distribution.kurtosis(), normal.kurtosis());
        assert_eq!(distribution.entropy(), normal.entropy());
        assert_eq!(distribution.try_entropy().unwrap(), normal.entropy());
        assert_eq!(distribution.try_skewness().unwrap(), normal.skewness());
        assert_eq!(distribution.try_kurtosis().unwrap(), normal.kurtosis());
    }
}

#[test]
fn infinite_df_preserves_nan_and_invalid_probability_semantics() {
    for nc in [0.0, 1.3, -2.4] {
        let distribution = NoncentralT::new(f64::INFINITY, nc);
        assert!(distribution.pdf(f64::NAN).is_nan());
        assert!(distribution.logpdf(f64::NAN).is_nan());
        assert!(distribution.cdf(f64::NAN).is_nan());
        assert!(distribution.logcdf(f64::NAN).is_nan());
        assert!(distribution.sf(f64::NAN).is_nan());
        assert!(distribution.logsf(f64::NAN).is_nan());
        for probability in [f64::NAN, -0.1, 1.1, f64::NEG_INFINITY, f64::INFINITY] {
            assert!(distribution.ppf(probability).is_nan());
            assert!(distribution.isf(probability).is_nan());
        }
    }
    for nc in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(NoncentralT::new(f64::INFINITY, nc).logpdf(0.0).is_nan());
    }
}
