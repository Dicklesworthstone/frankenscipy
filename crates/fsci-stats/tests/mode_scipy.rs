//! Distribution modes: analytical boundaries, range safety, and live SciPy densities.
//!
//! Run with `FSCI_REQUIRE_SCIPY_ORACLE=1` to require SciPy 1.17.1 / NumPy 2.4.3.
//! `FSCI_PYTHON` selects the interpreter. The numerical oracle maximizes SciPy's
//! density independently; it does not use the Rust mode as an optimizer start.

use std::io::Write;
use std::process::{Command, Stdio};

use fsci_stats::{
    Arcsine, Argus, ContinuousDistribution, CrystalBall, ExponNorm, ExponPow, ExponWeibull,
    FatigueLife, FoldedCauchy, FoldedNormal, GenLogistic, GenNorm, Gompertz, HalfGenNorm,
    InverseGaussian, JohnsonSB, JohnsonSU, Kappa3, LaplaceAsymmetric, LocationScale, LogGamma, Moyal,
    Pearson3, PowerLognorm, PowerNorm, RDist, RecipInvGauss, Rice, SkewCauchy, SkewNorm, Trapezoid,
    TruncExpon, TruncNormal, TruncPareto, TruncWeibullMin, TukeyLambda,
};

struct ModeCase {
    name: &'static str,
    shapes: Vec<f64>,
    lower: f64,
    upper: f64,
    mode: f64,
    log_density: f64,
    grid_maximum: f64,
}

fn case<D: ContinuousDistribution>(
    name: &'static str,
    shapes: Vec<f64>,
    distribution: D,
    lower: f64,
    upper: f64,
) -> ModeCase {
    let mode = distribution.mode();
    let log_density = distribution.logpdf(mode);
    let grid_maximum = (0..=128)
        .map(|i| distribution.logpdf(lower + (upper - lower) * f64::from(i) / 128.0))
        .fold(f64::NEG_INFINITY, f64::max);
    ModeCase {
        name,
        shapes,
        lower,
        upper,
        mode,
        log_density,
        grid_maximum,
    }
}

fn closed_form_cases() -> Vec<ModeCase> {
    let mut cases = Vec::new();
    for mu in [0.1, 1.0, 10.0] {
        cases.push(case(
            "invgauss",
            vec![mu],
            InverseGaussian::new(mu),
            0.0,
            3.0,
        ));
    }
    for skew in [-3.0, -2.0, -0.5, 0.0, 0.5, 2.0, 3.0] {
        let lower = if skew > 0.0 { -2.0 / skew } else { -5.0 };
        let upper = if skew < 0.0 { -2.0 / skew } else { 5.0 };
        cases.push(case(
            "pearson3",
            vec![skew],
            Pearson3::new(skew),
            lower,
            upper,
        ));
    }
    cases.push(case("moyal", vec![], Moyal, -5.0, 5.0));
    for c in [0.1, 1.0, 10.0] {
        cases.push(case("gompertz", vec![c], Gompertz::new(c), 0.0, 8.0));
        cases.push(case("genlogistic", vec![c], GenLogistic::new(c), -8.0, 8.0));
        cases.push(case("loggamma", vec![c], LogGamma::new(c), -8.0, 8.0));
    }
    for beta in [0.5, 2.0, 8.0] {
        cases.push(case("gennorm", vec![beta], GenNorm::new(beta), -3.0, 3.0));
        cases.push(case(
            "halfgennorm",
            vec![beta],
            HalfGenNorm::new(beta),
            0.0,
            3.0,
        ));
    }
    for (a, b) in [(-3.0, 2.0), (2.0, 5.0), (-5.0, -2.0)] {
        cases.push(case("truncnorm", vec![a, b], TruncNormal::new(a, b), a, b));
    }
    for (c, a, b) in [
        (0.5, 0.0, 3.0),
        (1.0, 0.0, 3.0),
        (2.0, 0.0, 2.0),
        (0.5, 0.2, 3.0),
        (2.0, 0.1, 3.0),
        (2.0, 2.0, 3.0),
        (3.0, 0.1, 0.2),
    ] {
        cases.push(case(
            "truncweibull_min",
            vec![c, a, b],
            TruncWeibullMin::new(c, a, b),
            a,
            b,
        ));
    }
    for b in [2.0, -0.5, -2.0] {
        cases.push(case(
            "truncpareto",
            vec![b, 3.0],
            TruncPareto::new(b, 3.0),
            1.0,
            3.0,
        ));
    }
    for b in [0.25, 1.0, 5.0] {
        cases.push(case("truncexpon", vec![b], TruncExpon::new(b), 0.0, b));
    }
    for (beta, m) in [(0.5, 1.5), (2.0, 3.0), (6.0, 9.0)] {
        cases.push(case(
            "crystalball",
            vec![beta, m],
            CrystalBall::new(beta, m),
            -8.0,
            8.0,
        ));
    }
    for kappa in [0.1, 1.0, 10.0] {
        cases.push(case(
            "laplace_asymmetric",
            vec![kappa],
            LaplaceAsymmetric::new(kappa),
            -3.0,
            3.0,
        ));
    }
    assert_eq!(cases.len(), 48);
    cases
}

fn numerical_cases() -> Vec<ModeCase> {
    let mut cases = Vec::new();
    for shape in [0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0] {
        cases.push(case(
            "foldnorm",
            vec![shape],
            FoldedNormal::new(shape),
            0.0,
            shape + 4.0,
        ));
        cases.push(case(
            "rice",
            vec![shape],
            Rice::new(shape),
            0.0,
            shape + 4.0,
        ));
    }
    for a in [-20.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 20.0] {
        cases.push(case("skewnorm", vec![a], SkewNorm::new(a), -2.0, 2.0));
    }
    for k in [0.01, 0.03, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0] {
        cases.push(case("exponnorm", vec![k], ExponNorm::new(k), 0.0, 8.0));
    }
    for c in [0.01, 0.1, 0.5, 0.99, 1.0, 1.01, 2.0, 10.0, 100.0] {
        cases.push(case("powernorm", vec![c], PowerNorm::new(c), -8.0, 20.0));
    }
    for c in [0.2, 1.0, 5.0] {
        for s in [0.2, 1.0, 2.0] {
            cases.push(case(
                "powerlognorm",
                vec![c, s],
                PowerLognorm::new(c, s),
                0.0,
                20.0,
            ));
        }
    }
    assert_eq!(cases.len(), 51);
    cases
}

fn additional_mode_cases() -> Vec<ModeCase> {
    let mut cases = Vec::new();
    for (a, b) in [
        (-3.0, 0.7),
        (-1.0, 2.0),
        (0.0, 0.2),
        (1.0, 0.8),
        (3.0, 0.5),
        (4.0, 3.0),
    ] {
        cases.push(case(
            "johnsonsu",
            vec![a, b],
            JohnsonSU::new(a, b),
            -20.0,
            20.0,
        ));
    }
    for c in [0.03, 0.1, 0.5, 1.0, 3.0, 20.0] {
        cases.push(case(
            "fatiguelife",
            vec![c],
            FatigueLife::new(c),
            0.0,
            2.0,
        ));
    }
    for a in [-0.9, -0.5, 0.0, 0.5, 0.9] {
        cases.push(case(
            "skewcauchy",
            vec![a],
            SkewCauchy::new(a),
            -4.0,
            4.0,
        ));
    }
    for mu in [0.1, 0.5, 1.0, 5.0, 20.0] {
        cases.push(case(
            "recipinvgauss",
            vec![mu],
            RecipInvGauss::new(mu),
            0.0,
            2.0 / mu + 2.0,
        ));
    }
    for a in [0.2, 1.0, 2.0, 10.0] {
        cases.push(case("kappa3", vec![a], Kappa3::new(a), 0.0, 3.0));
    }
    for chi in [0.01, 0.1, 0.5, 1.0, 3.0, 10.0] {
        cases.push(case("argus", vec![chi], Argus::new(chi), 0.0, 1.0));
    }
    for b in [0.25, 0.75, 1.0, 1.25, 2.0, 10.0] {
        cases.push(case("exponpow", vec![b], ExponPow::new(b), 0.0, 2.0));
    }
    for (a, c) in [
        (0.5, 0.5),
        (0.5, 3.0),
        (1.0, 1.0),
        (1.0, 2.0),
        (2.0, 0.75),
        (2.0, 1.0),
        (2.0, 2.0),
        (0.2, 10.0),
        (5.0, 0.3),
        (10.0, 3.0),
    ] {
        cases.push(case(
            "exponweib",
            vec![a, c],
            ExponWeibull::new(a, c),
            0.0,
            20.0,
        ));
    }
    for c in [0.0, 0.2, 0.5, 0.6, 1.0, 2.0, 10.0] {
        cases.push(case(
            "foldcauchy",
            vec![c],
            FoldedCauchy::new(c),
            0.0,
            c + 3.0,
        ));
    }
    assert_eq!(cases.len(), 55);
    cases
}

#[test]
fn additional_distribution_modes_maximize_their_densities() {
    // All nine families formerly inherited the unsupported NaN mode default.
    for c in additional_mode_cases() {
        assert!(
            c.mode.is_finite() && (c.lower..=c.upper).contains(&c.mode),
            "{} {:?}: invalid mode {}",
            c.name,
            c.shapes,
            c.mode
        );
        assert!(!c.log_density.is_nan(), "{} {:?}", c.name, c.shapes);
        assert!(
            c.log_density >= c.grid_maximum - 2.0e-12,
            "{} {:?}: mode {} has log density {}, grid found {}",
            c.name,
            c.shapes,
            c.mode,
            c.log_density,
            c.grid_maximum
        );
    }
    assert!(Trapezoid::new(0.2, 0.8, 0.0, 1.0).mode().is_nan());
    assert!(Arcsine.mode().is_nan());
}

#[test]
fn additional_modes_satisfy_independent_density_stationarity_equations() {
    for (a, b) in [(-3.0, 0.7), (-1.0, 2.0), (1.0, 0.8), (3.0, 0.5)] {
        let x = JohnsonSU::new(a, b).mode();
        let y = x.asinh();
        let score = b * (a + b * y) + y.tanh();
        assert!(score.abs() < 2.0e-13, "johnsonsu({a},{b}): {score}");
    }
    for c in [0.03, 0.5, 1.0, 3.0, 20.0] {
        let x = FatigueLife::new(c).mode();
        let score = (1.0 - x) * (1.0 + x) - c * c * x * (x + 3.0) / (x + 1.0);
        assert!(score.abs() < 2.0e-14, "fatiguelife({c}): {score}");
    }
    for mu in [0.1, 0.5, 1.0, 5.0, 20.0] {
        let scaled = mu * RecipInvGauss::new(mu).mode();
        let score = scaled * scaled + mu * scaled - 1.0;
        assert!(score.abs() < 2.0e-14, "recipinvgauss({mu}): {score}");
    }
    for chi in [0.01, 0.1, 1.0, 3.0, 10.0] {
        let x = Argus::new(chi).mode();
        let square = x * x;
        let score = 1.0 - 2.0 * square + chi * chi * square * (1.0 - square);
        assert!(score.abs() < 3.0e-13, "argus({chi}): {score}");
    }
    for b in [1.01, 1.25, 2.0, 10.0] {
        let t = ExponPow::new(b).mode().powf(b);
        let score = b - 1.0 - b * t * t.exp_m1();
        assert!(score.abs() < 3.0e-13, "exponpow({b}): {score}");
    }
    for (a, c) in [(0.5, 3.0), (1.0, 2.0), (2.0, 0.75), (2.0, 2.0), (10.0, 3.0)] {
        let t = ExponWeibull::new(a, c).mode().powf(c);
        let score = c - 1.0 - c * t + c * (a - 1.0) * t / t.exp_m1();
        assert!(score.abs() < 5.0e-13, "exponweib({a},{c}): {score}");
    }
    for c in [-10.0, -2.0, -1.0, -0.6, 0.6, 1.0, 2.0, 10.0] {
        let x = FoldedCauchy::new(c).mode();
        let left = x - c;
        let right = x + c;
        let score = left / (1.0 + left * left).powi(2)
            + right / (1.0 + right * right).powi(2);
        assert!(score.abs() < 2.0e-14, "foldcauchy({c}): {score}");
    }
}

#[test]
fn johnson_su_mode_retains_the_tanh_tail_when_shape_products_equal_one() {
    // With a*b=1 the original score subtracts two values rounded to one.
    // It falsely vanishes near t=19, although the root is near t=26.4.
    let a = 2.0_f64.powi(40);
    let b = 2.0_f64.powi(-40);
    let mode = JohnsonSU::new(a, b).mode();
    assert!((mode / -151_214_776_957.738_68 - 1.0).abs() < 2.0e-13);
    assert_eq!(JohnsonSU::new(-a, b).mode(), -mode);

    // b*b underflows here, but the true mode remains finite.
    let a = 2.0_f64.powi(1023);
    let b = 2.0_f64.powi(-1023);
    let mode = JohnsonSU::new(a, b).mode();
    assert!(mode.is_finite() && mode < -1.0e306);
    let t = (-mode).asinh();
    let log_tail = std::f64::consts::LN_2 - 2.0 * t - (-2.0 * t).exp().ln_1p();
    assert!((log_tail - (2.0 * b.ln() + t.ln())).abs() < 2.0e-12);
}

#[test]
fn exponentiated_weibull_mode_resolves_the_rounded_shape_product_transition() {
    // The exact products of these binary64 parameters exceed one, although
    // ordinary multiplication rounds to one. Losing that excess invents a
    // boundary peak and discards a representable interior mode.
    for (a, c, expected) in [
        (0.1, 10.0, 0.019_971_089_339_428_108),
        (10.0, 0.1, 1.096_921_241_452_532_3e-160),
    ] {
        assert_eq!(a * c, 1.0);
        let distribution = ExponWeibull::new(a, c);
        assert!((distribution.mode() / expected - 1.0).abs() < 3.0e-13);
        assert_eq!(distribution.pdf(0.0), 0.0);
    }
    let below = ExponWeibull::new(1.5, 2.0 / 3.0);
    assert_eq!(below.mode(), 0.0);
    assert_eq!(below.pdf(0.0), f64::INFINITY);
    let exact = ExponWeibull::new(2.0, 0.5);
    assert_eq!(exact.mode(), 0.0);
    assert_eq!(exact.pdf(0.0), 1.0);
    assert!(
        (ExponWeibull::new(2.0, 1.0).mode() - std::f64::consts::LN_2).abs() < 2.0e-15
    );
}

#[test]
fn additional_modes_preserve_extreme_shapes_and_boundary_peaks() {
    for b in [f64::from_bits(1), 1.0e-300, 1.0, f64::MAX] {
        assert_eq!(JohnsonSU::new(0.0, b).mode(), 0.0);
    }
    assert_eq!(JohnsonSU::new(1.0, 1.0e-300).mode(), -1.0e-300);
    assert!(
        (JohnsonSU::new(f64::MAX, f64::MAX).mode() + 1.0_f64.sinh()).abs() < 2.0e-15
    );
    assert_eq!(JohnsonSU::new(f64::MAX, 1.0).mode(), f64::NEG_INFINITY);

    for c in [f64::from_bits(1), 1.0e-300, 1.0e-100] {
        assert_eq!(FatigueLife::new(c).mode(), 1.0);
    }
    for c in [1.0e10, 1.0e100, 1.0e150] {
        let scaled = (FatigueLife::new(c).mode() * c) * c;
        assert!((scaled - 1.0 / 3.0).abs() < 2.0e-15);
    }
    assert!(FatigueLife::new(1.0e160).mode() > 0.0);
    assert_eq!(FatigueLife::new(f64::MAX).mode(), 0.0);
    assert!((RecipInvGauss::new(1.0e-300).mode() * 1.0e-300 - 1.0).abs() < 2.0e-15);
    assert!(RecipInvGauss::new(1.0e160).mode() > 0.0);
    assert_eq!(RecipInvGauss::new(f64::from_bits(1)).mode(), f64::INFINITY);
    assert_eq!(RecipInvGauss::new(f64::MAX).mode(), 0.0);

    assert_eq!(Argus::new(f64::from_bits(1)).mode(), std::f64::consts::FRAC_1_SQRT_2);
    assert_eq!(Argus::new(f64::MAX).mode(), 1.0_f64.next_down());
    assert_eq!(ExponPow::new(f64::MAX).mode(), 1.0);
    let near_one = ExponPow::new(1.0_f64.next_up()).mode();
    assert!(near_one > 1.0e-9 && near_one < 1.0e-7);
    assert!(
        (ExponWeibull::new(f64::MAX, 1.0).mode() / f64::MAX.ln() - 1.0).abs()
            < 3.0e-15
    );
    assert_eq!(ExponWeibull::new(f64::MAX, f64::MAX).mode(), 1.0);

    for c in [0.0, 0.1, 0.5, 0.577_350_269_189_625_7] {
        assert_eq!(FoldedCauchy::new(c).mode(), 0.0);
    }
    let first_interior = FoldedCauchy::new(0.577_350_269_189_625_8).mode();
    assert!((first_interior / 1.159_131_928_946_608_7e-8 - 1.0).abs() < 2.0e-14);
    for c in [1.0e10, 1.0e100, f64::MAX] {
        assert_eq!(FoldedCauchy::new(c).mode(), c);
    }
}

#[test]
fn additional_modes_transform_and_reject_invalid_public_parameters() {
    let base = JohnsonSU::new(2.0, 0.5);
    let expected = 2.5_f64.mul_add(base.mode(), -7.0);
    assert_eq!(
        LocationScale::new(base, -7.0, 2.5).unwrap().mode(),
        expected
    );
    let base = FatigueLife::new(3.0);
    let expected = 1.0e150 * base.mode();
    assert_eq!(
        LocationScale::new(base, 0.0, 1.0e150).unwrap().mode(),
        expected
    );
    for invalid in [f64::NAN, f64::INFINITY, -1.0, 0.0] {
        assert!(JohnsonSU { a: 1.0, b: invalid }.mode().is_nan());
        assert!(FatigueLife { c: invalid }.mode().is_nan());
        assert!(RecipInvGauss { mu: invalid }.mode().is_nan());
        assert!(Kappa3 { a: invalid }.mode().is_nan());
        assert!(Argus { chi: invalid }.mode().is_nan());
        assert!(ExponPow { b: invalid }.mode().is_nan());
        assert!(ExponWeibull { a: invalid, c: 1.0 }.mode().is_nan());
        assert!(ExponWeibull { a: 1.0, c: invalid }.mode().is_nan());
    }
    // Negative finite folds are accepted by the existing public constructor
    // and have the same density as their positive counterparts.
    for c in [0.0, 0.5, 0.6, 1.0, 10.0, 1.0e100, f64::MAX] {
        assert_eq!(FoldedCauchy::new(-c).mode(), FoldedCauchy::new(c).mode());
    }
    for invalid in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
        assert!(FoldedCauchy { c: invalid }.mode().is_nan());
    }
    for invalid in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY, -1.0, 1.0] {
        assert!(SkewCauchy { a: invalid }.mode().is_nan());
    }
    assert!(JohnsonSU { a: f64::NAN, b: 1.0 }.mode().is_nan());
    assert!(JohnsonSU { a: f64::INFINITY, b: 1.0 }.mode().is_nan());
}

#[test]
fn numerical_modes_maximize_densities_and_preserve_real_nonunique_modes() {
    // These six families formerly inherited NaN despite having unique modes.
    for c in numerical_cases() {
        assert!(
            c.mode.is_finite(),
            "{} {:?}: missing mode",
            c.name,
            c.shapes
        );
        assert!((c.lower..=c.upper).contains(&c.mode));
        assert!(c.log_density.is_finite());
        assert!(
            c.log_density >= c.grid_maximum - 2.0e-12,
            "{} {:?}: mode {} has log density {}, grid found {}",
            c.name,
            c.shapes,
            c.mode,
            c.log_density,
            c.grid_maximum
        );
    }
    // A numerical default must not invent a unique mode for a plateau or
    // two equally high boundary peaks. These genuinely nonunique cases stay NaN.
    assert!(Trapezoid::new(0.2, 0.8, 0.0, 1.0).mode().is_nan());
    assert!(Arcsine.mode().is_nan());
}

#[test]
fn numerical_modes_resolve_transition_and_extreme_shape_limits() {
    for c in [0.0, 0.1, 0.5, 1.0] {
        assert_eq!(FoldedNormal::new(c).mode(), 0.0);
    }
    let c = 1.0_f64.next_up();
    let mode = FoldedNormal::new(c).mode();
    let boundary_expansion = (3.0 * (c - 1.0) * (c + 1.0)).sqrt() / (c * c);
    assert!(mode > 0.0 && (mode / boundary_expansion - 1.0).abs() < 1e-12);
    for shape in [10.0, 1e8, 1e100, f64::MAX] {
        assert_eq!(FoldedNormal::new(shape).mode(), shape);
    }
    assert_eq!(Rice::new(0.0).mode(), 1.0);
    for b in [f64::from_bits(1), 1e-100, 1e-10] {
        assert_eq!(Rice::new(b).mode(), 1.0);
    }
    for b in [1e8, 1e100, f64::MAX.sqrt(), f64::MAX] {
        assert_eq!(Rice::new(b).mode(), b);
    }
    for tiny in [f64::from_bits(1), 1e-300, 1e-100, 1e-10] {
        assert_eq!(ExponNorm::new(tiny).mode(), tiny);
        let skew_mode = SkewNorm::new(tiny).mode();
        assert_eq!(skew_mode, tiny * (2.0 / std::f64::consts::PI).sqrt());
        assert_eq!(SkewNorm::new(-tiny).mode(), -skew_mode);
    }
    for shape in [1e100, 1e300, f64::MAX] {
        let expon_mode = ExponNorm::new(shape).mode();
        assert!(expon_mode.is_finite() && expon_mode > 0.0 && expon_mode < 40.0);
        let skew_mode = SkewNorm::new(shape).mode();
        assert!(skew_mode.is_finite() && skew_mode > 0.0);
        assert!(shape * skew_mode < 54.0);
        assert_eq!(SkewNorm::new(-shape).mode(), -skew_mode);
    }
    // The second shape rounded the analytic upper bracket inward and
    // returned NaN before its endpoint was rounded outwards explicitly.
    for c in [f64::from_bits(1), 1.4999999999999994e-308, 1e-300, 1e-100] {
        let mode = PowerNorm::new(c).mode();
        assert!(mode.is_finite() && mode > 0.0);
        assert!((mode * c.sqrt() - 1.0).abs() < 2e-15);
    }
    for c in [1.0_f64.next_down(), 1.0, 1.0_f64.next_up()] {
        let mode = PowerNorm::new(c).mode();
        let normal_limit = (1.0 - c) * (2.0 / std::f64::consts::PI).sqrt();
        assert!((mode - normal_limit).abs() <= 1e-30);
    }
    for s in [
        f64::from_bits(1),
        1e-100,
        0.1,
        1.0,
        10.0,
        30.0,
        31.0,
        f64::MAX,
    ] {
        assert_eq!(PowerLognorm::new(1.0, s).mode(), (-s * s).exp());
    }
    for c in [f64::from_bits(1), 0.1, 10.0, f64::MAX] {
        assert_eq!(PowerLognorm::new(c, 30.0).mode(), 0.0);
        assert_eq!(PowerLognorm::new(c, 30.0_f64.next_up()).mode(), 0.0);
    }
}

#[test]
fn numerical_modes_satisfy_independent_density_score_equations() {
    let normal_cdf = |x: f64| 0.5 * fsci_special::erfc_scalar(-x * std::f64::consts::FRAC_1_SQRT_2);
    let normal_pdf = |x: f64| (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
    for a in [-20.0, -2.0, -0.1, 0.1, 2.0, 20.0] {
        let mode = SkewNorm::new(a).mode();
        let score = -mode + a * normal_pdf(a * mode) / normal_cdf(a * mode);
        assert!(score.abs() < 2e-13, "skewnorm({a}): {score}");
    }
    for c in [0.01, 0.1, 0.5, 2.0, 10.0, 100.0] {
        let mode = PowerNorm::new(c).mode();
        let score = -mode - (c - 1.0) * normal_pdf(mode) / normal_cdf(-mode);
        assert!(score.abs() < 2e-12, "powernorm({c}): {score}");
    }
    for b in [0.0, 0.01, 0.5, 1.0, 5.0, 20.0, 100.0] {
        let mode = Rice::new(b).mode();
        let z = b * mode;
        let score =
            1.0 / mode - mode + b * fsci_special::i1e_scalar(z) / fsci_special::i0e_scalar(z);
        assert!(score.abs() < 2e-12, "rice({b}): {score}");
    }
    for c in [1.00001, 1.01, 1.5, 2.0, 5.0] {
        let mode = FoldedNormal::new(c).mode();
        assert!(mode > 0.0 && mode <= c);
        assert!((c * (c * mode).tanh() - mode).abs() < 2e-13);
    }
}

#[test]
fn numerical_modes_transform_and_reject_invalid_public_parameters() {
    let base = Rice::new(2.0);
    let expected = 7.0 + 3.0 * base.mode();
    assert_eq!(LocationScale::new(base, 7.0, 3.0).unwrap().mode(), expected);
    for invalid in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(Rice { b: invalid }.mode().is_nan());
        assert!(FoldedNormal { c: invalid }.mode().is_nan());
        assert!(ExponNorm { k: invalid }.mode().is_nan());
        assert!(PowerNorm { c: invalid }.mode().is_nan());
        assert!(PowerLognorm { c: invalid, s: 1.0 }.mode().is_nan());
        assert!(PowerLognorm { c: 1.0, s: invalid }.mode().is_nan());
    }
    assert!(ExponNorm { k: 0.0 }.mode().is_nan());
    assert!(PowerNorm { c: 0.0 }.mode().is_nan());
    assert!(PowerLognorm { c: 0.0, s: 1.0 }.mode().is_nan());
    assert!(PowerLognorm { c: 1.0, s: 0.0 }.mode().is_nan());
    assert!(SkewNorm { a: f64::NAN }.mode().is_nan());
    assert!(SkewNorm { a: f64::INFINITY }.mode().is_nan());
}

#[test]
fn closed_form_modes_maximize_public_log_densities() {
    for c in closed_form_cases() {
        assert!(
            c.mode.is_finite(),
            "{} {:?}: missing mode",
            c.name,
            c.shapes
        );
        assert!((c.lower..=c.upper).contains(&c.mode));
        assert!(c.log_density.is_finite() || c.log_density == f64::INFINITY);
        assert!(
            c.log_density >= c.grid_maximum - 2.0e-12,
            "{} {:?}: mode {} has log density {}, grid found {}",
            c.name,
            c.shapes,
            c.mode,
            c.log_density,
            c.grid_maximum
        );
    }
}

#[test]
fn inverse_gaussian_mode_is_range_safe_and_solves_the_stationarity_equation() {
    assert!((InverseGaussian::new(1.0).mode() - 0.302_775_637_731_994_6).abs() < 1.0e-16);
    for mu in [
        f64::from_bits(1),
        1.0e-300,
        1.0e-100,
        0.1,
        1.0,
        10.0,
        1.0e100,
        f64::MAX,
    ] {
        let mode = InverseGaussian::new(mu).mode();
        assert!(mode > 0.0 && mode.is_finite());
        assert!(mode <= mu && mode <= 1.0 / 3.0);
        let stationarity = (mode / mu).powi(2) + 3.0 * mode - 1.0;
        assert!(
            stationarity.abs() <= 8.0 * f64::EPSILON,
            "mu={mu}: {stationarity}"
        );
    }
}

#[test]
fn truncated_and_pearson_modes_preserve_endpoint_semantics() {
    assert_eq!(TruncNormal::new(38.0, 39.0).mode(), 38.0);
    assert_eq!(TruncNormal::new(-39.0, -38.0).mode(), -38.0);
    assert_eq!(
        TruncNormal::new(f64::NEG_INFINITY, f64::INFINITY).mode(),
        0.0
    );
    assert_eq!(TruncWeibullMin::new(0.5, 0.0, 3.0).mode(), 0.0);
    assert_eq!(TruncWeibullMin::new(2.0, 0.0, 0.25).mode(), 0.25);
    assert!(
        (TruncWeibullMin::new(2.0, 0.0, 2.0).mode() - std::f64::consts::FRAC_1_SQRT_2).abs()
            < 1.0e-15
    );
    assert_eq!(TruncPareto::new(-2.0, 3.0).mode(), 3.0);
    assert_eq!(TruncPareto::new(-0.5, 3.0).mode(), 1.0);
    assert!(TruncPareto::new(-1.0, 3.0).mode().is_nan());
    for skew in [-3.0, 3.0] {
        let distribution = Pearson3::new(skew);
        assert_eq!(distribution.mode(), -2.0 / skew);
        assert_eq!(distribution.pdf(distribution.mode()), f64::INFINITY);
        assert_eq!(distribution.logpdf(distribution.mode()), f64::INFINITY);
    }
    for skew in [-2.0, 2.0] {
        let distribution = Pearson3::new(skew);
        assert_eq!(distribution.pdf(distribution.mode()), 1.0);
        assert_eq!(distribution.logpdf(distribution.mode()), 0.0);
        let outside = distribution.mode() - skew.signum() * 1.0e-6;
        assert_eq!(distribution.logpdf(outside), f64::NEG_INFINITY);
    }
    assert_eq!(Pearson3::new(1.0e-8).mode(), 0.0);
}

#[test]
fn modes_transform_with_location_scale_and_reject_invalid_public_shapes() {
    let base = InverseGaussian::new(1.0);
    let expected = -3.0 + 5.0 * base.mode();
    assert_eq!(
        LocationScale::new(base, -3.0, 5.0).unwrap().mode(),
        expected
    );
    assert_eq!(
        LocationScale::new(TruncNormal::new(2.0, 4.0), -3.0, 5.0)
            .unwrap()
            .mode(),
        7.0
    );
    assert!(InverseGaussian { mu: f64::NAN }.mode().is_nan());
    assert!(
        Pearson3 {
            skew: f64::INFINITY
        }
        .mode()
        .is_nan()
    );
    assert!(Gompertz { c: -1.0 }.mode().is_nan());
    assert!(GenLogistic { c: 0.0 }.mode().is_nan());
    assert!(
        GenNorm {
            beta: f64::INFINITY
        }
        .mode()
        .is_nan()
    );
    assert!(HalfGenNorm { beta: 0.0 }.mode().is_nan());
    assert!(LogGamma { c: f64::NAN }.mode().is_nan());
    assert!(TruncNormal { a: 2.0, b: 1.0 }.mode().is_nan());
    assert!(
        TruncWeibullMin {
            c: 0.0,
            a: 0.0,
            b: 1.0
        }
        .mode()
        .is_nan()
    );
    assert!(TruncPareto { b: 0.0, c: 2.0 }.mode().is_nan());
    assert!(TruncExpon { b: -1.0 }.mode().is_nan());
    assert!(
        CrystalBall {
            beta_param: 1.0,
            m: 1.0
        }
        .mode()
        .is_nan()
    );
    assert!(LaplaceAsymmetric { kappa: -1.0 }.mode().is_nan());
}

const ORACLE: &str = r#"
import os
import sys
import numpy as np
import scipy
from scipy import optimize, special, stats

print('versions', scipy.__version__, np.__version__)
if os.environ.get('FSCI_REQUIRE_SCIPY_ORACLE') == '1':
    assert (scipy.__version__, np.__version__) == ('1.17.1', '2.4.3')
compared = 0
families = set()
expected_cases, expected_families = map(int, sys.stdin.readline().split())
for line in sys.stdin:
    fields = line.split()
    name = fields[0]
    lower, upper, mode, rust_logpdf = map(float, fields[1:5])
    shapes = tuple(map(float, fields[5:]))
    distribution = getattr(stats, name)
    logpdf = lambda x: float(distribution.logpdf(x, *shapes))
    result = optimize.minimize_scalar(lambda x: -logpdf(x), bounds=(lower, upper),
                                     method='bounded', options={'xatol': 1e-12})
    assert result.success, (name, shapes, result)
    # A fixed zero probe resolves symmetric flat peaks (e.g. gennorm beta=8),
    # where floating-point logpdf cannot locate the maximum from objective
    # differences alone. This candidate is independent of the Rust result.
    candidates = [lower, upper]
    if lower <= 0 <= upper:
        candidates.append(0.0)
    candidates.append(result.x)
    def candidate_logpdf(x):
        value = logpdf(x)
        if np.isnan(value):
            # SciPy 1.17.1 forms +inf-inf at this endpoint when the two
            # exponents have opposite signs. For a*c>1 its density limit
            # is zero, so this boundary cannot beat an interior maximum.
            # Other oracle NaNs remain errors. A Rust mode of zero still
            # fails the unmodified expected_logpdf check below.
            assert name == 'exponweib' and x == 0.0 and shapes[0]*shapes[1] > 1.0, \
                (name, shapes, x, 'unexpected NaN candidate density')
            return -np.inf
        return value
    oracle_mode = max(candidates, key=candidate_logpdf)
    if name == 'foldnorm' and shapes[0] <= 1.0:
        # This boundary maximum becomes quartically flat at c=1.
        oracle_mode = 0.0
    if name == 'exponnorm' and shapes[0] < 0.05:
        # SciPy's ordinary logpdf subtracts O(1/k^2) terms for small k;
        # objective rounding displaced its minimizer by 6e-7 at k=.01.
        # The independent inverse-Mills score retains the mode accurately.
        k = shapes[0]
        score = lambda x: np.sqrt(2/np.pi)/special.erfcx((1/k-x)/np.sqrt(2))-1/k
        oracle_mode = optimize.brentq(score, 0.0, k, xtol=1e-14)
    expected_logpdf = logpdf(mode)
    assert np.isfinite(mode), (name, shapes, mode)
    assert abs(mode - oracle_mode) <= 3e-7 * max(1.0, abs(oracle_mode)), \
        (name, shapes, mode, oracle_mode)
    if expected_logpdf == np.inf:
        assert rust_logpdf == np.inf, (name, shapes, rust_logpdf)
    else:
        assert np.isfinite(expected_logpdf) and np.isfinite(rust_logpdf)
        assert abs(rust_logpdf - expected_logpdf) <= 2e-11 * max(1.0, abs(expected_logpdf)), \
            (name, shapes, rust_logpdf, expected_logpdf)
        assert expected_logpdf >= logpdf(oracle_mode) - 2e-11, (name, shapes)
    print(name, shapes, 'Rust mode', mode, 'SciPy maximum', oracle_mode)
    compared += 1
    families.add(name)
assert compared == expected_cases and len(families) == expected_families, (compared, families)
print(f'compared cases={compared}; families={len(families)}')
"#;

fn compare_modes_to_live_scipy(
    cases: Vec<ModeCase>,
    expected_cases: usize,
    expected_families: usize,
) {
    assert_eq!(cases.len(), expected_cases);
    let python = std::env::var("FSCI_PYTHON").unwrap_or_else(|_| "python3".into());
    let required = std::env::var("FSCI_REQUIRE_SCIPY_ORACLE").as_deref() == Ok("1");
    let available = Command::new(&python)
        .args(["-c", "import scipy, numpy"])
        .output();
    if !matches!(available, Ok(ref result) if result.status.success()) {
        assert!(
            !required,
            "required SciPy oracle is unavailable: {available:?}"
        );
        eprintln!("SKIP: SciPy oracle unavailable; set FSCI_REQUIRE_SCIPY_ORACLE=1 to require it");
        return;
    }
    let mut input = format!("{expected_cases} {expected_families}\n");
    for c in cases {
        use std::fmt::Write as _;
        write!(
            &mut input,
            "{} {:.17e} {:.17e} {:.17e} {:.17e}",
            c.name, c.lower, c.upper, c.mode, c.log_density
        )
        .unwrap();
        for shape in c.shapes {
            write!(&mut input, " {shape:.17e}").unwrap();
        }
        input.push('\n');
    }
    let mut child = Command::new(&python)
        .args(["-c", ORACLE])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start SciPy mode oracle");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "SciPy mode oracle failed\n{stdout}\n{stderr}"
    );
    assert!(stdout.contains(&format!(
        "compared cases={expected_cases}; families={expected_families}"
    )));
    eprintln!("{stdout}");
}

#[test]
fn closed_form_modes_match_live_scipy_density_maxima() {
    compare_modes_to_live_scipy(closed_form_cases(), 48, 14);
}

#[test]
fn numerical_modes_match_live_scipy_density_maxima() {
    compare_modes_to_live_scipy(numerical_cases(), 51, 6);
}

#[test]
fn additional_distribution_modes_match_live_scipy_density_maxima() {
    compare_modes_to_live_scipy(additional_mode_cases(), 55, 9);
}

#[test]
fn bounded_family_modes_respect_unique_and_tied_maxima() {
    let critical = std::f64::consts::FRAC_1_SQRT_2;
    assert!(JohnsonSB::new(0.0, critical.next_down()).mode().is_nan());
    assert_eq!(JohnsonSB::new(0.0, critical).mode(), 0.5);
    for (a, b) in [(0.2, 0.5), (1.0, 2.0), (0.1, critical)] {
        let left = JohnsonSB::new(a, b);
        let right = JohnsonSB::new(-a, b);
        let x = left.mode();
        assert!(0.0 < x && x < 0.5);
        assert!((x + right.mode() - 1.0).abs() < 2e-15);
        for i in 1..1000 {
            assert!(left.logpdf(x) >= left.logpdf(f64::from(i) / 1000.0) - 1e-14);
        }
    }
    assert_eq!(JohnsonSB::new(1.0, 1e-300).mode(), 0.0);
    assert_eq!(JohnsonSB::new(-1.0, 1e-300).mode(), 1.0);
    assert_eq!(JohnsonSB::new(1.0, 1e300).mode(), 0.5);
    assert!((JohnsonSB::new(1e300, 1e300).mode() - 1.0 / (1.0 + 1.0_f64.exp())).abs() < 1e-15);
    for c in [0.0, 0.25, 1.0] {
        assert_eq!(Trapezoid::new(c, c, -2.0, 4.0).mode(), -2.0 + 4.0 * c);
    }
    assert!(Trapezoid::new(0.25, 0.2500001, 0.0, 1.0).mode().is_nan());
    assert_eq!(RDist::new(2.0_f64.next_up()).mode(), 0.0);
    for c in [0.5, 2.0] {
        assert!(RDist::new(c).mode().is_nan());
    }
    for lam in [-5.0, 0.0, 1.0_f64.next_down(), 2.0_f64.next_up()] {
        assert_eq!(TukeyLambda::new(lam).mode(), 0.0);
    }
    for lam in [1.0, 1.5, 2.0, f64::NAN] {
        assert!(TukeyLambda::new(lam).mode().is_nan());
    }
}

#[test]
fn bounded_family_modes_match_live_scipy_density_maxima() {
    let mut cases = Vec::new();
    for (a, b) in [(1.0, 1.0), (-0.4, 0.6), (0.4, 0.6), (0.0, 2.0)] {
        cases.push(case(
            "johnsonsb",
            vec![a, b],
            JohnsonSB::new(a, b),
            0.0,
            1.0,
        ));
    }
    cases.push(case(
        "trapezoid",
        vec![0.25, 0.25],
        Trapezoid::new(0.25, 0.25, 0.0, 1.0),
        0.0,
        1.0,
    ));
    cases.push(case("rdist", vec![3.0], RDist::new(3.0), -1.0, 1.0));
    for lam in [-0.5, 0.5, 3.0] {
        cases.push(case(
            "tukeylambda",
            vec![lam],
            TukeyLambda::new(lam),
            -1.0,
            1.0,
        ));
    }
    compare_modes_to_live_scipy(cases, 9, 4);
}
