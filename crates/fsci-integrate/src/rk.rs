#![forbid(unsafe_code)]
#![allow(
    clippy::excessive_precision,
    clippy::unreadable_literal,
    clippy::inconsistent_digit_grouping
)]

//! Explicit Runge-Kutta ODE solvers (RK23, RK45, DOP853).
//!
//! Implements the Dormand-Prince RK5(4) and Bogacki-Shampine RK3(2) methods
//! with adaptive step-size control matching SciPy's `_ivp/rk.py`.

use fsci_runtime::RuntimeMode;

use crate::solver::IntoRhsResult;
use crate::solver::{OdeSolver, OdeSolverState, StepFailure, StepOutcome};
use crate::step_size::{InitialStepRequest, kth_root};
use crate::validation::{ToleranceValue, validate_rhs_shape, validate_tol};
use crate::{
    IntegrateValidationError, select_initial_step, validate_first_step, validate_max_step,
};

// Step-size control constants (from SciPy's rk.py).
const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;
const RHS_WRONG_SHAPE_RUNTIME_ERROR: &str =
    "right-hand side returned wrong number of derivative values";

type OdeFn = Box<dyn FnMut(f64, &[f64]) -> Vec<f64>>;

fn validate_hardened_initial_rhs(
    mode: RuntimeMode,
    f0: &[f64],
) -> Result<(), IntegrateValidationError> {
    if mode == RuntimeMode::Hardened && !f0.iter().all(|value| value.is_finite()) {
        return Err(IntegrateValidationError::NonFiniteF0);
    }
    Ok(())
}

/// Butcher tableau for an explicit Runge-Kutta method.
pub struct ButcherTableau {
    /// A coefficients (lower-triangular, row-major, n_stages × n_stages).
    pub a: &'static [&'static [f64]],
    /// B coefficients (weights for combining stages, length n_stages).
    pub b: &'static [f64],
    /// C coefficients (time increments, length n_stages).
    pub c: &'static [f64],
    /// E coefficients (error estimation, length n_stages + 1).
    pub e: &'static [f64],
    /// Number of stages.
    pub n_stages: usize,
    /// Order of the main method.
    pub order: usize,
    /// Order of the error estimator.
    pub error_estimator_order: usize,
    /// "First same as last": the last stage is evaluated at `(t + h, y_new)`,
    /// i.e. `a[n_stages - 1] == b`, so it IS the derivative the next step starts
    /// from. RK23 and RK45 count that stage inside `n_stages`; DOP853's 12 stages
    /// are all genuine and it must evaluate `f(t + h, y_new)` separately.
    pub fsal: bool,
    /// Third-order error weights for methods whose SciPy error norm blends two
    /// embedded estimates (DOP853's E5/E3 pair); `None` uses the plain RMS of `e`.
    pub e3: Option<&'static [f64]>,
}

// ═══════════════════════════════════════════════════════════════
// RK45: Dormand-Prince 5(4) Butcher tableau
// ═══════════════════════════════════════════════════════════════

static RK45_C: &[f64] = &[0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];

static RK45_A0: &[f64] = &[];
static RK45_A1: &[f64] = &[1.0 / 5.0];
static RK45_A2: &[f64] = &[3.0 / 40.0, 9.0 / 40.0];
static RK45_A3: &[f64] = &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0];
static RK45_A4: &[f64] = &[
    19372.0 / 6561.0,
    -25360.0 / 2187.0,
    64448.0 / 6561.0,
    -212.0 / 729.0,
];
static RK45_A5: &[f64] = &[
    9017.0 / 3168.0,
    -355.0 / 33.0,
    46732.0 / 5247.0,
    49.0 / 176.0,
    -5103.0 / 18656.0,
];
static RK45_A6: &[f64] = &[
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];

static RK45_A: &[&[f64]] = &[
    RK45_A0, RK45_A1, RK45_A2, RK45_A3, RK45_A4, RK45_A5, RK45_A6,
];

static RK45_B: &[f64] = &[
    35.0 / 384.0,
    0.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];

static RK45_E: &[f64] = &[
    -71.0 / 57600.0,
    0.0,
    71.0 / 16695.0,
    -71.0 / 1920.0,
    17253.0 / 339200.0,
    -22.0 / 525.0,
    1.0 / 40.0,
];

pub static RK45_TABLEAU: ButcherTableau = ButcherTableau {
    a: RK45_A,
    b: RK45_B,
    c: RK45_C,
    e: RK45_E,
    n_stages: 7,
    order: 5,
    error_estimator_order: 4,
    fsal: true,
    e3: None,
};

/// Dense-output interpolation matrix for RK45, as exact rationals.
///
/// This is SciPy's `RK45.P` (`scipy/integrate/_ivp/rk.py`), a 7x4 matrix
/// mapping the seven stage derivatives onto the quartic interpolating
/// polynomial. SciPy builds `Q = K.T @ P` and evaluates
/// `y(t) = y_old + h * Q @ [x, x², x³, x⁴]`, which is 4th-order accurate in
/// `h` and is the *only* interpolant that reproduces SciPy's `t_eval` samples.
/// Cubic Hermite through the endpoints is one order lower and is what caused
/// frankenscipy-3m5ip.
///
/// Written as ratios rather than pasted decimals so the constants are auditable
/// against the reference; a unit test checks each entry against the decimal
/// SciPy actually reports.
static RK45_P: [[f64; 4]; 7] = [
    [
        1.0,
        -8_048_581_381.0 / 2_820_520_608.0,
        8_663_915_743.0 / 2_820_520_608.0,
        -12_715_105_075.0 / 11_282_082_432.0,
    ],
    [0.0, 0.0, 0.0, 0.0],
    [
        0.0,
        131_558_114_200.0 / 32_700_410_799.0,
        -68_118_460_800.0 / 10_900_136_933.0,
        87_487_479_700.0 / 32_700_410_799.0,
    ],
    [
        0.0,
        -1_754_552_775.0 / 470_086_768.0,
        14_199_869_525.0 / 1_410_260_304.0,
        -10_690_763_975.0 / 1_880_347_072.0,
    ],
    [
        0.0,
        127_303_824_393.0 / 49_829_197_408.0,
        -318_862_633_887.0 / 49_829_197_408.0,
        701_980_252_875.0 / 199_316_789_632.0,
    ],
    [
        0.0,
        -282_668_133.0 / 205_662_961.0,
        2_019_193_451.0 / 616_988_883.0,
        -1_453_857_185.0 / 822_651_844.0,
    ],
    [
        0.0,
        40_617_522.0 / 29_380_423.0,
        -110_615_467.0 / 29_380_423.0,
        69_997_945.0 / 29_380_423.0,
    ],
];

/// SciPy's `RkDenseOutput` over the step's stage derivatives `k` (SciPy's `K`, whose rows
/// our FSAL tableaus hold in `k[0..=n_stages - 1]`): `Q = Kᵀ P`, then
/// `y_old + h · Q · p` with `p = cumprod([x; M]) = [x, x², …, x^M]`, summed in SciPy's order.
fn rk_dense<const M: usize>(
    k: &[Vec<f64>],
    p: &[[f64; M]],
    y_old: &[f64],
    h: f64,
    x: f64,
) -> Vec<f64> {
    let mut powers = [0.0; M];
    let mut power = 1.0;
    for pj in &mut powers {
        power *= x;
        *pj = power;
    }
    y_old
        .iter()
        .enumerate()
        .map(|(i, &y0)| {
            let mut dot = 0.0;
            for (j, &pj) in powers.iter().enumerate() {
                let q_ij = p
                    .iter()
                    .enumerate()
                    .fold(0.0, |acc, (s, row)| acc + k[s][i] * row[j]);
                dot += q_ij * pj;
            }
            h * dot + y0
        })
        .collect()
}

// ═══════════════════════════════════════════════════════════════
// RK23: Bogacki-Shampine 3(2) Butcher tableau
// ═══════════════════════════════════════════════════════════════

static RK23_C: &[f64] = &[0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0];

static RK23_A0: &[f64] = &[];
static RK23_A1: &[f64] = &[1.0 / 2.0];
static RK23_A2: &[f64] = &[0.0, 3.0 / 4.0];
static RK23_A3: &[f64] = &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0];

static RK23_A: &[&[f64]] = &[RK23_A0, RK23_A1, RK23_A2, RK23_A3];

static RK23_B: &[f64] = &[2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0];

static RK23_E: &[f64] = &[5.0 / 72.0, -1.0 / 12.0, -1.0 / 9.0, 1.0 / 8.0];

pub static RK23_TABLEAU: ButcherTableau = ButcherTableau {
    a: RK23_A,
    b: RK23_B,
    c: RK23_C,
    e: RK23_E,
    n_stages: 4,
    order: 3,
    error_estimator_order: 2,
    fsal: true,
    e3: None,
};

/// Dense-output interpolation matrix for RK23: SciPy's `RK23.P` (4 × 3), the cubic
/// `y(t) = y_old + h · (Kᵀ P) · [x, x², x³]` over the three stages and `f(t + h, y_new)`.
static RK23_P: [[f64; 3]; 4] = [
    [1.0, -4.0 / 3.0, 5.0 / 9.0],
    [0.0, 1.0, -2.0 / 3.0],
    [0.0, 4.0 / 3.0, -8.0 / 9.0],
    [0.0, -1.0, 1.0],
];

// ═══════════════════════════════════════════════════════════════
// DOP853: Dormand-Prince 8(5,3) Butcher tableau
// ═══════════════════════════════════════════════════════════════

// DOP853 has 12 stages. Coefficients from Hairer, Nørsett, Wanner
// "Solving Ordinary Differential Equations I", 2nd ed.

static DOP853_C: &[f64] = &[
    0.0,
    0.526_001_519_587_677_3e-1,
    0.789_002_279_381_515_9e-1,
    0.118_350_341_907_227_4,
    0.281_649_658_092_772_6,
    0.333_333_333_333_333_3,
    0.25,
    0.307_692_307_692_307_7,
    0.651_282_051_282_051_3,
    0.6,
    0.857_142_857_142_857_1,
    1.0,
];

// A matrix: exact coefficients from scipy/integrate/_ivp/dop853_coefficients.py
static DOP853_A0: &[f64] = &[];
static DOP853_A1: &[f64] = &[5.26001519587677318785587544488e-2];
static DOP853_A2: &[f64] = &[
    1.97250569845378994544595329183e-2,
    5.91751709536136983633785987549e-2,
];
static DOP853_A3: &[f64] = &[
    2.95875854768068491816892993775e-2,
    0.0,
    8.87627564304205475450678981324e-2,
];
static DOP853_A4: &[f64] = &[
    2.41365134159266685502369798665e-1,
    0.0,
    -8.84549479328286085344864962717e-1,
    9.24834003261792003115737966543e-1,
];
static DOP853_A5: &[f64] = &[
    3.7037037037037037037037037037e-2,
    0.0,
    0.0,
    1.70828608729473871279604482173e-1,
    1.25467687566822425016691814123e-1,
];
static DOP853_A6: &[f64] = &[
    3.7109375e-2,
    0.0,
    0.0,
    1.70252211019544039314978060272e-1,
    6.02165389804559606850219397283e-2,
    -1.7578125e-2,
];
static DOP853_A7: &[f64] = &[
    3.70920001185047927108779319836e-2,
    0.0,
    0.0,
    1.70383925712239993810214054705e-1,
    1.07262030446373284651809199168e-1,
    -1.53194377486244017527936158236e-2,
    8.27378916381402288758473766002e-3,
];
static DOP853_A8: &[f64] = &[
    6.24110958716075717114429577812e-1,
    0.0,
    0.0,
    -3.36089262944694129406857109825e0,
    -8.68219346841726006818189891453e-1,
    2.75920996994467083049415600797e1,
    2.01540675504778934086186788979e1,
    -4.34898841810699588477366255144e1,
];
static DOP853_A9: &[f64] = &[
    4.77662536438264365890433908527e-1,
    0.0,
    0.0,
    -2.48811461997166764192642586468e0,
    -5.90290826836842996371446475743e-1,
    2.12300514481811942347288949897e1,
    1.52792336328824235832596922938e1,
    -3.32882109689848629194453265587e1,
    -2.03312017085086261358222928593e-2,
];
static DOP853_A10: &[f64] = &[
    -9.3714243008598732571704021658e-1,
    0.0,
    0.0,
    5.18637242884406370830023853209e0,
    1.09143734899672957818500254654e0,
    -8.14978701074692612513997267357e0,
    -1.85200656599969598641566180701e1,
    2.27394870993505042818970056734e1,
    2.49360555267965238987089396762e0,
    -3.0467644718982195003823669022e0,
];
static DOP853_A11: &[f64] = &[
    2.27331014751653820792359768449e0,
    0.0,
    0.0,
    -1.05344954667372501984066689879e1,
    -2.00087205822486249909675718444e0,
    -1.79589318631187989172765950534e1,
    2.79488845294199600508499808837e1,
    -2.85899827713502369474065508674e0,
    -8.87285693353062954433549289258e0,
    1.23605671757943030647266201528e1,
    6.43392746015763530355970484046e-1,
];

static DOP853_A: &[&[f64]] = &[
    DOP853_A0, DOP853_A1, DOP853_A2, DOP853_A3, DOP853_A4, DOP853_A5, DOP853_A6, DOP853_A7,
    DOP853_A8, DOP853_A9, DOP853_A10, DOP853_A11,
];

// 8th-order solution weights: B = A[12, 0:12] from the extended 16-stage tableau.
// Source: scipy/integrate/_ivp/dop853_coefficients.py
static DOP853_B: &[f64] = &[
    5.42937341165687622380535766363e-2,
    0.0,
    0.0,
    0.0,
    0.0,
    4.45031289275240888144113950566e0,
    1.89151789931450038304281599044e0,
    -5.8012039600105847814672114227e0,
    3.1116436695781989440891606237e-1,
    -1.52160949662516078556178806805e-1,
    2.01365400804030348374776537501e-1,
    4.47106157277725905176885569043e-2,
];

// Error estimation weights (E5): 5th-order embedded error from SciPy.
// E[12] = 0.0: the error never reads k[12] = f(t + h, y_new). DOP853 is not FSAL.
// Source: scipy/integrate/_ivp/dop853_coefficients.py
static DOP853_E: &[f64] = &[
    0.1312004499419488073250102996e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.1225156446376204440720569753e1,
    -0.4957589496572501915214079952e0,
    0.1664377182454986536961530415e1,
    -0.3503288487499736816886487290e0,
    0.3341791187130174790297318841e0,
    0.8192320648511571246570742613e-1,
    -0.2235530786388629525884427845e-1,
    0.0,
];

// Third-order error weights E3 (SciPy: `E3[:-1] = B; E3[0] -= 0.2440944881...;
// E3[8] -= 0.7338466882...; E3[11] -= 0.0220588235...`), as the exact doubles SciPy
// computes. E3[12] = 0: the error never reads f(t + h, y_new).
static DOP853_E3: &[f64] = &[
    -0.18980075407240762,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    -0.4226823213237919,
    -0.1521609496625161,
    0.20136540080403034,
    0.02265179219836082,
    0.0,
];

pub static DOP853_TABLEAU: ButcherTableau = ButcherTableau {
    a: DOP853_A,
    b: DOP853_B,
    c: DOP853_C,
    e: DOP853_E,
    n_stages: 12,
    order: 8,
    error_estimator_order: 7,
    // br-szq1n.1: DOP853's last stage row is NOT the B weights, so k[11] is not
    // f(t + h, y_new); reusing it fed a wrong derivative into every next step.
    fsal: false,
    e3: Some(DOP853_E3),
};

// DOP853's 7th-order dense output (SciPy's `_dense_output_impl`,
// `dop853_coefficients.A[13:16]`, `C[13:16]`, `D`), as the doubles SciPy uses. Three extra
// stages extend the step's K[0..=12] (K[12] = f(t + h, y_new)); the interpolant's seven
// coefficient rows are then Δy, h·f_old − Δy, 2Δy − h·(f + f_old) and h·D·K.
static DOP853_C_EXTRA: [f64; 3] = [0.1, 0.2, 0.777_777_777_777_777_8];
static DOP853_A13: [f64; 13] = [
    0.056_167_502_283_047_954,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.253_500_210_216_624_83,
    -0.246_239_037_470_802_5,
    -0.124_191_423_263_816_37,
    0.153_291_798_278_765_68,
    0.008_201_052_295_634_69,
    0.007_567_897_660_545_699,
    -0.008_298,
];
static DOP853_A14: [f64; 14] = [
    0.031_834_648_163_502_14,
    0.0,
    0.0,
    0.0,
    0.0,
    0.028_300_909_672_366_776,
    0.053_541_988_307_438_566,
    -0.054_923_748_571_390_99,
    0.0,
    0.0,
    -0.000_108_347_328_697_249_32,
    0.000_382_571_090_835_658_4,
    -0.000_340_465_008_687_404_56,
    0.141_312_443_674_632_5,
];
static DOP853_A15: [f64; 15] = [
    -0.428_896_301_583_791_94,
    0.0,
    0.0,
    0.0,
    0.0,
    -4.697_621_415_361_164,
    7.683_421_196_062_599,
    4.068_989_818_397_11,
    0.356_727_187_455_281_1,
    0.0,
    0.0,
    0.0,
    -0.001_399_024_165_159_014_5,
    2.947_514_789_152_772_4,
    -9.150_958_472_179_87,
];
static DOP853_D: [[f64; 16]; 4] = [
    [
        -8.428_938_276_109_013,
        0.0,
        0.0,
        0.0,
        0.0,
        0.566_714_953_519_377_7,
        -3.068_949_945_949_891_7,
        2.384_667_656_512_07,
        2.117_034_582_445_028,
        -0.871_391_583_777_973,
        2.240_437_430_260_788_3,
        0.631_578_778_769_468_8,
        -0.088_990_336_451_333_31,
        18.148_505_520_854_727,
        -9.194_632_392_478_356,
        -4.436_036_387_594_894,
    ],
    [
        10.427_508_642_579_134,
        0.0,
        0.0,
        0.0,
        0.0,
        242.283_491_775_258_17,
        165.200_451_717_270_28,
        -374.546_754_722_690_2,
        -22.113_666_853_125_306,
        7.733_432_668_472_264,
        -30.674_084_731_089_398,
        -9.332_130_526_430_229,
        15.697_238_121_770_845,
        -31.139_403_219_565_178,
        -9.352_924_358_844_48,
        35.816_841_486_394_08,
    ],
    [
        19.985_053_242_002_433,
        0.0,
        0.0,
        0.0,
        0.0,
        -387.037_308_749_351_8,
        -189.178_138_195_167_58,
        527.808_159_205_423_6,
        -11.573_902_539_959_63,
        6.881_232_694_696_3,
        -1.000_605_096_691_083_8,
        0.777_713_779_805_344_3,
        -2.778_205_752_353_508,
        -60.196_695_231_264_12,
        84.320_405_506_677_16,
        11.992_291_136_182_79,
    ],
    [
        -25.693_933_462_703_75,
        0.0,
        0.0,
        0.0,
        0.0,
        -154.189_748_690_236_43,
        -231.529_379_176_045_5,
        357.639_117_910_614_1,
        93.405_324_183_624_32,
        -37.458_323_136_451_63,
        104.099_649_508_962_3,
        29.840_293_426_660_5,
        -43.533_456_590_011_14,
        96.324_553_959_188_28,
        -39.177_261_675_615_44,
        -149.726_836_257_985_64,
    ],
];

// ═══════════════════════════════════════════════════════════════
// Core RK step function
// ═══════════════════════════════════════════════════════════════

/// Perform a single explicit Runge-Kutta step.
///
/// Writes `y_new` and `f_new` where `f_new = fun(t + h, y_new)`.
/// `k` is filled with the stage derivatives (k[0] = f, k[n_stages] = f_new).
// frankenscipy-3qjah. The 11 arguments ARE the Butcher tableau plus the step
// state (A, B, C, the stage buffer k, y, f, t, h, and the two outputs) -- that
// is the shape of an explicit RK step, not accidental accretion. This is the
// inner ODE stepping loop and its outputs are under byte-identity contracts, so
// reshaping the signature into a struct would be a behaviour-risking refactor
// undertaken for a lint, and would need its own A/B to land. Silenced here, in
// place, scoped to this function.
#[allow(clippy::too_many_arguments)]
fn rk_step<F, R>(
    fun: &mut F,
    t: f64,
    y: &[f64],
    f: &[f64],
    h: f64,
    tableau: &ButcherTableau,
    k: &mut [Vec<f64>],
    y_new: &mut [f64],
    f_new: &mut [f64],
    dy: &mut [f64],
    y_stage: &mut [f64],
) -> Result<(), StepFailure>
where
    F: FnMut(f64, &[f64]) -> R + ?Sized,
    R: IntoRhsResult,
{
    let n = y.len();
    validate_stage_rhs_shape(f.len(), n)?;
    debug_assert_eq!(k.len(), tableau.n_stages + 1);
    debug_assert_eq!(y_new.len(), n);
    debug_assert_eq!(f_new.len(), n);
    debug_assert_eq!(dy.len(), n);
    debug_assert_eq!(y_stage.len(), n);
    k[0].copy_from_slice(f);

    for s in 1..tableau.n_stages {
        let a_row = tableau.a[s];
        let c_s = tableau.c[s];
        dy.fill(0.0);
        for (j, &a_sj) in a_row.iter().enumerate() {
            if a_sj != 0.0 {
                for i in 0..n {
                    dy[i] += a_sj * k[j][i];
                }
            }
        }
        for i in 0..n {
            y_stage[i] = y[i] + h * dy[i];
        }
        let stage = fun(t + c_s * h, y_stage)
            .into_rhs_result()
            .map_err(StepFailure::InvalidRhs)?;
        validate_stage_rhs_shape(stage.len(), n)?;
        k[s].copy_from_slice(&stage);
    }

    // y_new = y + h * sum(B[s] * K[s])
    y_new.copy_from_slice(y);
    for (s, &b_s) in tableau.b.iter().enumerate() {
        if b_s != 0.0 {
            for i in 0..n {
                y_new[i] += h * b_s * k[s][i];
            }
        }
    }

    if tableau.fsal {
        // FSAL (First Same As Last): for Dormand-Prince RK45 and Bogacki-Shampine
        // RK23 the last stage k[n_stages-1] is evaluated at (t+h, y_new).
        f_new.copy_from_slice(&k[tableau.n_stages - 1]);
    } else {
        // br-szq1n.1: not FSAL (DOP853) -- evaluate the derivative at the new
        // point, exactly as SciPy's rk_step does (`K[-1] = fun(t + h, y_new)`).
        let derivative = fun(t + h, y_new)
            .into_rhs_result()
            .map_err(StepFailure::InvalidRhs)?;
        validate_stage_rhs_shape(derivative.len(), n)?;
        f_new.copy_from_slice(&derivative);
    }
    k[tableau.n_stages].copy_from_slice(f_new); // store for next step if needed

    Ok(())
}

fn validate_stage_rhs_shape(actual: usize, expected: usize) -> Result<(), StepFailure> {
    validate_rhs_shape(actual, expected)
        .map_err(|_| StepFailure::RuntimeError(RHS_WRONG_SHAPE_RUNTIME_ERROR))
}

fn error_scale(atol: f64, rtol: f64, y: f64, y_new: f64) -> f64 {
    let a = y.abs();
    let b = y_new.abs();
    let max_val = if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    };
    atol + max_val * rtol
}

/// Right-hand-side evaluations per attempted step: stages 1..n_stages (k[0] is the
/// carried derivative), plus the explicit f(t + h, y_new) for a non-FSAL tableau.
fn evals_per_step(tableau: &ButcherTableau) -> usize {
    tableau.n_stages - 1 + usize::from(!tableau.fsal)
}

fn estimate_error_component(k: &[Vec<f64>], e: &[f64], h: f64, component: usize) -> f64 {
    let mut err = 0.0;
    for (s, &e_s) in e.iter().enumerate() {
        if e_s != 0.0 {
            err += e_s * k[s][component];
        }
    }
    err * h
}

// ═══════════════════════════════════════════════════════════════
// Runge-Kutta solver state machine
// ═══════════════════════════════════════════════════════════════

/// Configuration for constructing an RK solver.
pub struct RkSolverConfig<'a> {
    pub t0: f64,
    pub y0: &'a [f64],
    pub t_bound: f64,
    pub rtol: f64,
    pub atol: ToleranceValue,
    pub max_step: f64,
    pub first_step: Option<f64>,
    pub mode: RuntimeMode,
    pub tableau: &'static ButcherTableau,
}

/// An owned interpolation polynomial for one accepted step. This retains only
/// the dense coefficients, not a solver or an ODE callback.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RkDense {
    t_old: f64,
    h: f64,
    y_old: Vec<f64>,
    coefficients: RkDenseCoefficients,
}

#[derive(Debug, Clone, PartialEq)]
enum RkDenseCoefficients {
    /// Rows of Q = Kᵀ P, with one row per state component.
    Power(Vec<Vec<f64>>),
    /// DOP853's seven nested interpolation vectors.
    Dop853(Vec<Vec<f64>>),
}

impl RkDense {
    pub(crate) fn at(&self, t: f64) -> Vec<f64> {
        if self.h == 0.0 {
            return self.y_old.clone();
        }
        let x = (t - self.t_old) / self.h;
        match &self.coefficients {
            RkDenseCoefficients::Power(q) => q
                .iter()
                .zip(&self.y_old)
                .map(|(row, &y0)| {
                    let mut power = 1.0;
                    let mut value = 0.0;
                    for &coefficient in row {
                        power *= x;
                        value += coefficient * power;
                    }
                    self.h * value + y0
                })
                .collect(),
            RkDenseCoefficients::Dop853(rows) => dop853_dense_at(rows, &self.y_old, x),
        }
    }
}

fn rk_dense_coefficients<const M: usize>(k: &[Vec<f64>], p: &[[f64; M]]) -> Vec<Vec<f64>> {
    (0..k[0].len())
        .map(|i| {
            (0..M)
                .map(|j| {
                    p.iter()
                        .enumerate()
                        .fold(0.0, |acc, (s, row)| acc + k[s][i] * row[j])
                })
                .collect()
        })
        .collect()
}

fn dop853_dense_at(rows: &[Vec<f64>], y_old: &[f64], x: f64) -> Vec<f64> {
    let mut y = vec![0.0; y_old.len()];
    for (i, row) in rows.iter().rev().enumerate() {
        let factor = if i % 2 == 0 { x } else { 1.0 - x };
        for (yj, fj) in y.iter_mut().zip(row) {
            *yj = (*yj + fj) * factor;
        }
    }
    for (yj, y0) in y.iter_mut().zip(y_old) {
        *yj += y0;
    }
    y
}

/// An explicit Runge-Kutta ODE solver with adaptive step-size control.
///
/// Supports RK45 (Dormand-Prince), RK23 (Bogacki-Shampine), and DOP853 via
/// interchangeable Butcher tableaux.
pub struct RkSolver {
    mode: RuntimeMode,
    state: OdeSolverState,
    tableau: &'static ButcherTableau,
    // Problem definition
    n: usize,
    t: f64,
    y: Vec<f64>,
    t_old: Option<f64>,
    y_old: Option<Vec<f64>>,
    t_bound: f64,
    direction: f64,
    // Tolerances
    rtol: f64,
    atol: ToleranceValue,
    max_step: f64,
    // Solver state
    f: Vec<f64>,
    f_old: Option<Vec<f64>>,
    h_abs: f64,
    /// Step control scales by `err^(-1/error_root)`, `error_root = order + 1`,
    /// through the deterministic `kth_root` rather than the platform `powf`.
    error_root: u32,
    k: Vec<Vec<f64>>,
    y_new: Vec<f64>,
    f_new: Vec<f64>,
    dy: Vec<f64>,
    y_stage: Vec<f64>,
    // Statistics
    nfev: usize,
    step_rejections: usize,
    hw_consecutive_stiff: usize,
    hw_max_consecutive_stiff: usize,
    hw_total_stiff_steps: usize,
    hw_max_spectral_radius: f64,
    // Stored ODE function for trait-object stepping (Some if created with new_owned)
    fun: Option<OdeFn>,
    /// DOP853's seven interpolation rows for the last step, once
    /// [`Self::prepare_dense_output`] built them; cleared by every step.
    dop853_dense: Option<Vec<Vec<f64>>>,
}

impl RkSolver {
    /// Create a new RK solver from configuration (reference-based).
    ///
    /// Use this constructor when you want to use `step_with(fun)` to advance
    /// the solver. For trait-object stepping via `OdeSolver::step()`, use
    /// `new_owned` instead.
    ///
    /// # Contract (P2C-001-D2)
    /// - Validates tolerances and step parameters.
    /// - Calls `select_initial_step` if no `first_step` is provided.
    /// - Threads `RuntimeMode` through all validation paths.
    pub fn new<F>(fun: &mut F, config: RkSolverConfig<'_>) -> Result<Self, IntegrateValidationError>
    where
        F: FnMut(f64, &[f64]) -> Vec<f64>,
    {
        Self::new_impl(fun, config)
    }

    pub(crate) fn new_impl<F, R>(
        fun: &mut F,
        config: RkSolverConfig<'_>,
    ) -> Result<Self, IntegrateValidationError>
    where
        F: FnMut(f64, &[f64]) -> R,
        R: IntoRhsResult,
    {
        let n = config.y0.len();
        crate::validation::check_hardened_integrate_cap(n, config.max_step, config.mode, None)?;

        // Validate tolerances
        let validated_tol = validate_tol(
            ToleranceValue::Scalar(config.rtol),
            config.atol.clone(),
            n,
            config.mode,
        )?;
        let rtol = validated_tol
            .rtol
            .into_scalar()
            .expect("RkSolverConfig always carries scalar rtol");
        let atol = validated_tol.atol;

        // Validate max_step (per frankenscipy-ljmg / i9vw): NaN fails
        // closed via validate_max_step; Inf is accepted as "no cap" per
        // scipy convention (default max_step = Inf).
        if config.max_step.is_finite() || config.max_step.is_nan() {
            validate_max_step(config.max_step)?;
        }

        let direction = if config.t_bound != config.t0 {
            (config.t_bound - config.t0).signum()
        } else {
            1.0
        };

        // Evaluate f0
        let f0 = fun(config.t0, config.y0).into_rhs_result()?;
        validate_rhs_shape(f0.len(), n)?;
        validate_hardened_initial_rhs(config.mode, &f0)?;
        let mut nfev = 1;

        // Determine initial step size. SciPy's nfev counts the probe evaluation
        // select_initial_step makes; so do we (it makes none on its early returns).
        let h_abs = if let Some(first_step) = config.first_step {
            validate_first_step(first_step, config.t0, config.t_bound)?
        } else {
            let step_request = InitialStepRequest {
                t0: config.t0,
                y0: config.y0,
                t_bound: config.t_bound,
                max_step: config.max_step,
                f0: &f0,
                direction,
                order: config.tableau.error_estimator_order as f64,
                rtol,
                atol: atol.clone(),
                mode: config.mode,
            };
            let mut counted = |t: f64, y: &[f64]| {
                nfev += 1;
                fun(t, y)
            };
            crate::step_size::select_initial_step_impl(&mut counted, &step_request)?
        };

        let error_root = (config.tableau.error_estimator_order + 1).min(64) as u32;

        // Allocate K storage: n_stages + 1 vectors of length n
        let k = vec![vec![0.0; n]; config.tableau.n_stages + 1];
        let y_new = vec![0.0; n];
        let f_new = vec![0.0; n];
        let dy = vec![0.0; n];
        let y_stage = vec![0.0; n];

        Ok(Self {
            mode: config.mode,
            state: OdeSolverState::Running,
            tableau: config.tableau,
            n,
            t: config.t0,
            y: config.y0.to_vec(),
            t_old: None,
            y_old: None,
            t_bound: config.t_bound,
            direction,
            rtol,
            atol,
            max_step: config.max_step,
            f: f0,
            f_old: None,
            h_abs,
            error_root,
            k,
            y_new,
            f_new,
            dy,
            y_stage,
            nfev,
            step_rejections: 0,
            hw_consecutive_stiff: 0,
            hw_max_consecutive_stiff: 0,
            hw_total_stiff_steps: 0,
            hw_max_spectral_radius: 0.0,
            fun: None,
            dop853_dense: None,
        })
    }

    /// Create a new RK solver that owns its ODE function.
    ///
    /// This constructor enables the `OdeSolver::step()` trait method for
    /// trait-object stepping. The solver stores the function internally.
    ///
    /// # Contract (P2C-001-D2)
    /// - Validates tolerances and step parameters.
    /// - Calls `select_initial_step` if no `first_step` is provided.
    /// - Threads `RuntimeMode` through all validation paths.
    /// - Stores the ODE function for use by `OdeSolver::step()`.
    pub fn new_owned<F>(
        fun: F,
        config: RkSolverConfig<'_>,
    ) -> Result<Self, IntegrateValidationError>
    where
        F: FnMut(f64, &[f64]) -> Vec<f64> + 'static,
    {
        let n = config.y0.len();

        // Validate tolerances
        let validated_tol = validate_tol(
            ToleranceValue::Scalar(config.rtol),
            config.atol.clone(),
            n,
            config.mode,
        )?;
        let rtol = validated_tol
            .rtol
            .into_scalar()
            .expect("RkSolverConfig always carries scalar rtol");
        let atol = validated_tol.atol;

        // Validate max_step (per frankenscipy-ljmg / i9vw): NaN fails
        // closed via validate_max_step; Inf is accepted as "no cap" per
        // scipy convention (default max_step = Inf).
        if config.max_step.is_finite() || config.max_step.is_nan() {
            validate_max_step(config.max_step)?;
        }

        let direction = if config.t_bound != config.t0 {
            (config.t_bound - config.t0).signum()
        } else {
            1.0
        };

        // Box the function for storage and initial evaluation
        let mut fun_box: OdeFn = Box::new(fun);

        // Evaluate f0
        let f0 = fun_box(config.t0, config.y0);
        validate_rhs_shape(f0.len(), n)?;
        validate_hardened_initial_rhs(config.mode, &f0)?;
        let mut nfev = 1;

        // Determine initial step size (the probe evaluation counts, as in SciPy).
        let h_abs = if let Some(first_step) = config.first_step {
            validate_first_step(first_step, config.t0, config.t_bound)?
        } else {
            let step_request = InitialStepRequest {
                t0: config.t0,
                y0: config.y0,
                t_bound: config.t_bound,
                max_step: config.max_step,
                f0: &f0,
                direction,
                order: config.tableau.error_estimator_order as f64,
                rtol,
                atol: atol.clone(),
                mode: config.mode,
            };
            let mut counted = |t: f64, y: &[f64]| {
                nfev += 1;
                fun_box(t, y)
            };
            select_initial_step(&mut counted, &step_request)?
        };

        let error_root = (config.tableau.error_estimator_order + 1).min(64) as u32;

        // Allocate K storage: n_stages + 1 vectors of length n
        let k = vec![vec![0.0; n]; config.tableau.n_stages + 1];
        let y_new = vec![0.0; n];
        let f_new = vec![0.0; n];
        let dy = vec![0.0; n];
        let y_stage = vec![0.0; n];

        Ok(Self {
            mode: config.mode,
            state: OdeSolverState::Running,
            tableau: config.tableau,
            n,
            t: config.t0,
            y: config.y0.to_vec(),
            t_old: None,
            y_old: None,
            t_bound: config.t_bound,
            direction,
            rtol,
            atol,
            max_step: config.max_step,
            f: f0,
            f_old: None,
            h_abs,
            error_root,
            k,
            y_new,
            f_new,
            dy,
            y_stage,
            nfev,
            step_rejections: 0,
            hw_consecutive_stiff: 0,
            hw_max_consecutive_stiff: 0,
            hw_total_stiff_steps: 0,
            hw_max_spectral_radius: 0.0,
            fun: Some(fun_box),
            dop853_dense: None,
        })
    }

    /// Current derivative.
    pub fn f(&self) -> &[f64] {
        &self.f
    }

    /// Previous derivative (after at least one successful step).
    pub fn f_old(&self) -> Option<&[f64]> {
        self.f_old.as_deref()
    }

    /// Current time.
    pub fn t(&self) -> f64 {
        self.t
    }

    /// Current state vector.
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// Previous time (after at least one successful step).
    pub fn t_old(&self) -> Option<f64> {
        self.t_old
    }

    /// Previous state vector (after at least one successful step).
    pub fn y_old(&self) -> Option<&[f64]> {
        self.y_old.as_deref()
    }

    /// Number of function evaluations.
    pub fn nfev(&self) -> usize {
        self.nfev
    }

    /// Total number of rejected trial steps (`frankenscipy-7tb8d.9`).
    #[must_use]
    pub const fn step_rejections(&self) -> usize {
        self.step_rejections
    }

    /// Current streak of consecutive steps triggering the Hairer-Wanner embedded-pair
    /// stiffness test (`frankenscipy-7tb8d.9`).
    #[must_use]
    pub const fn hairer_wanner_stiff_count(&self) -> usize {
        self.hw_consecutive_stiff
    }

    /// Maximum consecutive streak of positive Hairer-Wanner stiffness tests observed so far.
    #[must_use]
    pub const fn hairer_wanner_max_stiff_streak(&self) -> usize {
        self.hw_max_consecutive_stiff
    }

    /// Total steps where the Hairer-Wanner stiffness test was positive.
    #[must_use]
    pub const fn hairer_wanner_total_stiff_steps(&self) -> usize {
        self.hw_total_stiff_steps
    }

    /// Maximum local spectral radius estimate `||df||_2 / ||dy||_2` observed by the
    /// Hairer-Wanner per-step stiffness detector (`frankenscipy-7tb8d.9`).
    #[must_use]
    pub const fn hairer_wanner_spectral_radius(&self) -> f64 {
        self.hw_max_spectral_radius
    }

    /// Returns `true` when at least `threshold` consecutive steps tested positive on the
    /// Hairer-Wanner embedded-pair stiffness test (`frankenscipy-7tb8d.9`).
    #[must_use]
    pub const fn is_hairer_wanner_stiff(&self, threshold: usize) -> bool {
        self.hw_max_consecutive_stiff >= threshold
    }

    /// Hairer-Wanner per-step stiffness detector on the embedded RK pair
    /// (Hairer & Wanner, *Solving Ordinary Differential Equations II*, Section IV.2, eq. 2.4).
    ///
    /// Computes the power-method spectral radius quotient `||f(y_new) - k_{s_prev}||_2 / ||y_new - g_{s_prev}||_2`
    /// between the final endpoint stage and the penultimate internal stage, compares
    /// `hlamb = |h| * rho_step` against the method's real-axis stability boundary
    /// (`2.5` for RK23, `3.25` for RK45, `6.1` for DOP853), and tracks consecutive positive tests.
    fn update_hairer_wanner_stiffness(&mut self, h: f64, step_accepted: bool) {
        if self.n == 0 || h == 0.0 {
            return;
        }
        if !step_accepted {
            self.step_rejections += 1;
        }

        let s_prev = self.tableau.n_stages - 1 - usize::from(self.tableau.fsal);
        let a_prev = self.tableau.a[s_prev];
        let mut dy_hw_sq = 0.0_f64;
        let mut df_hw_sq = 0.0_f64;
        let mut dy_sec_sq = 0.0_f64;
        let mut df_sec_sq = 0.0_f64;
        for i in 0..self.n {
            let mut stage_prev_i = self.y[i];
            for (j, &a_j) in a_prev.iter().enumerate() {
                if a_j != 0.0 {
                    stage_prev_i += h * a_j * self.k[j][i];
                }
            }
            let dy_hw = self.y_new[i] - stage_prev_i;
            let df_hw = self.f_new[i] - self.k[s_prev][i];
            dy_hw_sq += dy_hw * dy_hw;
            df_hw_sq += df_hw * df_hw;

            let dy_sec = self.y_new[i] - self.y[i];
            let df_sec = self.f_new[i] - self.f[i];
            dy_sec_sq += dy_sec * dy_sec;
            df_sec_sq += df_sec * df_sec;
        }
        let rho_hw = if dy_hw_sq > 1e-300 && df_hw_sq.is_finite() {
            (df_hw_sq / dy_hw_sq).sqrt()
        } else {
            0.0
        };
        let rho_sec = if dy_sec_sq > 1e-300 && df_sec_sq.is_finite() {
            (df_sec_sq / dy_sec_sq).sqrt()
        } else {
            0.0
        };
        let rho_step = rho_hw.max(rho_sec);
        let c_stab = if std::ptr::eq(self.tableau, &RK23_TABLEAU) {
            2.5
        } else if std::ptr::eq(self.tableau, &DOP853_TABLEAU) {
            6.1
        } else {
            3.25
        };
        let hlamb = h.abs() * rho_step;
        let remaining_span = (self.t_bound - self.t).abs();
        let is_positive = hlamb >= 0.8 * c_stab
            || (!step_accepted && rho_step.is_finite() && rho_step * remaining_span >= 1e3);

        if is_positive {
            self.hw_consecutive_stiff += 1;
            self.hw_max_consecutive_stiff =
                self.hw_max_consecutive_stiff.max(self.hw_consecutive_stiff);
            self.hw_total_stiff_steps += 1;
            if rho_step.is_finite() {
                self.hw_max_spectral_radius = self.hw_max_spectral_radius.max(rho_step);
            }
        } else if step_accepted && hlamb < 0.5 * c_stab {
            self.hw_consecutive_stiff = 0;
        }
    }

    /// Solver-specific dense output at `t` for the last step, SciPy's interpolant for each
    /// method.
    ///
    /// RK45 and RK23 are SciPy's `RkDenseOutput`: with `Q = Kᵀ P` and `x = (t - t_old) / h`,
    ///
    /// ```text
    /// y(t) = y_old + h · Q · [x, x², …]ᵀ
    /// ```
    ///
    /// (a quartic for RK45, a cubic for RK23). DOP853 is SciPy's 7th-order
    /// `Dop853DenseOutput`, which needs [`Self::prepare_dense_output`] first. Returns `None`
    /// before the first step and for an unprepared DOP853 step; callers then fall back to the
    /// cubic Hermite through the endpoints, which is one order lower and drifts from SciPy's
    /// samples mid-step even when the step endpoints agree (frankenscipy-3m5ip).
    #[must_use]
    pub fn dense_output_at(&self, t: f64) -> Option<Vec<f64>> {
        let (t_old, y_old) = (self.t_old?, self.y_old.as_deref()?);
        let h = self.t - t_old;
        if h == 0.0 {
            return Some(y_old.to_vec());
        }
        let x = (t - t_old) / h;
        if std::ptr::eq(self.tableau, &RK45_TABLEAU) {
            Some(rk_dense(&self.k, &RK45_P, y_old, h, x))
        } else if std::ptr::eq(self.tableau, &RK23_TABLEAU) {
            Some(rk_dense(&self.k, &RK23_P, y_old, h, x))
        } else if std::ptr::eq(self.tableau, &DOP853_TABLEAU) {
            // SciPy's Dop853DenseOutput: for i, f in enumerate(reversed(F)):
            // y += f; y *= x if i is even else (1 - x); then y += y_old.
            let rows = self.dop853_dense.as_ref()?;
            Some(dop853_dense_at(rows, y_old, x))
        } else {
            None
        }
    }

    pub(crate) fn dense_output_snapshot(&self) -> Option<RkDense> {
        let t_old = self.t_old?;
        let y_old = self.y_old.clone()?;
        let coefficients = if std::ptr::eq(self.tableau, &RK45_TABLEAU) {
            RkDenseCoefficients::Power(rk_dense_coefficients(&self.k, &RK45_P))
        } else if std::ptr::eq(self.tableau, &RK23_TABLEAU) {
            RkDenseCoefficients::Power(rk_dense_coefficients(&self.k, &RK23_P))
        } else if std::ptr::eq(self.tableau, &DOP853_TABLEAU) {
            RkDenseCoefficients::Dop853(self.dop853_dense.clone()?)
        } else {
            return None;
        };
        Some(RkDense {
            t_old,
            h: self.t - t_old,
            y_old,
            coefficients,
        })
    }

    /// SciPy's `solver.dense_output()` for the last step, where building it costs
    /// evaluations: DOP853 evaluates three extra stages (counted in `nfev`, as SciPy's
    /// `self.fun` counts them) and forms its seven interpolation rows. A no-op for RK23 and
    /// RK45, whose interpolants reuse the step's stages, and for a DOP853 step already
    /// prepared. `solve_ivp` calls it at most once per step, on the steps where SciPy builds
    /// dense output: `dense_output=True`, an active event, or a `t_eval` point in the step.
    pub fn prepare_dense_output<F>(&mut self, fun: &mut F) -> Result<(), StepFailure>
    where
        F: FnMut(f64, &[f64]) -> Vec<f64> + ?Sized,
    {
        self.prepare_dense_output_impl(fun)
    }

    pub(crate) fn prepare_dense_output_impl<F, R>(&mut self, fun: &mut F) -> Result<(), StepFailure>
    where
        F: FnMut(f64, &[f64]) -> R + ?Sized,
        R: IntoRhsResult,
    {
        if !std::ptr::eq(self.tableau, &DOP853_TABLEAU) || self.dop853_dense.is_some() {
            return Ok(());
        }
        let (Some(t_old), Some(y_old)) = (self.t_old, self.y_old.clone()) else {
            return Ok(());
        };
        let n = self.n;
        let h = self.t - t_old;
        let mut k_ext: Vec<Vec<f64>> = self.k[..=DOP853_TABLEAU.n_stages].to_vec();
        let extra: [&[f64]; 3] = [&DOP853_A13, &DOP853_A14, &DOP853_A15];
        for (a, &c) in extra.iter().zip(&DOP853_C_EXTRA) {
            // SciPy: dy = np.dot(K[:s].T, a[:s]) * h; K[s] = fun(t_old + c * h, y_old + dy)
            let y_stage: Vec<f64> = (0..n)
                .map(|i| {
                    let dot = a
                        .iter()
                        .enumerate()
                        .fold(0.0, |acc, (j, &aj)| acc + k_ext[j][i] * aj);
                    y_old[i] + dot * h
                })
                .collect();
            let stage = fun(t_old + c * h, &y_stage)
                .into_rhs_result()
                .map_err(StepFailure::InvalidRhs)?;
            self.nfev += 1;
            validate_stage_rhs_shape(stage.len(), n)?;
            k_ext.push(stage);
        }
        let f_old = &k_ext[0];
        let delta: Vec<f64> = (0..n).map(|i| self.y[i] - y_old[i]).collect();
        let mut rows = Vec::with_capacity(7);
        rows.push(
            (0..n)
                .map(|i| h * f_old[i] - delta[i])
                .collect::<Vec<f64>>(),
        );
        rows.push(
            (0..n)
                .map(|i| 2.0 * delta[i] - h * (self.f[i] + f_old[i]))
                .collect(),
        );
        for d in &DOP853_D {
            rows.push(
                (0..n)
                    .map(|i| {
                        h * d
                            .iter()
                            .enumerate()
                            .fold(0.0, |acc, (s, &ds)| acc + ds * k_ext[s][i])
                    })
                    .collect(),
            );
        }
        rows.insert(0, delta);
        self.dop853_dense = Some(rows);
        Ok(())
    }

    /// Returns true if this solver supports standalone `OdeSolver::step()`.
    ///
    /// Solvers created with `new_owned()` return true; those created with
    /// `new()` return false (use `step_with()` instead).
    #[must_use]
    pub fn can_step(&self) -> bool {
        self.fun.is_some()
    }

    /// Perform one adaptive step, advancing the solver.
    ///
    /// This is the core step implementation matching SciPy's `RungeKutta._step_impl`.
    pub fn step_with<F>(&mut self, fun: &mut F) -> Result<StepOutcome, StepFailure>
    where
        F: FnMut(f64, &[f64]) -> Vec<f64>,
    {
        self.step_with_impl(fun)
    }

    pub(crate) fn step_with_impl<F, R>(&mut self, fun: &mut F) -> Result<StepOutcome, StepFailure>
    where
        F: FnMut(f64, &[f64]) -> R,
        R: IntoRhsResult,
    {
        if self.state != OdeSolverState::Running {
            return Err(StepFailure::RuntimeError(
                "Attempt to step on a finished or failed solver.",
            ));
        }
        // The DOP853 interpolant belongs to the step it was built for.
        self.dop853_dense = None;

        // Handle empty system or already at boundary
        if self.n == 0 || self.t == self.t_bound {
            self.t_old = Some(self.t);
            self.y_old = Some(self.y.clone());
            self.f_old = Some(self.f.clone());
            self.t = self.t_bound;
            self.state = OdeSolverState::Finished;
            return Ok(StepOutcome {
                message: None,
                state: OdeSolverState::Finished,
            });
        }

        let t = self.t;

        // Minimum step: 10 * machine epsilon at current t
        let min_step = 10.0 * (next_after(t, self.direction * f64::INFINITY) - t).abs();

        // Apply the initial floor once, as SciPy does. Clipping to t_bound below
        // can still produce an accurate final step shorter than min_step, but a
        // rejected trial must not be restored to that same interval indefinitely.
        let mut h_abs = if self.h_abs > self.max_step {
            self.max_step
        } else if self.h_abs < min_step {
            min_step
        } else {
            self.h_abs
        };

        let mut step_accepted = false;
        let mut step_rejected = false;

        while !step_accepted {
            if h_abs < min_step {
                self.state = OdeSolverState::Failed;
                return Err(StepFailure::StepSizeTooSmall);
            }

            let h = h_abs * self.direction;
            let mut t_new = t + h;

            // Clamp to boundary
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
            }

            let h = t_new - t;
            h_abs = h.abs();

            // Perform the RK step into reusable buffers owned by the solver.
            rk_step(
                fun,
                t,
                &self.y,
                &self.f,
                h,
                self.tableau,
                &mut self.k,
                &mut self.y_new,
                &mut self.f_new,
                &mut self.dy,
                &mut self.y_stage,
            )?;
            self.nfev += evals_per_step(self.tableau);

            let err_norm = self.estimate_error_norm(h, &self.y_new);
            self.update_hairer_wanner_stiffness(h, err_norm < 1.0);

            // A NaN or infinite error norm (the RHS went non-finite at a trial point) is a
            // REJECTED step in SciPy's rk.py, not a failure: `error_norm < 1` is false, and
            // Python's `max(MIN_FACTOR, SAFETY * nan**e)` is MIN_FACTOR (`inf**e` is 0), so the
            // step shrinks by MIN_FACTOR and is retried. `f64::max` here drops the NaN the same
            // way. SciPy 1.17.1 RK45 on y' = -sqrt(y), y(0) = 1, first_step = 0.9 recovers from
            // 14 NaN trial evaluations and succeeds; this used to return NonFiniteState.
            if err_norm < 1.0 {
                // Step accepted
                let factor = if err_norm == 0.0 {
                    MAX_FACTOR
                } else {
                    MAX_FACTOR.min(SAFETY / kth_root(err_norm, self.error_root))
                };

                let factor = if step_rejected {
                    factor.min(1.0)
                } else {
                    factor
                };

                h_abs *= factor;
                step_accepted = true;

                self.y_old = Some(self.y.clone());
                self.t_old = Some(t);
                self.f_old = Some(self.f.clone());
                self.t = t_new;
                std::mem::swap(&mut self.y, &mut self.y_new);
                self.h_abs = h_abs;
                std::mem::swap(&mut self.f, &mut self.f_new);
            } else {
                // Step rejected: decrease step size
                h_abs *= MIN_FACTOR.max(SAFETY / kth_root(err_norm, self.error_root));
                step_rejected = true;
            }
        }

        if self.direction * (self.t - self.t_bound) >= 0.0 {
            self.state = OdeSolverState::Finished;
        }

        Ok(StepOutcome {
            message: None,
            state: self.state,
        })
    }

    /// Compute the RMS error norm without materializing the per-component error and scale vectors.
    fn estimate_error_norm(&self, h: f64, y_new: &[f64]) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        if let Some(e3) = self.tableau.e3 {
            return self.estimate_blended_error_norm(h, y_new, e3);
        }

        let mut sum_sq = 0.0;
        match &self.atol {
            ToleranceValue::Scalar(atol) => {
                let scale_len = self.n.min(self.y.len()).min(y_new.len());
                for (i, (&y_i, &y_new_i)) in
                    self.y.iter().zip(y_new.iter()).enumerate().take(scale_len)
                {
                    let err = estimate_error_component(&self.k, self.tableau.e, h, i);
                    let scale = error_scale(*atol, self.rtol, y_i, y_new_i);
                    sum_sq += (err / scale) * (err / scale);
                }
            }
            ToleranceValue::Vector(atol_vec) => {
                let scale_len = self
                    .n
                    .min(self.y.len())
                    .min(y_new.len())
                    .min(atol_vec.len());
                for (i, ((&y_i, &y_new_i), &atol_i)) in self
                    .y
                    .iter()
                    .zip(y_new.iter())
                    .zip(atol_vec.iter())
                    .enumerate()
                    .take(scale_len)
                {
                    let err = estimate_error_component(&self.k, self.tableau.e, h, i);
                    let scale = error_scale(atol_i, self.rtol, y_i, y_new_i);
                    sum_sq += (err / scale) * (err / scale);
                }
            }
        }

        (sum_sq / self.n as f64).sqrt()
    }

    /// SciPy `DOP853._estimate_error_norm` (br-szq1n.1): with `err5 = K^T E5 / scale`
    /// and `err3 = K^T E3 / scale`, the norm is
    /// `|h| * ||err5||^2 / sqrt((||err5||^2 + 0.01 * ||err3||^2) * n)`, which damps the
    /// fifth-order estimate by the third-order one. The plain RMS of E5 that DOP853
    /// used before accepts and rejects different steps than SciPy.
    fn estimate_blended_error_norm(&self, h: f64, y_new: &[f64], e3: &[f64]) -> f64 {
        let atol_at = |i: usize| match &self.atol {
            ToleranceValue::Scalar(atol) => *atol,
            ToleranceValue::Vector(atol_vec) => atol_vec[i],
        };
        let mut scale_len = self.n.min(self.y.len()).min(y_new.len());
        if let ToleranceValue::Vector(atol_vec) = &self.atol {
            scale_len = scale_len.min(atol_vec.len());
        }
        let (mut err5_sq, mut err3_sq) = (0.0_f64, 0.0_f64);
        for i in 0..scale_len {
            let scale = error_scale(atol_at(i), self.rtol, self.y[i], y_new[i]);
            let err5 = estimate_error_component(&self.k, self.tableau.e, 1.0, i) / scale;
            let err3 = estimate_error_component(&self.k, e3, 1.0, i) / scale;
            err5_sq += err5 * err5;
            err3_sq += err3 * err3;
        }
        let numerator = h.abs() * err5_sq;
        let denominator_sq = (err5_sq + 0.01 * err3_sq) * self.n as f64;
        if err5_sq.is_normal() && numerator.is_normal() && denominator_sq.is_normal() {
            return numerator / denominator_sq.sqrt();
        }

        // The stage derivatives carry inverse time units. Their squares can
        // disappear or overflow merely by changing time units, while h*K and
        // the local error in the solution remain ordinary numbers. Rebuild
        // the two RMS estimates in solution units only on this exceptional path.
        let sqrt_n = (self.n as f64).sqrt();
        let (mut norm5, mut norm3) = (0.0_f64, 0.0_f64);
        for i in 0..scale_len {
            let scale = error_scale(atol_at(i), self.rtol, self.y[i], y_new[i]);
            let scaled_error = |weights| {
                let rate = estimate_error_component(&self.k, weights, 1.0, i);
                let change = rate * h;
                if change.is_normal() || rate == 0.0 {
                    return change / scale;
                }
                let relative_rate = rate / scale;
                if relative_rate.is_normal() {
                    relative_rate * h
                } else if (h / scale).is_normal() {
                    (h / scale) * rate
                } else {
                    change / scale
                }
            };
            let err5 = scaled_error(self.tableau.e);
            let err3 = scaled_error(e3);
            if !err5.is_finite() || !err3.is_finite() {
                return f64::INFINITY;
            }
            norm5 = norm5.hypot(err5 / sqrt_n);
            norm3 = norm3.hypot(0.1 * err3 / sqrt_n);
        }
        if norm5 == 0.0 {
            return 0.0;
        }
        let largest = norm5.max(norm3);
        let a = norm5 / largest;
        let b = norm3 / largest;
        norm5 * (a / a.hypot(b))
    }

    /// Internal step implementation using the stored ODE function.
    ///
    /// This enables the `OdeSolver::step()` trait method to work for trait-object usage.
    /// Requires the solver to be created with `new_owned`.
    fn step_impl(&mut self) -> Result<StepOutcome, StepFailure> {
        // Check early that we have a stored function
        if self.fun.is_none() {
            return Err(StepFailure::NotYetImplemented(
                "OdeSolver::step requires solver created with new_owned; use step_with instead",
            ));
        }

        if self.state != OdeSolverState::Running {
            return Err(StepFailure::RuntimeError(
                "Attempt to step on a finished or failed solver.",
            ));
        }
        // The DOP853 interpolant belongs to the step it was built for.
        self.dop853_dense = None;

        // Handle empty system or already at boundary
        if self.n == 0 || self.t == self.t_bound {
            self.t_old = Some(self.t);
            self.y_old = Some(self.y.clone());
            self.f_old = Some(self.f.clone());
            self.t = self.t_bound;
            self.state = OdeSolverState::Finished;
            return Ok(StepOutcome {
                message: None,
                state: OdeSolverState::Finished,
            });
        }

        let t = self.t;

        // Minimum step: 10 * machine epsilon at current t
        let min_step = 10.0 * (next_after(t, self.direction * f64::INFINITY) - t).abs();

        // Apply the initial floor once, as SciPy does. Clipping to t_bound below
        // can still produce an accurate final step shorter than min_step, but a
        // rejected trial must not be restored to that same interval indefinitely.
        let mut h_abs = if self.h_abs > self.max_step {
            self.max_step
        } else if self.h_abs < min_step {
            min_step
        } else {
            self.h_abs
        };

        let mut step_accepted = false;
        let mut step_rejected = false;

        while !step_accepted {
            if h_abs < min_step {
                self.state = OdeSolverState::Failed;
                return Err(StepFailure::StepSizeTooSmall);
            }

            let h = h_abs * self.direction;
            let mut t_new = t + h;

            // Clamp to boundary
            if self.direction * (t_new - self.t_bound) > 0.0 {
                t_new = self.t_bound;
            }

            let h = t_new - t;
            h_abs = h.abs();

            // Perform the RK step using stored function (borrow only for this call).
            {
                let Some(fun) = self.fun.as_mut() else {
                    return Err(StepFailure::NotYetImplemented(
                        "OdeSolver::step requires solver created with new_owned; use step_with instead",
                    ));
                };
                rk_step(
                    &mut **fun,
                    t,
                    &self.y,
                    &self.f,
                    h,
                    self.tableau,
                    &mut self.k,
                    &mut self.y_new,
                    &mut self.f_new,
                    &mut self.dy,
                    &mut self.y_stage,
                )?;
            };
            self.nfev += evals_per_step(self.tableau);

            let err_norm = self.estimate_error_norm(h, &self.y_new);
            self.update_hairer_wanner_stiffness(h, err_norm < 1.0);

            // A NaN or infinite error norm (the RHS went non-finite at a trial point) is a
            // REJECTED step in SciPy's rk.py, not a failure: `error_norm < 1` is false, and
            // Python's `max(MIN_FACTOR, SAFETY * nan**e)` is MIN_FACTOR (`inf**e` is 0), so the
            // step shrinks by MIN_FACTOR and is retried. `f64::max` here drops the NaN the same
            // way. SciPy 1.17.1 RK45 on y' = -sqrt(y), y(0) = 1, first_step = 0.9 recovers from
            // 14 NaN trial evaluations and succeeds; this used to return NonFiniteState.
            if err_norm < 1.0 {
                // Step accepted
                let factor = if err_norm == 0.0 {
                    MAX_FACTOR
                } else {
                    MAX_FACTOR.min(SAFETY / kth_root(err_norm, self.error_root))
                };

                let factor = if step_rejected {
                    factor.min(1.0)
                } else {
                    factor
                };

                h_abs *= factor;
                step_accepted = true;

                self.y_old = Some(self.y.clone());
                self.t_old = Some(t);
                self.f_old = Some(self.f.clone());
                self.t = t_new;
                std::mem::swap(&mut self.y, &mut self.y_new);
                self.h_abs = h_abs;
                std::mem::swap(&mut self.f, &mut self.f_new);
            } else {
                // Step rejected: decrease step size
                h_abs *= MIN_FACTOR.max(SAFETY / kth_root(err_norm, self.error_root));
                step_rejected = true;
            }
        }

        if self.direction * (self.t - self.t_bound) >= 0.0 {
            self.state = OdeSolverState::Finished;
        }

        Ok(StepOutcome {
            message: None,
            state: self.state,
        })
    }
}

/// `next_after` equivalent: the next representable f64 toward `toward`.
fn next_after(from: f64, toward: f64) -> f64 {
    if from == toward {
        return from;
    }
    if from.is_nan() || toward.is_nan() {
        return f64::NAN;
    }
    if from == 0.0 {
        if toward > 0.0 {
            return f64::from_bits(1);
        }
        return -f64::from_bits(1);
    }
    let bits = from.to_bits();
    let next_bits = if (toward > from) == (from > 0.0) {
        bits + 1
    } else {
        bits - 1
    };
    f64::from_bits(next_bits)
}

impl OdeSolver for RkSolver {
    fn mode(&self) -> RuntimeMode {
        self.mode
    }

    fn state(&self) -> OdeSolverState {
        self.state
    }

    fn step(&mut self) -> Result<StepOutcome, StepFailure> {
        self.step_impl()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scratch buffers an `rk_step` call needs: the stage matrix `k`, then
    /// `y_new`, `f_new`, and the two error/temp vectors. Named to keep
    /// `clippy::type_complexity` quiet without reshaping the tuple
    /// (frankenscipy-3qjah); same type, same order.
    type RkStepBuffers = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

    fn rk_scratch(n: usize, tableau: &ButcherTableau) -> RkStepBuffers {
        (
            vec![vec![0.0; n]; tableau.n_stages + 1],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
        )
    }

    /// `RK45_P` is written as exact rationals for auditability; this pins every
    /// entry to the decimal `scipy.integrate._ivp.rk.RK45.P` actually reports,
    /// so a typo in a numerator cannot slip through. Values captured from
    /// SciPy 1.17.1. frankenscipy-3m5ip.
    #[test]
    fn rk45_dense_output_matrix_matches_scipy() {
        let scipy: [[f64; 4]; 7] = [
            [
                1.0,
                -2.853_580_065_386_283_5,
                3.071_743_464_105_900_5,
                -1.127_017_565_386_283_5,
            ],
            [0.0, 0.0, 0.0, 0.0],
            [
                0.0,
                4.023_133_379_230_305,
                -6.249_321_565_289,
                2.675_424_484_351_598,
            ],
            [
                0.0,
                -3.732_401_961_588_504_2,
                10.068_970_589_843_675,
                -5.685_526_961_588_504,
            ],
            [
                0.0,
                2.554_803_830_184_942_3,
                -6.399_112_377_351_017,
                3.521_932_367_920_791_2,
            ],
            [
                0.0,
                -1.374_424_114_218_602_4,
                3.272_657_752_246_729,
                -1.767_281_257_075_745_5,
            ],
            [
                0.0,
                1.382_468_931_778_143_6,
                -3.764_937_863_556_287,
                2.382_468_931_778_144,
            ],
        ];
        for (s, (mine, theirs)) in RK45_P.iter().zip(scipy.iter()).enumerate() {
            for (j, (a, b)) in mine.iter().zip(theirs.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= f64::EPSILON * b.abs().max(1.0),
                    "RK45_P[{s}][{j}] = {a:?} but SciPy reports {b:?}"
                );
            }
        }
    }

    /// The quartic dense output must reproduce the step endpoints exactly:
    /// `x = 0` gives `y_old` and `x = 1` gives `y_new`. This is a property the
    /// interpolant satisfies by construction, so it catches an indexing or
    /// Horner-order slip without needing a SciPy oracle in-process.
    #[test]
    fn rk45_dense_output_reproduces_step_endpoints() {
        // y' = y with y(0) = 1, so the stage derivatives are non-trivial.
        let mut fun = |_t: f64, y: &[f64]| vec![y[0], -0.5 * y[1]];
        let y0 = [1.0, 2.0];
        let mut solver = RkSolver::new(
            &mut fun,
            RkSolverConfig {
                mode: RuntimeMode::Strict,
                t0: 0.0,
                y0: &y0,
                t_bound: 1.0,
                rtol: 1e-8,
                atol: ToleranceValue::Scalar(1e-10),
                max_step: f64::INFINITY,
                first_step: None,
                tableau: &RK45_TABLEAU,
            },
        )
        .expect("solver init");
        solver.step_with(&mut fun).expect("first step");

        let t_old = solver.t_old().expect("t_old after a step");
        let t_new = solver.t();
        let at_start = solver
            .dense_output_at(t_old)
            .expect("RK45 has dense output");
        let at_end = solver
            .dense_output_at(t_new)
            .expect("RK45 has dense output");

        for (got, want) in at_start.iter().zip(solver.y_old().expect("y_old")) {
            assert!(
                (got - want).abs() < 1e-13,
                "x=0 must give y_old: {got} vs {want}"
            );
        }
        for (got, want) in at_end.iter().zip(solver.y()) {
            assert!(
                (got - want).abs() < 1e-12,
                "x=1 must give y_new: {got} vs {want}"
            );
        }
    }

    /// Each method samples its OWN SciPy interpolant (RK23's cubic, RK45's quartic, DOP853's
    /// 7th-order polynomial over three extra stages), and DOP853 counts those stages in nfev
    /// exactly once per step, as SciPy's `dense_output()` does.
    #[test]
    fn dense_output_is_scipys_interpolant_for_every_rk_method() {
        // Pinned SciPy 1.17.1: `cls(lambda t, y: -y, 0, [1.0], 1.0, rtol=1e-6, atol=1e-9)`,
        // one `step()`, then `dense_output()` sampled at a half and a quarter of the step.
        // DOP853's dense_output() spends three evaluations (nfev 14 -> 17); RK23/RK45 none.
        let cases = [
            (
                "RK23",
                &RK23_TABLEAU,
                0.002_155_152_595_679_83,
                5,
                5,
                0.998_923_004_078_507_8,
                0.999_461_356_971_178_5,
            ),
            (
                "DOP853",
                &DOP853_TABLEAU,
                0.100_012_494_534_665_5,
                14,
                17,
                0.951_223_481_934_774_5,
                0.975_306_865_522_214_7,
            ),
            (
                "RK45",
                &RK45_TABLEAU,
                0.025_123_886_079_654_528,
                8,
                8,
                0.987_516_628_814_516_6,
                0.993_738_712_546_065_7,
            ),
        ];
        let mut fun = |_t: f64, y: &[f64]| vec![-y[0]];
        for (name, tableau, t_step, nfev_step, nfev_dense, mid, quarter) in cases {
            let mut solver = RkSolver::new(
                &mut fun,
                RkSolverConfig {
                    mode: RuntimeMode::Strict,
                    t0: 0.0,
                    y0: &[1.0],
                    t_bound: 1.0,
                    rtol: 1e-6,
                    atol: ToleranceValue::Scalar(1e-9),
                    max_step: f64::INFINITY,
                    first_step: None,
                    tableau,
                },
            )
            .expect("solver init");
            solver.step_with(&mut fun).expect("step");
            assert!((solver.t() - t_step).abs() <= 1e-15 * t_step, "{name}: t");
            assert_eq!(solver.nfev(), nfev_step, "{name}: nfev after the step");
            if name == "DOP853" {
                assert!(
                    solver.dense_output_at(0.5 * t_step).is_none(),
                    "DOP853 must not sample an interpolant it has not built"
                );
            }
            solver.prepare_dense_output(&mut fun).expect("dense output");
            solver.prepare_dense_output(&mut fun).expect("idempotent");
            assert_eq!(
                solver.nfev(),
                nfev_dense,
                "{name}: nfev after dense_output()"
            );
            for (x, expected) in [(0.5, mid), (0.25, quarter)] {
                let y = solver
                    .dense_output_at(x * solver.t())
                    .expect("dense output")[0];
                assert!(
                    (y - expected).abs() <= 1e-14 * expected,
                    "{name}: y({x}·h) = {y:e}, SciPy {expected:e}"
                );
            }
        }
    }

    #[test]
    fn dop853_controls_local_error_independently_of_time_units() {
        // A single step over one lifetime misses exp(-1) by about 3e-8.
        // The embedded estimate must reject it at each scale.
        for rate in [1.0, 1e180, 1e-180] {
            let end = 1.0 / rate;
            let mut calls = 0;
            let result = crate::solve_ivp(
                &mut |_, y| {
                    calls += 1;
                    assert!(calls < 500, "excessive retries for rate {rate:e}");
                    vec![-rate * y[0]]
                },
                &crate::SolveIvpOptions {
                    method: crate::SolverKind::Dop853,
                    t_span: (0.0, end),
                    y0: &[1.0],
                    first_step: Some(end),
                    rtol: 1e-12,
                    atol: ToleranceValue::Scalar(1e-14),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(result.success && result.t.len() > 2, "rate {rate:e}");
            assert_eq!(result.t.last(), Some(&end));
            assert!((result.y.last().unwrap()[0] - (-1.0_f64).exp()).abs() < 1e-12);
        }
    }

    // br-szq1n.1: a tableau may only claim FSAL if its last stage row IS the B weights
    // (so the last stage is evaluated at (t + h, y_new)).
    #[test]
    fn tableau_fsal_flag_matches_last_row_equal_to_b() {
        for (name, tableau) in [
            ("RK23", &RK23_TABLEAU),
            ("RK45", &RK45_TABLEAU),
            ("DOP853", &DOP853_TABLEAU),
        ] {
            let last = tableau.a[tableau.n_stages - 1];
            let row_is_b =
                tableau.b.iter().enumerate().all(|(j, &b_j)| {
                    last.get(j).copied().unwrap_or(0.0).to_bits() == b_j.to_bits()
                });
            assert_eq!(
                tableau.fsal, row_is_b,
                "{name}: fsal flag disagrees with A[last] == B"
            );
        }
    }

    /// Fixed-step DOP853 on y' = -y cos t (exact exp(-sin t)) over [0, 8], carrying
    /// f_new into the next step exactly as the adaptive solver does.
    fn dop853_fixed_step_error(h: f64) -> f64 {
        let mut fun = |t: f64, y: &[f64]| vec![-y[0] * t.cos()];
        let (mut k, mut y_new, mut f_new, mut dy, mut y_stage) = rk_scratch(1, &DOP853_TABLEAU);
        let (mut t, mut y) = (0.0_f64, vec![1.0_f64]);
        let mut f = fun(t, &y);
        let steps = (8.0 / h).round() as usize;
        for _ in 0..steps {
            rk_step(
                &mut fun,
                t,
                &y,
                &f,
                h,
                &DOP853_TABLEAU,
                &mut k,
                &mut y_new,
                &mut f_new,
                &mut dy,
                &mut y_stage,
            )
            .expect("dop853 step");
            t += h;
            y.copy_from_slice(&y_new);
            f.copy_from_slice(&f_new);
        }
        (y[0] - (-t.sin()).exp()).abs()
    }

    // br-szq1n.1 negative case: reusing the non-FSAL stage k[11] as f(t + h, y_new)
    // degraded DOP853 far below 8th order. Reference ratios (numpy port of the same
    // loop with SciPy's coefficients): correct 256 / 357, buggy 263 / 24; error at
    // h = 0.2 correct 2.3e-12, buggy 7.1e-9.
    #[test]
    fn dop853_is_eighth_order_with_fixed_steps() {
        let errs: Vec<f64> = [0.8, 0.4, 0.2]
            .iter()
            .map(|&h| dop853_fixed_step_error(h))
            .collect();
        for pair in errs.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(
                ratio >= 2f64.powf(7.5),
                "DOP853 error ratio per halving {ratio:.1} < 2^7.5 (errors {errs:?})"
            );
        }
        assert!(errs[2] < 1.0e-10, "DOP853 error at h=0.2 is {:e}", errs[2]);
    }

    #[test]
    fn rk_step_single_euler_like() {
        // Trivial test: single stage with A=[], B=[1], C=[0] would be Euler
        // But we test with the actual RK45 tableau on a simple system
        let n = 1;
        let (mut k, mut y_new, mut f_new, mut dy, mut y_stage) = rk_scratch(n, &RK45_TABLEAU);
        rk_step(
            &mut |_t, y| vec![-0.5 * y[0]],
            0.0,
            &[2.0],
            &[-1.0], // f(0, 2) = -1
            0.1,
            &RK45_TABLEAU,
            &mut k,
            &mut y_new,
            &mut f_new,
            &mut dy,
            &mut y_stage,
        )
        .expect("rk step");
        // y_new should be close to 2 * exp(-0.5 * 0.1) ≈ 1.90245
        assert!(
            (y_new[0] - 2.0 * (-0.05_f64).exp()).abs() < 1e-6,
            "RK45 step should be accurate for exp decay, got {}",
            y_new[0]
        );
    }

    #[test]
    fn rk23_step_exponential() {
        let n = 1;
        let (mut k, mut y_new, mut f_new, mut dy, mut y_stage) = rk_scratch(n, &RK23_TABLEAU);
        rk_step(
            &mut |_t, y| vec![-0.5 * y[0]],
            0.0,
            &[2.0],
            &[-1.0],
            0.1,
            &RK23_TABLEAU,
            &mut k,
            &mut y_new,
            &mut f_new,
            &mut dy,
            &mut y_stage,
        )
        .expect("rk step");
        // RK23 is order 3, so the error should be O(h^4) ≈ 1e-4
        assert!(
            (y_new[0] - 2.0 * (-0.05_f64).exp()).abs() < 1e-4,
            "RK23 step should be reasonably accurate, got {}",
            y_new[0]
        );
    }

    #[test]
    fn rk_step_rejects_wrong_size_stage_rhs() {
        let n = 1;
        let (mut k, mut y_new, mut f_new, mut dy, mut y_stage) = rk_scratch(n, &RK45_TABLEAU);
        let err = rk_step(
            &mut |_t, _y| Vec::new(),
            0.0,
            &[2.0],
            &[-1.0],
            0.1,
            &RK45_TABLEAU,
            &mut k,
            &mut y_new,
            &mut f_new,
            &mut dy,
            &mut y_stage,
        )
        .expect_err("wrong-size stage derivative");
        assert_eq!(
            err,
            StepFailure::RuntimeError(RHS_WRONG_SHAPE_RUNTIME_ERROR)
        );
    }

    #[test]
    fn solver_exponential_decay() {
        // y' = -y, y(0) = 1, integrate to t=1
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![-y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver = RkSolver::new(&mut fun, config).expect("solver creation should succeed");
        assert_eq!(solver.state(), OdeSolverState::Running);

        let mut steps = 0;
        while solver.state() == OdeSolverState::Running {
            solver
                .step_with(&mut |_t, y| vec![-y[0]])
                .expect("step should succeed");
            steps += 1;
            assert!(steps <= 1000, "too many steps");
        }

        assert_eq!(solver.state(), OdeSolverState::Finished);
        let expected = (-1.0_f64).exp();
        assert!(
            (solver.y()[0] - expected).abs() < 1e-6,
            "y(1) should be close to e^-1 ≈ {expected}, got {}",
            solver.y()[0]
        );
    }

    #[test]
    fn solver_rejects_nan_max_step() {
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![-y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::NAN,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let result = RkSolver::new(&mut fun, config);
        assert!(matches!(
            result,
            Err(IntegrateValidationError::NonFiniteMaxStep)
        ));
    }

    #[test]
    fn solver_two_component_system() {
        // y' = [y[1], -y[0]] (simple harmonic oscillator)
        // y(0) = [1, 0], exact: y(t) = [cos(t), -sin(t)]
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![y[1], -y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0, 0.0],
            t_bound: std::f64::consts::PI,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver = RkSolver::new(&mut fun, config).expect("solver creation should succeed");

        let mut steps = 0;
        while solver.state() == OdeSolverState::Running {
            solver
                .step_with(&mut |_t, y| vec![y[1], -y[0]])
                .expect("step should succeed");
            steps += 1;
            assert!(steps <= 1000, "too many steps");
        }

        // At t=pi: y ≈ [-1, 0]
        assert!(
            (solver.y()[0] - (-1.0)).abs() < 1e-6,
            "y[0](pi) should be close to -1, got {}",
            solver.y()[0]
        );
        assert!(
            solver.y()[1].abs() < 1e-5,
            "y[1](pi) should be close to 0, got {}",
            solver.y()[1]
        );
    }

    #[test]
    fn solver_empty_system() {
        let mut fun = |_t: f64, _y: &[f64]| -> Vec<f64> { vec![] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[],
            t_bound: 1.0,
            rtol: 1e-3,
            atol: ToleranceValue::Scalar(1e-6),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver = RkSolver::new(&mut fun, config).expect("solver creation should succeed");
        let outcome = solver
            .step_with(&mut |_t, _y| vec![])
            .expect("step should succeed");
        assert_eq!(outcome.state, OdeSolverState::Finished);
    }

    #[test]
    fn solver_with_first_step() {
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![-y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-6,
            atol: ToleranceValue::Scalar(1e-8),
            max_step: f64::INFINITY,
            first_step: Some(0.01),
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let solver = RkSolver::new(&mut fun, config).expect("solver creation should succeed");
        assert_eq!(solver.state(), OdeSolverState::Running);
    }

    #[test]
    fn rejected_final_rk_step_below_minimum_terminates() {
        for tableau in [&RK23_TABLEAU, &RK45_TABLEAU, &DOP853_TABLEAU] {
            for t_bound in [1.0_f64.next_up(), 1.0_f64.next_down()] {
                for rejected_derivative in [f64::NAN, f64::INFINITY, 1e100] {
                    let config = || RkSolverConfig {
                        t0: 1.0,
                        y0: &[1.0],
                        t_bound,
                        rtol: 1e-10,
                        atol: ToleranceValue::Scalar(1e-12),
                        max_step: f64::INFINITY,
                        first_step: Some((t_bound - 1.0).abs()),
                        mode: RuntimeMode::Strict,
                        tableau,
                    };
                    let expected_nfev = 1 + evals_per_step(tableau);
                    let make_rhs = || {
                        let mut calls = 0;
                        move |t: f64, _y: &[f64]| {
                            calls += 1;
                            // Fail promptly on the old non-progress loop instead of
                            // hanging the test process on its repeated final trial.
                            assert!(calls <= expected_nfev, "repeated rejected final step");
                            vec![if t == 1.0 { 0.0 } else { rejected_derivative }]
                        }
                    };
                    let mut rhs = make_rhs();
                    let mut solver = RkSolver::new(&mut rhs, config()).unwrap();
                    assert_eq!(
                        solver.step_with(&mut rhs),
                        Err(StepFailure::StepSizeTooSmall)
                    );
                    assert_eq!(solver.state(), OdeSolverState::Failed);
                    assert_eq!(solver.t(), 1.0);
                    assert_eq!(solver.y(), &[1.0]);
                    assert_eq!(solver.nfev(), expected_nfev);

                    let mut owned = RkSolver::new_owned(make_rhs(), config()).unwrap();
                    assert_eq!(owned.step(), Err(StepFailure::StepSizeTooSmall));
                    assert_eq!(owned.state(), OdeSolverState::Failed);
                    assert_eq!(owned.t(), 1.0);
                    assert_eq!(owned.y(), &[1.0]);
                    assert_eq!(owned.nfev(), expected_nfev);
                }
            }
        }
    }

    #[test]
    fn final_rk_step_below_minimum_still_succeeds_when_accurate() {
        for tableau in [&RK23_TABLEAU, &RK45_TABLEAU, &DOP853_TABLEAU] {
            for t_bound in [1.0_f64.next_up(), 1.0_f64.next_down()] {
                let config = || RkSolverConfig {
                    t0: 1.0,
                    y0: &[1.0],
                    t_bound,
                    rtol: 1e-6,
                    atol: ToleranceValue::Scalar(1e-8),
                    max_step: f64::INFINITY,
                    first_step: Some((t_bound - 1.0).abs()),
                    mode: RuntimeMode::Strict,
                    tableau,
                };
                let mut rhs = |_t: f64, _y: &[f64]| vec![0.0];
                let mut solver = RkSolver::new(&mut rhs, config()).unwrap();
                assert_eq!(
                    solver.step_with(&mut rhs).unwrap().state,
                    OdeSolverState::Finished
                );
                assert_eq!(solver.t(), t_bound);
                assert_eq!(solver.y(), &[1.0]);

                let mut owned = RkSolver::new_owned(rhs, config()).unwrap();
                assert_eq!(owned.step().unwrap().state, OdeSolverState::Finished);
                assert_eq!(owned.t(), t_bound);
                assert_eq!(owned.y(), &[1.0]);
            }
        }
    }

    #[test]
    fn rk_initial_step_below_minimum_is_raised_before_retry_loop() {
        for tableau in [&RK23_TABLEAU, &RK45_TABLEAU, &DOP853_TABLEAU] {
            for t_bound in [0.0, 2.0] {
                let spacing = if t_bound > 1.0 {
                    1.0_f64.next_up() - 1.0
                } else {
                    1.0 - 1.0_f64.next_down()
                };
                let config = || RkSolverConfig {
                    t0: 1.0,
                    y0: &[1.0],
                    t_bound,
                    rtol: 1e-6,
                    atol: ToleranceValue::Scalar(1e-8),
                    max_step: f64::INFINITY,
                    first_step: Some(spacing),
                    mode: RuntimeMode::Strict,
                    tableau,
                };
                let expected_t = 1.0 + (t_bound - 1.0).signum() * 10.0 * spacing;
                let mut rhs = |_t: f64, _y: &[f64]| vec![0.0];
                let mut solver = RkSolver::new(&mut rhs, config()).unwrap();
                assert_eq!(
                    solver.step_with(&mut rhs).unwrap().state,
                    OdeSolverState::Running
                );
                assert_eq!(solver.t(), expected_t);

                let mut owned = RkSolver::new_owned(rhs, config()).unwrap();
                assert_eq!(owned.step().unwrap().state, OdeSolverState::Running);
                assert_eq!(owned.t(), expected_t);
            }
        }
    }

    #[test]
    fn solver_with_first_step_hardened_rejects_non_finite_f0() {
        let mut fun = |_t: f64, _y: &[f64]| -> Vec<f64> { vec![f64::NAN] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-6,
            atol: ToleranceValue::Scalar(1e-8),
            max_step: f64::INFINITY,
            first_step: Some(0.01),
            mode: RuntimeMode::Hardened,
            tableau: &RK45_TABLEAU,
        };
        let err = match RkSolver::new(&mut fun, config) {
            Ok(_) => panic!("non-finite f0 should fail"),
            Err(err) => err,
        };
        assert_eq!(err, IntegrateValidationError::NonFiniteF0);
    }

    #[test]
    fn solver_rk23_exponential() {
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![-y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-6,
            atol: ToleranceValue::Scalar(1e-8),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK23_TABLEAU,
        };
        let mut solver = RkSolver::new(&mut fun, config).expect("solver creation should succeed");

        let mut steps = 0;
        while solver.state() == OdeSolverState::Running {
            solver
                .step_with(&mut |_t, y| vec![-y[0]])
                .expect("step should succeed");
            steps += 1;
            assert!(steps <= 5000, "too many steps");
        }

        let expected = (-1.0_f64).exp();
        assert!(
            (solver.y()[0] - expected).abs() < 1e-4,
            "RK23: y(1) should be close to e^-1 ≈ {expected}, got {}",
            solver.y()[0]
        );
    }

    #[test]
    fn next_after_basic() {
        let x = next_after(1.0, 2.0);
        assert!(x > 1.0);
        assert!(x < 1.0 + 1e-15);
        let y = next_after(1.0, 0.0);
        assert!(y < 1.0);
    }

    #[test]
    fn solver_rk45_fsal_efficiency() {
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-3,
            atol: ToleranceValue::Scalar(1e-6),
            max_step: f64::INFINITY,
            first_step: Some(0.1), // Fix step size to make nfev predictable
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver = RkSolver::new(&mut fun, config).expect("solver creation");

        let mut steps = 0;
        while solver.state() == OdeSolverState::Running {
            solver.step_with(&mut |_t, y| vec![y[0]]).unwrap();
            steps += 1;
        }

        // RK45 has 6 stages. Without FSAL, each step would take 7 evaluations (6 stages + 1 final).
        // With FSAL, each step takes 6 evaluations (the 7th is reused as the 1st of the next).
        // Total nfev should be: 1 (initial) + 6 * steps.
        let expected_nfev = 1 + 6 * steps;
        assert_eq!(
            solver.nfev(),
            expected_nfev,
            "FSAL: expected {expected_nfev} evaluations for {steps} steps, got {}",
            solver.nfev()
        );
    }

    #[test]
    fn odesolver_step_trait_method_works() {
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver: Box<dyn OdeSolver> =
            Box::new(RkSolver::new_owned(|_t, y| vec![-y[0]], config).expect("solver creation"));

        assert_eq!(solver.state(), OdeSolverState::Running);

        let mut steps = 0;
        while solver.state() == OdeSolverState::Running {
            solver.step().expect("trait step should succeed");
            steps += 1;
            assert!(steps <= 1000, "too many steps");
        }

        assert_eq!(solver.state(), OdeSolverState::Finished);
    }

    #[test]
    fn odesolver_step_exponential_decay_accuracy() {
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver = RkSolver::new_owned(|_t, y| vec![-y[0]], config).expect("solver creation");

        while solver.state() == OdeSolverState::Running {
            solver.step().expect("step should succeed");
        }

        let expected = (-1.0_f64).exp();
        assert!(
            (solver.y()[0] - expected).abs() < 1e-6,
            "OdeSolver::step: y(1) should be close to e^-1 ≈ {expected}, got {}",
            solver.y()[0]
        );
    }

    #[test]
    fn ref_created_solver_requires_step_with() {
        // Solvers created with new() must use step_with() instead of step()
        let mut fun = |_t: f64, y: &[f64]| -> Vec<f64> { vec![-y[0]] };
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let mut solver = RkSolver::new(&mut fun, config).expect("solver creation");

        // can_step() should return false for ref-created solvers
        assert!(!solver.can_step());

        // step() returns NotYetImplemented - use step_with() instead
        let result = solver.step();
        assert!(matches!(result, Err(StepFailure::NotYetImplemented(_))));

        // step_with() works correctly
        let step_result = solver.step_with(&mut fun);
        assert!(step_result.is_ok());
    }

    #[test]
    fn owned_solver_supports_step() {
        let config = RkSolverConfig {
            t0: 0.0,
            y0: &[1.0],
            t_bound: 1.0,
            rtol: 1e-8,
            atol: ToleranceValue::Scalar(1e-10),
            max_step: f64::INFINITY,
            first_step: None,
            mode: RuntimeMode::Strict,
            tableau: &RK45_TABLEAU,
        };
        let solver = RkSolver::new_owned(|_t, y| vec![-y[0]], config).expect("solver creation");

        // can_step() should return true for owned solvers
        assert!(solver.can_step());
    }
}
