//! Out-of-tree downstream consumer smoke test for FrankenSciPy.
//!
//! Exercises every runnable Rust code block from `README.md` plus every row of
//! the SciPy-to-FrankenSciPy migration table with default `RUSTFLAGS` and
//! without the workspace's `.cargo/config.toml`.

fn check_out_of_tree_isa_contract() {
    let avx2_enabled = cfg!(target_feature = "avx2");
    let fma_enabled = cfg!(target_feature = "fma");
    println!(
        "[downstream-consumer] arch={} target_features: avx2={} fma={}",
        std::env::consts::ARCH,
        avx2_enabled,
        fma_enabled
    );
    if std::env::var("FSCI_ASSERT_NO_AVX2").as_deref() == Ok("1") && avx2_enabled {
        panic!(
            "target_feature=avx2 is enabled; consumer appears to have inherited repo .cargo/config.toml or non-default RUSTFLAGS"
        );
    }
}

fn readme_block_01_casp_solve() {
    use fsci_linalg::{SolveOptions, solve_with_casp};
    use fsci_runtime::{RuntimeMode, SolverPortfolio};

    let a = vec![
        vec![4.0, 1.0, 0.0],
        vec![1.0, 3.0, 1.0],
        vec![0.0, 1.0, 2.0],
    ];
    let b = vec![1.0, 2.0, 3.0];

    let mut portfolio = SolverPortfolio::new(RuntimeMode::Strict, 64);
    let result = solve_with_casp(&a, &b, SolveOptions::default(), &mut portfolio).expect("solve");
    assert_eq!(result.x.len(), 3);
    assert!(result.certificate.is_some());
    assert!(portfolio.evidence_len() >= 1);
    println!("[block-01] casp solve x = {:?}", result.x);
}

fn readme_block_02_distributions() {
    use fsci_stats::{BetaDist, ChiSquared, ContinuousDistribution};

    let beta = BetaDist::new(2.0, 5.0);
    assert!(beta.entropy().is_finite());
    assert!(beta.skewness().is_finite());
    assert!(beta.kurtosis().is_finite());

    let chi2 = ChiSquared::new(4.0);
    assert!(chi2.entropy().is_finite());
    assert!(chi2.ppf(0.95) > 9.0);
    println!("[block-02] Beta(2,5) entropy={:.6}, Chi2(4) ppf(0.95)={:.6}", beta.entropy(), chi2.ppf(0.95));
}

fn readme_block_03_solve_ivp_lsoda() {
    use fsci_integrate::{SolveIvpOptions, SolverKind, solve_ivp};

    let mut f = |_t: f64, y: &[f64]| -> Vec<f64> {
        let (y0, y1, y2) = (y[0], y[1], y[2]);
        vec![
            -0.04 * y0 + 1.0e4 * y1 * y2,
            0.04 * y0 - 1.0e4 * y1 * y2 - 3.0e7 * y1 * y1,
            3.0e7 * y1 * y1,
        ]
    };

    let y0 = [1.0, 0.0, 0.0];
    let options = SolveIvpOptions {
        t_span: (0.0, 4.0e10),
        y0: &y0,
        method: SolverKind::Lsoda,
        t_eval: None,
        dense_output: false,
        events: None,
        ..Default::default()
    };

    let sol = solve_ivp(&mut f, &options).expect("solve_ivp");
    assert!(!sol.t.is_empty());
    println!("[block-03] solve_ivp lsoda steps={}", sol.t.len());
}

fn readme_block_04_odeint_full_output() {
    use fsci_integrate::{OdeintOptions, odeint_full_output};

    let output = odeint_full_output(
        &mut |y, _t| vec![-y[0]],
        &[1.0],
        &[0.0, 0.1, 1.0],
        &OdeintOptions {
            mxordn: 4,
            mxords: 2,
            ..Default::default()
        },
    )
    .expect("LSODA integration");
    assert_eq!(output.y.len(), 3);
    assert!((output.y[2][0] - (-1.0_f64).exp()).abs() < 1e-5);
    println!("[block-04] odeint y(1.0)={:.6}", output.y[2][0]);
}

fn readme_block_05_carlson_elliptic() {
    use fsci_special::{elliprc, elliprd, elliprf, elliprg, elliprj};

    let vals = [
        elliprc(0.5, 1.0),
        elliprf(0.5, 1.0, 2.0),
        elliprd(0.5, 1.0, 2.0),
        elliprg(0.5, 1.0, 2.0),
        elliprj(1.0, 2.0, 3.0, 4.0),
    ];
    assert!(vals.iter().all(|v| v.is_finite() && *v > 0.0));
    println!("[block-05] carlson elliptic rf={:.10}", vals[1]);
}

fn readme_block_06_mvn_cdf() -> Result<(), fsci_stats::StatsError> {
    use fsci_stats::{MultivariateNormal, MultivariateNormalCdfOptions};

    let normal = MultivariateNormal::new(&[0.0, 0.0], &[vec![1.0, 0.6], vec![0.6, 1.0]])?;
    let probability = normal.cdf(&[0.5, 1.0])?;
    let estimate = normal.cdf_between_with_options(
        &[-1.0, -2.0],
        &[0.5, 1.0],
        MultivariateNormalCdfOptions {
            max_points: 16_384,
            abs_tol: 1e-6,
            seed: 42,
            ..Default::default()
        },
    )?;
    assert!((0.0..=1.0).contains(&probability));
    assert!((0.0..=1.0).contains(&estimate.value));
    println!("[block-06] mvn cdf={:.6}, rect={:.6}", probability, estimate.value);
    Ok(())
}

fn readme_block_07_mvt_cdf() -> Result<(), fsci_stats::StatsError> {
    use fsci_stats::{MultivariateT, MultivariateTCdfOptions};

    let distribution = MultivariateT::new(&[0.0, 0.0], &[vec![1.0, 0.6], vec![0.6, 1.0]], 5.0)?;
    let probability = distribution.cdf(&[0.5, -1.25])?;
    let rectangle = distribution.cdf_between(&[-1.0, -2.0], &[0.5, 1.0])?;
    let estimate = distribution.cdf_with_options(
        &[0.5, -1.25],
        MultivariateTCdfOptions {
            max_points: 16_384,
            abs_tol: 1e-6,
            seed: 42,
            ..Default::default()
        },
    )?;
    assert!((0.0..=1.0).contains(&probability));
    assert!((0.0..=1.0).contains(&rectangle));
    assert!((0.0..=1.0).contains(&estimate.value));
    println!("[block-07] mvt cdf={:.6}, rect={:.6}", probability, rectangle);
    Ok(())
}

fn readme_block_08_mvt_psd() -> Result<(), fsci_stats::StatsError> {
    use fsci_stats::{Covariance, MultivariateT};

    let shape = Covariance::from_psd(&[vec![1.0, 1.0], vec![1.0, 1.0]])
        .expect("positive-semidefinite shape");
    let distribution = MultivariateT::from_covariance(&[0.0, 0.0], &shape, 1.0)?;
    assert_eq!(distribution.rank(), 1);
    let rectangle = distribution.cdf_between(&[-1.0, -1.0], &[1.0, 1.0])?;
    assert!((rectangle - 0.5).abs() < 1e-12);
    println!("[block-08] rank-1 mvt rect={:.12}", rectangle);
    Ok(())
}

fn readme_block_09_sparse_cg() {
    use fsci_sparse::{CsrMatrix, IterativeSolveOptions, Shape2D, cg};

    let data = vec![
        2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0,
    ];
    let indices = vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4];
    let indptr = vec![0, 2, 5, 8, 11, 13];
    let a = CsrMatrix::from_components(Shape2D::new(5, 5), data, indices, indptr, true)
        .expect("CSR build");
    let b = vec![1.0, 0.0, 0.0, 0.0, 1.0];

    let mut opts = IterativeSolveOptions::default();
    opts.max_iter = Some(100);
    opts.tol = 1e-10;

    let result = cg(&a, &b, None, opts).expect("cg");
    assert!(result.converged);
    println!("[block-09] sparse cg iters={} resid={:.3e}", result.iterations, result.residual_norm);
}

fn readme_block_10_butter_filtfilt() {
    use fsci_signal::{FilterType, butter, filtfilt};

    let fs = 1_000.0;
    let nyq = fs / 2.0;
    let band = [50.0 / nyq, 200.0 / nyq];
    let coeffs = butter(4, &band, FilterType::Bandpass).expect("design");

    let n: usize = 2048;
    let mut x = vec![0.0_f64; n];
    for (i, xi) in x.iter_mut().enumerate() {
        let t = i as f64 / fs;
        *xi = (2.0 * std::f64::consts::PI * 100.0 * t).sin();
    }

    let y = filtfilt(&coeffs.b, &coeffs.a, &x).expect("filtfilt");
    assert_eq!(y.len(), n);
    println!("[block-10] butter+filtfilt len={}", y.len());
}

fn readme_block_11_state_space_mimo() -> Result<(), fsci_signal::SignalError> {
    use fsci_signal::{RuntimeMode, StateSpaceMimo};

    let system = StateSpaceMimo::new(
        vec![vec![-1.0, 0.0], vec![0.0, -2.0]],
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        vec![vec![1.0, 1.0]],
        vec![vec![0.0, 0.0]],
    )?;
    let times: Vec<f64> = (0..101).map(|i| f64::from(i) * 0.02).collect();
    let inputs = vec![vec![1.0, -0.5]; times.len()];
    let response = system.lsim(Some(&inputs), &times, None, false, RuntimeMode::Strict)?;
    let discrete = system.to_discrete(0.02, "zoh", None, RuntimeMode::Strict)?;
    let sampled = discrete.dlsim(&inputs, None, None, RuntimeMode::Strict)?;
    assert_eq!(response.y.len(), times.len());
    assert_eq!(sampled.x.len(), times.len());
    println!("[block-11] mimo lsim/dlsim steps={}", sampled.x.len());
    Ok(())
}

fn readme_block_12_fft_roundtrip() {
    use fsci_fft::{FftOptions, irfft, rfft};

    let signal: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.01).sin()).collect();
    let opts = FftOptions::default();

    let spectrum = rfft(&signal, &opts).expect("rfft");
    let reconstructed = irfft(&spectrum, Some(signal.len()), &opts).expect("irfft");
    let max_err = signal
        .iter()
        .zip(&reconstructed)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-12);
    println!("[block-12] rfft/irfft max_err={:.3e}", max_err);
}

fn readme_block_13_kdtree() {
    use fsci_spatial::KDTree;

    let points = vec![
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![0.0, 1.0],
        vec![1.0, 1.0],
        vec![0.5, 0.5],
    ];
    let tree = KDTree::new(&points).expect("build");
    let (idx, dist) = tree.query(&[0.6, 0.4]).expect("query");
    assert_eq!(idx, 4);
    assert!(dist < 0.2);
    println!("[block-13] kdtree nearest idx={} dist={:.4}", idx, dist);
}

fn readme_block_14_welch_bootstrap() {
    use fsci_stats::{bootstrap_ci, ttest_ind_welch};

    let a = vec![5.1, 5.3, 5.0, 4.9, 5.2, 5.4, 5.1];
    let b = vec![4.8, 4.7, 4.9, 5.0, 4.8, 4.6, 4.9];

    let t = ttest_ind_welch(&a, &b);
    let stat = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let (ci_low, ci_high) = bootstrap_ci(&a, stat, 999, 0.95, 42);
    assert!(t.pvalue < 0.05);
    assert!(ci_low < ci_high);
    println!("[block-14] welch t={:.4} p={:.4} ci=[{:.4}, {:.4}]", t.statistic, t.pvalue, ci_low, ci_high);
}

fn readme_block_15_gaussian_kde() -> Result<(), fsci_stats::StatsError> {
    use fsci_stats::{GaussianKde, KdeBandwidth};

    let data = [-2.0, -0.5, 0.3, 1.2, 2.1];
    let weights = [1.0, 2.0, 0.5, 3.0, 1.0];
    let kde = GaussianKde::try_new(&data, Some(&weights), KdeBandwidth::Silverman)?;
    assert!(kde.effective_sample_size() > 0.0);
    assert!(kde.integrate_box_1d(-1.0, 1.0) > 0.0);
    assert!(kde.logpdf(100.0).is_finite());
    assert!(kde.integrate_gaussian(0.0, 1.0)? > 0.0);
    println!("[block-15] gaussian_kde neff={:.4}", kde.effective_sample_size());
    Ok(())
}

fn readme_block_16_sobol() {
    use fsci_stats::qmc::SobolSampler;

    let sobol = SobolSampler::with_digital_shift(2, 7).expect("build");
    assert_eq!(sobol.next_index(), 0);
    println!("[block-16] sobol start_idx={}", sobol.next_index());
}

fn readme_block_17_differential_evolution() {
    use fsci_opt::{DeStrategy, DifferentialEvolutionOptions, differential_evolution};

    let population = vec![
        vec![-4.0, -3.0],
        vec![-2.0, 3.0],
        vec![0.0, -4.0],
        vec![2.0, 1.0],
        vec![4.0, 4.0],
        vec![1.0, -2.0],
    ];
    let result = differential_evolution(
        |x| (x[0] - 0.75).powi(2) + (x[1] + 0.2).powi(2),
        &[(-5.0, 5.0); 2],
        DifferentialEvolutionOptions {
            strategy: DeStrategy::RandToBest1Exp,
            mutation_dither: Some((0.5, 1.0)),
            initial_population: Some(population),
            x0: Some(vec![1.0, -0.5]),
            seed: Some(42),
            maxiter: 500,
            atol: 1e-12,
            ..Default::default()
        },
    )
    .expect("valid differential-evolution inputs");
    assert!(result.success);
    println!("[block-17] de x={:?}", result.x);
}

fn readme_block_18_lsq_linear() -> Result<(), Box<dyn std::error::Error>> {
    use fsci_opt::{LeastSquaresMatrix, LinearLeastSquaresOptions, lsq_linear_with_options};
    use fsci_sparse::{CsrMatrix, Shape2D};

    let matrix = LeastSquaresMatrix::from_sparse(CsrMatrix::from_components(
        Shape2D::new(3, 2),
        vec![1.0, 1.0, 1.0, 1.0],
        vec![0, 1, 0, 1],
        vec![0, 1, 2, 4],
        true,
    )?)?;
    let fit = lsq_linear_with_options(
        &matrix,
        &[2.0, -1.0, 1.0],
        &[0.0, 0.0],
        &[1.0, 1.0],
        LinearLeastSquaresOptions::default(),
    )?;
    assert!(fit.success, "{}", fit.message);
    println!("[block-18] lsq_linear x={:?}", fit.x);
    Ok(())
}

fn readme_block_19_sparse_least_squares() {
    use fsci_opt::{JacobianSparsity, LeastSquaresOptions, least_squares};

    let sparsity = JacobianSparsity::from_rows(vec![vec![0], vec![1], vec![2]], 3)
        .expect("valid dependency pattern");
    assert_eq!(sparsity.color_count(), 1);

    let result = least_squares(
        |x| vec![x[0] * x[0] - 1.0, x[1] * x[1] - 4.0, x[2] * x[2] - 9.0],
        &[0.5, 1.0, 1.5],
        LeastSquaresOptions {
            jac_sparsity: Some(sparsity),
            ..Default::default()
        },
    )
    .expect("fit");
    assert!(result.success);
    assert!(result.jac.as_sparse().is_some());
    println!("[block-19] sparse least_squares x={:?}", result.x);
}

fn readme_block_20_iirdesign() -> Result<(), fsci_signal::SignalError> {
    use fsci_signal::{IirFamily, iirdesign};

    let bandpass = iirdesign([0.2, 0.5], [0.1, 0.6], 1.0, 40.0, IirFamily::Elliptic)?;
    assert!(!bandpass.b.is_empty() && !bandpass.a.is_empty());
    println!("[block-20] iirdesign b_len={} a_len={}", bandpass.b.len(), bandpass.a.len());
    Ok(())
}

fn readme_block_21_solve_with_audit() -> Result<(), fsci_linalg::LinalgError> {
    use fsci_linalg::{SolveOptions, solve_with_audit};
    use fsci_runtime::{AuditLedger, RuntimeMode, SolverPortfolio};

    let a = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
    let b = vec![1.0, 2.0];
    let ledger = AuditLedger::shared();
    let mut portfolio = SolverPortfolio::new(RuntimeMode::Hardened, 64);

    let result = solve_with_audit(&a, &b, SolveOptions::default(), &mut portfolio, &ledger)?;
    let entries = ledger.lock().expect("ledger poisoned").entries().to_vec();
    assert_eq!(result.x.len(), 2);
    assert!(!entries.is_empty());
    println!("[block-21] solve_with_audit entries={}", entries.len());
    Ok(())
}

fn migration_table_rows() {
    use fsci_fft::FftOptions;
    use fsci_integrate::{QuadOptions, SolveIvpOptions, SolverKind};
    use fsci_linalg::{DecompOptions, LstsqOptions, SolveOptions};
    use fsci_opt::{MinimizeOptions, RootOptions};
    use fsci_runtime::RuntimeMode;
    use fsci_signal::FilterType;
    use fsci_sparse::{CsrMatrix, IterativeSolveOptions, Shape2D};
    use fsci_special::{SpecialTensor, elliprf, gammaln_scalar};
    use fsci_stats::{ContinuousDistribution, Normal};

    let a = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
    let b = vec![1.0, 2.0];

    // Row 1: scipy.linalg.solve
    let s = fsci_linalg::solve(&a, &b, SolveOptions::default()).expect("solve");
    assert_eq!(s.x.len(), 2);

    // Row 2: scipy.linalg.lstsq
    let ls = fsci_linalg::lstsq(&a, &b, LstsqOptions::default()).expect("lstsq");
    assert_eq!(ls.x.len(), 2);

    // Row 3: scipy.linalg.eigh
    let eig = fsci_linalg::eigh(&a, DecompOptions::default()).expect("eigh");
    assert_eq!(eig.eigenvalues.len(), 2);

    // Row 4: scipy.linalg.expm
    let ex = fsci_linalg::expm(&a, DecompOptions::default()).expect("expm");
    assert_eq!(ex.len(), 2);

    // Row 5 & 6: scipy.sparse.csr_matrix + cg
    let csr = CsrMatrix::from_components(
        Shape2D::new(2, 2),
        vec![4.0, 1.0, 1.0, 3.0],
        vec![0, 1, 0, 1],
        vec![0, 2, 4],
        true,
    )
    .expect("csr");
    let cg_res = fsci_sparse::cg(&csr, &b, None, IterativeSolveOptions::default()).expect("cg");
    assert!(cg_res.converged);

    // Row 7: scipy.optimize.minimize(..., method='BFGS')
    let quad_fn = |x: &[f64]| (x[0] - 1.5).powi(2) + (x[1] + 0.5).powi(2);
    let x0 = [0.0, 0.0];
    let bfgs_res = fsci_opt::bfgs(&quad_fn, &x0, MinimizeOptions::default()).expect("bfgs");
    assert!(bfgs_res.success);

    // Row 8: scipy.optimize.minimize(..., method='L-BFGS-B', bounds=...)
    let bounds = [(Some(0.0), Some(1.0)), (Some(-1.0), Some(1.0))];
    let lbfgsb_res =
        fsci_opt::lbfgsb(&quad_fn, &x0, MinimizeOptions::default(), Some(&bounds)).expect("lbfgsb");
    assert!(lbfgsb_res.success);
    assert!((lbfgsb_res.x[0] - 1.0).abs() < 1e-4);

    // Row 9: scipy.optimize.brentq
    let root = fsci_opt::brentq(&|x: f64| x * x - 2.0, (1.0, 2.0), RootOptions::default())
        .expect("brentq");
    assert!((root.root - 2.0_f64.sqrt()).abs() < 1e-9);

    // Row 10: scipy.integrate.solve_ivp(..., method='RK45')
    let y0 = [1.0];
    let ivp = fsci_integrate::solve_ivp(
        &mut |_t: f64, y: &[f64]| vec![-y[0]],
        &SolveIvpOptions {
            t_span: (0.0, 1.0),
            y0: &y0,
            method: SolverKind::Rk45,
            ..Default::default()
        },
    )
    .expect("solve_ivp");
    assert!(!ivp.t.is_empty());

    // Row 11: scipy.integrate.quad
    let q = fsci_integrate::quad(&|x: f64| x * x, 0.0, 1.0, QuadOptions::default()).expect("quad");
    assert!((q.integral - 1.0 / 3.0).abs() < 1e-10);

    // Row 12: scipy.fft.rfft
    let spec = fsci_fft::rfft(&[1.0, 0.0, -1.0, 0.0], &FftOptions::default()).expect("rfft");
    assert_eq!(spec.len(), 3);

    // Row 13 & 14: scipy.signal.butter + filtfilt
    let bp = fsci_signal::butter(2, &[0.1, 0.4], FilterType::Bandpass).expect("butter");
    let sig: Vec<f64> = (0..64).map(|i| (i as f64 * 0.2).sin()).collect();
    let filt = fsci_signal::filtfilt(&bp.b, &bp.a, &sig).expect("filtfilt");
    assert_eq!(filt.len(), sig.len());

    // Row 15: scipy.stats.norm.pdf
    let p = Normal::new(0.0, 1.0).pdf(0.0);
    assert!((p - 0.398_942_280_4).abs() < 1e-6);

    // Row 16: scipy.stats.ttest_ind(equal_var=False)
    let tt = fsci_stats::ttest_ind_welch(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
    assert!(tt.pvalue < 0.05);

    // Row 17: scipy.special.gamma & gammaln_scalar
    let g = fsci_special::gamma(&SpecialTensor::RealScalar(5.0), RuntimeMode::Strict)
        .expect("gamma");
    match g {
        SpecialTensor::RealScalar(v) => assert!((v - 24.0).abs() < 1e-10),
        other => panic!("unexpected gamma tensor: {other:?}"),
    }
    let gln = gammaln_scalar(5.0, RuntimeMode::Strict).expect("gammaln_scalar");
    assert!((gln - 24.0_f64.ln()).abs() < 1e-10);

    // Row 18: scipy.special.ellipk & elliprf
    let ek = fsci_special::ellipk(&SpecialTensor::RealScalar(0.5), RuntimeMode::Strict)
        .expect("ellipk");
    let rf = elliprf(0.0, 0.5, 1.0);
    match ek {
        SpecialTensor::RealScalar(v) => assert!((v - rf).abs() < 1e-12),
        other => panic!("unexpected ellipk tensor: {other:?}"),
    }

    println!("[migration-table] all 18 SciPy migration rows passed");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    check_out_of_tree_isa_contract();
    readme_block_01_casp_solve();
    readme_block_02_distributions();
    readme_block_03_solve_ivp_lsoda();
    readme_block_04_odeint_full_output();
    readme_block_05_carlson_elliptic();
    readme_block_06_mvn_cdf()?;
    readme_block_07_mvt_cdf()?;
    readme_block_08_mvt_psd()?;
    readme_block_09_sparse_cg();
    readme_block_10_butter_filtfilt();
    readme_block_11_state_space_mimo()?;
    readme_block_12_fft_roundtrip();
    readme_block_13_kdtree();
    readme_block_14_welch_bootstrap();
    readme_block_15_gaussian_kde()?;
    readme_block_16_sobol();
    readme_block_17_differential_evolution();
    readme_block_18_lsq_linear()?;
    readme_block_19_sparse_least_squares();
    readme_block_20_iirdesign()?;
    readme_block_21_solve_with_audit()?;
    migration_table_rows();
    println!("[downstream-consumer] ALL 21 README EXAMPLES + 18 MIGRATION ROWS PASSED");
    Ok(())
}
